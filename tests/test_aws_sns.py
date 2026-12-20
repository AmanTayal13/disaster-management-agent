"""Tests for automated Amazon SNS alerts restricted to high/critical station requests."""

from aws_sns import notify_new_request
from db import init_db
from operations import (
    approve_allocation,
    confirm_delivery,
    create_allocation,
    create_request,
    dispatch_allocation,
    register_resource,
    register_warehouse,
    update_inventory,
)
from rbac import ROLE_ADMIN, ROLE_SUPPLY_STATION_OFFICER, ROLE_WAREHOUSE_OFFICER


class FakeSNSClient:
    def __init__(self):
        self.published = []

    def publish(self, TopicArn, Subject, Message):
        self.published.append(
            {"TopicArn": TopicArn, "Subject": Subject, "Message": Message}
        )
        return {"MessageId": f"msg-{len(self.published)}"}


def _setup_world(tmp_path):
    db = str(tmp_path / "sns.db")
    init_db(db)
    register_warehouse("Bhuj Depot", "Bhuj, Kutch, Gujarat", warehouse_code="WHBHUJ", db_path=db)
    register_resource("Food Packets", "packets", resource_code="FOOD", db_path=db)
    update_inventory("WHBHUJ", "FOOD", 500, "restock", db_path=db)
    return db


def test_unconfigured_sns_skips_gracefully(tmp_path, monkeypatch):
    monkeypatch.setattr("aws_sns.SNS_TOPIC_ARN", "")
    db = _setup_world(tmp_path)
    req = create_request(
        "Versamedi Relief Camp",
        200,
        "critical",
        [{"resource_code": "FOOD", "quantity_required": 300}],
        db_path=db,
        actor_role=ROLE_SUPPLY_STATION_OFFICER,
    )
    assert req["success"] is True
    assert req["sns_alert"]["skipped"] is True

    # Dispatch and confirm_delivery no longer send SNS alerts
    al = create_allocation(
        req["request_code"], "WHBHUJ", [{"item_code": req["items"][0]["item_code"], "quantity_allocated": 300}], db_path=db
    )["allocation_code"]
    approve_allocation(al, db_path=db)
    dsp = dispatch_allocation(al, db_path=db)
    assert dsp["success"] is True
    assert "sns_alert" not in dsp
    deliv = confirm_delivery(al, db_path=db)
    assert deliv["success"] is True
    assert "sns_alert" not in deliv


def test_only_supply_station_officer_high_or_critical_sends_alert(tmp_path):
    db = _setup_world(tmp_path)
    fake = FakeSNSClient()
    arn = "arn:aws:sns:ap-south-1:123456789012:disaster-alerts"

    # LOW and MEDIUM requests must NOT trigger alerts even from supply station officer
    for prio in ("low", "medium"):
        r = create_request(
            "Versamedi Relief Camp", 50, prio, [{"resource_code": "FOOD", "quantity_required": 50}], db_path=db
        )
        res = notify_new_request(
            r["request_code"],
            actor_role=ROLE_SUPPLY_STATION_OFFICER,
            db_path=db,
            topic_arn=arn,
            sns_client=fake,
        )
        assert res["sent"] is False and res["skipped"] is True

    # HIGH and CRITICAL requests MUST NOT send if actor_role is warehouse_officer, admin, or None
    req_high = create_request(
        "Versamedi Relief Camp", 150, "high", [{"resource_code": "FOOD", "quantity_required": 100}], db_path=db
    )
    for bad_role in (ROLE_WAREHOUSE_OFFICER, ROLE_ADMIN, None):
        res = notify_new_request(
            req_high["request_code"],
            actor_role=bad_role,
            db_path=db,
            topic_arn=arn,
            sns_client=fake,
        )
        assert res["sent"] is False and res["skipped"] is True
    assert len(fake.published) == 0

    # HIGH and CRITICAL from supply_station_officer MUST send alerts
    res_high = notify_new_request(
        req_high["request_code"],
        actor_role=ROLE_SUPPLY_STATION_OFFICER,
        db_path=db,
        topic_arn=arn,
        sns_client=fake,
    )
    assert res_high["sent"] is True
    assert "[HIGH]" in fake.published[-1]["Subject"]

    req_crit = create_request(
        "Versamedi Relief Camp", 350, "critical", [{"resource_code": "FOOD", "quantity_required": 400}], db_path=db
    )
    res_crit = notify_new_request(
        req_crit["request_code"],
        actor_role=ROLE_SUPPLY_STATION_OFFICER,
        db_path=db,
        topic_arn=arn,
        sns_client=fake,
    )
    assert res_crit["sent"] is True
    assert "[CRITICAL]" in fake.published[-1]["Subject"]
    assert "400 packets" in fake.published[-1]["Message"]
    assert len(fake.published) == 2
