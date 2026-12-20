"""Tests for authentication, admin account management, RBAC, and station scoping."""

from collections import deque

from auth import (
    authenticate,
    create_user,
    ensure_default_admin,
    list_users,
    reset_user_password,
    set_user_active,
    update_user_station,
)
from db import init_db
from operations import (
    approve_allocation,
    create_allocation,
    create_request,
    dispatch_allocation,
    get_pending_requests,
    list_allocations,
    register_resource,
    register_warehouse,
    update_inventory,
)
from rbac import (
    ROLE_ADMIN,
    ROLE_SUPPLY_STATION_OFFICER,
    ROLE_WAREHOUSE_OFFICER,
    check_intent_permission,
)
from schemas import (
    AllocationCodeExtraction,
    AllocationQueryExtraction,
    DisasterRequestExtraction,
    IntentClassification,
    RequestResourceItemExtraction,
)
from workflows import process_turn


class ScriptedExtractor:
    def __init__(self, responses):
        self._responses = deque(responses)

    def extract(self, schema, prompt):
        if not self._responses:
            raise AssertionError(f"Unexpected extra LLM call for {schema.__name__}")
        item = self._responses.popleft()
        assert isinstance(item, schema), f"Expected {schema.__name__}, got {type(item).__name__}"
        return item


def _setup_world(tmp_path):
    db = str(tmp_path / "rbac.db")
    init_db(db)
    assert ensure_default_admin(db, username="admin", password="secretpassword") is True
    assert ensure_default_admin(db, username="admin", password="otherpassword") is False

    admin = authenticate("admin", "secretpassword", db_path=db)
    assert admin is not None and admin["role"] == ROLE_ADMIN
    assert "password_hash" not in admin

    wh_res = create_user(
        actor_role=ROLE_ADMIN,
        username="wh_lead",
        full_name="Warehouse Lead",
        password="password123",
        role=ROLE_WAREHOUSE_OFFICER,
        db_path=db,
    )
    assert wh_res["success"] is True
    wh_user = wh_res["user"]

    st_a_res = create_user(
        actor_role=ROLE_ADMIN,
        username="riverdale_off",
        full_name="Riverdale Officer",
        password="password123",
        role=ROLE_SUPPLY_STATION_OFFICER,
        station_name="Riverdale",
        db_path=db,
    )
    assert st_a_res["success"] is True
    st_a_user = st_a_res["user"]

    st_b_res = create_user(
        actor_role=ROLE_ADMIN,
        username="oak_off",
        full_name="Oak Officer",
        password="password123",
        role=ROLE_SUPPLY_STATION_OFFICER,
        station_name="Oak Town",
        db_path=db,
    )
    assert st_b_res["success"] is True
    st_b_user = st_b_res["user"]

    register_warehouse("Central", "Metro", warehouse_code="WH01", db_path=db)
    register_resource("Drinking Water", "litres", resource_code="WATER", db_path=db)
    update_inventory("WH01", "WATER", 1000, "restock", db_path=db)
    return db, admin, wh_user, st_a_user, st_b_user


def test_auth_account_management_guards(tmp_path):
    db, admin, wh_user, st_a_user, _ = _setup_world(tmp_path)

    # Wrong password rejected
    assert authenticate("wh_lead", "wrongpw", db_path=db) is None

    # Supply station officer requires station_name
    missing_st = create_user(
        ROLE_ADMIN, "nostation", "No Station", "password123", ROLE_SUPPLY_STATION_OFFICER, None, db
    )
    assert missing_st["success"] is False

    # Non-admins cannot create or list users
    assert create_user(ROLE_WAREHOUSE_OFFICER, "hack1", "H", "password123", ROLE_WAREHOUSE_OFFICER, None, db)["success"] is False
    assert list_users(ROLE_SUPPLY_STATION_OFFICER, db)["success"] is False

    # Admin cannot deactivate self
    assert set_user_active(ROLE_ADMIN, admin["user_id"], admin["user_id"], False, db)["success"] is False

    # Deactivated user cannot log in
    assert set_user_active(ROLE_ADMIN, admin["user_id"], wh_user["user_id"], False, db)["success"] is True
    assert authenticate("wh_lead", "password123", db_path=db) is None

    # Password reset works
    assert reset_user_password(ROLE_ADMIN, st_a_user["user_id"], "newpass999", db)["success"] is True
    assert authenticate("riverdale_off", "password123", db_path=db) is None
    assert authenticate("riverdale_off", "newpass999", db_path=db) is not None

    # Station update works only for supply station officers (and saves location in supply_stations)
    assert update_user_station(ROLE_ADMIN, st_a_user["user_id"], "New River", station_location="Kutch, Gujarat", db_path=db)["success"] is True
    refreshed = authenticate("riverdale_off", "newpass999", db_path=db)
    assert refreshed["station_name"] == "New River"
    assert refreshed["station_location"] == "Kutch, Gujarat"
    assert update_user_station(ROLE_ADMIN, wh_user["user_id"], "WH01", db_path=db)["success"] is False


def test_admin_blocked_from_all_operational_actions(tmp_path):
    db, admin, _, _, _ = _setup_world(tmp_path)
    ex = ScriptedExtractor([])  # Should not even need LLM!

    for msg in ["restock WH01 with 500 water", "create a request for Riverdale", "confirm delivery AL1234"]:
        reply, draft = process_turn(msg, None, ex, db_path=db, user=admin)
        assert draft is None
        assert "permission denied" in reply.lower()

    assert check_intent_permission(ROLE_ADMIN, "create_request") is not None
    assert check_intent_permission(ROLE_ADMIN, "restock_warehouse") is not None
    assert check_intent_permission(ROLE_ADMIN, "approve_allocation") is not None
    assert check_intent_permission(ROLE_ADMIN, "confirm_delivery") is not None


def test_warehouse_officer_blocked_from_requests_and_delivery(tmp_path):
    db, _, wh_user, _, _ = _setup_world(tmp_path)
    ex = ScriptedExtractor(
        [
            IntentClassification(intent="create_request"),
            IntentClassification(intent="confirm_delivery"),
        ]
    )

    reply, draft = process_turn("Create a flood request for Riverdale", None, ex, db_path=db, user=wh_user)
    assert draft is None
    assert "cannot create disaster relief requests" in reply.lower()

    reply, draft = process_turn("Confirm delivery AL1234", None, ex, db_path=db, user=wh_user)
    assert draft is None
    assert "cannot confirm final supply deliveries" in reply.lower()


def test_supply_station_officer_permissions_and_station_isolation(tmp_path):
    db, _, _, st_a, st_b = _setup_world(tmp_path)

    # Seed requests & dispatched allocations for BOTH stations
    req_a = create_request(
        "Riverdale", 50, "high", [{"resource_code": "WATER", "quantity_required": 200}], db_path=db
    )
    req_b = create_request(
        "Oak Town", 80, "critical", [{"resource_code": "WATER", "quantity_required": 300}], db_path=db
    )
    al_a = create_allocation(
        req_a["request_code"], "WH01", [{"item_code": req_a["items"][0]["item_code"], "quantity_allocated": 200}], db_path=db
    )["allocation_code"]
    al_b = create_allocation(
        req_b["request_code"], "WH01", [{"item_code": req_b["items"][0]["item_code"], "quantity_allocated": 300}], db_path=db
    )["allocation_code"]
    for ac in (al_a, al_b):
        assert approve_allocation(ac, db_path=db)["success"] is True
        assert dispatch_allocation(ac, db_path=db)["success"] is True

    # 1. Supply station officer blocked from warehouse actions
    ex_block = ScriptedExtractor(
        [
            IntentClassification(intent="restock_warehouse"),
            IntentClassification(intent="update_inventory"),
            IntentClassification(intent="recommend_allocations"),
            IntentClassification(intent="approve_allocation"),
            IntentClassification(intent="view_inventory"),
        ]
    )
    for msg in [
        "restock WH01 with 500 water",
        "record 10 water damaged at WH01",
        "recommend allocations",
        f"approve {al_a}",
        "show inventory",
    ]:
        reply, draft = process_turn(msg, None, ex_block, db_path=db, user=st_a)
        assert draft is None
        assert "permission denied" in reply.lower()

    # 2. Views only show own station (Riverdale, NOT Oak Town)
    ex_view = ScriptedExtractor(
        [
            IntentClassification(intent="view_pending_requests"),
            IntentClassification(intent="view_allocations"),
            AllocationQueryExtraction(),
        ]
    )
    reply, _ = process_turn("show my pending requests", None, ex_view, db_path=db, user=st_a)
    assert "Riverdale" in reply
    assert "Oak Town" not in reply

    reply, _ = process_turn("show allocations", None, ex_view, db_path=db, user=st_a)
    assert al_a in reply
    assert al_b not in reply

    # 3. create_request auto-locks station_name even if user names another station
    ex_req = ScriptedExtractor(
        [
            IntentClassification(intent="create_request"),
            DisasterRequestExtraction(
                location_name="Oak Town",
                location_evidence="Oak Town",
                people_affected=60,
                people_evidence="60 people",
                priority="high",
                priority_evidence="high",
                items=[
                    RequestResourceItemExtraction(
                        resource_code="WATER",
                        quantity_required=150,
                        resource_evidence="water",
                        quantity_evidence="150 litres",
                    )
                ],
            ),
        ]
    )
    reply, draft = process_turn(
        "Request 150 litres of water for Oak Town, 60 people, high priority",
        None,
        ex_req,
        db_path=db,
        user=st_a,
    )
    assert draft["status"] == "awaiting_confirmation"
    assert draft["data"]["location_name"] == "Riverdale"
    assert "assigned station 'Riverdale'" in reply
    reply, draft = process_turn("yes", draft, ex_req, db_path=db, user=st_a)
    assert draft is None
    new_reqs = [r for r in get_pending_requests(db)["requests"] if r["request_code"] not in (req_a["request_code"], req_b["request_code"])]
    assert len(new_reqs) == 1 and new_reqs[0]["location_name"] == "Riverdale"

    # 4. Cannot confirm delivery for another station's allocation, CAN confirm own!
    ex_del = ScriptedExtractor(
        [
            IntentClassification(intent="confirm_delivery"),
            AllocationCodeExtraction(allocation_code=al_b, allocation_evidence=al_b),
            IntentClassification(intent="confirm_delivery"),
            AllocationCodeExtraction(allocation_code=al_a, allocation_evidence=al_a),
        ]
    )
    reply, draft = process_turn(f"Confirm delivery {al_b}", None, ex_del, db_path=db, user=st_a)
    assert draft["status"] == "collecting"
    assert al_b not in (draft["data"]["allocation_code"] or "")
    assert list_allocations(db_path=db)["allocations"]
    status_b = next(a["status"] for a in list_allocations(db_path=db)["allocations"] if a["allocation_code"] == al_b)
    assert status_b == "dispatched"

    reply, draft = process_turn(f"Confirm delivery {al_a}", None, ex_del, db_path=db, user=st_a)
    assert draft["status"] == "awaiting_confirmation"
    reply, draft = process_turn("yes", draft, ex_del, db_path=db, user=st_a)
    assert draft is None
    status_a = next(a["status"] for a in list_allocations(db_path=db)["allocations"] if a["allocation_code"] == al_a)
    assert status_a == "delivered"

    # Meanwhile Oak Town officer CAN confirm al_b
    ex_b = ScriptedExtractor(
        [
            IntentClassification(intent="confirm_delivery"),
            AllocationCodeExtraction(allocation_code=al_b, allocation_evidence=al_b),
        ]
    )
    reply, draft = process_turn(f"Confirm delivery {al_b}", None, ex_b, db_path=db, user=st_b)
    assert draft["status"] == "awaiting_confirmation"
    reply, draft = process_turn("yes", draft, ex_b, db_path=db, user=st_b)
    assert draft is None
    status_b_after = next(a["status"] for a in list_allocations(db_path=db)["allocations"] if a["allocation_code"] == al_b)
    assert status_b_after == "delivered"
