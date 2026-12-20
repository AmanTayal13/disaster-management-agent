"""Real SQLite tests for operations and validation."""

from db import init_db
from operations import (
    approve_allocation,
    confirm_delivery,
    create_allocation,
    create_request,
    dispatch_allocation,
    get_inventory,
    get_request_details,
    register_resource,
    register_warehouse,
    reject_allocation,
    update_inventory,
)


def _setup_db(tmp_path):
    db_path = str(tmp_path / "test.db")
    init_db(db_path)
    return db_path


def test_auto_and_custom_codes_and_case_normalization(tmp_path):
    db = _setup_db(tmp_path)

    r1 = register_warehouse("Central", "Metro", warehouse_code="wh01", db_path=db)
    assert r1["success"] is True
    assert r1["warehouse_code"] == "WH01"

    r2 = register_warehouse("Backup", "Coast", db_path=db)
    assert r2["success"] is True
    assert r2["warehouse_code"].startswith("WH")
    assert len(r2["warehouse_code"]) == 6

    res1 = register_resource("Drinking Water", "litres", resource_code="water", db_path=db)
    assert res1["success"] is True
    assert res1["resource_code"] == "WATER"

    res2 = register_resource("Blankets", "units", db_path=db)
    assert res2["success"] is True
    assert res2["resource_code"].startswith("RS")

    # Lowercase codes should work cleanly inside validation & inventory update
    inv = update_inventory("wh01", "water", 1000, "restock", "initial", db_path=db)
    assert inv["success"] is True
    assert inv["new_quantity"] == 1000

    req = create_request(
        location_name="Village A",
        people_affected=100,
        priority="HIGH",
        items=[{"resource_code": "water", "quantity_required": 400}],
        db_path=db,
    )
    assert req["success"] is True
    assert req["request_code"].startswith("RQ")
    assert len(req["items"]) == 1


def test_full_allocation_delivery_lifecycle_and_guards(tmp_path):
    db = _setup_db(tmp_path)
    register_warehouse("Main", "City", warehouse_code="WH01", db_path=db)
    register_resource("Water", "litres", resource_code="WATER", db_path=db)
    update_inventory("WH01", "WATER", 500, "restock", db_path=db)

    req = create_request(
        "Village B", 50, "critical", [{"resource_code": "WATER", "quantity_required": 300}], db_path=db
    )
    req_code = req["request_code"]
    item_code = req["items"][0]["item_code"]

    # Damage guard: positive damage fails
    bad_dmg = update_inventory("WH01", "WATER", 10, "damage", db_path=db)
    assert bad_dmg["success"] is False

    # Propose & reject frees demand
    rej = create_allocation(req_code, "WH01", [{"item_code": item_code, "quantity_allocated": 300}], db_path=db)
    assert rej["success"] is True
    assert reject_allocation(rej["allocation_code"], db_path=db)["success"] is True

    # Over-stock allocation blocked
    over = create_allocation(req_code, "WH01", [{"item_code": item_code, "quantity_allocated": 600}], db_path=db)
    assert over["success"] is False

    # Partial allocation 1: 200 litres
    al1 = create_allocation(req_code, "WH01", [{"item_code": item_code, "quantity_allocated": 200}], db_path=db)
    assert al1["success"] is True
    ac1 = al1["allocation_code"]

    # Cannot dispatch before approval
    assert dispatch_allocation(ac1, db_path=db)["success"] is False

    assert approve_allocation(ac1, db_path=db)["success"] is True
    inv = get_inventory("WH01", "WATER", db_path=db)["inventory"][0]
    assert inv["quantity_on_hand"] == 500
    assert inv["quantity_reserved"] == 200
    assert inv["available"] == 300

    # Cannot reduce stock below reserved
    assert update_inventory("WH01", "WATER", -350, "damage", db_path=db)["success"] is False

    assert dispatch_allocation(ac1, db_path=db)["success"] is True
    inv = get_inventory("WH01", "WATER", db_path=db)["inventory"][0]
    assert inv["quantity_on_hand"] == 300
    assert inv["quantity_reserved"] == 0

    del1 = confirm_delivery(ac1, db_path=db)
    assert del1["success"] is True
    assert del1["request_status"] == "partially_fulfilled"

    # Remaining 100 litres -> fulfilled
    al2 = create_allocation(req_code, "WH01", [{"item_code": item_code, "quantity_allocated": 100}], db_path=db)
    assert al2["success"] is True
    ac2 = al2["allocation_code"]
    assert approve_allocation(ac2, db_path=db)["success"] is True
    assert dispatch_allocation(ac2, db_path=db)["success"] is True
    del2 = confirm_delivery(ac2, db_path=db)
    assert del2["success"] is True
    assert del2["request_status"] == "fulfilled"

    details = get_request_details(req_code, db_path=db)
    assert details["request"]["status"] == "fulfilled"
    assert details["items"][0]["remaining"] == 0
