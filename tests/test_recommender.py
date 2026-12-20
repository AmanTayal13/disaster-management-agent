"""Tests for the deterministic allocation recommender and acceptance workflow."""

from collections import deque

from db import init_db
from operations import (
    create_allocation,
    create_request,
    list_allocations,
    register_resource,
    register_warehouse,
    update_inventory,
)
from recommender import recommend_allocations
from schemas import (
    IntentClassification,
    InventoryQueryExtraction,
    RequestCodeExtraction,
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


def _setup_db(tmp_path):
    db = str(tmp_path / "rec.db")
    init_db(db)
    register_warehouse("Central", "Metro", warehouse_code="WH01", db_path=db)
    register_warehouse("Coastal", "Harbor", warehouse_code="WH02", db_path=db)
    register_resource("Drinking Water", "litres", resource_code="WATER", db_path=db)
    register_resource("Food Packets", "packets", resource_code="FOOD", db_path=db)
    return db


def test_prefers_single_warehouse_for_full_coverage(tmp_path):
    from routing import set_manual_distance

    db = _setup_db(tmp_path)
    # WH01 is closer by road and has enough for both items; WH02 has more water but is farther
    update_inventory("WH01", "WATER", 1000, "restock", db_path=db)
    update_inventory("WH01", "FOOD", 300, "restock", db_path=db)
    update_inventory("WH02", "WATER", 2000, "restock", db_path=db)
    set_manual_distance("WH01", "Oak Town", 10.0, 15.0, db_path=db)
    set_manual_distance("WH02", "Oak Town", 25.0, 40.0, db_path=db)

    req = create_request(
        "Oak Town",
        80,
        "high",
        [
            {"resource_code": "WATER", "quantity_required": 400},
            {"resource_code": "FOOD", "quantity_required": 200},
        ],
        db_path=db,
    )

    plan = recommend_allocations(req["request_code"], db_path=db)
    assert plan["success"] is True
    assert len(plan["recommendations"]) == 1
    assert plan["recommendations"][0]["warehouse_code"] == "WH01"
    assert plan["recommendations"][0]["distance_km"] == 10.0
    assert plan["shortfalls"] == []
    assert "Closest warehouse by road" in plan["recommendations"][0]["reason"]


def test_split_shipment_and_shortfall_reporting(tmp_path):
    db = _setup_db(tmp_path)
    update_inventory("WH01", "WATER", 300, "restock", db_path=db)
    update_inventory("WH02", "WATER", 500, "restock", db_path=db)
    update_inventory("WH01", "FOOD", 100, "restock", db_path=db)

    req = create_request(
        "Bay View",
        120,
        "critical",
        [
            {"resource_code": "WATER", "quantity_required": 700},
            {"resource_code": "FOOD", "quantity_required": 250},
        ],
        db_path=db,
    )

    plan = recommend_allocations(req["request_code"], db_path=db)
    assert plan["success"] is True
    by_wh = {r["warehouse_code"]: r for r in plan["recommendations"]}
    assert set(by_wh.keys()) == {"WH01", "WH02"}

    # WH02 (larger stock 500) provides 500 water; WH01 provides remaining 200 water + 100 food
    wh02_water = by_wh["WH02"]["items"][0]
    assert wh02_water["resource_code"] == "WATER"
    assert wh02_water["quantity_allocated"] == 500

    wh01_items = {i["resource_code"]: i["quantity_allocated"] for i in by_wh["WH01"]["items"]}
    assert wh01_items == {"WATER": 200, "FOOD": 100}

    assert len(plan["shortfalls"]) == 1
    assert plan["shortfalls"][0]["resource_code"] == "FOOD"
    assert plan["shortfalls"][0]["unfulfilled_quantity"] == 150


def test_batch_priority_order_no_double_booking_and_existing_proposed_deduction(tmp_path):
    db = _setup_db(tmp_path)
    update_inventory("WH01", "WATER", 1000, "restock", db_path=db)

    low_req = create_request(
        "Low Village", 20, "low", [{"resource_code": "WATER", "quantity_required": 600}], db_path=db
    )
    crit_req = create_request(
        "Crit Village", 200, "critical", [{"resource_code": "WATER", "quantity_required": 500}], db_path=db
    )
    other_req = create_request(
        "Other Village", 30, "medium", [{"resource_code": "WATER", "quantity_required": 200}], db_path=db
    )
    # Already proposed 200 litres for other_req -> only 800 virtual stock left!
    create_allocation(
        other_req["request_code"],
        "WH01",
        [{"item_code": other_req["items"][0]["item_code"], "quantity_allocated": 200}],
        db_path=db,
    )

    plan = recommend_allocations(db_path=db)
    assert plan["success"] is True
    # crit_req gets 500 first (leaving 300), then low_req gets remaining 300 (shortfall 300)
    recs_by_req = {r["request_code"]: r for r in plan["recommendations"]}
    assert list(recs_by_req.keys()) == [crit_req["request_code"], low_req["request_code"]]
    assert recs_by_req[crit_req["request_code"]]["items"][0]["quantity_allocated"] == 500
    assert recs_by_req[low_req["request_code"]]["items"][0]["quantity_allocated"] == 300
    assert plan["shortfalls"][0]["request_code"] == low_req["request_code"]
    assert plan["shortfalls"][0]["unfulfilled_quantity"] == 300
    assert other_req["request_code"] in plan["already_fully_allocated"]
    assert "pending proposed allocations" in recs_by_req[crit_req["request_code"]]["reason"]


def test_workflow_recommend_accept_cancel_and_unknown_request(tmp_path):
    db = _setup_db(tmp_path)
    update_inventory("WH01", "WATER", 1000, "restock", db_path=db)
    req = create_request(
        "Riverdale", 100, "high", [{"resource_code": "WATER", "quantity_required": 400}], db_path=db
    )
    rc = req["request_code"]

    extractor = ScriptedExtractor(
        [
            # 1. Unknown request should NOT fall back to all requests
            IntentClassification(intent="recommend_allocations"),
            RequestCodeExtraction(request_code="RQ9999", request_evidence="RQ9999"),
            # 2. Recommend for specific request
            IntentClassification(intent="recommend_allocations"),
            RequestCodeExtraction(request_code=rc, request_evidence=rc),
            # 3. Mid-draft read query preserves recommendation
            IntentClassification(intent="view_inventory"),
            InventoryQueryExtraction(),
            # 4. Recommend again after cancel, then accept
            IntentClassification(intent="recommend_allocations"),
            RequestCodeExtraction(),
        ]
    )

    reply, draft = process_turn("Recommend allocation for RQ9999", None, extractor, db)
    assert draft is None
    assert "couldn't find request 'rq9999'" in reply.lower()

    reply, draft = process_turn(f"Recommend allocation for {rc}", None, extractor, db)
    assert draft["status"] == "awaiting_confirmation"
    assert "Recommended allocation plan" in reply
    assert "WH01" in reply
    assert list_allocations(db_path=db)["allocations"] == []  # NOTHING saved yet!

    reply, draft = process_turn("check inventory", draft, extractor, db)
    assert "WH01" in reply
    assert "Recommended allocation plan" in reply
    assert draft["status"] == "awaiting_confirmation"

    reply, draft = process_turn("cancel", draft, extractor, db)
    assert draft is None
    assert list_allocations(db_path=db)["allocations"] == []

    # Batch recommend + accept creates 'proposed' allocation
    reply, draft = process_turn("Recommend allocations for all pending requests", None, extractor, db)
    assert draft["status"] == "awaiting_confirmation"
    reply, draft = process_turn("accept", draft, extractor, db)
    assert draft is None
    assert "Created 1 proposed allocation(s)" in reply
    allocs = list_allocations(db_path=db)["allocations"]
    assert len(allocs) == 1
    assert allocs[0]["status"] == "proposed"
    assert allocs[0]["warehouse_code"] == "WH01"
    assert allocs[0]["items"][0]["quantity_allocated"] == 400
