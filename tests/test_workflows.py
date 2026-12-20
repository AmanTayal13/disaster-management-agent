"""End-to-end multi-turn slot-filling and anti-hallucination workflow tests."""

from collections import deque

from db import init_db
from operations import (
    get_inventory,
    get_pending_requests,
    list_allocations,
    list_warehouses,
    register_resource,
    register_warehouse,
    update_inventory,
)
from schemas import (
    AllocationCodeExtraction,
    AllocationExtraction,
    AllocationItemExtraction,
    DisasterRequestExtraction,
    IntentClassification,
    InventoryQueryExtraction,
    InventoryUpdateExtraction,
    RequestResourceItemExtraction,
    WarehouseExtraction,
)
from workflows import process_turn


class ScriptedExtractor:
    """Deterministic mock implementing StructuredExtractor."""

    def __init__(self, responses):
        self._responses = deque(responses)

    def extract(self, schema, prompt):
        if not self._responses:
            raise AssertionError(f"Unexpected extra LLM call for schema {schema.__name__}")
        item = self._responses.popleft()
        assert isinstance(item, schema), f"Expected {schema.__name__}, got {type(item).__name__}"
        return item


def _setup_seeded_db(tmp_path):
    db_path = str(tmp_path / "wf.db")
    init_db(db_path)
    register_warehouse("Central Depot", "Metro City", warehouse_code="WH01", db_path=db_path)
    register_resource("Drinking Water", "litres", resource_code="WATER", db_path=db_path)
    register_resource("Food Packets", "packets", resource_code="FOOD", db_path=db_path)
    update_inventory("WH01", "WATER", 1000, "restock", db_path=db_path)
    return db_path


def test_blocks_hallucinations_and_requires_confirmation_for_create_request(tmp_path):
    db = _setup_seeded_db(tmp_path)
    extractor = ScriptedExtractor(
        [
            # Turn 1: user omits people_affected, priority, and water quantity; LLM tries to HALLUCINATE them!
            IntentClassification(intent="create_request"),
            DisasterRequestExtraction(
                location_name="Village X",
                location_evidence="Village X",
                people_affected=500,  # hallucinated!
                people_evidence="Flood in Village X",  # bogus evidence!
                priority="critical",  # inferred from "Flood"!
                priority_evidence="Flood",  # bogus evidence!
                items=[
                    RequestResourceItemExtraction(
                        resource_code="WATER",
                        quantity_required=None,
                        resource_evidence="drinking water",
                    ),
                    RequestResourceItemExtraction(
                        resource_code="FOOD",
                        quantity_required=50,
                        resource_evidence="food packets",
                        quantity_evidence="50 food packets",
                    ),
                    RequestResourceItemExtraction(
                        resource_code=None,
                        resource_name_mentioned="tents",
                        resource_evidence="tents",
                    ),
                ],
            ),
            # Turn 2: user answers missing fields
            IntentClassification(intent="create_request"),
            DisasterRequestExtraction(
                people_affected=200,
                people_evidence="200 people",
                priority="high",
                priority_evidence="high priority",
                items=[
                    RequestResourceItemExtraction(
                        resource_code="WATER",
                        quantity_required=800,
                        resource_evidence="water",
                        quantity_evidence="800 litres of water",
                    )
                ],
            ),
            # Turn 3: mid-draft read query should NOT destroy draft
            IntentClassification(intent="view_inventory"),
            InventoryQueryExtraction(),
            # Turn 4: user corrects priority while awaiting confirmation
            IntentClassification(intent="create_request"),
            DisasterRequestExtraction(
                priority="critical",
                priority_evidence="critical",
            ),
        ]
    )

    draft = None
    # Turn 1
    reply, draft = process_turn(
        "Flood in Village X. We need drinking water, 50 food packets, and tents.",
        draft,
        extractor,
        db_path=db,
    )
    assert "tents" in reply.lower()
    assert "people affected" in reply.lower()
    assert "priority" in reply.lower()
    assert "quantity required for WATER" in reply
    assert draft["status"] == "collecting"
    assert get_pending_requests(db)["requests"] == []  # NOTHING written!

    # Turn 2: all required verified -> awaiting_confirmation (still NOTHING written!)
    reply, draft = process_turn(
        "200 people, high priority, 800 litres of water.",
        draft,
        extractor,
        db_path=db,
    )
    assert draft["status"] == "awaiting_confirmation"
    assert "Please confirm this action" in reply
    assert "(auto-generated on save)" in reply
    assert "high" in reply
    assert get_pending_requests(db)["requests"] == []

    # Turn 3: read query mid-draft preserves confirmation prompt
    reply, draft = process_turn("check inventory", draft, extractor, db_path=db)
    assert "WH01" in reply
    assert "Please confirm this action" in reply
    assert draft["status"] == "awaiting_confirmation"

    # Turn 4: correction updates draft and re-prompts instead of saving
    reply, draft = process_turn("actually make priority critical", draft, extractor, db_path=db)
    assert draft["status"] == "awaiting_confirmation"
    assert "Priority: critical" in reply
    assert get_pending_requests(db)["requests"] == []

    # Turn 5: explicit confirmation writes to SQLite (no LLM call needed!)
    reply, draft = process_turn("yes", draft, extractor, db_path=db)
    assert draft is None
    assert "Done." in reply
    reqs = get_pending_requests(db)["requests"]
    assert len(reqs) == 1
    assert reqs[0]["location_name"] == "Village X"
    assert reqs[0]["people_affected"] == 200
    assert reqs[0]["priority"] == "critical"
    assert reqs[0]["request_code"].startswith("RQ")


def test_warehouse_auto_code_and_cancel(tmp_path):
    db = _setup_seeded_db(tmp_path)
    extractor = ScriptedExtractor(
        [
            IntentClassification(intent="register_warehouse"),
            WarehouseExtraction(
                warehouse_name="South Hub",
                warehouse_name_evidence="South Hub",
                location="Baytown",
                location_evidence="Baytown",
            ),
            IntentClassification(intent="register_warehouse"),
            WarehouseExtraction(
                warehouse_name="East Hub",
                warehouse_name_evidence="East Hub",
                location="Hillside",
                location_evidence="Hillside",
            ),
        ]
    )

    reply, draft = process_turn("Register warehouse South Hub in Baytown", None, extractor, db)
    assert draft["status"] == "awaiting_confirmation"
    assert "(auto-generated on save)" in reply

    # Cancel writes nothing
    reply, draft = process_turn("cancel", draft, extractor, db)
    assert draft is None
    assert len(list_warehouses(db)["warehouses"]) == 1

    # Confirm saves with auto-generated WHxxxx code
    reply, draft = process_turn("Register warehouse East Hub in Hillside", None, extractor, db)
    assert draft["status"] == "awaiting_confirmation"
    reply, draft = process_turn("yes", draft, extractor, db)
    assert draft is None
    assert len(list_warehouses(db)["warehouses"]) == 2


def test_inventory_damage_and_full_allocation_workflow(tmp_path):
    db = _setup_seeded_db(tmp_path)
    extractor = ScriptedExtractor(
        [
            # Damage update: 100 litres damaged -> -100 verified with damage cue
            IntentClassification(intent="update_inventory"),
            InventoryUpdateExtraction(
                warehouse_code="WH01",
                warehouse_evidence="WH01",
                resource_code="WATER",
                resource_evidence="water",
                quantity_change=-100,
                quantity_evidence="100 litres",
                transaction_type="damage",
                transaction_type_evidence="damaged",
            ),
            # Create request to allocate against
            IntentClassification(intent="create_request"),
            DisasterRequestExtraction(
                location_name="Oak Town",
                location_evidence="Oak Town",
                people_affected=40,
                people_evidence="40 people",
                priority="high",
                priority_evidence="high",
                items=[
                    RequestResourceItemExtraction(
                        resource_code="WATER",
                        quantity_required=300,
                        resource_evidence="water",
                        quantity_evidence="300 litres",
                    )
                ],
            ),
        ]
    )

    # Damage flow
    reply, draft = process_turn("100 litres of water damaged at WH01", None, extractor, db)
    assert draft["status"] == "awaiting_confirmation"
    assert "-100" in reply
    reply, draft = process_turn("yes", draft, extractor, db)
    assert draft is None
    assert get_inventory("WH01", "WATER", db)["inventory"][0]["quantity_on_hand"] == 900

    # Create request flow
    reply, draft = process_turn(
        "Oak Town needs 300 litres of water, 40 people affected, high priority", None, extractor, db
    )
    reply, draft = process_turn("yes", draft, extractor, db)
    assert draft is None
    req_code = get_pending_requests(db)["requests"][0]["request_code"]

    # Allocation create (over-stock blocked before confirmation!) -> valid -> approve -> dispatch -> deliver
    extractor2 = ScriptedExtractor(
        [
            IntentClassification(intent="create_allocation"),
            AllocationExtraction(
                request_code=req_code,
                request_evidence=req_code,
                warehouse_code="WH01",
                warehouse_evidence="WH01",
                items=[
                    AllocationItemExtraction(
                        resource_code="WATER",
                        quantity_allocated=300,
                        item_evidence="water",
                        quantity_evidence="300",
                    )
                ],
            ),
        ]
    )
    reply, draft = process_turn(
        f"Allocate 300 water from WH01 to {req_code}", None, extractor2, db
    )
    assert draft["status"] == "awaiting_confirmation"
    assert "proposed" in reply
    reply, draft = process_turn("yes", draft, extractor2, db)
    assert draft is None
    alloc_code = list_allocations(db_path=db)["allocations"][0]["allocation_code"]

    # Approve -> Dispatch -> Deliver all require confirmation
    for intent_name, expected_status in [
        ("approve_allocation", "approved"),
        ("dispatch_allocation", "dispatched"),
        ("confirm_delivery", "delivered"),
    ]:
        ex = ScriptedExtractor(
            [
                IntentClassification(intent=intent_name),
                AllocationCodeExtraction(
                    allocation_code=alloc_code,
                    allocation_evidence=alloc_code,
                ),
            ]
        )
        reply, draft = process_turn(f"{intent_name} {alloc_code}", None, ex, db)
        assert draft["status"] == "awaiting_confirmation"
        reply, draft = process_turn("yes", draft, ex, db)
        assert draft is None
        assert list_allocations(db_path=db)["allocations"][0]["status"] == expected_status

    assert get_inventory("WH01", "WATER", db)["inventory"][0]["quantity_on_hand"] == 600
    assert get_pending_requests(db)["requests"] == []  # fulfilled!


def test_restock_warehouse_multiturn_and_synonyms(tmp_path):
    db = _setup_seeded_db(tmp_path)
    extractor = ScriptedExtractor(
        [
            # Turn 1: user says "restock my warehouse" -> routed as restock_warehouse
            IntentClassification(intent="restock_warehouse"),
            InventoryUpdateExtraction(),  # LLM leaves fields None; restock cue still detected
            # Turn 2: user answers missing fields with a multi-turn reply
            IntentClassification(intent="restock_warehouse"),
            InventoryUpdateExtraction(
                warehouse_code="WH01",
                warehouse_evidence="WH01",
                resource_code="WATER",
                resource_evidence="water",
                quantity_change=500,
                quantity_evidence="500 litres",
            ),
            # Second restock using synonym "top up" and sloppy transaction_type_evidence
            IntentClassification(intent="update_inventory"),
            InventoryUpdateExtraction(
                warehouse_code="WH01",
                warehouse_evidence="WH01",
                resource_code="FOOD",
                resource_evidence="food",
                quantity_change=120,
                quantity_evidence="120",
                transaction_type="restock",
                transaction_type_evidence="120 food",  # sloppy excerpt, cue "top up" is in message
            ),
        ]
    )

    reply, draft = process_turn("I want to restock my warehouse", None, extractor, db)
    assert draft["intent"] == "update_inventory"
    assert draft["data"]["transaction_type"] == "restock"
    assert "restock warehouse" in reply.lower()
    assert "transaction type" not in reply.lower()  # already known!
    assert "warehouse code" in reply.lower()
    assert "resource code" in reply.lower()
    assert "quantity to restock" in reply.lower()

    reply, draft = process_turn("WH01, 500 litres of water", draft, extractor, db)
    assert draft["status"] == "awaiting_confirmation"
    assert "Action: Restock warehouse inventory" in reply
    assert "+500" in reply

    reply, draft = process_turn("yes", draft, extractor, db)
    assert draft is None
    assert get_inventory("WH01", "WATER", db)["inventory"][0]["quantity_on_hand"] == 1500

    # New resource not previously stocked at WH01 (FOOD) using synonym "top up"
    reply, draft = process_turn("top up WH01 with 120 food", None, extractor, db)
    assert draft["status"] == "awaiting_confirmation"
    assert "Action: Restock warehouse inventory" in reply
    reply, draft = process_turn("yes", draft, extractor, db)
    assert draft is None
    assert get_inventory("WH01", "FOOD", db)["inventory"][0]["quantity_on_hand"] == 120

