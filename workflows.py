"""Deterministic slot-filling workflow engine with anti-hallucination verification."""

from __future__ import annotations

import json
import re
from typing import Any, Optional

from catalog import fetch_catalog_context
from config import DEFAULT_DB_PATH
from evidence import (
    TX_TYPE_SYNONYMS,
    excerpt_in_message,
    verify_catalog_entity_evidence,
    verify_code_token_evidence,
    verify_enum_evidence,
    verify_int_evidence,
    verify_text_evidence,
)
from llm import StructuredExtractor
from operations import (
    approve_allocation,
    check_allocation_feasibility,
    confirm_delivery,
    create_allocation,
    create_request,
    dispatch_allocation,
    get_inventory,
    get_pending_requests,
    get_request_details,
    get_transaction_history,
    list_allocations,
    list_resources,
    list_warehouses,
    register_resource,
    register_warehouse,
    reject_allocation,
    update_inventory,
    update_request_status,
)
from rbac import (
    ROLE_ADMIN,
    ROLE_SUPPLY_STATION_OFFICER,
    check_intent_permission,
    get_role_help_text,
)
from recommender import recommend_allocations
from schemas import (
    AllocationCodeExtraction,
    AllocationExtraction,
    AllocationQueryExtraction,
    DisasterRequestExtraction,
    IntentClassification,
    InventoryQueryExtraction,
    InventoryUpdateExtraction,
    RequestCodeExtraction,
    ResourceTypeExtraction,
    WarehouseExtraction,
)
from validation import (
    CUSTOM_CODE_PATTERN,
    VALID_PRIORITIES,
    VALID_TRANSACTION_TYPES,
    normalize_code,
    validate_allocation_status,
    validate_request_exists,
    validate_resource,
    validate_warehouse,
)

WRITE_INTENTS = frozenset(
    {
        "create_request",
        "register_warehouse",
        "register_resource",
        "update_inventory",
        "recommend_allocations",
        "create_allocation",
        "approve_allocation",
        "reject_allocation",
        "dispatch_allocation",
        "confirm_delivery",
        "update_request_status",
    }
)

READ_INTENTS = frozenset(
    {
        "view_inventory",
        "view_warehouses",
        "view_resources",
        "view_pending_requests",
        "view_request_details",
        "view_allocations",
        "view_transactions",
    }
)

_CONFIRM_PATTERN = re.compile(
    r"^\s*(yes|y|yeah|yep|accept|accepted|confirm|confirmed|proceed|go ahead|do it|save|save it|submit|approved?|ok|okay)[.!\s]*$",
    re.IGNORECASE,
)

_CANCEL_PATTERN = re.compile(
    r"^\s*(no|n|nope|cancel|abort|stop|discard|never ?mind|reset|forget it)[.!\s]*$",
    re.IGNORECASE,
)

_STRICT_EXTRACTION_RULES = """
STRICT EXTRACTION RULES:
1. Never invent, guess, estimate, or assume ANY value.
2. If a field is not explicitly stated in the LATEST USER MESSAGE, return null/None.
3. Do NOT infer priority from disaster severity (e.g. "severe flood" is NOT "critical").
4. Do NOT estimate people affected or resource quantities.
5. Every *_evidence field must be a SHORT, EXACT verbatim excerpt copied directly from the LATEST USER MESSAGE.
6. Never fabricate evidence.
7. Return null for optional codes unless the user explicitly provides a code.
""".strip()

HELP_TEXT = (
    "I can help you manage disaster relief operations without guessing missing details.\n"
    "You can:\n"
    "- View data: warehouses, resources, inventory, pending requests, request details, allocations, transactions\n"
    "- Create / register: warehouses, resources, disaster requests, resource allocations\n"
    "- Inventory: restock warehouses, record damage, or adjust stock\n"
    "- Allocations: ask me to recommend allocations for one request or all pending requests, then reply 'accept' to create them as 'proposed'\n"
    "- Workflow actions: approve, reject, or dispatch allocations; confirm deliveries; update request status\n\n"
    "Every change is verified directly against your messages and requires your explicit confirmation before saving."
)


def _new_draft(intent: str) -> dict[str, Any]:
    if intent == "create_request":
        data: dict[str, Any] = {
            "location_name": None,
            "people_affected": None,
            "priority": None,
            "items": [],  # verified {"resource_code": str, "quantity_required": int}
            "pending_items": [],  # resource_code mentioned without quantity
        }
    elif intent == "register_warehouse":
        data = {"warehouse_code": None, "warehouse_name": None, "location": None}
    elif intent == "register_resource":
        data = {
            "resource_code": None,
            "resource_name": None,
            "unit": None,
            "description": "",
        }
    elif intent == "update_inventory":
        data = {
            "warehouse_code": None,
            "resource_code": None,
            "quantity_change": None,
            "transaction_type": None,
            "notes": "",
        }
    elif intent == "create_allocation":
        data = {
            "request_code": None,
            "warehouse_code": None,
            "items": [],  # verified {"item_code": str, "quantity_allocated": int}
            "pending_items": [],  # item_code mentioned without quantity
            "notes": "",
        }
    elif intent == "recommend_allocations":
        data = {
            "request_code": None,
            "recommendations": [],
            "shortfalls": [],
            "routing_warnings": [],
        }
    elif intent in {
        "approve_allocation",
        "reject_allocation",
        "dispatch_allocation",
        "confirm_delivery",
    }:
        data = {"allocation_code": None}
    elif intent == "update_request_status":
        data = {"request_code": None}
    else:
        raise ValueError(f"Unsupported draft intent: {intent}")

    return {"intent": intent, "data": data, "status": "collecting"}


def _build_extraction_prompt(
    task: str,
    user_message: str,
    catalog: dict[str, Any],
    draft: Optional[dict[str, Any]] = None,
) -> str:
    relevant_catalog = {
        "warehouses": [
            {
                "warehouse_code": w["warehouse_code"],
                "warehouse_name": w["warehouse_name"],
                "location": w["location"],
            }
            for w in catalog["warehouses"]
        ],
        "resources": [
            {
                "resource_code": r["resource_code"],
                "resource_name": r["resource_name"],
                "unit": r["unit"],
            }
            for r in catalog["resources"]
        ],
        "requests": [
            {
                "request_code": r["request_code"],
                "location_name": r["location_name"],
                "status": r["status"],
            }
            for r in catalog["requests"]
        ],
        "request_items": [
            {
                "item_code": i["item_code"],
                "request_code": i["request_code"],
                "resource_code": i["resource_code"],
                "resource_name": i["resource_name"],
                "remaining": i["quantity_required"] - i["quantity_delivered"],
            }
            for i in catalog["request_items"]
        ],
        "allocations": [
            {
                "allocation_code": a["allocation_code"],
                "request_code": a["request_code"],
                "warehouse_code": a["warehouse_code"],
                "status": a["status"],
            }
            for a in catalog["allocations"]
        ],
    }
    draft_block = (
        f"\nCURRENT DRAFT (context only — do NOT copy values into output unless repeated in LATEST USER MESSAGE):\n"
        f"{json.dumps(draft['data'], indent=2)}\n"
        if draft
        else ""
    )
    return (
        f"Task: {task}\n\n"
        f"{_STRICT_EXTRACTION_RULES}\n\n"
        f"LIVE DATABASE CATALOG:\n{json.dumps(relevant_catalog, indent=2)}\n"
        f"{draft_block}\n"
        f"LATEST USER MESSAGE:\n{user_message}"
    )


_INTENT_GUIDE = """
INTENT DEFINITIONS:
- restock_warehouse: Add/restock/replenish/refill/top up/receive stock in an existing warehouse.
- update_inventory: Record damage/loss/spoilage, make a stock adjustment/recount, or update inventory at an existing warehouse.
- register_warehouse: Create/register a brand-new warehouse location (NOT for restocking an existing warehouse).
- register_resource: Create/register a brand-new resource type in the catalog (e.g. blankets, tents).
- create_request: A disaster-affected location requesting relief supplies (with people affected and priority).
- recommend_allocations: Ask the assistant to automatically recommend/suggest/plan allocations (for one specific request OR for all pending requests) based on available stock.
- create_allocation: Manually propose sending specific stock from a specified warehouse to fulfill a disaster request.
- approve_allocation: Approve a proposed allocation (reserves stock).
- reject_allocation: Reject a proposed allocation.
- dispatch_allocation: Dispatch an approved allocation.
- confirm_delivery: Confirm delivery of a dispatched allocation.
- update_request_status: Recalculate status of a disaster request.
- view_inventory / view_warehouses / view_resources / view_pending_requests / view_request_details / view_allocations / view_transactions: Read-only queries.
- confirm: Clearly agreeing to proceed/save a pending confirmation.
- cancel: Clearly aborting/discarding the current action.
- help: Asking what the assistant can do.
- other: Anything else (or short follow-up values answering an active draft).
""".strip()


def _has_tx_type_cue(tx_type: str, text: str) -> bool:
    """Return True iff text contains an explicit keyword/synonym for tx_type."""
    text_lower = text.casefold()
    if re.search(rf"\b{re.escape(tx_type.casefold())}\b", text_lower):
        return True
    for syn in TX_TYPE_SYNONYMS.get(tx_type, ()):
        if re.search(rf"\b{re.escape(syn.casefold())}\b", text_lower):
            return True
    return False


def _classify_intent(
    extractor: StructuredExtractor,
    user_message: str,
    draft: Optional[dict[str, Any]],
) -> str:
    draft_hint = (
        f"The user currently has an active '{draft['intent']}' draft (status: {draft['status']}). "
        "If the latest message is providing/correcting details for that draft, return that same intent. "
        "If the user is asking to inspect/view data, return the appropriate view_* intent. "
        "Only return a different write intent if the user explicitly asks to start a different action."
        if draft
        else "There is no active draft."
    )
    prompt = (
        "Classify the user's primary intent for a disaster relief management assistant.\n"
        f"{draft_hint}\n\n"
        f"{_INTENT_GUIDE}\n"
        f"\nLATEST USER MESSAGE:\n{user_message}"
    )
    result = extractor.extract(IntentClassification, prompt)
    return result.intent


# ============================================================
# PER-WORKFLOW EXTRACTION & VERIFICATION
# ============================================================


def _merge_request_extraction(
    extractor: StructuredExtractor,
    user_message: str,
    draft: dict[str, Any],
    catalog: dict[str, Any],
) -> list[str]:
    notes: list[str] = []
    data = draft["data"]
    prompt = _build_extraction_prompt(
        "Extract disaster request details explicitly stated in the latest user message.",
        user_message,
        catalog,
        draft,
    )
    ext = extractor.extract(DisasterRequestExtraction, prompt)

    if ext.location_name is not None:
        if verify_text_evidence(ext.location_name, ext.location_evidence, user_message):
            data["location_name"] = ext.location_name.strip()
        else:
            notes.append("I couldn't verify the location directly from your message, so I left it blank.")

    if ext.people_affected is not None:
        if (
            ext.people_affected > 0
            and verify_int_evidence(ext.people_affected, ext.people_evidence, user_message)
        ):
            data["people_affected"] = ext.people_affected
        else:
            notes.append("I couldn't verify the number of people affected directly from your message.")

    if ext.priority is not None:
        if verify_enum_evidence(
            ext.priority, ext.priority_evidence, user_message, VALID_PRIORITIES, synonyms=None
        ):
            data["priority"] = ext.priority.strip().lower()
        else:
            notes.append(
                "Priority wasn't stated explicitly as critical, high, medium, or low, so I didn't assume it."
            )

    existing_items = {i["resource_code"]: i["quantity_required"] for i in data["items"]}
    pending_codes = set(data["pending_items"])
    res_map = {r["resource_code"].upper(): r for r in catalog["resources"]}

    for item in ext.items:
        code = normalize_code(item.resource_code) if item.resource_code else ""
        if not code:
            mentioned = item.resource_name_mentioned or item.resource_evidence or "an item"
            notes.append(
                f"'{mentioned}' isn't matched to a registered resource type. "
                "Please use a registered resource (or ask me to register it first)."
            )
            continue

        if not verify_catalog_entity_evidence(
            code,
            item.resource_evidence,
            user_message,
            catalog["resources"],
            "resource_code",
            ("resource_name",),
        ):
            label = item.resource_name_mentioned or item.resource_evidence or code
            notes.append(
                f"I couldn't match '{label}' to a registered resource type without guessing."
            )
            continue

        if item.quantity_required is None:
            if code not in existing_items:
                pending_codes.add(code)
            continue

        if item.quantity_required > 0 and verify_int_evidence(
            item.quantity_required, item.quantity_evidence, user_message
        ):
            existing_items[code] = item.quantity_required
            pending_codes.discard(code)
        else:
            unit = res_map[code]["unit"] if code in res_map else "units"
            notes.append(
                f"I couldn't verify the quantity for {code} ({unit}) directly from your message."
            )
            if code not in existing_items:
                pending_codes.add(code)

    data["items"] = [
        {"resource_code": code, "quantity_required": qty}
        for code, qty in existing_items.items()
    ]
    data["pending_items"] = sorted(pending_codes)
    return notes


def _merge_warehouse_extraction(
    extractor: StructuredExtractor,
    user_message: str,
    draft: dict[str, Any],
    catalog: dict[str, Any],
) -> list[str]:
    notes: list[str] = []
    data = draft["data"]
    prompt = _build_extraction_prompt(
        "Extract warehouse registration fields explicitly stated in the latest user message.",
        user_message,
        catalog,
        draft,
    )
    ext = extractor.extract(WarehouseExtraction, prompt)

    if ext.warehouse_code is not None:
        code = normalize_code(ext.warehouse_code)
        if verify_code_token_evidence(code, ext.warehouse_code_evidence, user_message):
            if CUSTOM_CODE_PATTERN.match(code):
                data["warehouse_code"] = code
            else:
                notes.append(f"Warehouse code '{code}' must be 1-6 alphanumeric characters.")
        else:
            notes.append("I couldn't verify a custom warehouse code in your message (it will auto-generate if omitted).")

    if ext.warehouse_name is not None:
        if verify_text_evidence(ext.warehouse_name, ext.warehouse_name_evidence, user_message):
            data["warehouse_name"] = ext.warehouse_name.strip()
        else:
            notes.append("I couldn't verify the warehouse name directly from your message.")

    if ext.location is not None:
        if verify_text_evidence(ext.location, ext.location_evidence, user_message):
            data["location"] = ext.location.strip()
        else:
            notes.append("I couldn't verify the warehouse location directly from your message.")

    return notes


def _merge_resource_extraction(
    extractor: StructuredExtractor,
    user_message: str,
    draft: dict[str, Any],
    catalog: dict[str, Any],
) -> list[str]:
    notes: list[str] = []
    data = draft["data"]
    prompt = _build_extraction_prompt(
        "Extract resource type registration fields explicitly stated in the latest user message.",
        user_message,
        catalog,
        draft,
    )
    ext = extractor.extract(ResourceTypeExtraction, prompt)

    if ext.resource_code is not None:
        code = normalize_code(ext.resource_code)
        if verify_code_token_evidence(code, ext.resource_code_evidence, user_message):
            if CUSTOM_CODE_PATTERN.match(code):
                data["resource_code"] = code
            else:
                notes.append(f"Resource code '{code}' must be 1-6 alphanumeric characters.")
        else:
            notes.append("I couldn't verify a custom resource code in your message (it will auto-generate if omitted).")

    if ext.resource_name is not None:
        if verify_text_evidence(ext.resource_name, ext.resource_name_evidence, user_message):
            data["resource_name"] = ext.resource_name.strip()
        else:
            notes.append("I couldn't verify the resource name directly from your message.")

    if ext.unit is not None:
        if verify_text_evidence(ext.unit, ext.unit_evidence, user_message):
            data["unit"] = ext.unit.strip()
        else:
            notes.append("I couldn't verify the unit of measurement directly from your message.")

    if ext.description is not None and ext.description.strip():
        if excerpt_in_message(ext.description_evidence, user_message):
            data["description"] = ext.description.strip()

    return notes


def _merge_inventory_update_extraction(
    extractor: StructuredExtractor,
    user_message: str,
    draft: dict[str, Any],
    catalog: dict[str, Any],
) -> list[str]:
    notes: list[str] = []
    data = draft["data"]
    prompt = _build_extraction_prompt(
        "Extract inventory update details (warehouse, resource, quantity_change, transaction_type, optional notes).",
        user_message,
        catalog,
        draft,
    )
    ext = extractor.extract(InventoryUpdateExtraction, prompt)

    if ext.warehouse_code is not None:
        if verify_catalog_entity_evidence(
            ext.warehouse_code,
            ext.warehouse_evidence,
            user_message,
            catalog["warehouses"],
            "warehouse_code",
            ("warehouse_name", "location"),
        ):
            data["warehouse_code"] = normalize_code(ext.warehouse_code)
        else:
            notes.append("I couldn't verify that warehouse against registered warehouses.")

    if ext.resource_code is not None:
        if verify_catalog_entity_evidence(
            ext.resource_code,
            ext.resource_evidence,
            user_message,
            catalog["resources"],
            "resource_code",
            ("resource_name",),
        ):
            data["resource_code"] = normalize_code(ext.resource_code)
        else:
            notes.append("I couldn't verify that resource against registered resource types.")

    if ext.transaction_type is not None:
        tx_cand = ext.transaction_type.strip().lower()
        if verify_enum_evidence(
            tx_cand,
            ext.transaction_type_evidence,
            user_message,
            VALID_TRANSACTION_TYPES,
            synonyms=TX_TYPE_SYNONYMS,
        ) or (tx_cand in VALID_TRANSACTION_TYPES and _has_tx_type_cue(tx_cand, user_message)):
            data["transaction_type"] = tx_cand
        else:
            notes.append(
                "I couldn't verify the transaction type (restock, damage, or adjustment) from your message."
            )
    elif data.get("transaction_type") is None:
        matched_types = [cand for cand in VALID_TRANSACTION_TYPES if _has_tx_type_cue(cand, user_message)]
        if len(matched_types) == 1:
            data["transaction_type"] = matched_types[0]

    if ext.quantity_change is not None:
        allow_signed = data.get("transaction_type") in ("damage", "adjustment") or (
            ext.transaction_type in ("damage", "adjustment")
        )
        if ext.quantity_change != 0 and verify_int_evidence(
            ext.quantity_change,
            ext.quantity_evidence,
            user_message,
            allow_signed_magnitude=allow_signed,
        ):
            data["quantity_change"] = ext.quantity_change
        else:
            notes.append("I couldn't verify the exact quantity change directly from your message.")

    if ext.notes is not None and ext.notes.strip():
        if excerpt_in_message(ext.notes_evidence, user_message):
            data["notes"] = ext.notes.strip()

    return notes


def _merge_allocation_extraction(
    extractor: StructuredExtractor,
    user_message: str,
    draft: dict[str, Any],
    catalog: dict[str, Any],
) -> list[str]:
    notes: list[str] = []
    data = draft["data"]
    prompt = _build_extraction_prompt(
        "Extract allocation creation details (request_code, warehouse_code, items with item_code or resource_code and quantity_allocated, optional notes).",
        user_message,
        catalog,
        draft,
    )
    ext = extractor.extract(AllocationExtraction, prompt)

    if ext.request_code is not None:
        req_code = normalize_code(ext.request_code)
        if verify_catalog_entity_evidence(
            req_code,
            ext.request_evidence,
            user_message,
            catalog["requests"],
            "request_code",
            ("location_name",),
        ):
            if data["request_code"] and data["request_code"] != req_code:
                data["items"] = []
                data["pending_items"] = []
            data["request_code"] = req_code
        else:
            notes.append("I couldn't verify that request code against existing requests.")

    if ext.warehouse_code is not None:
        if verify_catalog_entity_evidence(
            ext.warehouse_code,
            ext.warehouse_evidence,
            user_message,
            catalog["warehouses"],
            "warehouse_code",
            ("warehouse_name", "location"),
        ):
            data["warehouse_code"] = normalize_code(ext.warehouse_code)
        else:
            notes.append("I couldn't verify that warehouse against registered warehouses.")

    req_items_for_req = (
        [i for i in catalog["request_items"] if i["request_code"] == data["request_code"]]
        if data["request_code"]
        else catalog["request_items"]
    )
    existing_items = {i["item_code"]: i["quantity_allocated"] for i in data["items"]}
    pending_items = set(data["pending_items"])

    for item in ext.items:
        resolved_item_code: Optional[str] = None
        if item.item_code:
            cand = normalize_code(item.item_code)
            if verify_catalog_entity_evidence(
                cand,
                item.item_evidence,
                user_message,
                req_items_for_req,
                "item_code",
                ("resource_name",),
            ):
                resolved_item_code = cand
        elif item.resource_code and data["request_code"]:
            res_code = normalize_code(item.resource_code)
            matching_req_items = [
                ri for ri in req_items_for_req if ri["resource_code"] == res_code
            ]
            if len(matching_req_items) == 1 and verify_catalog_entity_evidence(
                res_code,
                item.item_evidence,
                user_message,
                catalog["resources"],
                "resource_code",
                ("resource_name",),
            ):
                resolved_item_code = matching_req_items[0]["item_code"]

        if resolved_item_code is None:
            notes.append(
                "I couldn't uniquely match an allocation item to a request item code in your message."
            )
            continue

        if item.quantity_allocated is None:
            if resolved_item_code not in existing_items:
                pending_items.add(resolved_item_code)
            continue

        if item.quantity_allocated > 0 and verify_int_evidence(
            item.quantity_allocated, item.quantity_evidence, user_message
        ):
            existing_items[resolved_item_code] = item.quantity_allocated
            pending_items.discard(resolved_item_code)
        else:
            notes.append(
                f"I couldn't verify the allocation quantity for {resolved_item_code} directly from your message."
            )
            if resolved_item_code not in existing_items:
                pending_items.add(resolved_item_code)

    data["items"] = [
        {"item_code": ic, "quantity_allocated": qty} for ic, qty in existing_items.items()
    ]
    data["pending_items"] = sorted(pending_items)

    if ext.notes is not None and ext.notes.strip():
        if excerpt_in_message(ext.notes_evidence, user_message):
            data["notes"] = ext.notes.strip()

    return notes


def _merge_allocation_code_extraction(
    extractor: StructuredExtractor,
    user_message: str,
    draft: dict[str, Any],
    catalog: dict[str, Any],
) -> list[str]:
    notes: list[str] = []
    prompt = _build_extraction_prompt(
        "Extract the allocation_code explicitly stated in the latest user message.",
        user_message,
        catalog,
        draft,
    )
    ext = extractor.extract(AllocationCodeExtraction, prompt)
    if ext.allocation_code is not None:
        code = normalize_code(ext.allocation_code)
        if verify_catalog_entity_evidence(
            code,
            ext.allocation_evidence,
            user_message,
            catalog["allocations"],
            "allocation_code",
            (),
        ):
            draft["data"]["allocation_code"] = code
        else:
            notes.append(f"I couldn't verify allocation code '{code}' against existing allocations.")
    return notes


def _merge_request_code_extraction(
    extractor: StructuredExtractor,
    user_message: str,
    draft: dict[str, Any],
    catalog: dict[str, Any],
) -> list[str]:
    notes: list[str] = []
    prompt = _build_extraction_prompt(
        "Extract the request_code explicitly stated in the latest user message.",
        user_message,
        catalog,
        draft,
    )
    ext = extractor.extract(RequestCodeExtraction, prompt)
    if ext.request_code is not None:
        code = normalize_code(ext.request_code)
        if verify_catalog_entity_evidence(
            code,
            ext.request_evidence,
            user_message,
            catalog["requests"],
            "request_code",
            ("location_name",),
        ):
            draft["data"]["request_code"] = code
        else:
            notes.append(f"I couldn't verify request code '{code}' against existing requests.")
    return notes


def _merge_into_draft(
    extractor: StructuredExtractor,
    user_message: str,
    draft: dict[str, Any],
    catalog: dict[str, Any],
) -> list[str]:
    intent = draft["intent"]
    if intent == "create_request":
        return _merge_request_extraction(extractor, user_message, draft, catalog)
    if intent == "register_warehouse":
        return _merge_warehouse_extraction(extractor, user_message, draft, catalog)
    if intent == "register_resource":
        return _merge_resource_extraction(extractor, user_message, draft, catalog)
    if intent == "update_inventory":
        return _merge_inventory_update_extraction(extractor, user_message, draft, catalog)
    if intent == "create_allocation":
        return _merge_allocation_extraction(extractor, user_message, draft, catalog)
    if intent in {
        "approve_allocation",
        "reject_allocation",
        "dispatch_allocation",
        "confirm_delivery",
    }:
        return _merge_allocation_code_extraction(extractor, user_message, draft, catalog)
    if intent == "update_request_status":
        return _merge_request_code_extraction(extractor, user_message, draft, catalog)
    return []


# ============================================================
# MISSING FIELDS, PRE-FLIGHT CHECKS & SUMMARIES
# ============================================================


def get_missing_fields(draft: dict[str, Any], catalog: dict[str, Any]) -> list[str]:
    intent = draft["intent"]
    data = draft["data"]
    missing: list[str] = []

    if intent == "create_request":
        if not data["location_name"]:
            missing.append("affected location name")
        if data["people_affected"] is None:
            missing.append("number of people affected (positive integer)")
        if not data["priority"]:
            missing.append("priority (critical, high, medium, or low)")
        if not data["items"] and not data["pending_items"]:
            available = ", ".join(
                f"{r['resource_code']} ({r['resource_name']}, {r['unit']})"
                for r in catalog["resources"]
            )
            hint = f" — available: {available}" if available else " (no resources registered yet)"
            missing.append(f"at least one required resource and quantity{hint}")
        res_map = {r["resource_code"]: r for r in catalog["resources"]}
        for code in data["pending_items"]:
            unit = res_map[code]["unit"] if code in res_map else "units"
            missing.append(f"quantity required for {code} ({unit})")

    elif intent == "register_warehouse":
        if not data["warehouse_name"]:
            missing.append("warehouse name")
        if not data["location"]:
            missing.append("warehouse location")

    elif intent == "register_resource":
        if not data["resource_name"]:
            missing.append("resource name")
        if not data["unit"]:
            missing.append("unit of measurement (e.g. litres, packets, units)")

    elif intent == "update_inventory":
        if not data["warehouse_code"]:
            wh_list = ", ".join(
                f"{w['warehouse_code']} ({w['warehouse_name']})" for w in catalog["warehouses"]
            )
            missing.append(f"warehouse code{f' (available: {wh_list})' if wh_list else ''}")
        if not data["resource_code"]:
            res_list = ", ".join(
                f"{r['resource_code']} ({r['resource_name']})" for r in catalog["resources"]
            )
            missing.append(f"resource code{f' (available: {res_list})' if res_list else ''}")
        if not data["transaction_type"]:
            missing.append("transaction type (restock, damage, or adjustment)")
        if data["quantity_change"] is None:
            if data.get("transaction_type") == "restock":
                missing.append("quantity to restock (positive integer)")
            elif data.get("transaction_type") == "damage":
                missing.append("damaged quantity (negative integer, e.g. -20)")
            else:
                missing.append("quantity change (positive for restock, negative for damage)")

    elif intent == "create_allocation":
        if not data["request_code"]:
            req_list = ", ".join(
                f"{r['request_code']} ({r['location_name']})"
                for r in catalog["requests"]
                if r["status"] != "fulfilled"
            )
            missing.append(f"request code{f' (open: {req_list})' if req_list else ''}")
        if not data["warehouse_code"]:
            wh_list = ", ".join(
                f"{w['warehouse_code']} ({w['warehouse_name']})" for w in catalog["warehouses"]
            )
            missing.append(f"warehouse code{f' (available: {wh_list})' if wh_list else ''}")
        if not data["items"] and not data["pending_items"]:
            if data["request_code"]:
                items = [
                    f"{i['item_code']} ({i['resource_code']}, remaining: {i['quantity_required'] - i['quantity_delivered']})"
                    for i in catalog["request_items"]
                    if i["request_code"] == data["request_code"]
                ]
                hint = f" (items: {', '.join(items)})" if items else ""
            else:
                hint = ""
            missing.append(f"item(s) and quantities to allocate{hint}")
        for ic in data["pending_items"]:
            missing.append(f"quantity to allocate for request item {ic}")

    elif intent in {
        "approve_allocation",
        "reject_allocation",
        "dispatch_allocation",
        "confirm_delivery",
    }:
        if not data["allocation_code"]:
            expected = {
                "approve_allocation": "proposed",
                "reject_allocation": "proposed",
                "dispatch_allocation": "approved",
                "confirm_delivery": "dispatched",
            }[intent]
            matching = ", ".join(
                a["allocation_code"] for a in catalog["allocations"] if a["status"] == expected
            )
            hint = f" ({expected}: {matching})" if matching else f" (none currently {expected})"
            missing.append(f"allocation code{hint}")

    elif intent == "update_request_status":
        if not data["request_code"]:
            missing.append("request code")

    return missing


def _preflight_validate(draft: dict[str, Any], db_path: str) -> list[str]:
    intent = draft["intent"]
    data = draft["data"]

    if intent == "register_warehouse":
        return validate_warehouse(
            data["warehouse_code"], data["warehouse_name"], data["location"], db_path
        )
    if intent == "register_resource":
        return validate_resource(
            data["resource_code"],
            data["resource_name"],
            data["unit"],
            data["description"],
            db_path,
        )
    if intent == "update_inventory":
        tx_type = data["transaction_type"]
        qty = data["quantity_change"]
        if tx_type == "restock" and qty <= 0:
            return ["Restock quantity must be positive."]
        if tx_type == "damage" and qty >= 0:
            return ["Damage quantity must be negative (e.g. -20)."]
        return []
    if intent == "create_allocation":
        return check_allocation_feasibility(
            data["request_code"], data["warehouse_code"], data["items"], db_path
        )
    if intent in {"approve_allocation", "reject_allocation"}:
        err = validate_allocation_status(data["allocation_code"], "proposed", db_path)
        return [err] if err else []
    if intent == "dispatch_allocation":
        err = validate_allocation_status(data["allocation_code"], "approved", db_path)
        return [err] if err else []
    if intent == "confirm_delivery":
        err = validate_allocation_status(data["allocation_code"], "dispatched", db_path)
        return [err] if err else []
    if intent == "update_request_status":
        err = validate_request_exists(data["request_code"], db_path)
        return [err] if err else []
    return []


def format_confirmation_summary(draft: dict[str, Any], catalog: dict[str, Any]) -> str:
    intent = draft["intent"]
    data = draft["data"]
    res_map = {r["resource_code"]: r for r in catalog["resources"]}
    lines: list[str] = ["Please confirm this action before I save it:"]

    if intent == "create_request":
        lines.append("Action: Create disaster relief request")
        lines.append(f"- Request code: (auto-generated on save)")
        lines.append(f"- Location: {data['location_name']}")
        lines.append(f"- People affected: {data['people_affected']}")
        lines.append(f"- Priority: {data['priority']}")
        lines.append("- Requested resources:")
        for item in data["items"]:
            info = res_map.get(item["resource_code"], {})
            unit = info.get("unit", "units")
            name = info.get("resource_name", item["resource_code"])
            lines.append(f"  - {item['resource_code']} ({name}): {item['quantity_required']} {unit}")

    elif intent == "register_warehouse":
        lines.append("Action: Register warehouse")
        lines.append(
            f"- Warehouse code: {data['warehouse_code'] or '(auto-generated on save)'}"
        )
        lines.append(f"- Name: {data['warehouse_name']}")
        lines.append(f"- Location: {data['location']}")

    elif intent == "register_resource":
        lines.append("Action: Register resource type")
        lines.append(
            f"- Resource code: {data['resource_code'] or '(auto-generated on save)'}"
        )
        lines.append(f"- Name: {data['resource_name']}")
        lines.append(f"- Unit: {data['unit']}")
        if data["description"]:
            lines.append(f"- Description: {data['description']}")

    elif intent == "update_inventory":
        if data["transaction_type"] == "restock":
            lines.append("Action: Restock warehouse inventory")
        else:
            lines.append("Action: Update inventory")
        lines.append(f"- Warehouse: {data['warehouse_code']}")
        lines.append(f"- Resource: {data['resource_code']}")
        lines.append(f"- Transaction type: {data['transaction_type']}")
        lines.append(f"- Quantity change: {data['quantity_change']:+d}")
        if data["notes"]:
            lines.append(f"- Notes: {data['notes']}")

    elif intent == "recommend_allocations":
        recs = data.get("recommendations", [])
        shortfalls = data.get("shortfalls", [])
        routing_warnings = data.get("routing_warnings", [])
        scope = (
            f"request {data['request_code']}"
            if data.get("request_code")
            else "all open requests (priority order, closest warehouse by road first)"
        )
        lines = [f"Recommended allocation plan for {scope} (will be created with status 'proposed'):"]
        for idx, rec in enumerate(recs, start=1):
            lines.append(
                f"\n{idx}. Request {rec['request_code']} — {rec['location_name']} "
                f"(priority: {rec['priority']}, {rec['people_affected']} people)"
            )
            if rec.get("distance_km") is not None:
                dur = f", ~{rec['duration_minutes']:.0f} min" if rec.get("duration_minutes") is not None else ""
                src = rec.get("distance_source") or "cached"
                dist_str = f" — {rec['distance_km']:.2f} km by road{dur} ({src})"
            else:
                dist_str = " — road distance unavailable"
            lines.append(
                f"   Source warehouse: {rec['warehouse_code']} ({rec['warehouse_name']}){dist_str}"
            )
            for item in rec["items"]:
                lines.append(
                    f"   - {item['item_code']}: {item['resource_code']} ({item['resource_name']}) "
                    f"— {item['quantity_allocated']} {item['unit']}"
                )
            lines.append(f"   Reason: {rec['reason']}")
        if shortfalls:
            lines.append("\nUnfulfilled shortfalls (insufficient available stock):")
            for sf in shortfalls:
                lines.append(
                    f"- {sf['request_code']} ({sf['location_name']}): "
                    f"{sf['unfulfilled_quantity']} {sf['unit']} of {sf['resource_code']} ({sf['resource_name']})"
                )
        if routing_warnings:
            lines.append("\nWARNING — Some road distances could not be verified (fallback may pick a farther warehouse):")
            for w in routing_warnings:
                lines.append(f"- {w}")
            lines.append("Fix coordinates/locations or set manual road distances in Distances & Routing for accurate closest-first routing.")
        lines.append("\nReply 'accept' or 'yes' to create these proposed allocation(s), or 'cancel' to discard.")
        return "\n".join(lines)

    elif intent == "create_allocation":
        lines.append("Action: Propose resource allocation (status will be 'proposed')")
        lines.append(f"- Allocation code: (auto-generated on save)")
        lines.append(f"- Request: {data['request_code']}")
        lines.append(f"- Warehouse: {data['warehouse_code']}")
        lines.append("- Items:")
        for item in data["items"]:
            lines.append(f"  - {item['item_code']}: {item['quantity_allocated']}")
        if data["notes"]:
            lines.append(f"- Notes: {data['notes']}")

    elif intent == "approve_allocation":
        lines.append(f"Action: Approve allocation {data['allocation_code']} (reserves stock)")
    elif intent == "reject_allocation":
        lines.append(f"Action: Reject allocation {data['allocation_code']}")
    elif intent == "dispatch_allocation":
        lines.append(
            f"Action: Dispatch allocation {data['allocation_code']} (deducts on-hand & reserved stock)"
        )
    elif intent == "confirm_delivery":
        lines.append(
            f"Action: Confirm delivery of allocation {data['allocation_code']} (updates request delivered totals)"
        )
    elif intent == "update_request_status":
        lines.append(f"Action: Recalculate status for request {data['request_code']}")

    lines.append("Reply 'yes' to confirm, 'cancel' to discard, or send a correction.")
    return "\n".join(lines)


def _format_missing_prompt(
    draft: dict[str, Any],
    missing: list[str],
    notes: list[str],
) -> str:
    if draft["intent"] == "update_inventory" and draft["data"].get("transaction_type") == "restock":
        label = "restock warehouse"
    else:
        label = draft["intent"].replace("_", " ")
    parts: list[str] = []
    if notes:
        parts.extend(notes)
    parts.append(f"Before I can proceed with '{label}', I still need:")
    for field in missing:
        parts.append(f"- {field}")
    parts.append("Please provide these details (or type 'cancel' to abort).")
    return "\n".join(parts)


def _execute_draft(
    draft: dict[str, Any],
    db_path: str,
    actor_role: Optional[str] = None,
) -> dict[str, Any]:
    intent = draft["intent"]
    data = draft["data"]

    if intent == "create_request":
        return create_request(
            location_name=data["location_name"],
            people_affected=data["people_affected"],
            priority=data["priority"],
            items=data["items"],
            db_path=db_path,
            actor_role=actor_role,
        )
    if intent == "register_warehouse":
        return register_warehouse(
            warehouse_name=data["warehouse_name"],
            location=data["location"],
            warehouse_code=data["warehouse_code"],
            db_path=db_path,
        )
    if intent == "register_resource":
        return register_resource(
            resource_name=data["resource_name"],
            unit=data["unit"],
            resource_code=data["resource_code"],
            description=data["description"],
            db_path=db_path,
        )
    if intent == "update_inventory":
        return update_inventory(
            warehouse_code=data["warehouse_code"],
            resource_code=data["resource_code"],
            quantity_change=data["quantity_change"],
            transaction_type=data["transaction_type"],
            notes=data["notes"],
            db_path=db_path,
        )
    if intent == "recommend_allocations":
        recs = data.get("recommendations", [])
        if not recs:
            return {
                "success": False,
                "message": "No allocation recommendations available to save.",
                "errors": ["empty_recommendations"],
            }
        created: list[str] = []
        failures: list[str] = []
        for rec in recs:
            items_payload = [
                {
                    "item_code": item["item_code"],
                    "quantity_allocated": item["quantity_allocated"],
                }
                for item in rec["items"]
            ]
            res = create_allocation(
                request_code=rec["request_code"],
                warehouse_code=rec["warehouse_code"],
                items=items_payload,
                notes=rec["notes"],
                db_path=db_path,
            )
            if res["success"]:
                created.append(
                    f"{res['allocation_code']} (req {rec['request_code']} <- {rec['warehouse_code']}, status: 'proposed')"
                )
            else:
                failures.append(
                    f"req {rec['request_code']} <- {rec['warehouse_code']}: {res['message']}"
                )
        if not created:
            return {
                "success": False,
                "message": "Could not create recommended allocations: " + "; ".join(failures),
                "errors": failures,
            }
        msg_lines = [f"Created {len(created)} proposed allocation(s):"]
        for c in created:
            msg_lines.append(f"- {c}")
        if failures:
            msg_lines.append("Some recommendations could not be saved:")
            for f in failures:
                msg_lines.append(f"- {f}")
        msg_lines.append("Use 'approve <allocation_code>' when you are ready to reserve stock.")
        return {
            "success": True,
            "message": "\n".join(msg_lines),
            "errors": failures,
            "created_count": len(created),
        }

    if intent == "create_allocation":
        return create_allocation(
            request_code=data["request_code"],
            warehouse_code=data["warehouse_code"],
            items=data["items"],
            notes=data["notes"],
            db_path=db_path,
        )
    if intent == "approve_allocation":
        return approve_allocation(data["allocation_code"], db_path=db_path)
    if intent == "reject_allocation":
        return reject_allocation(data["allocation_code"], db_path=db_path)
    if intent == "dispatch_allocation":
        return dispatch_allocation(data["allocation_code"], db_path=db_path)
    if intent == "confirm_delivery":
        return confirm_delivery(data["allocation_code"], db_path=db_path)
    if intent == "update_request_status":
        return update_request_status(data["request_code"], db_path=db_path)
    return {"success": False, "message": f"Unsupported action '{intent}'.", "errors": [intent]}


# ============================================================
# READ-ONLY QUERY HANDLERS
# ============================================================


def _same_station(a: Optional[str], b: Optional[str]) -> bool:
    if not a or not b:
        return False
    return a.strip().casefold() == b.strip().casefold()


def _scope_catalog_for_user(
    catalog: dict[str, Any],
    user: Optional[dict[str, Any]],
) -> dict[str, Any]:
    """Filter catalog context according to the authenticated user's role & station."""
    if not user or user.get("role") != ROLE_SUPPLY_STATION_OFFICER:
        return catalog

    station = user.get("station_name")
    allowed_requests = [
        r for r in catalog["requests"] if _same_station(r.get("location_name"), station)
    ]
    allowed_req_codes = {r["request_code"] for r in allowed_requests}
    allowed_items = [
        i for i in catalog["request_items"] if i["request_code"] in allowed_req_codes
    ]
    allowed_allocs = [
        a for a in catalog["allocations"] if a["request_code"] in allowed_req_codes
    ]
    return {
        "warehouses": [],
        "resources": catalog["resources"],
        "requests": allowed_requests,
        "request_items": allowed_items,
        "allocations": allowed_allocs,
    }


def _allocation_belongs_to_station(
    allocation_code: str,
    station_name: str,
    catalog: dict[str, Any],
) -> bool:
    """Return True iff allocation_code belongs to a request for station_name."""
    code = normalize_code(allocation_code)
    req_codes_for_station = {
        r["request_code"]
        for r in catalog["requests"]
        if _same_station(r.get("location_name"), station_name)
    }
    return any(
        a["allocation_code"] == code and a["request_code"] in req_codes_for_station
        for a in catalog["allocations"]
    )


def _handle_read_intent(
    intent: str,
    extractor: StructuredExtractor,
    user_message: str,
    catalog: dict[str, Any],
    db_path: str,
    user: Optional[dict[str, Any]] = None,
) -> str:
    is_station_officer = bool(user and user.get("role") == ROLE_SUPPLY_STATION_OFFICER)
    station_name = user.get("station_name") if is_station_officer else None
    if intent == "view_warehouses":
        res = list_warehouses(db_path)
        rows = res.get("warehouses", [])
        if not rows:
            return "No warehouses are registered yet."
        lines = ["Warehouses:"]
        for w in rows:
            state = "active" if w["is_active"] else "inactive"
            lines.append(f"- {w['warehouse_code']}: {w['warehouse_name']} ({w['location']}) [{state}]")
        return "\n".join(lines)

    if intent == "view_resources":
        res = list_resources(db_path)
        rows = res.get("resources", [])
        if not rows:
            return "No resource types are registered yet."
        lines = ["Resource types:"]
        for r in rows:
            desc = f" — {r['description']}" if r["description"] else ""
            lines.append(f"- {r['resource_code']}: {r['resource_name']} ({r['unit']}){desc}")
        return "\n".join(lines)

    if intent == "view_pending_requests":
        res = get_pending_requests(db_path)
        rows = res.get("requests", [])
        if is_station_officer:
            rows = [r for r in rows if _same_station(r["location_name"], station_name)]
        if not rows:
            return (
                f"No pending disaster requests for station '{station_name}'."
                if is_station_officer
                else "No pending disaster requests."
            )
        lines = ["Pending requests:"]
        for r in rows:
            lines.append(
                f"- {r['request_code']}: {r['location_name']} | "
                f"{r['people_affected']} people | priority: {r['priority']} | status: {r['status']}"
            )
        return "\n".join(lines)

    if intent == "view_request_details":
        ext = extractor.extract(
            RequestCodeExtraction,
            _build_extraction_prompt(
                "Extract the request_code whose details the user wants to view.",
                user_message,
                catalog,
            ),
        )
        code = None
        if ext.request_code and verify_catalog_entity_evidence(
            ext.request_code,
            ext.request_evidence,
            user_message,
            catalog["requests"],
            "request_code",
            ("location_name",),
        ):
            code = normalize_code(ext.request_code)
        if not code:
            open_codes = ", ".join(r["request_code"] for r in catalog["requests"]) or "none"
            return f"Which request code would you like details for? (Available: {open_codes})"
        res = get_request_details(code, db_path)
        if not res["success"]:
            return res["message"]
        req = res["request"]
        if is_station_officer and not _same_station(req["location_name"], station_name):
            return f"Permission denied: You can only view requests for station '{station_name}'."
        lines = [
            f"Request {req['request_code']} — {req['location_name']} "
            f"({req['people_affected']} people, priority: {req['priority']}, status: {req['status']}):"
        ]
        for i in res["items"]:
            lines.append(
                f"- {i['item_code']}: {i['resource_code']} ({i['resource_name']}) — "
                f"required: {i['quantity_required']} {i['unit']}, "
                f"delivered: {i['quantity_delivered']}, remaining: {i['remaining']}"
            )
        return "\n".join(lines)

    if intent in {"view_inventory", "view_transactions"}:
        ext = extractor.extract(
            InventoryQueryExtraction,
            _build_extraction_prompt(
                "Extract optional warehouse_code and resource_code filters explicitly mentioned.",
                user_message,
                catalog,
            ),
        )
        wh = (
            normalize_code(ext.warehouse_code)
            if ext.warehouse_code
            and verify_catalog_entity_evidence(
                ext.warehouse_code,
                ext.warehouse_evidence,
                user_message,
                catalog["warehouses"],
                "warehouse_code",
                ("warehouse_name", "location"),
            )
            else None
        )
        rc = (
            normalize_code(ext.resource_code)
            if ext.resource_code
            and verify_catalog_entity_evidence(
                ext.resource_code,
                ext.resource_evidence,
                user_message,
                catalog["resources"],
                "resource_code",
                ("resource_name",),
            )
            else None
        )

        if intent == "view_inventory":
            res = get_inventory(warehouse_code=wh, resource_code=rc, db_path=db_path)
            rows = res.get("inventory", [])
            if not rows:
                return "No matching inventory records found."
            lines = ["Inventory:"]
            for i in rows:
                lines.append(
                    f"- {i['warehouse_code']} ({i['warehouse_name']}) | "
                    f"{i['resource_code']} ({i['resource_name']}): "
                    f"on hand {i['quantity_on_hand']} {i['unit']}, "
                    f"reserved {i['quantity_reserved']}, available {i['available']}"
                )
            return "\n".join(lines)

        res = get_transaction_history(warehouse_code=wh, resource_code=rc, db_path=db_path)
        rows = res.get("transactions", [])
        if not rows:
            return "No matching inventory transactions found."
        lines = ["Recent transactions:"]
        for t in rows[:20]:
            alloc_part = f" [alloc {t['allocation_code']}]" if t["allocation_code"] else ""
            note_part = f" — {t['notes']}" if t["notes"] else ""
            lines.append(
                f"- {t['transaction_code']} ({t['timestamp']}): "
                f"{t['warehouse_code']} {t['resource_code']} {t['transaction_type']} "
                f"{t['quantity_change']:+d}{alloc_part}{note_part}"
            )
        return "\n".join(lines)

    if intent == "view_allocations":
        ext = extractor.extract(
            AllocationQueryExtraction,
            _build_extraction_prompt(
                "Extract optional allocation status and request_code filter explicitly mentioned.",
                user_message,
                catalog,
            ),
        )
        status = (
            ext.status.strip().lower()
            if ext.status
            and verify_enum_evidence(
                ext.status,
                ext.status_evidence,
                user_message,
                ("proposed", "approved", "rejected", "dispatched", "delivered"),
            )
            else None
        )
        req_code = (
            normalize_code(ext.request_code)
            if ext.request_code
            and verify_catalog_entity_evidence(
                ext.request_code,
                ext.request_evidence,
                user_message,
                catalog["requests"],
                "request_code",
                ("location_name",),
            )
            else None
        )
        res = list_allocations(status=status, request_code=req_code, db_path=db_path)
        rows = res.get("allocations", [])
        if is_station_officer:
            rows = [a for a in rows if _same_station(a["location_name"], station_name)]
        if not rows:
            return "No matching allocations found."
        lines = ["Allocations:"]
        for a in rows:
            items_str = ", ".join(
                f"{i['item_code']} ({i['resource_code']}): {i['quantity_allocated']} {i['unit']}"
                for i in a["items"]
            )
            lines.append(
                f"- {a['allocation_code']} [{a['status']}] | "
                f"req {a['request_code']} ({a['location_name']}) <- {a['warehouse_code']} | {items_str}"
            )
        return "\n".join(lines)

    return HELP_TEXT


# ============================================================
# MAIN TURN PROCESSOR (CALLED BY LANGGRAPH OR TESTS)
# ============================================================


def process_turn(
    user_message: str,
    draft: Optional[dict[str, Any]],
    extractor: StructuredExtractor,
    db_path: str = DEFAULT_DB_PATH,
    user: Optional[dict[str, Any]] = None,
) -> tuple[str, Optional[dict[str, Any]]]:
    """Process one conversational turn deterministically and return (reply, new_draft)."""
    text = (user_message or "").strip()
    if not text:
        return "Please enter a message.", draft

    role = user.get("role") if user else None
    station_name = user.get("station_name") if user else None
    is_station_officer = role == ROLE_SUPPLY_STATION_OFFICER
    help_text = get_role_help_text(role) if role else HELP_TEXT

    if role == ROLE_ADMIN:
        return (
            "Permission denied: Admin accounts can only manage user accounts. "
            "Use the Manage Accounts / All Users tabs to create or update officer accounts.",
            None,
        )

    raw_catalog = fetch_catalog_context(db_path)
    catalog = _scope_catalog_for_user(raw_catalog, user)

    # 1. Fast deterministic confirm / cancel handling
    if draft and _CANCEL_PATTERN.match(text):
        return f"Cancelled pending '{draft['intent'].replace('_', ' ')}'. Nothing was saved.", None

    if draft and draft["status"] == "awaiting_confirmation" and _CONFIRM_PATTERN.match(text):
        if role:
            denied = check_intent_permission(role, draft["intent"])
            if denied:
                return denied, None
        if is_station_officer and draft["intent"] == "confirm_delivery":
            alloc_code = draft["data"].get("allocation_code", "")
            if not _allocation_belongs_to_station(alloc_code, station_name, catalog):
                return (
                    f"Permission denied: Allocation '{alloc_code}' does not belong to station '{station_name}'.",
                    None,
                )
        result = _execute_draft(draft, db_path, actor_role=role)
        if result["success"]:
            return f"Done. {result['message']}", None
        draft["status"] = "collecting"
        return f"Could not save changes: {result['message']}\nYour draft is still open — send a correction or 'cancel'.", draft

    # 2. Classify intent
    raw_intent = _classify_intent(extractor, text, draft)
    if role:
        denied = check_intent_permission(role, raw_intent)
        if denied:
            return denied, draft

    intent_was_restock = raw_intent == "restock_warehouse"
    intent = "update_inventory" if intent_was_restock else raw_intent

    if intent == "cancel":
        if draft:
            return f"Cancelled pending '{draft['intent'].replace('_', ' ')}'. Nothing was saved.", None
        return "There is no pending action to cancel.", None

    if intent == "confirm":
        if draft and draft["status"] == "awaiting_confirmation":
            if role:
                denied = check_intent_permission(role, draft["intent"])
                if denied:
                    return denied, None
            if is_station_officer and draft["intent"] == "confirm_delivery":
                alloc_code = draft["data"].get("allocation_code", "")
                if not _allocation_belongs_to_station(alloc_code, station_name, catalog):
                    return (
                        f"Permission denied: Allocation '{alloc_code}' does not belong to station '{station_name}'.",
                        None,
                    )
            result = _execute_draft(draft, db_path, actor_role=role)
            if result["success"]:
                return f"Done. {result['message']}", None
            draft["status"] = "collecting"
            return (
                f"Could not save changes: {result['message']}\nYour draft is still open — send a correction or 'cancel'.",
                draft,
            )
        if draft:
            missing = get_missing_fields(draft, catalog)
            return _format_missing_prompt(
                draft, missing, ["I can't confirm yet because some required details are still missing."]
            ), draft
        return "There is nothing waiting for confirmation right now.", None

    if intent == "help":
        return help_text, draft

    # 3. Read-only queries (do NOT destroy any in-progress draft!)
    if intent in READ_INTENTS:
        reply = _handle_read_intent(intent, extractor, text, catalog, db_path, user=user)
        if draft:
            reminder = (
                format_confirmation_summary(draft, catalog)
                if draft["status"] == "awaiting_confirmation"
                else f"(Your '{draft['intent'].replace('_', ' ')}' draft is still open. Reply with the missing details or type 'cancel'.)"
            )
            return f"{reply}\n\n{reminder}", draft
        return reply, draft

    # 4. Write / state-change workflows
    if intent == "recommend_allocations":
        ext = extractor.extract(
            RequestCodeExtraction,
            _build_extraction_prompt(
                "Extract the request_code ONLY if the user asks to recommend for one specific request. "
                "Return null if the user asks for all pending requests or doesn't specify one.",
                text,
                catalog,
            ),
        )
        target_req: Optional[str] = None
        if ext.request_code is not None:
            cand_code = normalize_code(ext.request_code)
            if verify_catalog_entity_evidence(
                cand_code,
                ext.request_evidence,
                text,
                catalog["requests"],
                "request_code",
                ("location_name",),
            ):
                target_req = cand_code
            else:
                open_codes = ", ".join(
                    f"{r['request_code']} ({r['location_name']})"
                    for r in catalog["requests"]
                    if r["status"] != "fulfilled"
                ) or "none"
                return (
                    f"I couldn't find request '{cand_code}' matching your message.\n"
                    f"Open requests: {open_codes}\n"
                    "Try specifying one of those requests, or ask to 'recommend allocations for all pending requests'."
                ), None

        plan = recommend_allocations(request_code=target_req, db_path=db_path)
        if not plan["success"]:
            return plan["message"], None

        recs = plan["recommendations"]
        shortfalls = plan["shortfalls"]
        routing_warnings = plan.get("routing_warnings", [])
        if not recs:
            lines: list[str] = []
            if plan["requests_evaluated"] == 0:
                lines.append(plan["message"] if target_req else "There are no pending disaster requests right now.")
            elif plan["already_fully_allocated"] and not shortfalls:
                joined = ", ".join(plan["already_fully_allocated"])
                lines.append(f"No new allocations needed — remaining demand is already covered by existing allocations ({joined}).")
            else:
                lines.append("I couldn't find enough available warehouse stock to recommend any allocation right now.")
            if shortfalls:
                lines.append("\nUnfulfilled shortfalls:")
                for sf in shortfalls:
                    lines.append(
                        f"- {sf['request_code']} ({sf['location_name']}): "
                        f"{sf['unfulfilled_quantity']} {sf['unit']} of {sf['resource_code']} ({sf['resource_name']})"
                    )
            return "\n".join(lines), None

        rec_draft = _new_draft("recommend_allocations")
        rec_draft["data"] = {
            "request_code": target_req,
            "recommendations": recs,
            "shortfalls": shortfalls,
            "routing_warnings": routing_warnings,
        }
        rec_draft["status"] = "awaiting_confirmation"
        return format_confirmation_summary(rec_draft, catalog), rec_draft

    if intent in WRITE_INTENTS:
        if draft is None or draft["intent"] != intent:
            draft = _new_draft(intent)
        if intent_was_restock and _has_tx_type_cue("restock", text):
            draft["data"]["transaction_type"] = "restock"
    elif draft is None:
        return help_text, None

    # 5. Extract & strictly verify fields from LATEST user message only
    notes = _merge_into_draft(extractor, text, draft, catalog)

    # Supply station officer scoping for create_request & confirm_delivery
    if is_station_officer and draft["intent"] == "create_request":
        extracted_loc = draft["data"].get("location_name")
        if extracted_loc and not _same_station(extracted_loc, station_name):
            draft["data"]["location_name"] = station_name
            notes.append(
                f"Note: You can only submit requests for your assigned station '{station_name}' "
                f"(changed from '{extracted_loc}')."
            )
        else:
            draft["data"]["location_name"] = station_name

    if (
        is_station_officer
        and draft["intent"] == "confirm_delivery"
        and draft["data"].get("allocation_code")
        and not _allocation_belongs_to_station(draft["data"]["allocation_code"], station_name, catalog)
    ):
        denied_code = draft["data"]["allocation_code"]
        draft["data"]["allocation_code"] = None
        notes.append(
            f"Allocation '{denied_code}' does not belong to your assigned station '{station_name}'."
        )

    missing = get_missing_fields(draft, catalog)

    if missing:
        draft["status"] = "collecting"
        return _format_missing_prompt(draft, missing, notes), draft

    # 6. Pre-flight DB validation before asking for confirmation
    preflight_errors = _preflight_validate(draft, db_path)
    if preflight_errors:
        draft["status"] = "collecting"
        err_lines = ["I can't proceed with the current details yet:"]
        for err in preflight_errors:
            err_lines.append(f"- {err}")
        err_lines.extend(notes)
        err_lines.append("Please provide corrected details or reply 'cancel'.")
        return "\n".join(err_lines), draft

    # 7. All fields verified & valid -> explicit confirmation gate
    draft["status"] = "awaiting_confirmation"
    summary = format_confirmation_summary(draft, catalog)
    if notes:
        return "\n".join(notes) + "\n\n" + summary, draft
    return summary, draft
