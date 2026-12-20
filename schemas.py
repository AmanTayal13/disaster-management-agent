"""Strict Pydantic v2 schemas for intent routing and grounded field extraction."""

from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel, Field

Priority = Literal["critical", "high", "medium", "low"]
TransactionType = Literal["restock", "damage", "adjustment"]
AllocationStatus = Literal["proposed", "approved", "rejected", "dispatched", "delivered"]

IntentName = Literal[
    "create_request",
    "register_warehouse",
    "register_resource",
    "restock_warehouse",
    "update_inventory",
    "recommend_allocations",
    "create_allocation",
    "approve_allocation",
    "reject_allocation",
    "dispatch_allocation",
    "confirm_delivery",
    "update_request_status",
    "view_inventory",
    "view_warehouses",
    "view_resources",
    "view_pending_requests",
    "view_request_details",
    "view_allocations",
    "view_transactions",
    "confirm",
    "cancel",
    "help",
    "other",
]


class IntentClassification(BaseModel):
    intent: IntentName = Field(
        description="The user's primary intent based only on their latest message."
    )


class RequestResourceItemExtraction(BaseModel):
    resource_code: Optional[str] = None
    resource_name_mentioned: Optional[str] = None
    quantity_required: Optional[int] = None
    resource_evidence: Optional[str] = None
    quantity_evidence: Optional[str] = None


class DisasterRequestExtraction(BaseModel):
    location_name: Optional[str] = None
    location_evidence: Optional[str] = None
    people_affected: Optional[int] = None
    people_evidence: Optional[str] = None
    priority: Optional[Priority] = None
    priority_evidence: Optional[str] = None
    items: List[RequestResourceItemExtraction] = Field(default_factory=list)


class WarehouseExtraction(BaseModel):
    warehouse_code: Optional[str] = None
    warehouse_code_evidence: Optional[str] = None
    warehouse_name: Optional[str] = None
    warehouse_name_evidence: Optional[str] = None
    location: Optional[str] = None
    location_evidence: Optional[str] = None


class ResourceTypeExtraction(BaseModel):
    resource_code: Optional[str] = None
    resource_code_evidence: Optional[str] = None
    resource_name: Optional[str] = None
    resource_name_evidence: Optional[str] = None
    unit: Optional[str] = None
    unit_evidence: Optional[str] = None
    description: Optional[str] = None
    description_evidence: Optional[str] = None


class InventoryUpdateExtraction(BaseModel):
    warehouse_code: Optional[str] = None
    warehouse_evidence: Optional[str] = None
    resource_code: Optional[str] = None
    resource_evidence: Optional[str] = None
    quantity_change: Optional[int] = None
    quantity_evidence: Optional[str] = None
    transaction_type: Optional[TransactionType] = None
    transaction_type_evidence: Optional[str] = None
    notes: Optional[str] = None
    notes_evidence: Optional[str] = None


class AllocationItemExtraction(BaseModel):
    item_code: Optional[str] = None
    resource_code: Optional[str] = None
    quantity_allocated: Optional[int] = None
    item_evidence: Optional[str] = None
    quantity_evidence: Optional[str] = None


class AllocationExtraction(BaseModel):
    request_code: Optional[str] = None
    request_evidence: Optional[str] = None
    warehouse_code: Optional[str] = None
    warehouse_evidence: Optional[str] = None
    items: List[AllocationItemExtraction] = Field(default_factory=list)
    notes: Optional[str] = None
    notes_evidence: Optional[str] = None


class AllocationCodeExtraction(BaseModel):
    allocation_code: Optional[str] = None
    allocation_evidence: Optional[str] = None


class RequestCodeExtraction(BaseModel):
    request_code: Optional[str] = None
    request_evidence: Optional[str] = None


class InventoryQueryExtraction(BaseModel):
    warehouse_code: Optional[str] = None
    warehouse_evidence: Optional[str] = None
    resource_code: Optional[str] = None
    resource_evidence: Optional[str] = None


class AllocationQueryExtraction(BaseModel):
    status: Optional[AllocationStatus] = None
    status_evidence: Optional[str] = None
    request_code: Optional[str] = None
    request_evidence: Optional[str] = None
