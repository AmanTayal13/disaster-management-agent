"""Role-based access control (RBAC) — single source of truth for permissions."""

from __future__ import annotations

from typing import Optional

ROLE_ADMIN = "admin"
ROLE_WAREHOUSE_OFFICER = "warehouse_officer"
ROLE_SUPPLY_STATION_OFFICER = "supply_station_officer"

VALID_ROLES = (ROLE_ADMIN, ROLE_WAREHOUSE_OFFICER, ROLE_SUPPLY_STATION_OFFICER)
CREATABLE_OFFICER_ROLES = (ROLE_WAREHOUSE_OFFICER, ROLE_SUPPLY_STATION_OFFICER)

ROLE_LABELS: dict[str, str] = {
    ROLE_ADMIN: "Admin",
    ROLE_WAREHOUSE_OFFICER: "Warehouse Officer",
    ROLE_SUPPLY_STATION_OFFICER: "Supply Station Officer",
}

ROLE_PERMISSIONS: dict[str, frozenset[str]] = {
    ROLE_ADMIN: frozenset(
        {
            "manage_users",
            "help",
        }
    ),
    ROLE_WAREHOUSE_OFFICER: frozenset(
        {
            "register_warehouse",
            "register_resource",
            "update_inventory",
            "restock_warehouse",
            "recommend_allocations",
            "create_allocation",
            "approve_allocation",
            "reject_allocation",
            "dispatch_allocation",
            "update_request_status",
            "view_inventory",
            "view_warehouses",
            "view_resources",
            "view_pending_requests",
            "view_request_details",
            "view_allocations",
            "view_transactions",
            "help",
        }
    ),
    ROLE_SUPPLY_STATION_OFFICER: frozenset(
        {
            "create_request",
            "confirm_delivery",
            "view_resources",
            "view_pending_requests",
            "view_request_details",
            "view_allocations",
            "help",
        }
    ),
}

_INTENT_LABELS: dict[str, str] = {
    "create_request": "create disaster relief requests",
    "register_warehouse": "register warehouses",
    "register_resource": "register resource types",
    "update_inventory": "restock warehouses or modify inventory",
    "restock_warehouse": "restock warehouses",
    "recommend_allocations": "generate allocation recommendations",
    "create_allocation": "create allocations",
    "approve_allocation": "approve allocations",
    "reject_allocation": "reject allocations",
    "dispatch_allocation": "dispatch allocations",
    "confirm_delivery": "confirm final supply deliveries",
    "update_request_status": "recalculate request status",
    "view_inventory": "view warehouse inventory",
    "view_warehouses": "view warehouses",
    "view_resources": "view resource types",
    "view_pending_requests": "view requests",
    "view_request_details": "view request details",
    "view_allocations": "view allocations",
    "view_transactions": "view inventory transactions",
    "manage_users": "manage user accounts",
}


def has_permission(role: str, permission: str) -> bool:
    return permission in ROLE_PERMISSIONS.get(role, frozenset())


def check_intent_permission(role: str, intent: str) -> Optional[str]:
    """Return None if role may perform intent, else a clear denial message."""
    if intent in {"confirm", "cancel", "help", "other"}:
        return None
    if has_permission(role, intent):
        return None

    role_label = ROLE_LABELS.get(role, role)
    action_label = _INTENT_LABELS.get(intent, intent.replace("_", " "))
    if role == ROLE_ADMIN:
        return (
            f"Permission denied: {role_label} accounts can only manage user accounts "
            f"(cannot {action_label})."
        )
    return f"Permission denied: {role_label}s cannot {action_label}."


def get_role_help_text(role: str) -> str:
    if role == ROLE_ADMIN:
        return (
            "Admin Portal — Account Management Only\n"
            "You can create, activate/deactivate, edit station assignments, and reset passwords "
            "for Warehouse Officer and Supply Station Officer accounts.\n"
            "Admins cannot create requests, restock warehouses, manage allocations, or confirm deliveries."
        )
    if role == ROLE_WAREHOUSE_OFFICER:
        return (
            "Warehouse Officer Assistant — Global Warehouse Operations\n"
            "You can:\n"
            "- View alerts for incoming requests from supply stations\n"
            "- View warehouses, resources, inventory, requests, allocations, and transactions\n"
            "- Register new warehouses and resource types\n"
            "- Restock warehouses, record damage, or adjust stock\n"
            "- Ask me to recommend allocations for one request or all open requests, then reply 'accept'\n"
            "- Manually create, approve, reject, or dispatch allocations\n\n"
            "You cannot create supply requests or confirm final delivery (those belong to Supply Station Officers)."
        )
    if role == ROLE_SUPPLY_STATION_OFFICER:
        return (
            "Supply Station Officer Assistant — Station-Scoped Operations\n"
            "You can:\n"
            "- Submit supply requests for your assigned station\n"
            "- View available resource types\n"
            "- Track your station's requests and incoming allocations\n"
            "- Confirm final delivery when dispatched supplies arrive at your station\n\n"
            "You cannot restock warehouses, view warehouse inventory, manage allocations, or act on other stations."
        )
    return "Unauthorized role."
