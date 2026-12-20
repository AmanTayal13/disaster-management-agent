"""Input and database validation helpers with case-normalized code lookups."""

from __future__ import annotations

import re
import sqlite3
from typing import Any, Iterable, Optional

from config import DEFAULT_DB_PATH
from db import get_connection

VALID_PRIORITIES = ("critical", "high", "medium", "low")
VALID_TRANSACTION_TYPES = ("restock", "damage", "adjustment")
CUSTOM_CODE_PATTERN = re.compile(r"^[A-Z0-9]{1,6}$")

_ALLOWED_LOOKUP_COLUMNS = {
    "warehouses": "warehouse_code",
    "resource_types": "resource_code",
    "requests": "request_code",
    "request_items": "item_code",
    "allocations": "allocation_code",
    "inventory": "inventory_code",
    "inventory_transactions": "transaction_code",
    "allocation_items": "allocation_item_code",
}


def normalize_code(value: Any) -> str:
    """Normalize a code string for validation and SQLite queries."""
    if not isinstance(value, str):
        return ""
    return value.strip().upper()


def validate_required_string(value: Any, field_name: str) -> Optional[str]:
    if not isinstance(value, str) or not value.strip():
        return f"{field_name} must be a non-empty string."
    return None


def validate_custom_code(value: Any, field_name: str) -> Optional[str]:
    err = validate_required_string(value, field_name)
    if err:
        return err
    code = normalize_code(value)
    if not CUSTOM_CODE_PATTERN.match(code):
        return f"{field_name} must be 1 to 6 alphanumeric characters (got '{value}')."
    return None


def validate_positive_integer(value: Any, field_name: str) -> Optional[str]:
    if isinstance(value, bool) or not isinstance(value, int):
        return f"{field_name} must be a whole integer."
    if value <= 0:
        return f"{field_name} must be a positive integer."
    return None


def validate_enum(
    value: Any,
    field_name: str,
    allowed_values: Iterable[str],
) -> Optional[str]:
    if not isinstance(value, str):
        return f"{field_name} must be a string."
    allowed = [v.lower() for v in allowed_values]
    if value.strip().lower() not in allowed:
        return f"'{value}' is not a valid {field_name}. Allowed values: {', '.join(allowed)}."
    return None


def record_exists(
    table: str,
    column: str,
    value: Any,
    db_path: str = DEFAULT_DB_PATH,
) -> bool:
    if table not in _ALLOWED_LOOKUP_COLUMNS or _ALLOWED_LOOKUP_COLUMNS[table] != column:
        return False
    code = normalize_code(value)
    if not code:
        return False
    try:
        with get_connection(db_path) as conn:
            row = conn.execute(
                f"SELECT 1 FROM {table} WHERE {column} = ? LIMIT 1",
                (code,),
            ).fetchone()
            return row is not None
    except sqlite3.Error:
        return False


def validate_warehouse_exists(
    warehouse_code: Any,
    db_path: str = DEFAULT_DB_PATH,
) -> Optional[str]:
    err = validate_required_string(warehouse_code, "Warehouse code")
    if err:
        return err
    code = normalize_code(warehouse_code)
    if not record_exists("warehouses", "warehouse_code", code, db_path):
        return f"Warehouse '{code}' does not exist."
    return None


def validate_resource_exists(
    resource_code: Any,
    db_path: str = DEFAULT_DB_PATH,
) -> Optional[str]:
    err = validate_required_string(resource_code, "Resource code")
    if err:
        return err
    code = normalize_code(resource_code)
    if not record_exists("resource_types", "resource_code", code, db_path):
        return f"Resource '{code}' does not exist."
    return None


def validate_request_exists(
    request_code: Any,
    db_path: str = DEFAULT_DB_PATH,
) -> Optional[str]:
    err = validate_required_string(request_code, "Request code")
    if err:
        return err
    code = normalize_code(request_code)
    if not record_exists("requests", "request_code", code, db_path):
        return f"Request '{code}' does not exist."
    return None


def validate_allocation_exists(
    allocation_code: Any,
    db_path: str = DEFAULT_DB_PATH,
) -> Optional[str]:
    err = validate_required_string(allocation_code, "Allocation code")
    if err:
        return err
    code = normalize_code(allocation_code)
    if not record_exists("allocations", "allocation_code", code, db_path):
        return f"Allocation '{code}' does not exist."
    return None


def validate_warehouse(
    warehouse_code: Optional[str],
    warehouse_name: Any,
    location: Any,
    db_path: str = DEFAULT_DB_PATH,
) -> list[str]:
    errors: list[str] = []
    if warehouse_code is not None:
        err = validate_custom_code(warehouse_code, "Warehouse code")
        if err:
            errors.append(err)
        elif record_exists("warehouses", "warehouse_code", warehouse_code, db_path):
            errors.append(f"Warehouse code '{normalize_code(warehouse_code)}' already exists.")

    for val, label in [(warehouse_name, "Warehouse name"), (location, "Location")]:
        err = validate_required_string(val, label)
        if err:
            errors.append(err)
    return errors


def validate_resource(
    resource_code: Optional[str],
    resource_name: Any,
    unit: Any,
    description: Any = "",
    db_path: str = DEFAULT_DB_PATH,
) -> list[str]:
    errors: list[str] = []
    if resource_code is not None:
        err = validate_custom_code(resource_code, "Resource code")
        if err:
            errors.append(err)
        elif record_exists("resource_types", "resource_code", resource_code, db_path):
            errors.append(f"Resource code '{normalize_code(resource_code)}' already exists.")

    for val, label in [(resource_name, "Resource name"), (unit, "Unit")]:
        err = validate_required_string(val, label)
        if err:
            errors.append(err)

    if description is not None and not isinstance(description, str):
        errors.append("Description must be a string.")
    return errors


def validate_inventory_update(
    warehouse_code: Any,
    resource_code: Any,
    quantity_change: Any,
    transaction_type: Any,
    notes: Any = "",
    db_path: str = DEFAULT_DB_PATH,
) -> list[str]:
    errors: list[str] = []

    err = validate_warehouse_exists(warehouse_code, db_path)
    if err:
        errors.append(err)

    err = validate_resource_exists(resource_code, db_path)
    if err:
        errors.append(err)

    is_valid_int = isinstance(quantity_change, int) and not isinstance(quantity_change, bool)
    if not is_valid_int:
        errors.append("Quantity change must be a whole integer.")
    elif quantity_change == 0:
        errors.append("Quantity change cannot be zero.")

    err = validate_enum(transaction_type, "transaction type", VALID_TRANSACTION_TYPES)
    if err:
        errors.append(err)
    elif is_valid_int:
        tx_type = transaction_type.strip().lower()
        if tx_type == "restock" and quantity_change <= 0:
            errors.append("Restock quantity must be positive.")
        if tx_type == "damage" and quantity_change >= 0:
            errors.append("Damage quantity must be negative.")

    if notes is not None and not isinstance(notes, str):
        errors.append("Notes must be a string.")
    return errors


def validate_request(
    location_name: Any,
    people_affected: Any,
    priority: Any,
    items: Any,
    db_path: str = DEFAULT_DB_PATH,
) -> list[str]:
    errors: list[str] = []

    err = validate_required_string(location_name, "Location")
    if err:
        errors.append(err)

    err = validate_positive_integer(people_affected, "People affected")
    if err:
        errors.append(err)

    err = validate_enum(priority, "priority", VALID_PRIORITIES)
    if err:
        errors.append(err)

    if not isinstance(items, list) or not items:
        errors.append("At least one resource item is required.")
        return errors

    seen_codes: set[str] = set()
    for index, item in enumerate(items, start=1):
        if not isinstance(item, dict):
            errors.append(f"Resource item {index} must be a dictionary.")
            continue
        res_code = normalize_code(item.get("resource_code"))
        err = validate_resource_exists(res_code, db_path)
        if err:
            errors.append(f"Item {index}: {err}")
        elif res_code in seen_codes:
            errors.append(f"Duplicate resource code '{res_code}' in request items.")
        else:
            seen_codes.add(res_code)

        err = validate_positive_integer(
            item.get("quantity_required"),
            f"Quantity for item {index}",
        )
        if err:
            errors.append(err)

    return errors


def validate_allocation(
    request_code: Any,
    warehouse_code: Any,
    items: Any,
    db_path: str = DEFAULT_DB_PATH,
) -> list[str]:
    errors: list[str] = []

    err = validate_request_exists(request_code, db_path)
    if err:
        errors.append(err)

    err = validate_warehouse_exists(warehouse_code, db_path)
    if err:
        errors.append(err)

    if not isinstance(items, list) or not items:
        errors.append("At least one allocation item is required.")
        return errors

    seen_items: set[str] = set()
    for index, item in enumerate(items, start=1):
        if not isinstance(item, dict):
            errors.append(f"Allocation item {index} must be a dictionary.")
            continue
        item_code = normalize_code(item.get("item_code"))
        err = validate_required_string(item_code, f"Item code {index}")
        if err:
            errors.append(err)
        elif item_code in seen_items:
            errors.append(f"Duplicate item code '{item_code}' in allocation items.")
        else:
            seen_items.add(item_code)

        err = validate_positive_integer(
            item.get("quantity_allocated"),
            f"Allocated quantity {index}",
        )
        if err:
            errors.append(err)

    return errors


def validate_allocation_status(
    allocation_code: Any,
    expected_status: str,
    db_path: str = DEFAULT_DB_PATH,
) -> Optional[str]:
    err = validate_allocation_exists(allocation_code, db_path)
    if err:
        return err
    code = normalize_code(allocation_code)
    try:
        with get_connection(db_path) as conn:
            row = conn.execute(
                "SELECT status FROM allocations WHERE allocation_code = ?",
                (code,),
            ).fetchone()
            if row is None:
                return f"Allocation '{code}' does not exist."
            if row["status"] != expected_status:
                return (
                    f"Allocation '{code}' has status '{row['status']}'. "
                    f"Expected status: '{expected_status}'."
                )
            return None
    except sqlite3.Error as exc:
        return f"Database validation error: {exc}"
