"""Atomic SQLite operations for the disaster management platform."""

from __future__ import annotations

import sqlite3
import uuid
from typing import Any, Optional

from config import DEFAULT_DB_PATH
from db import get_connection
from validation import (
    normalize_code,
    record_exists,
    validate_allocation,
    validate_allocation_status,
    validate_inventory_update,
    validate_request,
    validate_request_exists,
    validate_resource,
    validate_warehouse,
)


def _ok(message: str, **extra: Any) -> dict[str, Any]:
    return {"success": True, "message": message, "errors": [], **extra}


def _fail(errors: list[str] | str) -> dict[str, Any]:
    err_list = [errors] if isinstance(errors, str) else list(errors)
    return {
        "success": False,
        "message": " ".join(err_list),
        "errors": err_list,
    }


def generate_unique_code(
    prefix: str,
    table: str,
    column: str,
    db_path: str = DEFAULT_DB_PATH,
) -> str:
    """Generate a collision-free 6-character code (e.g. RQ3F9A)."""
    suffix_len = max(1, 6 - len(prefix))
    for _ in range(50):
        candidate = (prefix + uuid.uuid4().hex[:suffix_len]).upper()
        if not record_exists(table, column, candidate, db_path):
            return candidate
    raise RuntimeError(f"Unable to generate a unique code for {table}.{column}.")


def _recalculate_request_status(conn: sqlite3.Connection, request_code: str) -> str:
    row = conn.execute(
        """
        SELECT SUM(quantity_required) AS required, SUM(quantity_delivered) AS delivered
        FROM request_items
        WHERE request_code = ?
        """,
        (request_code,),
    ).fetchone()
    required = row["required"] or 0
    delivered = row["delivered"] or 0

    if required > 0 and delivered >= required:
        status = "fulfilled"
    elif delivered > 0:
        status = "partially_fulfilled"
    else:
        alloc_count = conn.execute(
            """
            SELECT COUNT(*) AS cnt FROM allocations
            WHERE request_code = ?
            AND status IN ('proposed', 'approved', 'dispatched', 'delivered')
            """,
            (request_code,),
        ).fetchone()["cnt"]
        status = "processing" if alloc_count > 0 else "pending"

    conn.execute(
        "UPDATE requests SET status = ? WHERE request_code = ?",
        (status, request_code),
    )
    return status


# ============================================================
# 1. WAREHOUSE MANAGEMENT
# ============================================================


def register_warehouse(
    warehouse_name: str,
    location: str,
    warehouse_code: Optional[str] = None,
    db_path: str = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    normalized_code = normalize_code(warehouse_code) if warehouse_code else None
    errors = validate_warehouse(normalized_code, warehouse_name, location, db_path)
    if errors:
        return _fail(errors)

    code = normalized_code or generate_unique_code("WH", "warehouses", "warehouse_code", db_path)
    name = warehouse_name.strip()
    loc = location.strip()

    try:
        with get_connection(db_path) as conn:
            conn.execute(
                """
                INSERT INTO warehouses (warehouse_code, warehouse_name, location)
                VALUES (?, ?, ?)
                """,
                (code, name, loc),
            )
            conn.commit()
        return _ok(
            f"Warehouse '{name}' ({code}) registered at {loc}.",
            warehouse_code=code,
        )
    except sqlite3.IntegrityError as exc:
        return _fail(f"Database integrity error: {exc}")
    except sqlite3.Error as exc:
        return _fail(f"Database error: {exc}")


def list_warehouses(db_path: str = DEFAULT_DB_PATH) -> dict[str, Any]:
    try:
        with get_connection(db_path) as conn:
            rows = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT warehouse_code, warehouse_name, location, latitude, longitude, is_active
                    FROM warehouses
                    ORDER BY warehouse_code
                    """
                ).fetchall()
            ]
        return _ok(f"Found {len(rows)} warehouse(s).", warehouses=rows)
    except sqlite3.Error as exc:
        return _fail(f"Database error: {exc}")


# ============================================================
# 2. RESOURCE MANAGEMENT
# ============================================================


def register_resource(
    resource_name: str,
    unit: str,
    resource_code: Optional[str] = None,
    description: str = "",
    db_path: str = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    normalized_code = normalize_code(resource_code) if resource_code else None
    desc = (description or "").strip()
    errors = validate_resource(normalized_code, resource_name, unit, desc, db_path)
    if errors:
        return _fail(errors)

    code = normalized_code or generate_unique_code("RS", "resource_types", "resource_code", db_path)
    name = resource_name.strip()
    unit_clean = unit.strip()

    try:
        with get_connection(db_path) as conn:
            conn.execute(
                """
                INSERT INTO resource_types (resource_code, resource_name, unit, description)
                VALUES (?, ?, ?, ?)
                """,
                (code, name, unit_clean, desc),
            )
            conn.commit()
        return _ok(
            f"Resource '{name}' ({code}, measured in {unit_clean}) registered.",
            resource_code=code,
        )
    except sqlite3.IntegrityError as exc:
        return _fail(f"Database integrity error: {exc}")
    except sqlite3.Error as exc:
        return _fail(f"Database error: {exc}")


def list_resources(db_path: str = DEFAULT_DB_PATH) -> dict[str, Any]:
    try:
        with get_connection(db_path) as conn:
            rows = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT resource_code, resource_name, unit, description
                    FROM resource_types
                    ORDER BY resource_code
                    """
                ).fetchall()
            ]
        return _ok(f"Found {len(rows)} resource type(s).", resources=rows)
    except sqlite3.Error as exc:
        return _fail(f"Database error: {exc}")


# ============================================================
# 3. INVENTORY MANAGEMENT
# ============================================================


def update_inventory(
    warehouse_code: str,
    resource_code: str,
    quantity_change: int,
    transaction_type: str = "restock",
    notes: str = "",
    db_path: str = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    wh_code = normalize_code(warehouse_code)
    res_code = normalize_code(resource_code)
    tx_type = transaction_type.strip().lower() if isinstance(transaction_type, str) else ""
    note_clean = (notes or "").strip()

    errors = validate_inventory_update(
        wh_code, res_code, quantity_change, tx_type, note_clean, db_path
    )
    if errors:
        return _fail(errors)

    try:
        with get_connection(db_path) as conn:
            row = conn.execute(
                """
                SELECT inventory_code, quantity_on_hand, quantity_reserved
                FROM inventory
                WHERE warehouse_code = ? AND resource_code = ?
                """,
                (wh_code, res_code),
            ).fetchone()

            if row is None:
                if quantity_change < 0:
                    return _fail("Cannot reduce inventory for an item not currently stocked.")
                inv_code = generate_unique_code("IN", "inventory", "inventory_code", db_path)
                conn.execute(
                    """
                    INSERT INTO inventory (
                        inventory_code, warehouse_code, resource_code,
                        quantity_on_hand, quantity_reserved
                    )
                    VALUES (?, ?, ?, ?, 0)
                    """,
                    (inv_code, wh_code, res_code, quantity_change),
                )
                new_quantity = quantity_change
            else:
                new_quantity = row["quantity_on_hand"] + quantity_change
                if new_quantity < 0:
                    return _fail(
                        f"Insufficient inventory (on hand: {row['quantity_on_hand']}, "
                        f"change: {quantity_change})."
                    )
                if new_quantity < row["quantity_reserved"]:
                    return _fail(
                        f"Cannot reduce inventory below reserved quantity ({row['quantity_reserved']})."
                    )
                conn.execute(
                    """
                    UPDATE inventory
                    SET quantity_on_hand = ?, last_updated = CURRENT_TIMESTAMP
                    WHERE inventory_code = ?
                    """,
                    (new_quantity, row["inventory_code"]),
                )

            tx_code = generate_unique_code(
                "TX", "inventory_transactions", "transaction_code", db_path
            )
            conn.execute(
                """
                INSERT INTO inventory_transactions (
                    transaction_code, warehouse_code, resource_code,
                    transaction_type, quantity_change, notes
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (tx_code, wh_code, res_code, tx_type, quantity_change, note_clean),
            )
            conn.commit()

        return _ok(
            f"Inventory updated ({tx_type}: {quantity_change:+d}). "
            f"New on-hand quantity for {res_code} at {wh_code}: {new_quantity}.",
            new_quantity=new_quantity,
            transaction_code=tx_code,
        )
    except sqlite3.IntegrityError as exc:
        return _fail(f"Database integrity error: {exc}")
    except sqlite3.Error as exc:
        return _fail(f"Database error: {exc}")


def get_inventory(
    warehouse_code: Optional[str] = None,
    resource_code: Optional[str] = None,
    db_path: str = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    query = """
        SELECT
            i.warehouse_code,
            w.warehouse_name,
            i.resource_code,
            r.resource_name,
            r.unit,
            i.quantity_on_hand,
            i.quantity_reserved,
            (i.quantity_on_hand - i.quantity_reserved) AS available
        FROM inventory i
        JOIN warehouses w ON i.warehouse_code = w.warehouse_code
        JOIN resource_types r ON i.resource_code = r.resource_code
        WHERE 1=1
    """
    params: list[str] = []
    if warehouse_code:
        query += " AND i.warehouse_code = ?"
        params.append(normalize_code(warehouse_code))
    if resource_code:
        query += " AND i.resource_code = ?"
        params.append(normalize_code(resource_code))
    query += " ORDER BY i.warehouse_code, i.resource_code"

    try:
        with get_connection(db_path) as conn:
            records = [dict(r) for r in conn.execute(query, params).fetchall()]
        return _ok(f"Retrieved {len(records)} inventory record(s).", inventory=records)
    except sqlite3.Error as exc:
        return _fail(f"Database error: {exc}")


def get_transaction_history(
    warehouse_code: Optional[str] = None,
    resource_code: Optional[str] = None,
    db_path: str = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    query = """
        SELECT
            t.transaction_code,
            t.warehouse_code,
            w.warehouse_name,
            t.resource_code,
            r.resource_name,
            t.allocation_code,
            t.transaction_type,
            t.quantity_change,
            t.timestamp,
            t.notes
        FROM inventory_transactions t
        JOIN warehouses w ON t.warehouse_code = w.warehouse_code
        JOIN resource_types r ON t.resource_code = r.resource_code
        WHERE 1=1
    """
    params: list[str] = []
    if warehouse_code:
        query += " AND t.warehouse_code = ?"
        params.append(normalize_code(warehouse_code))
    if resource_code:
        query += " AND t.resource_code = ?"
        params.append(normalize_code(resource_code))
    query += " ORDER BY t.timestamp DESC, t.transaction_code DESC"

    try:
        with get_connection(db_path) as conn:
            records = [dict(r) for r in conn.execute(query, params).fetchall()]
        return _ok(f"Retrieved {len(records)} transaction(s).", transactions=records)
    except sqlite3.Error as exc:
        return _fail(f"Database error: {exc}")


# ============================================================
# 4. DISASTER REQUEST MANAGEMENT
# ============================================================


def create_request(
    location_name: str,
    people_affected: int,
    priority: str,
    items: list[dict[str, Any]],
    db_path: str = DEFAULT_DB_PATH,
    actor_role: Optional[str] = None,
) -> dict[str, Any]:
    errors = validate_request(location_name, people_affected, priority, items, db_path)
    if errors:
        return _fail(errors)

    req_code = generate_unique_code("RQ", "requests", "request_code", db_path)
    loc = location_name.strip()
    prio = priority.strip().lower()
    created_items: list[dict[str, Any]] = []

    try:
        with get_connection(db_path) as conn:
            conn.execute(
                """
                INSERT INTO requests (request_code, location_name, people_affected, priority)
                VALUES (?, ?, ?, ?)
                """,
                (req_code, loc, people_affected, prio),
            )
            for item in items:
                res_code = normalize_code(item["resource_code"])
                qty = item["quantity_required"]
                item_code = generate_unique_code("RI", "request_items", "item_code", db_path)
                conn.execute(
                    """
                    INSERT INTO request_items (
                        item_code, request_code, resource_code, quantity_required
                    )
                    VALUES (?, ?, ?, ?)
                    """,
                    (item_code, req_code, res_code, qty),
                )
                created_items.append(
                    {
                        "item_code": item_code,
                        "resource_code": res_code,
                        "quantity_required": qty,
                    }
                )
            conn.commit()

        from aws_sns import notify_new_request

        sns_res = notify_new_request(req_code, actor_role=actor_role, db_path=db_path)
        msg = f"Disaster request {req_code} created for {loc} ({prio} priority)."
        if sns_res.get("sent"):
            msg += " Alert email sent via Amazon SNS."
        elif not sns_res.get("skipped"):
            msg += f" (SNS alert failed: {sns_res.get('error')})"

        return _ok(
            msg,
            request_code=req_code,
            items=created_items,
            sns_alert=sns_res,
        )
    except sqlite3.IntegrityError as exc:
        return _fail(f"Database integrity error: {exc}")
    except sqlite3.Error as exc:
        return _fail(f"Database error: {exc}")


def get_pending_requests(db_path: str = DEFAULT_DB_PATH) -> dict[str, Any]:
    try:
        with get_connection(db_path) as conn:
            rows = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT
                        request_code, location_name, people_affected,
                        priority, status, created_at
                    FROM requests
                    WHERE status != 'fulfilled'
                    ORDER BY
                        CASE priority
                            WHEN 'critical' THEN 1
                            WHEN 'high' THEN 2
                            WHEN 'medium' THEN 3
                            WHEN 'low' THEN 4
                        END,
                        created_at ASC
                    """
                ).fetchall()
            ]
        return _ok(f"Found {len(rows)} pending request(s).", requests=rows)
    except sqlite3.Error as exc:
        return _fail(f"Database error: {exc}")


def get_request_details(
    request_code: str,
    db_path: str = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    code = normalize_code(request_code)
    err = validate_request_exists(code, db_path)
    if err:
        return _fail(err)

    try:
        with get_connection(db_path) as conn:
            req = conn.execute(
                """
                SELECT request_code, location_name, people_affected, priority, status, created_at
                FROM requests
                WHERE request_code = ?
                """,
                (code,),
            ).fetchone()
            items = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT
                        ri.item_code,
                        ri.resource_code,
                        rt.resource_name,
                        rt.unit,
                        ri.quantity_required,
                        ri.quantity_delivered,
                        (ri.quantity_required - ri.quantity_delivered) AS remaining
                    FROM request_items ri
                    JOIN resource_types rt ON ri.resource_code = rt.resource_code
                    WHERE ri.request_code = ?
                    ORDER BY ri.item_code
                    """,
                    (code,),
                ).fetchall()
            ]
        return _ok(
            f"Details for request {code}.",
            request=dict(req),
            items=items,
        )
    except sqlite3.Error as exc:
        return _fail(f"Database error: {exc}")


def update_request_status(
    request_code: str,
    db_path: str = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    code = normalize_code(request_code)
    err = validate_request_exists(code, db_path)
    if err:
        return _fail(err)

    try:
        with get_connection(db_path) as conn:
            status = _recalculate_request_status(conn, code)
            conn.commit()
        return _ok(f"Request {code} status updated to '{status}'.", status=status)
    except sqlite3.Error as exc:
        return _fail(f"Database error: {exc}")


# ============================================================
# 5. RESOURCE ALLOCATION
# ============================================================


def check_allocation_feasibility(
    request_code: str,
    warehouse_code: str,
    items: list[dict[str, Any]],
    db_path: str = DEFAULT_DB_PATH,
) -> list[str]:
    """Validate an allocation against request demand and warehouse stock."""
    req_code = normalize_code(request_code)
    wh_code = normalize_code(warehouse_code)

    errors = validate_allocation(req_code, wh_code, items, db_path)
    if errors:
        return errors

    with get_connection(db_path) as conn:
        wh = conn.execute(
            "SELECT is_active FROM warehouses WHERE warehouse_code = ?",
            (wh_code,),
        ).fetchone()
        if wh is None or not wh["is_active"]:
            return [f"Warehouse '{wh_code}' is not found or inactive."]

        for item in items:
            item_code = normalize_code(item["item_code"])
            qty = item["quantity_allocated"]

            req_item = conn.execute(
                """
                SELECT resource_code, (quantity_required - quantity_delivered) AS remaining, request_code
                FROM request_items
                WHERE item_code = ?
                """,
                (item_code,),
            ).fetchone()
            if req_item is None or req_item["request_code"] != req_code:
                errors.append(
                    f"Request item '{item_code}' does not belong to request '{req_code}'."
                )
                continue

            already_allocated = conn.execute(
                """
                SELECT COALESCE(SUM(ai.quantity_allocated), 0) AS total
                FROM allocation_items ai
                JOIN allocations a ON ai.allocation_code = a.allocation_code
                WHERE ai.item_code = ?
                AND a.status IN ('proposed', 'approved', 'dispatched')
                """,
                (item_code,),
            ).fetchone()["total"]

            available_demand = req_item["remaining"] - already_allocated
            if qty > available_demand:
                errors.append(
                    f"Allocation for '{item_code}' ({qty}) exceeds unallocated remaining demand "
                    f"({available_demand})."
                )

            stock = conn.execute(
                """
                SELECT quantity_on_hand, quantity_reserved
                FROM inventory
                WHERE warehouse_code = ? AND resource_code = ?
                """,
                (wh_code, req_item["resource_code"]),
            ).fetchone()
            available_stock = (
                stock["quantity_on_hand"] - stock["quantity_reserved"] if stock else 0
            )
            if qty > available_stock:
                errors.append(
                    f"Insufficient stock of '{req_item['resource_code']}' at '{wh_code}' "
                    f"(requested {qty}, available {available_stock})."
                )

    return errors


def create_allocation(
    request_code: str,
    warehouse_code: str,
    items: list[dict[str, Any]],
    notes: str = "",
    db_path: str = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    req_code = normalize_code(request_code)
    wh_code = normalize_code(warehouse_code)
    note_clean = (notes or "").strip()

    errors = check_allocation_feasibility(req_code, wh_code, items, db_path)
    if errors:
        return _fail(errors)

    alloc_code = generate_unique_code("AL", "allocations", "allocation_code", db_path)

    try:
        with get_connection(db_path) as conn:
            conn.execute(
                """
                INSERT INTO allocations (allocation_code, request_code, warehouse_code, notes)
                VALUES (?, ?, ?, ?)
                """,
                (alloc_code, req_code, wh_code, note_clean),
            )
            for item in items:
                ai_code = generate_unique_code(
                    "AI", "allocation_items", "allocation_item_code", db_path
                )
                conn.execute(
                    """
                    INSERT INTO allocation_items (
                        allocation_item_code, allocation_code, item_code, quantity_allocated
                    )
                    VALUES (?, ?, ?, ?)
                    """,
                    (
                        ai_code,
                        alloc_code,
                        normalize_code(item["item_code"]),
                        item["quantity_allocated"],
                    ),
                )
            _recalculate_request_status(conn, req_code)
            conn.commit()

        return _ok(
            f"Allocation {alloc_code} created with status 'proposed' (not yet reserved).",
            allocation_code=alloc_code,
            status="proposed",
        )
    except sqlite3.IntegrityError as exc:
        return _fail(f"Database integrity error: {exc}")
    except sqlite3.Error as exc:
        return _fail(f"Database error: {exc}")


def list_allocations(
    status: Optional[str] = None,
    request_code: Optional[str] = None,
    db_path: str = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    query = """
        SELECT
            a.allocation_code,
            a.request_code,
            r.location_name,
            a.warehouse_code,
            w.warehouse_name,
            a.status,
            a.created_at,
            a.approved_at,
            a.notes
        FROM allocations a
        JOIN requests r ON a.request_code = r.request_code
        JOIN warehouses w ON a.warehouse_code = w.warehouse_code
        WHERE 1=1
    """
    params: list[str] = []
    if status:
        query += " AND a.status = ?"
        params.append(status.strip().lower())
    if request_code:
        query += " AND a.request_code = ?"
        params.append(normalize_code(request_code))
    query += " ORDER BY a.created_at DESC, a.allocation_code DESC"

    try:
        with get_connection(db_path) as conn:
            allocs = [dict(r) for r in conn.execute(query, params).fetchall()]
            for alloc in allocs:
                items = [
                    dict(i)
                    for i in conn.execute(
                        """
                        SELECT ai.item_code, ri.resource_code, rt.resource_name, rt.unit,
                               ai.quantity_allocated
                        FROM allocation_items ai
                        JOIN request_items ri ON ai.item_code = ri.item_code
                        JOIN resource_types rt ON ri.resource_code = rt.resource_code
                        WHERE ai.allocation_code = ?
                        """,
                        (alloc["allocation_code"],),
                    ).fetchall()
                ]
                alloc["items"] = items
        return _ok(f"Found {len(allocs)} allocation(s).", allocations=allocs)
    except sqlite3.Error as exc:
        return _fail(f"Database error: {exc}")


def approve_allocation(
    allocation_code: str,
    db_path: str = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    code = normalize_code(allocation_code)
    err = validate_allocation_status(code, "proposed", db_path)
    if err:
        return _fail(err)

    try:
        with get_connection(db_path) as conn:
            alloc = conn.execute(
                "SELECT warehouse_code, status FROM allocations WHERE allocation_code = ?",
                (code,),
            ).fetchone()
            items = conn.execute(
                """
                SELECT ri.resource_code, ai.quantity_allocated
                FROM allocation_items ai
                JOIN request_items ri ON ai.item_code = ri.item_code
                WHERE ai.allocation_code = ?
                """,
                (code,),
            ).fetchall()
            if not items:
                return _fail(f"Allocation '{code}' contains no items.")

            for item in items:
                cur = conn.execute(
                    """
                    UPDATE inventory
                    SET quantity_reserved = quantity_reserved + ?,
                        last_updated = CURRENT_TIMESTAMP
                    WHERE warehouse_code = ?
                    AND resource_code = ?
                    AND quantity_on_hand - quantity_reserved >= ?
                    """,
                    (
                        item["quantity_allocated"],
                        alloc["warehouse_code"],
                        item["resource_code"],
                        item["quantity_allocated"],
                    ),
                )
                if cur.rowcount == 0:
                    conn.rollback()
                    return _fail(
                        f"Insufficient available stock of '{item['resource_code']}' "
                        f"at '{alloc['warehouse_code']}'."
                    )

            conn.execute(
                """
                UPDATE allocations
                SET status = 'approved', approved_at = CURRENT_TIMESTAMP
                WHERE allocation_code = ?
                """,
                (code,),
            )
            conn.commit()
        return _ok(
            f"Allocation {code} approved and inventory reserved.",
            allocation_code=code,
            status="approved",
        )
    except sqlite3.Error as exc:
        return _fail(f"Database error: {exc}")


def reject_allocation(
    allocation_code: str,
    db_path: str = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    code = normalize_code(allocation_code)
    err = validate_allocation_status(code, "proposed", db_path)
    if err:
        return _fail(err)

    try:
        with get_connection(db_path) as conn:
            row = conn.execute(
                "SELECT request_code FROM allocations WHERE allocation_code = ?",
                (code,),
            ).fetchone()
            conn.execute(
                "UPDATE allocations SET status = 'rejected' WHERE allocation_code = ?",
                (code,),
            )
            _recalculate_request_status(conn, row["request_code"])
            conn.commit()
        return _ok(
            f"Allocation {code} rejected.",
            allocation_code=code,
            status="rejected",
        )
    except sqlite3.Error as exc:
        return _fail(f"Database error: {exc}")


def dispatch_allocation(
    allocation_code: str,
    db_path: str = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    code = normalize_code(allocation_code)
    err = validate_allocation_status(code, "approved", db_path)
    if err:
        return _fail(err)

    try:
        with get_connection(db_path) as conn:
            alloc = conn.execute(
                "SELECT warehouse_code FROM allocations WHERE allocation_code = ?",
                (code,),
            ).fetchone()
            items = conn.execute(
                """
                SELECT ri.resource_code, ai.item_code, ai.quantity_allocated
                FROM allocation_items ai
                JOIN request_items ri ON ai.item_code = ri.item_code
                WHERE ai.allocation_code = ?
                """,
                (code,),
            ).fetchall()
            if not items:
                return _fail(f"Allocation '{code}' contains no items.")

            for item in items:
                qty = item["quantity_allocated"]
                cur = conn.execute(
                    """
                    UPDATE inventory
                    SET quantity_on_hand = quantity_on_hand - ?,
                        quantity_reserved = quantity_reserved - ?,
                        last_updated = CURRENT_TIMESTAMP
                    WHERE warehouse_code = ?
                    AND resource_code = ?
                    AND quantity_on_hand >= ?
                    AND quantity_reserved >= ?
                    """,
                    (qty, qty, alloc["warehouse_code"], item["resource_code"], qty, qty),
                )
                if cur.rowcount == 0:
                    conn.rollback()
                    return _fail(f"Inventory inconsistency for '{item['resource_code']}'.")

                tx_code = generate_unique_code(
                    "TX", "inventory_transactions", "transaction_code", db_path
                )
                conn.execute(
                    """
                    INSERT INTO inventory_transactions (
                        transaction_code, warehouse_code, resource_code,
                        allocation_code, transaction_type, quantity_change, notes
                    )
                    VALUES (?, ?, ?, ?, 'dispatch', ?, ?)
                    """,
                    (
                        tx_code,
                        alloc["warehouse_code"],
                        item["resource_code"],
                        code,
                        -qty,
                        f"Dispatch against request item {item['item_code']}",
                    ),
                )

            conn.execute(
                "UPDATE allocations SET status = 'dispatched' WHERE allocation_code = ?",
                (code,),
            )
            conn.commit()

        from aws_s3 import upload_dispatch_manifest

        s3_res = upload_dispatch_manifest(code, db_path=db_path)
        msg = f"Allocation {code} dispatched from {alloc['warehouse_code']}."
        if s3_res.get("uploaded"):
            msg += f" Dispatch manifest uploaded to {s3_res['s3_uri']}."
        elif not s3_res.get("skipped"):
            msg += f" (S3 manifest upload failed: {s3_res.get('error')})"

        return _ok(
            msg,
            allocation_code=code,
            status="dispatched",
            s3_manifest=s3_res,
        )
    except sqlite3.Error as exc:
        return _fail(f"Database error: {exc}")


def confirm_delivery(
    allocation_code: str,
    db_path: str = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    code = normalize_code(allocation_code)
    err = validate_allocation_status(code, "dispatched", db_path)
    if err:
        return _fail(err)

    try:
        with get_connection(db_path) as conn:
            alloc = conn.execute(
                "SELECT request_code FROM allocations WHERE allocation_code = ?",
                (code,),
            ).fetchone()
            items = conn.execute(
                """
                SELECT item_code, quantity_allocated
                FROM allocation_items
                WHERE allocation_code = ?
                """,
                (code,),
            ).fetchall()
            if not items:
                return _fail(f"Allocation '{code}' contains no items.")

            for item in items:
                qty = item["quantity_allocated"]
                cur = conn.execute(
                    """
                    UPDATE request_items
                    SET quantity_delivered = quantity_delivered + ?
                    WHERE item_code = ?
                    AND quantity_delivered + ? <= quantity_required
                    """,
                    (qty, item["item_code"], qty),
                )
                if cur.rowcount == 0:
                    conn.rollback()
                    return _fail(
                        f"Delivery exceeds required quantity for item '{item['item_code']}'."
                    )

            conn.execute(
                "UPDATE allocations SET status = 'delivered' WHERE allocation_code = ?",
                (code,),
            )
            req_status = _recalculate_request_status(conn, alloc["request_code"])
            conn.commit()

        return _ok(
            f"Delivery confirmed for allocation {code}. "
            f"Request {alloc['request_code']} is now '{req_status}'.",
            allocation_code=code,
            status="delivered",
            request_status=req_status,
        )
    except sqlite3.Error as exc:
        return _fail(f"Database error: {exc}")
