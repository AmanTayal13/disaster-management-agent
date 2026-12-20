"""Live SQLite catalog snapshots used to ground LLM extraction."""

from __future__ import annotations

from typing import Any

from config import DEFAULT_DB_PATH
from db import get_connection


def fetch_catalog_context(db_path: str = DEFAULT_DB_PATH) -> dict[str, Any]:
    """Return current DB entities as plain dicts for extraction & grounding."""
    with get_connection(db_path) as conn:
        warehouses = [
            dict(row)
            for row in conn.execute(
                """
                SELECT warehouse_code, warehouse_name, location, is_active
                FROM warehouses
                ORDER BY warehouse_code
                """
            ).fetchall()
        ]
        resources = [
            dict(row)
            for row in conn.execute(
                """
                SELECT resource_code, resource_name, unit, description
                FROM resource_types
                ORDER BY resource_code
                """
            ).fetchall()
        ]
        requests = [
            dict(row)
            for row in conn.execute(
                """
                SELECT request_code, location_name, people_affected, priority, status
                FROM requests
                ORDER BY created_at DESC
                """
            ).fetchall()
        ]
        request_items = [
            dict(row)
            for row in conn.execute(
                """
                SELECT
                    ri.item_code,
                    ri.request_code,
                    ri.resource_code,
                    rt.resource_name,
                    rt.unit,
                    ri.quantity_required,
                    ri.quantity_delivered
                FROM request_items ri
                JOIN resource_types rt ON ri.resource_code = rt.resource_code
                ORDER BY ri.request_code, ri.item_code
                """
            ).fetchall()
        ]
        allocations = [
            dict(row)
            for row in conn.execute(
                """
                SELECT allocation_code, request_code, warehouse_code, status, notes
                FROM allocations
                ORDER BY created_at DESC
                """
            ).fetchall()
        ]

    return {
        "warehouses": warehouses,
        "resources": resources,
        "requests": requests,
        "request_items": request_items,
        "allocations": allocations,
    }
