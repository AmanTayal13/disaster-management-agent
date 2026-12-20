"""Deterministic closest-first allocation recommendation engine (by road distance).

Computes recommended 'proposed' allocations directly from live SQLite state
and cached/API road distances without letting the LLM guess warehouses,
distances, item codes, or quantities.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Optional

from config import DEFAULT_DB_PATH
from db import get_connection
from routing import RoutingProvider, get_or_fetch_road_distance
from validation import normalize_code, validate_request_exists


def _format_distance_note(dist_info: Optional[dict[str, Any]]) -> str:
    if not dist_info or dist_info.get("distance_km") is None:
        return "road distance unavailable"
    km = dist_info["distance_km"]
    dur = dist_info.get("duration_minutes")
    src = dist_info.get("source") or "cached"
    dur_part = f", ~{dur:.0f} min" if dur is not None else ""
    return f"{km:.2f} km by road{dur_part} ({src})"


def recommend_allocations(
    request_code: Optional[str] = None,
    db_path: str = DEFAULT_DB_PATH,
    routing_provider: Optional[RoutingProvider] = None,
) -> dict[str, Any]:
    """Generate priority-ordered, closest-first-by-road allocation recommendations.

    Strategy:
    - Evaluates either the specified request or all open (non-fulfilled) requests
      ordered by priority (critical -> high -> medium -> low), then oldest first.
    - Uses only active warehouses.
    - Computes available stock = on_hand - reserved - already_proposed so stock
      promised in existing 'proposed' allocations is never double-booked.
    - For each request, fetches/caches the road distance from every active
      warehouse to the request's supply station.
    - ALWAYS allocates each item from the CLOSEST warehouse by road first, then
      moves to the next closest warehouse for whatever remains (even if a farther
      warehouse has 100% stock).
    - Warehouses with unknown road distance are ordered AFTER all warehouses with
      verified road distances (tie-broken by highest available stock, then code)
      and flagged explicitly in `routing_warnings`.
    - Reports any unfulfilled shortfalls explicitly.
    """
    filter_code = normalize_code(request_code) if request_code else None
    if filter_code:
        err = validate_request_exists(filter_code, db_path)
        if err:
            return {
                "success": False,
                "message": err,
                "recommendations": [],
                "shortfalls": [],
                "routing_warnings": [],
                "requests_evaluated": 0,
                "already_fully_allocated": [],
            }

    routing_warnings: list[str] = []

    with get_connection(db_path) as conn:
        # 1. Fetch active warehouses
        wh_rows = conn.execute(
            """
            SELECT warehouse_code, warehouse_name, location, latitude, longitude
            FROM warehouses
            WHERE is_active = 1
            ORDER BY warehouse_code ASC
            """
        ).fetchall()
        warehouses: dict[str, dict[str, Any]] = {
            r["warehouse_code"]: dict(r) for r in wh_rows
        }

        # 2. Compute virtual available stock: on_hand - reserved - proposed allocations
        proposed_by_wh_res: dict[tuple[str, str], int] = defaultdict(int)
        for row in conn.execute(
            """
            SELECT a.warehouse_code, ri.resource_code,
                   SUM(ai.quantity_allocated) AS proposed_qty
            FROM allocations a
            JOIN allocation_items ai ON a.allocation_code = ai.allocation_code
            JOIN request_items ri ON ai.item_code = ri.item_code
            WHERE a.status = 'proposed'
            GROUP BY a.warehouse_code, ri.resource_code
            """
        ).fetchall():
            proposed_by_wh_res[(row["warehouse_code"], row["resource_code"])] = (
                row["proposed_qty"] or 0
            )

        virtual_stock: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        had_proposed_hold: set[tuple[str, str]] = set()
        for row in conn.execute(
            """
            SELECT i.warehouse_code, i.resource_code,
                   i.quantity_on_hand, i.quantity_reserved
            FROM inventory i
            JOIN warehouses w ON i.warehouse_code = w.warehouse_code
            WHERE w.is_active = 1
            """
        ).fetchall():
            wh_code = row["warehouse_code"]
            res_code = row["resource_code"]
            proposed_qty = proposed_by_wh_res.get((wh_code, res_code), 0)
            if proposed_qty > 0:
                had_proposed_hold.add((wh_code, res_code))
            virtual_stock[wh_code][res_code] = max(
                0, row["quantity_on_hand"] - row["quantity_reserved"] - proposed_qty
            )

        # 3. Fetch target requests ordered by priority then age
        req_query = """
            SELECT request_code, location_name, people_affected, priority, status, created_at
            FROM requests
            WHERE status != 'fulfilled'
        """
        req_params: list[str] = []
        if filter_code:
            req_query += " AND request_code = ?"
            req_params.append(filter_code)
        req_query += """
            ORDER BY
                CASE priority
                    WHEN 'critical' THEN 1
                    WHEN 'high' THEN 2
                    WHEN 'medium' THEN 3
                    WHEN 'low' THEN 4
                END,
                created_at ASC,
                request_code ASC
        """
        requests_rows = conn.execute(req_query, req_params).fetchall()

        if filter_code and not requests_rows:
            return {
                "success": True,
                "message": f"Request {filter_code} is already fulfilled.",
                "recommendations": [],
                "shortfalls": [],
                "routing_warnings": [],
                "requests_evaluated": 0,
                "already_fully_allocated": [],
            }

        # 4. Preload existing allocated quantities per item_code
        allocated_by_item: dict[str, int] = defaultdict(int)
        for row in conn.execute(
            """
            SELECT ai.item_code, SUM(ai.quantity_allocated) AS total_allocated
            FROM allocation_items ai
            JOIN allocations a ON ai.allocation_code = a.allocation_code
            WHERE a.status IN ('proposed', 'approved', 'dispatched')
            GROUP BY ai.item_code
            """
        ).fetchall():
            allocated_by_item[row["item_code"]] = row["total_allocated"] or 0

        # 5. Load request items up front
        req_items_map: dict[str, list[dict[str, Any]]] = {}
        for req in requests_rows:
            rc = req["request_code"]
            item_rows = conn.execute(
                """
                SELECT
                    ri.item_code,
                    ri.resource_code,
                    rt.resource_name,
                    rt.unit,
                    ri.quantity_required,
                    ri.quantity_delivered
                FROM request_items ri
                JOIN resource_types rt ON ri.resource_code = rt.resource_code
                WHERE ri.request_code = ?
                ORDER BY ri.item_code ASC
                """,
                (rc,),
            ).fetchall()
            req_items_map[rc] = [dict(r) for r in item_rows]

    # 6. Resolve road distances (outside the read connection so cache writes never deadlock)
    recommendations: list[dict[str, Any]] = []
    shortfalls: list[dict[str, Any]] = []
    already_fully_allocated: list[str] = []
    station_distances: dict[str, dict[str, dict[str, Any]]] = {}

    for req in requests_rows:
        rc = req["request_code"]
        station = req["location_name"]

        unallocated_items: list[dict[str, Any]] = []
        for ir in req_items_map[rc]:
            remaining = (
                ir["quantity_required"]
                - ir["quantity_delivered"]
                - allocated_by_item.get(ir["item_code"], 0)
            )
            if remaining > 0:
                unallocated_items.append(
                    {
                        "item_code": ir["item_code"],
                        "resource_code": ir["resource_code"],
                        "resource_name": ir["resource_name"],
                        "unit": ir["unit"],
                        "remaining": remaining,
                    }
                )

        if not unallocated_items:
            already_fully_allocated.append(rc)
            continue

        station_key = station.strip().casefold()
        if station_key not in station_distances:
            dist_map: dict[str, dict[str, Any]] = {}
            for wh_code in sorted(warehouses.keys()):
                dist_res = get_or_fetch_road_distance(
                    warehouse_code=wh_code,
                    station_name=station,
                    provider=routing_provider,
                    db_path=db_path,
                )
                dist_map[wh_code] = dist_res
                if not dist_res["success"]:
                    warn = dist_res.get("error") or f"No road distance for {wh_code} ↔ '{station}'."
                    if warn not in routing_warnings:
                        routing_warnings.append(warn)
            station_distances[station_key] = dist_map

        dist_map = station_distances[station_key]

        # Strict closest-first ranking per request (unknown distances ranked last)
        def _wh_rank_key(wh_code: str, res_code: str) -> tuple[int, float, int, str]:
            info = dist_map.get(wh_code)
            dist = info.get("distance_km") if info and info.get("success") else None
            avail = virtual_stock[wh_code].get(res_code, 0)
            if dist is not None:
                return (0, float(dist), -avail, wh_code)
            return (1, float("inf"), -avail, wh_code)

        # Also track overall road-distance rank among all active warehouses
        ordered_wh_for_display = sorted(
            warehouses.keys(),
            key=lambda w: (
                0 if (dist_map.get(w, {}).get("success") and dist_map[w].get("distance_km") is not None) else 1,
                float(dist_map[w]["distance_km"])
                if (dist_map.get(w, {}).get("success") and dist_map[w].get("distance_km") is not None)
                else float("inf"),
                w,
            ),
        )
        distance_rank = {w: idx for idx, w in enumerate(ordered_wh_for_display, start=1)}

        grouped_by_wh: dict[str, list[dict[str, Any]]] = defaultdict(list)
        hold_note_by_wh: dict[str, bool] = defaultdict(bool)

        for it in unallocated_items:
            needed = it["remaining"]
            res_code = it["resource_code"]
            wh_options = sorted(
                (
                    wh_code
                    for wh_code in warehouses
                    if virtual_stock[wh_code].get(res_code, 0) > 0
                ),
                key=lambda w: _wh_rank_key(w, res_code),
            )

            for wh_code in wh_options:
                if needed <= 0:
                    break
                avail = virtual_stock[wh_code][res_code]
                take = min(avail, needed)
                virtual_stock[wh_code][res_code] -= take
                needed -= take
                if (wh_code, res_code) in had_proposed_hold:
                    hold_note_by_wh[wh_code] = True
                grouped_by_wh[wh_code].append(
                    {
                        "item_code": it["item_code"],
                        "resource_code": res_code,
                        "resource_name": it["resource_name"],
                        "unit": it["unit"],
                        "quantity_allocated": take,
                    }
                )

            if needed > 0:
                shortfalls.append(
                    {
                        "request_code": rc,
                        "location_name": station,
                        "item_code": it["item_code"],
                        "resource_code": res_code,
                        "resource_name": it["resource_name"],
                        "unit": it["unit"],
                        "unfulfilled_quantity": needed,
                    }
                )

        wh_count = len(grouped_by_wh)
        has_shortfall_for_req = any(sf["request_code"] == rc for sf in shortfalls)

        # Output allocations ordered closest-first by road
        sorted_selected_whs = sorted(
            grouped_by_wh.keys(),
            key=lambda w: (distance_rank[w], w),
        )
        for wh_code in sorted_selected_whs:
            dist_info = dist_map.get(wh_code)
            has_dist = bool(dist_info and dist_info.get("success") and dist_info.get("distance_km") is not None)
            dist_km = dist_info["distance_km"] if has_dist else None
            dur_min = dist_info.get("duration_minutes") if has_dist else None
            dist_src = dist_info.get("source") if has_dist else None
            rank = distance_rank[wh_code]
            dist_text = _format_distance_note(dist_info if has_dist else None)

            if not has_dist:
                reason = "Road distance unavailable — fallback by highest available stock"
            elif wh_count == 1 and not has_shortfall_for_req:
                reason = f"Closest warehouse by road (rank #{rank}, {dist_text}) covers full remaining demand"
            elif wh_count > 1:
                reason = f"Closest-first split ({wh_count} warehouses) — rank #{rank} ({dist_text})"
            else:
                reason = f"Closest warehouse by road (rank #{rank}, {dist_text}) — partial fulfillment"

            if hold_note_by_wh[wh_code]:
                reason += " (after accounting for pending proposed allocations)"

            recommendations.append(
                {
                    "request_code": rc,
                    "location_name": station,
                    "priority": req["priority"],
                    "people_affected": req["people_affected"],
                    "warehouse_code": wh_code,
                    "warehouse_name": warehouses[wh_code]["warehouse_name"],
                    "distance_km": dist_km,
                    "duration_minutes": dur_min,
                    "distance_source": dist_src,
                    "distance_rank": rank,
                    "items": grouped_by_wh[wh_code],
                    "reason": reason,
                    "notes": f"AI recommended: {reason}",
                }
            )

    return {
        "success": True,
        "message": f"Generated {len(recommendations)} allocation recommendation(s).",
        "recommendations": recommendations,
        "shortfalls": shortfalls,
        "routing_warnings": routing_warnings,
        "requests_evaluated": len(requests_rows),
        "already_fully_allocated": already_fully_allocated,
    }
