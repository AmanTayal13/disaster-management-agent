"""Interactive Leaflet map builder for warehouses, supply stations, and road routes.

Uses pure Python stdlib + Leaflet.js (no extra pip dependencies required):
- Warehouses: house SVG icon
- Supply stations: colour-coded circle by highest open request priority
- Approved (and optionally dispatched) allocations: real road polylines via OSRM
  (cached in SQLite `route_geometries`), with a clearly marked dashed straight-line
  fallback only if road geometry cannot be fetched.
"""

from __future__ import annotations

import html
import json
from collections import defaultdict
from typing import Any

from config import DEFAULT_DB_PATH
from db import get_connection
from routing import get_or_fetch_route_geometry

PRIORITY_ORDER = {"critical": 1, "high": 2, "medium": 3, "low": 4, "none": 5}

PRIORITY_COLORS = {
    "critical": "#dc2626",  # red
    "high": "#f97316",      # orange
    "medium": "#eab308",    # amber/yellow
    "low": "#22c55e",       # green
    "none": "#64748b",      # slate grey (no open request)
}

ROUTE_COLORS = {
    "approved": "#2563eb",    # solid blue
    "dispatched": "#16a34a",  # dashed green
}


def build_map_data(
    db_path: str = DEFAULT_DB_PATH,
    include_dispatched: bool = True,
    fetch_missing_routes: bool = True,
) -> dict[str, Any]:
    """Assemble warehouses, priority-colored stations, and approved/dispatched road routes."""
    allowed_statuses = ("approved", "dispatched") if include_dispatched else ("approved",)
    missing_coords: list[str] = []

    with get_connection(db_path) as conn:
        wh_rows = conn.execute(
            """
            SELECT warehouse_code, warehouse_name, location, latitude, longitude
            FROM warehouses
            WHERE is_active = 1
            ORDER BY warehouse_code
            """
        ).fetchall()

        inv_by_wh: dict[str, list[str]] = defaultdict(list)
        for row in conn.execute(
            """
            SELECT i.warehouse_code, i.resource_code, rt.unit,
                   (i.quantity_on_hand - i.quantity_reserved) AS avail
            FROM inventory i
            JOIN resource_types rt ON i.resource_code = rt.resource_code
            ORDER BY i.resource_code
            """
        ).fetchall():
            inv_by_wh[row["warehouse_code"]].append(
                f"{row['resource_code']}: {row['avail']} {row['unit']}"
            )

        warehouses: list[dict[str, Any]] = []
        wh_coords: dict[str, tuple[float, float]] = {}
        for w in wh_rows:
            if w["latitude"] is None or w["longitude"] is None:
                missing_coords.append(f"Warehouse {w['warehouse_code']} ({w['warehouse_name']})")
                continue
            lat, lon = float(w["latitude"]), float(w["longitude"])
            wh_coords[w["warehouse_code"]] = (lat, lon)
            warehouses.append(
                {
                    "warehouse_code": w["warehouse_code"],
                    "warehouse_name": w["warehouse_name"],
                    "location": w["location"],
                    "lat": lat,
                    "lon": lon,
                    "stock_summary": inv_by_wh.get(w["warehouse_code"], []),
                }
            )

        # Supply stations merged from supply_stations + requests + users
        station_rows: dict[str, dict[str, Any]] = {}
        for s in conn.execute(
            "SELECT station_name, location, latitude, longitude FROM supply_stations"
        ).fetchall():
            station_rows[s["station_name"].casefold()] = dict(s)
        for r in conn.execute("SELECT DISTINCT location_name FROM requests").fetchall():
            name = (r["location_name"] or "").strip()
            if name and name.casefold() not in station_rows:
                station_rows[name.casefold()] = {
                    "station_name": name,
                    "location": "",
                    "latitude": None,
                    "longitude": None,
                }

        # Open requests grouped by station
        open_reqs_by_station: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for req in conn.execute(
            """
            SELECT request_code, location_name, people_affected, priority, status
            FROM requests
            WHERE status != 'fulfilled'
            ORDER BY created_at ASC
            """
        ).fetchall():
            open_reqs_by_station[req["location_name"].strip().casefold()].append(dict(req))

        stations: list[dict[str, Any]] = []
        st_coords: dict[str, tuple[float, float]] = {}
        for key, s in sorted(station_rows.items()):
            if s["latitude"] is None or s["longitude"] is None:
                missing_coords.append(f"Supply Station '{s['station_name']}'")
                continue
            lat, lon = float(s["latitude"]), float(s["longitude"])
            st_coords[key] = (lat, lon)
            reqs = open_reqs_by_station.get(key, [])
            if reqs:
                highest_prio = min(
                    (r["priority"].strip().lower() for r in reqs),
                    key=lambda p: PRIORITY_ORDER.get(p, 99),
                )
            else:
                highest_prio = "none"
            stations.append(
                {
                    "station_name": s["station_name"],
                    "location": s.get("location") or "",
                    "lat": lat,
                    "lon": lon,
                    "priority": highest_prio,
                    "color": PRIORITY_COLORS.get(highest_prio, PRIORITY_COLORS["none"]),
                    "open_requests": reqs,
                }
            )

        # Approved (and optionally dispatched) allocations
        placeholders = ",".join("?" for _ in allowed_statuses)
        alloc_rows = conn.execute(
            f"""
            SELECT a.allocation_code, a.request_code, a.warehouse_code, a.status,
                   w.warehouse_name, r.location_name, r.priority
            FROM allocations a
            JOIN warehouses w ON a.warehouse_code = w.warehouse_code
            JOIN requests r ON a.request_code = r.request_code
            WHERE a.status IN ({placeholders})
            ORDER BY a.status, a.allocation_code
            """,
            allowed_statuses,
        ).fetchall()

        items_by_alloc: dict[str, list[str]] = defaultdict(list)
        for it in conn.execute(
            """
            SELECT ai.allocation_code, ri.resource_code, rt.unit, ai.quantity_allocated
            FROM allocation_items ai
            JOIN request_items ri ON ai.item_code = ri.item_code
            JOIN resource_types rt ON ri.resource_code = rt.resource_code
            ORDER BY ai.item_code
            """
        ).fetchall():
            items_by_alloc[it["allocation_code"]].append(
                f"{it['resource_code']}: {it['quantity_allocated']} {it['unit']}"
            )

    routes: list[dict[str, Any]] = []
    route_warnings: list[str] = []
    for a in alloc_rows:
        wh_code = a["warehouse_code"]
        st_name = a["location_name"]
        st_key = st_name.strip().casefold()
        if wh_code not in wh_coords or st_key not in st_coords:
            route_warnings.append(
                f"Cannot draw route for {a['allocation_code']} ({wh_code} → {st_name}): missing coordinates."
            )
            continue

        points = None
        dist_km = None
        dur_min = None
        is_road = False

        if fetch_missing_routes:
            geom = get_or_fetch_route_geometry(wh_code, st_name, db_path=db_path)
            if geom["success"]:
                points = geom["points"]
                dist_km = geom.get("distance_km")
                dur_min = geom.get("duration_minutes")
                is_road = True
            else:
                route_warnings.append(
                    f"Road curve unavailable for {a['allocation_code']} ({wh_code} → {st_name}); showing straight line."
                )

        if points is None:
            points = [list(wh_coords[wh_code]), list(st_coords[st_key])]

        routes.append(
            {
                "allocation_code": a["allocation_code"],
                "request_code": a["request_code"],
                "warehouse_code": wh_code,
                "warehouse_name": a["warehouse_name"],
                "station_name": st_name,
                "status": a["status"],
                "color": ROUTE_COLORS.get(a["status"], "#2563eb"),
                "points": points,
                "is_road": is_road,
                "distance_km": dist_km,
                "duration_minutes": dur_min,
                "items": items_by_alloc.get(a["allocation_code"], []),
            }
        )

    return {
        "warehouses": warehouses,
        "stations": stations,
        "routes": routes,
        "missing_coords": missing_coords,
        "route_warnings": route_warnings,
    }


def _warehouse_popup_html(w: dict[str, Any]) -> str:
    stock_html = (
        "<br/>".join(html.escape(s) for s in w["stock_summary"])
        if w["stock_summary"]
        else "No available stock"
    )
    return (
        f"<b>🏠 {html.escape(w['warehouse_code'])} — {html.escape(w['warehouse_name'])}</b><br/>"
        f"{html.escape(w['location'])}<br/>"
        f"<small><b>Available Stock:</b><br/>{stock_html}</small>"
    )


def _station_popup_html(s: dict[str, Any]) -> str:
    loc_line = f"{html.escape(s['location'])}<br/>" if s["location"] else ""
    if s["open_requests"]:
        reqs_html = "<br/>".join(
            f"{html.escape(r['request_code'])}: {html.escape(r['priority'].upper())} ({html.escape(r['status'])}, {r['people_affected']} people)"
            for r in s["open_requests"]
        )
    else:
        reqs_html = "No open requests"
    return (
        f"<b>{html.escape(s['station_name'])}</b><br/>"
        f"{loc_line}"
        f"Highest Priority: <b style='color:{s['color']}'>{html.escape(s['priority'].upper())}</b><br/>"
        f"<small>{reqs_html}</small>"
    )


def _route_popup_html(r: dict[str, Any]) -> str:
    items_html = "<br/>".join(html.escape(i) for i in r["items"]) or "No items"
    dist_line = ""
    if r["distance_km"] is not None:
        dur = f" (~{r['duration_minutes']:.0f} min)" if r["duration_minutes"] is not None else ""
        dist_line = f"Distance: <b>{r['distance_km']:.2f} km</b>{dur}<br/>"
    route_type = "Road route (OSRM)" if r["is_road"] else "Approx. straight line"
    return (
        f"<b>{html.escape(r['allocation_code'])} [{html.escape(r['status'].upper())}]</b><br/>"
        f"{html.escape(r['warehouse_code'])} → {html.escape(r['station_name'])}<br/>"
        f"Request: {html.escape(r['request_code'])}<br/>"
        f"{dist_line}"
        f"<i>{route_type}</i><br/>"
        f"<small><b>Items:</b><br/>{items_html}</small>"
    )


def render_map_html(map_data: dict[str, Any], height: int = 560) -> str:
    """Render an interactive Leaflet map HTML string safe for st.components.v1.html."""
    warehouses_js = [
        {
            "lat": w["lat"],
            "lon": w["lon"],
            "label": f"{w['warehouse_code']} — {w['warehouse_name']}",
            "popup": _warehouse_popup_html(w),
        }
        for w in map_data["warehouses"]
    ]
    stations_js = [
        {
            "lat": s["lat"],
            "lon": s["lon"],
            "color": s["color"],
            "label": f"{s['station_name']} ({s['priority'].upper()})",
            "popup": _station_popup_html(s),
        }
        for s in map_data["stations"]
    ]
    routes_js = [
        {
            "points": r["points"],
            "color": r["color"],
            "status": r["status"],
            "is_road": r["is_road"],
            "label": f"{r['allocation_code']}: {r['warehouse_code']} → {r['station_name']}",
            "popup": _route_popup_html(r),
        }
        for r in map_data["routes"]
    ]

    data_json = json.dumps(
        {
            "warehouses": warehouses_js,
            "stations": stations_js,
            "routes": routes_js,
        }
    )

    return f"""<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
  <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
  <style>
    html, body, #map {{
      margin: 0;
      padding: 0;
      width: 100%;
      height: {int(height)}px;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }}
    .wh-house-marker {{
      background: #1e3a8a;
      border: 2px solid #ffffff;
      border-radius: 8px;
      box-shadow: 0 2px 6px rgba(0, 0, 0, 0.35);
      display: flex;
      align-items: center;
      justify-content: center;
    }}
    .legend {{
      background: rgba(255, 255, 255, 0.94);
      padding: 10px 12px;
      border-radius: 8px;
      box-shadow: 0 2px 8px rgba(0, 0, 0, 0.2);
      line-height: 1.55;
      font-size: 12px;
      color: #1e293b;
    }}
    .legend-title {{
      font-weight: 700;
      margin-bottom: 4px;
    }}
    .legend-row {{
      display: flex;
      align-items: center;
      gap: 7px;
    }}
    .dot {{
      width: 11px;
      height: 11px;
      border-radius: 50%;
      border: 1.5px solid #ffffff;
      box-shadow: 0 0 0 1px rgba(0,0,0,0.25);
      display: inline-block;
    }}
    .line-solid {{
      width: 20px;
      height: 0;
      border-top: 3px solid #2563eb;
      display: inline-block;
    }}
    .line-dashed {{
      width: 20px;
      height: 0;
      border-top: 3px dashed #16a34a;
      display: inline-block;
    }}
  </style>
</head>
<body>
  <div id="map"></div>
  <script>
    const MAP_DATA = {data_json};
    const map = L.map("map").setView([22.5, 71.2], 7);

    L.tileLayer("https://{{s}}.tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png", {{
      maxZoom: 18,
      attribution: "&copy; OpenStreetMap contributors"
    }}).addTo(map);

    const bounds = [];

    // Draw road routes first so markers sit cleanly on top
    for (const r of MAP_DATA.routes) {{
      const isDashed = r.status === "dispatched" || !r.is_road;
      const line = L.polyline(r.points, {{
        color: r.color,
        weight: r.is_road ? 4 : 3,
        opacity: r.is_road ? 0.88 : 0.65,
        dashArray: isDashed ? "8, 7" : null
      }}).addTo(map);
      line.bindTooltip(r.label);
      line.bindPopup(r.popup);
      for (const pt of r.points) bounds.push(pt);
    }}

    // House SVG icon for warehouses
    const houseIcon = L.divIcon({{
      className: "wh-house-marker",
      html: `<svg xmlns="http://www.w3.org/2000/svg" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="white" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 10.5L12 3l9 7.5"/><path d="M5 9.5V20a1 1 0 0 0 1 1h12a1 1 0 0 0 1-1V9.5"/><path d="M9 21v-6h6v6"/></svg>`,
      iconSize: [30, 30],
      iconAnchor: [15, 15],
      popupAnchor: [0, -14]
    }});

    for (const w of MAP_DATA.warehouses) {{
      const marker = L.marker([w.lat, w.lon], {{ icon: houseIcon }}).addTo(map);
      marker.bindTooltip(w.label);
      marker.bindPopup(w.popup);
      bounds.push([w.lat, w.lon]);
    }}

    // Colour-coded circle markers for supply stations
    for (const s of MAP_DATA.stations) {{
      const circle = L.circleMarker([s.lat, s.lon], {{
        radius: 10,
        fillColor: s.color,
        color: "#ffffff",
        weight: 2.5,
        opacity: 1,
        fillOpacity: 0.92
      }}).addTo(map);
      circle.bindTooltip(s.label);
      circle.bindPopup(s.popup);
      bounds.push([s.lat, s.lon]);
    }}

    if (bounds.length > 0) {{
      map.fitBounds(bounds, {{ padding: [45, 45], maxZoom: 12 }});
    }}

    // Legend
    const legend = L.control({{ position: "bottomright" }});
    legend.onAdd = function() {{
      const div = L.DomUtil.create("div", "legend");
      div.innerHTML = `
        <div class="legend-title">Map Legend</div>
        <div class="legend-row"><span style="font-size:13px;">🏠</span> Warehouse</div>
        <div class="legend-title" style="margin-top:6px;">Supply Station Priority</div>
        <div class="legend-row"><span class="dot" style="background:#dc2626"></span> Critical</div>
        <div class="legend-row"><span class="dot" style="background:#f97316"></span> High</div>
        <div class="legend-row"><span class="dot" style="background:#eab308"></span> Medium</div>
        <div class="legend-row"><span class="dot" style="background:#22c55e"></span> Low</div>
        <div class="legend-row"><span class="dot" style="background:#64748b"></span> No open request</div>
        <div class="legend-title" style="margin-top:6px;">Routes</div>
        <div class="legend-row"><span class="line-solid"></span> Approved (ready to dispatch)</div>
        <div class="legend-row"><span class="line-dashed"></span> Dispatched</div>
      `;
      return div;
    }};
    legend.addTo(map);
  </script>
</body>
</html>
"""
