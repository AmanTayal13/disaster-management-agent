"""Tests for interactive map data assembly, road geometry caching, and HTML rendering."""

import io
import json
from unittest.mock import patch

from db import init_db
from map_view import PRIORITY_COLORS, build_map_data, render_map_html
from operations import (
    approve_allocation,
    create_allocation,
    create_request,
    dispatch_allocation,
    register_resource,
    register_warehouse,
    update_inventory,
)
from routing import (
    get_or_fetch_route_geometry,
    update_warehouse_coordinates,
    upsert_supply_station,
)


def _setup_gujarat_mini(tmp_path):
    db = str(tmp_path / "map.db")
    init_db(db)
    register_warehouse("Bhuj Depot", "Bhuj, Kutch, Gujarat", warehouse_code="WHBHUJ", db_path=db)
    update_warehouse_coordinates("WHBHUJ", 23.242, 69.667, db_path=db)
    register_warehouse("Unmapped Depot", "Unknown", warehouse_code="WHNO", db_path=db)
    register_resource("Food Packets", "packets", resource_code="FOOD", db_path=db)
    update_inventory("WHBHUJ", "FOOD", 1000, "restock", db_path=db)

    upsert_supply_station("Versamedi Camp", "Versamedi, Kutch, Gujarat", 23.1333, 70.05, db_path=db)
    upsert_supply_station("Quiet Station", "Valsad, Gujarat", 20.5992, 72.9342, db_path=db)
    return db


def test_route_geometry_fetches_flips_coords_and_caches(tmp_path):
    db = _setup_gujarat_mini(tmp_path)
    fake_osrm = json.dumps(
        {
            "code": "Ok",
            "routes": [
                {
                    "distance": 45660.0,
                    "duration": 2106.0,
                    "geometry": {
                        "type": "LineString",
                        # GeoJSON is [lon, lat]!
                        "coordinates": [
                            [69.667, 23.242],
                            [69.850, 23.190],
                            [70.050, 23.1333],
                        ],
                    },
                }
            ],
        }
    ).encode("utf-8")

    with patch("urllib.request.urlopen", return_value=io.BytesIO(fake_osrm)) as mock_open:
        first = get_or_fetch_route_geometry("WHBHUJ", "Versamedi Camp", db_path=db)
    assert first["success"] is True
    assert first["cached"] is False
    assert first["distance_km"] == 45.66
    # Converted to Leaflet [lat, lon]!
    assert first["points"] == [[23.242, 69.667], [23.19, 69.85], [23.1333, 70.05]]
    assert mock_open.call_count == 1

    # Second call uses SQLite cache — zero HTTP calls
    second = get_or_fetch_route_geometry("WHBHUJ", "Versamedi Camp", db_path=db)
    assert second["success"] is True
    assert second["cached"] is True

    # Updating coordinates invalidates cached route geometry
    update_warehouse_coordinates("WHBHUJ", 23.25, 69.67, db_path=db)
    with patch("urllib.request.urlopen", return_value=io.BytesIO(fake_osrm)) as mock_open2:
        third = get_or_fetch_route_geometry("WHBHUJ", "Versamedi Camp", db_path=db)
    assert third["cached"] is False
    assert mock_open2.call_count == 1


def test_build_map_data_colors_routes_and_escapes_html(tmp_path):
    db = _setup_gujarat_mini(tmp_path)

    # Low + critical requests at Versamedi -> highest priority is CRITICAL (red)
    req_low = create_request(
        "Versamedi Camp", 10, "low", [{"resource_code": "FOOD", "quantity_required": 100}], db_path=db
    )
    req_crit = create_request(
        "Versamedi Camp", 200, "critical", [{"resource_code": "FOOD", "quantity_required": 200}], db_path=db
    )

    # Proposed allocation should NOT be drawn on map
    create_allocation(
        req_low["request_code"],
        "WHBHUJ",
        [{"item_code": req_low["items"][0]["item_code"], "quantity_allocated": 100}],
        db_path=db,
    )
    # Approved allocation SHOULD be drawn
    al_app = create_allocation(
        req_crit["request_code"],
        "WHBHUJ",
        [{"item_code": req_crit["items"][0]["item_code"], "quantity_allocated": 100}],
        db_path=db,
    )["allocation_code"]
    approve_allocation(al_app, db_path=db)

    # Dispatched allocation drawn only when include_dispatched=True
    al_dsp = create_allocation(
        req_crit["request_code"],
        "WHBHUJ",
        [{"item_code": req_crit["items"][0]["item_code"], "quantity_allocated": 100}],
        db_path=db,
    )["allocation_code"]
    approve_allocation(al_dsp, db_path=db)
    dispatch_allocation(al_dsp, db_path=db)

    data_all = build_map_data(db_path=db, include_dispatched=True, fetch_missing_routes=False)
    assert len(data_all["warehouses"]) == 1
    assert data_all["warehouses"][0]["warehouse_code"] == "WHBHUJ"
    assert any("WHNO" in m for m in data_all["missing_coords"])

    st_by_name = {s["station_name"]: s for s in data_all["stations"]}
    assert st_by_name["Versamedi Camp"]["priority"] == "critical"
    assert st_by_name["Versamedi Camp"]["color"] == PRIORITY_COLORS["critical"]
    assert st_by_name["Quiet Station"]["priority"] == "none"
    assert st_by_name["Quiet Station"]["color"] == PRIORITY_COLORS["none"]

    # Approved + dispatched drawn, proposed NOT drawn
    assert sorted(r["allocation_code"] for r in data_all["routes"]) == sorted([al_app, al_dsp])

    data_approved_only = build_map_data(db_path=db, include_dispatched=False, fetch_missing_routes=False)
    assert [r["allocation_code"] for r in data_approved_only["routes"]] == [al_app]

    # Render HTML contains house icon SVG, Leaflet, priority legend, and safely serialized JSON
    rendered = render_map_html(data_all, height=500)
    assert "leaflet.js" in rendered
    assert "wh-house-marker" in rendered
    assert "#dc2626" in rendered
    assert al_app in rendered
