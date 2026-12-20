"""Tests for API-key road-distance routing, caching, and closest-first allocation."""

from collections import deque
import io
import json
from unittest.mock import patch

from db import init_db
from operations import (
    create_request,
    register_resource,
    register_warehouse,
    update_inventory,
)
from recommender import recommend_allocations
from routing import (
    GoogleMapsDistanceMatrixProvider,
    OpenRouteServiceProvider,
    get_cached_distance,
    get_or_fetch_road_distance,
    set_manual_distance,
    update_warehouse_coordinates,
    upsert_supply_station,
)
from schemas import IntentClassification, RequestCodeExtraction
from workflows import process_turn


class FakeRoutingProvider:
    name = "fake_router"

    def __init__(self, distance_map):
        self.distance_map = distance_map
        self.calls = 0

    def driving_distance(
        self,
        origin_label,
        origin_lat,
        origin_lon,
        dest_label,
        dest_lat,
        dest_lon,
    ):
        self.calls += 1
        key = (origin_label, dest_label)
        if key not in self.distance_map:
            return {"success": False, "error": f"No route for {origin_label} -> {dest_label}"}
        km, mins = self.distance_map[key]
        return {"success": True, "distance_km": km, "duration_minutes": mins, "source": self.name}


class ScriptedExtractor:
    def __init__(self, responses):
        self._responses = deque(responses)

    def extract(self, schema, prompt):
        item = self._responses.popleft()
        assert isinstance(item, schema)
        return item


def _setup_three_warehouses(tmp_path):
    db = str(tmp_path / "routing.db")
    init_db(db)
    register_warehouse("Near Depot", "City A", warehouse_code="WH01", db_path=db)
    register_warehouse("Mid Depot", "City B", warehouse_code="WH02", db_path=db)
    register_warehouse("Far Depot", "City C", warehouse_code="WH03", db_path=db)
    register_resource("Drinking Water", "litres", resource_code="WATER", db_path=db)
    register_resource("Food Packets", "packets", resource_code="FOOD", db_path=db)
    return db


def test_strict_closest_first_even_when_far_warehouse_has_full_stock(tmp_path):
    db = _setup_three_warehouses(tmp_path)
    # WH01 (closest: 8 km) has only 300 water
    # WH02 (mid: 22 km) has 150 water
    # WH03 (far: 60 km) has 2000 water (100% full stock!)
    update_inventory("WH01", "WATER", 300, "restock", db_path=db)
    update_inventory("WH02", "WATER", 150, "restock", db_path=db)
    update_inventory("WH03", "WATER", 2000, "restock", db_path=db)

    set_manual_distance("WH01", "Riverdale", 8.0, 14.0, db_path=db)
    set_manual_distance("WH02", "Riverdale", 22.5, 35.0, db_path=db)
    set_manual_distance("WH03", "Riverdale", 60.0, 80.0, db_path=db)

    req = create_request(
        "Riverdale", 100, "high", [{"resource_code": "WATER", "quantity_required": 600}], db_path=db
    )

    plan = recommend_allocations(req["request_code"], db_path=db)
    assert plan["success"] is True
    assert plan["shortfalls"] == []
    assert plan["routing_warnings"] == []

    # MUST take 300 from WH01 (8 km), 150 from WH02 (22.5 km), 150 from WH03 (60 km)
    recs = plan["recommendations"]
    assert [(r["warehouse_code"], r["distance_km"], r["items"][0]["quantity_allocated"]) for r in recs] == [
        ("WH01", 8.0, 300),
        ("WH02", 22.5, 150),
        ("WH03", 60.0, 150),
    ]
    assert [r["distance_rank"] for r in recs] == [1, 2, 3]


def test_skips_empty_closest_warehouse_and_moves_to_next_closest(tmp_path):
    db = _setup_three_warehouses(tmp_path)
    # WH01 is closest but has NO water (only FOOD); WH02 is 2nd closest with enough water
    update_inventory("WH01", "FOOD", 500, "restock", db_path=db)
    update_inventory("WH02", "WATER", 500, "restock", db_path=db)
    update_inventory("WH03", "WATER", 900, "restock", db_path=db)

    set_manual_distance("WH01", "Oak Town", 5.0, db_path=db)
    set_manual_distance("WH02", "Oak Town", 18.0, db_path=db)
    set_manual_distance("WH03", "Oak Town", 40.0, db_path=db)

    req = create_request(
        "Oak Town", 50, "medium", [{"resource_code": "WATER", "quantity_required": 400}], db_path=db
    )
    plan = recommend_allocations(req["request_code"], db_path=db)
    assert len(plan["recommendations"]) == 1
    assert plan["recommendations"][0]["warehouse_code"] == "WH02"
    assert plan["recommendations"][0]["distance_km"] == 18.0
    assert plan["recommendations"][0]["distance_rank"] == 2


def test_distance_caching_and_coord_change_invalidation(tmp_path):
    db = _setup_three_warehouses(tmp_path)
    fake = FakeRoutingProvider(
        {
            ("City A", "Riverdale"): (12.4, 21.0),
            ("City B", "Riverdale"): (30.2, 48.0),
        }
    )

    first = get_or_fetch_road_distance("WH01", "Riverdale", provider=fake, db_path=db)
    assert first["success"] is True and first["distance_km"] == 12.4 and first["cached"] is False
    assert fake.calls == 1

    # Second call uses SQLite cache — zero extra API calls
    second = get_or_fetch_road_distance("WH01", "Riverdale", provider=fake, db_path=db)
    assert second["success"] is True and second["cached"] is True and fake.calls == 1

    # Manual distance persists even when coordinates are updated
    set_manual_distance("WH02", "Riverdale", 19.0, db_path=db)
    assert update_warehouse_coordinates("WH01", 28.61, 77.20, db_path=db)["success"] is True
    assert update_warehouse_coordinates("WH02", 28.70, 77.10, db_path=db)["success"] is True
    assert get_cached_distance("WH01", "Riverdale", db_path=db) is None  # API cache cleared
    assert get_cached_distance("WH02", "Riverdale", db_path=db)["source"] == "manual"  # manual preserved


def test_missing_distance_warns_without_inventing(tmp_path):
    db = _setup_three_warehouses(tmp_path)
    update_inventory("WH01", "WATER", 200, "restock", db_path=db)
    update_inventory("WH02", "WATER", 500, "restock", db_path=db)
    # WH01 has verified distance; WH02 has NO distance and no API key configured
    set_manual_distance("WH01", "Hill Station", 15.0, 25.0, db_path=db)

    req = create_request(
        "Hill Station", 40, "high", [{"resource_code": "WATER", "quantity_required": 350}], db_path=db
    )
    with patch("routing.get_configured_provider", return_value=None):
        plan = recommend_allocations(req["request_code"], db_path=db)

    assert len(plan["routing_warnings"]) == 2  # WH02 and WH03 missing
    # WH01 (verified 15 km) MUST be picked BEFORE WH02 (unknown distance) even though WH02 has more stock
    assert [(r["warehouse_code"], r["distance_km"], r["items"][0]["quantity_allocated"]) for r in plan["recommendations"]] == [
        ("WH01", 15.0, 200),
        ("WH02", None, 150),
    ]

    # Workflow summary displays km and routing warnings clearly
    ex = ScriptedExtractor(
        [
            IntentClassification(intent="recommend_allocations"),
            RequestCodeExtraction(request_code=req["request_code"], request_evidence=req["request_code"]),
        ]
    )
    with patch("routing.get_configured_provider", return_value=None):
        reply, draft = process_turn(f"Recommend allocation for {req['request_code']}", None, ex, db_path=db)
    assert draft["status"] == "awaiting_confirmation"
    assert "15.00 km by road" in reply
    assert "WARNING — Some road distances could not be verified" in reply


def test_google_maps_and_ors_providers_parse_responses():
    # Google Maps Distance Matrix
    gm_payload = json.dumps(
        {
            "status": "OK",
            "rows": [
                {
                    "elements": [
                        {
                            "status": "OK",
                            "distance": {"value": 14320},
                            "duration": {"value": 1560},
                        }
                    ]
                }
            ],
        }
    ).encode("utf-8")

    with patch("urllib.request.urlopen", return_value=io.BytesIO(gm_payload)):
        gm = GoogleMapsDistanceMatrixProvider("dummy-key")
        res = gm.driving_distance("Metro City", None, None, "Riverdale", None, None)
    assert res["success"] is True
    assert res["distance_km"] == 14.32
    assert res["duration_minutes"] == 26.0
    assert res["source"] == "google_maps"

    # OpenRouteService requires coordinates
    ors = OpenRouteServiceProvider("dummy-key")
    err_res = ors.driving_distance("Metro City", None, None, "Riverdale", None, None)
    assert err_res["success"] is False

    ors_payload = json.dumps(
        {"routes": [{"summary": {"distance": 21800, "duration": 2100}}]}
    ).encode("utf-8")
    with patch("urllib.request.urlopen", return_value=io.BytesIO(ors_payload)):
        ok_res = ors.driving_distance("Metro City", 28.61, 77.20, "Riverdale", 28.75, 77.10)
    assert ok_res["success"] is True
    assert ok_res["distance_km"] == 21.8
    assert ok_res["duration_minutes"] == 35.0
    assert ok_res["source"] == "openrouteservice"


def test_supply_station_upsert_and_coord_validation(tmp_path):
    db = _setup_three_warehouses(tmp_path)
    bad = upsert_supply_station("Riverdale", latitude=28.5, longitude=None, db_path=db)
    assert bad["success"] is False
    ok = upsert_supply_station("Riverdale", location="Riverdale Sector 2", latitude=28.5, longitude=77.2, db_path=db)
    assert ok["success"] is True


def test_free_osrm_and_auto_geocoding(tmp_path):
    from routing import OSRMProvider, geocode_location

    geo_payload = json.dumps(
        [{"lat": "23.0225", "lon": "72.5714", "display_name": "Ahmedabad, Gujarat"}]
    ).encode("utf-8")
    osrm_payload = json.dumps(
        {"code": "Ok", "routes": [{"distance": 34500.0, "duration": 2700.0}]}
    ).encode("utf-8")

    with patch("urllib.request.urlopen", return_value=io.BytesIO(geo_payload)):
        geo = geocode_location("Ahmedabad")
    assert geo["success"] is True
    assert geo["latitude"] == 23.0225
    assert geo["longitude"] == 72.5714

    with patch("urllib.request.urlopen", return_value=io.BytesIO(osrm_payload)):
        osrm = OSRMProvider()
        route = osrm.driving_distance("A", 23.02, 72.57, "B", 23.22, 72.64)
    assert route["success"] is True
    assert route["distance_km"] == 34.5
    assert route["duration_minutes"] == 45.0
    assert route["source"] == "osrm"

    # End-to-end auto-geocoding + caching inside get_or_fetch_road_distance
    db = _setup_three_warehouses(tmp_path)
    with patch("routing.geocode_location", return_value={"success": True, "latitude": 23.0, "longitude": 72.5, "display_name": "X"}) as mock_geo, \
         patch("urllib.request.urlopen", return_value=io.BytesIO(osrm_payload)):
        res = get_or_fetch_road_distance("WH01", "Versamedi", provider=OSRMProvider(), db_path=db)
    assert res["success"] is True
    assert res["distance_km"] == 34.5
    assert res["source"] == "osrm"
    assert mock_geo.call_count == 2  # geocoded warehouse + station once and saved to SQLite
    # Cached on second call
    cached = get_cached_distance("WH01", "Versamedi", db_path=db)
    assert cached["distance_km"] == 34.5


def test_geocode_strips_village_noise_and_flags_mismatches():
    from routing import _geocode_candidates, geocode_location

    assert _geocode_candidates("Versamedi Village, Kutch") == [
        "Versamedi Village, Kutch",
        "Versamedi, Kutch",
    ]

    # First query returns empty [], fallback "Versamedi, Kutch" succeeds
    responses = [
        io.BytesIO(json.dumps([]).encode("utf-8")),
        io.BytesIO(
            json.dumps(
                [{"lat": "23.112", "lon": "70.111", "display_name": "Versamedi, Anjar, Kachchh, Gujarat"}]
            ).encode("utf-8")
        ),
    ]
    with patch("urllib.request.urlopen", side_effect=responses):
        res = geocode_location("Versamedi Village, Kutch")
    assert res["success"] is True
    assert res["matched_query"] == "Versamedi, Kutch"
    assert res["warning"] is None

    # Mismatch (typo "Ahemdabad" returning "Vadodara") emits a clear warning
    typo_resp = io.BytesIO(
        json.dumps(
            [{"lat": "22.296681", "lon": "73.253572", "display_name": "Vadodara, Gujarat, India"}]
        ).encode("utf-8")
    )
    with patch("urllib.request.urlopen", return_value=typo_resp):
        res2 = geocode_location("Ahemdabad, Gujarat")
    assert res2["success"] is True
    assert res2["warning"] is not None
    assert "Vadodara" in res2["warning"]


def test_bhuj_and_ahmedabad_to_versamedi_split(tmp_path):
    db = str(tmp_path / "kutch.db")
    init_db(db)
    register_warehouse("Bhuj Depot", "Bhuj, Kutch, Gujarat", warehouse_code="WHBHUJ", db_path=db)
    register_warehouse("Ahmedabad Depot", "Ahmedabad, Gujarat", warehouse_code="WHAHD", db_path=db)
    register_resource("Food Packets", "packets", resource_code="FOOD", db_path=db)
    update_inventory("WHBHUJ", "FOOD", 500, "restock", db_path=db)
    update_inventory("WHAHD", "FOOD", 2000, "restock", db_path=db)

    set_manual_distance("WHBHUJ", "Versamedi Village, Kutch", 45.0, 60.0, db_path=db)
    set_manual_distance("WHAHD", "Versamedi Village, Kutch", 300.0, 330.0, db_path=db)

    req = create_request(
        "Versamedi Village, Kutch",
        300,
        "medium",
        [{"resource_code": "FOOD", "quantity_required": 900}],
        db_path=db,
    )
    plan = recommend_allocations(req["request_code"], db_path=db)
    assert plan["routing_warnings"] == []
    assert plan["shortfalls"] == []
    assert [
        (r["warehouse_code"], r["items"][0]["quantity_allocated"])
        for r in plan["recommendations"]
    ] == [("WHBHUJ", 500), ("WHAHD", 400)]

