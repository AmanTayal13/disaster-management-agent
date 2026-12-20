"""Road-distance routing providers (Google Maps / OpenRouteService) and SQLite cache."""

from __future__ import annotations

import json
import re
import sqlite3
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Optional, Protocol

from config import (
    DEFAULT_DB_PATH,
    GOOGLE_MAPS_API_KEY,
    ORS_API_KEY,
    ROUTING_PROVIDER,
    ROUTING_TIMEOUT_SECONDS,
)
from db import get_connection
from validation import normalize_code, validate_warehouse_exists


class RoutingProvider(Protocol):
    """Protocol for computing driving distance between a warehouse and station."""

    name: str

    def driving_distance(
        self,
        origin_label: str,
        origin_lat: Optional[float],
        origin_lon: Optional[float],
        dest_label: str,
        dest_lat: Optional[float],
        dest_lon: Optional[float],
    ) -> dict[str, Any]:
        ...


_USER_AGENT = "disaster-management-agent/1.0 (routing-prototype)"


def _format_latlon(lat: float, lon: float) -> str:
    return f"{lat:.6f},{lon:.6f}"


def _valid_coords(lat: Optional[float], lon: Optional[float]) -> bool:
    if lat is None or lon is None:
        return False
    return -90.0 <= float(lat) <= 90.0 and -180.0 <= float(lon) <= 180.0


_ADMIN_NOISE_RE = re.compile(
    r"\b(village|vill\.?|gram\s+panchayat|panchayat|taluka|tehsil|dist\.?|district|block|mandal|subdistrict)\b",
    re.IGNORECASE,
)


def _geocode_candidates(query: str) -> list[str]:
    """Generate progressively cleaned geocoding queries (e.g. 'Versamedi Village, Kutch' -> 'Versamedi, Kutch')."""
    base = " ".join(query.split()).strip(" ,")
    if not base:
        return []

    candidates: list[str] = [base]

    stripped = _ADMIN_NOISE_RE.sub("", base)
    parts = [" ".join(p.split()) for p in stripped.split(",")]
    cleaned = ", ".join(p for p in parts if p)
    if cleaned and cleaned.casefold() != base.casefold():
        candidates.append(cleaned)

    # Also handle common Indian spelling variant without adding hardcoded city lists
    return candidates


def _looks_like_mismatch(query: str, display_name: str) -> bool:
    """Flag when a geocoded display_name shares no meaningful token with the query's first segment."""
    first_seg = query.split(",")[0]
    q_tokens = {
        tok
        for tok in re.findall(r"[a-z0-9]+", _ADMIN_NOISE_RE.sub("", first_seg).casefold())
        if len(tok) >= 3
    }
    if not q_tokens:
        return False
    d_lower = display_name.casefold()
    return not any(tok in d_lower for tok in q_tokens)


def geocode_location(
    query: str,
    timeout: float = ROUTING_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Geocode a text place/address to (lat, lon) using free OpenStreetMap Nominatim."""
    candidates = _geocode_candidates(query or "")
    if not candidates:
        return {"success": False, "error": "Location text is empty."}

    last_error = f"No coordinates found for '{query.strip()}'."
    for idx, cand in enumerate(candidates):
        if idx > 0:
            time.sleep(0.2)
        params = urllib.parse.urlencode({"q": cand, "format": "json", "limit": 1})
        url = f"https://nominatim.openstreetmap.org/search?{params}"
        req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last_error = f"Geocoding failed for '{cand}': {exc}"
            continue

        if not payload or not isinstance(payload, list):
            last_error = f"No coordinates found for '{cand}'."
            continue

        try:
            lat = round(float(payload[0]["lat"]), 6)
            lon = round(float(payload[0]["lon"]), 6)
            display_name = payload[0].get("display_name", cand)
        except (KeyError, ValueError, TypeError):
            last_error = f"Unexpected geocoding response for '{cand}'."
            continue

        warning = None
        if _looks_like_mismatch(cand, display_name):
            warning = (
                f"Geocoded '{query.strip()}' to '{display_name}', which does not closely match "
                "your spelling. Please verify the coordinates!"
            )

        return {
            "success": True,
            "latitude": lat,
            "longitude": lon,
            "display_name": display_name,
            "matched_query": cand,
            "warning": warning,
        }

    return {"success": False, "error": last_error}


class GoogleMapsDistanceMatrixProvider:
    """Computes road distance using Google Maps Distance Matrix API."""

    name = "google_maps"

    def __init__(self, api_key: str, timeout: float = ROUTING_TIMEOUT_SECONDS) -> None:
        self.api_key = api_key
        self.timeout = timeout

    def driving_distance(
        self,
        origin_label: str,
        origin_lat: Optional[float],
        origin_lon: Optional[float],
        dest_label: str,
        dest_lat: Optional[float],
        dest_lon: Optional[float],
    ) -> dict[str, Any]:
        origin = (
            _format_latlon(origin_lat, origin_lon)
            if _valid_coords(origin_lat, origin_lon)
            else origin_label.strip()
        )
        destination = (
            _format_latlon(dest_lat, dest_lon)
            if _valid_coords(dest_lat, dest_lon)
            else dest_label.strip()
        )
        if not origin or not destination:
            return {"success": False, "error": "Origin or destination location is empty."}

        params = urllib.parse.urlencode(
            {
                "origins": origin,
                "destinations": destination,
                "mode": "driving",
                "units": "metric",
                "key": self.api_key,
            }
        )
        url = f"https://maps.googleapis.com/maps/api/distancematrix/json?{params}"

        try:
            with urllib.request.urlopen(url, timeout=self.timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            return {"success": False, "error": f"Google Maps request failed: {exc}"}

        status = payload.get("status")
        if status != "OK":
            detail = payload.get("error_message") or status or "unknown error"
            return {"success": False, "error": f"Google Maps API error: {detail}"}

        try:
            element = payload["rows"][0]["elements"][0]
        except (KeyError, IndexError, TypeError):
            return {"success": False, "error": "Google Maps returned an unexpected response format."}

        el_status = element.get("status")
        if el_status != "OK":
            return {
                "success": False,
                "error": f"No driving route found ({el_status}) between '{origin}' and '{destination}'.",
            }

        distance_m = element["distance"]["value"]
        duration_s = element.get("duration", {}).get("value")
        return {
            "success": True,
            "distance_km": round(distance_m / 1000.0, 2),
            "duration_minutes": round(duration_s / 60.0, 1) if duration_s is not None else None,
            "source": self.name,
        }


class OpenRouteServiceProvider:
    """Computes road distance using OpenRouteService Directions API."""

    name = "openrouteservice"

    def __init__(self, api_key: str, timeout: float = ROUTING_TIMEOUT_SECONDS) -> None:
        self.api_key = api_key
        self.timeout = timeout

    def driving_distance(
        self,
        origin_label: str,
        origin_lat: Optional[float],
        origin_lon: Optional[float],
        dest_label: str,
        dest_lat: Optional[float],
        dest_lon: Optional[float],
    ) -> dict[str, Any]:
        if not (_valid_coords(origin_lat, origin_lon) and _valid_coords(dest_lat, dest_lon)):
            return {
                "success": False,
                "error": (
                    f"OpenRouteService requires latitude/longitude for both '{origin_label}' "
                    f"and '{dest_label}'."
                ),
            }

        body = json.dumps(
            {
                "coordinates": [
                    [float(origin_lon), float(origin_lat)],
                    [float(dest_lon), float(dest_lat)],
                ]
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            url="https://api.openrouteservice.org/v2/directions/driving-car",
            data=body,
            headers={
                "Authorization": self.api_key,
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            return {"success": False, "error": f"OpenRouteService request failed: {exc}"}

        try:
            summary = payload["routes"][0]["summary"]
            distance_m = summary["distance"]
            duration_s = summary.get("duration")
        except (KeyError, IndexError, TypeError):
            err_msg = payload.get("error", "unexpected response format")
            return {"success": False, "error": f"OpenRouteService API error: {err_msg}"}

        return {
            "success": True,
            "distance_km": round(distance_m / 1000.0, 2),
            "duration_minutes": round(duration_s / 60.0, 1) if duration_s is not None else None,
            "source": self.name,
        }


class OSRMProvider:
    """Free OpenStreetMap driving-distance router via OSRM public server (no API key)."""

    name = "osrm"

    def __init__(
        self,
        base_url: str = "https://router.project-osrm.org",
        timeout: float = ROUTING_TIMEOUT_SECONDS,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def driving_distance(
        self,
        origin_label: str,
        origin_lat: Optional[float],
        origin_lon: Optional[float],
        dest_label: str,
        dest_lat: Optional[float],
        dest_lon: Optional[float],
    ) -> dict[str, Any]:
        if not (_valid_coords(origin_lat, origin_lon) and _valid_coords(dest_lat, dest_lon)):
            return {
                "success": False,
                "error": (
                    f"OSRM requires latitude/longitude for both '{origin_label}' "
                    f"and '{dest_label}'. Use Auto-lookup Coordinates in Distances & Routing."
                ),
            }

        coords_path = f"{float(origin_lon):.6f},{float(origin_lat):.6f};{float(dest_lon):.6f},{float(dest_lat):.6f}"
        url = f"{self.base_url}/route/v1/driving/{coords_path}?overview=false"
        req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            return {"success": False, "error": f"OSRM request failed: {exc}"}

        if payload.get("code") != "Ok":
            return {
                "success": False,
                "error": f"OSRM routing error: {payload.get('message') or payload.get('code')}",
            }

        try:
            route = payload["routes"][0]
            distance_m = route["distance"]
            duration_s = route.get("duration")
        except (KeyError, IndexError, TypeError):
            return {"success": False, "error": "OSRM returned an unexpected response format."}

        return {
            "success": True,
            "distance_km": round(distance_m / 1000.0, 2),
            "duration_minutes": round(duration_s / 60.0, 1) if duration_s is not None else None,
            "source": self.name,
        }


def get_configured_provider() -> Optional[RoutingProvider]:
    """Return the configured routing provider from .env.

    Defaults to free OSRM (no API key) when no provider/key is specified.
    """
    pref = ROUTING_PROVIDER
    if pref in ("osrm", "free"):
        return OSRMProvider()
    if pref in ("google", "google_maps"):
        return GoogleMapsDistanceMatrixProvider(GOOGLE_MAPS_API_KEY) if GOOGLE_MAPS_API_KEY else None
    if pref in ("ors", "openrouteservice"):
        return OpenRouteServiceProvider(ORS_API_KEY) if ORS_API_KEY else None
    if pref == "manual":
        return None

    if GOOGLE_MAPS_API_KEY:
        return GoogleMapsDistanceMatrixProvider(GOOGLE_MAPS_API_KEY)
    if ORS_API_KEY:
        return OpenRouteServiceProvider(ORS_API_KEY)
    return OSRMProvider()


def get_routing_status() -> dict[str, Any]:
    provider = get_configured_provider()
    if provider is None:
        return {
            "configured": False,
            "provider": None,
            "message": (
                "Automatic routing disabled (manual road distances only). "
                "Set ROUTING_PROVIDER=osrm (free, no key) or add ORS_API_KEY / GOOGLE_MAPS_API_KEY in .env."
            ),
        }
    if provider.name == "osrm":
        return {
            "configured": True,
            "provider": "osrm",
            "message": "Active routing provider: osrm (free OpenStreetMap driving routes — no API key required)",
        }
    return {
        "configured": True,
        "provider": provider.name,
        "message": f"Active routing provider: {provider.name}",
    }


# ============================================================
# COORDINATES, STATIONS & DISTANCE CACHE CRUD
# ============================================================


def update_warehouse_coordinates(
    warehouse_code: str,
    latitude: Optional[float],
    longitude: Optional[float],
    location: Optional[str] = None,
    db_path: str = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    code = normalize_code(warehouse_code)
    err = validate_warehouse_exists(code, db_path)
    if err:
        return {"success": False, "message": err, "errors": [err]}

    if (latitude is None) != (longitude is None):
        return {
            "success": False,
            "message": "Provide both latitude and longitude (or leave both blank).",
            "errors": ["incomplete_coordinates"],
        }
    if latitude is not None and not _valid_coords(latitude, longitude):
        return {
            "success": False,
            "message": "Latitude must be in [-90, 90] and longitude in [-180, 180].",
            "errors": ["invalid_coordinates"],
        }

    with get_connection(db_path) as conn:
        if location is not None and location.strip():
            conn.execute(
                "UPDATE warehouses SET location = ?, latitude = ?, longitude = ? WHERE warehouse_code = ?",
                (location.strip(), latitude, longitude, code),
            )
        else:
            conn.execute(
                "UPDATE warehouses SET latitude = ?, longitude = ? WHERE warehouse_code = ?",
                (latitude, longitude, code),
            )
        # Clear non-manual cached API distances & route geometries since warehouse coords/location changed
        conn.execute(
            "DELETE FROM road_distances WHERE warehouse_code = ? AND source != 'manual'",
            (code,),
        )
        conn.execute(
            "DELETE FROM route_geometries WHERE warehouse_code = ?",
            (code,),
        )
        conn.commit()
    return {
        "success": True,
        "message": f"Updated location/coordinates for warehouse {code}.",
        "errors": [],
    }


def upsert_supply_station(
    station_name: str,
    location: str = "",
    latitude: Optional[float] = None,
    longitude: Optional[float] = None,
    db_path: str = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    clean_name = (station_name or "").strip()
    if not clean_name:
        return {"success": False, "message": "Station name is required.", "errors": ["empty_name"]}
    if (latitude is None) != (longitude is None):
        return {
            "success": False,
            "message": "Provide both latitude and longitude (or leave both blank).",
            "errors": ["incomplete_coordinates"],
        }
    if latitude is not None and not _valid_coords(latitude, longitude):
        return {
            "success": False,
            "message": "Latitude must be in [-90, 90] and longitude in [-180, 180].",
            "errors": ["invalid_coordinates"],
        }

    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO supply_stations (station_name, location, latitude, longitude, updated_at)
            VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(station_name) DO UPDATE SET
                location = excluded.location,
                latitude = excluded.latitude,
                longitude = excluded.longitude,
                updated_at = CURRENT_TIMESTAMP
            """,
            (clean_name, (location or "").strip(), latitude, longitude),
        )
        conn.execute(
            "DELETE FROM road_distances WHERE LOWER(station_name) = LOWER(?) AND source != 'manual'",
            (clean_name,),
        )
        conn.execute(
            "DELETE FROM route_geometries WHERE LOWER(station_name) = LOWER(?)",
            (clean_name,),
        )
        conn.commit()
    return {
        "success": True,
        "message": f"Saved supply station '{clean_name}'.",
        "errors": [],
    }


def list_supply_stations(db_path: str = DEFAULT_DB_PATH) -> dict[str, Any]:
    """Return known supply stations merged from supply_stations, requests, and users."""
    with get_connection(db_path) as conn:
        rows = {
            r["station_name"].casefold(): dict(r)
            for r in conn.execute(
                """
                SELECT station_name, location, latitude, longitude, updated_at
                FROM supply_stations
                ORDER BY station_name
                """
            ).fetchall()
        }
        # Include stations referenced by requests or officer accounts even if no coords set yet
        for r in conn.execute("SELECT DISTINCT location_name FROM requests").fetchall():
            name = (r["location_name"] or "").strip()
            if name and name.casefold() not in rows:
                rows[name.casefold()] = {
                    "station_name": name,
                    "location": "",
                    "latitude": None,
                    "longitude": None,
                    "updated_at": None,
                }
        for r in conn.execute(
            "SELECT DISTINCT station_name FROM users WHERE station_name IS NOT NULL"
        ).fetchall():
            name = (r["station_name"] or "").strip()
            if name and name.casefold() not in rows:
                rows[name.casefold()] = {
                    "station_name": name,
                    "location": "",
                    "latitude": None,
                    "longitude": None,
                    "updated_at": None,
                }

    stations = sorted(rows.values(), key=lambda s: s["station_name"].casefold())
    return {"success": True, "stations": stations, "errors": []}


def set_manual_distance(
    warehouse_code: str,
    station_name: str,
    distance_km: float,
    duration_minutes: Optional[float] = None,
    db_path: str = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    code = normalize_code(warehouse_code)
    err = validate_warehouse_exists(code, db_path)
    if err:
        return {"success": False, "message": err, "errors": [err]}

    clean_station = (station_name or "").strip()
    if not clean_station:
        return {"success": False, "message": "Station name is required.", "errors": ["empty_station"]}
    if isinstance(distance_km, bool) or not isinstance(distance_km, (int, float)) or distance_km < 0:
        return {
            "success": False,
            "message": "Distance (km) must be a non-negative number.",
            "errors": ["invalid_distance"],
        }
    if duration_minutes is not None and (
        isinstance(duration_minutes, bool)
        or not isinstance(duration_minutes, (int, float))
        or duration_minutes < 0
    ):
        return {
            "success": False,
            "message": "Duration (minutes) must be a non-negative number.",
            "errors": ["invalid_duration"],
        }

    dist_val = round(float(distance_km), 2)
    dur_val = round(float(duration_minutes), 1) if duration_minutes is not None else None

    try:
        with get_connection(db_path) as conn:
            conn.execute(
                """
                INSERT INTO road_distances (
                    warehouse_code, station_name, distance_km, duration_minutes, source, updated_at
                )
                VALUES (?, ?, ?, ?, 'manual', CURRENT_TIMESTAMP)
                ON CONFLICT(warehouse_code, station_name) DO UPDATE SET
                    distance_km = excluded.distance_km,
                    duration_minutes = excluded.duration_minutes,
                    source = 'manual',
                    updated_at = CURRENT_TIMESTAMP
                """,
                (code, clean_station, dist_val, dur_val),
            )
            conn.commit()
        return {
            "success": True,
            "message": f"Set manual road distance {code} ↔ '{clean_station}' to {dist_val} km.",
            "distance_km": dist_val,
            "duration_minutes": dur_val,
            "source": "manual",
            "errors": [],
        }
    except sqlite3.Error as exc:
        return {"success": False, "message": f"Database error: {exc}", "errors": [str(exc)]}


def get_cached_distance(
    warehouse_code: str,
    station_name: str,
    db_path: str = DEFAULT_DB_PATH,
) -> Optional[dict[str, Any]]:
    code = normalize_code(warehouse_code)
    clean_station = (station_name or "").strip()
    if not code or not clean_station:
        return None
    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT warehouse_code, station_name, distance_km, duration_minutes, source, updated_at
            FROM road_distances
            WHERE warehouse_code = ? AND LOWER(station_name) = LOWER(?)
            """,
            (code, clean_station),
        ).fetchone()
    return dict(row) if row else None


def list_road_distances(
    warehouse_code: Optional[str] = None,
    station_name: Optional[str] = None,
    db_path: str = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    query = """
        SELECT warehouse_code, station_name, distance_km, duration_minutes, source, updated_at
        FROM road_distances
        WHERE 1=1
    """
    params: list[str] = []
    if warehouse_code:
        query += " AND warehouse_code = ?"
        params.append(normalize_code(warehouse_code))
    if station_name:
        query += " AND LOWER(station_name) = LOWER(?)"
        params.append(station_name.strip())
    query += " ORDER BY station_name, distance_km ASC, warehouse_code ASC"

    with get_connection(db_path) as conn:
        rows = [dict(r) for r in conn.execute(query, params).fetchall()]
    return {"success": True, "distances": rows, "errors": []}


def delete_cached_distance(
    warehouse_code: str,
    station_name: str,
    db_path: str = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    code = normalize_code(warehouse_code)
    clean_station = (station_name or "").strip()
    with get_connection(db_path) as conn:
        cur = conn.execute(
            "DELETE FROM road_distances WHERE warehouse_code = ? AND LOWER(station_name) = LOWER(?)",
            (code, clean_station),
        )
        conn.commit()
    if cur.rowcount == 0:
        return {"success": False, "message": "Distance record not found.", "errors": ["not_found"]}
    return {"success": True, "message": f"Removed distance {code} ↔ '{clean_station}'.", "errors": []}


def get_or_fetch_route_geometry(
    warehouse_code: str,
    station_name: str,
    force_refresh: bool = False,
    osrm_base_url: str = "https://router.project-osrm.org",
    timeout: float = ROUTING_TIMEOUT_SECONDS,
    db_path: str = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    """Return cached road polyline points [[lat, lon], ...] or fetch from OSRM."""
    code = normalize_code(warehouse_code)
    clean_station = (station_name or "").strip()

    with get_connection(db_path) as conn:
        if not force_refresh:
            cached = conn.execute(
                """
                SELECT geometry_json, distance_km, duration_minutes, source
                FROM route_geometries
                WHERE warehouse_code = ? AND LOWER(station_name) = LOWER(?)
                """,
                (code, clean_station),
            ).fetchone()
            if cached:
                try:
                    pts = json.loads(cached["geometry_json"])
                    if isinstance(pts, list) and len(pts) >= 2:
                        return {
                            "success": True,
                            "points": pts,
                            "distance_km": cached["distance_km"],
                            "duration_minutes": cached["duration_minutes"],
                            "source": cached["source"],
                            "cached": True,
                        }
                except json.JSONDecodeError:
                    pass

        wh = conn.execute(
            "SELECT latitude, longitude FROM warehouses WHERE warehouse_code = ?",
            (code,),
        ).fetchone()
        st_row = conn.execute(
            "SELECT latitude, longitude FROM supply_stations WHERE LOWER(station_name) = LOWER(?)",
            (clean_station,),
        ).fetchone()

    if wh is None or not _valid_coords(wh["latitude"], wh["longitude"]):
        return {"success": False, "error": f"Warehouse '{code}' is missing coordinates."}
    if st_row is None or not _valid_coords(st_row["latitude"], st_row["longitude"]):
        return {"success": False, "error": f"Supply station '{clean_station}' is missing coordinates."}

    coords_path = (
        f"{float(wh['longitude']):.6f},{float(wh['latitude']):.6f};"
        f"{float(st_row['longitude']):.6f},{float(st_row['latitude']):.6f}"
    )
    url = f"{osrm_base_url.rstrip('/')}/route/v1/driving/{coords_path}?overview=full&geometries=geojson"
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        return {"success": False, "error": f"OSRM geometry request failed: {exc}"}

    if payload.get("code") != "Ok":
        return {"success": False, "error": f"OSRM error: {payload.get('message') or payload.get('code')}"}

    try:
        route = payload["routes"][0]
        raw_coords = route["geometry"]["coordinates"]  # GeoJSON [lon, lat]
        points = [[round(float(lat), 6), round(float(lon), 6)] for lon, lat in raw_coords]
        dist_km = round(float(route["distance"]) / 1000.0, 2)
        dur_min = round(float(route["duration"]) / 60.0, 1) if route.get("duration") is not None else None
    except (KeyError, IndexError, TypeError, ValueError):
        return {"success": False, "error": "OSRM returned unexpected geometry format."}

    if len(points) < 2:
        return {"success": False, "error": "OSRM returned fewer than 2 route points."}

    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO route_geometries (
                warehouse_code, station_name, geometry_json, distance_km, duration_minutes, source, updated_at
            )
            VALUES (?, ?, ?, ?, ?, 'osrm', CURRENT_TIMESTAMP)
            ON CONFLICT(warehouse_code, station_name) DO UPDATE SET
                geometry_json = excluded.geometry_json,
                distance_km = excluded.distance_km,
                duration_minutes = excluded.duration_minutes,
                source = excluded.source,
                updated_at = CURRENT_TIMESTAMP
            """,
            (code, clean_station, json.dumps(points), dist_km, dur_min),
        )
        conn.commit()

    return {
        "success": True,
        "points": points,
        "distance_km": dist_km,
        "duration_minutes": dur_min,
        "source": "osrm",
        "cached": False,
    }


def clear_non_manual_distances(db_path: str = DEFAULT_DB_PATH) -> dict[str, Any]:
    """Delete all API-cached road distances (keeps manual overrides intact)."""
    with get_connection(db_path) as conn:
        cur = conn.execute("DELETE FROM road_distances WHERE source != 'manual'")
        conn.commit()
    return {
        "success": True,
        "deleted": cur.rowcount,
        "message": f"Cleared {cur.rowcount} cached API distance(s) (manual overrides kept).",
        "errors": [],
    }


def get_or_fetch_road_distance(
    warehouse_code: str,
    station_name: str,
    provider: Optional[RoutingProvider] = None,
    force_refresh: bool = False,
    db_path: str = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    """Return cached road distance or compute via the configured API-key provider.

    Never invents or estimates a distance if unavailable.
    Manual entries are always respected unless force_refresh=True.
    """
    code = normalize_code(warehouse_code)
    clean_station = (station_name or "").strip()

    cached = get_cached_distance(code, clean_station, db_path)
    if cached and not force_refresh:
        return {
            "success": True,
            "warehouse_code": code,
            "station_name": clean_station,
            "distance_km": cached["distance_km"],
            "duration_minutes": cached["duration_minutes"],
            "source": cached["source"],
            "cached": True,
        }

    if cached and cached["source"] == "manual" and not force_refresh:
        return {
            "success": True,
            "warehouse_code": code,
            "station_name": clean_station,
            "distance_km": cached["distance_km"],
            "duration_minutes": cached["duration_minutes"],
            "source": "manual",
            "cached": True,
        }

    active_provider = provider if provider is not None else get_configured_provider()
    if active_provider is None:
        return {
            "success": False,
            "warehouse_code": code,
            "station_name": clean_station,
            "distance_km": None,
            "duration_minutes": None,
            "source": None,
            "error": (
                f"No road distance cached for {code} ↔ '{clean_station}' and no routing API key "
                "is configured (set GOOGLE_MAPS_API_KEY or ORS_API_KEY in .env, or enter a manual distance)."
            ),
        }

    with get_connection(db_path) as conn:
        wh = conn.execute(
            "SELECT location, latitude, longitude FROM warehouses WHERE warehouse_code = ?",
            (code,),
        ).fetchone()
        if wh is None:
            return {
                "success": False,
                "warehouse_code": code,
                "station_name": clean_station,
                "distance_km": None,
                "duration_minutes": None,
                "source": None,
                "error": f"Warehouse '{code}' does not exist.",
            }
        st_row = conn.execute(
            "SELECT location, latitude, longitude FROM supply_stations WHERE LOWER(station_name) = LOWER(?)",
            (clean_station,),
        ).fetchone()

    dest_label = (
        (st_row["location"] or clean_station) if st_row else clean_station
    )
    origin_lat, origin_lon = wh["latitude"], wh["longitude"]
    dest_lat = st_row["latitude"] if st_row else None
    dest_lon = st_row["longitude"] if st_row else None

    # For coordinate-based free routers (OSRM / ORS), auto-geocode missing coords once and cache them
    if active_provider.name in ("osrm", "openrouteservice"):
        if not _valid_coords(origin_lat, origin_lon):
            geo = geocode_location(wh["location"])
            if geo["success"]:
                origin_lat, origin_lon = geo["latitude"], geo["longitude"]
                with get_connection(db_path) as conn:
                    conn.execute(
                        "UPDATE warehouses SET latitude = ?, longitude = ? WHERE warehouse_code = ?",
                        (origin_lat, origin_lon, code),
                    )
                    conn.commit()
        if not _valid_coords(dest_lat, dest_lon):
            geo = geocode_location(dest_label)
            if geo["success"]:
                dest_lat, dest_lon = geo["latitude"], geo["longitude"]
                with get_connection(db_path) as conn:
                    conn.execute(
                        """
                        INSERT INTO supply_stations (station_name, location, latitude, longitude, updated_at)
                        VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP)
                        ON CONFLICT(station_name) DO UPDATE SET
                            latitude = excluded.latitude,
                            longitude = excluded.longitude,
                            updated_at = CURRENT_TIMESTAMP
                        """,
                        (clean_station, (st_row["location"] if st_row else ""), dest_lat, dest_lon),
                    )
                    conn.commit()

    result = active_provider.driving_distance(
        origin_label=wh["location"],
        origin_lat=origin_lat,
        origin_lon=origin_lon,
        dest_label=dest_label,
        dest_lat=dest_lat,
        dest_lon=dest_lon,
    )
    if not result.get("success"):
        return {
            "success": False,
            "warehouse_code": code,
            "station_name": clean_station,
            "distance_km": None,
            "duration_minutes": None,
            "source": None,
            "error": result.get("error", "Routing lookup failed."),
        }

    dist_km = float(result["distance_km"])
    dur_min = result.get("duration_minutes")
    src = result.get("source", active_provider.name)

    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO road_distances (
                warehouse_code, station_name, distance_km, duration_minutes, source, updated_at
            )
            VALUES (?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(warehouse_code, station_name) DO UPDATE SET
                distance_km = excluded.distance_km,
                duration_minutes = excluded.duration_minutes,
                source = excluded.source,
                updated_at = CURRENT_TIMESTAMP
            """,
            (code, clean_station, dist_km, dur_min, src),
        )
        conn.commit()

    return {
        "success": True,
        "warehouse_code": code,
        "station_name": clean_station,
        "distance_km": dist_km,
        "duration_minutes": dur_min,
        "source": src,
        "cached": False,
    }
