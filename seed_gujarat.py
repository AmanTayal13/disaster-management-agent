"""Seed realistic Gujarat-only warehouses, supply stations, inventory, and requests.

All entity names are fictional, while locations and coordinates correspond to
real places in Gujarat, India so OpenStreetMap/OSRM or OpenRouteService road-distance
routing works accurately out of the box.

Usage:
    python seed_gujarat.py            # Additive & idempotent (keeps existing data/users)
    python seed_gujarat.py --reset    # Clears operational tables (keeps users) and seeds fresh
"""

from __future__ import annotations

import argparse

from auth import create_user, ensure_default_admin
from config import DEFAULT_DB_PATH
from db import get_connection, init_db
from operations import (
    create_request,
    register_resource,
    register_warehouse,
    update_inventory,
)
from rbac import (
    ROLE_ADMIN,
    ROLE_SUPPLY_STATION_OFFICER,
    ROLE_WAREHOUSE_OFFICER,
)
from routing import update_warehouse_coordinates, upsert_supply_station

OFFICER_ACCOUNTS = [
    {
        "username": "warehouse_gujarat",
        "full_name": "Gujarat Warehouse Officer",
        "password": "warehouse123",
        "role": ROLE_WAREHOUSE_OFFICER,
        "station_name": None,
        "station_location": None,
    },
    {
        "username": "station_versamedi",
        "full_name": "Versamedi Station Officer",
        "password": "station123",
        "role": ROLE_SUPPLY_STATION_OFFICER,
        "station_name": "Versamedi Relief Camp",
        "station_location": "Versamedi, Kutch, Gujarat",
    },
    {
        "username": "station_dwarka",
        "full_name": "Dwarka Station Officer",
        "password": "station123",
        "role": ROLE_SUPPLY_STATION_OFFICER,
        "station_name": "Dwarka Coastal Station",
        "station_location": "Dwarka, Devbhumi Dwarka, Gujarat",
    },
    {
        "username": "station_palanpur",
        "full_name": "Palanpur Station Officer",
        "password": "station123",
        "role": ROLE_SUPPLY_STATION_OFFICER,
        "station_name": "Palanpur North Station",
        "station_location": "Palanpur, Banaskantha, Gujarat",
    },
    {
        "username": "station_valsad",
        "full_name": "Valsad Station Officer",
        "password": "station123",
        "role": ROLE_SUPPLY_STATION_OFFICER,
        "station_name": "Valsad Relief Station",
        "station_location": "Valsad, Gujarat",
    },
]

RESOURCES = [
    ("WATER", "Drinking Water", "litres", "Potable drinking water"),
    ("FOOD", "Food Packets", "packets", "Ready-to-eat ration packets"),
    ("MED", "Medicines", "units", "Essential first-aid and medicine kits"),
    ("TENT", "Shelter Tents", "units", "Emergency weatherproof shelter tents"),
]

WAREHOUSES = [
    {
        "code": "WHBHUJ",
        "name": "Kutch Relief Depot",
        "location": "Bhuj, Kutch, Gujarat",
        "lat": 23.241999,
        "lon": 69.666932,
        "stock": {"FOOD": 500, "WATER": 600, "MED": 150, "TENT": 40},
    },
    {
        "code": "WHRJK",
        "name": "Saurashtra Regional Hub",
        "location": "Rajkot, Gujarat",
        "lat": 22.303894,
        "lon": 70.802160,
        "stock": {"FOOD": 900, "WATER": 1500, "MED": 300, "TENT": 80},
    },
    {
        "code": "WHAHD",
        "name": "Sabarmati Central Depot",
        "location": "Ahmedabad, Gujarat",
        "lat": 23.022505,
        "lon": 72.571362,
        "stock": {"FOOD": 2000, "WATER": 3000, "MED": 600, "TENT": 200},
    },
    {
        "code": "WHSRT",
        "name": "South Gujarat Logistics Hub",
        "location": "Surat, Gujarat",
        "lat": 21.170240,
        "lon": 72.831061,
        "stock": {"FOOD": 1200, "WATER": 2500, "MED": 400, "TENT": 120},
    },
]

SUPPLY_STATIONS = [
    {
        "name": "Versamedi Relief Camp",
        "location": "Versamedi, Kutch, Gujarat",
        "lat": 23.133300,
        "lon": 70.050000,
    },
    {
        "name": "Dwarka Coastal Station",
        "location": "Dwarka, Devbhumi Dwarka, Gujarat",
        "lat": 22.244200,
        "lon": 68.968500,
    },
    {
        "name": "Palanpur North Station",
        "location": "Palanpur, Banaskantha, Gujarat",
        "lat": 24.172400,
        "lon": 72.434600,
    },
    {
        "name": "Valsad Relief Station",
        "location": "Valsad, Gujarat",
        "lat": 20.599200,
        "lon": 72.934200,
    },
]

REQUESTS = [
    {
        "location_name": "Versamedi Relief Camp",
        "people_affected": 350,
        "priority": "critical",
        "items": [
            {"resource_code": "FOOD", "quantity_required": 900},
            {"resource_code": "WATER", "quantity_required": 400},
        ],
    },
    {
        "location_name": "Dwarka Coastal Station",
        "people_affected": 220,
        "priority": "high",
        "items": [
            {"resource_code": "WATER", "quantity_required": 1800},
            {"resource_code": "TENT", "quantity_required": 60},
        ],
    },
    {
        "location_name": "Palanpur North Station",
        "people_affected": 180,
        "priority": "medium",
        "items": [
            {"resource_code": "MED", "quantity_required": 200},
            {"resource_code": "FOOD", "quantity_required": 400},
        ],
    },
    {
        "location_name": "Valsad Relief Station",
        "people_affected": 120,
        "priority": "low",
        "items": [
            {"resource_code": "WATER", "quantity_required": 800},
            {"resource_code": "TENT", "quantity_required": 50},
        ],
    },
]


def _reset_operational_tables(db_path: str) -> None:
    """Clear operational data while keeping user accounts intact."""
    with get_connection(db_path) as conn:
        conn.executescript(
            """
            DELETE FROM inventory_transactions;
            DELETE FROM allocation_items;
            DELETE FROM allocations;
            DELETE FROM request_items;
            DELETE FROM requests;
            DELETE FROM inventory;
            DELETE FROM road_distances;
            DELETE FROM supply_stations;
            DELETE FROM warehouses;
            DELETE FROM resource_types;
            """
        )
        conn.commit()
    print("Cleared operational tables (kept user accounts).")


def _existing_inventory(wh_code: str, res_code: str, db_path: str) -> bool:
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT 1 FROM inventory WHERE warehouse_code = ? AND resource_code = ? LIMIT 1",
            (wh_code, res_code),
        ).fetchone()
    return row is not None


def _existing_open_request(station_name: str, db_path: str) -> bool:
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT 1 FROM requests WHERE LOWER(location_name) = LOWER(?) AND status != 'fulfilled' LIMIT 1",
            (station_name,),
        ).fetchone()
    return row is not None


def seed_gujarat(db_path: str = DEFAULT_DB_PATH, reset: bool = False) -> None:
    init_db(db_path)
    if reset:
        _reset_operational_tables(db_path)

    print("\n--- Seeding Resource Types ---")
    for code, name, unit, desc in RESOURCES:
        res = register_resource(name, unit, resource_code=code, description=desc, db_path=db_path)
        print(res["message"])

    print("\n--- Seeding Gujarat Warehouses ---")
    for wh in WAREHOUSES:
        res = register_warehouse(
            warehouse_name=wh["name"],
            location=wh["location"],
            warehouse_code=wh["code"],
            db_path=db_path,
        )
        print(res["message"])
        coord_res = update_warehouse_coordinates(
            warehouse_code=wh["code"],
            latitude=wh["lat"],
            longitude=wh["lon"],
            location=wh["location"],
            db_path=db_path,
        )
        print("  ", coord_res["message"])

        for res_code, qty in wh["stock"].items():
            if _existing_inventory(wh["code"], res_code, db_path):
                print(f"  Skipping existing inventory {wh['code']}/{res_code}")
                continue
            inv_res = update_inventory(
                warehouse_code=wh["code"],
                resource_code=res_code,
                quantity_change=qty,
                transaction_type="restock",
                notes="Gujarat seed initial stock",
                db_path=db_path,
            )
            print("  ", inv_res["message"])

    print("\n--- Seeding Gujarat Supply Stations ---")
    for st in SUPPLY_STATIONS:
        res = upsert_supply_station(
            station_name=st["name"],
            location=st["location"],
            latitude=st["lat"],
            longitude=st["lon"],
            db_path=db_path,
        )
        print(res["message"], f"({st['location']})")

    print("\n--- Seeding Disaster Relief Requests ---")
    for req in REQUESTS:
        if _existing_open_request(req["location_name"], db_path):
            print(f"Skipping existing open request for '{req['location_name']}'")
            continue
        res = create_request(
            location_name=req["location_name"],
            people_affected=req["people_affected"],
            priority=req["priority"],
            items=req["items"],
            db_path=db_path,
        )
        print(res["message"])

    print("\n--- Seeding Officer Accounts ---")
    if ensure_default_admin(db_path):
        print("Created default admin account (see ADMIN_USERNAME / ADMIN_PASSWORD in .env).")
    for acc in OFFICER_ACCOUNTS:
        res = create_user(
            actor_role=ROLE_ADMIN,
            username=acc["username"],
            full_name=acc["full_name"],
            password=acc["password"],
            role=acc["role"],
            station_name=acc["station_name"],
            station_location=acc["station_location"],
            db_path=db_path,
        )
        print(res["message"])

    print("\nDemo Login Credentials (change passwords via Admin Portal if needed):")
    for acc in OFFICER_ACCOUNTS:
        scope = acc["station_name"] or "All Warehouses"
        print(f"  - {acc['role']}: {acc['username']} / {acc['password']} ({scope})")

    print(
        "\nDone! Next steps:\n"
        "1. Open Streamlit -> log in as warehouse_gujarat / warehouse123\n"
        "2. Go to Distances & Routing -> click 'Compute Missing Road Distances via API'\n"
        "3. Open Request Alerts & Recommendations to test closest-first allocation splitting!"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed Gujarat warehouses, stations, and requests.")
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Clear existing operational tables (keeps user accounts) before seeding.",
    )
    parser.add_argument(
        "--db",
        default=DEFAULT_DB_PATH,
        help="Optional path to SQLite database (defaults to config DB_PATH).",
    )
    args = parser.parse_args()
    seed_gujarat(db_path=args.db, reset=args.reset)


if __name__ == "__main__":
    main()
