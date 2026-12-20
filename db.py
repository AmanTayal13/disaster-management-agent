"""SQLite connection helper and schema initialization."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from typing import Iterator

from config import DEFAULT_DB_PATH

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS warehouses(
    warehouse_code VARCHAR(6) PRIMARY KEY,
    warehouse_name TEXT NOT NULL,
    location TEXT NOT NULL,
    latitude REAL,
    longitude REAL,
    is_active BOOLEAN NOT NULL DEFAULT TRUE
);

CREATE TABLE IF NOT EXISTS resource_types(
    resource_code VARCHAR(6) PRIMARY KEY,
    resource_name TEXT NOT NULL,
    unit TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS inventory(
    inventory_code VARCHAR(6) PRIMARY KEY,
    warehouse_code VARCHAR(6) NOT NULL,
    resource_code VARCHAR(6) NOT NULL,
    quantity_on_hand INT NOT NULL CHECK (quantity_on_hand >= 0),
    quantity_reserved INT NOT NULL DEFAULT 0
        CHECK (quantity_reserved >= 0),
    last_updated DATETIME DEFAULT CURRENT_TIMESTAMP,

    FOREIGN KEY (warehouse_code)
        REFERENCES warehouses(warehouse_code),
    FOREIGN KEY (resource_code)
        REFERENCES resource_types(resource_code),

    UNIQUE (warehouse_code, resource_code),
    CHECK (quantity_reserved <= quantity_on_hand)
);

CREATE TABLE IF NOT EXISTS requests(
    request_code VARCHAR(6) PRIMARY KEY,
    location_name TEXT NOT NULL,
    people_affected INT NOT NULL CHECK (people_affected > 0),
    priority TEXT NOT NULL
        CHECK (priority IN ('critical', 'high', 'medium', 'low')),
    status TEXT NOT NULL
        CHECK (status IN (
            'pending',
            'processing',
            'partially_fulfilled',
            'fulfilled'
        ))
        DEFAULT 'pending',
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS request_items(
    item_code VARCHAR(6) PRIMARY KEY,
    request_code VARCHAR(6) NOT NULL,
    resource_code VARCHAR(6) NOT NULL,
    quantity_required INT NOT NULL CHECK (quantity_required > 0),
    quantity_delivered INT NOT NULL DEFAULT 0
        CHECK (quantity_delivered >= 0),

    FOREIGN KEY (request_code)
        REFERENCES requests(request_code),
    FOREIGN KEY (resource_code)
        REFERENCES resource_types(resource_code),

    UNIQUE (request_code, resource_code),
    CHECK (quantity_delivered <= quantity_required)
);

CREATE TABLE IF NOT EXISTS allocations(
    allocation_code VARCHAR(6) PRIMARY KEY,
    request_code VARCHAR(6) NOT NULL,
    warehouse_code VARCHAR(6) NOT NULL,
    status TEXT NOT NULL
        CHECK (status IN (
            'proposed',
            'approved',
            'rejected',
            'dispatched',
            'delivered'
        ))
        DEFAULT 'proposed',
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    approved_at DATETIME,
    notes TEXT NOT NULL DEFAULT '',

    FOREIGN KEY (request_code)
        REFERENCES requests(request_code),
    FOREIGN KEY (warehouse_code)
        REFERENCES warehouses(warehouse_code)
);

CREATE TABLE IF NOT EXISTS allocation_items(
    allocation_item_code VARCHAR(6) PRIMARY KEY,
    allocation_code VARCHAR(6) NOT NULL,
    item_code VARCHAR(6) NOT NULL,
    quantity_allocated INT NOT NULL CHECK (quantity_allocated > 0),

    FOREIGN KEY (allocation_code)
        REFERENCES allocations(allocation_code),
    FOREIGN KEY (item_code)
        REFERENCES request_items(item_code),

    UNIQUE (allocation_code, item_code)
);

CREATE TABLE IF NOT EXISTS inventory_transactions(
    transaction_code VARCHAR(6) PRIMARY KEY,
    warehouse_code VARCHAR(6) NOT NULL,
    resource_code VARCHAR(6) NOT NULL,
    allocation_code VARCHAR(6),
    transaction_type TEXT NOT NULL
        CHECK (transaction_type IN (
            'restock',
            'dispatch',
            'damage',
            'adjustment'
        )),
    quantity_change INT NOT NULL,
    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
    notes TEXT NOT NULL DEFAULT '',

    FOREIGN KEY (warehouse_code)
        REFERENCES warehouses(warehouse_code),
    FOREIGN KEY (resource_code)
        REFERENCES resource_types(resource_code),
    FOREIGN KEY (allocation_code)
        REFERENCES allocations(allocation_code)
);

CREATE TABLE IF NOT EXISTS users(
    user_id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT NOT NULL UNIQUE,
    full_name TEXT NOT NULL,
    password_hash TEXT NOT NULL,
    role TEXT NOT NULL
        CHECK (role IN ('admin', 'warehouse_officer', 'supply_station_officer')),
    station_name TEXT,
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,

    CHECK (
        (role = 'supply_station_officer' AND station_name IS NOT NULL AND TRIM(station_name) != '')
        OR (role != 'supply_station_officer' AND station_name IS NULL)
    )
);

CREATE TABLE IF NOT EXISTS supply_stations(
    station_id INTEGER PRIMARY KEY AUTOINCREMENT,
    station_name TEXT NOT NULL UNIQUE COLLATE NOCASE,
    location TEXT NOT NULL DEFAULT '',
    latitude REAL,
    longitude REAL,
    updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS road_distances(
    warehouse_code VARCHAR(6) NOT NULL,
    station_name TEXT NOT NULL COLLATE NOCASE,
    distance_km REAL NOT NULL CHECK (distance_km >= 0),
    duration_minutes REAL,
    source TEXT NOT NULL DEFAULT 'manual',
    updated_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (warehouse_code, station_name),
    FOREIGN KEY (warehouse_code)
        REFERENCES warehouses(warehouse_code)
);

CREATE TABLE IF NOT EXISTS route_geometries(
    warehouse_code VARCHAR(6) NOT NULL,
    station_name TEXT NOT NULL COLLATE NOCASE,
    geometry_json TEXT NOT NULL,
    distance_km REAL,
    duration_minutes REAL,
    source TEXT NOT NULL DEFAULT 'osrm',
    updated_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (warehouse_code, station_name),
    FOREIGN KEY (warehouse_code)
        REFERENCES warehouses(warehouse_code)
);
"""


@contextmanager
def get_connection(db_path: str = DEFAULT_DB_PATH) -> Iterator[sqlite3.Connection]:
    """Open a SQLite connection with foreign keys and WAL mode for multi-device safety."""
    conn = sqlite3.connect(db_path, timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA busy_timeout = 15000")
    if db_path != ":memory:":
        conn.execute("PRAGMA journal_mode = WAL")
    try:
        yield conn
    finally:
        conn.close()


def _apply_migrations(conn: sqlite3.Connection) -> None:
    """Safely add new nullable columns to pre-existing SQLite databases."""
    wh_cols = {
        row["name"] for row in conn.execute("PRAGMA table_info(warehouses)").fetchall()
    }
    if "latitude" not in wh_cols:
        conn.execute("ALTER TABLE warehouses ADD COLUMN latitude REAL")
    if "longitude" not in wh_cols:
        conn.execute("ALTER TABLE warehouses ADD COLUMN longitude REAL")

    st_cols = {
        row["name"] for row in conn.execute("PRAGMA table_info(supply_stations)").fetchall()
    }
    if "location" not in st_cols:
        if "location_label" in st_cols:
            conn.execute(
                "ALTER TABLE supply_stations RENAME COLUMN location_label TO location"
            )
        else:
            conn.execute(
                "ALTER TABLE supply_stations ADD COLUMN location TEXT NOT NULL DEFAULT ''"
            )


def init_db(db_path: str = DEFAULT_DB_PATH) -> None:
    """Create database tables and apply additive migrations if needed."""
    with get_connection(db_path) as conn:
        conn.executescript(SCHEMA_SQL)
        _apply_migrations(conn)
        conn.commit()
