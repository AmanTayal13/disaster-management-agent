"""Password hashing, authentication, and admin-only account management."""

from __future__ import annotations

import hashlib
import hmac
import secrets
import sqlite3
from typing import Any, Optional

from config import (
    DEFAULT_ADMIN_PASSWORD,
    DEFAULT_ADMIN_USERNAME,
    DEFAULT_DB_PATH,
)
from db import get_connection
from rbac import (
    CREATABLE_OFFICER_ROLES,
    ROLE_ADMIN,
    ROLE_SUPPLY_STATION_OFFICER,
)

_PBKDF2_ITERATIONS = 200_000


def _ok(message: str, **extra: Any) -> dict[str, Any]:
    return {"success": True, "message": message, "errors": [], **extra}


def _fail(errors: list[str] | str) -> dict[str, Any]:
    err_list = [errors] if isinstance(errors, str) else list(errors)
    return {"success": False, "message": " ".join(err_list), "errors": err_list}


def _safe_user(row: sqlite3.Row) -> dict[str, Any]:
    keys = row.keys()
    return {
        "user_id": row["user_id"],
        "username": row["username"],
        "full_name": row["full_name"],
        "role": row["role"],
        "station_name": row["station_name"],
        "station_location": row["station_location"] if "station_location" in keys else None,
        "is_active": bool(row["is_active"]),
        "created_at": row["created_at"],
    }


def hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        _PBKDF2_ITERATIONS,
    ).hex()
    return f"pbkdf2_sha256${_PBKDF2_ITERATIONS}${salt}${digest}"


def verify_password(password: str, stored_hash: str) -> bool:
    if not password or not stored_hash:
        return False
    try:
        algo, iter_str, salt, expected_hex = stored_hash.split("$", 3)
        if algo != "pbkdf2_sha256":
            return False
        iterations = int(iter_str)
    except (ValueError, TypeError):
        return False
    computed = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        iterations,
    ).hex()
    return hmac.compare_digest(computed, expected_hex)


def ensure_default_admin(
    db_path: str = DEFAULT_DB_PATH,
    username: str = DEFAULT_ADMIN_USERNAME,
    password: str = DEFAULT_ADMIN_PASSWORD,
) -> bool:
    """Seed one default admin account if no admin user exists yet.

    Returns True if a new admin account was created, False otherwise.
    """
    with get_connection(db_path) as conn:
        existing = conn.execute(
            "SELECT 1 FROM users WHERE role = ? LIMIT 1", (ROLE_ADMIN,)
        ).fetchone()
        if existing is not None:
            return False

        clean_username = username.strip().lower()
        pw_hash = hash_password(password)
        conn.execute(
            """
            INSERT INTO users (username, full_name, password_hash, role, station_name, is_active)
            VALUES (?, ?, ?, ?, NULL, 1)
            """,
            (clean_username, "System Administrator", pw_hash, ROLE_ADMIN),
        )
        conn.commit()
        return True


def authenticate(
    username: str,
    password: str,
    db_path: str = DEFAULT_DB_PATH,
) -> Optional[dict[str, Any]]:
    """Verify credentials and return a safe user dict (without password_hash) or None."""
    clean_username = (username or "").strip().lower()
    if not clean_username or not password:
        return None

    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT u.user_id, u.username, u.full_name, u.password_hash, u.role,
                   u.station_name, s.location AS station_location,
                   u.is_active, u.created_at
            FROM users u
            LEFT JOIN supply_stations s ON LOWER(u.station_name) = LOWER(s.station_name)
            WHERE u.username = ?
            """,
            (clean_username,),
        ).fetchone()
    if row is None or not row["is_active"]:
        return None
    if not verify_password(password, row["password_hash"]):
        return None
    return _safe_user(row)


def create_user(
    actor_role: str,
    username: str,
    full_name: str,
    password: str,
    role: str,
    station_name: Optional[str] = None,
    station_location: Optional[str] = None,
    db_path: str = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    """Create a warehouse_officer or supply_station_officer account (admin only)."""
    if actor_role != ROLE_ADMIN:
        return _fail("Permission denied: Only admins can create user accounts.")

    clean_username = (username or "").strip().lower()
    clean_name = (full_name or "").strip()
    clean_role = (role or "").strip().lower()
    clean_station = (station_name or "").strip() or None
    clean_station_loc = (station_location or "").strip() or None

    errors: list[str] = []
    if not clean_username or " " in clean_username or len(clean_username) < 3:
        errors.append("Username must be at least 3 characters with no spaces.")
    if not clean_name:
        errors.append("Full name is required.")
    if not password or len(password) < 6:
        errors.append("Password must be at least 6 characters.")
    if clean_role not in CREATABLE_OFFICER_ROLES:
        errors.append(
            f"Role must be one of: {', '.join(CREATABLE_OFFICER_ROLES)}."
        )
    if clean_role == ROLE_SUPPLY_STATION_OFFICER and not clean_station:
        errors.append("Station name is required for supply station officers.")
    if clean_role != ROLE_SUPPLY_STATION_OFFICER:
        clean_station = None
        clean_station_loc = None

    if errors:
        return _fail(errors)

    pw_hash = hash_password(password)
    try:
        with get_connection(db_path) as conn:
            cur = conn.execute(
                """
                INSERT INTO users (username, full_name, password_hash, role, station_name, is_active)
                VALUES (?, ?, ?, ?, ?, 1)
                """,
                (clean_username, clean_name, pw_hash, clean_role, clean_station),
            )
            user_id = cur.lastrowid
            if clean_role == ROLE_SUPPLY_STATION_OFFICER and clean_station:
                conn.execute(
                    """
                    INSERT INTO supply_stations (station_name, location, updated_at)
                    VALUES (?, ?, CURRENT_TIMESTAMP)
                    ON CONFLICT(station_name) DO UPDATE SET
                        location = CASE
                            WHEN excluded.location != '' THEN excluded.location
                            ELSE supply_stations.location
                        END,
                        updated_at = CURRENT_TIMESTAMP
                    """,
                    (clean_station, clean_station_loc or ""),
                )
            row = conn.execute(
                """
                SELECT u.user_id, u.username, u.full_name, u.role,
                       u.station_name, s.location AS station_location,
                       u.is_active, u.created_at
                FROM users u
                LEFT JOIN supply_stations s ON LOWER(u.station_name) = LOWER(s.station_name)
                WHERE u.user_id = ?
                """,
                (user_id,),
            ).fetchone()
            conn.commit()
        station_info = f" (station: {clean_station}" + (f", {clean_station_loc})" if clean_station_loc else ")") if clean_station else ""
        return _ok(
            f"Created {clean_role} account '{clean_username}'{station_info}.",
            user=_safe_user(row),
        )
    except sqlite3.IntegrityError:
        return _fail(f"Username '{clean_username}' already exists.")
    except sqlite3.Error as exc:
        return _fail(f"Database error: {exc}")


def list_users(
    actor_role: str,
    db_path: str = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    if actor_role != ROLE_ADMIN:
        return _fail("Permission denied: Only admins can list user accounts.")
    try:
        with get_connection(db_path) as conn:
            rows = conn.execute(
                """
                SELECT u.user_id, u.username, u.full_name, u.role,
                       u.station_name, s.location AS station_location,
                       u.is_active, u.created_at
                FROM users u
                LEFT JOIN supply_stations s ON LOWER(u.station_name) = LOWER(s.station_name)
                ORDER BY u.role, u.username
                """
            ).fetchall()
        return _ok(f"Found {len(rows)} user(s).", users=[_safe_user(r) for r in rows])
    except sqlite3.Error as exc:
        return _fail(f"Database error: {exc}")


def set_user_active(
    actor_role: str,
    actor_user_id: int,
    target_user_id: int,
    is_active: bool,
    db_path: str = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    if actor_role != ROLE_ADMIN:
        return _fail("Permission denied: Only admins can update account status.")
    if actor_user_id == target_user_id and not is_active:
        return _fail("You cannot deactivate your own admin account.")
    try:
        with get_connection(db_path) as conn:
            cur = conn.execute(
                "UPDATE users SET is_active = ? WHERE user_id = ?",
                (1 if is_active else 0, target_user_id),
            )
            if cur.rowcount == 0:
                return _fail("User account not found.")
            conn.commit()
        state = "activated" if is_active else "deactivated"
        return _ok(f"User account {state}.")
    except sqlite3.Error as exc:
        return _fail(f"Database error: {exc}")


def reset_user_password(
    actor_role: str,
    target_user_id: int,
    new_password: str,
    db_path: str = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    if actor_role != ROLE_ADMIN:
        return _fail("Permission denied: Only admins can reset passwords.")
    if not new_password or len(new_password) < 6:
        return _fail("New password must be at least 6 characters.")
    try:
        with get_connection(db_path) as conn:
            cur = conn.execute(
                "UPDATE users SET password_hash = ? WHERE user_id = ?",
                (hash_password(new_password), target_user_id),
            )
            if cur.rowcount == 0:
                return _fail("User account not found.")
            conn.commit()
        return _ok("Password updated successfully.")
    except sqlite3.Error as exc:
        return _fail(f"Database error: {exc}")


def update_user_station(
    actor_role: str,
    target_user_id: int,
    station_name: str,
    station_location: Optional[str] = None,
    db_path: str = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    if actor_role != ROLE_ADMIN:
        return _fail("Permission denied: Only admins can update station assignments.")
    clean_station = (station_name or "").strip()
    clean_loc = (station_location or "").strip() if station_location is not None else None
    if not clean_station:
        return _fail("Station name cannot be empty.")
    try:
        with get_connection(db_path) as conn:
            row = conn.execute(
                "SELECT role FROM users WHERE user_id = ?", (target_user_id,)
            ).fetchone()
            if row is None:
                return _fail("User account not found.")
            if row["role"] != ROLE_SUPPLY_STATION_OFFICER:
                return _fail("Only supply station officers have an assigned station.")
            conn.execute(
                "UPDATE users SET station_name = ? WHERE user_id = ?",
                (clean_station, target_user_id),
            )
            if clean_loc is not None:
                existing_st = conn.execute(
                    "SELECT location FROM supply_stations WHERE LOWER(station_name) = LOWER(?)",
                    (clean_station,),
                ).fetchone()
                loc_changed = existing_st is None or (existing_st["location"] or "") != clean_loc
                conn.execute(
                    """
                    INSERT INTO supply_stations (station_name, location, updated_at)
                    VALUES (?, ?, CURRENT_TIMESTAMP)
                    ON CONFLICT(station_name) DO UPDATE SET
                        location = excluded.location,
                        latitude = CASE WHEN ? THEN NULL ELSE supply_stations.latitude END,
                        longitude = CASE WHEN ? THEN NULL ELSE supply_stations.longitude END,
                        updated_at = CURRENT_TIMESTAMP
                    """,
                    (clean_station, clean_loc, loc_changed, loc_changed),
                )
                if loc_changed:
                    conn.execute(
                        "DELETE FROM road_distances WHERE LOWER(station_name) = LOWER(?) AND source != 'manual'",
                        (clean_station,),
                    )
            else:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO supply_stations (station_name, location, updated_at)
                    VALUES (?, '', CURRENT_TIMESTAMP)
                    """,
                    (clean_station,),
                )
            conn.commit()
        loc_info = f" ({clean_loc})" if clean_loc else ""
        return _ok(f"Assigned station updated to '{clean_station}'{loc_info}.")
    except sqlite3.Error as exc:
        return _fail(f"Database error: {exc}")
