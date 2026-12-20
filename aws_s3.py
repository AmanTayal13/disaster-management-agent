"""Amazon S3 integration for dispatch manifests and SQLite backups.

Gracefully degrades when S3_BUCKET_NAME is not configured or boto3 is not
installed, so local operations and tests continue to work without errors.
"""

from __future__ import annotations

import json
import os
import sqlite3
import tempfile
from datetime import datetime, timezone
from typing import Any, Optional

from config import AWS_REGION, DEFAULT_DB_PATH, S3_BUCKET_NAME, S3_PREFIX
from db import get_connection


def _timestamp_slug() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _prefix_key(folder: str, filename: str) -> str:
    base = S3_PREFIX.strip("/")
    clean_folder = folder.strip("/")
    if base:
        return f"{base}/{clean_folder}/{filename}"
    return f"{clean_folder}/{filename}"


def _build_s3_client(region_name: Optional[str] = None):
    import boto3

    return boto3.client("s3", region_name=region_name or AWS_REGION)


def get_s3_status(
    bucket_name: Optional[str] = None,
    region_name: Optional[str] = None,
) -> dict[str, Any]:
    bucket = (bucket_name if bucket_name is not None else S3_BUCKET_NAME).strip()
    region = (region_name or AWS_REGION).strip()
    if not bucket:
        return {
            "configured": False,
            "bucket": None,
            "region": region,
            "message": "S3 not configured. Set S3_BUCKET_NAME (and AWS credentials) in .env.",
        }
    try:
        import boto3  # noqa: F401
    except ImportError:
        return {
            "configured": False,
            "bucket": bucket,
            "region": region,
            "message": "boto3 is not installed. Run `uv add boto3` (or `pip install boto3`).",
        }
    return {
        "configured": True,
        "bucket": bucket,
        "region": region,
        "message": f"Connected to s3://{bucket} ({region})",
    }


def build_dispatch_manifest(
    allocation_code: str,
    db_path: str = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    """Build a JSON-serializable dispatch manifest directly from SQLite."""
    code = allocation_code.strip().upper()
    with get_connection(db_path) as conn:
        alloc = conn.execute(
            """
            SELECT
                a.allocation_code,
                a.status,
                a.created_at,
                a.approved_at,
                a.notes,
                a.request_code,
                r.location_name,
                r.people_affected,
                r.priority,
                a.warehouse_code,
                w.warehouse_name,
                w.location AS warehouse_location
            FROM allocations a
            JOIN requests r ON a.request_code = r.request_code
            JOIN warehouses w ON a.warehouse_code = w.warehouse_code
            WHERE a.allocation_code = ?
            """,
            (code,),
        ).fetchone()
        if alloc is None:
            raise ValueError(f"Allocation '{code}' not found.")

        dist = conn.execute(
            """
            SELECT distance_km, duration_minutes, source
            FROM road_distances
            WHERE warehouse_code = ? AND LOWER(station_name) = LOWER(?)
            """,
            (alloc["warehouse_code"], alloc["location_name"]),
        ).fetchone()

        items = [
            dict(r)
            for r in conn.execute(
                """
                SELECT
                    ai.allocation_item_code,
                    ai.item_code,
                    ri.resource_code,
                    rt.resource_name,
                    rt.unit,
                    ai.quantity_allocated
                FROM allocation_items ai
                JOIN request_items ri ON ai.item_code = ri.item_code
                JOIN resource_types rt ON ri.resource_code = rt.resource_code
                WHERE ai.allocation_code = ?
                ORDER BY ai.item_code
                """,
                (code,),
            ).fetchall()
        ]

    return {
        "manifest_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "allocation_code": alloc["allocation_code"],
        "status": alloc["status"],
        "request": {
            "request_code": alloc["request_code"],
            "station_name": alloc["location_name"],
            "people_affected": alloc["people_affected"],
            "priority": alloc["priority"],
        },
        "source_warehouse": {
            "warehouse_code": alloc["warehouse_code"],
            "warehouse_name": alloc["warehouse_name"],
            "location": alloc["warehouse_location"],
        },
        "routing": dict(dist) if dist else None,
        "notes": alloc["notes"],
        "items": items,
    }


def upload_dispatch_manifest(
    allocation_code: str,
    db_path: str = DEFAULT_DB_PATH,
    bucket_name: Optional[str] = None,
    s3_client: Any = None,
) -> dict[str, Any]:
    """Upload a JSON dispatch manifest for allocation_code to Amazon S3."""
    bucket = (bucket_name if bucket_name is not None else S3_BUCKET_NAME).strip()
    if not bucket:
        return {"uploaded": False, "skipped": True, "reason": "S3_BUCKET_NAME not configured."}

    try:
        manifest = build_dispatch_manifest(allocation_code, db_path=db_path)
        key = _prefix_key("manifests", f"{manifest['allocation_code']}_{_timestamp_slug()}.json")
        client = s3_client if s3_client is not None else _build_s3_client()
        client.put_object(
            Bucket=bucket,
            Key=key,
            Body=json.dumps(manifest, indent=2).encode("utf-8"),
            ContentType="application/json",
        )
        return {
            "uploaded": True,
            "skipped": False,
            "bucket": bucket,
            "key": key,
            "s3_uri": f"s3://{bucket}/{key}",
        }
    except Exception as exc:
        return {
            "uploaded": False,
            "skipped": False,
            "error": str(exc),
        }


def upload_database_backup(
    db_path: str = DEFAULT_DB_PATH,
    bucket_name: Optional[str] = None,
    s3_client: Any = None,
) -> dict[str, Any]:
    """Create a consistent SQLite snapshot (backup API) and upload it to S3."""
    bucket = (bucket_name if bucket_name is not None else S3_BUCKET_NAME).strip()
    if not bucket:
        return {"success": False, "message": "S3_BUCKET_NAME is not configured in .env."}

    tmp_path = None
    try:
        fd, tmp_path = tempfile.mkstemp(suffix=".db")
        os.close(fd)
        src = sqlite3.connect(db_path)
        dst = sqlite3.connect(tmp_path)
        try:
            src.backup(dst)
        finally:
            dst.close()
            src.close()

        key = _prefix_key("backups", f"database_{_timestamp_slug()}.db")
        client = s3_client if s3_client is not None else _build_s3_client()
        client.upload_file(tmp_path, bucket, key)
        return {
            "success": True,
            "bucket": bucket,
            "key": key,
            "s3_uri": f"s3://{bucket}/{key}",
            "message": f"Uploaded database backup to s3://{bucket}/{key}",
        }
    except Exception as exc:
        return {"success": False, "message": f"S3 backup failed: {exc}"}
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


def list_s3_objects(
    folder: str = "",
    max_keys: int = 50,
    bucket_name: Optional[str] = None,
    s3_client: Any = None,
) -> dict[str, Any]:
    """List recent objects stored under S3_PREFIX (or optional subfolder)."""
    bucket = (bucket_name if bucket_name is not None else S3_BUCKET_NAME).strip()
    if not bucket:
        return {"success": False, "objects": [], "message": "S3_BUCKET_NAME is not configured in .env."}

    parts = [p for p in (S3_PREFIX.strip("/"), folder.strip("/")) if p]
    prefix = ("/".join(parts) + "/") if parts else ""
    try:
        client = s3_client if s3_client is not None else _build_s3_client()
        resp = client.list_objects_v2(Bucket=bucket, Prefix=prefix, MaxKeys=max_keys)
        items = [
            {
                "key": obj["Key"],
                "size_bytes": obj["Size"],
                "last_modified": obj["LastModified"].isoformat()
                if hasattr(obj["LastModified"], "isoformat")
                else str(obj["LastModified"]),
                "s3_uri": f"s3://{bucket}/{obj['Key']}",
            }
            for obj in resp.get("Contents", [])
        ]
        items.sort(key=lambda o: o["last_modified"], reverse=True)
        return {"success": True, "objects": items, "bucket": bucket, "prefix": prefix}
    except Exception as exc:
        return {"success": False, "objects": [], "message": f"S3 list failed: {exc}"}


def get_presigned_download_url(
    key: str,
    expires_in: int = 3600,
    bucket_name: Optional[str] = None,
    s3_client: Any = None,
) -> dict[str, Any]:
    """Generate a temporary pre-signed GET URL (keeps S3 bucket private!)."""
    bucket = (bucket_name if bucket_name is not None else S3_BUCKET_NAME).strip()
    if not bucket:
        return {"success": False, "message": "S3_BUCKET_NAME is not configured in .env."}
    try:
        client = s3_client if s3_client is not None else _build_s3_client()
        url = client.generate_presigned_url(
            "get_object",
            Params={"Bucket": bucket, "Key": key},
            ExpiresIn=expires_in,
        )
        return {"success": True, "url": url, "expires_in": expires_in}
    except Exception as exc:
        return {"success": False, "message": f"Could not generate download link: {exc}"}
