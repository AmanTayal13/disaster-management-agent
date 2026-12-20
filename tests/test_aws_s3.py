"""Tests for Amazon S3 manifest upload, backups, and graceful unconfigured fallback."""

import json
from datetime import datetime, timezone

from aws_s3 import (
    build_dispatch_manifest,
    get_presigned_download_url,
    list_s3_objects,
    upload_database_backup,
    upload_dispatch_manifest,
)
from db import init_db
from operations import (
    approve_allocation,
    create_allocation,
    create_request,
    dispatch_allocation,
    register_resource,
    register_warehouse,
    update_inventory,
)
from routing import set_manual_distance


class FakeS3Client:
    def __init__(self):
        self.puts = []
        self.uploads = []

    def put_object(self, Bucket, Key, Body, ContentType):
        self.puts.append({"Bucket": Bucket, "Key": Key, "Body": Body, "ContentType": ContentType})

    def upload_file(self, Filename, Bucket, Key):
        self.uploads.append({"Filename": Filename, "Bucket": Bucket, "Key": Key})

    def list_objects_v2(self, Bucket, Prefix, MaxKeys):
        return {
            "Contents": [
                {
                    "Key": p["Key"],
                    "Size": len(p["Body"]),
                    "LastModified": datetime(2026, 12, 20, 10, 0, tzinfo=timezone.utc),
                }
                for p in self.puts
                if p["Bucket"] == Bucket and p["Key"].startswith(Prefix)
            ][:MaxKeys]
        }

    def generate_presigned_url(self, ClientMethod, Params, ExpiresIn):
        assert ClientMethod == "get_object"
        return f"https://{Params['Bucket']}.s3.amazonaws.com/{Params['Key']}?expires={ExpiresIn}"


def _setup_dispatched(tmp_path):
    db = str(tmp_path / "s3.db")
    init_db(db)
    register_warehouse("Bhuj Depot", "Bhuj, Kutch, Gujarat", warehouse_code="WHBHUJ", db_path=db)
    register_resource("Food Packets", "packets", resource_code="FOOD", db_path=db)
    update_inventory("WHBHUJ", "FOOD", 500, "restock", db_path=db)
    set_manual_distance("WHBHUJ", "Versamedi Camp", 45.2, 58.0, db_path=db)
    req = create_request(
        "Versamedi Camp", 200, "critical", [{"resource_code": "FOOD", "quantity_required": 300}], db_path=db
    )
    al = create_allocation(
        req["request_code"], "WHBHUJ", [{"item_code": req["items"][0]["item_code"], "quantity_allocated": 300}], db_path=db
    )["allocation_code"]
    approve_allocation(al, db_path=db)
    return db, al


def test_unconfigured_s3_skips_gracefully(tmp_path, monkeypatch):
    monkeypatch.setattr("aws_s3.S3_BUCKET_NAME", "")
    db, al = _setup_dispatched(tmp_path)
    res = upload_dispatch_manifest(al, db_path=db, bucket_name="")
    assert res["uploaded"] is False and res["skipped"] is True

    # dispatch_allocation still succeeds cleanly without S3 configured
    dsp = dispatch_allocation(al, db_path=db)
    assert dsp["success"] is True
    assert dsp["s3_manifest"]["skipped"] is True


def test_manifest_upload_backup_list_and_presign(tmp_path):
    db, al = _setup_dispatched(tmp_path)
    dispatch_allocation(al, db_path=db)

    manifest = build_dispatch_manifest(al, db_path=db)
    assert manifest["allocation_code"] == al
    assert manifest["routing"]["distance_km"] == 45.2
    assert manifest["items"][0]["quantity_allocated"] == 300

    fake = FakeS3Client()
    up = upload_dispatch_manifest(al, db_path=db, bucket_name="my-test-bucket", s3_client=fake)
    assert up["uploaded"] is True
    assert up["s3_uri"].startswith("s3://my-test-bucket/")
    assert len(fake.puts) == 1
    parsed = json.loads(fake.puts[0]["Body"].decode("utf-8"))
    assert parsed["source_warehouse"]["warehouse_code"] == "WHBHUJ"

    bk = upload_database_backup(db_path=db, bucket_name="my-test-bucket", s3_client=fake)
    assert bk["success"] is True
    assert len(fake.uploads) == 1

    listed = list_s3_objects(folder="manifests", bucket_name="my-test-bucket", s3_client=fake)
    assert listed["success"] is True
    assert len(listed["objects"]) == 1

    url_res = get_presigned_download_url(up["key"], bucket_name="my-test-bucket", s3_client=fake)
    assert url_res["success"] is True
    assert "my-test-bucket.s3.amazonaws.com" in url_res["url"]
