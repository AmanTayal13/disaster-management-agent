"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

_raw_db_path = os.getenv("DB_PATH", "database.db")
if _raw_db_path == ":memory:" or Path(_raw_db_path).is_absolute():
    DEFAULT_DB_PATH = _raw_db_path
else:
    DEFAULT_DB_PATH = str((BASE_DIR / _raw_db_path).resolve())
DEFAULT_GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
DEFAULT_TEMPERATURE = float(os.getenv("GEMINI_TEMPERATURE", "0"))
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
DEFAULT_ADMIN_USERNAME = os.getenv("ADMIN_USERNAME", "admin")
DEFAULT_ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "admin123")

# Road-distance routing service (google_maps | openrouteservice | osrm | manual)
ROUTING_PROVIDER = os.getenv("ROUTING_PROVIDER", "").strip().lower()
GOOGLE_MAPS_API_KEY = os.getenv("GOOGLE_MAPS_API_KEY", "").strip()
ORS_API_KEY = os.getenv("ORS_API_KEY", "").strip()
ROUTING_TIMEOUT_SECONDS = float(os.getenv("ROUTING_TIMEOUT_SECONDS", "10"))

# AWS configuration
AWS_REGION = os.getenv("AWS_REGION", "ap-south-1").strip()
S3_BUCKET_NAME = os.getenv("S3_BUCKET_NAME", "").strip()
S3_PREFIX = os.getenv("S3_PREFIX", "disaster-mgmt").strip().strip("/")
SNS_TOPIC_ARN = os.getenv("SNS_TOPIC_ARN", "").strip()
BEDROCK_REGION = os.getenv("BEDROCK_REGION", AWS_REGION).strip()
BEDROCK_MODEL_ID = os.getenv("BEDROCK_MODEL_ID", "apac.amazon.nova-lite-v1:0").strip()


