"""Amazon SNS automated email alerts for high/critical supply station requests.

Alerts are triggered ONLY when a supply_station_officer creates a request with
priority 'high' or 'critical'. Warehouse officers and admins cannot send alerts.
Gracefully skips when SNS_TOPIC_ARN is not configured or boto3 is unavailable.
"""

from __future__ import annotations

from typing import Any, Optional

from config import AWS_REGION, DEFAULT_DB_PATH, SNS_TOPIC_ARN
from db import get_connection
from rbac import ROLE_SUPPLY_STATION_OFFICER

ALERT_PRIORITIES = frozenset({"high", "critical"})


def _build_sns_client(region_name: Optional[str] = None):
    import boto3

    return boto3.client("sns", region_name=region_name or AWS_REGION)


def get_sns_status(
    topic_arn: Optional[str] = None,
    region_name: Optional[str] = None,
) -> dict[str, Any]:
    arn = (topic_arn if topic_arn is not None else SNS_TOPIC_ARN).strip()
    region = (region_name or AWS_REGION).strip()
    if not arn:
        return {
            "configured": False,
            "topic_arn": None,
            "region": region,
            "message": "SNS not configured. Set SNS_TOPIC_ARN in .env.",
        }
    try:
        import boto3  # noqa: F401
    except ImportError:
        return {
            "configured": False,
            "topic_arn": arn,
            "region": region,
            "message": "boto3 is not installed. Run `uv add boto3`.",
        }
    return {
        "configured": True,
        "topic_arn": arn,
        "region": region,
        "message": f"Connected to SNS topic {arn}",
    }


def _publish(
    subject: str,
    message: str,
    topic_arn: str,
    sns_client: Any = None,
) -> dict[str, Any]:
    # SNS email subject limit is 100 ASCII characters
    safe_subject = subject.encode("ascii", "ignore").decode("ascii").strip()[:98] or "Disaster Relief Alert"
    try:
        client = sns_client if sns_client is not None else _build_sns_client()
        resp = client.publish(
            TopicArn=topic_arn,
            Subject=safe_subject,
            Message=message,
        )
        return {
            "sent": True,
            "skipped": False,
            "message_id": resp.get("MessageId"),
            "topic_arn": topic_arn,
        }
    except Exception as exc:
        return {
            "sent": False,
            "skipped": False,
            "error": str(exc),
        }


def notify_new_request(
    request_code: str,
    actor_role: Optional[str] = None,
    db_path: str = DEFAULT_DB_PATH,
    topic_arn: Optional[str] = None,
    sns_client: Any = None,
) -> dict[str, Any]:
    """Send an SNS alert only when a supply_station_officer creates a high/critical request."""
    if actor_role != ROLE_SUPPLY_STATION_OFFICER:
        return {
            "sent": False,
            "skipped": True,
            "reason": "Alerts are only triggered by supply station officers.",
        }

    arn = (topic_arn if topic_arn is not None else SNS_TOPIC_ARN).strip()
    if not arn:
        return {"sent": False, "skipped": True, "reason": "SNS_TOPIC_ARN not configured."}

    try:
        with get_connection(db_path) as conn:
            req = conn.execute(
                """
                SELECT request_code, location_name, people_affected, priority
                FROM requests WHERE request_code = ?
                """,
                (request_code.strip().upper(),),
            ).fetchone()
            if req is None:
                return {"sent": False, "skipped": False, "error": f"Request '{request_code}' not found."}

            if req["priority"].strip().lower() not in ALERT_PRIORITIES:
                return {
                    "sent": False,
                    "skipped": True,
                    "reason": f"Priority '{req['priority']}' does not trigger an alert (only high/critical).",
                }

            items = conn.execute(
                """
                SELECT ri.resource_code, rt.resource_name, rt.unit, ri.quantity_required
                FROM request_items ri
                JOIN resource_types rt ON ri.resource_code = rt.resource_code
                WHERE ri.request_code = ?
                ORDER BY ri.item_code
                """,
                (req["request_code"],),
            ).fetchall()

        prio = req["priority"].upper()
        lines = [
            "New Disaster Relief Request Received",
            "------------------------------------",
            f"Request Code:    {req['request_code']}",
            f"Supply Station:  {req['location_name']}",
            f"Priority:        {prio}",
            f"People Affected: {req['people_affected']}",
            "",
            "Requested Resources:",
        ]
        for it in items:
            lines.append(
                f"  - {it['resource_code']} ({it['resource_name']}): {it['quantity_required']} {it['unit']}"
            )
        lines.append("")
        lines.append("Action Required: Log in as Warehouse Officer to review and recommend/create an allocation.")

        return _publish(
            subject=f"[{prio}] New Request {req['request_code']} - {req['location_name']}",
            message="\n".join(lines),
            topic_arn=arn,
            sns_client=sns_client,
        )
    except Exception as exc:
        return {"sent": False, "skipped": False, "error": str(exc)}
