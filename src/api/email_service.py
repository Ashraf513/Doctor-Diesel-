"""
Email alert service.

Sends an operational alert when a high-urgency fault is diagnosed, so the
maintenance team is notified without watching the dashboard.

Feature-flagged and fail-soft by design: if alerts are disabled or SMTP is not
fully configured, every function is a no-op that returns False. Sending happens
in a FastAPI BackgroundTask, and failures are logged — never raised — so a
flaky mail server can never break the /diagnose request path.

Environment variables:
    EMAIL_ALERTS_ENABLED   "true" to enable (default "false")
    SMTP_HOST              SMTP server hostname
    SMTP_PORT             SMTP port (default 587)
    SMTP_USER / SMTP_PASSWORD   credentials (optional for open relays)
    SMTP_USE_TLS          "true" to STARTTLS (default "true")
    ALERT_EMAIL_FROM      sender address (defaults to SMTP_USER)
    ALERT_EMAIL_TO        comma-separated recipient list
"""

import logging
import os
import smtplib
from email.message import EmailMessage

logger = logging.getLogger("diesel_pdm.email")


def _enabled() -> bool:
    return os.environ.get("EMAIL_ALERTS_ENABLED", "false").lower() == "true"


def _config() -> dict:
    return {
        "host": os.environ.get("SMTP_HOST", ""),
        "port": int(os.environ.get("SMTP_PORT", "587")),
        "user": os.environ.get("SMTP_USER", ""),
        "password": os.environ.get("SMTP_PASSWORD", ""),
        "use_tls": os.environ.get("SMTP_USE_TLS", "true").lower() == "true",
        "sender": os.environ.get("ALERT_EMAIL_FROM") or os.environ.get("SMTP_USER", ""),
        "recipients": [
            e.strip() for e in os.environ.get("ALERT_EMAIL_TO", "").split(",") if e.strip()
        ],
    }


def send_email(subject: str, body: str, recipients: list[str] | None = None) -> bool:
    """Send a plain-text email via SMTP.

    Returns True on success; False if alerts are disabled, SMTP is not fully
    configured, or sending fails. Never raises.
    """
    if not _enabled():
        return False
    cfg = _config()
    to = recipients or cfg["recipients"]
    if not cfg["host"] or not cfg["sender"] or not to:
        logger.warning("Email alert skipped: SMTP not fully configured (host/sender/recipients).")
        return False

    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = cfg["sender"]
    msg["To"] = ", ".join(to)
    msg.set_content(body)

    try:
        with smtplib.SMTP(cfg["host"], cfg["port"], timeout=10) as smtp:
            if cfg["use_tls"]:
                smtp.starttls()
            if cfg["user"] and cfg["password"]:
                smtp.login(cfg["user"], cfg["password"])
            smtp.send_message(msg)
    except Exception as exc:  # noqa: BLE001 — alerts must never break the request
        logger.warning("Email alert failed: %s", exc)
        return False

    logger.info("Alert email sent to %s", to)
    return True


def format_high_urgency_alert(result: dict, user: dict) -> tuple[str, str]:
    """Build (subject, body) for a high-urgency diagnosis alert."""
    fault = result.get("fault_type", "Unknown")
    subject = f"[Diesel PdM] HIGH urgency: {fault} fault detected"
    body = (
        "A HIGH urgency fault was diagnosed and requires attention.\n\n"
        f"Fault type : {fault}\n"
        f"Severity   : {result.get('severity')}\n"
        f"Confidence : {result.get('confidence')}\n"
        f"Request ID : {result.get('request_id')}\n"
        f"Reported by: {user.get('username')} ({user.get('role')})\n\n"
        f"Repair summary:\n{result.get('repair_summary', '(not available)')}\n"
    )
    return subject, body


def send_high_urgency_alert(result: dict, user: dict) -> bool:
    """Send an alert iff the diagnosis urgency is HIGH. Safe to call for any result."""
    if result.get("urgency") != "HIGH":
        return False
    subject, body = format_high_urgency_alert(result, user)
    return send_email(subject, body)
