"""Secret-Redacted Phone Push Notifications via `ntfy` (`NTFY_TOPIC_URL`)."""

from __future__ import annotations

from typing import Any
from urllib.parse import urlparse

import httpx

from openjarvis.security.desktop_guard import DesktopSecurityGuard
from openjarvis.win32_hands.config import JarvisConfig
from openjarvis.win32_hands.permissions import PermissionTier, ToolRegistry

_VALID_PRIORITIES = frozenset({"min", "low", "default", "high", "urgent"})
_guard = DesktopSecurityGuard()


def send_ntfy_alert_sync(
    config: JarvisConfig,
    *,
    title: str,
    message: str,
    priority: str = "default",
    tags: str = "",
) -> dict[str, Any]:
    """Send an HTTPS push notification after scrubbing secrets/API keys."""
    topic_url = (getattr(config, "ntfy_topic_url", "") or "").strip()
    if not topic_url:
        return {
            "ok": False,
            "error": "NTFY_TOPIC_URL is not configured. Set an HTTPS ntfy topic URL in .env.",
        }
    parsed = urlparse(topic_url)
    if parsed.scheme.lower() != "https" or not parsed.netloc:
        return {
            "ok": False,
            "error": "NTFY_TOPIC_URL must be a valid https:// URL.",
        }

    safe_title = _guard.scrub_outbound_text((title or "J.A.R.V.I.S.").strip()[:120])
    safe_msg = _guard.scrub_outbound_text((message or "").strip()[:1800])
    if not safe_msg:
        return {"ok": False, "error": "Alert message cannot be empty."}

    prio = (priority or "default").strip().lower()
    if prio not in _VALID_PRIORITIES:
        prio = "default"

    headers: dict[str, str] = {"Title": safe_title, "Priority": prio}
    if tags.strip():
        headers["Tags"] = tags.strip()[:120]

    resp = httpx.post(
        topic_url,
        content=safe_msg.encode("utf-8"),
        headers=headers,
        timeout=10.0,
    )
    resp.raise_for_status()
    return {
        "ok": True,
        "status_code": resp.status_code,
        "title": safe_title,
        "priority": prio,
    }


def register_ntfy_alert_tools(registry: ToolRegistry, config: JarvisConfig) -> None:
    """Register secret-redacted mobile phone alert tool."""

    @registry.register(
        name="send_phone_alert",
        description=(
            "Send a push notification alert to the user's phone via configured HTTPS ntfy topic "
            "(all secrets/tokens automatically redacted)."
        ),
        parameters={
            "type": "object",
            "properties": {
                "title": {"type": "string", "description": "Short notification title."},
                "message": {"type": "string", "description": "Alert body text."},
                "priority": {
                    "type": "string",
                    "enum": ["min", "low", "default", "high", "urgent"],
                    "description": "Notification urgency (default 'default').",
                },
                "tags": {
                    "type": "string",
                    "description": "Optional comma-separated ntfy emoji tags (e.g. 'white_check_mark').",
                },
            },
            "required": ["title", "message"],
        },
        tier=PermissionTier.AUTO_SAFE,
    )
    def send_phone_alert(
        title: str,
        message: str,
        priority: str = "default",
        tags: str = "",
    ) -> dict[str, Any]:
        try:
            return send_ntfy_alert_sync(
                config, title=title, message=message, priority=priority, tags=tags
            )
        except Exception as exc:
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


__all__ = ["register_ntfy_alert_tools", "send_ntfy_alert_sync"]
