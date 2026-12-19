"""Personal Productivity tools: Local Notes, To-Dos, Timers/Reminders, and optional Google Calendar & Gmail."""

from __future__ import annotations

import base64
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
from typing import Any

from openjarvis.win32_hands.config import (
    GOOGLE_CREDS_PATH,
    GOOGLE_TOKEN_PATH,
    JarvisConfig,
)
from openjarvis.win32_hands.memory_store import MemoryStore
from openjarvis.win32_hands.permissions import PermissionTier, ToolRegistry
from openjarvis.win32_hands.v7_workflows import mirror_markdown_to_obsidian

GOOGLE_SCOPES = [
    "https://www.googleapis.com/auth/calendar",
    "https://www.googleapis.com/auth/gmail.readonly",
    "https://www.googleapis.com/auth/gmail.send",
]


def get_google_credentials(*, interactive: bool = True) -> Any | None:
    """Load or authorize Google Workspace OAuth credentials if credentials.json is present."""
    if not GOOGLE_CREDS_PATH.exists() and not GOOGLE_TOKEN_PATH.exists():
        return None

    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from google_auth_oauthlib.flow import InstalledAppFlow

    creds = None
    if GOOGLE_TOKEN_PATH.exists():
        creds = Credentials.from_authorized_user_file(
            str(GOOGLE_TOKEN_PATH), GOOGLE_SCOPES
        )
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        elif interactive and GOOGLE_CREDS_PATH.exists():
            flow = InstalledAppFlow.from_client_secrets_file(
                str(GOOGLE_CREDS_PATH), GOOGLE_SCOPES
            )
            creds = flow.run_local_server(port=0)
        else:
            return None
        GOOGLE_TOKEN_PATH.write_text(creds.to_json(), encoding="utf-8")
    return creds


def fetch_upcoming_calendar_events_sync(
    minutes_ahead: int = 60,
    max_results: int = 10,
    *,
    interactive: bool = False,
) -> list[dict[str, Any]]:
    """Synchronous lookahead in minutes for ProactiveDaemon (non-interactive) & Calendar tools."""
    if not interactive and not GOOGLE_TOKEN_PATH.exists():
        return []
    try:
        creds = get_google_credentials(interactive=interactive)
        if not creds:
            return []
        from googleapiclient.discovery import build

        service = build("calendar", "v3", credentials=creds, cache_discovery=False)
        now = datetime.now(timezone.utc)
        end = now + timedelta(minutes=max(1, minutes_ahead))
        events_result = (
            service.events()
            .list(
                calendarId="primary",
                timeMin=now.isoformat(),
                timeMax=end.isoformat(),
                maxResults=max(1, min(25, int(max_results))),
                singleEvents=True,
                orderBy="startTime",
            )
            .execute()
        )
        return [
            {
                "id": ev.get("id"),
                "summary": ev.get("summary", "(No title)"),
                "start": ev.get("start", {}).get("dateTime")
                or ev.get("start", {}).get("date"),
                "end": ev.get("end", {}).get("dateTime")
                or ev.get("end", {}).get("date"),
                "location": ev.get("location", ""),
            }
            for ev in events_result.get("items", [])
        ]
    except Exception:
        return []


def fetch_upcoming_calendar_events(
    max_results: int = 10, hours_ahead: int = 24
) -> list[dict[str, Any]]:
    """Shared interactive helper used by the Google Calendar tool."""
    return fetch_upcoming_calendar_events_sync(
        minutes_ahead=max(1, hours_ahead) * 60,
        max_results=max_results,
        interactive=True,
    )


def register_productivity_tools(
    registry: ToolRegistry, store: MemoryStore, config: JarvisConfig | None = None
) -> None:
    """Register local notes, tasks, timers/reminders, and optional Google Calendar/Gmail tools."""

    # --- Notes ---
    @registry.register(
        name="save_note",
        description="Save a titled note or snippet in JARVIS local database.",
        parameters={
            "type": "object",
            "properties": {
                "title": {"type": "string", "description": "Short note title."},
                "body": {"type": "string", "description": "Full note content."},
                "tags": {
                    "type": "string",
                    "description": "Optional comma-separated tags.",
                },
            },
            "required": ["title", "body"],
        },
        tier=PermissionTier.AUTO_SAFE,
    )
    def save_note(title: str, body: str, tags: str = "") -> dict[str, Any]:
        note_id = store.save_note(title, body, tags)
        mirrored = None
        if config and config.runtime.obsidian_vault_path:
            mirrored = mirror_markdown_to_obsidian(
                config.runtime.obsidian_vault_path,
                "Notes",
                title,
                f"# {title}\n\nTags: {tags or 'jarvis'}\n\n{body}\n",
            )
        return {
            "ok": True,
            "note_id": note_id,
            "title": title,
            "obsidian_path": mirrored,
        }

    @registry.register(
        name="search_notes",
        description="List or search saved local notes by title, content, or tags.",
        parameters={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Optional keyword to filter notes (empty lists recent notes).",
                },
            },
        },
        tier=PermissionTier.AUTO_READ,
    )
    def search_notes(query: str = "") -> dict[str, Any]:
        notes = store.list_notes(query=query)
        return {"count": len(notes), "notes": notes}

    # --- To-Dos ---
    @registry.register(
        name="manage_todos",
        description="Add, list, or mark tasks complete on the user's personal to-do list.",
        parameters={
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["add", "list", "complete"],
                    "description": "To-do operation.",
                },
                "task": {
                    "type": "string",
                    "description": "Task description when action='add'.",
                },
                "priority": {
                    "type": "string",
                    "enum": ["low", "normal", "high"],
                    "description": "Priority when action='add'.",
                },
                "due_at": {
                    "type": "string",
                    "description": "Optional due date/time string when action='add'.",
                },
                "todo_id": {
                    "type": "integer",
                    "description": "Task ID when action='complete'.",
                },
                "include_completed": {
                    "type": "boolean",
                    "description": "Include finished tasks when action='list'.",
                },
            },
            "required": ["action"],
        },
        tier=PermissionTier.AUTO_SAFE,
    )
    def manage_todos(
        action: str,
        task: str = "",
        priority: str = "normal",
        due_at: str = "",
        todo_id: int | None = None,
        include_completed: bool = False,
    ) -> dict[str, Any]:
        if action == "add":
            if not task.strip():
                return {"ok": False, "error": "Task text is required."}
            tid = store.add_todo(task=task, priority=priority, due_at=due_at or None)
            return {"ok": True, "todo_id": tid, "task": task, "priority": priority}
        if action == "complete":
            if todo_id is None:
                return {"ok": False, "error": "todo_id is required to complete a task."}
            ok = store.complete_todo(int(todo_id))
            return {"ok": ok, "completed_id": todo_id}
        items = store.list_todos(include_completed=include_completed)
        return {"count": len(items), "todos": items}

    # --- Timers & Reminders ---
    @registry.register(
        name="set_timer_or_reminder",
        description="Set a countdown timer (in seconds) or reminder that JARVIS will proactively announce when due.",
        parameters={
            "type": "object",
            "properties": {
                "label": {
                    "type": "string",
                    "description": "What to remind the user about when the timer finishes (e.g. 'Tea is ready').",
                },
                "duration_seconds": {
                    "type": "integer",
                    "description": "Seconds from now until the timer fires (e.g. 300 for 5 minutes).",
                },
            },
            "required": ["label", "duration_seconds"],
        },
        tier=PermissionTier.AUTO_SAFE,
    )
    def set_timer_or_reminder(label: str, duration_seconds: int) -> dict[str, Any]:
        secs = max(1, int(duration_seconds))
        fire_dt = datetime.now(timezone.utc) + timedelta(seconds=secs)
        timer_id = store.create_timer(label=label, fire_at_iso=fire_dt.isoformat())
        local_time = fire_dt.astimezone().strftime("%H:%M:%S")
        return {
            "ok": True,
            "timer_id": timer_id,
            "label": label,
            "fires_at_local": local_time,
            "in_seconds": secs,
        }

    @registry.register(
        name="list_timers",
        description="List all active countdown timers and scheduled reminders.",
        parameters={"type": "object", "properties": {}},
        tier=PermissionTier.AUTO_READ,
    )
    def list_timers() -> dict[str, Any]:
        timers = store.get_active_timers()
        return {"count": len(timers), "timers": timers}

    @registry.register(
        name="cancel_timer",
        description="Cancel an active timer or reminder by its ID.",
        parameters={
            "type": "object",
            "properties": {
                "timer_id": {
                    "type": "integer",
                    "description": "Active timer ID to cancel.",
                },
            },
            "required": ["timer_id"],
        },
        tier=PermissionTier.AUTO_SAFE,
    )
    def cancel_timer(timer_id: int) -> dict[str, Any]:
        ok = store.cancel_timer(int(timer_id))
        return {"ok": ok, "timer_id": timer_id}

    # --- Optional Google Calendar & Gmail ---
    @registry.register(
        name="list_calendar_events",
        description="List upcoming Google Calendar events for the next N hours (if Google credentials.json is configured).",
        parameters={
            "type": "object",
            "properties": {
                "hours_ahead": {
                    "type": "integer",
                    "description": "Lookahead window in hours (default 24).",
                },
                "max_results": {
                    "type": "integer",
                    "description": "Maximum events to return (default 10).",
                },
            },
        },
        tier=PermissionTier.AUTO_READ,
    )
    def list_calendar_events(
        hours_ahead: int = 24, max_results: int = 10
    ) -> dict[str, Any]:
        if not GOOGLE_CREDS_PATH.exists() and not GOOGLE_TOKEN_PATH.exists():
            return {
                "configured": False,
                "message": (
                    f"Google Calendar is not linked yet. Place Google OAuth Desktop 'credentials.json' "
                    f"at {GOOGLE_CREDS_PATH} to enable live Calendar & Gmail sync."
                ),
            }
        events = fetch_upcoming_calendar_events(
            max_results=max_results, hours_ahead=hours_ahead
        )
        return {"configured": True, "count": len(events), "events": events}

    @registry.register(
        name="create_calendar_event",
        description="Create a new event on the user's primary Google Calendar. Requires user confirmation.",
        parameters={
            "type": "object",
            "properties": {
                "summary": {"type": "string", "description": "Event title."},
                "start_iso": {
                    "type": "string",
                    "description": "ISO 8601 start datetime with timezone (e.g. '2026-11-28T15:00:00+05:30').",
                },
                "end_iso": {
                    "type": "string",
                    "description": "ISO 8601 end datetime with timezone.",
                },
                "description": {
                    "type": "string",
                    "description": "Optional event notes.",
                },
            },
            "required": ["summary", "start_iso", "end_iso"],
        },
        tier=PermissionTier.CONFIRM,
        summary_fn=lambda a: (
            f"Create Google Calendar event '{a.get('summary')}' at {a.get('start_iso')}"
        ),
    )
    def create_calendar_event(
        summary: str, start_iso: str, end_iso: str, description: str = ""
    ) -> dict[str, Any]:
        creds = get_google_credentials(interactive=True)
        if not creds:
            return {
                "ok": False,
                "error": f"Missing {GOOGLE_CREDS_PATH} for Google OAuth.",
            }
        from googleapiclient.discovery import build

        service = build("calendar", "v3", credentials=creds, cache_discovery=False)
        created = (
            service.events()
            .insert(
                calendarId="primary",
                body={
                    "summary": summary,
                    "description": description,
                    "start": {"dateTime": start_iso},
                    "end": {"dateTime": end_iso},
                },
            )
            .execute()
        )
        return {
            "ok": True,
            "event_id": created.get("id"),
            "html_link": created.get("htmlLink"),
        }

    @registry.register(
        name="read_recent_emails",
        description="Read recent or unread Gmail messages matching a search query.",
        parameters={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Gmail search query (default 'is:unread').",
                },
                "max_results": {
                    "type": "integer",
                    "description": "Max emails to return (default 5).",
                },
            },
        },
        tier=PermissionTier.AUTO_READ,
    )
    def read_recent_emails(
        query: str = "is:unread", max_results: int = 5
    ) -> dict[str, Any]:
        creds = get_google_credentials(interactive=True)
        if not creds:
            return {
                "configured": False,
                "message": f"Gmail is not linked yet. Place Google OAuth 'credentials.json' at {GOOGLE_CREDS_PATH}.",
            }
        from googleapiclient.discovery import build

        service = build("gmail", "v1", credentials=creds, cache_discovery=False)
        res = (
            service.users()
            .messages()
            .list(userId="me", q=query, maxResults=max(1, min(15, int(max_results))))
            .execute()
        )
        emails: list[dict[str, str]] = []
        for m in res.get("messages", []):
            detail = (
                service.users()
                .messages()
                .get(
                    userId="me",
                    id=m["id"],
                    format="metadata",
                    metadataHeaders=["From", "Subject", "Date"],
                )
                .execute()
            )
            headers = {
                h["name"]: h["value"]
                for h in detail.get("payload", {}).get("headers", [])
            }
            emails.append(
                {
                    "id": m["id"],
                    "from": headers.get("From", ""),
                    "subject": headers.get("Subject", ""),
                    "date": headers.get("Date", ""),
                    "snippet": detail.get("snippet", ""),
                }
            )
        return {"configured": True, "count": len(emails), "emails": emails}

    @registry.register(
        name="send_email",
        description="Send an email via Gmail. Always requires explicit HUD/voice user confirmation.",
        parameters={
            "type": "object",
            "properties": {
                "to": {"type": "string", "description": "Recipient email address."},
                "subject": {"type": "string", "description": "Email subject line."},
                "body": {"type": "string", "description": "Plain-text email body."},
            },
            "required": ["to", "subject", "body"],
        },
        tier=PermissionTier.CONFIRM,
        summary_fn=lambda a: (
            f"Send Gmail to {a.get('to')} — Subject: '{a.get('subject')}'"
        ),
    )
    def send_email(to: str, subject: str, body: str) -> dict[str, Any]:
        creds = get_google_credentials(interactive=True)
        if not creds:
            return {
                "ok": False,
                "error": f"Missing {GOOGLE_CREDS_PATH} for Gmail OAuth.",
            }
        from googleapiclient.discovery import build

        email = EmailMessage()
        email.set_content(body)
        email["To"] = to
        email["Subject"] = subject
        encoded = base64.urlsafe_b64encode(email.as_bytes()).decode("ascii")

        service = build("gmail", "v1", credentials=creds, cache_discovery=False)
        sent = (
            service.users()
            .messages()
            .send(userId="me", body={"raw": encoded})
            .execute()
        )
        return {"ok": True, "message_id": sent.get("id"), "to": to}
