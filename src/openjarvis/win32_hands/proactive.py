"""Proactive Heartbeat Daemon: announces finished timers, 10-min meeting warnings, and daily rundowns."""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from datetime import datetime, timezone
from typing import Any

import psutil

from openjarvis.agents.guarded_desktop import JarvisOrchestrator
from openjarvis.core.events import EventType
from openjarvis.scheduler.scheduler import TaskScheduler
from openjarvis.win32_hands.config import GOOGLE_TOKEN_PATH, JarvisConfig
from openjarvis.win32_hands.memory_store import MemoryStore
from openjarvis.win32_hands.permissions import PermissionTier, ToolRegistry
from openjarvis.win32_hands.productivity import (
    fetch_upcoming_calendar_events_sync,
    get_google_credentials,
)

logger = logging.getLogger("jarvis.proactive")


class ProactiveDaemon:
    """Runs lightweight background ticks for timers, calendar heads-ups, and morning briefings."""

    def __init__(
        self,
        *,
        config: JarvisConfig,
        store: MemoryStore,
        orchestrator: JarvisOrchestrator,
    ) -> None:
        self.config = config
        self.store = store
        self.orchestrator = orchestrator
        self._scheduler: Any = None
        self._scheduled_tasks: set[asyncio.Task[Any]] = set()
        self._cached_timer_ver = -1
        self._next_timer_due: str | None = None
        self._next_timer_sync_ts = 0.0

    def start(self) -> None:
        from apscheduler.schedulers.asyncio import AsyncIOScheduler

        if self._scheduler is None:
            self._scheduler = AsyncIOScheduler()
        self._scheduler.add_job(
            self._check_timers,
            "interval",
            seconds=2,
            id="timers_tick",
            replace_existing=True,
        )
        self._scheduler.add_job(
            self._check_calendar_and_briefing,
            "interval",
            seconds=60,
            id="minute_tick",
            replace_existing=True,
        )
        self._scheduler.add_job(
            self._check_inbox_monitors,
            "interval",
            seconds=300,
            id="inbox_monitors_tick",
            replace_existing=True,
        )
        if not self._scheduler.running:
            self._scheduler.start()
        logger.info("Proactive daemon started")

    def stop(self) -> None:
        if self._scheduler is not None and self._scheduler.running:
            self._scheduler.shutdown(wait=False)

    async def _check_timers(self) -> None:
        now_iso = datetime.now(timezone.utc).isoformat()
        now_mono = time.monotonic()
        store_ver = getattr(self.store, "_timer_version", 0)
        needs_sync = (
            store_ver != self._cached_timer_ver
            or (now_mono - self._next_timer_sync_ts) >= 10.0
        )
        if not needs_sync and (
            self._next_timer_due is None or now_iso < self._next_timer_due
        ):
            return

        due = self.store.get_due_timers(now_iso)
        for timer in due:
            self.store.mark_timer_fired(timer["id"])
            await self.orchestrator.announce_proactive(
                category="timer",
                title="Timer Complete",
                message=f"Sir, your timer for '{timer['label']}' is up.",
                timer_id=int(timer["id"]),
            )
        active = self.store.get_active_timers()
        self._next_timer_due = str(active[0]["fire_at"]) if active else None
        self._cached_timer_ver = getattr(self.store, "_timer_version", 0)
        self._next_timer_sync_ts = now_mono

    async def _check_battery(self) -> None:
        """Alert HUD once per discharge cycle when laptop battery drops to <=20% unplugged."""
        try:
            batt = psutil.sensors_battery()
        except Exception:
            batt = None
        if not batt:
            return

        if batt.power_plugged:
            if self.store.get_kv("low_battery_warned") == "1":
                self.store.set_kv("low_battery_warned", "0")
            return

        if batt.percent <= 20 and self.store.get_kv("low_battery_warned") != "1":
            self.store.set_kv("low_battery_warned", "1")
            await self.orchestrator.announce_proactive(
                category="battery",
                title="Low Laptop Battery",
                message=f"Heads up, Sir — your laptop battery is at {round(batt.percent)}% and unplugged.",
            )

    async def _check_inbox_monitors(self) -> None:
        """Zero-LLM-token background Gmail rule monitor (checks unread headers matching saved filters)."""
        import json

        rules = self.store.list_inbox_monitors()
        if not rules or not GOOGLE_TOKEN_PATH.exists():
            return

        def _poll_gmail_sync() -> list[tuple[dict[str, Any], list[str], str]]:
            creds = get_google_credentials(interactive=False)
            if not creds:
                return []
            from googleapiclient.discovery import build

            svc = build("gmail", "v1", credentials=creds, cache_discovery=False)
            hits: list[tuple[dict[str, Any], list[str], str]] = []
            for r in rules:
                clauses = ["is:unread"]
                if r.get("from_filter"):
                    clauses.append(f"from:{r['from_filter']}")
                if r.get("subject_filter"):
                    clauses.append(f"subject:{r['subject_filter']}")
                q = " ".join(clauses)
                res = (
                    svc.users()
                    .messages()
                    .list(userId="me", q=q, maxResults=1)
                    .execute()
                )
                msgs = res.get("messages", [])
                if not msgs:
                    continue
                mid = str(msgs[0].get("id") or "")
                seen_ids: list[str] = json.loads(r.get("seen_ids_json") or "[]")
                if not mid or mid in seen_ids:
                    continue
                meta = (
                    svc.users()
                    .messages()
                    .get(
                        userId="me",
                        id=mid,
                        format="metadata",
                        metadataHeaders=["Subject", "From"],
                    )
                    .execute()
                )
                hdrs = {
                    h["name"].lower(): h["value"]
                    for h in meta.get("payload", {}).get("headers", [])
                }
                subj = hdrs.get("subject", "(No subject)")
                sender = hdrs.get("from", "Unknown sender")
                seen_ids.append(mid)
                hits.append((r, seen_ids, f"{sender} — {subj}"))
            return hits

        try:
            alerts = await asyncio.to_thread(_poll_gmail_sync)
        except Exception:
            return
        for rule, seen_ids, summary in alerts:
            self.store.update_inbox_monitor_seen(int(rule["id"]), seen_ids)
            await self.orchestrator.announce_proactive(
                category="inbox_monitor",
                title=f"Inbox Alert: {rule['label']}",
                message=f"New priority email matching '{rule['label']}': {summary}",
            )

    async def _check_calendar_and_briefing(self) -> None:
        await self._check_battery()

        # 1. Check 10-minute Google Calendar meeting warnings
        events = await asyncio.to_thread(fetch_upcoming_calendar_events_sync, 12)
        for ev in events:
            ev_id = ev.get("id")
            if not ev_id:
                continue
            kv_key = f"cal_warned_{ev_id}"
            if self.store.get_kv(kv_key) == "1":
                continue
            self.store.set_kv(kv_key, "1")
            summary = ev.get("summary") or "Upcoming meeting"
            await self.orchestrator.announce_proactive(
                category="calendar",
                title="Upcoming Meeting (10 min)",
                message=f"Heads up, Sir — '{summary}' starts in about ten minutes.",
            )

        # 2. Automatic once-per-day Morning Briefing
        now_local = datetime.now().astimezone()
        today_str = now_local.strftime("%Y-%m-%d")
        hhmm_now = now_local.strftime("%H:%M")
        weekday_idx = now_local.weekday()  # 0=Mon .. 6=Sun

        # Check user-defined recurring scheduled automations
        for job in self.store.list_scheduled_jobs():
            if job["last_run_date"] == today_str or job["time_hhmm"] != hhmm_now:
                continue
            days_rule = job["days"]
            if days_rule == "weekdays" and weekday_idx >= 5:
                continue
            if days_rule == "weekends" and weekday_idx < 5:
                continue
            self.store.mark_scheduled_job_ran(job["id"], today_str)
            task = asyncio.create_task(
                self.orchestrator.handle_user_input(
                    job["command_text"],
                    channel="scheduler",
                    speak_reply=not self.config.runtime.dnd_enabled,
                )
            )
            self._scheduled_tasks.add(task)
            task.add_done_callback(self._scheduled_tasks.discard)

        if (
            self.config.morning_briefing_hour <= now_local.hour < 18
            and self.store.get_kv("last_briefing_date") != today_str
        ):
            self.store.set_kv("last_briefing_date", today_str)
            await self.trigger_briefing_now()

    async def trigger_briefing_now(self) -> str:
        """Compile and deliver a crisp daily rundown."""
        now_local = datetime.now().astimezone()
        greeting = (
            "Good morning"
            if now_local.hour < 12
            else "Good afternoon"
            if now_local.hour < 17
            else "Good evening"
        )
        todos = self.store.list_todos(include_completed=False)
        timers = self.store.get_active_timers()
        events = await asyncio.to_thread(fetch_upcoming_calendar_events_sync, 720)

        parts = [
            f"{greeting}, Sir. It is {now_local.strftime('%I:%M %p on %A, %B %d')}."
        ]
        if todos:
            top = ", ".join(t["task"] for t in todos[:3])
            parts.append(
                f"You have {len(todos)} open task{'s' if len(todos) != 1 else ''}, led by: {top}."
            )
        else:
            parts.append("Your to-do list is currently clear.")

        if events:
            next_ev = events[0].get("summary", "an event")
            parts.append(
                f"You have {len(events)} calendar event{'s' if len(events) != 1 else ''} coming up, starting with {next_ev}."
            )

        if timers:
            parts.append(
                f"There {'is' if len(timers) == 1 else 'are'} {len(timers)} active timer{'s' if len(timers) != 1 else ''}."
            )

        summary = " ".join(parts)
        await self.orchestrator.announce_proactive(
            category="briefing",
            title="Daily Briefing",
            message=summary,
        )
        return summary


class OrchestratorSchedulerBridge:
    """Bridges ``TaskScheduler`` execution and events onto the desktop orchestrator and bus."""

    def __init__(
        self,
        *,
        orchestrator: Any,
        config: JarvisConfig,
        bus: Any = None,
        core_bus: Any = None,
    ) -> None:
        self.orchestrator = orchestrator
        self.config = config
        self.bus = bus
        self.core_bus = core_bus
        self._loop: asyncio.AbstractEventLoop | None = None

    def set_loop(self, loop: asyncio.AbstractEventLoop | None) -> None:
        self._loop = loop

    def publish(self, event_type: Any, data: dict[str, Any] | None = None) -> Any:
        """Forward ``TaskScheduler`` string events as typed ``EventType`` events."""
        typed_event = event_type
        if isinstance(event_type, str):
            try:
                typed_event = EventType(event_type)
            except ValueError:
                typed_event = event_type
        res = None
        if self.core_bus is not None and isinstance(typed_event, EventType):
            try:
                res = self.core_bus.publish(typed_event, data)
            except Exception as exc:
                logger.debug("Scheduler core_bus publish skipped: %s", exc)
        if (
            self.bus is not None
            and self._loop is not None
            and not self._loop.is_closed()
        ):
            ev_name = (
                typed_event.value
                if isinstance(typed_event, EventType)
                else str(event_type)
            )
            safe_data = {
                k: v
                for k, v in (data or {}).items()
                if isinstance(v, (str, int, float, bool))
            }
            try:
                self._loop.call_soon_threadsafe(
                    lambda name=ev_name, payload=safe_data: asyncio.create_task(
                        self.bus.emit("openjarvis_event", event=name, data=payload)
                    )
                )
            except RuntimeError:
                pass
        return res

    def ask(self, prompt: str, **_kwargs: Any) -> str:
        """Execute a due scheduled prompt synchronously from the scheduler thread."""
        speak_reply = not bool(getattr(self.config.runtime, "dnd_enabled", False))
        coro = self.orchestrator.handle_user_input(
            prompt,
            channel="scheduler",
            speak_reply=speak_reply,
        )
        loop = self._loop
        if loop is not None and loop.is_running():
            fut = asyncio.run_coroutine_threadsafe(coro, loop)
            return str(fut.result(timeout=120.0) or "")

        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return str(asyncio.run(coro) or "")

        result_box: list[str] = []
        err_box: list[BaseException] = []

        def _runner() -> None:
            try:
                result_box.append(str(asyncio.run(coro) or ""))
            except BaseException as exc:  # noqa: BLE001
                err_box.append(exc)

        t = threading.Thread(target=_runner, daemon=True)
        t.start()
        t.join(timeout=125.0)
        if err_box:
            raise err_box[0]
        return result_box[0] if result_box else ""


def register_scheduler_tools(registry: ToolRegistry, scheduler: TaskScheduler) -> None:
    """Register native OpenJarvis cron/interval/once scheduler tools on ``ToolRegistry``."""

    @registry.register(
        name="schedule_task",
        description=(
            "Schedule a task for future or recurring execution. "
            "Supports cron expressions, interval (seconds), or "
            "one-time ISO datetime scheduling."
        ),
        parameters={
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "The prompt/query to execute on schedule.",
                },
                "schedule_type": {
                    "type": "string",
                    "description": "Schedule type: 'cron', 'interval', or 'once'.",
                    "enum": ["cron", "interval", "once"],
                },
                "schedule_value": {
                    "type": "string",
                    "description": (
                        "Schedule value: cron expression, seconds for "
                        "interval, or ISO datetime for once."
                    ),
                },
                "agent": {
                    "type": "string",
                    "description": "Agent to use for execution (default: simple).",
                },
                "tools": {
                    "type": "string",
                    "description": (
                        "Comma-separated tool names for agent (e.g. 'calculator,think')."
                    ),
                },
            },
            "required": ["prompt", "schedule_type", "schedule_value"],
        },
        tier=PermissionTier.AUTO_SAFE,
    )
    def schedule_task(
        prompt: str,
        schedule_type: str,
        schedule_value: str,
        agent: str = "simple",
        tools: str = "",
    ) -> dict[str, Any]:
        clean_prompt = str(prompt or "").strip()
        clean_type = str(schedule_type or "").strip().lower()
        clean_value = str(schedule_value or "").strip()
        if not clean_prompt or not clean_type or not clean_value:
            return {
                "ok": False,
                "error": "Missing required parameters: prompt, schedule_type, schedule_value.",
            }
        if clean_type not in ("cron", "interval", "once"):
            return {
                "ok": False,
                "error": f"Invalid schedule_type {schedule_type!r}; expected 'cron', 'interval', or 'once'.",
            }
        if clean_type == "interval":
            try:
                secs = float(clean_value)
            except ValueError:
                return {
                    "ok": False,
                    "error": "Interval schedule_value must be a positive number of seconds.",
                }
            if secs <= 0:
                return {
                    "ok": False,
                    "error": "Interval schedule_value must be a positive number of seconds.",
                }
        elif clean_type == "once":
            try:
                datetime.fromisoformat(clean_value.replace("Z", "+00:00"))
            except ValueError as exc:
                return {
                    "ok": False,
                    "error": f"Invalid ISO datetime for once schedule: {exc}",
                }
        try:
            task = scheduler.create_task(
                prompt=clean_prompt,
                schedule_type=clean_type,
                schedule_value=clean_value,
                agent=str(agent or "simple"),
                tools=str(tools or ""),
            )
            return {
                "ok": True,
                "task_id": task.id,
                "schedule_type": task.schedule_type,
                "schedule_value": task.schedule_value,
                "next_run": task.next_run,
                "status": task.status,
            }
        except Exception as exc:
            return {"ok": False, "error": f"Failed to schedule task: {exc}"}

    @registry.register(
        name="list_scheduled_tasks",
        description="List all scheduled tasks, optionally filtered by status.",
        parameters={
            "type": "object",
            "properties": {
                "status": {
                    "type": "string",
                    "description": (
                        "Filter by status: 'active', 'paused', 'completed', 'cancelled'."
                    ),
                },
            },
        },
        tier=PermissionTier.AUTO_READ,
    )
    def list_scheduled_tasks(status: str | None = None) -> dict[str, Any]:
        try:
            tasks = scheduler.list_tasks(status=status or None)
            items = [t.to_dict() for t in tasks]
            return {"ok": True, "count": len(items), "tasks": items}
        except Exception as exc:
            return {"ok": False, "error": f"Failed to list tasks: {exc}"}

    @registry.register(
        name="pause_scheduled_task",
        description="Pause an active scheduled task.",
        parameters={
            "type": "object",
            "properties": {
                "task_id": {
                    "type": "string",
                    "description": "ID of the task to pause.",
                },
            },
            "required": ["task_id"],
        },
        tier=PermissionTier.AUTO_SAFE,
    )
    def pause_scheduled_task(task_id: str) -> dict[str, Any]:
        clean_id = str(task_id or "").strip()
        if not clean_id:
            return {"ok": False, "error": "Missing required parameter: task_id."}
        try:
            scheduler.pause_task(clean_id)
            return {"ok": True, "task_id": clean_id, "status": "paused"}
        except KeyError:
            return {"ok": False, "error": f"Task not found: {clean_id}"}
        except Exception as exc:
            return {"ok": False, "error": f"Failed to pause task: {exc}"}

    @registry.register(
        name="resume_scheduled_task",
        description="Resume a paused scheduled task.",
        parameters={
            "type": "object",
            "properties": {
                "task_id": {
                    "type": "string",
                    "description": "ID of the task to resume.",
                },
            },
            "required": ["task_id"],
        },
        tier=PermissionTier.AUTO_SAFE,
    )
    def resume_scheduled_task(task_id: str) -> dict[str, Any]:
        clean_id = str(task_id or "").strip()
        if not clean_id:
            return {"ok": False, "error": "Missing required parameter: task_id."}
        try:
            scheduler.resume_task(clean_id)
            return {"ok": True, "task_id": clean_id, "status": "active"}
        except KeyError:
            return {"ok": False, "error": f"Task not found: {clean_id}"}
        except Exception as exc:
            return {"ok": False, "error": f"Failed to resume task: {exc}"}
