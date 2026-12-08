"""Proactive Heartbeat Daemon: announces finished timers, 10-min meeting warnings, and daily rundowns."""

from __future__ import annotations

import asyncio
import logging
import time
from datetime import datetime, timezone
from typing import Any

import psutil
from apscheduler.schedulers.asyncio import AsyncIOScheduler

from openjarvis.agents.guarded_desktop import JarvisOrchestrator
from openjarvis.win32_hands.config import GOOGLE_TOKEN_PATH, JarvisConfig
from openjarvis.win32_hands.memory_store import MemoryStore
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
        self._scheduler = AsyncIOScheduler()
        self._cached_timer_ver = -1
        self._next_timer_due: str | None = None
        self._next_timer_sync_ts = 0.0

    def start(self) -> None:
        self._scheduler.add_job(
            self._check_timers, "interval", seconds=2, id="timers_tick"
        )
        self._scheduler.add_job(
            self._check_calendar_and_briefing,
            "interval",
            seconds=60,
            id="minute_tick",
        )
        self._scheduler.add_job(
            self._check_inbox_monitors,
            "interval",
            seconds=300,
            id="inbox_monitors_tick",
        )
        self._scheduler.start()
        logger.info("Proactive daemon started")

    def stop(self) -> None:
        if self._scheduler.running:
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
            self._scheduled_tasks = getattr(self, "_scheduled_tasks", set())
            self._scheduled_tasks.add(task)
            task.add_done_callback(lambda t: self._scheduled_tasks.discard(t))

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
