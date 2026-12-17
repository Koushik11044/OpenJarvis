"""Local Zero-Key Reflex Engine: executes clear everyday PC commands in <15ms with 0 API tokens."""

from __future__ import annotations

import asyncio
import ctypes
import difflib
import math
import re
import time
from ctypes import wintypes
from typing import Any
from urllib.parse import quote_plus

from freefall.instant import (
    is_browser as freefall_is_browser,
)
from freefall.instant import (
    match as freefall_instant_match,
)

from openjarvis.win32_hands.bus import EventBus
from openjarvis.win32_hands.memory_store import MemoryStore
from openjarvis.win32_hands.permissions import (
    PermissionGate,
    PermissionTier,
    ToolDef,
    ToolRegistry,
)

_OPEN_APP_RE = re.compile(
    r"^(?:please\s+)?(?:open|launch|start)\s+(?:the\s+)?([A-Za-z0-9 .+_-]{2,32}?)(?:\s+app|\s+application)?[.!?]*$",
    re.I,
)
_VOL_SET_RE = re.compile(
    r"^(?:set\s+)?(?:master\s+)?volume\s+(?:to\s+)?(\d{1,3})\s*%?[.!?]*$",
    re.I,
)
_MEDIA_WORDS: list[tuple[re.Pattern[str], str, str]] = [
    (
        re.compile(
            r"^(?:mute|unmute|toggle\s+mute)(?:\s+(?:audio|volume|pc))?[.!?]*$", re.I
        ),
        "mute_toggle",
        "Toggled mute, Sir.",
    ),
    (
        re.compile(
            r"^(?:pause|resume|play\s+pause)(?:\s+(?:music|media|video|playback))?[.!?]*$",
            re.I,
        ),
        "play_pause",
        "Toggled media playback, Sir.",
    ),
    (
        re.compile(r"^(?:next\s+(?:song|track)|skip\s+(?:song|track))[.!?]*$", re.I),
        "next_track",
        "Skipped to the next track, Sir.",
    ),
    (
        re.compile(
            r"^(?:previous\s+(?:song|track)|prev\s+(?:song|track))[.!?]*$", re.I
        ),
        "prev_track",
        "Returned to the previous track, Sir.",
    ),
]
_BRIGHT_RE = re.compile(
    r"^(?:set\s+)?(?:screen\s+|display\s+)?brightness\s+(?:to\s+)?(\d{1,3})\s*%?[.!?]*$",
    re.I,
)
_POWER_RE = re.compile(
    r"^(?:please\s+)?(lock|sleep|shutdown|shut\s+down|restart|reboot)\s+(?:my\s+|the\s+)?(?:pc|computer|laptop|screen|system)[.!?]*$",
    re.I,
)
_TIMER_RE = re.compile(
    r"^(?:set\s+)?(?:a\s+)?(\d+)\s*(second|seconds|sec|secs|s|minute|minutes|min|mins|m|hour|hours|hr|hrs|h)\s+timer(?:\s+(?:for|called|named)\s+(.+?))?[.!?]*$",
    re.I,
)
_TIMER_ALT_RE = re.compile(
    r"^set\s+(?:a\s+)?timer\s+for\s+(\d+)\s*(second|seconds|sec|secs|s|minute|minutes|min|mins|m|hour|hours|hr|hrs|h)(?:\s+(?:for|called|named)\s+(.+?))?[.!?]*$",
    re.I,
)
_YT_PLAY_RE = re.compile(
    r"^(?:play|put\s+on)\s+(.+?)\s+on\s+youtube[.!?]*$",
    re.I,
)
_SYS_STATUS_RE = re.compile(
    r"^(?:give\s+me\s+a\s+quick\s+windows\s+system\s+health\s+report|system\s+status|pc\s+status|pc\s+health|system\s+health|battery\s+status|status\s+check)[.!?]*$",
    re.I,
)
_LIST_TASKS_TIMERS_RE = re.compile(
    r"^list\s+my\s+(?:pending\s+)?(?:to-?dos|tasks)\s+and\s+(?:active\s+)?timers[.!?]*$",
    re.I,
)
_ROUTINE_RE = re.compile(
    r"^(?:run|start|activate|launch)\s+(?:routine\s+)?([A-Za-z0-9 _-]{2,40}?)(?:\s+routine)?[.!?]*$",
    re.I,
)
_UNDO_RE = re.compile(
    r"^(?:please\s+)?(?:undo(?:\s+that|\s+last\s+(?:edit|action|change))?|revert\s+that)[.!?]*$",
    re.I,
)
_SNOOZE_RE = re.compile(
    r"^(?:please\s+)?snooze(?:\s+(?:that|timer|alarm|reminder))?(?:\s+for\s+(\d+)\s*(minute|minutes|min|mins|second|seconds|sec|secs))?[.!?]*$",
    re.I,
)
_OPEN_SITE_RE = re.compile(
    r"^(?:please\s+)?(?:open|launch|go\s+to|visit)\s+(?:the\s+)?([A-Za-z0-9._-]{2,40}?)(?:\s+(?:website|site|homepage))?(?:\s+(?:on|in)\s+(google\s+chrome|chrome|brave|edge))?[.!?]*$",
    re.I,
)
_SEARCH_WEB_RE = re.compile(
    r"^(?:please\s+)?search\s+(?:for\s+)?(.+?)\s+(?:on|in)\s+(google(?:\s+chrome)?|chrome|youtube|yt)[.!?]*$",
    re.I,
)
_OPEN_VERB_TYPO_RE = re.compile(
    r"^(?:please\s+)?(?:ope|opn|opne|oepn)\s+([A-Za-z0-9 ._]{2,32})[.!?]*$",
    re.I,
)
_OPEN_GLUED_RE = re.compile(
    r"^(?:please\s+)?open\s*([A-Za-z0-9]{2,20})[.!?]*$",
    re.I,
)
_NEW_TAB_SEARCH_RE = re.compile(r"\b(?:in\s+a\s+)?new\s+tab\b", re.I)
_NEW_TAB_STRIP_RE = re.compile(
    r"\s+(?:in\s+a\s+|into\s+a\s+)?new\s+tab\b",
    re.I,
)
_SHOW_NUMBERS_RE = re.compile(r"^(?:please\s+)?show(?:\s+the)?\s+numbers?[.!?]*$")
_HIDE_NUMBERS_RE = re.compile(r"^(?:please\s+)?hide(?:\s+the)?\s+numbers?[.!?]*$")
_CLICK_NUMBER_RE = re.compile(r"^(?:please\s+)?click(?:\s+number)?\s+(\d{1,2})[.!?]*$")
_ALNUM_WORD_RE = re.compile(r"[a-z0-9]+")
_COMMON_SITE_MAP: dict[str, str] = {
    "youtube": "https://www.youtube.com",
    "google": "https://www.google.com",
    "gmail": "https://mail.google.com",
    "github": "https://github.com",
    "chatgpt": "https://chatgpt.com",
    "gemini": "https://gemini.google.com",
    "reddit": "https://www.reddit.com",
    "netflix": "https://www.netflix.com",
    "whatsapp": "https://web.whatsapp.com",
    "spotify": "https://open.spotify.com",
    "canva": "https://www.canva.com",
    "calendar": "https://calendar.google.com",
    "docs": "https://docs.google.com",
    "drive": "https://drive.google.com",
    "maps": "https://maps.google.com",
    "linkedin": "https://www.linkedin.com",
    "instagram": "https://www.instagram.com",
    "twitter": "https://x.com",
    "x": "https://x.com",
}
_COMMON_APP_NAMES: tuple[str, ...] = (
    "chrome",
    "google chrome",
    "brave",
    "edge",
    "notepad",
    "calculator",
    "explorer",
    "paint",
    "terminal",
    "vscode",
    "settings",
    "task manager",
)


_COMMON_SITE_KEYS: tuple[str, ...] = tuple(_COMMON_SITE_MAP.keys())
_OPEN_VOCAB: tuple[str, ...] = (*_COMMON_SITE_KEYS, *_COMMON_APP_NAMES)
_SKIP_APP_WORDS: frozenset[str] = frozenset(
    {
        "tab",
        "window",
        "file",
        "folder",
        "page",
        "url",
        "website",
        "site",
        "link",
        "youtube",
        "google",
        "gmail",
        "github",
        "chatgpt",
        "gemini",
        "reddit",
        "netflix",
        "whatsapp",
        "spotify",
        "canva",
        "calendar",
        "docs",
        "drive",
        "notes",
        "downloads",
        "documents",
        "desktop",
        "resume",
        "cv",
        "report",
        "pdf",
        "search",
        "play",
        "type",
        "write",
    }
)


def _normalize_single_open_typo(text: str) -> str:
    """Fix glued/typoed single-clause open commands like 'openyoutbe' or 'ope youtube'."""
    stripped = text.strip()
    head = stripped[:16].lower()
    if (
        "open" not in head
        and "ope" not in head
        and "opn" not in head
        and "oepn" not in head
        and "please" not in head
    ):
        return stripped
    m_verb = _OPEN_VERB_TYPO_RE.match(stripped)
    if m_verb:
        stripped = f"open {m_verb.group(1).strip()}"
    m = _OPEN_GLUED_RE.match(stripped)
    if not m:
        return stripped
    cand = m.group(1).lower()
    if cand == "yt":
        return "open youtube"
    if cand in _COMMON_SITE_MAP or cand in _COMMON_APP_NAMES:
        return f"open {cand}"
    matches = difflib.get_close_matches(cand, _OPEN_VOCAB, n=1, cutoff=0.72)
    if matches:
        return f"open {matches[0]}"
    return stripped


_LOCAL_FILE_EXTS = frozenset(
    {
        "pdf",
        "py",
        "js",
        "ts",
        "jsx",
        "tsx",
        "txt",
        "md",
        "doc",
        "docx",
        "xls",
        "xlsx",
        "csv",
        "json",
        "png",
        "jpg",
        "jpeg",
        "webp",
        "gif",
        "mp4",
        "mp3",
        "zip",
        "exe",
        "bat",
        "ps1",
        "ppt",
        "pptx",
        "log",
        "yaml",
        "yml",
        "toml",
        "sql",
        "ini",
        "env",
    }
)


def _unit_multiplier(unit: str) -> int:
    u = unit.lower()
    if u.startswith("h"):
        return 3600
    if u.startswith("m"):
        return 60
    return 1


class LocalReflexEngine:
    """Zero-token deterministic fast-path for unambiguous single-step desktop commands."""

    def __init__(
        self,
        *,
        registry: ToolRegistry,
        gate: PermissionGate,
        store: MemoryStore,
        bus: EventBus | None = None,
        tracker: Any = None,
        numbered_session: Any = None,
    ) -> None:
        self.registry = registry
        self.gate = gate
        self.store = store
        self.bus = bus
        self.tracker = tracker
        self.numbered_session = numbered_session
        self.last_tool_name: str | None = None
        self._last_scroll: tuple[float, int, int] | None = None

    def _active_app_name(self) -> str:
        try:
            from openjarvis.win32_hands.desktop_agent import get_hwnd_process_exe
            from openjarvis.win32_hands.ui_resolver import resolve_window_hwnd

            if self.tracker is not None and getattr(self.tracker, "last_hwnd", 0):
                exe = get_hwnd_process_exe(int(self.tracker.last_hwnd))
                if exe:
                    return exe
            hwnd, title = resolve_window_hwnd("active", self.tracker)
            exe = get_hwnd_process_exe(hwnd) if hwnd else ""
            return exe or title or ""
        except Exception:
            return ""

    async def _call(
        self, name: str, args: dict[str, Any]
    ) -> tuple[bool, dict[str, Any]]:
        tool = self.registry.get(name)
        if not tool:
            return False, {"error": f"Tool {name} not registered"}
        res = await self.gate.execute(tool, args)
        data = res.output if isinstance(res.output, dict) else {"result": res.to_text()}
        if res.approved and data.get("ok") is not False and not data.get("error"):
            self.last_tool_name = name
        return res.approved, data

    async def try_execute(self, text: str) -> str | None:
        """Execute locally if `text` is an unambiguous single-step desktop command; else return None."""
        self.last_tool_name = None
        raw_q = text.strip()
        if not raw_q or len(raw_q) > 120 or "\n" in raw_q:
            return None
        q = _normalize_single_open_typo(raw_q)
        q_low = q.lower()
        if any(
            sep in q_low for sep in (" and ", " then ", ", ", ";")
        ) and not _LIST_TASKS_TIMERS_RE.match(q):
            return None

        # 1) Combined HUD chip: "List my pending to-dos and active timers."
        if _LIST_TASKS_TIMERS_RE.match(q):
            todos = self.store.list_todos(include_completed=False)
            timers = self.store.get_active_timers()
            todo_part = (
                f"You have {len(todos)} pending task{'s' if len(todos) != 1 else ''}: "
                + ", ".join(f"#{t['id']} {t['task']}" for t in todos[:5])
                if todos
                else "Your to-do list is clear"
            )
            timer_part = (
                f"{len(timers)} active timer{'s' if len(timers) != 1 else ''} ("
                + ", ".join(f"'{t['label']}'" for t in timers[:4])
                + ")"
                if timers
                else "no active timers"
            )
            return f"{todo_part}, and {timer_part}, Sir."

        # 2) PC / System Health Status
        if _SYS_STATUS_RE.match(q):
            _, out = await self._call("get_system_status", {})
            if "cpu_percent" in out:
                batt = out.get("battery")
                batt_str = (
                    f", battery at {batt['percent']}% ({'charging' if batt['plugged_in'] else 'unplugged'})"
                    if batt
                    else ""
                )
                return (
                    f"CPU is at {out['cpu_percent']}%, RAM at {out['ram_used_gb']}/{out['ram_total_gb']} GB "
                    f"({out['ram_percent']}%){batt_str}, Sir."
                )

        # 3) Master Volume
        m_vol = _VOL_SET_RE.match(q)
        if m_vol:
            lvl = max(0, min(100, int(m_vol.group(1))))
            approved, out = await self._call(
                "control_volume_and_media", {"volume_percent": lvl}
            )
            if approved and out.get("ok"):
                return f"Master volume set to {lvl}%, Sir."
            return None

        # 4) Media / Mute transport
        for pat, action, reply in _MEDIA_WORDS:
            if pat.match(q):
                approved, out = await self._call(
                    "control_volume_and_media", {"media_action": action}
                )
                return reply if (approved and out.get("ok")) else None

        # 5) Laptop Screen Brightness
        m_br = _BRIGHT_RE.match(q)
        if m_br and self.registry.get("set_screen_brightness"):
            lvl = max(0, min(100, int(m_br.group(1))))
            _, out = await self._call("set_screen_brightness", {"percent": lvl})
            if out.get("ok"):
                return f"Screen brightness set to {lvl}%, Sir."
            return f"Could not adjust display brightness ({out.get('error', 'unsupported display')})."

        # 6) Lock / Sleep / Restart / Shutdown
        m_pwr = _POWER_RE.match(q)
        if m_pwr:
            raw_act = m_pwr.group(1).lower().replace(" ", "")
            act_map = {
                "lock": "lock",
                "sleep": "sleep",
                "shutdown": "shutdown",
                "restart": "restart",
                "reboot": "restart",
            }
            act = act_map.get(raw_act, "lock")
            if act == "lock" and self.registry.get("lock_pc"):
                _, out = await self._call("lock_pc", {})
                return (
                    "Workstation locked, Sir."
                    if out.get("ok")
                    else "Unable to lock workstation."
                )
            if self.registry.get("system_power_action"):
                approved, out = await self._call("system_power_action", {"action": act})
                if not approved:
                    return f"Cancelled {act} command, Sir."
                if out.get("ok"):
                    return f"Executing {act} now, Sir."
                return f"Unable to execute {act}: {out.get('error', 'unknown error')}"

        # 7) Quick Timers
        m_tmr = _TIMER_RE.match(q) or _TIMER_ALT_RE.match(q)
        if m_tmr:
            amount = int(m_tmr.group(1))
            unit = m_tmr.group(2)
            label = (m_tmr.group(3) or "Timer").strip()
            secs = max(1, amount * _unit_multiplier(unit))
            approved, out = await self._call(
                "set_timer_or_reminder",
                {"label": label, "duration_seconds": secs},
            )
            if not (approved and out.get("ok")):
                return None
            if self.bus is not None:
                await self.bus.emit(
                    "rich_card",
                    card_type="timers",
                    data={"timers": self.store.get_active_timers()},
                )
            return f"Timer set for {amount} {unit} ('{label}', firing at {out.get('fires_at_local', 'soon')}), Sir."

        # 8) Universal 'Undo That' Rollback (<10ms, 0 tokens)
        if _UNDO_RE.match(q) and self.registry.get("undo_last_action"):
            _, out = await self._call("undo_last_action", {})
            if out.get("ok"):
                return f"Reverted {out.get('description', 'your last action')}, Sir."
            return "Nothing in the undo history to revert right now, Sir."

        # 9) Snooze Active / Just-Fired Timer ('snooze that', 'snooze for 15 minutes')
        m_snz = _SNOOZE_RE.match(q)
        if m_snz:
            amt = int(m_snz.group(1)) if m_snz.group(1) else 10
            unit = m_snz.group(2) or "minutes"
            secs = max(10, amt * _unit_multiplier(unit))
            snoozed = self.store.snooze_timer(extra_seconds=secs)
            if snoozed:
                if self.bus is not None:
                    await self.bus.emit(
                        "rich_card",
                        card_type="timers",
                        data={"timers": self.store.get_active_timers()},
                    )
                return f"Snoozed '{snoozed['label']}' for {amt} {unit}, Sir."
            return "No recent timer or reminder found to snooze, Sir."

        # 10) Saved Custom Routine (exact match in SQLite)
        m_rt = _ROUTINE_RE.match(q)
        if m_rt and self.registry.get("run_routine"):
            cand = m_rt.group(1).strip()
            if self.store.get_routine(cand):
                approved, out = await self._call("run_routine", {"name": cand})
                if approved and out.get("ok"):
                    return f"Activated routine '{cand}' ({out.get('steps_completed', 0)} steps completed), Sir."
                return None

        # 11) Direct YouTube Play (single-clause only)
        if "tab" in q_low:
            wants_new_tab = bool(_NEW_TAB_SEARCH_RE.search(q))
            q_tab_clean = _NEW_TAB_STRIP_RE.sub("", q).strip()
        else:
            wants_new_tab = False
            q_tab_clean = q
        m_yt = _YT_PLAY_RE.match(q_tab_clean)
        if m_yt and self.registry.get("smart_open_web_or_youtube"):
            song = m_yt.group(1).strip()
            low_song = f" {song.lower()} "
            if song and not any(
                sep in low_song
                for sep in (",", ";", " then ", " in brave ", " in edge ")
            ):
                yt_args: dict[str, Any] = {"mode": "youtube", "query_or_url": song}
                if wants_new_tab:
                    yt_args["new_tab"] = True
                approved, out = await self._call("smart_open_web_or_youtube", yt_args)
                if approved and out.get("ok"):
                    if out.get("status") == "playing":
                        if self.bus is not None:
                            await self.bus.emit(
                                "rich_card",
                                card_type="media",
                                data={
                                    "title": out.get("video_title") or song,
                                    "url": out.get("url", ""),
                                    "browser": out.get("browser", "chrome"),
                                },
                            )
                        return f"Playing '{song}' on YouTube, Sir."
                    return f"Opened YouTube search results for '{song}', Sir."

        # 11b) Direct Web / Site Launch & Web Search (<50ms, reuses active tab by default)
        m_search = _SEARCH_WEB_RE.match(q_tab_clean)
        if m_search:
            query = m_search.group(1).strip()
            eng = m_search.group(2).strip().lower()
            target_url = (
                f"https://www.youtube.com/results?search_query={quote_plus(query)}"
                if eng.startswith("y")
                else f"https://www.google.com/search?q={quote_plus(query)}"
            )
            if self.registry.get("open_url"):
                open_args: dict[str, Any] = {"url": target_url, "browser": "default"}
                if wants_new_tab:
                    open_args["new_tab"] = True
                approved, out = await self._call("open_url", open_args)
                if approved and out.get("ok"):
                    site_lbl = "YouTube" if eng.startswith("y") else "Google"
                    return f"Opened {site_lbl} search for '{query}', Sir."
            if self.registry.get("smart_open_web_or_youtube"):
                mode = "youtube_search" if eng.startswith("y") else "google_search"
                sm_args: dict[str, Any] = {
                    "mode": mode,
                    "query_or_url": query,
                    "browser": "default",
                }
                if wants_new_tab:
                    sm_args["new_tab"] = True
                approved, out = await self._call("smart_open_web_or_youtube", sm_args)
                if approved and out.get("ok"):
                    return f"Opened search for '{query}', Sir."

        m_site = _OPEN_SITE_RE.match(q_tab_clean)
        if m_site:
            raw_site = m_site.group(1).strip().lower()
            raw_browser = (m_site.group(2) or "default").strip().lower()
            browser_arg = "chrome" if "chrome" in raw_browser else raw_browser
            ext = raw_site.rsplit(".", 1)[-1] if "." in raw_site else ""
            if ext in _LOCAL_FILE_EXTS:
                site_url = None
            else:
                site_url = _COMMON_SITE_MAP.get(raw_site)
                if site_url is None and "." in raw_site and not raw_site.endswith("."):
                    site_url = raw_site
                elif site_url is None:
                    close = difflib.get_close_matches(
                        raw_site, _COMMON_SITE_KEYS, n=1, cutoff=0.78
                    )
                    if close:
                        site_url = _COMMON_SITE_MAP[close[0]]
            if site_url:
                if self.registry.get("open_url"):
                    site_args: dict[str, Any] = {
                        "url": site_url,
                        "browser": browser_arg,
                    }
                    if wants_new_tab:
                        site_args["new_tab"] = True
                    approved, out = await self._call("open_url", site_args)
                    if approved and out.get("ok"):
                        return f"Opened {site_url} in {out.get('browser', browser_arg)}, Sir."
                if self.registry.get("smart_open_web_or_youtube"):
                    sm_site_args: dict[str, Any] = {
                        "mode": "direct_url",
                        "query_or_url": site_url,
                        "browser": browser_arg,
                    }
                    if wants_new_tab:
                        sm_site_args["new_tab"] = True
                    approved, out = await self._call(
                        "smart_open_web_or_youtube", sm_site_args
                    )
                    if approved and out.get("ok"):
                        return f"Opened {site_url}, Sir."

        # 11.5) Zero-LLM Numbered UIA Badges ("show numbers" / "hide numbers" / "click N")
        if self.numbered_session is not None:
            if _SHOW_NUMBERS_RE.match(q_low):
                count = await self.numbered_session.show_numbers()
                self.last_tool_name = "show_numbers"
                if count <= 0:
                    return "No supported controls found in the active window, Sir."
                return (
                    f"Labeled {count} controls — say 'click 1' or 'hide numbers', Sir."
                )
            if _HIDE_NUMBERS_RE.match(q_low):
                await self.numbered_session.hide_numbers()
                self.last_tool_name = "hide_numbers"
                return "Numbers hidden, Sir."
            m_pick_num = _CLICK_NUMBER_RE.match(q_low)
            if m_pick_num:
                num = int(m_pick_num.group(1))
                chosen = await self.numbered_session.resolve_number(num)
                if not chosen:
                    return "Number expired or not found. Say 'show numbers' again, Sir."
                cx, cy = int(chosen["cx"]), int(chosen["cy"])
                label = str(chosen.get("label") or f"control #{num}")
                from openjarvis.win32_hands.desktop_agent import physical_click_at
                from openjarvis.win32_hands.input_guard import PixelPatchGuard

                def _num_preview(_a: dict[str, Any]) -> dict[str, Any] | None:
                    try:
                        b64, marker, rgb = PixelPatchGuard.capture_preview_b64(
                            cx, cy, 240, 108
                        )
                        return {
                            "preview_image_b64": b64,
                            "marker": marker,
                            "patch_rgb": rgb,
                            "x": cx,
                            "y": cy,
                        }
                    except Exception:
                        return None

                async def _do_num_click(**_kw: Any) -> dict[str, Any]:
                    await asyncio.to_thread(physical_click_at, cx, cy)
                    return {"ok": True, "clicked": label}

                confirm_tool = ToolDef(
                    name="numbered_ui_click",
                    description="Confirm clicking numbered UI control",
                    parameters={"type": "object", "properties": {}},
                    handler=_do_num_click,
                    tier=PermissionTier.CONFIRM,
                    summary_fn=lambda _a: f"Click #{num} ({label}) at ({cx}, {cy})",
                    preview_fn=_num_preview,
                    confirm_timeout_s=24.0,
                )
                res = await self.gate.execute(
                    confirm_tool, {"number": num, "label": label}
                )
                self.last_tool_name = "numbered_ui_click"
                if not res.approved:
                    return "Cancelled clicking numbered control, Sir."
                return f"Clicked #{num} ({label}), Sir."

        # 11.6) Freefall Zero-LLM Instant Commands (scroll/repeat + browser-gated shortcuts)
        now_mono = time.monotonic()
        inst = freefall_instant_match(
            q,
            last_scroll=self._last_scroll,
            now=now_mono,
            platform="windows",
            app=None,
        )
        if inst is None and len(q) <= 45:
            browser_inst = freefall_instant_match(
                q,
                last_scroll=self._last_scroll,
                now=now_mono,
                platform="windows",
                app="chrome",
            )
            if browser_inst is not None and freefall_is_browser(
                self._active_app_name()
            ):
                inst = browser_inst
        if inst is not None and inst.kind in ("scroll", "repeat", "press"):
            from openjarvis.win32_hands.desktop_agent import (
                physical_wheel_at,
                send_key_chord,
            )

            if inst.kind in ("scroll", "repeat"):
                px_dy = inst.dy if inst.dy else int(round((inst.pages or 1.0) * 760))
                if inst.kind == "repeat":
                    px_dy = int(
                        math.copysign(
                            max(120, round(abs(px_dy) * (inst.scale or 1.0))),
                            px_dy,
                        )
                    )
                notches = max(1, min(20, round(abs(px_dy) / 120)))
                wheel_dir = -notches if px_dy > 0 else notches
                pt = wintypes.POINT()
                if ctypes.windll.user32.GetCursorPos(ctypes.byref(pt)):
                    await asyncio.to_thread(
                        physical_wheel_at, int(pt.x), int(pt.y), dy=wheel_dir
                    )
                    self._last_scroll = (time.monotonic(), 0, px_dy)
                    self.last_tool_name = "instant_scroll"
                    return (
                        f"Scrolled {'down' if px_dy > 0 else 'up'} {notches} "
                        f"notch{'es' if notches != 1 else ''}, Sir."
                    )
            elif inst.kind == "press" and inst.keys:
                mapped = [
                    "ctrl" if k == "control" else "win" if k == "cmd" else k
                    for k in inst.keys
                ]
                chord = "+".join(mapped)
                if chord != "ctrl+z":
                    ok = await asyncio.to_thread(send_key_chord, chord)
                    if ok:
                        self.last_tool_name = "instant_press"
                        return f"Pressed {chord}, Sir."

        # 12) Direct Desktop App Launch (single-clause, non-URL/file/web-site only)
        m_app = _OPEN_APP_RE.match(q)
        if m_app and self.registry.get("open_application"):
            app_name = m_app.group(1).strip()
            if app_name.lower() in ("google chrome", "chrome", "brave", "edge"):
                approved, out = await self._call(
                    "open_application", {"app_name": app_name}
                )
                if approved and out.get("ok"):
                    return f"Opened {app_name}, Sir."
                return None
            app_words = set(_ALNUM_WORD_RE.findall(app_name.lower()))
            low_app = f" {app_name.lower()} "
            if (
                app_name
                and "." not in app_name
                and "http" not in app_name.lower()
                and len(app_words) <= 3
                and not (app_words & _SKIP_APP_WORDS)
                and not any(
                    sep in low_app
                    for sep in (
                        ",",
                        ";",
                        " then ",
                        " to ",
                        " with ",
                        " on ",
                        " in ",
                        " at ",
                        " for ",
                        " from ",
                    )
                )
            ):
                approved, out = await self._call(
                    "open_application", {"app_name": app_name}
                )
                if approved and out.get("ok"):
                    return f"Opened {app_name}, Sir."

        return None
