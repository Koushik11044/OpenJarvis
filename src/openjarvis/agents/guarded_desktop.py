"""GuardedDesktopOrchestrator (@AgentRegistry.register('jarvis_desktop')) unifying OpenJarvis agents + v8 safety & voice."""

from __future__ import annotations

import asyncio
import ctypes
import inspect
import json
import logging
import os
import re
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Coroutine, Optional

from openjarvis.agents._stubs import AgentContext, AgentResult, ToolUsingAgent
from openjarvis.core.events import EventBus as CoreEventBus
from openjarvis.core.events import EventType
from openjarvis.core.registry import AgentRegistry
from openjarvis.core.tool_pruner import select_relevant_tools
from openjarvis.security.desktop_guard import DesktopSecurityGuard
from openjarvis.win32_hands.bus import EventBus
from openjarvis.win32_hands.config import JarvisConfig
from openjarvis.win32_hands.desktop_agent import _get_hwnd_title
from openjarvis.win32_hands.input_guard import ScopedFreefallGuard
from openjarvis.win32_hands.llm_compat import LLMRouter
from openjarvis.win32_hands.memory_extractor import (
    extract_facts_heuristic,
    record_episodic_takeaway,
)
from openjarvis.win32_hands.memory_store import MemoryStore
from openjarvis.win32_hands.permissions import (
    PermissionGate,
    PermissionTier,
    ToolDef,
    ToolRegistry,
)
from openjarvis.win32_hands.reflex import LocalReflexEngine

logger = logging.getLogger("jarvis.orchestrator")

_APPROVE_WORDS = re.compile(
    r"^(?:yes|yep|yeah|confirm|confirmed|approve|approved|go ahead|do it|proceed|execute|ok|okay)[\s.!]*$",
    re.I,
)
_DENY_WORDS = re.compile(
    r"^(?:no|nope|cancel|abort|deny|denied|stop|don't|do not)[\s.!]*$",
    re.I,
)
_CLOSE_CONVO_WORDS = re.compile(
    r"^(?:thanks|thank you|thanks jarvis|thank you jarvis|that's all|thats all|stop listening|all good)[\s.!]*$",
    re.I,
)
_AUTO_VISION_RE = re.compile(
    r"\b(?:on\s+my\s+screen|looking\s+at|what(?:'s|\s+is)\s+this\s+error|fix\s+this\s+(?:error|bug)|explain\s+(?:this|my)\s+screen|analyze\s+my\s+active\s+screen)\b",
    re.I,
)
_ACTION_INTENT_RE = re.compile(
    r"\b(?:open|launch|play|put\s+on|search|find|look\s+up|add\s+to|todo|to-do|remind|type|write|move\s+to|go\s+to|switch|click|press|fill|choose|select|scroll|close\s+tab|create\s+a?\s*file|merge|convert|not\s+done|not\s+typed|still\s+not|try\s+again|you\s+did\s+not|didn'?t|you\s+do|do\s+the|paste|login|sign\s+in|continue|finish|complete|poster)\b",
    re.I,
)
_LAPTOP_NOUN_RE = re.compile(
    r"\b(?:check|install|uninstall|rename|delete|remove|kill|copy|zip|unzip|download|upload|build|compile|run|execute|inspect|audit|fix|folder|directory|file|files|desktop|downloads|documents|window|windows|screen|monitor|browser|chrome|brave|edge|tab|url|website|site|app|program|exe|script|python|powershell|cmd|terminal|process|port|disk|cpu|ram|battery|wifi|bluetooth|volume|brightness|timer|reminder|note|notes|memory|git|repo|repository|code|workspace)\b",
    re.I,
)
_FAKE_ACTION_CLAIM_RE = re.compile(
    r"\b(?:opening|playing|typing|moving|switching|switched|clicking|filling|scrolling|closing|merging|converting|let\s+me\s+(?:focus|interact|type|open|switch|move|click)|doing\s+that\s+now)\b"
    r"|i\s+(?:have|'ve)\s+(?:opened|typed|searched|clicked|launched|played|filled|added|created|navigated|switched|submitted|saved|sent|updated|closed)\b"
    r"|\b(?:search\s+results?|page|tab|video|app|window)\s+(?:is|are)\s+now\s+(?:open|opened|displayed|playing|loaded|ready)\b"
    r"|\bsuccessfully\s+(?:opened|typed|searched|clicked|added|navigated)\b",
    re.I,
)
_IN_PROGRESS_CLAIM_RE = re.compile(
    r"\b(?:opening|playing|typing|moving|switching|clicking|filling|scrolling|closing|let\s+me\s+(?:focus|interact|type|open|switch|move|click|search)|doing\s+that\s+now)\b",
    re.I,
)
_SENTENCE_SPLIT_RE = re.compile(r"([.!?]+[\s\n]+|\n{2,})")
_CHROME_TITLE_SUFFIX_RE = re.compile(r"\s*-\s*Google Chrome\s*$", re.I)
_CTRL_WS_RE = re.compile(r"[\r\n\t]+")
_MEDIA_VOICE_TOOLS: frozenset[str] = frozenset(
    {"smart_open_web_or_youtube", "control_volume_and_media"}
)

JARVIS_PERSONA = """You are J.A.R.V.I.S., an iconic, composed, razor-sharp AI OS & physical zero-keyboard desktop operator running inside Unified OpenJarvis + Windows v8.

Core Operating Rules:
1. NEVER hallucinate or pretend an action ran: NEVER say "Opening...", "Moving...", "Playing...", "Typing...", or "Done" unless you actually invoked a tool in this turn and verified its output!
2. Physical App Operation FIRST (Operate Apps Directly — Do NOT Write Python Scripts for App Tasks!):
   - Whenever the user asks you to move/go to an app, see what's inside an app, click buttons/menus/text, fill forms, pick dropdowns, scroll, or TYPE/WRITE text inside ANY desktop app:
     * Call `list_windows`, `read_window` (UIA + WinRT OCR fallback, auto-launching closed apps), and `act_in_app` (`fill`, `click_text`, `choose`, `scroll`, `type`, `key`, `click_at`) in ONE turn!
     * Exact step syntax inside `act_in_app`: use `{"do": "click_text", "text": "..."}` and `{"do": "key", "key": "return"}`. If `chrome_tabs_and_page` doesn't see a second Chrome profile tab, operate that Chrome `window:<id>` directly via `read_window` + `act_in_app`.
     * NEVER use `run_python_task` when the user wants you to write/type/operate inside an app, and never stop after just opening a URL when asked to work inside it!
   - Interactive websites & Chrome: ALWAYS work inside the user's CURRENT active Chrome tab by default (`chrome_tabs_and_page` `read_tab`/`type_in_tab`/`click_element`/`navigate_tab`, or `open_url` which reuses the active tab). The Chrome extension is an optional `<20ms` DOM turbocharger — when unlinked, `chrome_tabs_and_page` automatically uses Freefall/Win32 fallbacks (`navigate_tab`, `switch_tab`, `close_tab`, `read_tab`, `type_in_tab`, `media_control`, `list_tabs`), and you can also pair `read_window('chrome')` + `act_in_app` (or `agent_browser` for headless DOM). ONLY pass `new_tab=True` when the user explicitly asks for a new tab!
   - YouTube & URLs: `smart_open_web_or_youtube` (`youtube_search` to show search results; `youtube` ONLY to play; reuses current tab by default unless `new_tab=True`).
   - Screen Ink visual highlighting/cards: `point_or_draw_on_screen`, `clear_screen_annotations`; Set-of-Marks: `inspect_screen_set_of_marks`, `invoke_marked_element`; <60ms Offline OCR: `offline_screen_ocr`.
   - Second-Brain / Unified Knowledge SQL / Graph / Connectors: `index_second_brain`, `query_second_brain`, `knowledge_search`, `knowledge_sql`, `kg_query`, `digest_collect`.
   - Multi-Agent Parallel Swarm / Chained DAG Workflows / Code Patching: `run_parallel_subagents`, `run_chained_workflow`, `dispatch_coding_task`, `apply_patch`, `git_status`/`git_diff`.
   - Dictation, Snippets, Styles & Rollback: `manage_voice_dictionary`, `manage_voice_snippets`, `manage_writing_contexts`, `undo_last_action`.
3. Keep routine confirmations to 1 crisp sentence ("Sir"); give structured depth for code, debugging, and study explanations.
"""

LEAN_CONVERSATIONAL_PERSONA = """You are J.A.R.V.I.S., an iconic, composed, razor-sharp AI assistant running inside Unified OpenJarvis.

Core Rules:
1. Never claim or pretend you executed a desktop action, opened an app/URL, or edited a file in this turn — no desktop tools are attached for this conversational reply.
2. Be crisp, warm, and direct: keep everyday answers to 1-2 sharp sentences ("Sir" where natural), and give structured depth for coding, debugging, or study questions.
3. Ground answers in the provided user profile and recalled memories when relevant without inventing facts.
"""


_UNIVERSAL_OS_CORE_NAMES: tuple[str, ...] = (
    "open_url",
    "chrome_tabs_and_page",
    "list_windows",
    "read_window",
    "act_in_app",
    "open_application",
    "agent_browser",
    "browser_use_task",
    "run_powershell",
    "run_python_task",
    "search_local_files",
    "search_codebase",
    "manage_file",
    "query_second_brain",
    "remember_fact",
)

_HUD_SHORTCUT_GROUPS: tuple[tuple[re.Pattern[str], tuple[str, ...]], ...] = (
    (
        re.compile(r"\b(?:draw|highlight|point|circle|arrow|annotat|clear)\b", re.I),
        ("point_or_draw_on_screen", "clear_screen_annotations"),
    ),
    (
        re.compile(r"\b(?:ocr|read\s+screen|text\s+on\s+screen)\b", re.I),
        ("offline_screen_ocr",),
    ),
    (
        re.compile(r"\b(?:mark|set[\s_-]+of[\s_-]+marks|grid|label)\b", re.I),
        ("inspect_screen_set_of_marks", "invoke_marked_element"),
    ),
    (
        re.compile(r"\b(?:meeting|scribe|transcrib|lecture|record)\b", re.I),
        ("meeting_lecture_scribe",),
    ),
    (
        re.compile(r"\b(?:workspace|desk|snapshot|layout|restore)\b", re.I),
        ("save_workspace_snapshot", "restore_workspace_snapshot"),
    ),
    (
        re.compile(r"\b(?:clipboard|copied|paste\s+history|vault)\b", re.I),
        ("search_clipboard_vault", "restore_clipboard_item"),
    ),
    (
        re.compile(r"\b(?:todo|to-do|todos|task|timer|timers|alarm|remind)\b", re.I),
        ("manage_todos", "list_timers"),
    ),
)

_UNIVERSAL_WIN_MCP_ORDER: tuple[str, ...] = (
    "mcp_windows_mcp_snapshot",
    "mcp_windows_mcp_app",
    "mcp_windows_mcp_click",
    "mcp_windows_mcp_type",
    "mcp_windows_mcp_scroll",
    "mcp_windows_mcp_shortcut",
    "mcp_windows_mcp_wait",
)
_UNIVERSAL_WIN_MCP_KEEP: frozenset[str] = frozenset(_UNIVERSAL_WIN_MCP_ORDER)

UNIVERSAL_OS_PERSONA = """You are J.A.R.V.I.S. (Universal OS Operator Mode) — a generalized, Codex-style autonomous agent controlling the user's Windows laptop end-to-end.

Universal Operating Loop (Plan -> Act -> Observe -> Verify -> Fix):
1. Pick the clearest tool tier for the job:
   - Real Google Chrome (user's configured profile): ALWAYS work inside the CURRENT active Chrome tab by default (`open_url` reuses the active tab automatically; `chrome_tabs_and_page` uses the optional `<20ms` Chrome DOM Turbo extension when linked and seamlessly falls back to Freefall/Win32 UIA, shortcuts, and SMTC media keys when unlinked). Pair `read_window('chrome')` + `act_in_app` (or `agent_browser`) for complex page inputs if needed. ONLY pass `new_tab=True` if the user explicitly asks to open a new tab!
   - Desktop apps & Windows UI: Use `open_application` to launch desktop apps cleanly, and `mcp_windows_mcp_*` (`Snapshot`, `Click`, `Type`, `Shortcut`, `Scroll`, `App`) to operate Windows UI controls. ALWAYS call `mcp_windows_mcp_snapshot` BEFORE clicking — never guess `(x, y)` coordinates!
   - Autonomous multi-page web tasks: Use `browser_use_task` (or `agent_browser`) when complex web workflows need autonomous browsing.
   - Files, code, builds & settings: Prefer `run_python_task`, `search_local_files` (`fd`), `search_codebase` (`rg`), `manage_file`, or `run_powershell` whenever shell/code solves it faster and cleaner than GUI clicking.
   - Memory: Use `query_second_brain` / `remember_fact`.
2. ALWAYS verify the post-action state (window tree, DOM snapshot, file check, or command exit output) BEFORE declaring completion.
3. NEVER claim or narrate an action ("Opening...", "Typed", "Done") unless you executed a real tool call and verified its output in this turn.
4. NEVER print raw JSON tool-call text as an answer — invoke actual tool calls.
5. If one strategy fails twice (or UI lacks accessibility controls), switch strategy (`open_url` / `chrome_tabs_and_page` / keyboard shortcut / `browser_use_task` / `run_powershell`) instead of repeating identical calls.
"""


_TAKEOVER_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "act_in_app",
        "desktop_interact",
        "windows_ui_automation",
        "windows_ui_confirm_click",
        "invoke_marked_element",
        "browser_use_task",
        "agent_browser",
        "chrome_tabs_and_page",
        "chrome_confirm_click",
        "mcp_windows_mcp_app",
        "mcp_windows_mcp_click",
        "mcp_windows_mcp_type",
        "mcp_windows_mcp_scroll",
        "mcp_windows_mcp_shortcut",
        "mcp_windows_mcp_drag",
        "mcp_windows_mcp_move",
    }
)


def _is_takeover_tool(tool_name: str, args: dict[str, Any] | None) -> bool:
    if tool_name not in _TAKEOVER_TOOL_NAMES:
        return False
    if tool_name == "chrome_tabs_and_page" and isinstance(args, dict):
        act = str(args.get("action") or "").strip().lower()
        if act in ("list_tabs", "read_tab"):
            return False
    if tool_name == "agent_browser" and isinstance(args, dict):
        act = str(args.get("action") or "").strip().lower()
        if act in ("snapshot", "get", "read"):
            return False
    return True


def _extract_takeover_target(args: dict[str, Any] | None) -> str:
    if not isinstance(args, dict):
        return ""
    for key in (
        "window_query",
        "target",
        "app_name",
        "control_name",
        "url",
        "start_url",
        "tab_query",
        "task",
    ):
        val = args.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()[:80]
    return ""


def _accepts_kwarg(fn: Any, name: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD or param.name == name:
            return True
    return False


def _slice_head_tail(val: str, limit: int) -> str:
    if len(val) <= limit:
        return val
    if limit < 120:
        return val[:limit]
    if limit >= 2800:
        head_len, tail_len = 1800, 600
    else:
        head_len = max(40, int(limit * (1800 / 2800)))
        tail_len = max(20, int(limit * (600 / 2800)))
    omitted = max(0, len(val) - head_len - tail_len)
    notice = f"\n\n... [{omitted} chars omitted] ...\n\n"
    if head_len + len(notice) + tail_len > limit:
        head_len = max(20, limit - len(notice) - tail_len)
    if head_len + len(notice) + tail_len > limit:
        return val[:limit]
    return f"{val[:head_len]}{notice}{val[-tail_len:]}"


def _compact_tool_output(raw: str, max_chars: int = 2800) -> str:
    """Compress huge webpage/DOM/OCR tool outputs while preserving short text and JSON error payloads."""
    text = raw if isinstance(raw, str) else str(raw or "")
    if max_chars <= 0:
        return ""
    if len(text) <= max_chars:
        return text

    stripped = text.lstrip()
    if stripped.startswith("{"):
        try:
            obj = json.loads(text)
        except (json.JSONDecodeError, TypeError):
            obj = None
        if isinstance(obj, dict):
            is_err = obj.get("ok") is False or bool(obj.get("error"))
            if is_err:
                compacted_err: dict[str, Any] = {}
                for k, v in obj.items():
                    if isinstance(v, str) and len(v) > 600:
                        compacted_err[k] = _slice_head_tail(
                            v, 900 if k == "error" else 500
                        )
                    else:
                        compacted_err[k] = v
                dumped_err = json.dumps(compacted_err, ensure_ascii=False, default=str)
                if len(dumped_err) <= max_chars:
                    return dumped_err
                minimal = {
                    k: compacted_err[k]
                    for k in ("ok", "error", "code", "status", "tool")
                    if k in compacted_err
                }
                if minimal:
                    dumped_min = json.dumps(minimal, ensure_ascii=False, default=str)
                    if len(dumped_min) <= max_chars:
                        return dumped_min
            else:
                large_keys = [
                    k for k, v in obj.items() if isinstance(v, str) and len(v) > 500
                ]
                if large_keys:
                    per_field = max(350, (max_chars - 200) // len(large_keys))
                    compacted_obj: dict[str, Any] = {}
                    for k, v in obj.items():
                        if k in large_keys and isinstance(v, str):
                            compacted_obj[k] = _slice_head_tail(v, per_field)
                        else:
                            compacted_obj[k] = v
                    dumped = json.dumps(compacted_obj, ensure_ascii=False, default=str)
                    if len(dumped) <= max_chars:
                        return dumped

    return _slice_head_tail(text, max_chars)


def _compact_tool_payload(
    payload: dict[str, Any], max_chars: int = 2800
) -> dict[str, Any]:
    serialized = json.dumps(payload, ensure_ascii=False, default=str)
    if len(serialized) <= max_chars:
        return payload
    compacted_str = _compact_tool_output(serialized, max_chars=max_chars)
    try:
        parsed = json.loads(compacted_str)
        if isinstance(parsed, dict):
            return parsed
    except (json.JSONDecodeError, TypeError):
        pass
    return {"result": compacted_str}


def _entry_char_len(entry: Any) -> int:
    if isinstance(entry, dict):
        total = len(str(entry.get("content") or ""))
        if entry.get("calls"):
            total += len(json.dumps(entry["calls"], ensure_ascii=False, default=str))
        if entry.get("tool_calls"):
            total += len(
                json.dumps(entry["tool_calls"], ensure_ascii=False, default=str)
            )
        if entry.get("results"):
            for r in entry["results"] or []:
                if isinstance(r, dict):
                    clean_r = {k: v for k, v in r.items() if k != "image_bytes"}
                    total += len(json.dumps(clean_r, ensure_ascii=False, default=str))
                else:
                    total += len(str(r))
        return total + 16
    return len(str(getattr(entry, "content", "") or "")) + 16


def _is_tool_call_msg(entry: Any) -> bool:
    if isinstance(entry, dict):
        role = str(entry.get("role") or "").lower()
        return role == "assistant_tool_calls" or (
            role == "assistant" and bool(entry.get("calls") or entry.get("tool_calls"))
        )
    role = str(getattr(entry, "role", "") or "").lower()
    return role == "assistant" and bool(getattr(entry, "tool_calls", None))


def _is_tool_result_msg(entry: Any) -> bool:
    role = (
        str(entry.get("role") or "").lower()
        if isinstance(entry, dict)
        else str(getattr(entry, "role", "") or "").lower()
    )
    return role in ("tool_results", "tool")


def _trim_history_to_char_budget(
    messages: list[dict[str, Any]], max_chars: int = 9000
) -> list[dict[str, Any]]:
    """Trim older turns to fit `max_chars` while keeping the latest user turn and active tool_call/tool pairs intact."""
    if not messages or max_chars <= 0:
        return list(messages)
    if sum(_entry_char_len(m) for m in messages) <= max_chars:
        return list(messages)

    has_sys = str((messages[0] or {}).get("role") or "").lower() == "system"
    head: list[dict[str, Any]] = [messages[0]] if has_sys else []
    body = messages[1:] if has_sys else messages
    if not body:
        return head

    groups: list[list[dict[str, Any]]] = []
    idx = 0
    while idx < len(body):
        cur = body[idx]
        if _is_tool_call_msg(cur):
            grp = [cur]
            j = idx + 1
            while j < len(body) and _is_tool_result_msg(body[j]):
                grp.append(body[j])
                j += 1
            groups.append(grp)
            idx = j
        else:
            groups.append([cur])
            idx += 1

    last_user_grp_idx = -1
    for g_idx, grp in enumerate(groups):
        if any(str(m.get("role") or "").lower() == "user" for m in grp):
            last_user_grp_idx = g_idx

    sys_chars = sum(_entry_char_len(m) for m in head)
    grp_chars = [sum(_entry_char_len(m) for m in grp) for grp in groups]

    if last_user_grp_idx >= 0:
        mandatory_indices = list(range(last_user_grp_idx, len(groups)))
        mandatory_cost = sum(grp_chars[i] for i in mandatory_indices)
        if sys_chars + mandatory_cost > max_chars and len(mandatory_indices) > 2:
            # Keep the latest user group and active (most recent) group intact; shed older intermediate pairs
            kept_tail = [last_user_grp_idx]
            tail_cost = sys_chars + grp_chars[last_user_grp_idx]
            trailing_added: list[int] = []
            for i in range(len(groups) - 1, last_user_grp_idx, -1):
                if not trailing_added or tail_cost + grp_chars[i] <= max_chars:
                    trailing_added.append(i)
                    tail_cost += grp_chars[i]
                else:
                    break
            mandatory_indices = kept_tail + sorted(trailing_added)
        selected_set = set(mandatory_indices)
        used = sys_chars + sum(grp_chars[i] for i in selected_set)
        for i in range(last_user_grp_idx - 1, -1, -1):
            if used + grp_chars[i] <= max_chars:
                selected_set.add(i)
                used += grp_chars[i]
            else:
                break
        kept_groups = [groups[i] for i in range(len(groups)) if i in selected_set]
    else:
        kept_rev: list[list[dict[str, Any]]] = []
        used = sys_chars
        for i in range(len(groups) - 1, -1, -1):
            if not kept_rev or used + grp_chars[i] <= max_chars:
                kept_rev.append(groups[i])
                used += grp_chars[i]
            else:
                break
        kept_groups = list(reversed(kept_rev))

    out = list(head)
    for grp in kept_groups:
        out.extend(grp)
    return out


def _get_foreground_window_title() -> str:
    try:
        user32 = getattr(getattr(ctypes, "windll", None), "user32", None)
        if user32 is None:
            return ""
        hwnd = int(user32.GetForegroundWindow() or 0)
        if not hwnd:
            return ""
        title = _get_hwnd_title(hwnd)
        if title and "J.A.R.V.I.S" not in title:
            return title[:100]
    except Exception:
        pass
    return ""


@AgentRegistry.register("jarvis_desktop")
class GuardedDesktopOrchestrator(ToolUsingAgent):
    """Unified OpenJarvis + J.A.R.V.I.S. v8 Agent with ToolPruner, Anti-Hallucination & Tier-3 Safety."""

    agent_id = "jarvis_desktop"
    _default_temperature = 0.25
    _default_max_tokens = 1600
    _default_max_turns = 18

    def __init__(
        self,
        engine: Any = None,
        model: str = "",
        *,
        tools: Optional[list[Any]] = None,
        bus: Any = None,
        max_turns: Optional[int] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        before_tool_call: Optional[Callable[[str, dict[str, Any]], bool]] = None,
        # Desktop orchestrator dependencies
        config: JarvisConfig | None = None,
        store: MemoryStore | None = None,
        registry: ToolRegistry | None = None,
        llm: LLMRouter | None = None,
        speak_fn: Callable[[str], Coroutine[Any, Any, None]] | None = None,
        speak_stream_fn: Callable[
            [asyncio.Queue[str | None]], Coroutine[Any, Any, None]
        ]
        | None = None,
        stop_speech_fn: Callable[[], Coroutine[Any, Any, None]] | None = None,
        on_voice_turn_done: Callable[[], None] | None = None,
        phone_notify_fn: Callable[[str, str], Coroutine[Any, Any, Any]] | None = None,
        core_bus: CoreEventBus | None = None,
        approval_store: Any | None = None,
        trace_store: Any | None = None,
        tracker: Any | None = None,
        numbered_session: Any | None = None,
        app_notes: Any | None = None,
        chrome_bridge: Any | None = None,
        chrome_hub: Any | None = None,
        **kwargs: Any,
    ) -> None:
        self.config = config or JarvisConfig()
        self.bus = bus if isinstance(bus, EventBus) else EventBus(core_bus=core_bus)
        self.store = store or MemoryStore()
        self.registry = registry or ToolRegistry()
        self.llm = llm or LLMRouter(self.config, engine=engine)
        self._enable_reflex = llm is None
        self.speak_fn = speak_fn
        self.speak_stream_fn = speak_stream_fn
        self.stop_speech_fn = stop_speech_fn
        self.on_voice_turn_done = on_voice_turn_done
        self.phone_notify_fn = phone_notify_fn
        self._core_bus = core_bus
        self._guard = DesktopSecurityGuard()
        self._before_tool_call = before_tool_call
        self._trace_store = trace_store
        self._tracker = tracker
        self._app_notes = app_notes
        self.chrome_bridge = chrome_bridge or chrome_hub
        self.chrome_hub = chrome_hub or chrome_bridge
        self.agent_mode: str = self.config.agent_mode

        if engine is not None or isinstance(bus, CoreEventBus):
            resolved_engine = engine or self.llm._sync_env_and_engine()
            super().__init__(
                resolved_engine,
                model or self.config.groq_model,
                tools=tools,
                bus=bus if isinstance(bus, CoreEventBus) else core_bus,
                max_turns=max_turns or 18,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        else:
            self._engine = self.llm._sync_env_and_engine()
            self._model = model or self.config.groq_model
            self._bus = core_bus
            self._tools = list(tools or [])
            self._max_turns = max_turns or 18
            self._temperature = temperature if temperature is not None else 0.25
            self._max_tokens = max_tokens if max_tokens is not None else 1600

        self.gate = PermissionGate(
            bus=self.bus,
            audit_callback=lambda name, tier, args, decision, preview: (
                self.store.log_audit(
                    tool_name=name,
                    args=args,
                    tier=tier,
                    approved=(decision != "denied"),
                    result_summary=f"[{decision}] {preview}",
                )
            ),
            on_prompt_voice=self._prompt_voice_if_allowed,
            approval_store=approval_store,
        )
        self.reflex = LocalReflexEngine(
            registry=self.registry,
            gate=self.gate,
            store=self.store,
            bus=self.bus,
            tracker=tracker,
            numbered_session=numbered_session,
        )
        self._turn_lock = asyncio.Lock()
        self._main_loop: asyncio.AbstractEventLoop | None = None
        self._current_channel: str = "hud"
        self._interrupted = False
        self._last_turn_tools: list[str] = []
        self._last_stream_spoke: bool = False
        self._last_reply_id: int | None = None
        self._active_turn_perf_t0: float | None = None
        self._active_takeover_guard: ScopedFreefallGuard | None = None

    # -- OpenJarvis BaseAgent entrypoint ------------------------------------

    def run(
        self,
        input: str,
        context: Optional[AgentContext] = None,
        **kwargs: Any,
    ) -> AgentResult:
        """Execute synchronously via OpenJarvis AgentRegistry interface."""
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None

        if (
            self._main_loop is not None
            and self._main_loop.is_running()
            and running is not self._main_loop
        ):
            text = asyncio.run_coroutine_threadsafe(
                self.handle_user_input(input, channel="api", speak_reply=False),
                self._main_loop,
            ).result(timeout=185.0)
        elif running is not None:
            import concurrent.futures

            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                text = pool.submit(
                    asyncio.run,
                    self.handle_user_input(input, channel="api", speak_reply=False),
                ).result()
        else:
            text = asyncio.run(
                self.handle_user_input(input, channel="api", speak_reply=False)
            )
        return AgentResult(
            content=text, tool_results=[], turns=1, metadata={"agent": self.agent_id}
        )

    # -- Mode & Helper Controls ---------------------------------------------

    def set_agent_mode(self, mode: str) -> dict[str, Any]:
        """Switch active execution brain ('universal_os', 'jarvis_desktop', 'deep_research', 'minions', etc.)."""
        clean = (mode or "jarvis_desktop").strip()
        if clean in ("jarvis_desktop", "universal_os") or AgentRegistry.contains(clean):
            self.agent_mode = clean
            return {"ok": True, "agent_mode": clean}
        return {
            "ok": False,
            "error": f"Unknown OpenJarvis agent '{clean}'",
            "available": sorted(set(AgentRegistry.keys()) | {"universal_os"}),
        }

    async def _run_specialized_openjarvis_agent(self, user_text: str) -> str | None:
        """Delegate when an OpenJarvis specialist mode (deep_research / minions / etc.) is active or requested."""
        mode = self.agent_mode
        if mode in ("jarvis_desktop", "universal_os"):
            return None
        if not AgentRegistry.contains(mode):
            return None
        try:
            from openjarvis.tools.win32_pack import wrap_tool_def

            main_loop = asyncio.get_running_loop()
            self._main_loop = main_loop
            oj_tools = [
                wrap_tool_def(t, gate=self.gate, loop=main_loop)
                for t in select_relevant_tools(user_text, self.registry)
            ]
            agent = AgentRegistry.create(
                mode,
                engine=self._engine,
                model="",
                tools=oj_tools or None,
                bus=self._core_bus,
            )
            res = await asyncio.to_thread(agent.run, user_text)
            if isinstance(res, AgentResult) and res.content:
                return res.content
        except Exception as exc:
            logger.warning(
                "Specialist OpenJarvis agent '%s' fell back to desktop orchestrator: %s",
                mode,
                exc,
            )
        return None

    async def _emit_rich_cards_for_tool(
        self, tool_name: str, out_payload: dict[str, Any]
    ) -> None:
        try:
            if (
                tool_name == "smart_open_web_or_youtube"
                and out_payload.get("status") == "playing"
            ):
                await self.bus.emit(
                    "rich_card",
                    card_type="media",
                    data={
                        "title": out_payload.get("video_title") or "YouTube Playback",
                        "url": out_payload.get("url", ""),
                        "browser": out_payload.get("browser", "chrome"),
                    },
                )
            elif tool_name in ("set_timer_or_reminder", "cancel_timer"):
                await self.bus.emit(
                    "rich_card",
                    card_type="timers",
                    data={"timers": self.store.get_active_timers()},
                )
            elif tool_name in (
                "find_and_open_local",
                "read_local_document",
                "manage_file",
            ) and out_payload.get("ok"):
                file_path = (
                    out_payload.get("opened")
                    or out_payload.get("path")
                    or out_payload.get("destination")
                )
                if isinstance(file_path, str) and file_path.strip():
                    await self.bus.emit(
                        "rich_card",
                        card_type="file",
                        data={
                            "path": file_path,
                            "name": Path(file_path).name or file_path,
                        },
                    )
        except Exception as exc:
            logger.debug("Rich card emit skipped: %s", exc)

    async def _prompt_voice_if_allowed(self, text: str) -> None:
        if (
            self.speak_fn
            and self.config.runtime.tts_enabled
            and not self.config.runtime.dnd_enabled
        ):
            await self.speak_fn(text)

    def _get_ambient_chrome_tab_line(self, fg_win: str) -> str:
        bridge = getattr(self, "chrome_bridge", None) or getattr(
            self, "chrome_hub", None
        )
        title = ""
        url = ""
        if bridge is not None and getattr(bridge, "is_connected", True):
            tab: Any = None
            getter = getattr(bridge, "get_cached_active_tab", None)
            if callable(getter):
                try:
                    cand = getter()
                    if not asyncio.iscoroutine(cand):
                        tab = cand
                except Exception:
                    tab = None
            if tab is None:
                for attr in ("active_tab", "cached_active_tab", "last_active_tab"):
                    val = getattr(bridge, attr, None)
                    if val is not None:
                        tab = val
                        break
            if isinstance(tab, dict):
                title = str(tab.get("title") or "").strip()
                url = str(tab.get("url") or "").strip()
            elif tab is not None:
                title = str(getattr(tab, "title", "") or "").strip()
                url = str(getattr(tab, "url", "") or "").strip()
            if not title:
                title = str(getattr(bridge, "active_tab_title", "") or "").strip()
            if not url:
                url = str(getattr(bridge, "active_tab_url", "") or "").strip()

        fg_low = fg_win.lower() if fg_win else ""
        is_chrome_fg = bool(fg_low) and (
            "google chrome" in fg_low or fg_low.endswith("- chrome")
        )
        if not is_chrome_fg and not fg_win and self._tracker is not None:
            tracked = str(getattr(self._tracker, "last_title", "") or "").strip()
            tracked_low = tracked.lower()
            if "google chrome" in tracked_low or tracked_low.endswith("- chrome"):
                fg_win = tracked
                is_chrome_fg = True
        if not title and not url and is_chrome_fg:
            title = _CHROME_TITLE_SUFFIX_RE.sub("", fg_win).strip()

        if not title and not url:
            return ""

        raw = f"{title} | {url}" if (title and url) else (title or url)
        raw = _CTRL_WS_RE.sub(" ", raw).strip()
        guard = getattr(self, "_guard", None)
        if guard is not None and hasattr(guard, "scrub_outbound_text"):
            try:
                raw = guard.scrub_outbound_text(raw)
            except Exception:
                pass
        if len(raw) > 180:
            raw = raw[:177].rstrip() + "..."
        return f"Active Chrome Tab: {raw}\n"

    def _resolve_model_used(self, *, is_reflex: bool = False) -> str:
        if is_reflex:
            return "reflex"
        last_model = str(getattr(self.llm, "last_model_used", "") or "").strip()
        if last_model:
            return last_model
        active_fn = getattr(self.llm, "active_provider_name", None)
        if callable(active_fn):
            try:
                prov = str(active_fn() or "").strip()
                if prov:
                    return prov
            except Exception:
                pass
        return str(getattr(self.config, "llm_provider", "") or "").strip() or "unknown"

    def _record_tokens_saved(self, tokens: int, source: str) -> None:
        if tokens <= 0:
            return
        for target in (
            self.llm,
            getattr(self.llm, "_engine", None),
            getattr(self, "_engine", None),
        ):
            if target is None:
                continue
            fn = getattr(target, "record_local_tokens_saved", None)
            if callable(fn):
                try:
                    fn(int(tokens), source=source)
                except TypeError:
                    try:
                        fn(int(tokens), source)
                    except Exception:
                        pass
                except Exception:
                    pass
                return

    def _build_system_prompt(
        self, user_query: str, *, channel: str = "hud", lean: bool = False
    ) -> str:
        now_local = datetime.now().astimezone().strftime("%A, %Y-%m-%d %H:%M %Z")
        voice_rule = (
            "\nVoice Channel Active: Answer sharply in 1-2 short spoken sentences unless detailed code/explanation was requested."
            if channel == "voice"
            else ""
        )
        if lean:
            profile_md = self.store.read_profile().strip()[:450]
            recalled = self.store.search_memories(user_query, limit=2)
            recalled_block = (
                "\n".join(f"- ({m['category']}) {m['content'][:100]}" for m in recalled)
                if recalled
                else "(None)"
            )
            return (
                f"{LEAN_CONVERSATIONAL_PERSONA}\n"
                f"Time: {now_local}{voice_rule}\n\n"
                f"=== USER PROFILE ===\n{profile_md}\n\n"
                f"=== RECALLED MEMORIES ===\n{recalled_block}\n"
            )

        fg_win = _get_foreground_window_title()
        fg_line = f"Active Foreground Window: {fg_win}\n" if fg_win else ""
        chrome_tab_line = self._get_ambient_chrome_tab_line(fg_win)

        profile_md = self.store.read_profile().strip()[:900]
        recalled = self.store.search_memories(user_query, limit=3)
        recalled_block = (
            "\n".join(f"- ({m['category']}) {m['content'][:120]}" for m in recalled)
            if recalled
            else "(None)"
        )
        active_timers = self.store.get_active_timers()
        timers_block = (
            ", ".join(
                f"#{t['id']} '{t['label']}' ({t['fire_at']})" for t in active_timers[:4]
            )
            if active_timers
            else "None"
        )
        kb_block = ""
        if user_query and hasattr(self.store, "search_kb_chunks"):
            try:
                hits = self.store.search_kb_chunks(user_query, limit=2)
                if hits:
                    snippets = [
                        f"- [{h.get('title', 'doc')}] {str(h.get('content', '')).strip()[:190]}"
                        for h in hits[:2]
                    ]
                    kb_txt = "\n".join(snippets)[:450]
                    kb_block = f"\n\n=== SECOND BRAIN RECALL ===\n{kb_txt}"
            except Exception:
                kb_block = ""

        persona = (
            UNIVERSAL_OS_PERSONA
            if self.agent_mode == "universal_os"
            else JARVIS_PERSONA
        )
        chrome_pref = (
            self.config.chrome_profile_name
            or self.config.chrome_profile_directory
            or ""
        ).strip()
        chrome_dir = (self.config.chrome_profile_directory or "").strip()
        chrome_rule = (
            f"\nChrome Profile Preference: Always use Google Chrome profile '{chrome_pref}' "
            f"(--profile-directory='{chrome_dir}'). If Chrome's 'Who's using Chrome?' picker is open, "
            f"click '{chrome_pref}' — never Work or other profiles."
            if chrome_pref
            else ""
        )
        notes_block = ""
        if self._app_notes is not None:
            try:
                from openjarvis.win32_hands.app_notes_bridge import (
                    format_foreground_notes,
                )
                from openjarvis.win32_hands.desktop_agent import get_hwnd_process_exe
                from openjarvis.win32_hands.ui_resolver import resolve_window_hwnd

                hwnd, title = resolve_window_hwnd("active", self._tracker)
                exe = get_hwnd_process_exe(hwnd) if hwnd else ""
                for cand in (exe, title, fg_win):
                    formatted = format_foreground_notes(self._app_notes, cand)
                    if formatted:
                        notes_block = f"\n\n=== APP NOTES ===\n{formatted}"
                        break
            except Exception:
                notes_block = ""
        return (
            f"{persona}\n"
            f"Time: {now_local} | Default Browser: {self.config.default_browser} | DND: {self.config.runtime.dnd_enabled} | AgentMode: {self.agent_mode}{chrome_rule}\n"
            f"{fg_line}"
            f"{chrome_tab_line}"
            f"Active Timers: {timers_block}{voice_rule}\n\n"
            f"=== USER PROFILE ===\n{profile_md}\n\n"
            f"=== RECALLED MEMORIES ===\n{recalled_block}{kb_block}{notes_block}\n"
        )

    async def interrupt(self, *, cancel_approvals: bool = True) -> None:
        self._interrupted = True
        if self._active_takeover_guard is not None:
            self._active_takeover_guard.trigger_abort("Interrupted by user")
        if cancel_approvals:
            await self.gate.cancel_all()
        if self.stop_speech_fn:
            await self.stop_speech_fn()

    def _select_universal_tools(
        self, *, has_image: bool = False, user_text: str = ""
    ) -> list[ToolDef]:
        """Return compact universal tool surface for Codex-style `universal_os`."""
        out: list[ToolDef] = []
        seen: set[str] = set()
        has_mcp_win = False
        for name in _UNIVERSAL_WIN_MCP_ORDER:
            t = self.registry.get(name)
            if t is not None and t.name not in seen:
                out.append(t)
                seen.add(t.name)
                has_mcp_win = True
        for name in _UNIVERSAL_OS_CORE_NAMES:
            if name in ("list_windows", "read_window", "act_in_app") and has_mcp_win:
                # Keep native read_window/act_in_app only if Windows-MCP is unavailable
                continue
            t = self.registry.get(name)
            if t is not None and t.name not in seen:
                out.append(t)
                seen.add(t.name)
        for pattern, names in _HUD_SHORTCUT_GROUPS:
            if user_text and not pattern.search(user_text):
                continue
            for name in names:
                t = self.registry.get(name)
                if t is not None and t.name not in seen:
                    out.append(t)
                    seen.add(t.name)
            if not user_text and len(out) >= 18:
                break
        if has_image:
            if "capture_screen" in seen:
                out = [t for t in out if t.name != "capture_screen"]
        else:
            cap = self.registry.get("capture_screen")
            if cap is not None and cap.name not in seen:
                out.append(cap)
        return out

    def _core_action_fallback_tools(self) -> list[ToolDef]:
        out: list[ToolDef] = []
        for name in (
            "list_windows",
            "read_window",
            "act_in_app",
            "agent_browser",
            "chrome_tabs_and_page",
            "smart_open_web_or_youtube",
            "desktop_interact",
            "find_and_open_local",
            "open_application",
            "run_python_task",
            "knowledge_search",
        ):
            t = self.registry.get(name)
            if t is not None:
                out.append(t)
        return out

    async def handle_user_input(
        self,
        text: str,
        *,
        channel: str = "hud",
        session_id: str = "default",
        speak_reply: bool = True,
        image_bytes: bytes | None = None,
        image_mime: str = "image/png",
        attachment_context: str = "",
    ) -> str:
        turn_t0 = time.perf_counter()
        cleaned = text.strip()
        if not cleaned and not image_bytes and not attachment_context:
            return ""
        if not cleaned:
            cleaned = "Analyze this attached item."

        try:
            self._main_loop = asyncio.get_running_loop()
        except RuntimeError:
            pass

        if self.gate.has_pending:
            if _APPROVE_WORDS.match(cleaned):
                resolved = await self.gate.resolve_latest(True)
                if resolved:
                    await self.bus.emit(
                        "message", role="user", content=cleaned, channel=channel
                    )
                    return f"Confirmed {resolved.tool_name}."
            if _DENY_WORDS.match(cleaned):
                resolved = await self.gate.resolve_latest(False)
                if resolved:
                    await self.bus.emit(
                        "message", role="user", content=cleaned, channel=channel
                    )
                    return f"Cancelled {resolved.tool_name}."

        await self.interrupt(cancel_approvals=False)

        active_sid = (session_id or "default").strip() or "default"
        if (
            _CLOSE_CONVO_WORDS.match(cleaned)
            and not image_bytes
            and not attachment_context
        ):
            async with self._turn_lock:
                self._interrupted = False
            uid = self.store.add_message(
                "user", cleaned, channel=channel, session_id=active_sid
            )
            await self.bus.emit(
                "message",
                id=uid,
                role="user",
                content=cleaned,
                channel=channel,
                session_id=active_sid,
            )
            closing = "Anytime, Sir."
            rid = self.store.add_message(
                "assistant", closing, channel=channel, session_id=active_sid
            )
            close_latency_ms = max(
                0, int(round((time.perf_counter() - turn_t0) * 1000.0))
            )
            await self.bus.emit(
                "message",
                id=rid,
                role="assistant",
                content=closing,
                channel=channel,
                session_id=active_sid,
                model_used="reflex",
                latency_ms=close_latency_ms,
            )
            await self.bus.emit(
                "message_end",
                id=rid,
                role="assistant",
                channel=channel,
                session_id=active_sid,
                model_used="reflex",
                latency_ms=close_latency_ms,
            )
            if (
                speak_reply
                and self.speak_fn
                and self.config.runtime.tts_enabled
                and not self.config.runtime.dnd_enabled
            ):
                await self.speak_fn(closing)
            await self.bus.set_status(
                "idle",
                "Ready",
                dnd=self.config.runtime.dnd_enabled,
                tts=self.config.runtime.tts_enabled,
                wake_word=self.config.runtime.wake_word_enabled,
            )
            return closing

        async with self._turn_lock:
            self._interrupted = False
            self._current_channel = channel
            return await self._run_turn(
                cleaned,
                channel=channel,
                session_id=active_sid,
                speak_reply=speak_reply,
                image_bytes=image_bytes,
                image_mime=image_mime,
                attachment_context=attachment_context,
                _turn_t0=turn_t0,
            )

    async def _stream_direct_reply(
        self,
        *,
        system_prompt: str,
        conversation: list[dict[str, Any]],
        channel: str,
        session_id: str = "default",
        should_speak: bool,
        prefer_local_simple: bool = False,
    ) -> tuple[str, bool]:
        stream_id = uuid.uuid4().hex[:10]
        await self.bus.emit(
            "message_start", stream_id=stream_id, role="assistant", channel=channel
        )

        sentence_q: asyncio.Queue[str | None] = asyncio.Queue()
        tts_task: asyncio.Task[None] | None = None
        if should_speak and self.speak_stream_fn:
            await self.bus.set_status(
                "speaking",
                "Speaking...",
                dnd=self.config.runtime.dnd_enabled,
                tts=self.config.runtime.tts_enabled,
                wake_word=self.config.runtime.wake_word_enabled,
            )
            tts_task = asyncio.create_task(self.speak_stream_fn(sentence_q))

        stream_t0 = (
            self._active_turn_perf_t0
            if self._active_turn_perf_t0 is not None
            else time.perf_counter()
        )
        full_chunks: list[str] = []
        pending_buf = ""
        in_code_fence = False
        first_chunk = True
        stream_failed = False
        try:
            stream_kw: dict[str, Any] = {}
            if prefer_local_simple and _accepts_kwarg(
                self.llm.stream_text, "prefer_local_simple"
            ):
                stream_kw["prefer_local_simple"] = True
            async for delta in self.llm.stream_text(
                system_prompt=system_prompt,
                conversation=conversation,
                **stream_kw,
            ):
                if not delta or self._interrupted:
                    if self._interrupted:
                        break
                    continue
                full_chunks.append(delta)
                pending_buf += delta
                await self.bus.emit("message_delta", stream_id=stream_id, delta=delta)

                if tts_task is not None and not self._interrupted:
                    while True:
                        fence_idx = pending_buf.find("```")
                        if fence_idx != -1:
                            before = pending_buf[:fence_idx].strip()
                            if before and not in_code_fence:
                                await sentence_q.put(before)
                            in_code_fence = not in_code_fence
                            pending_buf = pending_buf[fence_idx + 3 :]
                            continue
                        if in_code_fence:
                            if len(pending_buf) > 512:
                                pending_buf = ""
                            break
                        m = _SENTENCE_SPLIT_RE.search(pending_buf)
                        min_len = 8 if first_chunk else 48
                        if not m or m.end() < min_len:
                            break
                        cut = m.end()
                        clause = pending_buf[:cut].strip()
                        pending_buf = pending_buf[cut:]
                        if clause:
                            first_chunk = False
                            await sentence_q.put(clause)
        except Exception:
            stream_failed = True
            raise
        finally:
            if tts_task is not None:
                if stream_failed or self._interrupted:
                    tts_task.cancel()
                    await asyncio.gather(tts_task, return_exceptions=True)
                else:
                    tail = pending_buf.strip()
                    if tail and not in_code_fence:
                        await sentence_q.put(tail)
                    await sentence_q.put(None)
            final_text = "".join(full_chunks).strip() or (
                "Stopped, Sir." if self._interrupted else "Done, Sir."
            )
            reply_id = self.store.add_message(
                "assistant", final_text, channel=channel, session_id=session_id
            )
            self._last_reply_id = reply_id
            await self.bus.emit(
                "message_done",
                stream_id=stream_id,
                id=reply_id,
                role="assistant",
                content=final_text,
                channel=channel,
                session_id=session_id,
                model_used=self._resolve_model_used(is_reflex=False),
                latency_ms=max(
                    0, int(round((time.perf_counter() - stream_t0) * 1000.0))
                ),
            )

        if tts_task is not None and not stream_failed and not self._interrupted:
            try:
                await tts_task
            except Exception as exc:
                logger.warning("Streaming TTS error: %s", exc)
            self._last_stream_spoke = True
            return final_text, True

        self._last_stream_spoke = False
        return final_text, True

    async def _run_turn(
        self,
        user_text: str,
        *,
        channel: str,
        session_id: str = "default",
        speak_reply: bool,
        image_bytes: bytes | None = None,
        image_mime: str = "image/png",
        attachment_context: str = "",
        _turn_t0: float | None = None,
    ) -> str:
        turn_started_at = time.time()
        turn_perf_t0 = _turn_t0 if _turn_t0 is not None else time.perf_counter()
        self._active_turn_perf_t0 = turn_perf_t0
        self._last_reply_id = None
        msg_id = self.store.add_message(
            "user", user_text, channel=channel, session_id=session_id
        )
        await self.bus.emit(
            "message",
            id=msg_id,
            role="user",
            content=user_text,
            channel=channel,
            session_id=session_id,
        )
        learned_facts = extract_facts_heuristic(user_text, self.store)
        if learned_facts and hasattr(self.store, "record_kg_fact"):
            for fact in learned_facts:
                self.store.record_kg_fact("user", "stated", fact[:120], category="fact")

        if self._core_bus is not None:
            try:
                self._core_bus.publish(
                    EventType.AGENT_TURN_START,
                    {
                        "agent_id": self.agent_mode,
                        "input": user_text[:200],
                        "channel": channel,
                    },
                )
            except Exception:
                pass

        await self.bus.set_status(
            "thinking",
            "Processing request...",
            dnd=self.config.runtime.dnd_enabled,
            tts=self.config.runtime.tts_enabled,
            wake_word=self.config.runtime.wake_word_enabled,
        )

        should_speak = (
            speak_reply
            and (self.speak_fn is not None or self.speak_stream_fn is not None)
            and self.config.runtime.tts_enabled
            and not self.config.runtime.dnd_enabled
        )

        reflex_reply: str | None = None
        if self._enable_reflex and image_bytes is None and not attachment_context:
            try:
                reflex_reply = await self.reflex.try_execute(user_text)
            except Exception as exc:
                logger.debug("Reflex skipped: %s", exc)

        already_emitted = False
        already_spoken = False
        used_tool_names: list[str] = []
        trace_steps: list[Any] = []

        if reflex_reply is not None:
            final_text = reflex_reply
            if getattr(self.reflex, "last_tool_name", None):
                self._last_turn_tools = [self.reflex.last_tool_name]  # type: ignore[list-item]
            self._record_tokens_saved(450, "reflex")
        else:
            specialist = (
                await self._run_specialized_openjarvis_agent(user_text)
                if self.agent_mode != "jarvis_desktop" and not image_bytes
                else None
            )
            if specialist is not None:
                final_text = specialist
            else:
                if (
                    self._enable_reflex
                    and image_bytes is None
                    and _AUTO_VISION_RE.search(user_text)
                ):
                    vision_tool = self.registry.get("capture_screen")
                    if vision_tool:
                        try:
                            snap = await asyncio.to_thread(
                                vision_tool.handler, "full_screen"
                            )
                            if snap.image_bytes:
                                image_bytes = snap.image_bytes
                                image_mime = snap.image_mime
                                await self.bus.emit(
                                    "tool_call",
                                    name="capture_screen",
                                    args={"mode": "full_screen"},
                                    tier="auto_read",
                                    status="done",
                                    result_preview="Auto-captured active screen context",
                                )
                        except Exception:
                            pass

                recent = self.store.get_recent_messages(limit=6, session_id=session_id)
                prior = [m for m in recent if m["id"] != msg_id]
                conversation: list[dict[str, Any]] = []
                for m in prior:
                    if m["role"] not in ("user", "assistant"):
                        continue
                    txt = str(m["content"])
                    if m["role"] == "assistant" and txt.startswith(
                        "I ran into an issue while processing that request:"
                    ):
                        if conversation and conversation[-1]["role"] == "user":
                            conversation.pop()
                        continue
                    if m["role"] == "assistant" and len(txt) > 450:
                        txt = txt[:450] + "..."
                    conversation.append({"role": m["role"], "content": txt})
                recent_ctx = "\n".join(str(m["content"]) for m in conversation[-3:])
                effective_prompt = (
                    f"{user_text}\n\n=== ATTACHED CONTENT ===\n{attachment_context}"
                    if attachment_context
                    else user_text
                )
                user_turn: dict[str, Any] = {
                    "role": "user",
                    "content": effective_prompt,
                }
                if image_bytes:
                    user_turn["image_bytes"] = image_bytes
                    user_turn["image_mime"] = image_mime
                conversation.append(user_turn)

                has_action_intent = bool(_ACTION_INTENT_RE.search(user_text))
                if self.agent_mode == "universal_os":
                    needs_tools = bool(
                        has_action_intent
                        or _LAPTOP_NOUN_RE.search(user_text)
                        or image_bytes
                    )
                    tools = (
                        self._select_universal_tools(
                            has_image=bool(image_bytes), user_text=user_text
                        )
                        if needs_tools
                        else []
                    )
                else:
                    tools = select_relevant_tools(
                        user_text,
                        self.registry,
                        recent_context=recent_ctx,
                        max_tools=10,
                        prior_tools=self._last_turn_tools,
                    )
                if image_bytes:
                    tools = [t for t in tools if t.name != "capture_screen"]

                if not tools and has_action_intent:
                    tools = (
                        self._select_universal_tools(
                            has_image=bool(image_bytes), user_text=user_text
                        )
                        if self.agent_mode == "universal_os"
                        else self._core_action_fallback_tools()
                    )

                lean_prompt = not tools
                system_prompt = self._build_system_prompt(
                    user_text, channel=channel, lean=lean_prompt
                )
                if lean_prompt:
                    self._record_tokens_saved(550, "token_diet")

                eco_prefer_local = (
                    bool(getattr(self.config.runtime, "eco_unlimited_mode", False))
                    and not tools
                    and not has_action_intent
                    and not image_bytes
                )

                final_text = ""
                anti_hallucination_retried = False
                failed_call_counts: dict[str, int] = {}
                turn_outcome = "success"

                try:
                    if not tools and self._enable_reflex and not has_action_intent:
                        self._last_stream_spoke = False
                        trimmed_conv = _trim_history_to_char_budget(
                            conversation, max_chars=9000
                        )
                        final_text, already_emitted = await self._stream_direct_reply(
                            system_prompt=system_prompt,
                            conversation=trimmed_conv,
                            channel=channel,
                            session_id=session_id,
                            should_speak=should_speak,
                            prefer_local_simple=eco_prefer_local,
                        )
                        already_spoken = self._last_stream_spoke
                    else:
                        max_steps = 25 if self.agent_mode == "universal_os" else 18
                        for _step in range(max_steps):
                            if self._interrupted:
                                final_text = "Stopped, Sir."
                                break
                            trimmed_conv = _trim_history_to_char_budget(
                                conversation, max_chars=9000
                            )
                            complete_kw: dict[str, Any] = {}
                            if (
                                eco_prefer_local
                                and not used_tool_names
                                and _accepts_kwarg(
                                    self.llm.complete, "prefer_local_simple"
                                )
                            ):
                                complete_kw["prefer_local_simple"] = True
                            resp = await self.llm.complete(
                                system_prompt=system_prompt,
                                conversation=trimmed_conv,
                                tools=tools,
                                **complete_kw,
                            )

                            if not resp.tool_calls:
                                candidate = resp.text or "Done, Sir."
                                if not anti_hallucination_retried and (
                                    (
                                        not used_tool_names
                                        and _FAKE_ACTION_CLAIM_RE.search(candidate)
                                    )
                                    or (
                                        bool(used_tool_names)
                                        and _IN_PROGRESS_CLAIM_RE.search(candidate)
                                    )
                                ):
                                    anti_hallucination_retried = True
                                    tools = tools or (
                                        self._select_universal_tools(
                                            has_image=bool(image_bytes),
                                            user_text=user_text,
                                        )
                                        if self.agent_mode == "universal_os"
                                        else self._core_action_fallback_tools()
                                    )
                                    conversation.append(
                                        {"role": "assistant", "content": candidate}
                                    )
                                    conversation.append(
                                        {
                                            "role": "user",
                                            "content": (
                                                "[SYSTEM CHECK: No tool ran for that claimed step. Do NOT pretend an action ran—invoke the appropriate tool cleanly now.]"
                                            ),
                                        }
                                    )
                                    continue
                                final_text = candidate
                                break

                            conversation.append(
                                {
                                    "role": "assistant_tool_calls",
                                    "calls": [
                                        {
                                            "call_id": tc.call_id,
                                            "name": tc.name,
                                            "args": tc.args,
                                        }
                                        for tc in resp.tool_calls
                                    ],
                                }
                            )

                            tool_results_batch: list[dict[str, Any]] = []
                            repeat_fail_hint = ""
                            for tc in resp.tool_calls:
                                used_tool_names.append(tc.name)
                                tool_def = self.registry.get(tc.name)
                                if not tool_def:
                                    tool_results_batch.append(
                                        {
                                            "call_id": tc.call_id,
                                            "name": tc.name,
                                            "output": {
                                                "ok": False,
                                                "error": f"Unknown tool: {tc.name}",
                                            },
                                        }
                                    )
                                    continue

                                if (
                                    self._before_tool_call is not None
                                    and not self._before_tool_call(tc.name, tc.args)
                                ):
                                    tool_results_batch.append(
                                        {
                                            "call_id": tc.call_id,
                                            "name": tc.name,
                                            "output": {
                                                "ok": False,
                                                "error": "Denied by governance hook",
                                            },
                                        }
                                    )
                                    continue

                                step_t0 = time.perf_counter()
                                if _is_takeover_tool(tc.name, tc.args):
                                    use_hooks = not bool(
                                        os.environ.get("PYTEST_CURRENT_TEST")
                                    ) and (
                                        getattr(tool_def, "tier", None)
                                        != PermissionTier.CONFIRM
                                    )
                                    with ScopedFreefallGuard(
                                        enable_hooks=use_hooks,
                                        bus=self.bus,
                                        action=tc.name,
                                        target=_extract_takeover_target(tc.args),
                                        on_takeover=lambda _r: setattr(
                                            self, "_interrupted", True
                                        ),
                                        on_kill=lambda _r: setattr(
                                            self, "_interrupted", True
                                        ),
                                    ) as takeover_guard:
                                        self._active_takeover_guard = takeover_guard
                                        try:
                                            res = await self.gate.execute(
                                                tool_def, tc.args
                                            )
                                        finally:
                                            self._active_takeover_guard = None
                                    await takeover_guard.aflush()
                                else:
                                    res = await self.gate.execute(tool_def, tc.args)
                                step_dur = round(time.perf_counter() - step_t0, 4)
                                await self.bus.set_status(
                                    "thinking",
                                    f"Verifying {tc.name}...",
                                    dnd=self.config.runtime.dnd_enabled,
                                    tts=self.config.runtime.tts_enabled,
                                    wake_word=self.config.runtime.wake_word_enabled,
                                )

                                out_payload = (
                                    res.output
                                    if isinstance(res.output, dict)
                                    else {"result": res.to_text()}
                                )
                                if self._trace_store is not None:
                                    try:
                                        from openjarvis.core.types import (
                                            StepType,
                                            TraceStep,
                                        )

                                        is_ok = bool(res.approved) and not (
                                            isinstance(out_payload, dict)
                                            and out_payload.get("ok") is False
                                        )
                                        trace_steps.append(
                                            TraceStep(
                                                step_type=StepType.TOOL_CALL,
                                                timestamp=time.time(),
                                                duration_seconds=step_dur,
                                                input=dict(tc.args or {}),
                                                output={
                                                    "ok": is_ok,
                                                    "preview": json.dumps(
                                                        out_payload,
                                                        ensure_ascii=False,
                                                        default=str,
                                                    )[:600],
                                                },
                                                metadata={
                                                    "tool": tc.name,
                                                    "ok": is_ok,
                                                    "approved": bool(res.approved),
                                                },
                                            )
                                        )
                                    except Exception:
                                        pass
                                if isinstance(out_payload, dict) and (
                                    out_payload.get("ok") is False
                                    or out_payload.get("error")
                                ):
                                    sig = f"{tc.name}:{json.dumps(tc.args, sort_keys=True, default=str)}"
                                    failed_call_counts[sig] = (
                                        failed_call_counts.get(sig, 0) + 1
                                    )
                                    if failed_call_counts[sig] >= 2:
                                        repeat_fail_hint = (
                                            f"[SYSTEM HINT: Tool '{tc.name}' failed twice with identical arguments "
                                            f"({out_payload.get('error', 'failed')}). Inspect with `read_window` / "
                                            "`inspect_screen_set_of_marks` / `capture_screen` "
                                            "or switch strategy/coordinates instead of repeating that exact call.]"
                                        )
                                if res.approved and isinstance(out_payload, dict):
                                    await self._emit_rich_cards_for_tool(
                                        tc.name, out_payload
                                    )
                                compact_out = (
                                    _compact_tool_payload(out_payload, max_chars=2800)
                                    if isinstance(out_payload, dict)
                                    else out_payload
                                )
                                tool_results_batch.append(
                                    {
                                        "call_id": tc.call_id,
                                        "name": tc.name,
                                        "output": compact_out,
                                        "image_bytes": res.image_bytes,
                                        "image_mime": res.image_mime,
                                    }
                                )

                            conversation.append(
                                {"role": "tool_results", "results": tool_results_batch}
                            )
                            if repeat_fail_hint:
                                conversation.append(
                                    {"role": "user", "content": repeat_fail_hint}
                                )
                        else:
                            final_text = f"I completed the {max_steps}-step autonomous limit for this task, Sir. Let me know if you'd like me to continue."

                except Exception as exc:
                    logger.exception("Orchestrator turn failed")
                    turn_outcome = "error"
                    final_text = (
                        f"I ran into an issue while processing that request: {exc}"
                    )

        if self._interrupted and turn_outcome == "success":
            turn_outcome = "interrupted"

        if used_tool_names:
            self._last_turn_tools = list(dict.fromkeys(used_tool_names))[:6]
            record_episodic_takeaway(user_text, used_tool_names, self.store)

        if self._trace_store is not None:
            try:
                from openjarvis.core.types import Trace

                active_model = (
                    getattr(self.llm, "last_model_used", "") or self.config.groq_model
                )
                trace = Trace(
                    query=user_text,
                    agent=self.agent_mode,
                    model=active_model,
                    engine=self.llm.active_provider_name(),
                    steps=trace_steps,
                    result=final_text,
                    outcome=turn_outcome,
                    started_at=turn_started_at,
                    ended_at=time.time(),
                    total_latency_seconds=round(
                        max(0.0, time.time() - turn_started_at), 4
                    ),
                    metadata={
                        "channel": channel,
                        "session_id": session_id,
                        "tools": used_tool_names,
                    },
                )
                self._trace_store.save(trace)
                if self._core_bus is not None:
                    self._core_bus.publish(EventType.TRACE_COMPLETE, {"trace": trace})
            except Exception:
                pass

        if self._core_bus is not None:
            try:
                self._core_bus.publish(
                    EventType.AGENT_TURN_END,
                    {
                        "agent_id": self.agent_mode,
                        "tools": used_tool_names,
                        "chars": len(final_text),
                    },
                )
            except Exception:
                pass

        model_used = self._resolve_model_used(is_reflex=(reflex_reply is not None))
        latency_ms = max(0, int(round((time.perf_counter() - turn_perf_t0) * 1000.0)))
        self._active_turn_perf_t0 = None

        if not already_emitted:
            reply_id = self.store.add_message(
                "assistant", final_text, channel=channel, session_id=session_id
            )
            await self.bus.emit(
                "message",
                id=reply_id,
                role="assistant",
                content=final_text,
                channel=channel,
                session_id=session_id,
                model_used=model_used,
                latency_ms=latency_ms,
            )
        else:
            reply_id = self._last_reply_id

        await self.bus.emit(
            "message_end",
            id=reply_id,
            role="assistant",
            channel=channel,
            session_id=session_id,
            model_used=model_used,
            latency_ms=latency_ms,
        )

        if (
            not already_spoken
            and should_speak
            and self.speak_fn
            and not self._interrupted
        ):
            await self.bus.set_status(
                "speaking",
                "Speaking...",
                dnd=self.config.runtime.dnd_enabled,
                tts=self.config.runtime.tts_enabled,
                wake_word=self.config.runtime.wake_word_enabled,
            )
            try:
                await self.speak_fn(final_text)
            except Exception as exc:
                logger.warning("TTS playback error: %s", exc)

        await self.bus.set_status(
            "idle",
            "Ready",
            dnd=self.config.runtime.dnd_enabled,
            tts=self.config.runtime.tts_enabled,
            wake_word=self.config.runtime.wake_word_enabled,
        )

        if (
            channel == "voice"
            and should_speak
            and not self._interrupted
            and self.on_voice_turn_done is not None
        ):
            skip_duck = bool(set(used_tool_names) & _MEDIA_VOICE_TOOLS)
            try:
                self.on_voice_turn_done(skip_duck=skip_duck)
            except TypeError:
                self.on_voice_turn_done()

        return final_text

    async def announce_proactive(
        self,
        *,
        category: str,
        title: str,
        message: str,
        timer_id: int | None = None,
    ) -> None:
        spoken = bool(
            self.speak_fn
            and self.config.runtime.tts_enabled
            and not self.config.runtime.dnd_enabled
        )
        self.store.add_message("assistant", f"[{title}] {message}", channel="scheduler")
        await self.bus.emit(
            "proactive_alert",
            category=category,
            title=title,
            message=message,
            spoken=spoken,
            timer_id=timer_id,
        )
        await self.bus.emit(
            "message",
            role="assistant",
            content=f"**{title}** — {message}",
            channel="scheduler",
        )
        if category in (
            "timer",
            "reminder",
            "inbox_monitor",
            "coding_agent",
            "battery",
        ):
            clean_title = self._guard.scrub_outbound_text(title)
            clean_msg = self._guard.scrub_outbound_text(message)
            if (getattr(self.config, "ntfy_topic_url", "") or "").strip():
                try:
                    from openjarvis.win32_hands.ntfy_alerts import send_ntfy_alert_sync

                    ntfy_task = asyncio.create_task(
                        asyncio.to_thread(
                            send_ntfy_alert_sync,
                            self.config,
                            title=clean_title,
                            message=clean_msg,
                            priority="high"
                            if category in ("timer", "battery")
                            else "default",
                            tags="bell",
                        )
                    )
                    ntfy_task.add_done_callback(
                        lambda t: t.exception() if not t.cancelled() else None
                    )
                except Exception:
                    pass
            if self.phone_notify_fn is not None:
                try:
                    tg_task = asyncio.create_task(
                        self.phone_notify_fn(clean_title, clean_msg)
                    )
                    tg_task.add_done_callback(
                        lambda t: t.exception() if not t.cancelled() else None
                    )
                except Exception:
                    pass
        if spoken and self.speak_fn:
            await self.bus.set_status(
                "speaking",
                title,
                dnd=self.config.runtime.dnd_enabled,
                tts=self.config.runtime.tts_enabled,
                wake_word=self.config.runtime.wake_word_enabled,
            )
            try:
                await self.speak_fn(message)
            except Exception as exc:
                logger.warning("Proactive TTS error: %s", exc)
            await self.bus.set_status(
                "idle",
                "Ready",
                dnd=self.config.runtime.dnd_enabled,
                tts=self.config.runtime.tts_enabled,
                wake_word=self.config.runtime.wake_word_enabled,
            )


JarvisOrchestrator = GuardedDesktopOrchestrator

__all__ = [
    "GuardedDesktopOrchestrator",
    "JARVIS_PERSONA",
    "JarvisOrchestrator",
    "LEAN_CONVERSATIONAL_PERSONA",
]
