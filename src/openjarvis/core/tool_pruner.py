"""Unified Intent Tool Pruner — 1:1 coverage across all 90 v8 Windows tools + all ~56 OpenJarvis native tools + Custom & SKILL.md skills."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

_STOPWORDS = frozenset(
    {
        "and",
        "or",
        "in",
        "on",
        "of",
        "to",
        "my",
        "the",
        "for",
        "a",
        "an",
        "is",
        "it",
        "with",
        "from",
        "this",
        "that",
        "can",
        "get",
        "use",
        "be",
        "at",
        "by",
        "as",
        "me",
        "please",
        "what",
        "how",
        "are",
        "you",
    }
)

_BUCKETS: list[tuple[re.Pattern[str], tuple[str, ...]]] = [
    # 1) Direct Web / YouTube / Chrome Tab / Music Launching
    (
        re.compile(
            r"\b(?:play|put\s+on|youtube|yt|video|song|music|listen|watch\s+video|playlist|chrome|google|gemini|chatgpt|brave|edge|browser|tab|tabs|switch\s+to|go\s+to|close\s+tab|website|site|url|link|spotify|github|whatsapp|transcript|flashcard|summarize\s+(?:the\s+)?(?:video|youtube))\b|https?://|\.(?:com|org|io|dev|net|in|ai)\b",
            re.I,
        ),
        (
            "smart_open_web_or_youtube",
            "chrome_tabs_and_page",
            "summarize_youtube_video",
            "find_and_open_local",
            "open_application",
            "agent_browser",
            "browser_navigate",
            "browser_extract",
        ),
    ),
    # 1b) Direct App / Local Item Launching (avoids pulling YouTube/browser schemas on generic 'open')
    (
        re.compile(r"\b(?:open|launch|start)\b", re.I),
        ("open_application", "find_and_open_local"),
    ),
    # 2) Physical App Operator, Typing, Pasting, Clicking & Desktop UI Controls
    (
        re.compile(
            r"\b(?:type|typing|typed|write|move\s+to|go\s+to|enter|paste|press|shortcut|hotkey|click|button|menu|ui\s+control|accessibility|fill|submit|form|checkout|choose|dropdown|scroll|list\s+windows|read\s+(?:the\s+)?(?:app|window|page)|what(?:'s|\s+is)\s+(?:open|in\s+|on\s+)|inspect\s+(?:the\s+)?(?:page|tab|window|controls)|notepad|word|whatsapp|discord|spotify|calculator|settings|paint|canva|poster|design|otp|verification|portal|login|sign\s+in)\b",
            re.I,
        ),
        (
            "act_in_app",
            "read_window",
            "list_windows",
            "open_application",
            "chrome_tabs_and_page",
            "chrome_confirm_click",
            "windows_ui_automation",
            "windows_ui_confirm_click",
            "desktop_interact",
        ),
    ),
    # 2b) Set-of-Marks Visual Grounding, Screen Ink, Screenshots & Offline OCR
    (
        re.compile(
            r"\b(?:screen|screenshot|ocr|extract\s+text|looking\s+at|see\s+on|active\s+window|set\s+of\s+marks|mark\s+\d+|numbered\s+ui|point\s+at|point\s+to|circle|ring\s+the|highlight\s+on|draw\s+on|show\s+me\s+where|annotate|clear\s+annotations?|export\s+button|inspect\s+(?:screen|marks))\b",
            re.I,
        ),
        (
            "capture_screen",
            "offline_screen_ocr",
            "inspect_screen_set_of_marks",
            "invoke_marked_element",
            "point_or_draw_on_screen",
            "clear_screen_annotations",
        ),
    ),
    # 2c) Playwright Headless Browser Automation & Forms
    (
        re.compile(
            r"\b(?:browser|webpage|axtree|headless|playwright|web\s+form|submit\s+form|checkout|fill\s+(?:the\s+)?form|dropdown|login\s+page|sign\s+in|inspect\s+(?:the\s+)?page|scrape\s+page|browser\s+screenshot)\b",
            re.I,
        ),
        (
            "browser_inspect_page",
            "browser_navigate_url",
            "browser_interact",
            "browser_submit_form",
            "agent_browser",
            "browser_use_task",
            "open_url",
            "browser_navigate",
            "browser_click",
            "browser_type",
            "browser_screenshot",
            "browser_extract",
            "browser_axtree",
        ),
    ),
    # 2d) Voice Dictation Dictionary, Snippets, Styles, App Notes & Universal Undo
    (
        re.compile(
            r"\b(?:dictionary|vocab|spelling|snippet|snippets|writing\s+style|writing\s+context|app\s+note|standing\s+note|per[- ]app\s+note|undo|revert)\b",
            re.I,
        ),
        (
            "manage_voice_dictionary",
            "manage_writing_contexts",
            "manage_voice_snippets",
            "manage_app_notes",
            "undo_last_action",
        ),
    ),
    # 3) Open-Ended Python Synthesis, Data/PDF/Image Tasks, REPL & Skill Forge
    (
        re.compile(
            r"\b(?:run\s+python|python\s+script|execute\s+(?:python|script|code)|merge|split|convert|compress|extract|scrape|csv|excel|xlsx|chart|plot|calculate|calculator|math|repl|evaluate|expression|largest|duplicate|organize|batch|automate|create\s+(?:a\s+)?(?:file|script|markdown|note|sheet|html|patch)|apply\s+patch|file\s+(?:read|write)|generate\s+(?:a\s+)?(?:file|image)|skill|skills|skill\.md|forge|teach\s+yourself)\b",
            re.I,
        ),
        (
            "run_python_task",
            "forge_custom_skill",
            "list_custom_skills",
            "skill_manage",
            "find_and_open_local",
            "read_local_document",
            "calculator",
            "repl",
            "code_interpreter",
            "code_interpreter_docker",
            "file_read",
            "file_write",
            "apply_patch",
            "image_generate",
            "think",
        ),
    ),
    # 4) Background Watchers ("tell me when...")
    (
        re.compile(
            r"\b(?:watch|watcher|watchers|monitor|alert\s+me\s+when|tell\s+me\s+when|notify\s+me\s+when)\b",
            re.I,
        ),
        (
            "create_watcher",
            "list_watchers",
            "cancel_watcher",
        ),
    ),
    # 5) Live Web Lookup, Weather, HTTP, FX/Stocks & Parallel Research
    (
        re.compile(
            r"\b(?:weather|forecast|temperature|rain|humidity|news|latest|current|stock\s+price|fx|forex|currency|macro|score|web\s+search|search\s+(?:the\s+web|online|google|for)|look\s+up|find\s+online|research|deep\s+research|article|http|api|fetch\s+url|llm\s+call)\b|read\s+https?://",
            re.I,
        ),
        (
            "deep_web_research",
            "web_search",
            "read_webpage",
            "get_weather",
            "smart_open_web_or_youtube",
            "http_request",
            "fx_macro_data",
            "llm",
        ),
    ),
    # 6) Local Files, PDFs, Databases & Study Notes
    (
        re.compile(
            r"\b(?:file|files|folder|directory|pdf|docx|doc|markdown|resume|cv|lecture|report|chapter|slide|downloads?|documents?|desktop|locate|move(?!\s+to\b)|copy|rename|delete|recycle|sqlite|db\s+query|sql\s+query)\b|\.[a-z0-9]{2,5}\b",
            re.I,
        ),
        (
            "find_and_open_local",
            "read_local_document",
            "search_local_files",
            "manage_file",
            "run_python_task",
            "pdf_extract",
            "file_read",
            "file_write",
            "db_query",
        ),
    ),
    # 7) PC Hardware, Volume, Brightness, Power, Window & Shell / Docker
    (
        re.compile(
            r"\b(?:volume|sound|audio|mute|unmute|pause|resume|track|brightness|display|lock|sleep|shutdown|shut\s+down|restart|reboot|battery|cpu|ram|memory\s+usage|disk|health|status|clipboard|copied|window|minimize|maximize|focus|powershell|shell|bash|cmd|terminal|docker|transcribe|speak\s+text|tts)\b",
            re.I,
        ),
        (
            "get_system_status",
            "control_volume_and_media",
            "set_screen_brightness",
            "lock_pc",
            "system_power_action",
            "manage_window",
            "desktop_interact",
            "clipboard_tool",
            "search_clipboard_vault",
            "restore_clipboard_item",
            "run_powershell",
            "shell_exec",
            "docker_shell_exec",
            "audio_transcribe",
            "text_to_speech",
        ),
    ),
    # 8) Git & Codebase Inspection / Patching
    (
        re.compile(
            r"\b(?:git|commit|diff|staged|branch|repo|repository|codebase|grep|symbol|vscode|vs\s*code|editor|workspace|patch)\b",
            re.I,
        ),
        (
            "git_repo_inspect",
            "search_codebase",
            "open_project_in_editor",
            "find_and_open_local",
            "read_local_document",
            "git_status",
            "git_diff",
            "git_log",
            "git_commit",
            "apply_patch",
        ),
    ),
    # 9a) Notes, To-Dos & Timers / Reminders
    (
        re.compile(
            r"\b(?:note|notes|todo|to-do|todos|task|tasks|remind|reminder|timer|timers|alarm|countdown)\b",
            re.I,
        ),
        (
            "save_note",
            "search_notes",
            "manage_todos",
            "set_timer_or_reminder",
            "list_timers",
            "cancel_timer",
        ),
    ),
    # 9b) Routines & Recurring Scheduled Automations
    (
        re.compile(
            r"\b(?:routine|routines|schedule(?:d)?\s+automation|every\s+day|every\s+weekday|daily\s+at|(?:study|focus|work)\s+mode)\b",
            re.I,
        ),
        (
            "save_routine",
            "list_routines",
            "delete_routine",
            "run_routine",
            "schedule_recurring_automation",
            "list_scheduled_automations",
            "delete_scheduled_automation",
        ),
    ),
    # 9b2) Native Cron / Interval / One-Time Task Scheduler
    (
        re.compile(
            r"\b(?:cron|interval|scheduled\s+tasks?|schedule\s+(?:a\s+|an\s+|my\s+)?(?:task|prompt|job|reminder)|(?:pause|resume)\s+(?:a\s+|the\s+|my\s+)?(?:scheduled\s+)?task|recurring\s+task|one[- ]time\s+task|every\s+(?:\d+\s+(?:seconds?|minutes?|hours?|days?)|minute|hour))\b",
            re.I,
        ),
        (
            "schedule_task",
            "list_scheduled_tasks",
            "pause_scheduled_task",
            "resume_scheduled_task",
        ),
    ),
    # 9c) Calendar, Gmail & External Messaging Channels
    (
        re.compile(
            r"\b(?:calendar|meeting|meetings|schedule|event|events|email|emails|gmail|inbox|unread|slack|discord)\b|(?<!news\s)(?<!tv\s)(?<!youtube\s)\bchannels?\b",
            re.I,
        ),
        (
            "list_calendar_events",
            "create_calendar_event",
            "calendar_upcoming",
            "calendar_search",
            "read_recent_emails",
            "send_email",
            "channel_list",
            "channel_send",
            "channel_status",
        ),
    ),
    # 10a) Long-Term Memory & User Profile
    (
        re.compile(
            r"\b(?:remember|forget|recall|my\s+name|prefer|preference|profile|memory\s+(?:store|retrieve|search|manage|index))\b",
            re.I,
        ),
        (
            "remember_fact",
            "recall_memories",
            "forget_memory",
            "user_profile_manage",
            "memory_store",
            "memory_retrieve",
            "memory_search",
            "memory_manage",
            "memory_index",
        ),
    ),
    # 10b) Activity Recall & Workspace Snapshots
    (
        re.compile(
            r"\b(?:earlier\s+today|hours?\s+ago|viewing|activity\s+recall|snapshot|save\s+(?:my\s+)?(?:desk|workspace)|restore\s+(?:my\s+)?(?:desk|workspace)|workspace\s+snapshots?)\b",
            re.I,
        ),
        (
            "search_activity_recall",
            "save_workspace_snapshot",
            "restore_workspace_snapshot",
            "list_workspace_snapshots",
        ),
    ),
    # 10c) Second Brain, Knowledge FTS5/SQL, Chunk Scan & Digest
    (
        re.compile(
            r"\b(?:second\s+brain|knowledge|index\s+(?:my\s+)?(?:folder|pdf|notes|files)|cite|digest|sql|select\s+|scan\s+chunks|chunks?|retrieve)\b",
            re.I,
        ),
        (
            "index_second_brain",
            "query_second_brain",
            "knowledge_search",
            "knowledge_sql",
            "scan_chunks",
            "digest_collect",
            "retrieval",
        ),
    ),
    # 10d) Knowledge Graph Entities & Relations
    (
        re.compile(
            r"\b(?:entity|entities|relation|relations|knowledge\s+graph|graph\s+query|neighbor|neighbors)\b",
            re.I,
        ),
        (
            "kg_add_entity",
            "kg_add_relation",
            "kg_query",
            "kg_neighbors",
        ),
    ),
    # 10e) Parallel Swarm, Chained Workflows & Coding Agent Dispatch
    (
        re.compile(
            r"\b(?:parallel|sub-?agents?|swarm|chained\s+workflow|workflow|coding\s+task|audit\s+project|compare\s+.*\s+and\s+)\b",
            re.I,
        ),
        (
            "run_parallel_subagents",
            "run_chained_workflow",
            "dispatch_coding_task",
        ),
    ),
    # 10f) PowerToys OS Pack, Window Tiling, Dev Ports, Theme/Wi-Fi & Now Playing
    (
        re.compile(
            r"\b(?:caffeine|keep\s+awake|stay\s+awake|prevent\s+sleep|snap\s+(?:left|right|window)|side\s+by\s+side|tile\s+window|move.*other\s+screen|virtual\s+desktop|port\s+\d+|kill\s+port|dark\s+mode|light\s+mode|wifi|wi-fi|local\s+ip|now\s+playing|what\s+song)\b",
            re.I,
        ),
        (
            "toggle_keep_awake",
            "arrange_windows_and_desktops",
            "inspect_dev_port",
            "kill_dev_port",
            "windows_theme_and_network",
            "get_now_playing_media",
        ),
    ),
    # 10g) Meeting Scribe, Inbox Monitors, Obsidian Daily & MCP Bridges
    (
        re.compile(
            r"\b(?:scribe|live\s+notes|zoom|teams|google\s+meet|mcp|inbox\s+monitor|emails?\s+me|obsidian|daily\s+summary|wpm|voice\s+insights)\b",
            re.I,
        ),
        (
            "meeting_lecture_scribe",
            "manage_mcp_servers",
            "manage_inbox_monitors",
            "configure_obsidian_and_daily_summary",
        ),
    ),
    # 10h) Permission Checks & Approval Queue Governance
    (
        re.compile(
            r"\b(?:approval|approvals|pending\s+actions?|permission|permissions|check\s+permission|queue\s+action)\b",
            re.I,
        ),
        (
            "check_permission",
            "queue_action",
            "get_pending_actions",
            "record_decision",
            "execute_pending_actions",
        ),
    ),
    # 10i) Tool Discovery Meta-Search
    (
        re.compile(
            r"\b(?:search\s+tools?|find\s+tools?|list\s+tools?|what\s+tools?|available\s+tools?|capabilities)\b",
            re.I,
        ),
        ("search_tools",),
    ),
    # 10j) Phone Push Alerts (ntfy)
    (
        re.compile(
            r"\b(?:phone\s+alert|notify\s+(?:my\s+)?phone|ntfy|push\s+notification|ping\s+my\s+phone|send\s+(?:an?\s+)?alert\s+to\s+(?:my\s+)?phone)\b",
            re.I,
        ),
        ("send_phone_alert",),
    ),
]

_FOLLOWUP_CUE_RE = re.compile(
    r"\b(?:not\s+yet|still\s+not|try\s+again|again|second\s+one|first\s+one|third\s+one|that\s+one|it\s+didn't|not\s+working|do\s+it|you\s+do|do\s+the|do\s+this|continue|finish|complete|proceed|nextthings?|next\s+things?|paste\s+it|fill\s+it)\b",
    re.I,
)


def select_relevant_tools(
    query: str,
    registry: Any,
    recent_context: str = "",
    *,
    max_tools: int = 18,
    prior_tools: Sequence[str] | None = None,
) -> list[Any]:
    """Return only relevant tools from `ToolRegistry` (cutting ~85% schema tokens while keeping follow-ups)."""
    all_registered = (
        registry.all_tools() if hasattr(registry, "all_tools") else list(registry or [])
    )
    if len(all_registered) <= 10:
        return all_registered

    q = (query or "").strip()
    if not q:
        return []

    by_name = {t.name: t for t in all_registered}
    is_followup = bool(_FOLLOWUP_CUE_RE.search(q))
    asked_question = bool(recent_context and recent_context.rstrip().endswith("?"))
    has_direct_bucket = any(pattern.search(q) for pattern, _ in _BUCKETS)
    use_context = bool(
        recent_context
        and (
            is_followup
            or asked_question
            or (not has_direct_bucket and len(q) <= 36 and not q.endswith("?"))
        )
    )
    scan_text = f"{q}\n{recent_context}" if use_context else q

    chosen: dict[str, Any] = {}
    bucket_hits: dict[str, int] = {}

    for pattern, tool_names in _BUCKETS:
        if pattern.search(scan_text):
            for name in tool_names:
                tool = (
                    registry.get(name)
                    if hasattr(registry, "get")
                    else by_name.get(name)
                )
                if tool is not None:
                    chosen[name] = tool
                    bucket_hits[name] = bucket_hits.get(name, 0) + 1

    prior_set: set[str] = set()
    if prior_tools and (is_followup or asked_question):
        for pname in prior_tools:
            ptool = (
                registry.get(pname) if hasattr(registry, "get") else by_name.get(pname)
            )
            if ptool is not None:
                prior_set.add(pname)
                chosen[pname] = ptool

    scan_words = {
        w
        for w in re.findall(r"[a-z0-9]+", scan_text.lower())
        if len(w) >= 3 and w not in _STOPWORDS
    }
    for tool in all_registered:
        desc = getattr(tool, "description", "")
        if desc.startswith(("[Custom Skill]", "[MCP:", "[Skill.md]")):
            name_toks = {
                w
                for w in re.findall(r"[a-z0-9]{3,}", tool.name.lower())
                if w not in _STOPWORDS
            }
            desc_toks = {
                w
                for w in re.findall(r"[a-z0-9]{3,}", desc.lower())
                if w not in _STOPWORDS
            }
            if (name_toks and (name_toks & scan_words)) or len(
                desc_toks & scan_words
            ) >= 2:
                chosen[tool.name] = tool
                bucket_hits[tool.name] = bucket_hits.get(tool.name, 0) + 1

    if not chosen and is_followup:
        for core_name in (
            "list_windows",
            "read_window",
            "act_in_app",
            "chrome_tabs_and_page",
            "agent_browser",
            "desktop_interact",
            "smart_open_web_or_youtube",
            "find_and_open_local",
            "run_python_task",
            "knowledge_search",
        ):
            t = by_name.get(core_name)
            if t is not None:
                chosen[core_name] = t

    results = list(chosen.values())
    if max_tools > 0 and len(results) > max_tools:
        q_tokens = {
            w for w in re.findall(r"[a-z0-9]+", q.lower()) if w not in _STOPWORDS
        }
        prior_bonus = 4 if asked_question else 1
        scored: list[tuple[int, int, Any]] = []
        for idx, tool in enumerate(results):
            name_words = {
                w
                for w in re.findall(r"[a-z0-9]+", tool.name.lower())
                if w not in _STOPWORDS
            }
            desc_words = {
                w
                for w in re.findall(
                    r"[a-z0-9]+", getattr(tool, "description", "").lower()
                )
                if w not in _STOPWORDS
            }
            score = (
                bucket_hits.get(tool.name, 0) * 3
                + len(q_tokens & name_words) * 5
                + len(q_tokens & desc_words)
                + (prior_bonus if tool.name in prior_set else 0)
            )
            scored.append((-score, idx, tool))
        scored.sort(key=lambda pair: (pair[0], pair[1]))
        return [pair[2] for pair in scored[:max_tools]]
    return results


def register_tool_search_meta(registry: Any) -> None:
    """Register `search_tools` meta-tool to discover tools dynamically without bloating schemas."""
    from openjarvis.win32_hands.permissions import PermissionTier

    @registry.register(
        name="search_tools",
        description="Search registered JARVIS tools by keyword to inspect capabilities and exact tool names.",
        parameters={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Keyword(s) to match against tool names/descriptions.",
                },
                "limit": {
                    "type": "integer",
                    "description": "Max tools to return (default 12).",
                },
            },
            "required": ["query"],
        },
        tier=PermissionTier.AUTO_READ,
    )
    def search_tools(query: str, limit: int = 12) -> dict[str, Any]:
        q_tokens = [
            w for w in re.findall(r"[a-z0-9]+", (query or "").lower()) if len(w) >= 2
        ]
        cap = max(1, min(30, int(limit)))
        all_tools = registry.all_tools() if hasattr(registry, "all_tools") else []
        scored: list[tuple[int, str, Any]] = []
        for tool in all_tools:
            name_low = tool.name.lower()
            desc_low = str(getattr(tool, "description", "")).lower()
            if not q_tokens:
                score = 1
            else:
                score = sum(
                    (5 if tok in name_low else 0) + (1 if tok in desc_low else 0)
                    for tok in q_tokens
                )
            if score > 0:
                scored.append((-score, tool.name, tool))
        scored.sort(key=lambda item: (item[0], item[1]))
        matches = [
            {
                "name": t.name,
                "tier": getattr(getattr(t, "tier", None), "value", "auto_read"),
                "description": str(getattr(t, "description", ""))[:160],
            }
            for _, _, t in scored[:cap]
        ]
        return {"ok": True, "query": query, "count": len(matches), "tools": matches}


def all_pruner_bucket_tool_names() -> set[str]:
    """Expose every explicitly bucketed tool name for 1:1 parity checks."""
    return {name for _, names in _BUCKETS for name in names}


__all__ = [
    "_BUCKETS",
    "all_pruner_bucket_tool_names",
    "register_tool_search_meta",
    "select_relevant_tools",
]
