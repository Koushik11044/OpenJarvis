"""Memory tools and automatic durable-fact extraction from user turns."""

from __future__ import annotations

import re
from typing import Any

from openjarvis.win32_hands.memory_store import MemoryStore
from openjarvis.win32_hands.permissions import PermissionTier, ToolRegistry

# Lightweight patterns catching durable user facts automatically without extra API calls
_AUTO_FACT_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "identity",
        re.compile(r"\b(?:my name is|call me)\s+([A-Za-z][A-Za-z0-9 _-]{1,40})", re.I),
    ),
    (
        "preference",
        re.compile(
            r"\bi\s+(?:always\s+)?(?:prefer|like|love|hate|dislike|use)\s+([^.!?\n]{4,100})",
            re.I,
        ),
    ),
    (
        "project",
        re.compile(
            r"\bi(?:'m|\s+am)\s+(?:currently\s+)?(?:working on|building|studying|preparing for|learning)\s+([^.!?\n]{4,100})",
            re.I,
        ),
    ),
    (
        "schedule",
        re.compile(
            r"\bmy\s+(?:exam|interview|deadline|presentation|flight)\s+is\s+([^.!?\n]{3,80})",
            re.I,
        ),
    ),
    (
        "location",
        re.compile(
            r"\bi\s+(?:live in|am based in|am from)\s+([A-Za-z][A-Za-z ,.-]{2,60})",
            re.I,
        ),
    ),
]


def record_episodic_takeaway(
    user_text: str, tool_names_used: list[str], store: MemoryStore
) -> None:
    """Store a compact <110-char episodic breadcrumb for substantive project/study turns (0 API tokens)."""
    cleaned = re.sub(r"\s+", " ", user_text).strip()
    if len(cleaned) < 18:
        return
    interesting_tools = {
        "read_local_document",
        "find_and_open_local",
        "git_repo_inspect",
        "search_codebase",
        "deep_web_research",
    }
    if interesting_tools.intersection(tool_names_used):
        summary = f"Recent session activity: {cleaned[:95]}"
        store.save_memory(
            summary, category="episodic", source="session_distiller", sync_profile=False
        )


def extract_facts_heuristic(user_text: str, store: MemoryStore) -> list[str]:
    """Capture explicit durable personal statements automatically into SQLite + USER_PROFILE.md."""
    saved: list[str] = []
    text = user_text.strip()
    if len(text) < 8 or text.endswith("?"):
        return saved

    for category, pattern in _AUTO_FACT_PATTERNS:
        match = pattern.search(text)
        if match:
            snippet = match.group(0).strip()
            store.save_memory(snippet, category=category, source="auto_learned")
            saved.append(snippet)
    return saved


def register_memory_tools(registry: ToolRegistry, store: MemoryStore) -> None:
    """Expose explicit memory & user-profile tools to JARVIS."""

    @registry.register(
        name="remember_fact",
        description="Save a durable fact, user preference, goal, or project detail into JARVIS long-term memory and USER_PROFILE.md.",
        parameters={
            "type": "object",
            "properties": {
                "fact": {
                    "type": "string",
                    "description": "Clear, concise fact or preference to remember permanently.",
                },
                "category": {
                    "type": "string",
                    "enum": [
                        "preference",
                        "project",
                        "identity",
                        "schedule",
                        "general",
                    ],
                    "description": "Category for organizing the memory.",
                },
            },
            "required": ["fact"],
        },
        tier=PermissionTier.AUTO_SAFE,
    )
    def remember_fact(fact: str, category: str = "general") -> dict[str, Any]:
        mem_id = store.save_memory(fact, category=category, source="jarvis_tool")
        return {
            "status": "saved",
            "memory_id": mem_id,
            "fact": fact,
            "category": category,
        }

    @registry.register(
        name="recall_memories",
        description="Search JARVIS long-term memory for facts, preferences, or past project details.",
        parameters={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Keywords or topic to search in memory.",
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum results (default 8).",
                },
            },
            "required": ["query"],
        },
        tier=PermissionTier.AUTO_READ,
    )
    def recall_memories(query: str, limit: int = 8) -> dict[str, Any]:
        results = store.search_memories(query, limit=limit)
        return {"count": len(results), "memories": results}

    @registry.register(
        name="forget_memory",
        description="Delete a specific memory item by its ID when the user asks JARVIS to forget something.",
        parameters={
            "type": "object",
            "properties": {
                "memory_id": {
                    "type": "integer",
                    "description": "ID of the memory entry to remove.",
                },
            },
            "required": ["memory_id"],
        },
        tier=PermissionTier.AUTO_SAFE,
    )
    def forget_memory(memory_id: int) -> dict[str, Any]:
        deleted = store.delete_memory(memory_id)
        return {"deleted": deleted, "memory_id": memory_id}
