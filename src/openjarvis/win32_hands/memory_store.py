"""SQLite persistent store (messages, FTS5 memories, notes, todos, timers, audit) + USER_PROFILE.md."""

from __future__ import annotations

import json
import re
import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from openjarvis.win32_hands.config import DATA_DIR

_FTS_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "the",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "in",
        "on",
        "at",
        "to",
        "for",
        "of",
        "by",
        "as",
        "or",
        "and",
        "if",
        "it",
        "its",
        "my",
        "me",
        "we",
        "our",
        "you",
        "your",
        "he",
        "she",
        "they",
        "this",
        "that",
        "these",
        "those",
        "with",
        "from",
        "not",
        "no",
        "do",
        "does",
        "did",
        "has",
        "have",
        "had",
        "can",
        "will",
        "would",
        "should",
        "could",
        "what",
        "how",
        "who",
        "why",
        "when",
        "where",
        "about",
        "into",
        "over",
        "up",
        "out",
    }
)


def _extract_fts_tokens(query: str, max_tokens: int) -> list[str]:
    """Extract informative FTS5 tokens by stripping stopwords and preferring >=3-char terms."""
    raw = re.findall(r"[A-Za-z0-9_]{2,}", query or "")
    if not raw:
        return []
    non_stop = [t for t in raw if t.lower() not in _FTS_STOPWORDS]
    long_terms = [t for t in non_stop if len(t) >= 3]
    if long_terms:
        return long_terms[:max_tokens]
    if non_stop:
        return non_stop[:max_tokens]
    return raw[:max_tokens]


DEFAULT_PROFILE_TEMPLATE = """# JARVIS User Profile
> Edit this file anytime to update what JARVIS permanently knows about you.

## Preferences
- **Preferred Style**: Concise, direct, and proactive.
- **Operating System**: Windows

## Active Goals & Projects
- Setting up personal AI assistant (JARVIS)

## Learned Facts
"""


class MemoryStore:
    """Thread-safe SQLite store with FTS5 full-text memory search and editable Markdown profile."""

    def __init__(
        self, db_path: Path | None = None, profile_path: Path | None = None
    ) -> None:
        self.db_path = db_path or (DATA_DIR / "jarvis.db")
        self.profile_path = profile_path or (DATA_DIR / "USER_PROFILE.md")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._closed = False
        self._profile_cache: tuple[int, int, str] | None = None
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()
        self._prune_old_logs()
        self._ensure_profile()

    def _prune_old_logs(self) -> None:
        """Bound unbounded high-churn telemetry tables without touching user knowledge."""
        with self._lock, self._conn:
            self._conn.execute(
                """
                DELETE FROM activity_timeline
                WHERE id NOT IN (
                    SELECT id FROM activity_timeline ORDER BY id DESC LIMIT 10000
                )
                """
            )
            self._conn.execute(
                """
                DELETE FROM audit_log
                WHERE id NOT IN (
                    SELECT id FROM audit_log ORDER BY id DESC LIMIT 5000
                )
                """
            )

    def _init_schema(self) -> None:
        with self._lock, self._conn:
            self._conn.executescript(
                """
                PRAGMA journal_mode=WAL;
                PRAGMA synchronous=NORMAL;
                PRAGMA busy_timeout=5000;

                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    channel TEXT NOT NULL DEFAULT 'hud',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    category TEXT NOT NULL DEFAULT 'general',
                    content TEXT NOT NULL UNIQUE,
                    source TEXT NOT NULL DEFAULT 'conversation',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
                    category,
                    content,
                    content='memories',
                    content_rowid='id'
                );

                CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
                    INSERT INTO memories_fts(rowid, category, content)
                    VALUES (new.id, new.category, new.content);
                END;

                CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
                    INSERT INTO memories_fts(memories_fts, rowid, category, content)
                    VALUES ('delete', old.id, old.category, old.content);
                END;

                CREATE TRIGGER IF NOT EXISTS memories_au AFTER UPDATE ON memories BEGIN
                    INSERT INTO memories_fts(memories_fts, rowid, category, content)
                    VALUES ('delete', old.id, old.category, old.content);
                    INSERT INTO memories_fts(rowid, category, content)
                    VALUES (new.id, new.category, new.content);
                END;

                CREATE TABLE IF NOT EXISTS notes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    body TEXT NOT NULL,
                    tags TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS todos (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task TEXT NOT NULL,
                    priority TEXT NOT NULL DEFAULT 'normal',
                    due_at TEXT,
                    completed INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS timers (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    label TEXT NOT NULL,
                    fire_at TEXT NOT NULL,
                    fired INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS audit_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    tool_name TEXT NOT NULL,
                    args_json TEXT NOT NULL,
                    tier TEXT NOT NULL,
                    approved INTEGER NOT NULL,
                    result_summary TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS kv_state (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS routines (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL UNIQUE COLLATE NOCASE,
                    description TEXT NOT NULL DEFAULT '',
                    steps_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS clipboard_vault (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    content TEXT NOT NULL UNIQUE,
                    kind TEXT NOT NULL DEFAULT 'text',
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS scheduled_jobs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    label TEXT NOT NULL,
                    time_hhmm TEXT NOT NULL,
                    days TEXT NOT NULL DEFAULT 'daily',
                    command_text TEXT NOT NULL,
                    last_run_date TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS voice_dictionary (
                    term TEXT PRIMARY KEY COLLATE NOCASE,
                    hint TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS activity_timeline (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    app_title TEXT NOT NULL,
                    url TEXT NOT NULL DEFAULT '',
                    kind TEXT NOT NULL DEFAULT 'window',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS workspace_snapshots (
                    name TEXT PRIMARY KEY COLLATE NOCASE,
                    payload_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS kb_chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source_path TEXT NOT NULL,
                    title TEXT NOT NULL,
                    page_or_ts TEXT NOT NULL DEFAULT '',
                    content TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE VIRTUAL TABLE IF NOT EXISTS kb_chunks_fts USING fts5(
                    title,
                    content,
                    content='kb_chunks',
                    content_rowid='id'
                );

                CREATE TRIGGER IF NOT EXISTS kb_chunks_ai AFTER INSERT ON kb_chunks BEGIN
                    INSERT INTO kb_chunks_fts(rowid, title, content)
                    VALUES (new.id, new.title, new.content);
                END;

                CREATE TRIGGER IF NOT EXISTS kb_chunks_ad AFTER DELETE ON kb_chunks BEGIN
                    INSERT INTO kb_chunks_fts(kb_chunks_fts, rowid, title, content)
                    VALUES ('delete', old.id, old.title, old.content);
                END;

                CREATE TABLE IF NOT EXISTS writing_contexts (
                    app_pattern TEXT PRIMARY KEY COLLATE NOCASE,
                    style_rule TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS voice_snippets (
                    trigger_phrase TEXT PRIMARY KEY COLLATE NOCASE,
                    expansion_text TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS voice_sessions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    mode TEXT NOT NULL DEFAULT 'dictation',
                    raw_text TEXT NOT NULL DEFAULT '',
                    final_text TEXT NOT NULL DEFAULT '',
                    app_title TEXT NOT NULL DEFAULT '',
                    wav_path TEXT NOT NULL DEFAULT '',
                    word_count INTEGER NOT NULL DEFAULT 0,
                    duration_sec REAL NOT NULL DEFAULT 0.0,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS workflow_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    steps_json TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'running',
                    result_summary TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS inbox_monitors (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    label TEXT NOT NULL,
                    from_filter TEXT NOT NULL DEFAULT '',
                    subject_filter TEXT NOT NULL DEFAULT '',
                    seen_ids_json TEXT NOT NULL DEFAULT '[]',
                    active INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL
                );
                """
            )
            cols = {
                r["name"]
                for r in self._conn.execute("PRAGMA table_info(messages)").fetchall()
            }
            if "session_id" not in cols:
                self._conn.execute(
                    "ALTER TABLE messages ADD COLUMN session_id TEXT NOT NULL DEFAULT 'default'"
                )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, id)"
            )

    def _ensure_profile(self) -> None:
        if not self.profile_path.exists():
            self.profile_path.write_text(DEFAULT_PROFILE_TEMPLATE, encoding="utf-8")

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()

    # --- Conversation History ---
    def add_message(
        self,
        role: str,
        content: str,
        channel: str = "hud",
        session_id: str = "default",
    ) -> int:
        now = self._now()
        sid = (session_id or "default").strip() or "default"
        with self._lock, self._conn:
            cur = self._conn.execute(
                "INSERT INTO messages (role, content, channel, session_id, created_at) VALUES (?, ?, ?, ?, ?)",
                (role, content, channel, sid, now),
            )
            return int(cur.lastrowid)

    def get_recent_messages(
        self, limit: int = 16, session_id: str = "default"
    ) -> list[dict[str, Any]]:
        sid = (session_id or "default").strip() or "default"
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, role, content, channel, session_id, created_at FROM messages WHERE session_id = ? ORDER BY id DESC LIMIT ?",
                (sid, limit),
            ).fetchall()
        return [dict(r) for r in reversed(rows)]

    def clear_messages(self, session_id: str | None = None) -> int:
        with self._lock, self._conn:
            if session_id is not None and session_id.strip():
                cur = self._conn.execute(
                    "DELETE FROM messages WHERE session_id = ?",
                    (session_id.strip(),),
                )
            else:
                cur = self._conn.execute("DELETE FROM messages")
            return int(cur.rowcount)

    def list_sessions(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT m.session_id,
                       COUNT(*) AS message_count,
                       MAX(m.created_at) AS last_message_at,
                       MAX(m.id) AS last_id,
                       (
                           SELECT substr(u.content, 1, 48)
                           FROM messages u
                           WHERE u.session_id = m.session_id AND u.role = 'user'
                           ORDER BY u.id ASC
                           LIMIT 1
                       ) AS preview
                FROM messages m
                GROUP BY m.session_id
                ORDER BY last_id DESC
                LIMIT ?
                """,
                (max(1, min(50, int(limit))),),
            ).fetchall()
            out: list[dict[str, Any]] = []
            seen: set[str] = set()
            for r in rows:
                sid = str(r["session_id"] or "default")
                seen.add(sid)
                preview = r["preview"]
                out.append(
                    {
                        "session_id": sid,
                        "message_count": int(r["message_count"] or 0),
                        "last_message_at": str(r["last_message_at"] or ""),
                        "preview": str(preview) if preview else sid,
                    }
                )
        if "default" not in seen:
            out.insert(
                0,
                {
                    "session_id": "default",
                    "message_count": 0,
                    "last_message_at": "",
                    "preview": "Main Thread",
                },
            )
        return out

    def delete_session(self, session_id: str) -> int:
        sid = (session_id or "").strip()
        if not sid:
            return 0
        with self._lock, self._conn:
            cur = self._conn.execute(
                "DELETE FROM messages WHERE session_id = ?", (sid,)
            )
            return int(cur.rowcount)

    # --- Long-Term Memories & Profile ---
    def read_profile(self) -> str:
        with self._lock:
            try:
                st = self.profile_path.stat()
                key = (st.st_mtime_ns, st.st_size)
                cached = self._profile_cache
                if cached is not None and cached[0] == key[0] and cached[1] == key[1]:
                    return cached[2]
                text = self.profile_path.read_text(encoding="utf-8")
                self._profile_cache = (key[0], key[1], text)
                return text
            except FileNotFoundError:
                self.profile_path.write_text(DEFAULT_PROFILE_TEMPLATE, encoding="utf-8")
                st = self.profile_path.stat()
                self._profile_cache = (
                    st.st_mtime_ns,
                    st.st_size,
                    DEFAULT_PROFILE_TEMPLATE,
                )
                return DEFAULT_PROFILE_TEMPLATE

    def write_profile(self, markdown: str) -> None:
        with self._lock:
            self.profile_path.write_text(markdown, encoding="utf-8")
            try:
                st = self.profile_path.stat()
                self._profile_cache = (st.st_mtime_ns, st.st_size, markdown)
            except OSError:
                self._profile_cache = None

    def save_memory(
        self,
        content: str,
        category: str = "general",
        source: str = "conversation",
        sync_profile: bool = True,
    ) -> int:
        cleaned = content.strip()
        if not cleaned:
            return -1
        now = self._now()
        with self._lock:
            with self._conn:
                row = self._conn.execute(
                    """
                    INSERT INTO memories (category, content, source, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(content) DO UPDATE SET
                        category=excluded.category,
                        updated_at=excluded.updated_at
                    RETURNING id
                    """,
                    (category, cleaned, source, now, now),
                ).fetchone()
                mem_id = int(row["id"]) if row else -1

            if sync_profile:
                profile_text = self.read_profile()
                bullet = f"- [{category}] {cleaned}"
                if cleaned not in profile_text:
                    updated = profile_text.rstrip() + f"\n{bullet}\n"
                    self.write_profile(updated)
        return mem_id

    def search_memories(self, query: str, limit: int = 6) -> list[dict[str, Any]]:
        tokens = _extract_fts_tokens(query, 8)
        with self._lock:
            if tokens:
                fts_query = " OR ".join(f'"{t}"*' for t in tokens[:8])
                try:
                    rows = self._conn.execute(
                        """
                        SELECT m.id, m.category, m.content, m.updated_at
                        FROM memories_fts f
                        JOIN memories m ON m.id = f.rowid
                        WHERE memories_fts MATCH ?
                        ORDER BY bm25(memories_fts)
                        LIMIT ?
                        """,
                        (fts_query, limit),
                    ).fetchall()
                    if rows:
                        return [dict(r) for r in rows]
                except sqlite3.OperationalError:
                    pass
                return []
            rows = self._conn.execute(
                "SELECT id, category, content, updated_at FROM memories ORDER BY updated_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def list_memories(self, limit: int = 30) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, category, content, source, updated_at FROM memories ORDER BY updated_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def delete_memory(self, memory_id: int) -> bool:
        with self._lock, self._conn:
            cur = self._conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
            return cur.rowcount > 0

    # --- Notes ---
    def save_note(self, title: str, body: str, tags: str = "") -> int:
        now = self._now()
        with self._lock, self._conn:
            cur = self._conn.execute(
                "INSERT INTO notes (title, body, tags, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
                (title.strip(), body.strip(), tags.strip(), now, now),
            )
            return int(cur.lastrowid)

    def list_notes(self, query: str = "", limit: int = 15) -> list[dict[str, Any]]:
        with self._lock:
            if query.strip():
                like = f"%{query.strip()}%"
                rows = self._conn.execute(
                    """
                    SELECT id, title, body, tags, updated_at FROM notes
                    WHERE title LIKE ? OR body LIKE ? OR tags LIKE ?
                    ORDER BY updated_at DESC LIMIT ?
                    """,
                    (like, like, like, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT id, title, body, tags, updated_at FROM notes ORDER BY updated_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [dict(r) for r in rows]

    # --- To-Dos ---
    def add_todo(
        self, task: str, priority: str = "normal", due_at: str | None = None
    ) -> int:
        now = self._now()
        with self._lock, self._conn:
            cur = self._conn.execute(
                "INSERT INTO todos (task, priority, due_at, completed, created_at) VALUES (?, ?, ?, 0, ?)",
                (task.strip(), priority, due_at, now),
            )
            return int(cur.lastrowid)

    def list_todos(self, include_completed: bool = False) -> list[dict[str, Any]]:
        with self._lock:
            sql = "SELECT id, task, priority, due_at, completed, created_at FROM todos"
            if not include_completed:
                sql += " WHERE completed = 0"
            sql += " ORDER BY completed ASC, id DESC LIMIT 50"
            rows = self._conn.execute(sql).fetchall()
        return [dict(r) for r in rows]

    def complete_todo(self, todo_id: int) -> bool:
        with self._lock, self._conn:
            cur = self._conn.execute(
                "UPDATE todos SET completed = 1 WHERE id = ?", (todo_id,)
            )
            return cur.rowcount > 0

    # --- Timers & Reminders ---
    def create_timer(self, label: str, fire_at_iso: str) -> int:
        now = self._now()
        with self._lock, self._conn:
            cur = self._conn.execute(
                "INSERT INTO timers (label, fire_at, fired, created_at) VALUES (?, ?, 0, ?)",
                (label.strip(), fire_at_iso, now),
            )
            self._timer_version = getattr(self, "_timer_version", 0) + 1
            return int(cur.lastrowid)

    def get_due_timers(self, now_iso: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, label, fire_at FROM timers WHERE fired = 0 AND fire_at <= ? ORDER BY fire_at ASC",
                (now_iso,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_active_timers(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, label, fire_at, created_at FROM timers WHERE fired = 0 ORDER BY fire_at ASC"
            ).fetchall()
        return [dict(r) for r in rows]

    def mark_timer_fired(self, timer_id: int) -> None:
        with self._lock, self._conn:
            self._conn.execute("UPDATE timers SET fired = 1 WHERE id = ?", (timer_id,))
            self._timer_version = getattr(self, "_timer_version", 0) + 1

    def cancel_timer(self, timer_id: int) -> bool:
        with self._lock, self._conn:
            cur = self._conn.execute(
                "UPDATE timers SET fired = 1 WHERE id = ? AND fired = 0", (timer_id,)
            )
            if cur.rowcount > 0:
                self._timer_version = getattr(self, "_timer_version", 0) + 1
            return cur.rowcount > 0

    def snooze_timer(
        self, timer_id: int | None = None, extra_seconds: int = 600
    ) -> dict[str, Any] | None:
        """Snooze a specific timer (or the most recently active/recently-fired timer) by `extra_seconds`."""
        now_dt = datetime.now(timezone.utc)
        new_fire = (now_dt + timedelta(seconds=max(10, int(extra_seconds)))).isoformat()
        recent_cutoff = (now_dt - timedelta(hours=24)).isoformat()
        with self._lock, self._conn:
            if timer_id is not None:
                row = self._conn.execute(
                    "SELECT id, label FROM timers WHERE id = ?", (int(timer_id),)
                ).fetchone()
            else:
                row = self._conn.execute(
                    """
                    SELECT id, label FROM timers
                    WHERE fired = 0 OR fire_at >= ? OR created_at >= ?
                    ORDER BY fired ASC, id DESC LIMIT 1
                    """,
                    (recent_cutoff, recent_cutoff),
                ).fetchone()
            if not row:
                return None
            tid = int(row["id"])
            self._conn.execute(
                "UPDATE timers SET fire_at = ?, fired = 0, created_at = ? WHERE id = ?",
                (new_fire, self._now(), tid),
            )
            self._timer_version = getattr(self, "_timer_version", 0) + 1
            return {"id": tid, "label": str(row["label"]), "fire_at": new_fire}

    # --- Audit Log & KV State ---
    def log_audit(
        self,
        tool_name: str,
        args: dict[str, Any],
        tier: str,
        approved: bool,
        result_summary: str,
    ) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO audit_log (tool_name, args_json, tier, approved, result_summary, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    tool_name,
                    json.dumps(args, ensure_ascii=False, default=str),
                    tier,
                    1 if approved else 0,
                    result_summary[:500],
                    self._now(),
                ),
            )

    def get_kv(self, key: str, default: str = "") -> str:
        with self._lock:
            row = self._conn.execute(
                "SELECT value FROM kv_state WHERE key = ?", (key,)
            ).fetchone()
        return str(row["value"]) if row else default

    def set_kv(self, key: str, value: str) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO kv_state (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (key, value),
            )

    # --- Custom Multi-Step Routines ---
    def save_routine(
        self, name: str, steps: list[dict[str, Any]], description: str = ""
    ) -> int:
        cleaned = name.strip()
        now = self._now()
        payload = json.dumps(steps, ensure_ascii=False)
        with self._lock, self._conn:
            row = self._conn.execute(
                """
                INSERT INTO routines (name, description, steps_json, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(name) DO UPDATE SET
                    description=excluded.description,
                    steps_json=excluded.steps_json,
                    updated_at=excluded.updated_at
                RETURNING id
                """,
                (cleaned, description.strip(), payload, now, now),
            ).fetchone()
            return int(row["id"]) if row else -1

    def get_routine(self, name: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT id, name, description, steps_json, updated_at FROM routines WHERE name = ? COLLATE NOCASE",
                (name.strip(),),
            ).fetchone()
        if not row:
            return None
        d = dict(row)
        d["steps"] = json.loads(d.pop("steps_json") or "[]")
        return d

    def list_routines(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, name, description, steps_json, updated_at FROM routines ORDER BY name ASC"
            ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            d["steps"] = json.loads(d.pop("steps_json") or "[]")
            out.append(d)
        return out

    def delete_routine(self, name: str) -> bool:
        with self._lock, self._conn:
            cur = self._conn.execute(
                "DELETE FROM routines WHERE name = ? COLLATE NOCASE", (name.strip(),)
            )
            return cur.rowcount > 0

    # --- Clipboard Vault (Capped at latest 100 items) ---
    def add_clipboard_entry(self, content: str, kind: str = "text") -> int:
        now = self._now()
        with self._lock, self._conn:
            row = self._conn.execute(
                """
                INSERT INTO clipboard_vault (content, kind, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(content) DO UPDATE SET updated_at=excluded.updated_at
                RETURNING id
                """,
                (content, kind, now),
            ).fetchone()
            self._conn.execute(
                """
                DELETE FROM clipboard_vault WHERE id NOT IN (
                    SELECT id FROM clipboard_vault ORDER BY updated_at DESC LIMIT 100
                )
                """
            )
            return int(row["id"]) if row else -1

    def search_clipboard_entries(
        self, query: str = "", limit: int = 8
    ) -> list[dict[str, Any]]:
        with self._lock:
            if query.strip():
                like = f"%{query.strip()}%"
                rows = self._conn.execute(
                    "SELECT id, substr(content, 1, 300) AS preview, kind, updated_at FROM clipboard_vault WHERE content LIKE ? ORDER BY updated_at DESC LIMIT ?",
                    (like, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT id, substr(content, 1, 300) AS preview, kind, updated_at FROM clipboard_vault ORDER BY updated_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [dict(r) for r in rows]

    def get_clipboard_entry_by_id(self, entry_id: int) -> str | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT content FROM clipboard_vault WHERE id = ?", (entry_id,)
            ).fetchone()
        return str(row["content"]) if row else None

    # --- Scheduled Daily / Weekday Automations ---
    def add_scheduled_job(
        self, label: str, time_hhmm: str, command_text: str, days: str = "daily"
    ) -> int:
        with self._lock, self._conn:
            cur = self._conn.execute(
                "INSERT INTO scheduled_jobs (label, time_hhmm, days, command_text, last_run_date, created_at) VALUES (?, ?, ?, ?, '', ?)",
                (
                    label.strip(),
                    time_hhmm.strip(),
                    days.strip().lower(),
                    command_text.strip(),
                    self._now(),
                ),
            )
            return int(cur.lastrowid)

    def list_scheduled_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, label, time_hhmm, days, command_text, last_run_date FROM scheduled_jobs ORDER BY time_hhmm ASC"
            ).fetchall()
        return [dict(r) for r in rows]

    def mark_scheduled_job_ran(self, job_id: int, date_str: str) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE scheduled_jobs SET last_run_date = ? WHERE id = ?",
                (date_str, job_id),
            )

    def delete_scheduled_job(self, job_id: int) -> bool:
        with self._lock, self._conn:
            cur = self._conn.execute(
                "DELETE FROM scheduled_jobs WHERE id = ?", (job_id,)
            )
            return cur.rowcount > 0

    # --- Personal Voice Dictionary (v6 Wispr-Flow Accuracy) ---
    def upsert_dictionary_term(self, term: str, hint: str = "") -> None:
        cleaned = term.strip()
        if not cleaned:
            return
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO voice_dictionary (term, hint, created_at)
                VALUES (?, ?, ?)
                ON CONFLICT(term) DO UPDATE SET hint=excluded.hint
                """,
                (cleaned, hint.strip(), self._now()),
            )

    def remove_dictionary_term(self, term: str) -> bool:
        with self._lock, self._conn:
            cur = self._conn.execute(
                "DELETE FROM voice_dictionary WHERE term = ? COLLATE NOCASE",
                (term.strip(),),
            )
            return cur.rowcount > 0

    def list_dictionary_terms(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT term, hint FROM voice_dictionary ORDER BY term ASC LIMIT 120"
            ).fetchall()
        return [dict(r) for r in rows]

    # --- Screenpipe-Lite Activity Recall Timeline (Capped at 2500 rows, <2 MB) ---
    def add_activity_event(
        self, app_title: str, url: str = "", kind: str = "window"
    ) -> int:
        title = app_title.strip()
        if not title:
            return -1
        with self._lock, self._conn:
            cur = self._conn.execute(
                "INSERT INTO activity_timeline (app_title, url, kind, created_at) VALUES (?, ?, ?, ?)",
                (title[:240], url.strip()[:400], kind, self._now()),
            )
            row_id = int(cur.lastrowid)
            if row_id % 50 == 0:
                self._conn.execute(
                    """
                    DELETE FROM activity_timeline WHERE id NOT IN (
                        SELECT id FROM activity_timeline ORDER BY id DESC LIMIT 2500
                    )
                    """
                )
            return row_id

    def search_activity_events(
        self, query: str = "", since_iso: str = "", limit: int = 20
    ) -> list[dict[str, Any]]:
        with self._lock:
            clauses = ["1=1"]
            params: list[Any] = []
            if since_iso:
                clauses.append("created_at >= ?")
                params.append(since_iso)
            if query.strip():
                like = f"%{query.strip()}%"
                clauses.append("(app_title LIKE ? OR url LIKE ?)")
                params.extend([like, like])
            params.append(max(1, min(100, int(limit))))
            sql = (
                "SELECT id, app_title, url, kind, created_at FROM activity_timeline "
                f"WHERE {' AND '.join(clauses)} ORDER BY id DESC LIMIT ?"
            )
            rows = self._conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]

    # --- Workspace Time-Machine Snapshots ---
    def save_workspace_snapshot(self, name: str, payload: dict[str, Any]) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO workspace_snapshots (name, payload_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(name) DO UPDATE SET
                    payload_json=excluded.payload_json,
                    updated_at=excluded.updated_at
                """,
                (name.strip(), json.dumps(payload, ensure_ascii=False), self._now()),
            )

    def get_workspace_snapshot(self, name: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT name, payload_json, updated_at FROM workspace_snapshots WHERE name = ? COLLATE NOCASE",
                (name.strip(),),
            ).fetchone()
        if not row:
            return None
        return {
            "name": row["name"],
            "payload": json.loads(row["payload_json"] or "{}"),
            "updated_at": row["updated_at"],
        }

    def list_workspace_snapshots(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT name, payload_json, updated_at FROM workspace_snapshots ORDER BY updated_at DESC"
            ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            p = json.loads(r["payload_json"] or "{}")
            out.append(
                {
                    "name": r["name"],
                    "tabs": len(p.get("chrome_tabs", [])),
                    "apps": len(p.get("apps", [])),
                    "folders": len(p.get("folders", [])),
                    "updated_at": r["updated_at"],
                }
            )
        return out

    # --- Local Second-Brain Knowledge Base (SQLite FTS5 BM25 RAG) ---
    def replace_kb_chunks_for_source(
        self,
        source_path: str,
        title: str,
        chunks: list[tuple[str, str]],
    ) -> int:
        """Replace indexed `(page_or_ts, content)` chunks for a file/transcript."""
        now = self._now()
        rows_to_insert = [
            (source_path, title, page_or_ts, text, now)
            for page_or_ts, content in chunks
            if len((text := content.strip())) >= 15
        ]
        with self._lock, self._conn:
            self._conn.execute(
                "DELETE FROM kb_chunks WHERE source_path = ?", (source_path,)
            )
            if rows_to_insert:
                self._conn.executemany(
                    """
                    INSERT INTO kb_chunks (source_path, title, page_or_ts, content, updated_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    rows_to_insert,
                )
        return len(chunks)

    def append_kb_chunk(
        self,
        source_path: str,
        title: str,
        page_or_ts: str,
        content: str,
        chunk_index: int = 0,
    ) -> bool:
        """Append a single indexed chunk without deleting prior chunks for `source_path`."""
        text = content.strip()
        if len(text) < 15:
            return False
        now = self._now()
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO kb_chunks (source_path, title, page_or_ts, content, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (source_path, title, page_or_ts, text, now),
            )
        return True

    def search_kb_chunks(self, query: str, limit: int = 5) -> list[dict[str, Any]]:
        tokens = _extract_fts_tokens(query, 10)
        with self._lock:
            if tokens:
                fts_q = " OR ".join(f'"{t}"*' for t in tokens[:10])
                try:
                    rows = self._conn.execute(
                        """
                        SELECT c.id, c.source_path, c.title, c.page_or_ts, c.content, c.updated_at
                        FROM kb_chunks_fts f
                        JOIN kb_chunks c ON c.id = f.rowid
                        WHERE kb_chunks_fts MATCH ?
                        ORDER BY bm25(kb_chunks_fts)
                        LIMIT ?
                        """,
                        (fts_q, max(1, min(15, int(limit)))),
                    ).fetchall()
                    if rows:
                        return [dict(r) for r in rows]
                except sqlite3.OperationalError:
                    pass
            like = f"%{query.strip()}%"
            rows = self._conn.execute(
                """
                SELECT id, source_path, title, page_or_ts, content, updated_at
                FROM kb_chunks WHERE content LIKE ? OR title LIKE ?
                ORDER BY id DESC LIMIT ?
                """,
                (like, like, max(1, min(15, int(limit)))),
            ).fetchall()
        return [dict(r) for r in rows]

    # --- v7 Per-App Custom Writing Styles (VoiceOS writingContexts) ---
    def upsert_writing_context(self, app_pattern: str, style_rule: str) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO writing_contexts (app_pattern, style_rule, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(app_pattern) DO UPDATE SET
                    style_rule=excluded.style_rule,
                    updated_at=excluded.updated_at
                """,
                (app_pattern.strip(), style_rule.strip(), self._now()),
            )

    def remove_writing_context(self, app_pattern: str) -> bool:
        with self._lock, self._conn:
            cur = self._conn.execute(
                "DELETE FROM writing_contexts WHERE app_pattern = ? COLLATE NOCASE",
                (app_pattern.strip(),),
            )
            return cur.rowcount > 0

    def list_writing_contexts(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT app_pattern, style_rule, updated_at FROM writing_contexts ORDER BY app_pattern ASC"
            ).fetchall()
        return [dict(r) for r in rows]

    def match_writing_context_for_window(self, window_title: str) -> str:
        low = window_title.lower()
        if not low:
            return ""
        for ctx in self.list_writing_contexts():
            pat = str(ctx.get("app_pattern") or "").lower().strip()
            if pat and pat in low:
                return str(ctx.get("style_rule") or "")
        return ""

    # --- v7 Zero-Token Voice Snippets / Text Expanders ---
    def upsert_voice_snippet(self, trigger_phrase: str, expansion_text: str) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO voice_snippets (trigger_phrase, expansion_text, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(trigger_phrase) DO UPDATE SET
                    expansion_text=excluded.expansion_text,
                    updated_at=excluded.updated_at
                """,
                (trigger_phrase.strip(), expansion_text, self._now()),
            )

    def remove_voice_snippet(self, trigger_phrase: str) -> bool:
        with self._lock, self._conn:
            cur = self._conn.execute(
                "DELETE FROM voice_snippets WHERE trigger_phrase = ? COLLATE NOCASE",
                (trigger_phrase.strip(),),
            )
            return cur.rowcount > 0

    def list_voice_snippets(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT trigger_phrase, expansion_text, updated_at FROM voice_snippets ORDER BY trigger_phrase ASC"
            ).fetchall()
        return [dict(r) for r in rows]

    # --- v7 Voice Sessions, Paste-Last Failsafe & WPM / Time-Saved Insights ---
    def record_voice_session(
        self,
        *,
        mode: str,
        raw_text: str,
        final_text: str,
        app_title: str = "",
        wav_path: str = "",
        duration_sec: float = 0.0,
    ) -> int:
        words = len((final_text or raw_text).split())
        with self._lock, self._conn:
            cur = self._conn.execute(
                """
                INSERT INTO voice_sessions (mode, raw_text, final_text, app_title, wav_path, word_count, duration_sec, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    mode,
                    raw_text.strip(),
                    final_text.strip(),
                    app_title[:160],
                    wav_path,
                    words,
                    round(max(0.1, float(duration_sec or 1.0)), 2),
                    self._now(),
                ),
            )
            sid = int(cur.lastrowid)
            if sid % 25 == 0:
                self._conn.execute(
                    """
                    DELETE FROM voice_sessions WHERE id NOT IN (
                        SELECT id FROM voice_sessions ORDER BY id DESC LIMIT 300
                    )
                    """
                )
            return sid

    def get_voice_session(self, session_id: int | None = None) -> dict[str, Any] | None:
        with self._lock:
            if session_id is not None:
                row = self._conn.execute(
                    "SELECT * FROM voice_sessions WHERE id = ?", (int(session_id),)
                ).fetchone()
            else:
                row = self._conn.execute(
                    "SELECT * FROM voice_sessions WHERE final_text != '' ORDER BY id DESC LIMIT 1"
                ).fetchone()
        return dict(row) if row else None

    def update_voice_session_text(
        self, session_id: int, raw_text: str, final_text: str
    ) -> None:
        words = len((final_text or raw_text).split())
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE voice_sessions SET raw_text = ?, final_text = ?, word_count = ? WHERE id = ?",
                (raw_text.strip(), final_text.strip(), words, int(session_id)),
            )

    def list_voice_sessions(self, limit: int = 15) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, mode, raw_text, final_text, app_title, wav_path, word_count, duration_sec, created_at FROM voice_sessions ORDER BY id DESC LIMIT ?",
                (max(1, min(60, int(limit))),),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_voice_insights(self) -> dict[str, Any]:
        """Calculate total words dictated, average speaking WPM, and minutes saved vs 42 WPM typing."""
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS sessions, COALESCE(SUM(word_count), 0) AS words, COALESCE(SUM(duration_sec), 0.0) AS secs FROM voice_sessions"
            ).fetchone()
        sessions = int(row["sessions"] or 0)
        words = int(row["words"] or 0)
        secs = float(row["secs"] or 0.0)
        avg_wpm = (
            round((words / (secs / 60.0)), 1) if secs >= 1.0 and words > 0 else 0.0
        )
        typing_minutes = words / 42.0
        spoken_minutes = secs / 60.0
        saved_minutes = round(max(0.0, typing_minutes - spoken_minutes), 1)
        return {
            "total_sessions": sessions,
            "total_words": words,
            "avg_speaking_wpm": avg_wpm,
            "minutes_saved": saved_minutes,
        }

    # --- v7 Chained DAG Workflows & Deterministic Inbox Monitors ---
    def create_workflow_run(self, title: str, steps: list[dict[str, Any]]) -> int:
        now = self._now()
        with self._lock, self._conn:
            cur = self._conn.execute(
                "INSERT INTO workflow_runs (title, steps_json, status, result_summary, created_at, updated_at) VALUES (?, ?, 'running', '', ?, ?)",
                (title.strip(), json.dumps(steps, ensure_ascii=False), now, now),
            )
            return int(cur.lastrowid)

    def finish_workflow_run(self, run_id: int, status: str, summary: str) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE workflow_runs SET status = ?, result_summary = ?, updated_at = ? WHERE id = ?",
                (status, summary[:2000], self._now(), int(run_id)),
            )

    def list_workflow_runs(self, limit: int = 10) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, title, status, result_summary, updated_at FROM workflow_runs ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def add_inbox_monitor(
        self, label: str, from_filter: str = "", subject_filter: str = ""
    ) -> int:
        with self._lock, self._conn:
            cur = self._conn.execute(
                "INSERT INTO inbox_monitors (label, from_filter, subject_filter, seen_ids_json, active, created_at) VALUES (?, ?, ?, '[]', 1, ?)",
                (
                    label.strip(),
                    from_filter.strip().lower(),
                    subject_filter.strip().lower(),
                    self._now(),
                ),
            )
            return int(cur.lastrowid)

    def list_inbox_monitors(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, label, from_filter, subject_filter, seen_ids_json, active, created_at FROM inbox_monitors WHERE active = 1 ORDER BY id DESC"
            ).fetchall()
        return [dict(r) for r in rows]

    def update_inbox_monitor_seen(self, monitor_id: int, seen_ids: list[str]) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE inbox_monitors SET seen_ids_json = ? WHERE id = ?",
                (json.dumps(seen_ids[-80:]), int(monitor_id)),
            )

    def delete_inbox_monitor(self, monitor_id: int) -> bool:
        with self._lock, self._conn:
            cur = self._conn.execute(
                "UPDATE inbox_monitors SET active = 0 WHERE id = ?", (int(monitor_id),)
            )
            return cur.rowcount > 0

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._closed = True
                self._conn.close()

    def __enter__(self) -> MemoryStore:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()
