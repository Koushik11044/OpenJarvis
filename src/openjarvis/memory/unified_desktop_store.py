"""Unified Hybrid Memory Store merging v8 `jarvis.db` with OpenJarvis KnowledgeStore, SyncEngine & ApprovalStore."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from openjarvis._rust_bridge import RUST_AVAILABLE
from openjarvis.win32_hands.config import DATA_DIR, PROFILE_PATH
from openjarvis.win32_hands.memory_store import MemoryStore

logger = logging.getLogger("jarvis.unified_memory")


class UnifiedDesktopStore(MemoryStore):
    """Unified SQLite + FTS5 + OpenJarvis KnowledgeStore + SyncEngine + ApprovalStore."""

    def __init__(
        self,
        *,
        db_path: Path | None = None,
        profile_path: Path | None = None,
        knowledge_db_path: Path | None = None,
        approvals_db_path: Path | None = None,
        sync_db_path: Path | None = None,
    ) -> None:
        super().__init__(db_path=db_path, profile_path=profile_path)
        from openjarvis.connectors.pipeline import IngestionPipeline
        from openjarvis.connectors.store import KnowledgeStore
        from openjarvis.connectors.sync_engine import SyncEngine
        from openjarvis.tools.approval_store import ApprovalStore
        from openjarvis.tools.storage.knowledge_graph import KnowledgeGraphMemory

        is_mem = str(self.db_path) == ":memory:"
        base_dir = self.db_path.parent if not is_mem else DATA_DIR
        self.knowledge = KnowledgeStore(
            db_path=knowledge_db_path or (base_dir / "openjarvis_knowledge.db")
        )
        self.kg = KnowledgeGraphMemory(
            db_path=":memory:" if is_mem and knowledge_db_path is None else (base_dir / "openjarvis_kg.db")
        )
        self.pipeline = IngestionPipeline(self.knowledge)
        self.sync_engine = SyncEngine(
            self.pipeline, state_db=str(sync_db_path or (base_dir / "sync_state.db"))
        )
        self.approvals = ApprovalStore(
            db_path=str(approvals_db_path or (base_dir / "approvals.db"))
        )

    def save_note(self, title: str, body: str, tags: str = "") -> int:
        note_id = super().save_note(title, body, tags)
        try:
            self.knowledge.store(
                body,
                source="jarvis_notes",
                doc_id=f"note:{note_id}",
                title=title,
                doc_type="note",
                metadata={"tags": tags, "note_id": note_id},
            )
        except Exception as exc:
            logger.debug("KnowledgeStore note mirror skipped: %s", exc)
        return note_id

    def replace_kb_chunks_for_source(
        self,
        source_path: str,
        title: str,
        chunks: list[tuple[Any, str]],
    ) -> int:
        count = super().replace_kb_chunks_for_source(source_path, title, chunks)
        try:
            self.knowledge._conn.execute(
                "DELETE FROM knowledge_chunks WHERE source = ? AND doc_id = ?",
                ("second_brain", source_path),
            )
            self.knowledge._conn.commit()
            for seq, (location_label, text) in enumerate(chunks):
                clean = text.strip()
                if len(clean) < 15:
                    continue
                self.knowledge.store(
                    clean,
                    source="second_brain",
                    doc_id=source_path,
                    source_id=f"{source_path}#{seq}",
                    title=title,
                    doc_type="document",
                    chunk_index=seq,
                    metadata={"location": str(location_label)},
                )
        except Exception as exc:
            logger.debug("KnowledgeStore SecondBrain mirror skipped: %s", exc)
        return count

    def append_kb_chunk(
        self,
        source_path: str,
        title: str,
        page_or_ts: str,
        content: str,
        chunk_index: int = 0,
    ) -> bool:
        added = super().append_kb_chunk(
            source_path, title, page_or_ts, content, chunk_index=chunk_index
        )
        if not added:
            return False
        try:
            self.knowledge.store(
                content.strip(),
                source="second_brain",
                doc_id=source_path,
                source_id=f"{source_path}#{chunk_index}",
                title=title,
                doc_type="document",
                chunk_index=chunk_index,
                metadata={"location": str(page_or_ts)},
            )
        except Exception as exc:
            logger.debug("KnowledgeStore SecondBrain append skipped: %s", exc)
        return True

    def sync_connectors(self, obsidian_vault_path: str = "") -> dict[str, Any]:
        """Run incremental sync across configured OpenJarvis connectors (Obsidian, News RSS, etc.)."""
        synced: dict[str, Any] = {}
        vault = (obsidian_vault_path or "").strip()
        if vault and Path(vault).is_dir():
            try:
                from openjarvis.connectors.obsidian import ObsidianConnector

                obs = ObsidianConnector(vault)
                if obs.is_connected():
                    synced["obsidian"] = self.sync_engine.sync(obs)
            except Exception as exc:
                synced["obsidian_error"] = str(exc)

        try:
            from openjarvis.connectors.news_rss import NewsRSSConnector

            rss = NewsRSSConnector()
            if rss.is_connected():
                synced["news_rss"] = self.sync_engine.sync(rss)
        except Exception:
            pass
        return synced

    def get_ecosystem_summary(self) -> dict[str, Any]:
        pending_approvals = []
        try:
            pending_approvals = [a.to_dict() for a in self.approvals.list_pending()]
        except Exception:
            pass
        knowledge_rows = 0
        try:
            row = self.knowledge._conn.execute(
                "SELECT COUNT(*) FROM knowledge_chunks WHERE deleted_at IS NULL"
            ).fetchone()
            knowledge_rows = int(row[0]) if row else 0
        except Exception:
            pass
        return {
            "openjarvis_rust": RUST_AVAILABLE,
            "knowledge_chunks": knowledge_rows,
            "pending_approvals": pending_approvals,
            "jarvis_db": str(self.db_path),
            "profile_path": str(PROFILE_PATH),
        }

    def close(self) -> None:
        super().close()
        for obj in (self.knowledge, self.kg, self.sync_engine):
            try:
                obj.close()
            except Exception:
                pass
        try:
            if getattr(self.approvals, "_conn", None) is not None:
                self.approvals._conn.close()
        except Exception:
            pass


__all__ = ["UnifiedDesktopStore"]
