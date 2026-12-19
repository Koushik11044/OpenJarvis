"""Unified Hybrid Memory Store merging v8 `jarvis.db` with OpenJarvis KnowledgeStore, SyncEngine & ApprovalStore."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

from openjarvis._rust_bridge import RUST_AVAILABLE
from openjarvis.win32_hands.config import DATA_DIR, ROOT_DIR
from openjarvis.win32_hands.memory_store import MemoryStore

logger = logging.getLogger("jarvis.unified_memory")


def _resolve_default_embed_dir() -> Path:
    candidates: list[Path] = []
    models_dir = os.environ.get("JARVIS_MODELS_DIR", "").strip()
    if models_dir:
        candidates.append(Path(models_dir) / "embeddings" / "potion-base-8M")
    candidates.append(
        ROOT_DIR / "local-stack" / "models" / "embeddings" / "potion-base-8M"
    )
    candidates.append(Path(r"E:\jarvis-stack\models\embeddings\potion-base-8M"))
    for cand in candidates:
        if cand.is_dir():
            return cand
    return candidates[0]


_DEFAULT_EMBED_DIR = _resolve_default_embed_dir()


def reciprocal_rank_fusion(
    ranked_lists: list[list[dict[str, Any]]], *, k: int = 60, limit: int = 5
) -> list[dict[str, Any]]:
    """Combine ranked result lists using Reciprocal Rank Fusion (1 / (k + rank))."""
    scores: dict[int, float] = {}
    by_id: dict[int, dict[str, Any]] = {}
    for rows in ranked_lists:
        for rank, item in enumerate(rows):
            cid = int(item.get("id") or 0)
            if not cid:
                continue
            by_id.setdefault(cid, item)
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank + 1)
    ordered = sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))
    return [by_id[cid] for cid, _ in ordered[: max(1, int(limit))]]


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
        run_backfill: bool = True,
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
            db_path=":memory:"
            if is_mem and knowledge_db_path is None
            else (knowledge_db_path or (base_dir / "openjarvis_knowledge.db"))
        )
        try:
            self.knowledge._conn.execute("PRAGMA busy_timeout=5000;")
        except Exception:
            pass
        self.kg = KnowledgeGraphMemory(
            db_path=":memory:"
            if is_mem and knowledge_db_path is None
            else (base_dir / "openjarvis_kg.db")
        )
        self.pipeline = IngestionPipeline(self.knowledge)
        self.sync_engine = SyncEngine(
            self.pipeline,
            state_db=":memory:"
            if is_mem and sync_db_path is None
            else str(sync_db_path or (base_dir / "sync_state.db")),
        )
        self.approvals = ApprovalStore(
            db_path=":memory:"
            if is_mem and approvals_db_path is None
            else str(approvals_db_path or (base_dir / "approvals.db"))
        )
        self._embedder: Any | None = None
        self._embedder_checked = False
        self._vec_enabled_val: bool | None = None
        self._init_vector_tables()
        if run_backfill:
            self.backfill_knowledge_and_kg()

    @property
    def _vec_enabled(self) -> bool:
        if self._vec_enabled_val is None:
            self._load_vec_extension()
        return bool(self._vec_enabled_val)

    @_vec_enabled.setter
    def _vec_enabled(self, value: bool) -> None:
        self._vec_enabled_val = bool(value)

    def _init_vector_tables(self) -> None:
        try:
            with self._lock, self._conn:
                self._conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS kb_chunk_vectors (
                        chunk_id INTEGER PRIMARY KEY,
                        embedding BLOB NOT NULL
                    )
                    """
                )
        except Exception as exc:
            logger.debug("kb_chunk_vectors table init skipped: %s", exc)
            self._vec_enabled_val = False

    def _load_vec_extension(self) -> None:
        try:
            import sqlite_vec

            with self._lock:
                self._conn.enable_load_extension(True)
                try:
                    sqlite_vec.load(self._conn)
                    self._vec_enabled_val = True
                finally:
                    self._conn.enable_load_extension(False)
        except Exception as exc:
            logger.debug("sqlite-vec extension init skipped: %s", exc)
            self._vec_enabled_val = False

    def _get_embedder(self) -> Any | None:
        if self._embedder is not None:
            return self._embedder
        if self._embedder_checked:
            return None
        self._embedder_checked = True
        try:
            explicit = os.environ.get("JARVIS_EMBEDDING_MODEL", "").strip()
            model_dir = Path(explicit) if explicit else _resolve_default_embed_dir()
            if not (model_dir / "model.safetensors").exists():
                return None
            from model2vec import StaticModel

            self._embedder = StaticModel.from_pretrained(str(model_dir))
            return self._embedder
        except Exception as exc:
            logger.debug("model2vec embedder unavailable: %s", exc)
            return None

    def _encode_texts(self, texts: list[str]) -> list[list[float]]:
        emb = self._get_embedder()
        if emb is None or not texts:
            return []
        vecs = emb.encode(texts)
        return [[float(x) for x in row] for row in vecs]

    @staticmethod
    def _serialize_vec(vec: list[float]) -> bytes:
        try:
            import sqlite_vec

            return sqlite_vec.serialize_float32(vec)
        except Exception:
            import struct

            return struct.pack(f"<{len(vec)}f", *vec)

    def _index_chunk_vectors(self, source_path: str) -> None:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT c.id, c.title, c.content
                FROM kb_chunks c
                LEFT JOIN kb_chunk_vectors v ON v.chunk_id = c.id
                WHERE c.source_path = ? AND v.chunk_id IS NULL
                """,
                (source_path,),
            ).fetchall()
        if not rows:
            return
        vecs = self._encode_texts([f"{r['title']}\n{r['content']}" for r in rows])
        if len(vecs) != len(rows):
            return
        with self._lock, self._conn:
            for row, vec in zip(rows, vecs, strict=True):
                self._conn.execute(
                    "INSERT OR REPLACE INTO kb_chunk_vectors (chunk_id, embedding) VALUES (?, ?)",
                    (int(row["id"]), self._serialize_vec(vec)),
                )

    def search_kb_chunks(self, query: str, limit: int = 5) -> list[dict[str, Any]]:
        cap = max(1, min(15, int(limit)))
        fts_hits = super().search_kb_chunks(query, limit=max(cap * 3, 10))
        with self._lock:
            has_vecs = (
                self._conn.execute("SELECT 1 FROM kb_chunk_vectors LIMIT 1").fetchone()
                is not None
            )
        if not has_vecs:
            return fts_hits[:cap]
        q_vecs = self._encode_texts([query])
        if not q_vecs:
            return fts_hits[:cap]

        q_blob = self._serialize_vec(q_vecs[0])
        vec_hits: list[dict[str, Any]] = []
        vec_queried = False
        with self._lock:
            if self._vec_enabled:
                try:
                    rows = self._conn.execute(
                        """
                        SELECT c.id, c.source_path, c.title, c.page_or_ts, c.content, c.updated_at
                        FROM kb_chunk_vectors v
                        JOIN kb_chunks c ON c.id = v.chunk_id
                        WHERE vec_distance_cosine(v.embedding, ?) <= 0.75
                        ORDER BY vec_distance_cosine(v.embedding, ?) ASC
                        LIMIT ?
                        """,
                        (q_blob, q_blob, max(cap * 3, 10)),
                    ).fetchall()
                    vec_hits = [dict(r) for r in rows]
                    vec_queried = True
                except Exception:
                    vec_hits = []
                    vec_queried = False

            if not vec_queried:
                try:
                    import numpy as np

                    q_np = np.asarray(q_vecs[0], dtype=np.float32)
                    q_norm = float(np.linalg.norm(q_np)) or 1.0
                    all_rows = self._conn.execute(
                        """
                        SELECT c.id, c.source_path, c.title, c.page_or_ts, c.content, c.updated_at, v.embedding
                        FROM kb_chunk_vectors v
                        JOIN kb_chunks c ON c.id = v.chunk_id
                        """
                    ).fetchall()
                    scored: list[tuple[float, dict[str, Any]]] = []
                    for r in all_rows:
                        v_np = np.frombuffer(r["embedding"], dtype=np.float32)
                        if v_np.size != q_np.size:
                            continue
                        sim = float(
                            np.dot(q_np, v_np)
                            / (q_norm * (float(np.linalg.norm(v_np)) or 1.0))
                        )
                        if sim < 0.25:
                            continue
                        d = dict(r)
                        d.pop("embedding", None)
                        scored.append((sim, d))
                    scored.sort(key=lambda item: -item[0])
                    vec_hits = [d for _, d in scored[: max(cap * 3, 10)]]
                except Exception:
                    vec_hits = []

        if not vec_hits:
            return fts_hits[:cap]
        if not fts_hits:
            return vec_hits[:cap]
        return reciprocal_rank_fusion([fts_hits, vec_hits], k=60, limit=cap)

    def save_memory(
        self,
        content: str,
        category: str = "general",
        source: str = "conversation",
        sync_profile: bool = True,
    ) -> int:
        mem_id = super().save_memory(
            content, category=category, source=source, sync_profile=sync_profile
        )
        cleaned = (content or "").strip()
        if mem_id > 0 and cleaned:
            try:
                with self._lock:
                    self.knowledge.store(
                        cleaned,
                        source="jarvis_memory",
                        doc_id=f"memory:{mem_id}",
                        title=f"Memory ({category})",
                        doc_type="memory",
                        metadata={"category": category, "memory_id": mem_id},
                    )
            except Exception as exc:
                logger.debug("KnowledgeStore memory mirror skipped: %s", exc)
            if category in (
                "preference",
                "project",
                "identity",
                "schedule",
                "location",
            ):
                self.record_kg_fact(
                    "user", f"has_{category}", cleaned[:120], category=category
                )
        return mem_id

    def save_note(self, title: str, body: str, tags: str = "") -> int:
        note_id = super().save_note(title, body, tags)
        try:
            with self._lock:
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
        if title.strip():
            self.record_kg_fact("user", "noted", title.strip()[:120], category="note")
        return note_id

    def backfill_knowledge_and_kg(self) -> dict[str, int]:
        """Idempotently backfill pre-v9 memories and notes into KnowledgeStore & KnowledgeGraph."""
        k_added = 0
        kg_added = 0
        try:
            with self._lock:
                k_row = self.knowledge._conn.execute(
                    "SELECT COUNT(*) FROM knowledge_chunks WHERE deleted_at IS NULL"
                ).fetchone()
                k_count = int(k_row[0]) if k_row else 0
                kg_count = int(self.kg.entity_count())
                if k_count > 0 and kg_count > 0:
                    return {"knowledge_backfilled": 0, "kg_backfilled": 0}
                mem_rows = self._conn.execute(
                    "SELECT id, content, category FROM memories ORDER BY id DESC LIMIT 200"
                ).fetchall()
                note_rows = self._conn.execute(
                    "SELECT id, title, body, tags FROM notes ORDER BY id DESC LIMIT 200"
                ).fetchall()

            for mid, content, category in mem_rows:
                cleaned = str(content or "").strip()
                cat = str(category or "general").strip()
                if not cleaned:
                    continue
                if k_count == 0:
                    try:
                        with self._lock:
                            self.knowledge.store(
                                cleaned,
                                source="jarvis_memory",
                                doc_id=f"memory:{mid}",
                                title=f"Memory ({cat})",
                                doc_type="memory",
                                metadata={"category": cat, "memory_id": int(mid)},
                            )
                        k_added += 1
                    except Exception:
                        pass
                if kg_count == 0:
                    rel = (
                        f"has_{cat}"
                        if cat
                        in ("preference", "project", "identity", "schedule", "location")
                        else "remembers"
                    )
                    self.record_kg_fact("user", rel, cleaned[:120], category=cat)
                    kg_added += 1

            for nid, title, body, tags in note_rows:
                t_clean = str(title or "").strip()
                b_clean = str(body or "").strip()
                if k_count == 0 and (b_clean or t_clean):
                    try:
                        with self._lock:
                            self.knowledge.store(
                                b_clean or t_clean,
                                source="jarvis_notes",
                                doc_id=f"note:{nid}",
                                title=t_clean or f"Note {nid}",
                                doc_type="note",
                                metadata={"tags": str(tags or ""), "note_id": int(nid)},
                            )
                        k_added += 1
                    except Exception:
                        pass
                if kg_count == 0 and t_clean:
                    self.record_kg_fact("user", "noted", t_clean[:120], category="note")
                    kg_added += 1
        except Exception as exc:
            logger.debug("Second-brain backfill skipped: %s", exc)
        return {"knowledge_backfilled": k_added, "kg_backfilled": kg_added}

    def ingest_text_to_second_brain(
        self, source_path: str, title: str, content: str, *, chunk_size: int = 700
    ) -> int:
        """Chunk text/upload cleanly and index into FTS5, vector index, and KnowledgeStore."""
        clean = (content or "").strip()
        if len(clean) < 15:
            return 0
        chunks: list[tuple[str, str]] = []
        step = max(200, chunk_size - 100)
        for idx in range(0, len(clean), step):
            piece = clean[idx : idx + chunk_size].strip()
            if len(piece) >= 15:
                chunks.append((f"chunk-{len(chunks) + 1}", piece))
            if idx + chunk_size >= len(clean):
                break
        if not chunks:
            return 0
        return self.replace_kb_chunks_for_source(source_path, title, chunks)

    def record_kg_fact(
        self, subject: str, relation: str, obj: str, *, category: str = "fact"
    ) -> None:
        """Upsert a subject-relation-object triple into OpenJarvis KnowledgeGraphMemory."""
        subj = (subject or "").strip()
        rel = (relation or "").strip()
        target = (obj or "").strip()
        if not (subj and rel and target):
            return
        try:
            from openjarvis.tools.storage.knowledge_graph import Entity, Relation

            with self._lock:
                src_id = subj.lower().replace(" ", "_")[:64]
                dst_id = f"{category}:{target.lower()[:56]}"
                if not self.kg.get_entity(src_id):
                    self.kg.add_entity(
                        Entity(
                            entity_id=src_id,
                            entity_type="person" if src_id == "user" else "concept",
                            name=subj,
                        )
                    )
                self.kg.add_entity(
                    Entity(entity_id=dst_id, entity_type=category, name=target[:120])
                )
                self.kg.add_relation(
                    Relation(source_id=src_id, target_id=dst_id, relation_type=rel)
                )
        except Exception as exc:
            logger.debug("KG fact record skipped: %s", exc)

    def replace_kb_chunks_for_source(
        self,
        source_path: str,
        title: str,
        chunks: list[tuple[Any, str]],
    ) -> int:
        with self._lock, self._conn:
            self._conn.execute(
                "DELETE FROM kb_chunk_vectors WHERE chunk_id IN (SELECT id FROM kb_chunks WHERE source_path = ?)",
                (source_path,),
            )
        count = super().replace_kb_chunks_for_source(source_path, title, chunks)
        self._index_chunk_vectors(source_path)
        try:
            with self._lock:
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
        self._index_chunk_vectors(source_path)
        try:
            with self._lock:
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
            with self._lock:
                row = self.knowledge._conn.execute(
                    "SELECT COUNT(*) FROM knowledge_chunks WHERE deleted_at IS NULL"
                ).fetchone()
                knowledge_rows = int(row[0]) if row else 0
        except Exception:
            pass
        kb_chunks_count = 0
        kb_vectors_count = 0
        kg_entities_count = 0
        kg_relations_count = 0
        try:
            with self._lock:
                r1 = self._conn.execute("SELECT COUNT(*) FROM kb_chunks").fetchone()
                r2 = self._conn.execute(
                    "SELECT COUNT(*) FROM kb_chunk_vectors"
                ).fetchone()
                kb_chunks_count = int(r1[0]) if r1 else 0
                kb_vectors_count = int(r2[0]) if r2 else 0
        except Exception:
            pass
        try:
            kg_entities_count = int(self.kg.entity_count())
            kg_relations_count = int(self.kg.relation_count())
        except Exception:
            pass
        return {
            "openjarvis_rust": RUST_AVAILABLE,
            "knowledge_chunks": knowledge_rows,
            "kb_chunks": kb_chunks_count,
            "kb_vectors": kb_vectors_count,
            "kg_entities": kg_entities_count,
            "kg_relations": kg_relations_count,
            "pending_approvals": pending_approvals,
            "jarvis_db": str(self.db_path),
            "profile_path": str(self.profile_path),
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
