"""Local 'Second Brain' Document & Lecture RAG over SQLite FTS5 (BM25, 0 MB Heavy ML Weights)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from openjarvis.win32_hands.bus import EventBus
from openjarvis.win32_hands.documents import extract_document_text, resolve_user_file
from openjarvis.win32_hands.memory_store import MemoryStore
from openjarvis.win32_hands.permissions import PermissionTier, ToolRegistry

_INDEXABLE_EXTS = {".pdf", ".docx", ".md", ".txt", ".py", ".js", ".ts", ".csv", ".json"}


def _split_sliding_chunks(
    text: str, prefix: str, chunk_chars: int = 900, overlap: int = 120
) -> list[tuple[str, str]]:
    clean = text.strip()
    if not clean:
        return []
    if len(clean) <= chunk_chars:
        return [(prefix, clean)]
    out: list[tuple[str, str]] = []
    start = 0
    part = 1
    while start < len(clean) and part <= 80:
        piece = clean[start : start + chunk_chars].strip()
        if piece:
            label = f"{prefix} (pt.{part})" if part > 1 else prefix
            out.append((label, piece))
        if start + chunk_chars >= len(clean):
            break
        start += max(200, chunk_chars - overlap)
        part += 1
    return out


def chunk_file_for_second_brain(file_path: Path) -> list[tuple[str, str]]:
    """Extract page-cited or section-cited chunks for SQLite FTS5 BM25 retrieval."""
    ext = file_path.suffix.lower()
    if ext == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(file_path))
        chunks: list[tuple[str, str]] = []
        for idx, page in enumerate(reader.pages[:80]):
            ptxt = (page.extract_text() or "").strip()
            if ptxt:
                chunks.extend(_split_sliding_chunks(ptxt, f"Page {idx + 1}"))
        return chunks

    doc = extract_document_text(file_path, max_pages=40, max_chars=60000)
    body = str(doc.get("content") or "")
    return _split_sliding_chunks(body, "Section 1")


def index_target_sync(raw_target: str, store: MemoryStore) -> dict[str, Any]:
    cand = Path(raw_target.strip().strip('"')).expanduser()
    if not cand.exists():
        resolved = resolve_user_file(raw_target)
        if resolved is None:
            return {"ok": False, "error": f"Path not found: '{raw_target}'."}
        cand = resolved

    cand = cand.resolve()
    files_to_index: list[Path] = []
    if cand.is_file():
        files_to_index.append(cand)
    else:
        for fp in cand.rglob("*"):
            if (
                fp.is_file()
                and fp.suffix.lower() in _INDEXABLE_EXTS
                and not any(
                    p in fp.parts
                    for p in (".git", ".venv", "node_modules", "__pycache__")
                )
            ):
                files_to_index.append(fp)
            if len(files_to_index) >= 60:
                break

    indexed_files = 0
    total_chunks = 0
    for fp in files_to_index:
        try:
            chunks = chunk_file_for_second_brain(fp)
            if chunks:
                total_chunks += store.replace_kb_chunks_for_source(
                    str(fp), fp.name, chunks
                )
                indexed_files += 1
        except Exception:
            continue

    return {
        "ok": True,
        "target": str(cand),
        "files_indexed": indexed_files,
        "chunks_indexed": total_chunks,
    }


def register_second_brain_tools(
    registry: ToolRegistry, store: MemoryStore, bus: EventBus
) -> None:
    """Register local PDF/Notes/Lecture Second-Brain indexing & cited BM25 search tools."""

    @registry.register(
        name="index_second_brain",
        description=(
            "Index a local PDF, DOCX, Markdown note, or entire study/project folder into JARVIS's local "
            "Second-Brain knowledge base for instant page-cited retrieval."
        ),
        parameters={
            "type": "object",
            "properties": {
                "path_or_folder": {
                    "type": "string",
                    "description": "File path, filename, or folder path to index (e.g. 'Documents', 'OS_Notes.pdf').",
                }
            },
            "required": ["path_or_folder"],
        },
        tier=PermissionTier.AUTO_SAFE,
    )
    async def index_second_brain(path_or_folder: str) -> dict[str, Any]:
        return await asyncio.to_thread(index_target_sync, path_or_folder, store)

    @registry.register(
        name="query_second_brain",
        description=(
            "Search across all indexed PDFs, notes, documents, and saved lecture/meeting transcripts in the local "
            "Second Brain, returning BM25-ranked passages with exact file & page/timestamp citations."
        ),
        parameters={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Concept, question, or keywords to retrieve.",
                },
                "limit": {
                    "type": "integer",
                    "description": "Max cited passages to return (default 5).",
                },
            },
            "required": ["query"],
        },
        tier=PermissionTier.AUTO_READ,
    )
    async def query_second_brain(query: str, limit: int = 5) -> dict[str, Any]:
        hits = store.search_kb_chunks(query, limit=limit)
        if hits:
            top_path = hits[0].get("source_path", "")
            if top_path and Path(top_path).exists():
                await bus.emit(
                    "rich_card",
                    card_type="file",
                    data={"path": top_path, "name": Path(top_path).name},
                )
        return {
            "count": len(hits),
            "citations": [
                {
                    "title": h["title"],
                    "location": h["page_or_ts"],
                    "source_path": h["source_path"],
                    "excerpt": h["content"],
                }
                for h in hits
            ],
        }
