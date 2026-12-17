"""Local Document, PDF, DOCX & Source-Code Reader for study, research, and debugging."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import time
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any

from openjarvis.win32_hands.permissions import PermissionTier, ToolRegistry

_SEARCH_DIRS = ("Desktop", "Downloads", "Documents")
_SKIP_SCAN_DIRS = {
    ".git",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    "AppData",
    "browser-profile",
}
_INDEX_CACHE: tuple[float, list[Path]] = (0.0, [])


def _get_local_index(extra_roots: list[Path] | None = None) -> list[Path]:
    """Build or reuse a 60s shallow-depth (<=3) index across Desktop, Downloads & Documents (<10ms, 0 tokens)."""
    global _INDEX_CACHE
    now = time.monotonic()
    if not extra_roots and (now - _INDEX_CACHE[0]) < 60.0 and _INDEX_CACHE[1]:
        return _INDEX_CACHE[1]

    home = Path.home()
    roots: list[Path] = []
    if extra_roots:
        roots.extend(extra_roots)
    roots.extend(home / d for d in _SEARCH_DIRS)

    entries: list[Path] = []
    seen: set[str] = set()
    for root in roots:
        if not root.exists():
            continue
        root_resolved = root.resolve()
        root_depth = len(root_resolved.parts)
        root_count = 0
        for dirpath, dirnames, filenames in os.walk(root_resolved):
            cur = Path(dirpath)
            rel_depth = len(cur.parts) - root_depth
            if rel_depth >= 3:
                dirnames[:] = []
            else:
                dirnames[:] = [
                    d
                    for d in dirnames
                    if d not in _SKIP_SCAN_DIRS and not d.startswith(".")
                ]
            for d in dirnames:
                dp = cur / d
                key = str(dp).lower()
                if key not in seen:
                    seen.add(key)
                    entries.append(dp)
                    root_count += 1
            for fn in filenames:
                fp = cur / fn
                key = str(fp).lower()
                if key not in seen:
                    seen.add(key)
                    entries.append(fp)
                    root_count += 1
            if root_count >= 1600:
                break

    if not extra_roots:
        _INDEX_CACHE = (now, entries)
    return entries


def fuzzy_find_local_paths(
    query: str,
    *,
    include_folders: bool = True,
    extra_roots: list[Path] | None = None,
    limit: int = 5,
) -> list[Path]:
    """Rank local files/folders against a natural query like 'lecture 4 pdf' or 'resume'."""
    direct = Path(query.strip().strip('"').strip("'")).expanduser()
    if direct.exists():
        return [direct.resolve()]

    raw_q = query.lower().strip()
    tokens = [
        t
        for t in re.findall(r"[a-z0-9]+", raw_q)
        if t not in {"my", "the", "file", "folder", "open", "please"}
    ]
    if not tokens:
        return []

    scored: list[tuple[float, Path]] = []
    for p in _get_local_index(extra_roots=extra_roots):
        if not include_folders and p.is_dir():
            continue
        name_low = p.name.lower()
        stem_low = p.stem.lower()
        ext_low = p.suffix.lower().lstrip(".")

        score = 0.0
        if raw_q in (name_low, stem_low):
            score += 120.0
        elif stem_low.startswith(raw_q) or name_low.startswith(raw_q):
            score += 85.0
        elif raw_q in name_low:
            score += 65.0

        matched_tokens = 0
        for tok in tokens:
            if tok == ext_low:
                score += 22.0
                matched_tokens += 1
            elif tok in stem_low:
                score += 28.0
                matched_tokens += 1
            elif tok in str(p.parent).lower():
                score += 8.0
                matched_tokens += 1

        if matched_tokens == len(tokens):
            score += 35.0
        if score >= 28.0:
            scored.append((score, p))

    scored.sort(key=lambda item: item[0], reverse=True)
    return [p for _, p in scored[:limit]]


def resolve_user_file(raw_path: str) -> Path | None:
    """Resolve an exact path or locate a matching filename inside Downloads/Documents/Desktop."""
    candidate = Path(raw_path.strip().strip('"').strip("'")).expanduser()
    if candidate.exists() and candidate.is_file():
        return candidate.resolve()

    needle = candidate.name.lower()
    if not needle:
        return None
    home = Path.home()
    for folder in _SEARCH_DIRS:
        root = home / folder
        if not root.exists():
            continue
        direct = root / candidate.name
        if direct.exists() and direct.is_file():
            return direct.resolve()
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [
                d
                for d in dirnames
                if d not in _SKIP_SCAN_DIRS and not d.startswith(".")
            ]
            for fn in filenames:
                if fn.lower() == needle:
                    return (Path(dirpath) / fn).resolve()
    return None


_RICH_MARKITDOWN_EXTS = frozenset(
    {".pptx", ".xlsx", ".xls", ".html", ".htm", ".epub", ".rtf"}
)


def _extract_with_markitdown(file_path: Path) -> str:
    try:
        from markitdown import MarkItDown

        res = MarkItDown().convert(str(file_path))
        return (getattr(res, "text_content", "") or "").strip()
    except Exception:
        return ""


def extract_document_text(
    file_path: Path,
    *,
    start_page: int = 1,
    max_pages: int = 12,
    max_chars: int = 18000,
) -> dict[str, Any]:
    """Extract clean text from PDF, DOCX, Markdown, data, or source-code files."""
    ext = file_path.suffix.lower()

    if ext == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(file_path))
        total = len(reader.pages)
        first_idx = max(0, int(start_page) - 1)
        last_idx = min(total, first_idx + max(1, min(30, int(max_pages))))
        chunks: list[str] = []
        for idx in range(first_idx, last_idx):
            page_txt = (reader.pages[idx].extract_text() or "").strip()
            if page_txt:
                chunks.append(f"--- Page {idx + 1} ---\n{page_txt}")
        joined = "\n\n".join(chunks)[:max_chars]
        if not joined:
            joined = _extract_with_markitdown(file_path)[:max_chars]
        return {
            "ok": True,
            "path": str(file_path),
            "format": "pdf",
            "total_pages": total,
            "pages_read": f"{first_idx + 1}-{last_idx}" if total else "0",
            "content": joined,
        }

    if ext == ".docx":
        paragraphs: list[str] = []
        with zipfile.ZipFile(file_path, "r") as zf:
            xml_bytes = zf.read("word/document.xml")
        root = ET.fromstring(xml_bytes)
        for p in root.iter(
            "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}p"
        ):
            texts = [
                t.text
                for t in p.iter(
                    "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}t"
                )
                if t.text
            ]
            if texts:
                paragraphs.append("".join(texts))
        joined = "\n".join(paragraphs)[:max_chars]
        if not joined:
            joined = _extract_with_markitdown(file_path)[:max_chars]
        return {
            "ok": True,
            "path": str(file_path),
            "format": "docx",
            "paragraphs": len(paragraphs),
            "content": joined,
        }

    if ext in _RICH_MARKITDOWN_EXTS:
        md_text = _extract_with_markitdown(file_path)
        if md_text:
            return {
                "ok": True,
                "path": str(file_path),
                "format": ext.lstrip(".") or "document",
                "total_chars": len(md_text),
                "content": md_text[:max_chars],
            }

    raw_text = file_path.read_text(encoding="utf-8", errors="replace")
    return {
        "ok": True,
        "path": str(file_path),
        "format": ext.lstrip(".") or "text",
        "total_chars": len(raw_text),
        "content": raw_text[:max_chars],
    }


def register_document_tools(registry: ToolRegistry) -> None:
    """Register local PDF, DOCX, Markdown, and source-file reading tools."""

    @registry.register(
        name="read_local_document",
        description=(
            "Read and extract text from a local PDF, Word (.docx), Markdown, text, CSV, log, or source-code file. "
            "Accepts either a full path or a filename in Downloads/Documents/Desktop."
        ),
        parameters={
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Full file path or filename (e.g. 'lecture4.pdf' or 'C:\\Users\\...\\notes.md').",
                },
                "start_page": {
                    "type": "integer",
                    "description": "Starting PDF page number (1-indexed, default 1).",
                },
                "max_pages": {
                    "type": "integer",
                    "description": "Max PDF pages to extract in one call (default 12, max 30).",
                },
            },
            "required": ["path"],
        },
        tier=PermissionTier.AUTO_READ,
    )
    def read_local_document(
        path: str, start_page: int = 1, max_pages: int = 12
    ) -> dict[str, Any]:
        resolved = resolve_user_file(path)
        if not resolved:
            return {
                "ok": False,
                "error": f"Could not find file '{path}' directly or in Downloads/Documents/Desktop.",
            }
        return extract_document_text(
            resolved, start_page=start_page, max_pages=max_pages
        )

    @registry.register(
        name="find_and_open_local",
        description=(
            "Fuzzy-find a file or project folder on the user's PC (Desktop, Downloads, Documents) by partial name "
            "(e.g. 'resume', 'lecture 4 pdf', 'JARVIS') and either open it directly ('open') or extract & read its contents ('read')."
        ),
        parameters={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Natural file or folder name query (e.g. 'resume pdf', 'OS notes', 'JARVIS').",
                },
                "action": {
                    "type": "string",
                    "enum": ["open", "read"],
                    "description": "'open' launches the matched file/folder directly; 'read' extracts its text to summarize/analyze.",
                },
                "open_with": {
                    "type": "string",
                    "enum": ["default", "code", "explorer"],
                    "description": "Optional app override when action='open' ('code' opens in VS Code).",
                },
            },
            "required": ["query"],
        },
        tier=PermissionTier.AUTO_SAFE,
    )
    def find_and_open_local(
        query: str, action: str = "open", open_with: str = "default"
    ) -> dict[str, Any]:
        matches = fuzzy_find_local_paths(
            query, include_folders=(action != "read"), limit=4
        )
        if not matches:
            return {
                "ok": False,
                "error": f"No matching file or folder found for '{query}' in Desktop, Downloads, or Documents.",
            }

        best = matches[0]
        alts = [str(m) for m in matches[1:]]

        if action == "read":
            if best.is_dir():
                children = [c.name for c in list(best.iterdir())[:30]]
                return {
                    "ok": True,
                    "path": str(best),
                    "type": "folder",
                    "items": children,
                }
            extracted = extract_document_text(best)
            extracted["alternatives"] = alts
            return extracted

        if open_with == "code":
            code_exe = shutil.which("code") or shutil.which("code.cmd")
            if code_exe:
                subprocess.Popen([code_exe, str(best)], shell=False)  # noqa: S603
                return {
                    "ok": True,
                    "opened": str(best),
                    "app": "code",
                    "alternatives": alts,
                }

        if open_with == "explorer" or best.is_dir():
            subprocess.Popen(["explorer.exe", str(best)], shell=False)  # noqa: S603
            return {
                "ok": True,
                "opened": str(best),
                "app": "explorer",
                "alternatives": alts,
            }

        os.startfile(str(best))  # noqa: S606
        return {"ok": True, "opened": str(best), "app": "default", "alternatives": alts}
