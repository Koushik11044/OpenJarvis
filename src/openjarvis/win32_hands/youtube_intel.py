"""YouTube Video & Lecture Intelligence: extracts timestamped transcripts, metadata, and study notes."""

from __future__ import annotations

import asyncio
import html
import json
import logging
import re
import xml.etree.ElementTree as ET
from typing import Any

import httpx

from openjarvis.win32_hands.browser import resolve_top_youtube_video
from openjarvis.win32_hands.chrome_bridge import ChromeBridgeHub
from openjarvis.win32_hands.permissions import PermissionTier, ToolRegistry

logger = logging.getLogger("jarvis.youtube_intel")

_YT_ID_RE = re.compile(r"(?:v=|youtu\.be/|/embed/|/shorts/)([A-Za-z0-9_-]{11})")
_PLAYER_RESP_RE = re.compile(
    r"ytInitialPlayerResponse\s*=\s*(\{.+?\})\s*;\s*(?:var\s|</script>)",
    re.S,
)


def extract_video_id(url_or_id: str) -> str | None:
    s = url_or_id.strip()
    if re.fullmatch(r"[A-Za-z0-9_-]{11}", s):
        return s
    m = _YT_ID_RE.search(s)
    return m.group(1) if m else None


def _fmt_mmss(seconds_float: float) -> str:
    total = max(0, int(seconds_float))
    hrs, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    return f"{hrs}:{mins:02d}:{secs:02d}" if hrs else f"{mins:02d}:{secs:02d}"


def parse_caption_xml(xml_text: str, max_chars: int = 16000) -> str:
    """Convert YouTube timedtext XML (`<text start='...'>` or `<p t='...'>`) into `[MM:SS] ...` lines."""
    root = ET.fromstring(xml_text)
    lines: list[str] = []
    char_count = 0

    for elem in root.iter():
        if elem.tag not in ("text", "p"):
            continue
        raw = "".join(elem.itertext()).strip()
        if not raw:
            continue
        cleaned = re.sub(r"\s+", " ", html.unescape(raw)).strip()
        if not cleaned:
            continue
        if "start" in elem.attrib:
            ts = _fmt_mmss(float(elem.attrib["start"]))
        elif "t" in elem.attrib:
            ts = _fmt_mmss(float(elem.attrib["t"]) / 1000.0)
        else:
            ts = "00:00"
        entry = f"[{ts}] {cleaned}"
        lines.append(entry)
        char_count += len(entry) + 1
        if char_count >= max_chars:
            break

    return "\n".join(lines)[:max_chars]


def _ytdlp_fallback_meta(watch_url: str) -> dict[str, Any]:
    try:
        import yt_dlp

        opts = {
            "quiet": True,
            "no_warnings": True,
            "skip_download": True,
            "writesubtitles": True,
            "writeautomaticsub": True,
        }
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(watch_url, download=False) or {}
        if not isinstance(info, dict):
            return {}
        cap_url = ""
        for bucket_key in ("subtitles", "automatic_captions"):
            tracks = info.get(bucket_key) or {}
            if not isinstance(tracks, dict) or not tracks:
                continue
            lang = next(
                (k for k in tracks if str(k).startswith("en")), next(iter(tracks))
            )
            for fmt in tracks.get(lang) or []:
                if (
                    isinstance(fmt, dict)
                    and fmt.get("ext") in ("srv1", "ttml", "xml")
                    and fmt.get("url")
                ):
                    cap_url = str(fmt["url"])
                    break
            if cap_url:
                break
        return {
            "title": str(info.get("title") or ""),
            "author": str(info.get("uploader") or info.get("channel") or ""),
            "length_sec": int(info.get("duration") or 0),
            "description": str(info.get("description") or "")[:2500],
            "cap_url": cap_url,
        }
    except Exception:
        return {}


async def fetch_youtube_transcript_and_meta(
    video_id: str, max_chars: int = 16000
) -> dict[str, Any]:
    watch_url = f"https://www.youtube.com/watch?v={video_id}"
    async with httpx.AsyncClient(
        timeout=15.0,
        follow_redirects=True,
        headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            "Accept-Language": "en-US,en;q=0.9",
        },
    ) as client:
        page_resp = await client.get(watch_url)
        page_resp.raise_for_status()

        m = _PLAYER_RESP_RE.search(page_resp.text)
        player_data: dict[str, Any] = {}
        if m:
            try:
                player_data = json.loads(m.group(1))
            except Exception:
                player_data = {}

        details = player_data.get("videoDetails") or {}
        title = details.get("title") or ""
        author = details.get("author") or ""
        length_sec = int(details.get("lengthSeconds") or 0)
        short_desc = (details.get("shortDescription") or "")[:2500]

        tracks = (
            (player_data.get("captions") or {}).get("playerCaptionsTracklistRenderer")
            or {}
        ).get("captionTracks") or []
        transcript_text = ""
        if tracks:
            # Prefer English track if available, else first available caption track
            en_tracks = [
                t for t in tracks if str(t.get("languageCode", "")).startswith("en")
            ]
            chosen = en_tracks[0] if en_tracks else tracks[0]
            base_url = chosen.get("baseUrl", "")
            if base_url:
                cap_resp = await client.get(base_url)
                if cap_resp.status_code == 200 and cap_resp.text.strip().startswith(
                    "<"
                ):
                    try:
                        transcript_text = parse_caption_xml(
                            cap_resp.text, max_chars=max_chars
                        )
                    except Exception as exc:
                        logger.debug("Caption XML parse fallback: %s", exc)

        if not transcript_text:
            fb = await asyncio.to_thread(_ytdlp_fallback_meta, watch_url)
            if fb:
                title = title or fb.get("title", "")
                author = author or fb.get("author", "")
                length_sec = length_sec or int(fb.get("length_sec") or 0)
                short_desc = short_desc or fb.get("description", "")
                if fb.get("cap_url"):
                    try:
                        async with httpx.AsyncClient(
                            timeout=12.0, follow_redirects=True
                        ) as fb_client:
                            cap_resp = await fb_client.get(fb["cap_url"])
                        if (
                            cap_resp.status_code == 200
                            and cap_resp.text.strip().startswith("<")
                        ):
                            transcript_text = parse_caption_xml(
                                cap_resp.text, max_chars=max_chars
                            )
                    except Exception:
                        pass

        return {
            "ok": True,
            "video_id": video_id,
            "url": watch_url,
            "title": title,
            "channel": author,
            "duration": _fmt_mmss(length_sec) if length_sec else "unknown",
            "has_transcript": bool(transcript_text),
            "transcript": transcript_text
            or "(No closed captions available; using video description below)",
            "description": short_desc if not transcript_text else short_desc[:600],
        }


def register_youtube_intel_tools(
    registry: ToolRegistry, chrome_hub: ChromeBridgeHub
) -> None:
    """Register `summarize_youtube_video` for lectures, tutorials, and video analysis."""

    @registry.register(
        name="summarize_youtube_video",
        description=(
            "Extract the timestamped transcript and metadata of a YouTube video (by URL, search query, or 'active' "
            "for the YouTube tab currently open in Chrome) so you can summarize lectures, create flashcards, or find timestamps."
        ),
        parameters={
            "type": "object",
            "properties": {
                "url_or_query": {
                    "type": "string",
                    "description": "YouTube URL, video ID, topic search query, or 'active' to inspect the open Chrome YouTube tab.",
                },
            },
            "required": ["url_or_query"],
        },
        tier=PermissionTier.AUTO_READ,
    )
    async def summarize_youtube_video(url_or_query: str = "active") -> dict[str, Any]:
        target = (url_or_query or "active").strip()
        vid = extract_video_id(target)

        if not vid and target.lower() in ("active", "current", "open", "this"):
            if chrome_hub.is_connected:
                tabs_resp = await chrome_hub.call("list_tabs")
                items = list(tabs_resp.get("items") or [])
                items.sort(key=lambda t: 0 if t.get("active") else 1)
                for t in items:
                    cand_id = extract_video_id(str(t.get("url", "")))
                    if cand_id:
                        vid = cand_id
                        break
            if not vid:
                return {
                    "ok": False,
                    "error": "No active YouTube watch tab found in Chrome (or Chrome extension bridge is disconnected).",
                }

        if not vid:
            resolved = await resolve_top_youtube_video(target)
            if resolved:
                vid, _ = resolved

        if not vid:
            return {
                "ok": False,
                "error": f"Could not resolve a YouTube video for '{target}'.",
            }

        return await fetch_youtube_transcript_and_meta(vid)
