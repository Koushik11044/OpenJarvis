"""HUD v8 + Chrome Extension + OpenJarvis Ecosystem FastAPI Bridge Router."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import os
import re
import shutil
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import mss
import psutil
import pyperclip
from fastapi import APIRouter, HTTPException, Request, WebSocket, WebSocketDisconnect
from PIL import Image
from pydantic import BaseModel

from openjarvis._rust_bridge import RUST_AVAILABLE
from openjarvis.agents import AgentRegistry
from openjarvis.win32_hands.browser import launch_in_browser
from openjarvis.win32_hands.config import MCP_CONFIG_PATH, ROOT_DIR, UPLOADS_DIR
from openjarvis.win32_hands.desktop_agent import safe_copy_selection_sync
from openjarvis.win32_hands.documents import extract_document_text
from openjarvis.win32_hands.open_interpreter import count_custom_skills

logger = logging.getLogger("jarvis.hud_bridge")
_SAFE_UPLOAD_RE = re.compile(r"[^A-Za-z0-9._-]+")
_MAX_UPLOAD_BYTES = 25 * 1024 * 1024
_MAX_UPLOAD_B64_CHARS = 35_000_000
_BLOCKED_OPEN_EXTS = frozenset(
    {
        ".exe",
        ".bat",
        ".cmd",
        ".ps1",
        ".psm1",
        ".py",
        ".pyw",
        ".jar",
        ".url",
        ".docm",
        ".xlsm",
        ".iso",
        ".vbs",
        ".vbe",
        ".js",
        ".jse",
        ".wsf",
        ".wsh",
        ".hta",
        ".msi",
        ".msp",
        ".scr",
        ".com",
        ".reg",
        ".cpl",
        ".msc",
        ".lnk",
    }
)
_ALLOWED_WS_HOSTS = frozenset({"127.0.0.1", "localhost", "tauri.localhost"})
_VALID_TTS_PROVIDERS = frozenset({"winrt", "edge", "sherpa", "kokoro", "hybrid"})
_TELEMETRY_TTL_SECONDS = 12.0


def _reload_engines_from_env(st: Any) -> None:
    for eng in (
        getattr(st, "oj_engine", None),
        getattr(getattr(st.orchestrator, "llm", None), "_engine", None),
    ):
        if eng is not None and hasattr(eng, "reload_from_env"):
            eng.reload_from_env()


def _read_token_stats(st: Any) -> dict[str, Any]:
    llm = getattr(getattr(st, "orchestrator", None), "llm", None)
    for candidate in (
        llm,
        getattr(llm, "_engine", None),
        getattr(st, "oj_engine", None),
    ):
        if candidate is None:
            continue
        fn = getattr(candidate, "get_token_stats", None)
        if callable(fn):
            try:
                stats = fn()
                if isinstance(stats, dict):
                    return stats
            except Exception:
                pass
    return {
        "cloud_tokens_used": 0,
        "local_tokens_saved": 0,
        "provider_requests": {},
        "active_cooldowns": {},
    }


def _read_telemetry_slow_stats(store: Any, trace_store: Any) -> dict[str, Any]:
    knowledge_chunks = 0
    pending_oj = 0
    if hasattr(store, "get_ecosystem_summary"):
        try:
            eco = store.get_ecosystem_summary()
            knowledge_chunks = int(eco.get("knowledge_chunks", 0))
            pending_oj = len(eco.get("pending_approvals", []))
        except Exception:
            pass
    traces_count = 0
    if trace_store is not None:
        try:
            traces_count = int(trace_store.count())
        except Exception:
            pass
    return {
        "knowledge_chunks": knowledge_chunks,
        "pending_approvals_count": pending_oj,
        "traces_count": traces_count,
        "custom_skills": count_custom_skills(),
    }


def _local_llm_dirs() -> list[Path]:
    raw_dirs: list[Path] = []
    models_dir = os.environ.get("JARVIS_MODELS_DIR", "").strip()
    if models_dir:
        raw_dirs.append(Path(models_dir) / "llm")
    stack_dir = os.environ.get("JARVIS_STACK_DIR", "").strip()
    if stack_dir:
        raw_dirs.append(Path(stack_dir) / "models" / "llm")
    raw_dirs.append(ROOT_DIR / "local-stack" / "models" / "llm")
    raw_dirs.append(Path(r"E:\jarvis-stack\models\llm"))
    seen: set[str] = set()
    unique: list[Path] = []
    for d in raw_dirs:
        key = str(d).lower()
        if key not in seen:
            seen.add(key)
            unique.append(d)
    return unique


def _collect_doctor_io_checks() -> tuple[dict[str, bool], list[str], list[str], bool]:
    voice_caps: dict[str, bool] = {}
    try:
        from openjarvis.voice_desktop.sherpa_runtime import is_sherpa_available

        voice_caps = is_sherpa_available()
    except Exception:
        voice_caps = {}

    gguf_names: list[str] = []
    seen_ggufs: set[str] = set()
    for gguf_dir in _local_llm_dirs():
        if not gguf_dir.is_dir():
            continue
        for p in sorted(gguf_dir.glob("*.gguf")):
            if p.name.lower() not in seen_ggufs:
                seen_ggufs.add(p.name.lower())
                gguf_names.append(p.name)

    drives: list[str] = []
    for drv in (Path(__file__).anchor, "C:\\"):
        if drv and drv.upper() not in {d.upper() for d in drives}:
            drives.append(drv)

    disk_parts: list[str] = []
    disk_ok = True
    for drv in drives:
        if Path(drv).exists():
            try:
                free_gb = round(shutil.disk_usage(drv).free / (1024**3), 1)
                if drv.upper().startswith("C") and free_gb < 5.0:
                    disk_ok = False
                disk_parts.append(f"{drv[:2]} {free_gb} GB free")
            except Exception:
                pass
    return voice_caps, gguf_names, disk_parts, disk_ok


def _is_allowed_ws_origin(ws: WebSocket, *, extension_only: bool = False) -> bool:
    origin = (ws.headers.get("origin") or "").strip()
    if not origin:
        # Browsers always send an Origin header on cross-origin WebSocket upgrades;
        # empty Origin only happens for non-browser local clients (gated by CHROME_BRIDGE_TOKEN when set).
        return True
    if origin.lower() == "null":
        return False
    parsed = urlparse(origin)
    scheme = (parsed.scheme or "").lower()
    if scheme == "chrome-extension":
        allowed_id = os.environ.get("CHROME_EXTENSION_ID", "").strip()
        if allowed_id:
            return parsed.netloc == allowed_id
        return bool(parsed.netloc)
    if extension_only:
        return False
    if scheme == "file":
        return parsed.netloc in ("", "localhost")
    host = (parsed.hostname or "").lower()
    return scheme in ("http", "https", "tauri") and host in _ALLOWED_WS_HOSTS


def _spawn_bg(state: Any, coro: Any) -> asyncio.Task[Any]:
    tasks: set[asyncio.Task[Any]] | None = getattr(state, "_bg_tasks", None)
    if tasks is None:
        tasks = set()
        state._bg_tasks = tasks
    task = asyncio.create_task(coro)
    tasks.add(task)

    def _on_done(done: asyncio.Task[Any]) -> None:
        tasks.discard(done)
        if not done.cancelled():
            exc = done.exception()
            if exc is not None:
                logger.warning("Background task failed: %s", exc)

    task.add_done_callback(_on_done)
    return task


class ChatRequest(BaseModel):
    text: str = ""
    channel: str = "hud"
    session_id: str = "default"
    speak_reply: bool = True
    image_base64: str | None = None
    image_mime: str = "image/png"
    file_name: str | None = None
    file_base64: str | None = None


class ApprovalPayload(BaseModel):
    approval_id: str
    approved: bool


class RuntimePatch(BaseModel):
    dnd_enabled: bool | None = None
    tts_enabled: bool | None = None
    wake_word_enabled: bool | None = None
    wake_chime_enabled: bool | None = None
    auto_duck_audio: bool | None = None
    hud_opacity: int | None = None
    edge_halo_enabled: bool | None = None
    ui_sound_enabled: bool | None = None
    hud_theme: str | None = None
    hold_key_enabled: bool | None = None
    ambient_autohide: bool | None = None
    ambient_sleep_seconds: float | None = None
    obsidian_vault_path: str | None = None
    agent_mode: str | None = None
    tts_provider: str | None = None
    offline_mode: bool | None = None
    eco_unlimited_mode: bool | None = None
    llm_provider: str | None = None
    ollama_model: str | None = None


class RewritePayload(BaseModel):
    instruction: str = (
        "Polish grammar, clarity, and flow while preserving exact intent."
    )


class SettingsUpdate(BaseModel):
    updates: dict[str, str] = {}
    windows_startup_enabled: bool | None = None


class AppNoteAddPayload(BaseModel):
    app_name: str
    note: str


class TimerCancelPayload(BaseModel):
    timer_id: int


class TimerSnoozePayload(BaseModel):
    timer_id: int | None = None
    minutes: int = 10


class RetranscribePayload(BaseModel):
    session_id: int


class LassoVisionPayload(BaseModel):
    left: int = 0
    top: int = 0
    width: int = 320
    height: int = 240
    prompt: str = ""
    image_base64: str | None = None


class MediaQuickPayload(BaseModel):
    action: str
    tab_query: str = "YouTube"


class FileActionPayload(BaseModel):
    path: str
    action: str = "open"


class ChromeLinkPayload(BaseModel):
    open_browser: bool = True


class AgentModePayload(BaseModel):
    agent_mode: str


class ConnectorSyncPayload(BaseModel):
    obsidian_vault_path: str | None = None


class ApprovalDecidePayload(BaseModel):
    action_id: str
    approved: bool
    remember: bool = False


class TtsPreviewPayload(BaseModel):
    text: str = "All systems nominal, Sir. J.A.R.V.I.S. audio calibration complete."
    tts_provider: str | None = None
    tts_voice: str | None = None
    tts_rate: str | None = None


class MemoryIndexFolderPayload(BaseModel):
    folder_path: str


class AutomationRunPayload(BaseModel):
    name: str


class McpTogglePayload(BaseModel):
    name: str
    enabled: bool


class LocalModelSelectPayload(BaseModel):
    path: str


def _unpack_attachments(
    req: ChatRequest, store: Any | None = None
) -> tuple[bytes | None, str, str]:
    img_bytes: bytes | None = None
    img_mime = req.image_mime or "image/png"
    att_context = ""

    if req.image_base64:
        raw_b64 = req.image_base64.split(",", 1)[-1]
        if len(raw_b64) > _MAX_UPLOAD_B64_CHARS:
            raise ValueError(
                f"Image attachment exceeds {_MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit"
            )
        img_bytes = base64.b64decode(raw_b64)
        if len(img_bytes) > _MAX_UPLOAD_BYTES:
            raise ValueError(
                f"Image attachment exceeds {_MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit"
            )

    if req.file_name and req.file_base64:
        safe_name = (
            _SAFE_UPLOAD_RE.sub("_", Path(req.file_name).name).lstrip("._")
            or "upload.bin"
        )
        raw_b64_file = req.file_base64.split(",", 1)[-1]
        if len(raw_b64_file) > _MAX_UPLOAD_B64_CHARS:
            raise ValueError(
                f"Attachment '{safe_name}' exceeds {_MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit"
            )
        raw_file = base64.b64decode(raw_b64_file)
        if len(raw_file) > _MAX_UPLOAD_BYTES:
            raise ValueError(
                f"Attachment '{safe_name}' exceeds {_MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit"
            )
        UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
        uploads_root = UPLOADS_DIR.resolve()
        dest = (uploads_root / safe_name).resolve()
        if uploads_root not in dest.parents:
            raise ValueError("Invalid attachment filename")
        dest.write_bytes(raw_file)
        try:
            doc_info = extract_document_text(dest)
            content = str(doc_info.get("content", "") or "")
            att_context = f"Saved file: {dest}\n{content}"
            if (
                content
                and store is not None
                and hasattr(store, "ingest_text_to_second_brain")
            ):
                try:
                    store.ingest_text_to_second_brain(str(dest), safe_name, content)
                except Exception:
                    pass
        except Exception as exc:
            att_context = f"Saved file: {dest} (binary or unreadable text: {exc})"

    return img_bytes, img_mime, att_context


def create_hud_bridge_router() -> APIRouter:
    """Create APIRouter exposing all JARVIS v8 HUD + Chrome + OpenJarvis ecosystem endpoints."""
    router = APIRouter()
    telemetry_cache: dict[tuple[int, int], tuple[float, dict[str, Any]]] = {}

    def _invalidate_telemetry_cache() -> None:
        telemetry_cache.clear()

    @router.get("/api/health")
    async def health(request: Request) -> dict[str, Any]:
        st = request.app.state
        return {
            "ok": True,
            "tools": len(st.registry.all_tools()),
            "chrome_linked": st.chrome_hub.is_connected,
            "openjarvis_integrated": True,
            "openjarvis_rust": RUST_AVAILABLE,
            "agent_mode": getattr(st.orchestrator, "agent_mode", "jarvis_desktop"),
            "agents_count": len(AgentRegistry.keys()),
        }

    @router.get("/api/telemetry")
    async def get_telemetry(
        request: Request, probe_ollama: bool = False
    ) -> dict[str, Any]:
        st = request.app.state
        cfg = st.desktop_config
        vm = psutil.virtual_memory()
        batt = None
        try:
            batt = psutil.sensors_battery()
        except Exception:
            batt = None

        trace_store = getattr(st, "trace_store", None)
        cache_key = (id(st.store), id(trace_store))
        now = time.monotonic()
        cached = telemetry_cache.get(cache_key)
        if cached is not None and (now - cached[0]) < _TELEMETRY_TTL_SECONDS:
            slow_stats = cached[1]
        else:
            slow_stats = await asyncio.to_thread(
                _read_telemetry_slow_stats, st.store, trace_store
            )
            if len(telemetry_cache) >= 16:
                telemetry_cache.clear()
            telemetry_cache[cache_key] = (time.monotonic(), slow_stats)

        should_probe_ollama = (
            probe_ollama
            or cfg.llm_provider == "ollama"
            or (cfg.runtime.offline_mode and cfg.llm_provider != "local")
        )
        ollama_st = (
            await asyncio.to_thread(st.orchestrator.llm.ollama_status)
            if should_probe_ollama and hasattr(st.orchestrator.llm, "ollama_status")
            else {"online": False, "models": [], "active_model": cfg.ollama_model}
        )

        return {
            "cpu_percent": round(psutil.cpu_percent(interval=None), 1),
            "ram_percent": round(vm.percent, 1),
            "battery_percent": round(batt.percent) if batt else None,
            "battery_plugged": bool(batt.power_plugged) if batt else None,
            "chrome_linked": st.chrome_hub.is_connected,
            "chrome_auth_error": bool(getattr(st.chrome_hub, "last_auth_error", False)),
            "active_provider": st.orchestrator.llm.active_provider_name(),
            "llm_provider": cfg.llm_provider,
            "local_model": cfg.local_llm_model,
            "openrouter_model": cfg.openrouter_model,
            "tool_count": len(st.registry.all_tools()),
            "custom_skills": slow_stats["custom_skills"],
            "active_watches": len(st.watch_manager.list_watches()),
            "target_window": st.window_tracker.last_title[:42],
            "keep_awake_enabled": cfg.runtime.keep_awake_enabled,
            "offline_mode": cfg.runtime.offline_mode,
            "eco_unlimited_mode": bool(
                getattr(cfg.runtime, "eco_unlimited_mode", False)
            ),
            "token_stats": _read_token_stats(st),
            "ollama_online": bool(ollama_st.get("online")),
            "ollama_model": ollama_st.get("active_model", cfg.ollama_model),
            "scribe_active": st.meeting_scribe.is_active,
            "live_copilot_active": st.gemini_live.is_active,
            "hold_key_enabled": cfg.runtime.hold_key_enabled,
            "openjarvis_rust": RUST_AVAILABLE,
            "agent_mode": getattr(st.orchestrator, "agent_mode", "jarvis_desktop"),
            "tts_provider": cfg.tts_provider,
            "knowledge_chunks": slow_stats["knowledge_chunks"],
            "traces_count": slow_stats["traces_count"],
            "pending_approvals_count": slow_stats["pending_approvals_count"],
        }

    @router.get("/api/state")
    async def get_state(request: Request) -> dict[str, Any]:
        st = request.app.state
        cfg = st.desktop_config
        active_timers = await asyncio.to_thread(st.store.get_active_timers)
        return {
            "state": st.bus.state,
            "detail": st.bus.detail,
            "dnd_enabled": cfg.runtime.dnd_enabled,
            "tts_enabled": cfg.runtime.tts_enabled,
            "wake_word_enabled": cfg.runtime.wake_word_enabled,
            "wake_chime_enabled": cfg.runtime.wake_chime_enabled,
            "auto_duck_audio": cfg.runtime.auto_duck_audio,
            "hud_opacity": cfg.runtime.hud_opacity,
            "edge_halo_enabled": cfg.runtime.edge_halo_enabled,
            "ui_sound_enabled": cfg.runtime.ui_sound_enabled,
            "hud_theme": cfg.runtime.hud_theme,
            "hold_key_enabled": cfg.runtime.hold_key_enabled,
            "smart_trigger_key": cfg.smart_trigger_key,
            "ambient_autohide": cfg.runtime.ambient_autohide,
            "ambient_sleep_seconds": cfg.runtime.ambient_sleep_seconds,
            "obsidian_vault_path": cfg.runtime.obsidian_vault_path,
            "live_copilot_active": st.gemini_live.is_active,
            "keep_awake_enabled": cfg.runtime.keep_awake_enabled,
            "offline_mode": cfg.runtime.offline_mode,
            "eco_unlimited_mode": bool(
                getattr(cfg.runtime, "eco_unlimited_mode", False)
            ),
            "active_provider": st.orchestrator.llm.active_provider_name(),
            "has_llm_key": st.orchestrator.llm.active_provider_name() != "unconfigured",
            "tool_count": len(st.registry.all_tools()),
            "pending_approvals": st.orchestrator.gate.pending_list(),
            "active_timers": active_timers,
            "agent_mode": getattr(st.orchestrator, "agent_mode", "jarvis_desktop"),
            "tts_provider": cfg.tts_provider,
            "openjarvis_rust": RUST_AVAILABLE,
        }

    @router.get("/api/messages")
    async def list_recent_messages(
        request: Request, limit: int = 30, session_id: str = "default"
    ) -> dict[str, Any]:
        sid = (session_id or "default").strip() or "default"
        msgs = await asyncio.to_thread(
            request.app.state.store.get_recent_messages,
            limit=max(1, min(100, int(limit))),
            session_id=sid,
        )
        return {"messages": msgs, "session_id": session_id or "default"}

    @router.post("/api/chat")
    async def chat_async(req: ChatRequest, request: Request) -> dict[str, Any]:
        st = request.app.state
        try:
            img_bytes, img_mime, att_ctx = await asyncio.to_thread(
                _unpack_attachments, req, st.store
            )
        except Exception as exc:
            return {"queued": False, "error": str(exc)}
        prompt = req.text
        if req.file_name and not prompt.strip():
            prompt = f"Analyze attached file '{req.file_name}'."
        _spawn_bg(
            st,
            st.orchestrator.handle_user_input(
                prompt,
                channel=req.channel,
                session_id=req.session_id,
                speak_reply=req.speak_reply,
                image_bytes=img_bytes,
                image_mime=img_mime,
                attachment_context=att_ctx,
            ),
        )
        return {"queued": True, "session_id": req.session_id}

    @router.post("/api/chat/sync")
    async def chat_sync(req: ChatRequest, request: Request) -> dict[str, Any]:
        st = request.app.state
        try:
            img_bytes, img_mime, att_ctx = await asyncio.to_thread(
                _unpack_attachments, req, st.store
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        reply = await st.orchestrator.handle_user_input(
            req.text,
            channel=req.channel,
            session_id=req.session_id,
            speak_reply=req.speak_reply,
            image_bytes=img_bytes,
            image_mime=img_mime,
            attachment_context=att_ctx,
        )
        return {"reply": reply, "session_id": req.session_id}

    @router.post("/api/approve")
    async def approve_action(
        payload: ApprovalPayload, request: Request
    ) -> dict[str, Any]:
        resolved = await request.app.state.orchestrator.gate.resolve(
            payload.approval_id, payload.approved
        )
        return {"resolved": resolved is not None, "approved": payload.approved}

    @router.post("/api/interrupt")
    async def interrupt_speech(request: Request) -> dict[str, Any]:
        st = request.app.state
        if getattr(st, "smart_trigger", None) is not None:
            st.smart_trigger.cancel_active()
        await st.orchestrator.interrupt()
        await st.bus.set_status(
            "idle",
            "Speech interrupted",
            dnd=st.desktop_config.runtime.dnd_enabled,
            tts=st.desktop_config.runtime.tts_enabled,
            wake_word=st.desktop_config.runtime.wake_word_enabled,
        )
        return {"interrupted": True}

    @router.post("/api/voice/ptt")
    async def push_to_talk(request: Request) -> dict[str, Any]:
        st = request.app.state
        if getattr(st, "smart_trigger", None) is not None:
            st.smart_trigger.cancel_active()
        return await st.voice.trigger_push_to_talk()

    @router.post("/api/voice/dictate-toggle")
    async def toggle_wispr_dictation(request: Request) -> dict[str, Any]:
        st = request.app.state
        if getattr(st, "smart_trigger", None) is not None:
            st.smart_trigger.cancel_active()
        return await st.dictation.toggle_dictation()

    @router.post("/api/voice/paste-last")
    async def paste_last_voice_transcript(request: Request) -> dict[str, Any]:
        return await request.app.state.dictation.paste_last_transcript()

    @router.get("/api/voice/sessions")
    async def get_voice_sessions_and_insights(request: Request) -> dict[str, Any]:
        store = request.app.state.store

        def _load_voice() -> tuple[Any, Any]:
            return store.list_voice_sessions(15), store.get_voice_insights()

        sessions, insights = await asyncio.to_thread(_load_voice)
        return {"sessions": sessions, "insights": insights}

    @router.post("/api/voice/retranscribe")
    async def retranscribe_voice_session(
        payload: RetranscribePayload, request: Request
    ) -> dict[str, Any]:
        return await request.app.state.dictation.retranscribe_session(
            int(payload.session_id)
        )

    @router.post("/api/live/toggle")
    async def toggle_gemini_live_copilot(request: Request) -> dict[str, Any]:
        return await request.app.state.gemini_live.toggle()

    @router.post("/api/vision/lasso")
    async def analyze_lasso_screen_region(
        payload: LassoVisionPayload, request: Request
    ) -> dict[str, Any]:
        st = request.app.state
        w = max(20, min(7680, int(payload.width)))
        h = max(20, min(4320, int(payload.height)))
        if payload.image_base64:
            raw_b64 = payload.image_base64.split(",", 1)[-1]
            if len(raw_b64) > _MAX_UPLOAD_B64_CHARS:
                raise HTTPException(
                    status_code=400, detail="Lasso image exceeds size limit."
                )
            png_bytes = base64.b64decode(raw_b64)
            if len(png_bytes) > _MAX_UPLOAD_BYTES:
                raise HTTPException(
                    status_code=400, detail="Lasso image exceeds size limit."
                )
        else:

            def _grab_region() -> bytes:
                with mss.MSS() as sct:
                    raw = sct.grab(
                        {
                            "left": int(payload.left),
                            "top": int(payload.top),
                            "width": w,
                            "height": h,
                        }
                    )
                    img = Image.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX")
                buf = io.BytesIO()
                img.save(buf, format="PNG")
                return buf.getvalue()

            png_bytes = await asyncio.to_thread(_grab_region)

        user_q = (
            payload.prompt.strip()
            or "Analyze, solve, extract, or debug what is inside this selected screen region."
        )
        _spawn_bg(
            st,
            st.orchestrator.handle_user_input(
                user_q,
                channel="hud",
                speak_reply=True,
                image_bytes=png_bytes,
                image_mime="image/png",
            ),
        )
        return {"ok": True, "dimensions": f"{w}x{h}"}

    @router.post("/api/copilot/rewrite")
    async def copilot_rewrite_in_place(
        request: Request, payload: RewritePayload | None = None
    ) -> dict[str, Any]:
        instr = (
            payload.instruction
            if payload is not None
            else "Polish grammar, clarity, and flow while preserving exact intent."
        )
        _spawn_bg(
            request.app.state,
            request.app.state.dictation.rewrite_active_selection(instr),
        )
        return {"ok": True, "queued": True}

    @router.post("/api/copilot/selection")
    async def copilot_selection(request: Request) -> dict[str, Any]:
        selected = await asyncio.to_thread(safe_copy_selection_sync)
        if not selected:
            return {"ok": False, "reason": "empty_selection"}

        snippet = selected[:6000]
        prompt = (
            "Explain, debug, or improve what I just highlighted (be concise and actionable):\n\n"
            f"```\n{snippet}\n```"
        )
        _spawn_bg(
            request.app.state,
            request.app.state.orchestrator.handle_user_input(
                prompt, channel="hud", speak_reply=True
            ),
        )
        return {"ok": True, "chars": len(snippet)}

    @router.post("/api/runtime")
    async def patch_runtime(patch: RuntimePatch, request: Request) -> dict[str, Any]:
        st = request.app.state
        cfg = st.desktop_config
        if patch.dnd_enabled is not None:
            cfg.runtime.dnd_enabled = patch.dnd_enabled
            if patch.dnd_enabled:
                await st.orchestrator.interrupt()
        if patch.tts_enabled is not None:
            cfg.runtime.tts_enabled = patch.tts_enabled
            if not patch.tts_enabled:
                await st.orchestrator.interrupt()
        if patch.wake_word_enabled is not None:
            cfg.runtime.wake_word_enabled = patch.wake_word_enabled
        if patch.wake_chime_enabled is not None:
            cfg.runtime.wake_chime_enabled = patch.wake_chime_enabled
        if patch.auto_duck_audio is not None:
            cfg.runtime.auto_duck_audio = patch.auto_duck_audio
        if patch.hud_opacity is not None:
            cfg.runtime.hud_opacity = max(70, min(100, int(patch.hud_opacity)))
        if patch.edge_halo_enabled is not None:
            cfg.runtime.edge_halo_enabled = patch.edge_halo_enabled
        if patch.ui_sound_enabled is not None:
            cfg.runtime.ui_sound_enabled = patch.ui_sound_enabled
        if patch.hud_theme is not None and patch.hud_theme in (
            "cyber",
            "cyan",
            "friday",
            "stealth",
        ):
            cfg.runtime.hud_theme = patch.hud_theme
        if patch.hold_key_enabled is not None:
            cfg.runtime.hold_key_enabled = patch.hold_key_enabled
        if patch.ambient_autohide is not None:
            cfg.runtime.ambient_autohide = patch.ambient_autohide
        if patch.ambient_sleep_seconds is not None:
            cfg.runtime.ambient_sleep_seconds = max(
                5.0, min(120.0, float(patch.ambient_sleep_seconds))
            )
        if patch.obsidian_vault_path is not None:
            cfg.runtime.obsidian_vault_path = patch.obsidian_vault_path.strip()
        if patch.agent_mode is not None and hasattr(st.orchestrator, "set_agent_mode"):
            st.orchestrator.set_agent_mode(patch.agent_mode)
        if (
            patch.tts_provider is not None
            and patch.tts_provider.lower() in _VALID_TTS_PROVIDERS
        ):
            cfg.tts_provider = patch.tts_provider.lower()
        llm_changed = False
        if patch.llm_provider is not None and patch.llm_provider.lower() in (
            "litellm",
            "free_llm",
            "groq",
            "gemini",
            "ollama",
            "local",
            "hybrid",
            "openai",
            "openrouter",
            "cerebras",
            "nvidia",
            "auto",
        ):
            cfg.llm_provider = patch.llm_provider.lower()
            cfg.runtime.offline_mode = cfg.llm_provider in ("ollama", "local")
            llm_changed = True
        if patch.offline_mode is not None:
            cfg.runtime.offline_mode = bool(patch.offline_mode)
            if patch.offline_mode:
                if cfg.llm_provider not in ("ollama", "local"):
                    cfg.llm_provider = "ollama"
                    llm_changed = True
            elif cfg.llm_provider in ("ollama", "local"):
                cfg.llm_provider = "groq"
                llm_changed = True
        if patch.ollama_model is not None and patch.ollama_model.strip():
            cfg.ollama_model = patch.ollama_model.strip()
            llm_changed = True
        if patch.eco_unlimited_mode is not None:
            cfg.runtime.eco_unlimited_mode = bool(patch.eco_unlimited_mode)

        env_persist: dict[str, str] = {}
        if patch.tts_enabled is not None:
            env_persist["TTS_ENABLED"] = "true" if cfg.runtime.tts_enabled else "false"
        if patch.wake_word_enabled is not None:
            env_persist["WAKE_WORD_ENABLED"] = (
                "true" if cfg.runtime.wake_word_enabled else "false"
            )
        if patch.hud_theme is not None:
            env_persist["HUD_THEME"] = cfg.runtime.hud_theme
        if patch.ambient_autohide is not None:
            env_persist["AMBIENT_AUTOHIDE"] = (
                "true" if cfg.runtime.ambient_autohide else "false"
            )
        if patch.ambient_sleep_seconds is not None:
            env_persist["AMBIENT_SLEEP_SECONDS"] = (
                f"{cfg.runtime.ambient_sleep_seconds:.1f}"
            )
        if patch.llm_provider is not None or patch.offline_mode is not None:
            env_persist["LLM_PROVIDER"] = cfg.llm_provider
            os.environ["LLM_PROVIDER"] = cfg.llm_provider
        if patch.ollama_model is not None and patch.ollama_model.strip():
            env_persist["OLLAMA_MODEL"] = cfg.ollama_model
            os.environ["OLLAMA_MODEL"] = cfg.ollama_model
        if patch.tts_provider is not None:
            env_persist["TTS_PROVIDER"] = cfg.tts_provider
            os.environ["TTS_PROVIDER"] = cfg.tts_provider
        if patch.agent_mode is not None:
            env_persist["AGENT_MODE"] = getattr(
                st.orchestrator, "agent_mode", cfg.agent_mode
            )
            os.environ["AGENT_MODE"] = env_persist["AGENT_MODE"]
        if patch.eco_unlimited_mode is not None:
            eco_val = (
                "true"
                if bool(getattr(cfg.runtime, "eco_unlimited_mode", False))
                else "false"
            )
            env_persist["ECO_UNLIMITED_MODE"] = eco_val
            os.environ["ECO_UNLIMITED_MODE"] = eco_val

        saved_provider = cfg.llm_provider
        saved_ollama = cfg.ollama_model
        saved_offline = cfg.runtime.offline_mode
        saved_eco = bool(getattr(cfg.runtime, "eco_unlimited_mode", False))
        if env_persist and not os.environ.get("PYTEST_CURRENT_TEST"):
            try:
                cfg.save_env_updates(env_persist)
            except Exception:
                pass
        cfg.llm_provider = saved_provider
        cfg.ollama_model = saved_ollama
        cfg.runtime.offline_mode = saved_offline
        if (
            hasattr(cfg.runtime, "eco_unlimited_mode")
            or patch.eco_unlimited_mode is not None
        ):
            cfg.runtime.eco_unlimited_mode = saved_eco

        if llm_changed:
            _reload_engines_from_env(st)

        await st.bus.set_status(
            st.bus.state,
            "Do Not Disturb active" if cfg.runtime.dnd_enabled else "Ready",
            dnd=cfg.runtime.dnd_enabled,
            tts=cfg.runtime.tts_enabled,
            wake_word=cfg.runtime.wake_word_enabled,
        )
        runtime_payload = {
            "dnd_enabled": cfg.runtime.dnd_enabled,
            "tts_enabled": cfg.runtime.tts_enabled,
            "wake_word_enabled": cfg.runtime.wake_word_enabled,
            "wake_chime_enabled": cfg.runtime.wake_chime_enabled,
            "auto_duck_audio": cfg.runtime.auto_duck_audio,
            "hud_opacity": cfg.runtime.hud_opacity,
            "edge_halo_enabled": cfg.runtime.edge_halo_enabled,
            "ui_sound_enabled": cfg.runtime.ui_sound_enabled,
            "hud_theme": cfg.runtime.hud_theme,
            "hold_key_enabled": cfg.runtime.hold_key_enabled,
            "smart_trigger_key": cfg.smart_trigger_key,
            "cursor_pacing": getattr(cfg, "cursor_pacing", "balanced"),
            "early_stt_mode": getattr(cfg, "early_stt_mode", "auto"),
            "gemini_live_model": getattr(cfg, "gemini_live_model", ""),
            "ambient_autohide": cfg.runtime.ambient_autohide,
            "ambient_sleep_seconds": cfg.runtime.ambient_sleep_seconds,
            "obsidian_vault_path": cfg.runtime.obsidian_vault_path,
            "agent_mode": getattr(st.orchestrator, "agent_mode", "jarvis_desktop"),
            "tts_provider": cfg.tts_provider,
            "offline_mode": cfg.runtime.offline_mode,
            "eco_unlimited_mode": saved_eco,
            "llm_provider": cfg.llm_provider,
            "ollama_model": cfg.ollama_model,
        }
        await st.bus.emit("runtime_update", **runtime_payload)
        return runtime_payload

    @router.post("/api/timers/cancel")
    async def cancel_timer_api(
        payload: TimerCancelPayload, request: Request
    ) -> dict[str, Any]:
        st = request.app.state
        ok = st.store.cancel_timer(int(payload.timer_id))
        active = st.store.get_active_timers()
        await st.bus.emit("rich_card", card_type="timers", data={"timers": active})
        return {"ok": ok, "active_timers": active}

    @router.post("/api/timers/snooze")
    async def snooze_timer_api(
        payload: TimerSnoozePayload, request: Request
    ) -> dict[str, Any]:
        st = request.app.state
        snoozed = st.store.snooze_timer(
            payload.timer_id,
            extra_seconds=max(1, int(payload.minutes)) * 60,
        )
        active = st.store.get_active_timers()
        await st.bus.emit("rich_card", card_type="timers", data={"timers": active})
        return {"ok": snoozed is not None, "snoozed": snoozed, "active_timers": active}

    @router.post("/api/media/quick")
    async def media_quick_api(
        payload: MediaQuickPayload, request: Request
    ) -> dict[str, Any]:
        st = request.app.state
        act = payload.action.strip().lower()
        if act == "close_tab":
            chrome_tool = st.registry.get("chrome_tabs_and_page")
            if chrome_tool:
                res = await st.orchestrator.gate.execute(
                    chrome_tool,
                    {
                        "action": "close_tab",
                        "tab_query": payload.tab_query or "YouTube",
                    },
                )
                return {"ok": True, "result": res.output}
            return {"ok": False, "error": "chrome_tabs_and_page unavailable"}

        media_map = {
            "play_pause": "play_pause",
            "next_track": "next_track",
            "prev_track": "prev_track",
            "vol_up": "volume_up",
            "vol_down": "volume_down",
            "volume_up": "volume_up",
            "volume_down": "volume_down",
            "mute_toggle": "mute_toggle",
        }
        mapped = media_map.get(act)
        media_tool = st.registry.get("control_volume_and_media")
        if not mapped or not media_tool:
            return {"ok": False, "error": f"Unsupported media action: {act}"}
        res = await st.orchestrator.gate.execute(media_tool, {"media_action": mapped})
        return {"ok": True, "action": mapped, "result": res.output}

    @router.post("/api/files/action")
    async def file_action_api(payload: FileActionPayload) -> dict[str, Any]:
        raw_path = str(payload.path or "").strip()
        if raw_path.startswith(("\\\\", "//")):
            return {"ok": False, "error": "Blocked UNC/network path via HUD."}
        target = Path(raw_path).expanduser()
        if not target.exists():
            return {"ok": False, "error": f"Path does not exist: {target}"}
        resolved = target.resolve()
        act = payload.action.strip().lower()
        if act == "reveal":
            if resolved.is_dir():
                subprocess.Popen(["explorer.exe", str(resolved)], shell=False)  # noqa: S603
            else:
                subprocess.Popen(["explorer.exe", f"/select,{resolved}"], shell=False)  # noqa: S603
            return {"ok": True, "action": "reveal", "path": str(resolved)}
        if resolved.suffix.lower() in _BLOCKED_OPEN_EXTS:
            return {
                "ok": False,
                "error": f"Blocked direct execution of '{resolved.suffix}' via HUD; use Explorer Reveal instead.",
            }
        os.startfile(str(resolved))  # noqa: S606
        return {"ok": True, "action": "open", "path": str(resolved)}

    @router.post("/api/chrome/link-helper")
    async def chrome_link_helper(
        payload: ChromeLinkPayload, request: Request
    ) -> dict[str, Any]:
        st = request.app.state
        ext_dir = str((ROOT_DIR / "chrome-extension").resolve())
        try:
            pyperclip.copy(ext_dir)
        except Exception:
            pass
        if payload.open_browser:
            try:
                subprocess.Popen(["explorer.exe", ext_dir], shell=False)  # noqa: S603
                launch_in_browser("https://www.google.com", "chrome", st.desktop_config)
            except Exception:
                pass
        return {
            "ok": True,
            "extension_path": ext_dir,
            "chrome_linked": st.chrome_hub.is_connected,
            "chrome_auth_error": bool(getattr(st.chrome_hub, "last_auth_error", False)),
            "has_bridge_token": bool(os.environ.get("CHROME_BRIDGE_TOKEN", "").strip()),
        }

    @router.get("/api/settings")
    async def get_settings(request: Request) -> dict[str, Any]:
        st = request.app.state
        cfg = st.desktop_config
        kokoro_ok = False
        try:
            from openjarvis.voice_desktop.sherpa_runtime import is_sherpa_available

            kokoro_ok = bool(is_sherpa_available().get("kokoro_tts", False))
        except Exception:
            kokoro_ok = False
        return {
            "llm_provider": cfg.llm_provider,
            "default_browser": cfg.default_browser,
            "gemini_model": cfg.gemini_model,
            "groq_model": cfg.groq_model,
            "openai_model": cfg.openai_model,
            "cerebras_model": cfg.cerebras_model,
            "nvidia_model": cfg.nvidia_model,
            "free_llm_base_url": cfg.free_llm_base_url,
            "ollama_base_url": cfg.ollama_base_url,
            "ollama_model": cfg.ollama_model,
            "local_llm_base_url": cfg.local_llm_base_url,
            "local_llm_model": cfg.local_llm_model,
            "local_llm_gguf_path": os.environ.get("LOCAL_LLM_GGUF_PATH", "").strip(),
            "openrouter_model": cfg.openrouter_model,
            "tts_provider": cfg.tts_provider,
            "tts_voice": cfg.tts_voice,
            "tts_rate": cfg.tts_rate,
            "kokoro_available": kokoro_ok,
            "mic_device_index": cfg.mic_device_index,
            "wake_word_threshold": cfg.wake_word_threshold,
            "hud_opacity": cfg.runtime.hud_opacity,
            "auto_duck_audio": cfg.runtime.auto_duck_audio,
            "edge_halo_enabled": cfg.runtime.edge_halo_enabled,
            "ui_sound_enabled": cfg.runtime.ui_sound_enabled,
            "hud_theme": cfg.runtime.hud_theme,
            "hold_key_enabled": cfg.runtime.hold_key_enabled,
            "smart_trigger_key": cfg.smart_trigger_key,
            "cursor_pacing": getattr(cfg, "cursor_pacing", "balanced"),
            "early_stt_mode": getattr(cfg, "early_stt_mode", "auto"),
            "gemini_live_model": getattr(cfg, "gemini_live_model", ""),
            "ambient_autohide": cfg.runtime.ambient_autohide,
            "ambient_sleep_seconds": cfg.runtime.ambient_sleep_seconds,
            "obsidian_vault_path": cfg.runtime.obsidian_vault_path,
            "agent_mode": getattr(st.orchestrator, "agent_mode", "jarvis_desktop"),
            "has_gemini_key": bool(cfg.gemini_api_key),
            "has_groq_key": bool(cfg.groq_api_key),
            "has_openai_key": bool(cfg.openai_api_key),
            "has_openrouter_key": bool(cfg.openrouter_api_key),
            "has_cerebras_key": bool(cfg.cerebras_api_key),
            "has_nvidia_key": bool(cfg.nvidia_api_key),
            "has_local_llm_key": bool(cfg.local_llm_api_key),
            "has_telegram_token": bool(cfg.telegram_bot_token),
            "telegram_allowed_user_id": cfg.telegram_allowed_user_id,
            "has_bridge_token": bool(os.environ.get("CHROME_BRIDGE_TOKEN", "").strip()),
            "api_token_required": bool(
                os.environ.get("OPENJARVIS_API_KEY", "").strip()
            ),
            "windows_startup_enabled": cfg.is_windows_startup_enabled,
            "wake_chime_enabled": cfg.runtime.wake_chime_enabled,
            "morning_briefing_hour": cfg.morning_briefing_hour,
            "chrome_linked": st.chrome_hub.is_connected,
        }

    @router.post("/api/settings")
    async def save_settings(
        payload: SettingsUpdate, request: Request
    ) -> dict[str, Any]:
        st = request.app.state
        cfg = st.desktop_config
        if payload.updates:
            if "WAKE_CHIME_ENABLED" in payload.updates:
                cfg.runtime.wake_chime_enabled = (
                    str(payload.updates["WAKE_CHIME_ENABLED"]).lower() == "true"
                )
            if "AUTO_DUCK_AUDIO" in payload.updates:
                cfg.runtime.auto_duck_audio = (
                    str(payload.updates["AUTO_DUCK_AUDIO"]).lower() == "true"
                )
            if "HUD_OPACITY" in payload.updates:
                try:
                    cfg.runtime.hud_opacity = max(
                        70, min(100, int(payload.updates["HUD_OPACITY"]))
                    )
                except ValueError:
                    pass
            if "EDGE_HALO_ENABLED" in payload.updates:
                cfg.runtime.edge_halo_enabled = (
                    str(payload.updates["EDGE_HALO_ENABLED"]).lower() == "true"
                )
            if "UI_SOUND_ENABLED" in payload.updates:
                cfg.runtime.ui_sound_enabled = (
                    str(payload.updates["UI_SOUND_ENABLED"]).lower() == "true"
                )
            if "HUD_THEME" in payload.updates:
                t_val = str(payload.updates["HUD_THEME"]).strip().lower()
                if t_val in ("cyber", "cyan", "friday", "stealth"):
                    cfg.runtime.hud_theme = t_val
            if "HOLD_KEY_ENABLED" in payload.updates:
                cfg.runtime.hold_key_enabled = (
                    str(payload.updates["HOLD_KEY_ENABLED"]).lower() == "true"
                )
            if "SMART_TRIGGER_KEY" in payload.updates:
                sk_val = str(payload.updates["SMART_TRIGGER_KEY"]).strip().lower()
                if sk_val in ("right_alt", "right_ctrl", "f8", "caps_lock"):
                    cfg.smart_trigger_key = sk_val
            if "CURSOR_PACING" in payload.updates:
                cp_val = str(payload.updates["CURSOR_PACING"]).strip().lower()
                if cp_val in ("deliberate", "balanced", "fast"):
                    cfg.cursor_pacing = cp_val
            if "EARLY_STT_MODE" in payload.updates:
                esm_val = str(payload.updates["EARLY_STT_MODE"]).strip().lower()
                if esm_val in ("auto", "on", "off"):
                    cfg.early_stt_mode = esm_val
            if "GEMINI_LIVE_MODEL" in payload.updates:
                cfg.gemini_live_model = str(
                    payload.updates["GEMINI_LIVE_MODEL"]
                ).strip()
            if "AMBIENT_AUTOHIDE" in payload.updates:
                cfg.runtime.ambient_autohide = (
                    str(payload.updates["AMBIENT_AUTOHIDE"]).lower() == "true"
                )
            if "AMBIENT_SLEEP_SECONDS" in payload.updates:
                try:
                    cfg.runtime.ambient_sleep_seconds = max(
                        5.0, min(120.0, float(payload.updates["AMBIENT_SLEEP_SECONDS"]))
                    )
                except ValueError:
                    pass
            if "OBSIDIAN_VAULT_PATH" in payload.updates:
                cfg.runtime.obsidian_vault_path = str(
                    payload.updates["OBSIDIAN_VAULT_PATH"]
                ).strip()
            if "AGENT_MODE" in payload.updates and hasattr(
                st.orchestrator, "set_agent_mode"
            ):
                st.orchestrator.set_agent_mode(str(payload.updates["AGENT_MODE"]))
            cfg.save_env_updates(payload.updates)
            cfg.runtime.offline_mode = cfg.llm_provider in ("ollama", "local")
            _reload_engines_from_env(st)

        if payload.windows_startup_enabled is not None:
            cfg.set_windows_startup(payload.windows_startup_enabled)

        return {
            "saved": True,
            "active_provider": st.orchestrator.llm.active_provider_name(),
            "windows_startup_enabled": cfg.is_windows_startup_enabled,
            "hud_opacity": cfg.runtime.hud_opacity,
            "auto_duck_audio": cfg.runtime.auto_duck_audio,
            "edge_halo_enabled": cfg.runtime.edge_halo_enabled,
            "ui_sound_enabled": cfg.runtime.ui_sound_enabled,
            "hud_theme": cfg.runtime.hud_theme,
            "hold_key_enabled": cfg.runtime.hold_key_enabled,
            "smart_trigger_key": cfg.smart_trigger_key,
            "cursor_pacing": getattr(cfg, "cursor_pacing", "balanced"),
            "early_stt_mode": getattr(cfg, "early_stt_mode", "auto"),
            "gemini_live_model": getattr(cfg, "gemini_live_model", ""),
            "ambient_autohide": cfg.runtime.ambient_autohide,
            "ambient_sleep_seconds": cfg.runtime.ambient_sleep_seconds,
            "obsidian_vault_path": cfg.runtime.obsidian_vault_path,
            "wake_word_threshold": cfg.wake_word_threshold,
            "tts_rate": cfg.tts_rate,
            "tts_provider": cfg.tts_provider,
            "agent_mode": getattr(st.orchestrator, "agent_mode", "jarvis_desktop"),
        }

    @router.get("/api/app-notes")
    async def list_app_notes(request: Request) -> dict[str, Any]:
        notes_store = getattr(request.app.state, "app_notes", None)
        if notes_store is None:
            return {"ok": True, "apps": {}}
        return {"ok": True, "apps": notes_store.all()}

    @router.post("/api/app-notes")
    async def add_app_note(
        payload: AppNoteAddPayload, request: Request
    ) -> dict[str, Any]:
        from openjarvis.win32_hands.app_notes_bridge import AppNotesError

        notes_store = getattr(request.app.state, "app_notes", None)
        if notes_store is None:
            return {"ok": False, "error": "App notes store is unavailable."}
        try:
            stored, lines = notes_store.add(payload.app_name, payload.note)
            return {"ok": True, "app": stored, "notes": lines}
        except AppNotesError as exc:
            return {"ok": False, "error": str(exc)}

    @router.delete("/api/app-notes")
    async def remove_app_note(request: Request, app_name: str = "") -> dict[str, Any]:
        notes_store = getattr(request.app.state, "app_notes", None)
        if notes_store is None:
            return {"ok": False, "error": "App notes store is unavailable."}
        if app_name.strip():
            removed = notes_store.remove(app_name.strip())
            return {"ok": True, "removed": removed}
        notes_store.clear()
        return {"ok": True, "cleared": True}

    @router.post("/api/briefing")
    async def run_briefing(request: Request) -> dict[str, str]:
        summary = await request.app.state.proactive.trigger_briefing_now()
        return {"summary": summary}

    @router.post("/api/history/clear")
    async def clear_history(
        request: Request, session_id: str | None = None
    ) -> dict[str, Any]:
        deleted = await asyncio.to_thread(
            request.app.state.store.clear_messages, session_id=session_id
        )
        _invalidate_telemetry_cache()
        return {"cleared": True, "deleted": deleted, "session_id": session_id or "all"}

    # -- v9 Command Center, Sessions, Audio Studio, MCP Hub & Doctor -------

    @router.get("/api/sessions")
    async def list_sessions_api(request: Request, limit: int = 25) -> dict[str, Any]:
        sessions = await asyncio.to_thread(
            request.app.state.store.list_sessions,
            limit=max(1, min(50, int(limit))),
        )
        return {"ok": True, "sessions": sessions}

    @router.post("/api/sessions/new")
    async def create_session_api() -> dict[str, Any]:
        sid = f"thread-{uuid.uuid4().hex[:8]}"
        return {"ok": True, "session_id": sid}

    @router.delete("/api/sessions/{session_id}")
    async def delete_session_api(session_id: str, request: Request) -> dict[str, Any]:
        deleted = await asyncio.to_thread(
            request.app.state.store.delete_session, session_id
        )
        return {"ok": True, "session_id": session_id, "deleted": deleted}

    @router.get("/api/memory/overview")
    async def memory_overview_api(request: Request) -> dict[str, Any]:
        store = request.app.state.store

        def _load_memory_overview() -> dict[str, Any]:
            eco = (
                store.get_ecosystem_summary()
                if hasattr(store, "get_ecosystem_summary")
                else {}
            )
            memories = store.list_memories(limit=60)
            notes = store.list_notes(limit=25)
            kb_chunks = int(eco.get("kb_chunks", 0))
            kb_vectors = int(eco.get("kb_vectors", 0))
            if not kb_chunks and hasattr(store, "_conn"):
                try:
                    with store._lock:
                        row = store._conn.execute(
                            "SELECT COUNT(*) FROM kb_chunks"
                        ).fetchone()
                        kb_chunks = int(row[0]) if row else 0
                except Exception:
                    pass
            return {
                "ok": True,
                "memories": memories,
                "notes": notes,
                "kb_chunks": kb_chunks,
                "kb_vectors": kb_vectors,
                "knowledge_chunks": int(eco.get("knowledge_chunks", 0)),
                "kg_entities": int(eco.get("kg_entities", 0)),
                "kg_relations": int(eco.get("kg_relations", 0)),
            }

        return await asyncio.to_thread(_load_memory_overview)

    @router.delete("/api/memory/{memory_id}")
    async def delete_memory_api(memory_id: int, request: Request) -> dict[str, Any]:
        ok = await asyncio.to_thread(
            request.app.state.store.delete_memory, int(memory_id)
        )
        _invalidate_telemetry_cache()
        return {"ok": ok, "memory_id": int(memory_id)}

    @router.post("/api/memory/index-folder")
    async def index_folder_api(
        payload: MemoryIndexFolderPayload, request: Request
    ) -> dict[str, Any]:
        st = request.app.state
        raw = (payload.folder_path or "").strip()
        if not raw or raw.startswith(("\\\\", "//")):
            return {"ok": False, "error": "Provide a valid local folder path."}
        idx_tool = st.registry.get("index_second_brain")
        if idx_tool is None:
            return {"ok": False, "error": "index_second_brain tool unavailable."}
        res = await st.orchestrator.gate.execute(idx_tool, {"directory_path": raw})
        _invalidate_telemetry_cache()
        out = res.output if isinstance(res.output, dict) else {"result": res.to_text()}
        return {"ok": bool(out.get("ok", True)), **out}

    @router.get("/api/automations")
    async def list_automations_api(request: Request) -> dict[str, Any]:
        st = request.app.state

        def _load_automations() -> tuple[Any, Any]:
            routines = (
                st.store.list_routines() if hasattr(st.store, "list_routines") else []
            )
            jobs = (
                st.store.list_scheduled_jobs()
                if hasattr(st.store, "list_scheduled_jobs")
                else []
            )
            return routines, jobs

        routines, jobs = await asyncio.to_thread(_load_automations)
        watchers = (
            st.watch_manager.list_watches()
            if hasattr(st, "watch_manager")
            and hasattr(st.watch_manager, "list_watches")
            else []
        )
        return {
            "ok": True,
            "routines": routines,
            "scheduled_jobs": jobs,
            "watchers": watchers,
        }

    @router.post("/api/automations/run")
    async def run_automation_api(
        payload: AutomationRunPayload, request: Request
    ) -> dict[str, Any]:
        st = request.app.state
        name = (payload.name or "").strip()
        if not name:
            return {"ok": False, "error": "Routine name is required."}
        tool = st.registry.get("run_routine")
        if tool is not None:
            res = await st.orchestrator.gate.execute(tool, {"name": name})
            out = (
                res.output
                if isinstance(res.output, dict)
                else {"result": res.to_text()}
            )
            return {"ok": True, **out}
        _spawn_bg(
            st,
            st.orchestrator.handle_user_input(
                f"Run routine {name}", channel="hud", speak_reply=False
            ),
        )
        return {"ok": True, "queued": True, "name": name}

    @router.get("/api/traces/recent")
    async def list_recent_traces_api(
        request: Request, limit: int = 25
    ) -> dict[str, Any]:
        ts = getattr(request.app.state, "trace_store", None)
        if ts is None:
            return {"ok": True, "traces": []}
        bounded = max(1, min(60, int(limit)))
        traces = await asyncio.to_thread(ts.list_traces, limit=bounded)
        rows = [
            {
                "trace_id": tr.trace_id,
                "query": tr.query,
                "agent": tr.agent,
                "model": tr.model,
                "engine": tr.engine,
                "outcome": tr.outcome,
                "latency_s": round(float(tr.total_latency_seconds or 0.0), 3),
                "started_at": tr.started_at,
                "steps": [
                    {
                        "step_type": getattr(s.step_type, "value", str(s.step_type)),
                        "duration_s": round(float(s.duration_seconds or 0.0), 3),
                        "tool": (s.metadata or {}).get("tool", ""),
                        "ok": (s.metadata or {}).get("ok", True),
                        "input": s.input,
                    }
                    for s in (tr.steps or [])
                ],
            }
            for tr in traces
        ]
        return {"ok": True, "traces": rows}

    @router.get("/api/audio/devices")
    async def list_audio_devices_api(request: Request) -> dict[str, Any]:
        cfg = request.app.state.desktop_config

        def _query_devices() -> dict[str, Any]:
            devices: list[dict[str, Any]] = []
            default_idx: int | None = None
            try:
                import sounddevice as sd

                try:
                    default_pair = sd.default.device
                    if (
                        isinstance(default_pair, (list, tuple))
                        and len(default_pair) >= 1
                    ):
                        default_idx = int(default_pair[0])
                except Exception:
                    default_idx = None
                for idx, dev in enumerate(sd.query_devices()):
                    max_in = int(dev.get("max_input_channels") or 0)
                    if max_in <= 0:
                        continue
                    devices.append(
                        {
                            "index": idx,
                            "name": str(dev.get("name") or f"Input #{idx}"),
                            "channels": max_in,
                            "default_samplerate": int(
                                dev.get("default_samplerate") or 16000
                            ),
                            "is_default": idx == default_idx,
                        }
                    )
            except Exception as exc:
                return {
                    "ok": False,
                    "devices": [],
                    "mic_device_index": cfg.mic_device_index,
                    "error": str(exc),
                }
            return {
                "ok": True,
                "devices": devices,
                "mic_device_index": cfg.mic_device_index,
            }

        return await asyncio.to_thread(_query_devices)

    @router.post("/api/tts/preview")
    async def tts_preview_api(
        payload: TtsPreviewPayload, request: Request
    ) -> dict[str, Any]:
        st = request.app.state
        cfg = st.desktop_config
        if (
            payload.tts_provider
            and payload.tts_provider.lower() in _VALID_TTS_PROVIDERS
        ):
            cfg.tts_provider = payload.tts_provider.lower()
        if payload.tts_voice is not None and payload.tts_voice.strip():
            cfg.tts_voice = payload.tts_voice.strip()
        if payload.tts_rate is not None and payload.tts_rate.strip():
            cfg.tts_rate = payload.tts_rate.strip()
        tts = getattr(st, "tts", None)
        if tts is None:
            return {"ok": False, "error": "TTS subsystem unavailable."}
        _spawn_bg(
            st,
            tts.speak(
                payload.text.strip()
                or "All systems nominal, Sir. J.A.R.V.I.S. audio calibration complete.",
                concise=False,
            ),
        )
        return {
            "ok": True,
            "provider": cfg.tts_provider,
            "voice": cfg.tts_voice,
            "rate": cfg.tts_rate,
        }

    @router.get("/api/mcp/servers")
    async def mcp_servers_list_api(request: Request) -> dict[str, Any]:
        st = request.app.state
        mgr = getattr(st, "mcp_manager", None)
        cfg_path = getattr(mgr, "config_path", MCP_CONFIG_PATH)
        servers = mgr.configured_servers() if mgr is not None else {}
        loaded_clients = getattr(mgr, "_clients", {}) if mgr is not None else {}
        all_tools = st.registry.all_tools()
        rows: list[dict[str, Any]] = []
        for srv_name, spec in servers.items():
            if not isinstance(spec, dict):
                continue
            prefix = f"mcp_{re.sub(r'[^a-z0-9_]', '_', srv_name.lower())}_"
            t_count = sum(1 for t in all_tools if t.name.startswith(prefix))
            rows.append(
                {
                    "name": srv_name,
                    "command": str(spec.get("command") or ""),
                    "args": list(spec.get("args") or []),
                    "disabled": bool(spec.get("disabled")),
                    "enabled": not bool(spec.get("disabled")),
                    "connected": srv_name in loaded_clients,
                    "tool_count": t_count,
                }
            )
        return {"ok": True, "config_path": str(cfg_path), "servers": rows}

    @router.post("/api/mcp/toggle")
    async def mcp_servers_toggle_api(
        payload: McpTogglePayload, request: Request
    ) -> dict[str, Any]:
        st = request.app.state
        mgr = getattr(st, "mcp_manager", None)
        if mgr is None:
            return {"ok": False, "error": "McpBridgeManager unavailable."}
        cfg_path = Path(mgr.config_path)
        servers = mgr.configured_servers()
        if payload.name not in servers:
            raise HTTPException(
                status_code=404, detail=f"Unknown MCP server '{payload.name}'"
            )
        servers[payload.name]["disabled"] = not bool(payload.enabled)
        cfg_path.write_text(
            json.dumps({"mcpServers": servers}, indent=2), encoding="utf-8"
        )
        res = await mgr.reload_servers()
        return {"ok": True, "name": payload.name, "enabled": payload.enabled, **res}

    @router.get("/api/local/models")
    async def list_local_models_api() -> dict[str, Any]:
        active_gguf = os.environ.get("LOCAL_LLM_GGUF_PATH", "").strip()

        def _scan_models() -> list[dict[str, Any]]:
            search_dirs: list[Path] = _local_llm_dirs()
            if active_gguf:
                p = Path(active_gguf).parent
                if str(p).lower() not in {str(d).lower() for d in search_dirs}:
                    search_dirs.append(p)
            models: list[dict[str, Any]] = []
            seen_paths: set[str] = set()
            for folder in search_dirs:
                if not folder.is_dir():
                    continue
                for fp in sorted(folder.glob("*.gguf")):
                    resolved = str(fp.resolve())
                    if resolved in seen_paths:
                        continue
                    seen_paths.add(resolved)
                    size_mb = round(fp.stat().st_size / (1024 * 1024), 1)
                    tier = "fast_vram" if size_mb <= 1400 else "deep_reasoning"
                    models.append(
                        {
                            "name": fp.name,
                            "stem": fp.stem,
                            "path": resolved,
                            "size_mb": size_mb,
                            "tier": tier,
                            "active": bool(
                                active_gguf
                                and Path(active_gguf).name.lower() == fp.name.lower()
                            ),
                        }
                    )
            return models

        models = await asyncio.to_thread(_scan_models)
        return {"ok": True, "models": models, "active_path": active_gguf}

    @router.post("/api/local/select")
    async def select_local_model_api(
        payload: LocalModelSelectPayload, request: Request
    ) -> dict[str, Any]:
        st = request.app.state
        cfg = st.desktop_config
        target = Path((payload.path or "").strip())
        if not target.is_file() or target.suffix.lower() != ".gguf":
            raise HTTPException(
                status_code=400, detail="Valid .gguf model path required"
            )
        resolved = str(target.resolve())
        stem = target.stem
        os.environ["LOCAL_LLM_GGUF_PATH"] = resolved
        os.environ["LOCAL_LLM_MODEL"] = stem
        cfg.local_llm_model = stem
        if not os.environ.get("PYTEST_CURRENT_TEST"):
            try:
                cfg.save_env_updates(
                    {"LOCAL_LLM_GGUF_PATH": resolved, "LOCAL_LLM_MODEL": stem}
                )
            except Exception:
                pass
        _reload_engines_from_env(st)
        return {"ok": True, "model": stem, "path": resolved}

    @router.get("/api/doctor")
    async def system_doctor_api(request: Request) -> dict[str, Any]:
        st = request.app.state
        cfg = st.desktop_config
        checks: list[dict[str, str]] = []
        voice_caps, ggufs, disk_parts, disk_ok = await asyncio.to_thread(
            _collect_doctor_io_checks
        )

        # 1. LLM Providers
        has_cloud = bool(
            cfg.gemini_api_key
            or cfg.groq_api_key
            or cfg.cerebras_api_key
            or cfg.nvidia_api_key
            or cfg.openrouter_api_key
            or cfg.openai_api_key
        )
        checks.append(
            {
                "id": "llm",
                "label": "Brain Router",
                "status": "ok" if (has_cloud or cfg.local_llm_base_url) else "warn",
                "detail": st.orchestrator.llm.active_provider_name(),
            }
        )

        # 2. Voice Models (Silero VAD, Moonshine STT, Kokoro TTS)
        checks.append(
            {
                "id": "voice",
                "label": "Offline Voice Stack",
                "status": "ok"
                if voice_caps.get("moonshine_stt") and voice_caps.get("silero_vad")
                else "warn",
                "detail": (
                    f"STT={'OK' if voice_caps.get('moonshine_stt') else 'miss'} | "
                    f"VAD={'OK' if voice_caps.get('silero_vad') else 'miss'} | "
                    f"Kokoro={'OK' if voice_caps.get('kokoro_tts') else 'miss'}"
                ),
            }
        )

        # 3. Local GGUF Models
        checks.append(
            {
                "id": "local_llm",
                "label": "Local GGUF Weights",
                "status": "ok" if ggufs else "warn",
                "detail": f"{len(ggufs)} GGUF models ready"
                if ggufs
                else "No GGUFs found",
            }
        )

        # 4. Chrome Bridge
        checks.append(
            {
                "id": "chrome",
                "label": "Chrome Live Bridge",
                "status": "ok" if st.chrome_hub.is_connected else "warn",
                "detail": "Connected"
                if st.chrome_hub.is_connected
                else "Waiting for Chrome tab/extension",
            }
        )

        # 5. Display Safety Guard
        checks.append(
            {
                "id": "display_guard",
                "label": "DisplayLink Anti-Blackout Guard",
                "status": "ok" if not cfg.runtime.edge_halo_enabled else "warn",
                "detail": "EDGE_HALO_ENABLED=false (0% idle GPU)"
                if not cfg.runtime.edge_halo_enabled
                else "EDGE_HALO_ENABLED=true",
            }
        )

        # 6. Disk Free Space
        checks.append(
            {
                "id": "disk",
                "label": "Storage Headroom",
                "status": "ok" if disk_ok else "warn",
                "detail": " · ".join(disk_parts) or "Unknown",
            }
        )

        # 7. MCP & Telegram Remote Bridge
        mgr = getattr(st, "mcp_manager", None)
        mcp_connected = len(getattr(mgr, "_clients", {})) if mgr is not None else 0
        checks.append(
            {
                "id": "mcp",
                "label": "MCP Plugin Hub",
                "status": "ok" if mcp_connected > 0 else "warn",
                "detail": f"{mcp_connected} server(s) connected",
            }
        )
        tg = getattr(st, "telegram_bridge", None)
        checks.append(
            {
                "id": "telegram",
                "label": "Phone Remote Bridge",
                "status": "ok",
                "detail": "Active"
                if tg is not None and tg.is_active
                else (
                    "Configured (standby)"
                    if tg is not None and tg.is_configured()
                    else "Inactive (opt-in)"
                ),
            }
        )

        failed = sum(1 for c in checks if c["status"] == "fail")
        warned = sum(1 for c in checks if c["status"] == "warn")
        return {
            "ok": failed == 0,
            "summary": f"{len(checks) - warned - failed} OK · {warned} notes · {failed} errors",
            "checks": checks,
        }

    # -- New OpenJarvis Max-Integration Endpoints --------------------------

    @router.get("/api/openjarvis/summary")
    async def openjarvis_summary(request: Request) -> dict[str, Any]:
        st = request.app.state
        all_tools = st.registry.all_tools()
        oj_tools = sum(1 for t in all_tools if t.description.startswith("[OpenJarvis]"))
        skill_md_tools = sum(
            1 for t in all_tools if t.description.startswith("[Skill.md]")
        )
        mcp_tools = sum(1 for t in all_tools if t.description.startswith("[MCP:"))
        v8_tools = len(all_tools) - oj_tools - skill_md_tools - mcp_tools

        def _load_summary_sync() -> tuple[
            dict[str, Any], list[dict[str, Any]], int, int
        ]:
            eco = (
                st.store.get_ecosystem_summary()
                if hasattr(st.store, "get_ecosystem_summary")
                else {
                    "openjarvis_rust": RUST_AVAILABLE,
                    "knowledge_chunks": 0,
                    "pending_approvals": [],
                }
            )
            recent_traces: list[dict[str, Any]] = []
            traces_count = 0
            ts = getattr(st, "trace_store", None)
            if ts is not None:
                try:
                    traces_count = int(ts.count())
                    for tr in ts.list_traces(limit=8):
                        recent_traces.append(
                            {
                                "trace_id": tr.trace_id,
                                "query": tr.query[:120],
                                "agent": tr.agent,
                                "model": tr.model,
                                "outcome": tr.outcome,
                                "latency_s": round(tr.total_latency_seconds, 2),
                                "started_at": tr.started_at,
                            }
                        )
                except Exception:
                    pass
            return eco, recent_traces, traces_count, count_custom_skills()

        (
            (eco, recent_traces, traces_count, custom_skills),
            ollama_st,
        ) = await asyncio.gather(
            asyncio.to_thread(_load_summary_sync),
            asyncio.to_thread(st.orchestrator.llm.ollama_status, force=True)
            if hasattr(st.orchestrator.llm, "ollama_status")
            else asyncio.sleep(
                0,
                result={
                    "online": False,
                    "models": [],
                    "active_model": st.desktop_config.ollama_model,
                },
            ),
        )

        return {
            "ok": True,
            "openjarvis_rust": RUST_AVAILABLE,
            "agent_mode": getattr(st.orchestrator, "agent_mode", "jarvis_desktop"),
            "available_agents": sorted(set(AgentRegistry.keys()) | {"universal_os"}),
            "engine": st.orchestrator.llm.active_provider_name(),
            "ollama": ollama_st,
            "tool_count": len(all_tools),
            "v8_tools": v8_tools,
            "openjarvis_tools": oj_tools,
            "skill_md_count": skill_md_tools,
            "custom_skills_count": custom_skills,
            "mcp_tools_count": mcp_tools,
            "traces_count": traces_count,
            "recent_traces": recent_traces,
            **eco,
        }

    @router.post("/api/openjarvis/agent-mode")
    async def switch_agent_mode(
        payload: AgentModePayload, request: Request
    ) -> dict[str, Any]:
        st = request.app.state
        res = st.orchestrator.set_agent_mode(payload.agent_mode)
        await st.bus.emit(
            "openjarvis_event",
            event="agent_mode_changed",
            agent_mode=getattr(st.orchestrator, "agent_mode", "jarvis_desktop"),
        )
        return {
            **res,
            "available_agents": sorted(set(AgentRegistry.keys()) | {"universal_os"}),
        }

    @router.post("/api/openjarvis/connectors/sync")
    async def sync_connectors_api(
        request: Request, payload: ConnectorSyncPayload | None = None
    ) -> dict[str, Any]:
        st = request.app.state
        if not hasattr(st.store, "sync_connectors"):
            return {"ok": False, "error": "UnifiedDesktopStore not active"}
        vault = (
            payload.obsidian_vault_path
            if payload and payload.obsidian_vault_path is not None
            else st.desktop_config.runtime.obsidian_vault_path
        )

        def _sync_and_summarize() -> tuple[Any, dict[str, Any]]:
            synced = st.store.sync_connectors(vault or "")
            eco = st.store.get_ecosystem_summary()
            return synced, eco

        synced, eco = await asyncio.to_thread(_sync_and_summarize)
        _invalidate_telemetry_cache()
        return {
            "ok": True,
            "synced": synced,
            "knowledge_chunks": eco.get("knowledge_chunks", 0),
        }

    @router.post("/api/openjarvis/approvals/decide")
    async def decide_openjarvis_approval(
        payload: ApprovalDecidePayload, request: Request
    ) -> dict[str, Any]:
        st = request.app.state
        approvals = getattr(st.store, "approvals", None)
        if approvals is None:
            return {"ok": False, "error": "ApprovalStore not active"}
        act = approvals.get_action(payload.action_id)
        if act is None:
            return {"ok": False, "error": f"Unknown action '{payload.action_id}'"}
        new_status = "approved" if payload.approved else "denied"
        approvals.update_status(payload.action_id, new_status)
        if payload.remember:
            approvals.set_permission(
                act.permission_key,
                "always_approve" if payload.approved else "always_deny",
                approved=payload.approved,
            )
        gate_resolved = None
        if hasattr(st, "orchestrator") and hasattr(st.orchestrator, "gate"):
            gate_resolved = await st.orchestrator.gate.resolve(
                payload.action_id, payload.approved
            )
        _invalidate_telemetry_cache()
        return {
            "ok": True,
            "action_id": payload.action_id,
            "status": new_status,
            "gate_resolved": gate_resolved is not None,
        }

    @router.post("/api/openjarvis/learning/run")
    async def run_learning_cycle(request: Request) -> dict[str, Any]:
        st = request.app.state
        ts = getattr(st, "trace_store", None)
        if ts is None or (await asyncio.to_thread(ts.count)) == 0:
            return {
                "ok": True,
                "status": "skipped",
                "reason": "No recorded traces yet to learn from.",
            }
        try:
            from openjarvis.core.paths import get_config_dir
            from openjarvis.learning.learning_orchestrator import LearningOrchestrator

            lo = LearningOrchestrator(
                trace_store=ts, config_dir=get_config_dir() / "agents"
            )
            result = await asyncio.to_thread(lo.run)
            return {"ok": True, **result}
        except Exception as exc:
            return {"ok": False, "status": "error", "error": str(exc)}

    @router.get("/api/openjarvis/traces")
    async def list_openjarvis_traces(
        request: Request, limit: int = 15
    ) -> dict[str, Any]:
        ts = getattr(request.app.state, "trace_store", None)
        if ts is None:
            return {"traces": []}
        bounded = max(1, min(50, int(limit)))
        traces = await asyncio.to_thread(ts.list_traces, limit=bounded)
        rows = [
            {
                "trace_id": tr.trace_id,
                "query": tr.query,
                "agent": tr.agent,
                "model": tr.model,
                "engine": tr.engine,
                "outcome": tr.outcome,
                "latency_s": round(tr.total_latency_seconds, 2),
                "started_at": tr.started_at,
                "metadata": tr.metadata,
            }
            for tr in traces
        ]
        return {"traces": rows}

    # -- WebSockets --------------------------------------------------------

    @router.websocket("/ws/chrome")
    async def chrome_bridge_ws(ws: WebSocket) -> None:
        if not _is_allowed_ws_origin(ws, extension_only=True):
            await ws.close(code=1008)
            return
        await ws.app.state.chrome_hub.handle_ws(ws)

    @router.websocket("/ws")
    async def websocket_endpoint(ws: WebSocket) -> None:
        if not _is_allowed_ws_origin(ws, extension_only=False):
            await ws.close(code=1008)
            return
        expected_key = str(getattr(ws.app.state, "api_key", "") or "").strip()
        selected_proto: str | None = None
        if expected_key:
            from openjarvis.server.auth_middleware import authenticate_websocket

            ok, selected_proto = authenticate_websocket(ws, expected_key)
            if not ok:
                await ws.close(code=1008)
                return
        bus = ws.app.state.bus
        await bus.connect(ws, subprotocol=selected_proto)
        try:
            while True:
                await ws.receive_text()
        except WebSocketDisconnect:
            await bus.disconnect(ws)
        except Exception:
            await bus.disconnect(ws)

    @router.post("/api/shutdown")
    async def shutdown_server(request: Request) -> dict[str, Any]:
        srv = getattr(request.app.state, "uvicorn_server", None)
        if srv is not None:
            srv.should_exit = True
            return {"ok": True, "stopping": True}
        return {"ok": True, "stopping": False}

    return router


__all__ = [
    "AgentModePayload",
    "ApprovalDecidePayload",
    "ApprovalPayload",
    "ChatRequest",
    "ChromeLinkPayload",
    "ConnectorSyncPayload",
    "FileActionPayload",
    "LassoVisionPayload",
    "MediaQuickPayload",
    "RetranscribePayload",
    "RewritePayload",
    "RuntimePatch",
    "SettingsUpdate",
    "TimerCancelPayload",
    "TimerSnoozePayload",
    "create_hud_bridge_router",
]
