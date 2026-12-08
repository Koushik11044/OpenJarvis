"""HUD v8 + Chrome Extension + OpenJarvis Ecosystem FastAPI Bridge Router."""

from __future__ import annotations

import asyncio
import base64
import io
import logging
import os
import re
import subprocess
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
from openjarvis.win32_hands.config import ROOT_DIR, UPLOADS_DIR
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
    llm_provider: str | None = None
    ollama_model: str | None = None


class RewritePayload(BaseModel):
    instruction: str = (
        "Polish grammar, clarity, and flow while preserving exact intent."
    )


class SettingsUpdate(BaseModel):
    updates: dict[str, str] = {}
    windows_startup_enabled: bool | None = None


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


def _unpack_attachments(req: ChatRequest) -> tuple[bytes | None, str, str]:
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
            att_context = f"Saved file: {dest}\n{doc_info.get('content', '')}"
        except Exception as exc:
            att_context = f"Saved file: {dest} (binary or unreadable text: {exc})"

    return img_bytes, img_mime, att_context


def create_hud_bridge_router() -> APIRouter:
    """Create APIRouter exposing all JARVIS v8 HUD + Chrome + OpenJarvis ecosystem endpoints."""
    router = APIRouter()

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

        knowledge_chunks = 0
        pending_oj = 0
        if hasattr(st.store, "get_ecosystem_summary"):
            try:
                eco = st.store.get_ecosystem_summary()
                knowledge_chunks = int(eco.get("knowledge_chunks", 0))
                pending_oj = len(eco.get("pending_approvals", []))
            except Exception:
                pass
        traces_count = 0
        if getattr(st, "trace_store", None) is not None:
            try:
                traces_count = int(st.trace_store.count())
            except Exception:
                pass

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
            "custom_skills": count_custom_skills(),
            "active_watches": len(st.watch_manager.list_watches()),
            "target_window": st.window_tracker.last_title[:42],
            "keep_awake_enabled": cfg.runtime.keep_awake_enabled,
            "offline_mode": cfg.runtime.offline_mode,
            "ollama_online": bool(ollama_st.get("online")),
            "ollama_model": ollama_st.get("active_model", cfg.ollama_model),
            "scribe_active": st.meeting_scribe.is_active,
            "live_copilot_active": st.gemini_live.is_active,
            "hold_key_enabled": cfg.runtime.hold_key_enabled,
            "openjarvis_rust": RUST_AVAILABLE,
            "agent_mode": getattr(st.orchestrator, "agent_mode", "jarvis_desktop"),
            "tts_provider": cfg.tts_provider,
            "knowledge_chunks": knowledge_chunks,
            "traces_count": traces_count,
            "pending_approvals_count": pending_oj,
        }

    @router.get("/api/state")
    async def get_state(request: Request) -> dict[str, Any]:
        st = request.app.state
        cfg = st.desktop_config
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
            "ambient_autohide": cfg.runtime.ambient_autohide,
            "ambient_sleep_seconds": cfg.runtime.ambient_sleep_seconds,
            "obsidian_vault_path": cfg.runtime.obsidian_vault_path,
            "live_copilot_active": st.gemini_live.is_active,
            "keep_awake_enabled": cfg.runtime.keep_awake_enabled,
            "offline_mode": cfg.runtime.offline_mode,
            "active_provider": st.orchestrator.llm.active_provider_name(),
            "has_llm_key": st.orchestrator.llm.active_provider_name() != "unconfigured",
            "tool_count": len(st.registry.all_tools()),
            "pending_approvals": st.orchestrator.gate.pending_list(),
            "active_timers": st.store.get_active_timers(),
            "agent_mode": getattr(st.orchestrator, "agent_mode", "jarvis_desktop"),
            "tts_provider": cfg.tts_provider,
            "openjarvis_rust": RUST_AVAILABLE,
        }

    @router.get("/api/messages")
    async def list_recent_messages(request: Request, limit: int = 30) -> dict[str, Any]:
        msgs = request.app.state.store.get_recent_messages(
            limit=max(1, min(100, int(limit)))
        )
        return {"messages": msgs}

    @router.post("/api/chat")
    async def chat_async(req: ChatRequest, request: Request) -> dict[str, Any]:
        st = request.app.state
        try:
            img_bytes, img_mime, att_ctx = await asyncio.to_thread(
                _unpack_attachments, req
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
                speak_reply=req.speak_reply,
                image_bytes=img_bytes,
                image_mime=img_mime,
                attachment_context=att_ctx,
            ),
        )
        return {"queued": True}

    @router.post("/api/chat/sync")
    async def chat_sync(req: ChatRequest, request: Request) -> dict[str, Any]:
        st = request.app.state
        try:
            img_bytes, img_mime, att_ctx = await asyncio.to_thread(
                _unpack_attachments, req
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        reply = await st.orchestrator.handle_user_input(
            req.text,
            channel=req.channel,
            speak_reply=req.speak_reply,
            image_bytes=img_bytes,
            image_mime=img_mime,
            attachment_context=att_ctx,
        )
        return {"reply": reply}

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
        return await request.app.state.voice.trigger_push_to_talk()

    @router.post("/api/voice/dictate-toggle")
    async def toggle_wispr_dictation(request: Request) -> dict[str, Any]:
        return await request.app.state.dictation.toggle_dictation()

    @router.post("/api/voice/paste-last")
    async def paste_last_voice_transcript(request: Request) -> dict[str, Any]:
        return await request.app.state.dictation.paste_last_transcript()

    @router.get("/api/voice/sessions")
    async def get_voice_sessions_and_insights(request: Request) -> dict[str, Any]:
        store = request.app.state.store
        return {
            "sessions": store.list_voice_sessions(15),
            "insights": store.get_voice_insights(),
        }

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
        if patch.tts_provider is not None and patch.tts_provider.lower() in (
            "winrt",
            "edge",
            "sherpa",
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

        saved_provider = cfg.llm_provider
        saved_ollama = cfg.ollama_model
        saved_offline = cfg.runtime.offline_mode
        if env_persist and not os.environ.get("PYTEST_CURRENT_TEST"):
            try:
                cfg.save_env_updates(env_persist)
            except Exception:
                pass
        cfg.llm_provider = saved_provider
        cfg.ollama_model = saved_ollama
        cfg.runtime.offline_mode = saved_offline

        if llm_changed:
            for eng in (
                getattr(st, "oj_engine", None),
                getattr(getattr(st.orchestrator, "llm", None), "_engine", None),
            ):
                if eng is not None and hasattr(eng, "reload_from_env"):
                    eng.reload_from_env()

        await st.bus.set_status(
            st.bus.state,
            "Do Not Disturb active" if cfg.runtime.dnd_enabled else "Ready",
            dnd=cfg.runtime.dnd_enabled,
            tts=cfg.runtime.tts_enabled,
            wake_word=cfg.runtime.wake_word_enabled,
        )
        return {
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
            "ambient_autohide": cfg.runtime.ambient_autohide,
            "ambient_sleep_seconds": cfg.runtime.ambient_sleep_seconds,
            "obsidian_vault_path": cfg.runtime.obsidian_vault_path,
            "agent_mode": getattr(st.orchestrator, "agent_mode", "jarvis_desktop"),
            "tts_provider": cfg.tts_provider,
            "offline_mode": cfg.runtime.offline_mode,
            "llm_provider": cfg.llm_provider,
            "ollama_model": cfg.ollama_model,
        }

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
            "openrouter_model": cfg.openrouter_model,
            "tts_provider": cfg.tts_provider,
            "tts_voice": cfg.tts_voice,
            "tts_rate": cfg.tts_rate,
            "wake_word_threshold": cfg.wake_word_threshold,
            "hud_opacity": cfg.runtime.hud_opacity,
            "auto_duck_audio": cfg.runtime.auto_duck_audio,
            "edge_halo_enabled": cfg.runtime.edge_halo_enabled,
            "ui_sound_enabled": cfg.runtime.ui_sound_enabled,
            "hud_theme": cfg.runtime.hud_theme,
            "hold_key_enabled": cfg.runtime.hold_key_enabled,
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
            for eng in (
                getattr(st, "oj_engine", None),
                getattr(getattr(st.orchestrator, "llm", None), "_engine", None),
            ):
                if eng is not None and hasattr(eng, "reload_from_env"):
                    eng.reload_from_env()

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
            "ambient_autohide": cfg.runtime.ambient_autohide,
            "ambient_sleep_seconds": cfg.runtime.ambient_sleep_seconds,
            "obsidian_vault_path": cfg.runtime.obsidian_vault_path,
            "wake_word_threshold": cfg.wake_word_threshold,
            "tts_rate": cfg.tts_rate,
            "tts_provider": cfg.tts_provider,
            "agent_mode": getattr(st.orchestrator, "agent_mode", "jarvis_desktop"),
        }

    @router.post("/api/briefing")
    async def run_briefing(request: Request) -> dict[str, str]:
        summary = await request.app.state.proactive.trigger_briefing_now()
        return {"summary": summary}

    @router.post("/api/history/clear")
    async def clear_history(request: Request) -> dict[str, bool]:
        request.app.state.store.clear_messages()
        return {"cleared": True}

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

        ollama_st = (
            await asyncio.to_thread(st.orchestrator.llm.ollama_status, force=True)
            if hasattr(st.orchestrator.llm, "ollama_status")
            else {
                "online": False,
                "models": [],
                "active_model": st.desktop_config.ollama_model,
            }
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
            "custom_skills_count": count_custom_skills(),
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
        synced = await asyncio.to_thread(st.store.sync_connectors, vault or "")
        eco = st.store.get_ecosystem_summary()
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
        if ts is None or ts.count() == 0:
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
            for tr in ts.list_traces(limit=max(1, min(50, int(limit))))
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
        expected_key = (
            getattr(ws.app.state, "api_key", "")
            or os.environ.get("OPENJARVIS_API_KEY", "")
        ).strip()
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
