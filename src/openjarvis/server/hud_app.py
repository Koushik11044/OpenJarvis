"""Unified OpenJarvis + J.A.R.V.I.S. v8 FastAPI Application Factory."""

from __future__ import annotations

import asyncio
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI

from openjarvis.agents.guarded_desktop import GuardedDesktopOrchestrator
from openjarvis.core.config import JarvisConfig as OJConfig
from openjarvis.core.config import load_config as load_oj_config
from openjarvis.core.events import Event, EventType
from openjarvis.core.events import EventBus as CoreEventBus
from openjarvis.engine.dual_gear import DualGearEngine
from openjarvis.memory.unified_desktop_store import UnifiedDesktopStore
from openjarvis.scheduler.scheduler import TaskScheduler
from openjarvis.scheduler.store import SchedulerStore
from openjarvis.server.app import create_app
from openjarvis.server.hud_bridge_routes import create_hud_bridge_router
from openjarvis.tools.win32_pack import (
    load_openjarvis_skills_into_desktop,
    register_openjarvis_extras_into_desktop,
    register_win32_tools_into_openjarvis,
)
from openjarvis.traces.store import TraceStore
from openjarvis.voice_desktop.dictation import (
    DictationController,
    register_dictation_tools,
)
from openjarvis.voice_desktop.gemini_live import GeminiLiveCopilot
from openjarvis.voice_desktop.listener import VoiceListener
from openjarvis.voice_desktop.smart_trigger import SmartHoldTrigger
from openjarvis.voice_desktop.stt import STTProvider
from openjarvis.voice_desktop.tts import NeuralTTS
from openjarvis.win32_hands.agent_browser_tool import register_agent_browser_tools
from openjarvis.win32_hands.app_hands import register_app_hands_tools
from openjarvis.win32_hands.app_notes_bridge import (
    create_app_notes_store,
    register_app_notes_tools,
)
from openjarvis.win32_hands.browser import BraveController, register_browser_tools
from openjarvis.win32_hands.browser_use_tool import register_browser_use_tools
from openjarvis.win32_hands.bus import EventBus
from openjarvis.win32_hands.chrome_bridge import (
    ChromeBridgeHub,
    register_chrome_bridge_tools,
)
from openjarvis.win32_hands.clipboard_vault import (
    ClipboardVaultWatcher,
    register_clipboard_vault_tools,
)
from openjarvis.win32_hands.config import DATA_DIR, JarvisConfig, load_config
from openjarvis.win32_hands.desktop_agent import (
    ExternalWindowTracker,
    ensure_per_monitor_dpi_aware,
    register_desktop_agent_tools,
)
from openjarvis.win32_hands.dev_workflow import register_dev_tools
from openjarvis.win32_hands.documents import register_document_tools
from openjarvis.win32_hands.mcp_bridge import (
    McpBridgeManager,
    register_mcp_bridge_tools,
)
from openjarvis.win32_hands.meeting_scribe import (
    SystemAudioScribe,
    register_meeting_scribe_tools,
)
from openjarvis.win32_hands.memory_extractor import register_memory_tools
from openjarvis.win32_hands.memory_store import MemoryStore
from openjarvis.win32_hands.ntfy_alerts import register_ntfy_alert_tools
from openjarvis.win32_hands.open_interpreter import register_open_interpreter_tools
from openjarvis.win32_hands.permissions import ToolRegistry
from openjarvis.win32_hands.powertoys_os import register_powertoys_os_tools
from openjarvis.win32_hands.proactive import (
    OrchestratorSchedulerBridge,
    ProactiveDaemon,
    register_scheduler_tools,
)
from openjarvis.win32_hands.productivity import register_productivity_tools
from openjarvis.win32_hands.remote_bridge import TelegramRemoteBridge
from openjarvis.win32_hands.routines import register_routine_tools
from openjarvis.win32_hands.screen_ink import (
    NumberedControlSession,
    register_screen_ink_tools,
)
from openjarvis.win32_hands.second_brain import register_second_brain_tools
from openjarvis.win32_hands.smtc_media import (
    SmtcMediaWatcher,
    register_smtc_media_tools,
)
from openjarvis.win32_hands.swarm_agents import register_swarm_tools
from openjarvis.win32_hands.uia_bridge import register_uia_bridge_tools
from openjarvis.win32_hands.undo_manager import UndoManager, register_undo_tools
from openjarvis.win32_hands.v7_workflows import register_v7_workflow_tools
from openjarvis.win32_hands.vision import register_vision_tools
from openjarvis.win32_hands.visual_grounding import register_visual_grounding_tools
from openjarvis.win32_hands.watchers import (
    BackgroundWatchManager,
    register_watcher_tools,
)
from openjarvis.win32_hands.web_info import register_web_tools
from openjarvis.win32_hands.windows_os import register_windows_tools
from openjarvis.win32_hands.workspace_recall import (
    ActivityRecallWatcher,
    register_workspace_recall_tools,
)
from openjarvis.win32_hands.youtube_intel import register_youtube_intel_tools

logger = logging.getLogger("jarvis.hud_app")
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

_DESKTOP_CORS_ORIGINS = [
    "file://",
    "http://127.0.0.1:8765",
    "http://localhost:8765",
    "http://127.0.0.1:5173",
    "http://localhost:5173",
    "tauri://localhost",
    "http://tauri.localhost",
    "https://tauri.localhost",
]


def _resolve_oj_config_and_trace_db(
    custom_store: MemoryStore | None,
) -> tuple[OJConfig, str]:
    """Keep OpenJarvis TOML config + trace DB isolated cleanly when running with custom test stores."""
    try:
        oj_cfg = load_oj_config()
    except Exception:
        oj_cfg = OJConfig()

    if custom_store is not None:
        raw_path = str(getattr(custom_store, "db_path", ""))
        if raw_path == ":memory:":
            trace_db = ":memory:"
        elif raw_path:
            trace_db = str(Path(raw_path).parent / "openjarvis_traces.db")
        else:
            trace_db = str(DATA_DIR / "openjarvis_traces.db")
    else:
        trace_db = str(DATA_DIR / "openjarvis_traces.db")
    return oj_cfg, trace_db


def _resolve_scheduler_db(custom_store: MemoryStore | None) -> str:
    """Keep OpenJarvis SchedulerStore isolated under custom test stores."""
    if custom_store is not None:
        raw_path = str(getattr(custom_store, "db_path", ""))
        if raw_path == ":memory:":
            return ":memory:"
        if raw_path:
            return str(Path(raw_path).parent / "openjarvis_scheduler.db")
    return str(DATA_DIR / "openjarvis_scheduler.db")


def create_jarvis_app(
    *,
    custom_config: JarvisConfig | None = None,
    custom_store: MemoryStore | None = None,
    enable_hardware_loops: bool = True,
) -> FastAPI:
    """Create the single unified OpenJarvis + J.A.R.V.I.S. v8 FastAPI application."""
    desktop_config = custom_config or load_config()
    core_bus = CoreEventBus()
    bus = EventBus(core_bus=core_bus)

    owns_store = custom_store is None
    store: MemoryStore = (
        custom_store
        if custom_store is not None
        else UnifiedDesktopStore(run_backfill=False)
    )
    registry = ToolRegistry()
    brave = BraveController(desktop_config)
    window_tracker = ExternalWindowTracker()
    chrome_hub = ChromeBridgeHub()

    oj_cfg, trace_db_path = _resolve_oj_config_and_trace_db(custom_store)
    oj_cfg.traces.enabled = False  # Lifecycle managed cleanly on startup/shutdown below
    trace_store: TraceStore | None = None
    if enable_hardware_loops:
        try:
            trace_store = TraceStore(db_path=trace_db_path)
        except Exception as exc:
            logger.debug("TraceStore initialization skipped: %s", exc)

    oj_engine = DualGearEngine()
    tts = NeuralTTS(desktop_config, bus)
    stt = STTProvider(desktop_config, store=store)
    approval_store = getattr(store, "approvals", None)
    app_notes = create_app_notes_store()
    numbered_session = NumberedControlSession(bus=bus, tracker=window_tracker)

    orchestrator = GuardedDesktopOrchestrator(
        engine=oj_engine,
        model=desktop_config.groq_model,
        config=desktop_config,
        bus=bus,
        store=store,
        registry=registry,
        core_bus=core_bus,
        approval_store=approval_store,
        trace_store=trace_store,
        tracker=window_tracker,
        numbered_session=numbered_session,
        app_notes=app_notes,
        speak_fn=tts.speak if enable_hardware_loops else None,
        speak_stream_fn=tts.speak_stream if enable_hardware_loops else None,
        stop_speech_fn=tts.stop if enable_hardware_loops else None,
    )

    watch_manager = BackgroundWatchManager(
        orchestrator=orchestrator, chrome_hub=chrome_hub
    )
    clipboard_watcher = ClipboardVaultWatcher(store, bus=bus)
    undo_manager = UndoManager()
    _mic_waiter: list[Any] = []

    def _wait_mic(t: float = 0.4) -> bool:
        return bool(_mic_waiter[0](t)) if _mic_waiter else True

    def _voice_barge_in() -> Any:
        return orchestrator.interrupt(cancel_approvals=False)

    dictation = DictationController(
        config=desktop_config,
        bus=bus,
        store=store,
        stt=stt,
        llm=orchestrator.llm,
        tracker=window_tracker,
        undo_manager=undo_manager,
        on_barge_in=_voice_barge_in,
        mic_release_fn=_wait_mic,
    )
    gemini_live = GeminiLiveCopilot(
        desktop_config,
        bus,
        mic_release_fn=_wait_mic,
        registry=registry,
        gate=orchestrator.gate,
        tracker=window_tracker,
        orchestrator=orchestrator,
        app_notes=app_notes,
    )
    smart_trigger = SmartHoldTrigger(
        config=desktop_config,
        bus=bus,
        tracker=window_tracker,
        dictation=dictation,
        on_agent_command=lambda txt: orchestrator.handle_user_input(
            txt, channel="voice", speak_reply=True
        ),
        on_barge_in=_voice_barge_in,
        mic_release_fn=_wait_mic,
    )
    meeting_scribe = SystemAudioScribe(stt=stt, store=store, bus=bus)
    smtc_watcher = SmtcMediaWatcher(bus)
    recall_watcher = ActivityRecallWatcher(store, window_tracker)
    mcp_manager = McpBridgeManager(
        registry,
        on_reload=lambda: register_win32_tools_into_openjarvis(
            registry, gate=orchestrator.gate
        ),
    )
    telegram_bridge = TelegramRemoteBridge(desktop_config, orchestrator, bus, stt=stt)
    orchestrator.phone_notify_fn = telegram_bridge.send_notification

    # Register all 90 J.A.R.V.I.S. v8 Windows Physical Body & Productivity tools
    register_windows_tools(registry)
    register_vision_tools(registry, tracker=window_tracker)
    register_visual_grounding_tools(registry, window_tracker)
    register_screen_ink_tools(registry, bus=bus, tracker=window_tracker)
    register_app_hands_tools(
        registry,
        bus=bus,
        tracker=window_tracker,
        gate_getter=lambda: orchestrator.gate,
    )
    register_web_tools(registry)
    register_productivity_tools(registry, store, config=desktop_config)
    register_ntfy_alert_tools(registry, desktop_config)
    register_browser_tools(
        registry, brave, chrome_hub=chrome_hub, tracker=window_tracker
    )
    register_agent_browser_tools(registry, desktop_config)
    register_browser_use_tools(registry, desktop_config)
    register_chrome_bridge_tools(registry, chrome_hub, window_tracker, desktop_config)
    register_youtube_intel_tools(registry, chrome_hub)
    register_clipboard_vault_tools(registry, store)
    register_desktop_agent_tools(registry, window_tracker)
    register_uia_bridge_tools(registry, window_tracker)
    register_app_notes_tools(registry, app_notes)
    register_smtc_media_tools(registry)
    register_powertoys_os_tools(registry, desktop_config, window_tracker)
    register_workspace_recall_tools(registry, store, chrome_hub, desktop_config)
    register_second_brain_tools(registry, store, bus)
    register_swarm_tools(registry, orchestrator.llm, bus)
    register_mcp_bridge_tools(registry, mcp_manager)
    register_dictation_tools(registry, store)
    register_undo_tools(registry, undo_manager)
    register_v7_workflow_tools(
        registry,
        config=desktop_config,
        store=store,
        llm=orchestrator.llm,
        bus=bus,
    )
    register_meeting_scribe_tools(registry, meeting_scribe)
    register_memory_tools(registry, store)
    register_document_tools(registry)
    register_dev_tools(registry)
    register_open_interpreter_tools(registry, gate_getter=lambda: orchestrator.gate)
    register_watcher_tools(registry, watch_manager)
    register_routine_tools(
        registry,
        store,
        desktop_config,
        bus,
        gate_getter=lambda: orchestrator.gate,
    )

    scheduler_db_path = _resolve_scheduler_db(custom_store)
    if scheduler_db_path != ":memory:":
        Path(scheduler_db_path).parent.mkdir(parents=True, exist_ok=True)
    scheduler_store = SchedulerStore(scheduler_db_path)
    scheduler_bridge = OrchestratorSchedulerBridge(
        orchestrator=orchestrator,
        config=desktop_config,
        bus=bus,
        core_bus=core_bus,
    )
    task_scheduler = TaskScheduler(
        scheduler_store,
        system=scheduler_bridge,
        poll_interval=max(1, int(getattr(oj_cfg.scheduler, "poll_interval", 60) or 60)),
        bus=scheduler_bridge,
    )
    register_scheduler_tools(registry, task_scheduler)

    # Unify native OpenJarvis tools (~54 extras) + SKILL.md skills + 144 tools into OpenJarvis ToolRegistry
    register_openjarvis_extras_into_desktop(
        registry,
        desktop_guard=orchestrator._guard,
        store=store,
        engine=oj_engine,
        model=desktop_config.groq_model,
    )
    load_openjarvis_skills_into_desktop(registry, core_bus=core_bus)
    from openjarvis.core.tool_pruner import register_tool_search_meta

    register_tool_search_meta(registry)
    register_win32_tools_into_openjarvis(registry, gate=orchestrator.gate)

    proactive = ProactiveDaemon(
        config=desktop_config, store=store, orchestrator=orchestrator
    )
    voice = VoiceListener(
        config=desktop_config,
        bus=bus,
        stt=stt,
        on_utterance=lambda txt: orchestrator.handle_user_input(
            txt, channel="voice", speak_reply=True
        ),
        on_barge_in=lambda: orchestrator.interrupt(cancel_approvals=False),
        is_external_mic_busy=lambda: (
            bool(smart_trigger._capturing)
            or bool(dictation._recording)
            or bool(desktop_config.runtime.live_copilot_active)
        ),
    )
    _mic_waiter.append(voice.wait_mic_released)
    if enable_hardware_loops:
        orchestrator.on_voice_turn_done = voice.arm_followup_window

    # Ensure all 23 OpenJarvis agents stay registered if a test fixture cleared registries
    import importlib
    import sys

    from openjarvis.core.registry import AgentRegistry as _OJAgentRegistry

    if not _OJAgentRegistry.contains("jarvis_desktop") or not _OJAgentRegistry.contains(
        "deep_research"
    ):
        for _mod_name in sorted(
            [
                m
                for m in sys.modules
                if m.startswith("openjarvis.agents.") and not m.endswith("._stubs")
            ],
            key=lambda n: (-n.count("."), n),
        ):
            try:
                importlib.reload(sys.modules[_mod_name])
            except Exception:
                pass
        if "openjarvis.agents" in sys.modules:
            try:
                importlib.reload(sys.modules["openjarvis.agents"])
            except Exception:
                pass

    # Build the OpenJarvis API server and mount HUD v8 + OpenJarvis ecosystem routes cleanly
    api_key = os.environ.get("OPENJARVIS_API_KEY", "").strip()
    app = create_app(
        engine=oj_engine,
        model=desktop_config.groq_model,
        agent=orchestrator,
        bus=core_bus,
        engine_name="dual_gear",
        agent_name="jarvis_desktop",
        memory_backend=getattr(store, "knowledge", None),
        own_memory_backend=False,
        config=oj_cfg,
        api_key=api_key,
        cors_origins=_DESKTOP_CORS_ORIGINS,
    )

    # Restore desktop contracts on app.state after create_app() setup (ws_router already captured core_bus)
    app.state.oj_config = oj_cfg
    app.state.core_bus = core_bus
    app.state.oj_engine = oj_engine
    app.state.trace_store = trace_store
    app.state.desktop_config = desktop_config
    app.state.bus = bus
    app.state.store = store
    app.state.registry = registry
    app.state.orchestrator = orchestrator
    app.state.proactive = proactive
    app.state.chrome_hub = chrome_hub
    app.state.window_tracker = window_tracker
    app.state.watch_manager = watch_manager
    app.state.clipboard_watcher = clipboard_watcher
    app.state.dictation = dictation
    app.state.undo_manager = undo_manager
    app.state.gemini_live = gemini_live
    app.state.smart_trigger = smart_trigger
    app.state.app_notes = app_notes
    app.state.numbered_session = numbered_session
    app.state.meeting_scribe = meeting_scribe
    app.state.recall_watcher = recall_watcher
    app.state.mcp_manager = mcp_manager
    app.state.voice = voice
    app.state.tts = tts
    app.state.stt = stt
    app.state.brave = brave
    app.state.telegram_bridge = telegram_bridge
    app.state.scheduler_store = scheduler_store
    app.state.task_scheduler = task_scheduler

    app.include_router(create_hud_bridge_router())

    bridge_subs: list[tuple[EventType, Any]] = []
    backfill_task: asyncio.Task[Any] | None = None

    def _spawn_bg_task(coro: Any) -> asyncio.Task[Any]:
        bg_tasks = getattr(app.state, "_bg_tasks", None)
        if bg_tasks is None:
            bg_tasks = set()
            app.state._bg_tasks = bg_tasks
        task = asyncio.create_task(coro)
        bg_tasks.add(task)
        task.add_done_callback(bg_tasks.discard)
        return task

    async def _startup_desktop_runtime() -> None:
        nonlocal trace_store, backfill_task
        if trace_store is None:
            try:
                trace_store = TraceStore(db_path=trace_db_path)
                app.state.trace_store = trace_store
                orchestrator._trace_store = trace_store
            except Exception as exc:
                logger.debug("TraceStore startup skipped: %s", exc)

        loop = asyncio.get_running_loop()
        scheduler_bridge.set_loop(loop)
        task_scheduler.start()

        def _forward_core_event(event: Event) -> None:
            payload: dict[str, Any] = {"event": event.event_type.value}
            if event.event_type == EventType.TRACE_COMPLETE:
                tr = (event.data or {}).get("trace")
                if tr is not None:
                    payload["trace_id"] = getattr(tr, "trace_id", "")
                    payload["agent"] = getattr(tr, "agent", "")
            elif isinstance(event.data, dict):
                payload["data"] = {
                    k: v
                    for k, v in event.data.items()
                    if isinstance(v, (str, int, float, bool))
                }
            try:
                loop.call_soon_threadsafe(
                    lambda p=payload: asyncio.create_task(
                        bus.emit("openjarvis_event", **p)
                    )
                )
            except RuntimeError:
                pass

        for ev_name in ("TRACE_COMPLETE", "AGENT_STALL_DETECTED", "SECURITY_ALERT"):
            ev_type = getattr(EventType, ev_name, None)
            if ev_type is not None:
                core_bus.subscribe(ev_type, _forward_core_event)
                bridge_subs.append((ev_type, _forward_core_event))

        if owns_store and isinstance(store, UnifiedDesktopStore):
            backfill_task = asyncio.create_task(
                asyncio.to_thread(store.backfill_knowledge_and_kg)
            )
        if enable_hardware_loops and mcp_manager.configured_servers():
            _spawn_bg_task(mcp_manager.reload_servers())
        if enable_hardware_loops:
            ensure_per_monitor_dpi_aware()
            window_tracker.start()
            proactive.start()
            watch_manager.start()
            clipboard_watcher.start(loop)
            smtc_watcher.start()
            recall_watcher.start()
            voice.start(loop)
            smart_trigger.start(loop)
            if telegram_bridge.is_configured():
                _spawn_bg_task(telegram_bridge.start())
        logger.info(
            "Unified OpenJarvis + JARVIS v8 online on http://%s:%d (%d tools loaded)",
            desktop_config.backend_host,
            desktop_config.backend_port,
            len(registry.all_tools()),
        )

    async def _shutdown_desktop_runtime() -> None:
        for ev_type, fn in bridge_subs:
            try:
                core_bus.unsubscribe(ev_type, fn)
            except Exception:
                pass
        bridge_subs.clear()

        smart_trigger.stop()
        await telegram_bridge.stop()
        await gemini_live.stop()
        meeting_scribe.stop_session()
        await smtc_watcher.aclose()
        await stt.aclose()
        recall_watcher.stop()
        clipboard_watcher.stop()
        watch_manager.stop()
        window_tracker.stop()
        voice.stop()
        proactive.stop()
        task_scheduler.stop()
        scheduler_bridge.set_loop(None)
        await brave.close()
        mcp_manager.close_all()
        try:
            import subprocess as _sub

            from openjarvis.win32_hands.agent_browser_tool import (
                find_agent_browser_binary,
            )

            ab_bin = find_agent_browser_binary()
            if ab_bin:
                await asyncio.to_thread(
                    _sub.run,
                    [ab_bin, "--session", "jarvis", "close"],
                    capture_output=True,
                    timeout=3.0,
                    creationflags=getattr(_sub, "CREATE_NO_WINDOW", 0x08000000),
                )
        except Exception:
            pass
        try:
            from openjarvis.tools.browser import _session as _pw_session

            _pw_session.close()
        except Exception:
            pass
        pending_bg = list(getattr(app.state, "_bg_tasks", ()))
        for t in pending_bg:
            t.cancel()
        if pending_bg:
            try:
                await asyncio.gather(*pending_bg, return_exceptions=True)
            except Exception:
                pass
        try:
            await orchestrator.llm.aclose()
        except Exception:
            pass

        if trace_store is not None:
            try:
                trace_store.close()
            except Exception:
                pass
        try:
            scheduler_store.close()
        except Exception:
            pass
        if backfill_task is not None:
            try:
                await backfill_task
            except Exception:
                pass
        if owns_store:
            try:
                store.close()
            except Exception:
                pass

    prev_lifespan = app.router.lifespan_context

    @asynccontextmanager
    async def _desktop_lifespan(target_app: FastAPI):
        async with prev_lifespan(target_app):
            await _startup_desktop_runtime()
            try:
                yield
            finally:
                await _shutdown_desktop_runtime()

    app.router.lifespan_context = _desktop_lifespan
    return app


_LAZY_APP: FastAPI | None = None


def __getattr__(name: str) -> Any:
    """Lazy PEP 562 accessor for `uvicorn openjarvis.server.hud_app:app` without double-init on import."""
    global _LAZY_APP
    if name == "app":
        if _LAZY_APP is None:
            _LAZY_APP = create_jarvis_app()
        return _LAZY_APP
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def main() -> None:
    import uvicorn

    from openjarvis.server.auth_middleware import check_bind_safety

    cfg = load_config()
    check_bind_safety(
        cfg.backend_host,
        api_key=os.environ.get("OPENJARVIS_API_KEY", "").strip(),
    )
    created_app = create_jarvis_app()
    uv_cfg = uvicorn.Config(
        created_app,
        host=cfg.backend_host,
        port=cfg.backend_port,
        reload=False,
        log_level="info",
    )
    server = uvicorn.Server(uv_cfg)
    created_app.state.uvicorn_server = server
    server.run()


if __name__ == "__main__":
    main()


__all__ = ["app", "create_jarvis_app", "main"]  # noqa: F822 (lazy PEP 562 `app`)
