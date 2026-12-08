"""Bridge exposing all 90 Windows Physical Body tools (win32_hands) as native OpenJarvis BaseTool objects."""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import threading
from typing import Any

from openjarvis.core.registry import ToolRegistry as OpenJarvisToolRegistry
from openjarvis.core.types import ToolResult
from openjarvis.security.desktop_guard import DesktopSecurityGuard
from openjarvis.tools._stubs import BaseTool, ToolSpec
from openjarvis.win32_hands.permissions import (
    PermissionTier,
    ToolDef,
    ToolExecutionResult,
    ToolRegistry,
)

logger = logging.getLogger(__name__)

_CONFIRM_OPENJARVIS_TOOLS = frozenset(
    {
        "shell_exec",
        "docker_shell_exec",
        "code_interpreter",
        "code_interpreter_docker",
        "apply_patch",
        "file_write",
        "git_commit",
        "channel_send",
        "execute_pending_actions",
    }
)
_UNTRUSTED_OUTPUT_TOOLS = frozenset(
    {
        "browser_extract",
        "browser_axtree",
        "http_request",
        "knowledge_search",
        "scan_chunks",
        "digest_collect",
    }
)
_SKIP_OVERLAP_WITH_V8 = frozenset({"web_search", "get_weather"})


def _run_handler_sync(
    handler: Any,
    params: dict[str, Any],
    *,
    loop: asyncio.AbstractEventLoop | None = None,
) -> Any:
    """Execute sync or async desktop tool handlers cleanly from OpenJarvis worker threads."""
    if not inspect.iscoroutinefunction(handler):
        raw = handler(**params)
        if not inspect.isawaitable(raw):
            return raw
    else:
        raw = handler(**params)

    if loop is not None and loop.is_running():
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is not loop:
            fut = asyncio.run_coroutine_threadsafe(raw, loop)
            return fut.result(timeout=185.0)

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(raw)

    result_box: list[Any] = []
    err_box: list[BaseException] = []

    def _runner() -> None:
        try:
            result_box.append(asyncio.run(raw))
        except BaseException as exc:  # noqa: BLE001
            err_box.append(exc)

    t = threading.Thread(target=_runner, daemon=True)
    t.start()
    t.join()
    if err_box:
        raise err_box[0]
    return result_box[0] if result_box else None


def wrap_tool_def(
    tool_def: ToolDef,
    *,
    gate: Any | None = None,
    loop: asyncio.AbstractEventLoop | None = None,
) -> BaseTool:
    """Wrap one v8 ToolDef as a first-class OpenJarvis BaseTool without duplicating logic."""

    class _Win32DesktopTool(BaseTool):
        tool_id = tool_def.name
        tier = tool_def.tier.value

        @property
        def spec(self) -> ToolSpec:
            return ToolSpec(
                name=tool_def.name,
                description=tool_def.description,
                parameters=tool_def.parameters,
                category="win32_desktop",
                timeout_seconds=120.0,
            )

        def execute(self, **params: Any) -> ToolResult:
            try:
                if gate is not None:
                    raw = _run_handler_sync(
                        gate.execute, {"tool": tool_def, "args": params}, loop=loop
                    )
                else:
                    raw = _run_handler_sync(tool_def.handler, params, loop=loop)
                if isinstance(raw, ToolExecutionResult):
                    meta: dict[str, Any] = {
                        "tier": tool_def.tier.value,
                        "approved": raw.approved,
                    }
                    if raw.image_bytes:
                        meta["image_bytes"] = raw.image_bytes
                        meta["image_mime"] = raw.image_mime
                    return ToolResult(
                        tool_name=tool_def.name,
                        content=raw.to_text(),
                        success=raw.approved,
                        metadata=meta,
                    )
                if isinstance(raw, dict) and "_image_bytes" in raw:
                    copy_d = dict(raw)
                    img = copy_d.pop("_image_bytes")
                    mime = copy_d.pop("_image_mime", "image/png")
                    return ToolResult(
                        tool_name=tool_def.name,
                        content=json.dumps(copy_d, ensure_ascii=False, default=str),
                        success=True,
                        metadata={
                            "tier": tool_def.tier.value,
                            "image_bytes": img,
                            "image_mime": mime,
                        },
                    )
                text = (
                    raw
                    if isinstance(raw, str)
                    else json.dumps(raw, ensure_ascii=False, default=str)
                )
                return ToolResult(
                    tool_name=tool_def.name,
                    content=text,
                    success=True,
                    metadata={"tier": tool_def.tier.value},
                )
            except Exception as exc:
                logger.exception("Wrapped desktop tool '%s' failed", tool_def.name)
                return ToolResult(
                    tool_name=tool_def.name,
                    content=f"{type(exc).__name__}: {exc}",
                    success=False,
                )

    _Win32DesktopTool.__name__ = f"Win32Tool_{tool_def.name}"
    return _Win32DesktopTool()


def register_win32_tools_into_openjarvis(
    v8_registry: ToolRegistry,
    *,
    gate: Any | None = None,
    overwrite: bool = True,
) -> int:
    """Register every v8 tool definition into OpenJarvis global ToolRegistry for all 14+ agents."""
    count = 0
    for td in v8_registry.all_tools():
        if td.description.startswith(("[OpenJarvis]", "[Skill.md]")):
            continue
        wrapped = wrap_tool_def(td, gate=gate)
        tool_cls = type(wrapped)
        if OpenJarvisToolRegistry.contains(td.name):
            if not overwrite:
                continue
            OpenJarvisToolRegistry._entries().pop(td.name, None)  # type: ignore[attr-defined]
        OpenJarvisToolRegistry.register_value(td.name, tool_cls)
        count += 1
    return count


def _create_configured_openjarvis_tool(
    key: str,
    *,
    knowledge_store: Any | None = None,
    kg_backend: Any | None = None,
    engine: Any | None = None,
    model: str = "",
    base_dir: Any | None = None,
) -> BaseTool:
    """Instantiate an OpenJarvis native tool wired to active desktop stores and engine."""
    if key in ("knowledge_sql", "knowledge_search") and knowledge_store is not None:
        return OpenJarvisToolRegistry.create(key, store=knowledge_store)
    if key == "scan_chunks" and knowledge_store is not None:
        return OpenJarvisToolRegistry.create(
            key, store=knowledge_store, engine=engine, model=model
        )
    if (
        key
        in (
            "retrieval",
            "memory_store",
            "memory_retrieve",
            "memory_search",
            "memory_index",
        )
        and knowledge_store is not None
    ):
        return OpenJarvisToolRegistry.create(key, backend=knowledge_store)
    if (
        key in ("kg_add_entity", "kg_add_relation", "kg_query", "kg_neighbors")
        and kg_backend is not None
    ):
        return OpenJarvisToolRegistry.create(key, backend=kg_backend)
    if key == "memory_manage" and base_dir is not None:
        return OpenJarvisToolRegistry.create(key, memory_path=base_dir / "MEMORY.md")
    return OpenJarvisToolRegistry.create(key)


def register_openjarvis_extras_into_desktop(
    v8_registry: ToolRegistry,
    *,
    desktop_guard: DesktopSecurityGuard | None = None,
    store: Any | None = None,
    engine: Any | None = None,
    model: str = "",
) -> int:
    """Expose native OpenJarvis tools (`knowledge_sql`, `apply_patch`, `kg_*`, etc.) inside desktop orchestrator."""
    import importlib
    from pathlib import Path

    import openjarvis.tools as _oj_tools  # noqa: F401 — triggers OpenJarvis @ToolRegistry registrations

    if not OpenJarvisToolRegistry.contains("knowledge_sql"):
        for mod_name in getattr(_oj_tools, "_BUILTIN_TOOL_MODULES", ()):
            full = f"openjarvis.tools.{mod_name}"
            try:
                mod = importlib.import_module(full)
                importlib.reload(mod)
            except Exception:
                pass
    if not OpenJarvisToolRegistry.contains("digest_collect"):
        try:
            dc_mod = importlib.import_module("openjarvis.tools.digest_collect")
            importlib.reload(dc_mod)
        except Exception:
            pass

    guard = desktop_guard or DesktopSecurityGuard()
    knowledge_store = getattr(store, "knowledge", None)
    kg_backend = getattr(store, "kg", None)
    raw_db = str(getattr(store, "db_path", "")) if store is not None else ""
    base_dir = Path(raw_db).parent if raw_db and raw_db != ":memory:" else None

    added = 0
    for key in OpenJarvisToolRegistry.keys():
        if key in _SKIP_OVERLAP_WITH_V8 or v8_registry.get(key) is not None:
            continue
        try:
            oj_tool = _create_configured_openjarvis_tool(
                key,
                knowledge_store=knowledge_store,
                kg_backend=kg_backend,
                engine=engine,
                model=model,
                base_dir=base_dir,
            )
            spec = oj_tool.spec
        except Exception as exc:
            logger.debug("Skipping unavailable OpenJarvis tool '%s': %s", key, exc)
            continue

        tier = (
            PermissionTier.CONFIRM
            if key in _CONFIRM_OPENJARVIS_TOOLS
            else PermissionTier.AUTO_SAFE
        )

        def _make_handler(tool_obj: Any, tool_name: str):
            def _handler(**kwargs: Any) -> Any:
                res = tool_obj.execute(**kwargs)
                text = getattr(res, "content", str(res))
                if tool_name in _UNTRUSTED_OUTPUT_TOOLS:
                    text, _ = guard.guard_untrusted_tool_output(tool_name, text)
                return {
                    "ok": bool(getattr(res, "success", True)),
                    "result": text,
                    "metadata": getattr(res, "metadata", {}) or {},
                }

            return _handler

        v8_registry.add(
            ToolDef(
                name=key,
                description=f"[OpenJarvis] {spec.description}",
                parameters=spec.parameters or {"type": "object", "properties": {}},
                handler=_make_handler(oj_tool, key),
                tier=tier,
            )
        )
        added += 1
    return added


def load_openjarvis_skills_into_desktop(
    v8_registry: ToolRegistry,
    *,
    core_bus: Any | None = None,
    skill_dirs: list[Any] | None = None,
) -> int:
    """Load OpenClaw / Hermes / ~/.openjarvis SKILL.md skills cleanly into the desktop registry."""
    try:
        from pathlib import Path

        from openjarvis.core.events import EventBus as CoreEventBus
        from openjarvis.core.paths import get_config_dir
        from openjarvis.skills.manager import SkillManager

        dirs = list(skill_dirs or [])
        default_dir = get_config_dir() / "skills"
        if default_dir.is_dir():
            dirs.append(default_dir)
        if not dirs:
            return 0
        mgr = SkillManager(core_bus or CoreEventBus())
        mgr.discover([Path(d) for d in dirs])
        added = 0
        for st in mgr.get_skill_tools():
            if v8_registry.get(st.spec.name) is not None:
                continue

            def _make_skill_exec(tool_obj: Any):
                def _run(**kwargs: Any) -> Any:
                    r = tool_obj.execute(**kwargs)
                    return {"ok": bool(r.success), "result": r.content}

                return _run

            v8_registry.add(
                ToolDef(
                    name=st.spec.name,
                    description=f"[Skill.md] {st.spec.description}",
                    parameters=st.spec.parameters
                    or {"type": "object", "properties": {}},
                    handler=_make_skill_exec(st),
                    tier=PermissionTier.AUTO_SAFE,
                )
            )
            added += 1
        return added
    except Exception as exc:
        logger.debug("OpenJarvis SKILL.md loading skipped: %s", exc)
        return 0


__all__ = [
    "load_openjarvis_skills_into_desktop",
    "register_openjarvis_extras_into_desktop",
    "register_win32_tools_into_openjarvis",
    "wrap_tool_def",
]
