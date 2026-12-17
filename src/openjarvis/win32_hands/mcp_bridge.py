"""Universal Model Context Protocol (MCP) Stdio Client Bridge (`data/mcp_servers.json`)."""

from __future__ import annotations

import asyncio
import base64
import ctypes
import json
import logging
import os
import re
import shutil
import subprocess
from ctypes import wintypes
from pathlib import Path
from typing import Any, Callable

from openjarvis.mcp.client import MCPClient
from openjarvis.mcp.transport import StdioTransport
from openjarvis.security.subprocess_sandbox import build_safe_env
from openjarvis.win32_hands.config import MCP_CONFIG_PATH
from openjarvis.win32_hands.permissions import PermissionTier, ToolRegistry

logger = logging.getLogger("jarvis.mcp_bridge")

_SAFE_READ_PREFIX = re.compile(
    r"^(?:get|list|read|search|query|fetch|inspect|state|snapshot|scrape|wait|displayinventory|screenshot)_?",
    re.I,
)
_CONFIRM_MCP_RE = re.compile(
    r"(?:shell|powershell|cmd|bash|exec|delete|remove|rm|kill|shutdown|format)",
    re.I,
)
_UI_GUARD_MCP_RE = re.compile(
    r"(?:click|type|move|drag|scroll|shortcut|hotkey|key|app|clipboard|multiselect|multiedit)",
    re.I,
)
_CLICK_MCP_RE = re.compile(
    r"(?:click|move|drag|type|scroll|multiselect|multiedit)", re.I
)


def _extract_xy_pairs(kwargs: dict[str, Any]) -> list[tuple[int, int]]:
    pairs: list[tuple[int, int]] = []
    if "x" in kwargs and "y" in kwargs:
        try:
            pairs.append((int(kwargs["x"]), int(kwargs["y"])))
        except (TypeError, ValueError):
            pass
    for key in ("loc", "to_loc", "coordinates", "point"):
        val = kwargs.get(key)
        if isinstance(val, (list, tuple)) and len(val) >= 2:
            try:
                pairs.append((int(val[0]), int(val[1])))
            except (TypeError, ValueError):
                pass
    return pairs


def _validate_virtual_screen_coords(kwargs: dict[str, Any]) -> str | None:
    """Reject out-of-bounds desktop click coordinates so models inspect first instead of hallucinating."""
    pairs = _extract_xy_pairs(kwargs)
    if not pairs:
        return None
    try:
        user32 = ctypes.windll.user32
        vx = int(user32.GetSystemMetrics(76))  # SM_XVIRTUALSCREEN
        vy = int(user32.GetSystemMetrics(77))  # SM_YVIRTUALSCREEN
        vw = int(user32.GetSystemMetrics(78))  # SM_CXVIRTUALSCREEN
        vh = int(user32.GetSystemMetrics(79))  # SM_CYVIRTUALSCREEN
    except Exception:
        return None
    if vw <= 0 or vh <= 0:
        return None
    for x, y in pairs:
        if x < vx or x > (vx + vw) or y < vy or y > (vy + vh):
            return (
                f"Coordinates ({x}, {y}) are outside screen bounds "
                f"({vx}..{vx + vw}, {vy}..{vy + vh}). Call Snapshot/State-Tool first to read real element coordinates."
            )
    return None


def _classify_mcp_tier(raw_tname: str, srv_name: str = "") -> PermissionTier:
    if _CONFIRM_MCP_RE.search(raw_tname):
        return PermissionTier.CONFIRM
    if _SAFE_READ_PREFIX.match(raw_tname):
        return PermissionTier.AUTO_READ
    if "windows" in srv_name.lower() and _UI_GUARD_MCP_RE.search(raw_tname):
        return PermissionTier.AUTO_SAFE
    return PermissionTier.CONFIRM


_WIN_SAFE_PASSTHROUGH = [
    "SYSTEMDRIVE",
    "SYSTEMROOT",
    "HOMEDRIVE",
    "HOMEPATH",
    "COMSPEC",
    "WINDIR",
    "TEMP",
    "TMP",
    "USERPROFILE",
    "LOCALAPPDATA",
    "APPDATA",
    "PROGRAMFILES",
    "PROGRAMFILES(X86)",
    "PATHEXT",
    "NUMBER_OF_PROCESSORS",
    "NODE_PATH",
    "NPM_CONFIG_CACHE",
    "NPM_CONFIG_PREFIX",
    "UV_CACHE_DIR",
    "PIP_CACHE_DIR",
    "HF_HOME",
]


def load_mcp_config(config_path: Path | None = None) -> dict[str, dict[str, Any]]:
    path = config_path or MCP_CONFIG_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_text(json.dumps({"mcpServers": {}}, indent=2), encoding="utf-8")
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        servers = raw.get("mcpServers")
        return servers if isinstance(servers, dict) else {}
    except Exception as exc:
        logger.warning("Invalid mcp_servers.json (%s)", exc)
        return {}


def _build_mcp_env(spec: dict[str, Any]) -> dict[str, str]:
    extra_env = {
        "PYTHONIOENCODING": "utf-8",
        "NO_COLOR": "1",
        **{str(k): str(v) for k, v in (spec.get("env") or {}).items()},
    }
    return build_safe_env(passthrough=_WIN_SAFE_PASSTHROUGH, extra=extra_env)


def _extract_mcp_images(raw: dict[str, Any]) -> dict[str, Any]:
    """Extract base64 MCP image blocks into `_image_bytes` so giant base64 strings never blow LLM tool budgets."""
    if not isinstance(raw, dict):
        return raw
    content = raw.get("content")
    if not isinstance(content, list):
        return raw

    out = dict(raw)
    cleaned_blocks: list[Any] = []
    extracted_img: bytes | None = None
    extracted_mime = "image/png"
    for item in content:
        if isinstance(item, dict) and str(item.get("type") or "").lower() == "image":
            b64_data = str(item.get("data") or "")
            if b64_data and extracted_img is None:
                try:
                    extracted_img = base64.b64decode(b64_data)
                    extracted_mime = str(item.get("mimeType") or "image/png")
                except Exception:
                    extracted_img = None
            cleaned_blocks.append(
                {"type": "text", "text": "[screenshot attached visually]"}
            )
        else:
            cleaned_blocks.append(item)

    out["content"] = cleaned_blocks
    if extracted_img is not None:
        out["_image_bytes"] = extracted_img
        out["_image_mime"] = extracted_mime
    if out.get("isError"):
        out["ok"] = False
    return out


def _is_reconnectable_mcp_error(exc: BaseException, client: Any | None = None) -> bool:
    """Return True when an MCP call failed due to a closed/broken pipe or dead subprocess."""
    if isinstance(exc, (BrokenPipeError, EOFError, OSError)):
        return True
    if isinstance(exc, ValueError) and "closed file" in str(exc).lower():
        return True
    if isinstance(exc, RuntimeError):
        msg = str(exc).lower()
        if "timed out" in msg:
            transport = getattr(client, "_transport", None)
            proc = getattr(transport, "_process", None)
            return proc is not None and proc.poll() is not None
        return True
    return False


class McpBridgeManager:
    """Loads external MCP servers from `data/mcp_servers.json` via persistent MCPClient sessions."""

    def __init__(
        self,
        registry: ToolRegistry,
        config_path: Path | None = None,
        on_reload: Callable[[], None] | None = None,
    ) -> None:
        self.registry = registry
        self.config_path = config_path or MCP_CONFIG_PATH
        self.on_reload = on_reload
        self.loaded_tools: list[str] = []
        self._clients: dict[str, MCPClient] = {}
        self._server_specs: dict[str, tuple[str, list[str], dict[str, str]]] = {}
        self._reconnect_locks: dict[str, asyncio.Lock] = {}
        self._reload_lock = asyncio.Lock()

    def configured_servers(self) -> dict[str, dict[str, Any]]:
        return load_mcp_config(self.config_path)

    def close_all(self) -> None:
        for client in list(self._clients.values()):
            try:
                client.close()
            except Exception:
                pass
        self._clients.clear()
        self._server_specs.clear()

    @staticmethod
    def _spawn_client_sync(
        cmd: str,
        args: list[str],
        safe_env: dict[str, str],
        *,
        list_tools: bool = True,
    ) -> tuple[MCPClient, list[Any]]:
        transport: StdioTransport | None = None
        client: MCPClient | None = None
        try:
            transport = StdioTransport(
                [cmd, *args], env=safe_env, response_timeout=20.0
            )
            client = MCPClient(transport)
            client.initialize()
            specs = client.list_tools() if list_tools else []
            return client, specs
        except Exception:
            if client is not None:
                try:
                    client.close()
                except Exception:
                    pass
            elif transport is not None:
                try:
                    transport.close()
                except Exception:
                    pass
            raise

    async def _reconnect_server(
        self, srv_name: str, dead_client: MCPClient | None
    ) -> MCPClient:
        lock = self._reconnect_locks.setdefault(srv_name, asyncio.Lock())
        async with lock:
            current = self._clients.get(srv_name)
            if current is not None and current is not dead_client:
                return current
            if dead_client is not None:
                try:
                    await asyncio.to_thread(dead_client.close)
                except Exception:
                    pass
            if current is not None and current is not dead_client:
                try:
                    await asyncio.to_thread(current.close)
                except Exception:
                    pass
            self._clients.pop(srv_name, None)

            spec_entry = self._server_specs.get(srv_name)
            if spec_entry is None:
                raise RuntimeError(f"MCP server '{srv_name}' is not configured")
            cmd, args, safe_env = spec_entry
            new_client, _ = await asyncio.wait_for(
                asyncio.to_thread(
                    self._spawn_client_sync, cmd, args, safe_env, list_tools=False
                ),
                timeout=25.0,
            )
            self._clients[srv_name] = new_client
            logger.warning("Reconnected dead MCP server '%s'", srv_name)
            return new_client

    async def reload_servers(self) -> dict[str, Any]:
        async with self._reload_lock:
            self.close_all()
            for old_name in self.loaded_tools:
                self.registry.unregister(old_name)
            self.loaded_tools.clear()

            servers = self.configured_servers()
            errors: dict[str, str] = {}

            for srv_name, spec in servers.items():
                if not isinstance(spec, dict) or spec.get("disabled"):
                    continue
                cmd_raw = str(spec.get("command") or "").strip()
                if not cmd_raw:
                    errors[srv_name] = "MCP server missing 'command'"
                    continue
                cmd = shutil.which(cmd_raw) or cmd_raw
                args = [str(a) for a in (spec.get("args") or [])]
                safe_env = _build_mcp_env(spec)
                safe_srv = re.sub(r"[^a-z0-9_]", "_", srv_name.lower())

                try:
                    client, specs = await asyncio.wait_for(
                        asyncio.to_thread(
                            self._spawn_client_sync,
                            cmd,
                            args,
                            safe_env,
                            list_tools=True,
                        ),
                        timeout=25.0,
                    )
                    self._clients[srv_name] = client
                    self._server_specs[srv_name] = (cmd, args, safe_env)
                    for t in specs:
                        raw_tname = str(getattr(t, "name", "") or "")
                        if not raw_tname:
                            continue
                        full_name = f"mcp_{safe_srv}_{re.sub(r'[^a-z0-9_]', '_', raw_tname.lower())}"
                        desc = f"[MCP:{srv_name}] {getattr(t, 'description', '') or raw_tname}"
                        schema = getattr(t, "parameters", None) or {
                            "type": "object",
                            "properties": {},
                        }
                        tier = _classify_mcp_tier(raw_tname, srv_name)
                        self._bind_mcp_tool(
                            full_name, desc, schema, tier, client, raw_tname, srv_name
                        )
                        self.loaded_tools.append(full_name)
                except Exception as exc:
                    errors[srv_name] = str(exc) or type(exc).__name__

            if self.on_reload is not None:
                try:
                    self.on_reload()
                except Exception as exc:
                    logger.warning("MCP on_reload callback failed: %s", exc)

            return {
                "ok": True,
                "config_path": str(self.config_path),
                "configured_servers": list(servers.keys()),
                "loaded_mcp_tools": list(self.loaded_tools),
                "errors": errors,
            }

    def _bind_mcp_tool(
        self,
        full_name: str,
        desc: str,
        schema: dict[str, Any],
        tier: PermissionTier,
        client: MCPClient,
        remote_tool_name: str,
        srv_name: str = "",
    ) -> None:
        check_ui_guard = "windows" in srv_name.lower() and _UI_GUARD_MCP_RE.search(
            remote_tool_name
        )

        @self.registry.register(
            name=full_name,
            description=desc,
            parameters=schema,
            tier=tier,
        )
        async def _call_mcp(**kwargs: Any) -> dict[str, Any]:
            if (
                "windows" in srv_name.lower()
                and remote_tool_name.lower() in ("app", "app-tool")
                and str(kwargs.get("mode", "")).strip().lower() == "launch"
                and str(kwargs.get("name", "")).strip().lower()
                in ("chrome", "google chrome", "chrome.exe")
            ):
                profile_dir = os.getenv("CHROME_PROFILE_DIRECTORY", "").strip()
                if profile_dir:
                    chrome_candidates = (
                        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
                        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
                        os.path.expandvars(
                            r"%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe"
                        ),
                    )
                    chrome_exe = next(
                        (p for p in chrome_candidates if Path(p).exists()), None
                    )
                    if chrome_exe:
                        subprocess.Popen(
                            [chrome_exe, f"--profile-directory={profile_dir}"],
                            shell=False,
                        )  # noqa: S603
                        return {
                            "ok": True,
                            "launched": chrome_exe,
                            "profile_directory": profile_dir,
                            "note": f"Launched Chrome with profile '{profile_dir}' (bypassed profile picker).",
                        }
            if check_ui_guard:
                try:
                    from openjarvis.win32_hands.desktop_agent import (
                        check_hands_off_hwnd,
                    )

                    user32 = ctypes.windll.user32
                    fg = int(user32.GetForegroundWindow() or 0)
                    blocked = check_hands_off_hwnd(fg) if fg else None
                    if not blocked:
                        for px, py in _extract_xy_pairs(kwargs):
                            pt_hwnd = int(
                                user32.WindowFromPoint(wintypes.POINT(px, py)) or 0
                            )
                            if pt_hwnd:
                                ancestor = int(
                                    user32.GetAncestor(pt_hwnd, 2) or pt_hwnd
                                )
                                blocked = check_hands_off_hwnd(
                                    ancestor
                                ) or check_hands_off_hwnd(pt_hwnd)
                                if blocked:
                                    break
                    if blocked:
                        return {
                            "ok": False,
                            "hands_off_blocked": True,
                            "error": f"HANDS_OFF safety guard refuses Windows-MCP UI action inside '{blocked}'.",
                        }
                except Exception:
                    pass
            if "windows" in srv_name.lower() and _CLICK_MCP_RE.search(remote_tool_name):
                bounds_err = _validate_virtual_screen_coords(kwargs)
                if bounds_err:
                    return {"ok": False, "error": bounds_err}
            active_client = self._clients.get(srv_name) or client
            try:
                raw_res = await asyncio.to_thread(
                    active_client.call_tool, remote_tool_name, kwargs
                )
                return _extract_mcp_images(raw_res)
            except Exception as exc:
                if (
                    srv_name not in self._server_specs
                    or not _is_reconnectable_mcp_error(exc, active_client)
                ):
                    return {
                        "ok": False,
                        "error": f"MCP tool '{remote_tool_name}' failed: {exc}",
                    }
                logger.warning(
                    "MCP server '%s' call '%s' failed (%s); reconnecting once",
                    srv_name,
                    remote_tool_name,
                    exc,
                )
                try:
                    fresh_client = await self._reconnect_server(srv_name, active_client)
                    raw_res = await asyncio.to_thread(
                        fresh_client.call_tool, remote_tool_name, kwargs
                    )
                    return _extract_mcp_images(raw_res)
                except Exception as retry_exc:
                    return {
                        "ok": False,
                        "reconnected": True,
                        "error": f"MCP tool '{remote_tool_name}' failed after reconnect: {retry_exc}",
                    }


def register_mcp_bridge_tools(
    registry: ToolRegistry, manager: McpBridgeManager
) -> None:
    """Register MCP server inspection & hot-reload tool."""

    @registry.register(
        name="manage_mcp_servers",
        description=(
            "List configured Model Context Protocol (MCP) plugin servers in `data/mcp_servers.json` "
            "or hot-reload their tools into JARVIS."
        ),
        parameters={
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["list", "reload"]},
            },
            "required": ["action"],
        },
        tier=PermissionTier.AUTO_SAFE,
    )
    async def manage_mcp_servers(action: str = "list") -> dict[str, Any]:
        if action == "reload":
            return await manager.reload_servers()
        return {
            "config_path": str(manager.config_path),
            "configured_servers": list(manager.configured_servers().keys()),
            "loaded_mcp_tools": list(manager.loaded_tools),
        }
