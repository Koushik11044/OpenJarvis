"""Universal Model Context Protocol (MCP) Stdio Client Bridge (`data/mcp_servers.json`)."""

from __future__ import annotations

import asyncio
import json
import logging
import os
from pathlib import Path
import re
from typing import Any

from openjarvis.win32_hands.config import MCP_CONFIG_PATH
from openjarvis.win32_hands.permissions import PermissionTier, ToolRegistry

logger = logging.getLogger("jarvis.mcp_bridge")

_SAFE_READ_PREFIX = re.compile(r"^(?:get|list|read|search|query|fetch|inspect)_?", re.I)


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


async def _stdio_mcp_exchange(
    spec: dict[str, Any], method: str, params: dict[str, Any] | None = None
) -> dict[str, Any]:
    cmd = str(spec.get("command") or "").strip()
    args = [str(a) for a in (spec.get("args") or [])]
    extra_env = {str(k): str(v) for k, v in (spec.get("env") or {}).items()}
    if not cmd:
        raise ValueError("MCP server missing 'command'")

    proc = await asyncio.create_subprocess_exec(
        cmd,
        *args,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env={**os.environ, **extra_env},
    )
    assert proc.stdin is not None and proc.stdout is not None
    try:
        init_req = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "jarvis", "version": "0.8.0"},
            },
        }
        proc.stdin.write((json.dumps(init_req) + "\n").encode("utf-8"))
        await proc.stdin.drain()
        await asyncio.wait_for(proc.stdout.readline(), timeout=8.0)

        notif = {"jsonrpc": "2.0", "method": "notifications/initialized"}
        proc.stdin.write((json.dumps(notif) + "\n").encode("utf-8"))
        call_req = {"jsonrpc": "2.0", "id": 2, "method": method, "params": params or {}}
        proc.stdin.write((json.dumps(call_req) + "\n").encode("utf-8"))
        await proc.stdin.drain()

        while True:
            line = await asyncio.wait_for(proc.stdout.readline(), timeout=15.0)
            if not line:
                return {"error": "MCP server closed stdout unexpectedly"}
            msg = json.loads(line.decode("utf-8", errors="replace"))
            if msg.get("id") == 2:
                return msg.get("result") or {"error": msg.get("error")}
    finally:
        try:
            proc.terminate()
        except Exception:
            pass


class McpBridgeManager:
    """Loads external MCP servers from `data/mcp_servers.json` and exposes their tools to JARVIS."""

    def __init__(self, registry: ToolRegistry, config_path: Path | None = None) -> None:
        self.registry = registry
        self.config_path = config_path or MCP_CONFIG_PATH
        self.loaded_tools: list[str] = []

    def configured_servers(self) -> dict[str, dict[str, Any]]:
        return load_mcp_config(self.config_path)

    async def reload_servers(self) -> dict[str, Any]:
        servers = self.configured_servers()
        self.loaded_tools.clear()
        errors: dict[str, str] = {}

        for srv_name, spec in servers.items():
            safe_srv = re.sub(r"[^a-z0-9_]", "_", srv_name.lower())
            try:
                res = await _stdio_mcp_exchange(spec, "tools/list", {})
                for t in res.get("tools", []):
                    raw_tname = str(t.get("name") or "")
                    if not raw_tname:
                        continue
                    full_name = f"mcp_{safe_srv}_{re.sub(r'[^a-z0-9_]', '_', raw_tname.lower())}"
                    desc = f"[MCP:{srv_name}] {t.get('description') or raw_tname}"
                    schema = t.get("inputSchema") or {"type": "object", "properties": {}}
                    tier = (
                        PermissionTier.AUTO_READ
                        if _SAFE_READ_PREFIX.match(raw_tname)
                        else PermissionTier.CONFIRM
                    )
                    self._bind_mcp_tool(full_name, desc, schema, tier, spec, raw_tname)
                    self.loaded_tools.append(full_name)
            except Exception as exc:
                errors[srv_name] = str(exc)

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
        spec: dict[str, Any],
        remote_tool_name: str,
    ) -> None:
        @self.registry.register(
            name=full_name,
            description=desc,
            parameters=schema,
            tier=tier,
        )
        async def _call_mcp(**kwargs: Any) -> dict[str, Any]:
            return await _stdio_mcp_exchange(
                spec, "tools/call", {"name": remote_tool_name, "arguments": kwargs}
            )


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
