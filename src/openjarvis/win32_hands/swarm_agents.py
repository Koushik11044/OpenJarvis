"""Parallel Multi-Agent 'Workshop Swarm': runs 2-4 concurrent specialist sub-agents with live HUD progress."""

from __future__ import annotations

import asyncio
import inspect
import json
from typing import Any

from openjarvis.win32_hands.bus import EventBus
from openjarvis.win32_hands.llm_compat import LLMRouter
from openjarvis.win32_hands.permissions import PermissionTier, ToolDef, ToolRegistry

_SWARM_ALLOWED_READ_TOOLS = frozenset(
    {
        "web_search",
        "read_webpage",
        "query_second_brain",
        "search_codebase",
        "search_local_files",
        "knowledge_search",
        "recall_memories",
        "query_knowledge_graph",
        "get_recent_activity",
    }
)


async def _execute_swarm_readonly_tool(tool: ToolDef, args: dict[str, Any]) -> Any:
    """Safely invoke an AUTO_READ tool for a swarm specialist with bounded timeout."""
    if tool.tier != PermissionTier.AUTO_READ:
        return {"error": f"Tool '{tool.name}' is not AUTO_READ."}
    sig = inspect.signature(tool.handler)
    accepts_kw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )
    filtered = (
        dict(args)
        if accepts_kw
        else {k: v for k, v in (args or {}).items() if k in sig.parameters}
    )
    if inspect.iscoroutinefunction(tool.handler):
        return await asyncio.wait_for(tool.handler(**filtered), timeout=15.0)
    res = await asyncio.wait_for(
        asyncio.to_thread(tool.handler, **filtered), timeout=15.0
    )
    if inspect.isawaitable(res):
        return await asyncio.wait_for(res, timeout=15.0)
    return res


def register_swarm_tools(registry: ToolRegistry, llm: LLMRouter, bus: EventBus) -> None:
    """Register Stark Workshop concurrent sub-agent fan-out tool."""

    @registry.register(
        name="run_parallel_subagents",
        description=(
            "Launch 2 to 4 specialist AI sub-agents IN PARALLEL to analyze multiple topics, frameworks, options, "
            "or perspectives simultaneously (finishes ~3x faster than sequential steps)."
        ),
        parameters={
            "type": "object",
            "properties": {
                "subtasks": {
                    "type": "array",
                    "description": "2 to 4 independent sub-agent assignments.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "role": {
                                "type": "string",
                                "description": "Short specialist role (e.g. 'Security Auditor').",
                            },
                            "prompt": {
                                "type": "string",
                                "description": "Focused task/question for this sub-agent.",
                            },
                        },
                        "required": ["role", "prompt"],
                    },
                }
            },
            "required": ["subtasks"],
        },
        tier=PermissionTier.AUTO_READ,
    )
    async def run_parallel_subagents(
        subtasks: list[dict[str, str]],
    ) -> dict[str, Any]:
        tasks_clean = (subtasks or [])[:4]
        if not tasks_clean:
            return {"ok": False, "error": "Provide at least 1 subtask."}

        worker_tools = [
            t
            for t in registry.all_tools()
            if t.tier == PermissionTier.AUTO_READ
            and (
                t.name in _SWARM_ALLOWED_READ_TOOLS
                or t.name.startswith("mcp_context7_")
            )
        ]

        async def _worker(idx: int, item: dict[str, str]) -> dict[str, Any]:
            role = str(item.get("role") or f"Specialist-{idx + 1}").strip()[:40]
            prompt = str(item.get("prompt") or "").strip()
            await bus.emit(
                "swarm_progress",
                agent_index=idx + 1,
                total=len(tasks_clean),
                role=role,
                status="running",
            )
            try:
                sys_prompt = (
                    f"You are J.A.R.V.I.S. Workshop Sub-Agent '{role}'. "
                    "Use read-only tools if factual evidence is needed, then provide a crisp, high-signal, factual analysis for your assigned slice in <=180 words."
                )
                conv: list[dict[str, Any]] = [{"role": "user", "content": prompt}]
                tools_used: list[str] = []
                ans = ""
                resp = None
                for _step in range(2):
                    resp = await llm.complete(
                        system_prompt=sys_prompt,
                        conversation=conv,
                        tools=worker_tools,
                    )
                    if not getattr(resp, "tool_calls", None):
                        ans = (resp.text or "").strip()
                        break
                    calls_payload: list[dict[str, Any]] = []
                    results_payload: list[dict[str, Any]] = []
                    for tc in resp.tool_calls[:4]:
                        calls_payload.append(
                            {"call_id": tc.call_id, "name": tc.name, "args": tc.args}
                        )
                        tool_def = registry.get(tc.name)
                        if tool_def is None or tool_def not in worker_tools:
                            out: Any = {
                                "error": f"Tool '{tc.name}' not permitted in swarm worker."
                            }
                        else:
                            if tc.name not in tools_used:
                                tools_used.append(tc.name)
                            try:
                                out = await _execute_swarm_readonly_tool(
                                    tool_def, tc.args
                                )
                            except Exception as exc:
                                out = {"error": str(exc)}
                        if isinstance(out, (dict, list)):
                            out_str = json.dumps(out, ensure_ascii=False, default=str)[
                                :2200
                            ]
                        else:
                            out_str = str(out)[:2200]
                        results_payload.append(
                            {"call_id": tc.call_id, "name": tc.name, "output": out_str}
                        )
                    conv.append(
                        {"role": "assistant_tool_calls", "calls": calls_payload}
                    )
                    conv.append({"role": "tool_results", "results": results_payload})
                else:
                    final_resp = await llm.complete(
                        system_prompt=sys_prompt,
                        conversation=conv,
                        tools=[],
                    )
                    ans = (final_resp.text or "").strip()
                if not ans and resp is not None:
                    ans = (resp.text or "").strip()
                await bus.emit(
                    "swarm_progress",
                    agent_index=idx + 1,
                    total=len(tasks_clean),
                    role=role,
                    status="done",
                )
                return {"role": role, "findings": ans, "tools_used": tools_used}
            except Exception as exc:
                await bus.emit(
                    "swarm_progress",
                    agent_index=idx + 1,
                    total=len(tasks_clean),
                    role=role,
                    status="error",
                )
                return {"role": role, "error": str(exc)}

        results = await asyncio.gather(
            *(_worker(i, st) for i, st in enumerate(tasks_clean))
        )
        return {
            "ok": True,
            "agents_executed": len(results),
            "results": list(results),
        }
