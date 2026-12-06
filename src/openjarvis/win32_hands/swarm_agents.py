"""Parallel Multi-Agent 'Workshop Swarm': runs 2-4 concurrent specialist sub-agents with live HUD progress."""

from __future__ import annotations

import asyncio
from typing import Any

from openjarvis.win32_hands.bus import EventBus
from openjarvis.win32_hands.permissions import PermissionTier, ToolRegistry
from openjarvis.win32_hands.llm_compat import LLMRouter


def register_swarm_tools(
    registry: ToolRegistry, llm: LLMRouter, bus: EventBus
) -> None:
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
                            "role": {"type": "string", "description": "Short specialist role (e.g. 'Security Auditor')."},
                            "prompt": {"type": "string", "description": "Focused task/question for this sub-agent."},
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

        async def _worker(idx: int, item: dict[str, str]) -> dict[str, str]:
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
                resp = await llm.complete(
                    system_prompt=(
                        f"You are J.A.R.V.I.S. Workshop Sub-Agent '{role}'. "
                        "Provide a crisp, high-signal, factual analysis for your assigned slice in <=180 words."
                    ),
                    conversation=[{"role": "user", "content": prompt}],
                    tools=[],
                )
                ans = (resp.text or "").strip()
                await bus.emit(
                    "swarm_progress",
                    agent_index=idx + 1,
                    total=len(tasks_clean),
                    role=role,
                    status="done",
                )
                return {"role": role, "findings": ans}
            except Exception as exc:
                await bus.emit(
                    "swarm_progress",
                    agent_index=idx + 1,
                    total=len(tasks_clean),
                    role=role,
                    status="error",
                )
                return {"role": role, "error": str(exc)}

        results = await asyncio.gather(*(_worker(i, st) for i, st in enumerate(tasks_clean)))
        return {
            "ok": True,
            "agents_executed": len(results),
            "results": list(results),
        }
