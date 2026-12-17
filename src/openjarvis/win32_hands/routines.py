"""Teachable Multi-Step Custom Routines ('Study Mode', 'Coding Mode', 'Goodnight')."""

from __future__ import annotations

from typing import Any

from openjarvis.win32_hands.bus import EventBus
from openjarvis.win32_hands.config import JarvisConfig
from openjarvis.win32_hands.memory_store import MemoryStore
from openjarvis.win32_hands.permissions import (
    PermissionGate,
    PermissionTier,
    ToolRegistry,
)


def register_routine_tools(
    registry: ToolRegistry,
    store: MemoryStore,
    config: JarvisConfig,
    bus: EventBus,
    gate_getter: Any,
) -> None:
    """Register tools to create, list, delete, and execute multi-step personal routines."""

    @registry.register(
        name="save_routine",
        description=(
            "Create or update a reusable multi-step routine (e.g. 'Study Mode', 'Coding Mode', 'Goodnight'). "
            "Each step specifies a JARVIS tool name (or 'set_dnd') and its arguments dictionary."
        ),
        parameters={
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "Short trigger name (e.g. 'Study Mode', 'Coding Mode', 'Goodnight').",
                },
                "description": {
                    "type": "string",
                    "description": "Brief summary of what this routine does.",
                },
                "steps": {
                    "type": "array",
                    "description": "Ordered list of tool invocations: [{'tool': '<tool_name_or_set_dnd>', 'args': {...}}].",
                    "items": {
                        "type": "object",
                        "properties": {
                            "tool": {"type": "string"},
                            "args": {"type": "object"},
                        },
                        "required": ["tool"],
                    },
                },
            },
            "required": ["name", "steps"],
        },
        tier=PermissionTier.AUTO_SAFE,
    )
    def save_routine(
        name: str, steps: list[dict[str, Any]], description: str = ""
    ) -> dict[str, Any]:
        rid = store.save_routine(name=name, steps=steps, description=description)
        return {
            "ok": True,
            "routine_id": rid,
            "name": name.strip(),
            "step_count": len(steps),
        }

    @registry.register(
        name="list_routines",
        description="List all saved custom multi-step routines ('Study Mode', etc.).",
        parameters={"type": "object", "properties": {}},
        tier=PermissionTier.AUTO_READ,
    )
    def list_routines() -> dict[str, Any]:
        items = store.list_routines()
        return {"count": len(items), "routines": items}

    @registry.register(
        name="delete_routine",
        description="Delete a saved custom routine by name.",
        parameters={
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Routine name to remove."}
            },
            "required": ["name"],
        },
        tier=PermissionTier.AUTO_SAFE,
    )
    def delete_routine(name: str) -> dict[str, Any]:
        removed = store.delete_routine(name)
        return {"ok": removed, "name": name}

    @registry.register(
        name="run_routine",
        description="Execute all steps of a saved routine by name (respecting the 3-Tier Safety Gate on every step).",
        parameters={
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Name of the saved routine."}
            },
            "required": ["name"],
        },
        tier=PermissionTier.AUTO_SAFE,
    )
    async def run_routine(name: str) -> dict[str, Any]:
        routine = store.get_routine(name)
        if not routine:
            return {"ok": False, "error": f"No saved routine named '{name}'."}

        gate: PermissionGate = gate_getter()
        results: list[dict[str, Any]] = []
        completed = 0

        for step in routine.get("steps", []):
            tname = str(step.get("tool", "")).strip()
            targs = step.get("args") or {}
            if not isinstance(targs, dict):
                targs = {}

            if tname == "set_dnd":
                enabled = bool(targs.get("enabled", True))
                config.runtime.dnd_enabled = enabled
                await bus.set_status(
                    bus.state,
                    "Do Not Disturb active" if enabled else "Ready",
                    dnd=config.runtime.dnd_enabled,
                    tts=config.runtime.tts_enabled,
                    wake_word=config.runtime.wake_word_enabled,
                )
                completed += 1
                results.append({"tool": "set_dnd", "ok": True, "dnd_enabled": enabled})
                continue

            if tname == "run_routine":
                continue

            tool_def = registry.get(tname)
            if not tool_def:
                results.append({"tool": tname, "ok": False, "error": "Unknown tool"})
                continue

            exec_res = await gate.execute(tool_def, targs)
            if exec_res.approved:
                completed += 1
            results.append(
                {
                    "tool": tname,
                    "approved": exec_res.approved,
                    "output": exec_res.output,
                }
            )

        return {
            "ok": True,
            "routine": routine["name"],
            "steps_completed": completed,
            "total_steps": len(routine.get("steps", [])),
            "results": results,
        }

    @registry.register(
        name="schedule_recurring_automation",
        description="Schedule a recurring daily or weekday JARVIS command/routine at an exact 24h time (e.g. '08:30', '22:00').",
        parameters={
            "type": "object",
            "properties": {
                "label": {"type": "string", "description": "Short automation label."},
                "time_hhmm": {
                    "type": "string",
                    "description": "24-hour local time 'HH:MM' (e.g. '08:30').",
                },
                "command_text": {
                    "type": "string",
                    "description": "JARVIS instruction to run automatically (e.g. 'start Study Mode').",
                },
                "days": {
                    "type": "string",
                    "enum": ["daily", "weekdays", "weekends"],
                    "description": "Recurrence cadence (default 'daily').",
                },
            },
            "required": ["label", "time_hhmm", "command_text"],
        },
        tier=PermissionTier.AUTO_SAFE,
    )
    def schedule_recurring_automation(
        label: str, time_hhmm: str, command_text: str, days: str = "daily"
    ) -> dict[str, Any]:
        jid = store.add_scheduled_job(
            label=label, time_hhmm=time_hhmm, command_text=command_text, days=days
        )
        return {
            "ok": True,
            "job_id": jid,
            "label": label,
            "time_hhmm": time_hhmm,
            "days": days,
        }

    @registry.register(
        name="list_scheduled_automations",
        description="List all recurring daily/weekday scheduled JARVIS automations.",
        parameters={"type": "object", "properties": {}},
        tier=PermissionTier.AUTO_READ,
    )
    def list_scheduled_automations() -> dict[str, Any]:
        jobs = store.list_scheduled_jobs()
        return {"count": len(jobs), "scheduled_automations": jobs}

    @registry.register(
        name="delete_scheduled_automation",
        description="Delete a recurring scheduled automation by its job ID.",
        parameters={
            "type": "object",
            "properties": {"job_id": {"type": "integer"}},
            "required": ["job_id"],
        },
        tier=PermissionTier.AUTO_SAFE,
    )
    def delete_scheduled_automation(job_id: int) -> dict[str, Any]:
        return {"ok": store.delete_scheduled_job(int(job_id)), "job_id": job_id}
