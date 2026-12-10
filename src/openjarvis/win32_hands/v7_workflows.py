"""VoiceOS-Inspired Chained DAG Workflows, Background Coding Relay, Zero-Token Inbox Monitors & Obsidian Sync."""

from __future__ import annotations

import asyncio
import logging
import re
import shutil
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any

from openjarvis.security.subprocess_sandbox import build_safe_env
from openjarvis.win32_hands.bus import EventBus
from openjarvis.win32_hands.config import JarvisConfig
from openjarvis.win32_hands.llm_compat import LLMRouter
from openjarvis.win32_hands.memory_store import MemoryStore
from openjarvis.win32_hands.permissions import PermissionTier, ToolRegistry

logger = logging.getLogger("jarvis.v7_workflows")


def _find_opencode_binary() -> str | None:
    """Locate the external `opencode` coding-agent binary without failing if absent."""
    hit = shutil.which("opencode")
    if hit:
        return hit
    for cand in (
        Path(r"E:\jarvis-stack\npm-global\opencode.cmd"),
        Path(r"E:\jarvis-stack\npm-global\opencode"),
    ):
        if cand.exists():
            return str(cand)
    return None


def mirror_markdown_to_obsidian(
    vault_path_str: str,
    subfolder: str,
    filename: str,
    markdown_body: str,
) -> str | None:
    """Mirror a JARVIS note, daily summary, or lecture transcript into the user's Obsidian/Markdown folder."""
    raw = (vault_path_str or "").strip()
    if not raw:
        return None
    vault = Path(raw).expanduser().resolve()
    if not vault.exists():
        vault.mkdir(parents=True, exist_ok=True)
    safe_sub = (
        re.sub(r"[^A-Za-z0-9 _-]+", "_", str(subfolder or "Notes")).strip() or "Notes"
    )
    dest_dir = (vault / safe_sub).resolve()
    if not dest_dir.is_relative_to(vault):
        return None
    dest_dir.mkdir(parents=True, exist_ok=True)
    safe_fn = (
        re.sub(r"[^A-Za-z0-9._ -]+", "_", Path(filename).name).strip("._ ") or "note"
    )
    if not safe_fn.endswith(".md"):
        safe_fn += ".md"
    dest = (dest_dir / safe_fn).resolve()
    if not dest.is_relative_to(vault):
        return None
    dest.write_text(markdown_body, encoding="utf-8")
    return str(dest)


def register_v7_workflow_tools(
    registry: ToolRegistry,
    *,
    config: JarvisConfig,
    store: MemoryStore,
    llm: LLMRouter,
    bus: EventBus,
) -> None:
    """Register Chained DAG Workflows, Background Coding Dispatcher, Inbox Monitors, and Obsidian/Daily Summary."""

    @registry.register(
        name="run_chained_workflow",
        description=(
            "Execute a multi-step chained DAG workflow where each step's output is automatically passed as "
            "verified context into the next step ('First summarize X, then draft Y, then format as Markdown')."
        ),
        parameters={
            "type": "object",
            "properties": {
                "title": {"type": "string", "description": "Workflow title."},
                "steps": {
                    "type": "array",
                    "description": "Ordered dependent steps (2 to 5 steps).",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "instruction": {"type": "string"},
                        },
                        "required": ["name", "instruction"],
                    },
                },
            },
            "required": ["title", "steps"],
        },
        tier=PermissionTier.AUTO_SAFE,
    )
    async def run_chained_workflow(
        title: str, steps: list[dict[str, str]]
    ) -> dict[str, Any]:
        clean_steps = (steps or [])[:5]
        if not clean_steps:
            return {"ok": False, "error": "Provide at least 1 workflow step."}

        run_id = store.create_workflow_run(title, clean_steps)
        step_outputs: list[dict[str, str]] = []

        try:
            for idx, st in enumerate(clean_steps):
                sname = str(st.get("name") or f"Step-{idx + 1}").strip()
                instr = str(st.get("instruction") or "").strip()
                await bus.emit(
                    "swarm_progress",
                    agent_index=idx + 1,
                    total=len(clean_steps),
                    role=sname,
                    status="running",
                )
                prior_ctx = (
                    "\n\n".join(
                        f"=== Output of {o['step']} ===\n{o['output']}"
                        for o in step_outputs
                    )
                    if step_outputs
                    else "(Initial step)"
                )
                resp = await llm.complete(
                    system_prompt=(
                        f"You are executing Step {idx + 1}/{len(clean_steps)} ('{sname}') of workflow '{title}'. "
                        "Use the prior step outputs directly and produce clean, concrete output for the next step."
                    ),
                    conversation=[
                        {
                            "role": "user",
                            "content": f"Prior Context:\n{prior_ctx}\n\nCurrent Step Instruction:\n{instr}",
                        }
                    ],
                    tools=[],
                )
                out_txt = (resp.text or "").strip()
                step_outputs.append({"step": sname, "output": out_txt})
                await bus.emit(
                    "swarm_progress",
                    agent_index=idx + 1,
                    total=len(clean_steps),
                    role=sname,
                    status="done",
                )

            final_out = step_outputs[-1]["output"] if step_outputs else ""
            store.finish_workflow_run(run_id, "completed", final_out[:1200])
            return {
                "ok": True,
                "run_id": run_id,
                "steps_completed": len(step_outputs),
                "step_outputs": step_outputs,
                "final_output": final_out,
            }
        except Exception as exc:
            store.finish_workflow_run(run_id, "failed", str(exc))
            return {"ok": False, "run_id": run_id, "error": str(exc)}

    @registry.register(
        name="dispatch_coding_task",
        description=(
            "Dispatch a background developer verification or code-audit job in a local project folder "
            "(runs optional read-safe check like pytest/git diff and produces an actionable engineering report)."
        ),
        parameters={
            "type": "object",
            "properties": {
                "directory": {
                    "type": "string",
                    "description": "Project directory path.",
                },
                "objective": {
                    "type": "string",
                    "description": "What to analyze, review, or verify.",
                },
                "run_pytest": {
                    "type": "boolean",
                    "description": "Run `pytest -q` in the background first if tests exist.",
                },
                "use_opencode": {
                    "type": "boolean",
                    "description": "Invoke the local `opencode` coding-agent CLI worker inside the project when available.",
                },
            },
            "required": ["directory", "objective"],
        },
        tier=PermissionTier.AUTO_SAFE,
    )
    async def dispatch_coding_task(
        directory: str,
        objective: str,
        run_pytest: bool = False,
        use_opencode: bool = False,
    ) -> dict[str, Any]:
        proj = Path(directory.strip()).expanduser().resolve()
        if not proj.exists() or not proj.is_dir():
            return {"ok": False, "error": f"Project folder does not exist: {proj}"}

        oc_bin = _find_opencode_binary() if use_opencode else None
        run_id = store.create_workflow_run(
            f"Code Task: {proj.name}", [{"objective": objective}]
        )

        async def _bg_worker() -> None:
            ctx_parts: list[str] = [f"Project: {proj}"]
            if oc_bin:
                try:
                    oc_proc = await asyncio.to_thread(
                        subprocess.run,
                        [oc_bin, "run", objective],
                        cwd=str(proj),
                        env=build_safe_env(),
                        capture_output=True,
                        text=True,
                        timeout=90.0,
                        creationflags=getattr(
                            subprocess, "CREATE_NO_WINDOW", 0x08000000
                        ),
                        check=False,
                    )
                    oc_out = (
                        (oc_proc.stdout or "") + "\n" + (oc_proc.stderr or "")
                    ).strip()
                    if oc_out:
                        ctx_parts.append(
                            f"OpenCode CLI (exit {oc_proc.returncode}):\n{oc_out[-3500:]}"
                        )
                except Exception as exc:
                    ctx_parts.append(f"OpenCode worker fallback ({exc})")
            try:
                git_proc = await asyncio.to_thread(
                    subprocess.run,
                    ["git", "status", "--short"],
                    cwd=str(proj),
                    capture_output=True,
                    text=True,
                    timeout=8.0,
                )
                if git_proc.stdout:
                    ctx_parts.append(f"Git Status:\n{git_proc.stdout[:1500]}")
            except Exception:
                pass

            if run_pytest:
                try:
                    py_proc = await asyncio.to_thread(
                        subprocess.run,
                        ["pytest", "-q"],
                        cwd=str(proj),
                        capture_output=True,
                        text=True,
                        timeout=35.0,
                    )
                    ctx_parts.append(
                        f"Pytest Output:\n{(py_proc.stdout + py_proc.stderr)[-2000:]}"
                    )
                except Exception as exc:
                    ctx_parts.append(f"Pytest skipped: {exc}")

            try:
                resp = await llm.complete(
                    system_prompt="You are J.A.R.V.I.S. Background Coding Agent. Summarize findings & exact code steps concisely.",
                    conversation=[
                        {
                            "role": "user",
                            "content": "\n\n".join(ctx_parts)
                            + f"\n\nObjective: {objective}",
                        }
                    ],
                    tools=[],
                )
                summary = (resp.text or "Completed analysis.").strip()
                store.finish_workflow_run(run_id, "completed", summary)
                await bus.emit(
                    "proactive_alert",
                    category="coding_agent",
                    title=f"Coding Task Ready ({proj.name})",
                    message=summary[:280],
                    spoken=False,
                )
                await bus.emit(
                    "message",
                    role="assistant",
                    content=f"**Background Coding Task Complete (`{proj.name}`)**\n\n{summary}",
                    channel="scheduler",
                )
            except Exception as exc:
                store.finish_workflow_run(run_id, "failed", str(exc))

        asyncio.create_task(_bg_worker())
        return {
            "ok": True,
            "run_id": run_id,
            "status": "dispatched_in_background",
            "directory": str(proj),
        }

    @registry.register(
        name="manage_inbox_monitors",
        description=(
            "Create, list, or delete 0-token deterministic email monitors ('Tell me when Stripe emails me', "
            "'Alert me when an invoice arrives')."
        ),
        parameters={
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["create", "list", "delete"]},
                "label": {
                    "type": "string",
                    "description": "Short alert title when action='create'.",
                },
                "from_filter": {
                    "type": "string",
                    "description": "Sender email or domain substring (e.g. 'stripe.com').",
                },
                "subject_filter": {
                    "type": "string",
                    "description": "Subject keyword substring (e.g. 'invoice').",
                },
                "monitor_id": {
                    "type": "integer",
                    "description": "Monitor ID when action='delete'.",
                },
            },
            "required": ["action"],
        },
        tier=PermissionTier.AUTO_SAFE,
    )
    def manage_inbox_monitors(
        action: str,
        label: str = "Email Alert",
        from_filter: str = "",
        subject_filter: str = "",
        monitor_id: int = 0,
    ) -> dict[str, Any]:
        if action == "create":
            if not from_filter.strip() and not subject_filter.strip():
                return {
                    "ok": False,
                    "error": "Provide at least from_filter or subject_filter.",
                }
            mid = store.add_inbox_monitor(label, from_filter, subject_filter)
            return {
                "ok": True,
                "monitor_id": mid,
                "label": label,
                "from_filter": from_filter,
                "subject_filter": subject_filter,
            }
        if action == "delete":
            return {
                "ok": store.delete_inbox_monitor(monitor_id),
                "deleted_id": monitor_id,
            }
        items = store.list_inbox_monitors()
        return {"count": len(items), "monitors": items}

    @registry.register(
        name="configure_obsidian_and_daily_summary",
        description=(
            "Set an Obsidian / Markdown folder path for automatic note & transcript mirroring, or generate a "
            "complete Daily Summary Markdown report (tasks, activity timeline, notes, and voice WPM stats)."
        ),
        parameters={
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["set_vault", "generate_daily_summary", "voice_insights"],
                },
                "vault_path": {
                    "type": "string",
                    "description": "Folder path when action='set_vault'.",
                },
            },
            "required": ["action"],
        },
        tier=PermissionTier.AUTO_SAFE,
    )
    async def configure_obsidian_and_daily_summary(
        action: str, vault_path: str = ""
    ) -> dict[str, Any]:
        if action == "voice_insights":
            return store.get_voice_insights()

        if action == "set_vault":
            if not vault_path.strip():
                return {"ok": False, "error": "vault_path is required."}
            target = Path(vault_path.strip()).expanduser().resolve()
            target.mkdir(parents=True, exist_ok=True)
            config.runtime.obsidian_vault_path = str(target)
            config.save_env_updates({"OBSIDIAN_VAULT_PATH": str(target)})
            return {"ok": True, "obsidian_vault_path": str(target)}

        # generate_daily_summary
        today = datetime.now().strftime("%Y-%m-%d")
        insights = store.get_voice_insights()
        todos = store.list_todos(include_completed=True)[:15]
        recent_act = store.search_activity_events(limit=15)
        notes = store.list_notes(limit=8)

        md_lines = [
            f"# J.A.R.V.I.S. Daily Summary — {today}",
            "",
            "## Voice & Productivity Telemetry",
            f"- **Words Dictated:** {insights['total_words']} words ({insights['total_sessions']} sessions)",
            f"- **Average Speaking Speed:** {insights['avg_speaking_wpm']} WPM",
            f"- **Estimated Time Saved:** {insights['minutes_saved']} minutes",
            "",
            "## Tasks",
            *(
                [f"- [{'x' if t['completed'] else ' '}] {t['task']}" for t in todos]
                or ["- (No tasks logged)"]
            ),
            "",
            "## Recent Focus & Windows",
            *(
                [f"- `{a['app_title']}`" for a in recent_act[:10]]
                or ["- (No activity logged)"]
            ),
            "",
            "## Recent Notes",
            *(
                [f"- **{n['title']}**: {n['body'][:140]}" for n in notes]
                or ["- (No notes)"]
            ),
        ]
        md_text = "\n".join(md_lines) + "\n"
        mirrored = mirror_markdown_to_obsidian(
            config.runtime.obsidian_vault_path,
            "Daily Summaries",
            f"{today}_Summary.md",
            md_text,
        )
        store.save_note(f"Daily Summary {today}", md_text, tags="daily-summary")
        if mirrored:
            await bus.emit(
                "rich_card",
                card_type="file",
                data={"path": mirrored, "name": Path(mirrored).name},
            )
        return {
            "ok": True,
            "date": today,
            "mirrored_path": mirrored or "",
            "markdown": md_text,
        }
