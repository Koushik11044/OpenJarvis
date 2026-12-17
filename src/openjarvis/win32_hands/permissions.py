"""Smart 3-Tier Safety Gate, Tool Definitions, and Interactive HUD/Voice Approvals."""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable

from openjarvis.win32_hands.bus import EventBus

logger = logging.getLogger("jarvis.permissions")


class PermissionTier(str, Enum):
    """Execution policy tiers."""

    AUTO_READ = "auto_read"  # Tier 1: Read-only lookups, screen capture, search
    AUTO_SAFE = (
        "auto_safe"  # Tier 2: Safe reversible actions (open app, volume, timers, notes)
    )
    CONFIRM = "confirm"  # Tier 3: Mutations, shell commands, file moves/recycle, email, form submit


@dataclass
class ToolExecutionResult:
    """Normalized tool output, optionally carrying image bytes for multimodal vision."""

    output: Any
    image_bytes: bytes | None = None
    image_mime: str = "image/png"
    approved: bool = True

    def to_text(self) -> str:
        if isinstance(self.output, str):
            return self.output
        return json.dumps(self.output, ensure_ascii=False, default=str)


# Alias used across multimodal vision & browser tools
ToolResult = ToolExecutionResult


def _normalize_schema_arrays(node: Any) -> Any:
    if isinstance(node, dict):
        out = {k: _normalize_schema_arrays(v) for k, v in node.items()}
        if out.get("type") == "array" and "items" not in out:
            out["items"] = {"type": "string"}
        return out
    if isinstance(node, list):
        return [_normalize_schema_arrays(v) for v in node]
    return node


def _validate_and_coerce_call_args(
    tool: ToolDef, raw_args: dict[str, Any]
) -> tuple[dict[str, Any], str | None]:
    """Filter unknown kwargs, coerce JSON-stringified containers, and verify required params."""
    props = (tool.parameters or {}).get("properties") or {}
    coerced: dict[str, Any] = {}
    for k, v in raw_args.items():
        if isinstance(v, str) and isinstance(props.get(k), dict):
            ptype = props[k].get("type")
            if ptype in ("array", "object"):
                stripped = v.strip()
                if (ptype == "array" and stripped.startswith("[")) or (
                    ptype == "object" and stripped.startswith("{")
                ):
                    try:
                        parsed = json.loads(stripped)
                        if (ptype == "array" and isinstance(parsed, list)) or (
                            ptype == "object" and isinstance(parsed, dict)
                        ):
                            v = parsed
                    except (json.JSONDecodeError, TypeError):
                        pass
        coerced[k] = v

    sig = inspect.signature(tool.handler)
    accepts_var_kw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )
    filtered = (
        dict(coerced)
        if accepts_var_kw
        else {k: v for k, v in coerced.items() if k in sig.parameters}
    )

    missing = [
        pname
        for pname, param in sig.parameters.items()
        if param.kind
        in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        and param.default is inspect.Parameter.empty
        and pname not in filtered
    ]
    if missing:
        return (
            filtered,
            f"Missing required parameter(s) for '{tool.name}': {', '.join(missing)}",
        )
    return filtered, None


@dataclass
class ToolDef:
    """Registered tool metadata and callable."""

    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[..., Any]
    tier: PermissionTier = PermissionTier.AUTO_READ
    summary_fn: Callable[[dict[str, Any]], str] | None = None
    preview_fn: Callable[[dict[str, Any]], dict[str, Any] | None] | None = None
    confirm_timeout_s: float | None = None

    def describe_action(self, args: dict[str, Any]) -> str:
        if self.summary_fn is not None:
            try:
                return self.summary_fn(args)
            except Exception:
                pass
        return f"{self.name}({json.dumps(args, ensure_ascii=False, default=str)[:120]})"

    def to_openai_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": _normalize_schema_arrays(self.parameters),
            },
        }


@dataclass
class PendingApproval:
    approval_id: str
    tool_name: str
    args: dict[str, Any]
    summary: str
    future: asyncio.Future[bool] = field(repr=False)


class ToolRegistry:
    """Central registry for all JARVIS tools and JSON-Schema declarations."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolDef] = {}

    def add(self, tool: ToolDef) -> ToolDef:
        self._tools[tool.name] = tool
        return tool

    def unregister(self, name: str) -> bool:
        return self._tools.pop(name, None) is not None

    def register(
        self,
        *,
        name: str,
        description: str,
        parameters: dict[str, Any],
        tier: PermissionTier = PermissionTier.AUTO_READ,
        summary_fn: Callable[[dict[str, Any]], str] | None = None,
        preview_fn: Callable[[dict[str, Any]], dict[str, Any] | None] | None = None,
        confirm_timeout_s: float | None = None,
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            self.add(
                ToolDef(
                    name=name,
                    description=description,
                    parameters=parameters,
                    handler=fn,
                    tier=tier,
                    summary_fn=summary_fn,
                    preview_fn=preview_fn,
                    confirm_timeout_s=confirm_timeout_s,
                )
            )
            return fn

        return decorator

    def get(self, name: str) -> ToolDef | None:
        return self._tools.get(name)

    def all_tools(self) -> list[ToolDef]:
        return list(self._tools.values())


_NEVER_AUTO_REMEMBER = frozenset(
    {
        "system_power_action",
        "run_powershell",
        "kill_dev_port",
        "manage_file",
        "send_email",
        "browser_submit_form",
        "shell_exec",
        "apply_patch",
        "file_write",
        "git_commit",
        "code_interpreter",
        "chrome_confirm_click",
        "windows_ui_confirm_click",
        "forge_custom_skill",
    }
)


class PermissionGate:
    """Executes tools according to their PermissionTier, pausing CONFIRM tools for HUD/voice approval."""

    def __init__(
        self,
        *,
        bus: EventBus,
        audit_callback: Callable[[str, str, dict[str, Any], str, str], None]
        | None = None,
        on_prompt_voice: Callable[[str], Any] | None = None,
        approval_timeout: float = 120.0,
        approval_store: Any | None = None,
    ) -> None:
        self.bus = bus
        self.audit_callback = audit_callback
        self.on_prompt_voice = on_prompt_voice
        self.approval_timeout = approval_timeout
        self.approval_store = approval_store
        self._pending: dict[str, PendingApproval] = {}

    @property
    def has_pending(self) -> bool:
        return bool(self._pending)

    def latest_pending(self) -> PendingApproval | None:
        if not self._pending:
            return None
        return next(reversed(self._pending.values()))

    def pending_list(self) -> list[dict[str, Any]]:
        return [
            {
                "approval_id": p.approval_id,
                "tool_name": p.tool_name,
                "args": p.args,
                "summary": p.summary,
            }
            for p in self._pending.values()
        ]

    async def resolve(self, approval_id: str, approved: bool) -> PendingApproval | None:
        item = self._pending.pop(approval_id, None)
        if not item:
            return None
        if not item.future.done():
            item.future.set_result(approved)
        await self.bus.emit(
            "approval_resolved",
            approval_id=approval_id,
            tool_name=item.tool_name,
            approved=approved,
        )
        return item

    async def resolve_latest(self, approved: bool) -> PendingApproval | None:
        latest = self.latest_pending()
        if not latest:
            return None
        return await self.resolve(latest.approval_id, approved)

    async def cancel_all(self) -> int:
        count = 0
        for aid in list(self._pending.keys()):
            if await self.resolve(aid, False) is not None:
                count += 1
        return count

    def _record_audit(
        self,
        tool_name: str,
        tier: str,
        args: dict[str, Any],
        decision: str,
        preview: str,
    ) -> None:
        if self.audit_callback:
            try:
                self.audit_callback(tool_name, tier, args, decision, preview)
            except Exception as exc:
                logger.warning("Failed to write audit log: %s", exc)

    async def execute(
        self, tool: ToolDef, args: dict[str, Any] | None = None
    ) -> ToolExecutionResult:
        raw_args = args if isinstance(args, dict) else {}
        call_args, arg_err = _validate_and_coerce_call_args(tool, raw_args)
        summary = tool.describe_action(call_args)
        if arg_err:
            self._record_audit(
                tool.name, tool.tier.value, raw_args, "invalid_args", arg_err
            )
            return ToolExecutionResult(
                output={"ok": False, "error": arg_err},
                approved=False,
            )

        if tool.tier == PermissionTier.CONFIRM:
            remembered_allow = False
            if (
                self.approval_store is not None
                and tool.name not in _NEVER_AUTO_REMEMBER
            ):
                try:
                    rule = self.approval_store.get_permission(f"{tool.name}:default")
                    if rule and rule.decision == "always_approve":
                        remembered_allow = True
                    elif rule and rule.decision == "always_deny":
                        msg = f"Blocked by ApprovalStore rule for {tool.name}"
                        self._record_audit(
                            tool.name, tool.tier.value, call_args, "denied", msg
                        )
                        return ToolExecutionResult(
                            output={"ok": False, "denied": True, "message": msg},
                            approved=False,
                        )
                except Exception:
                    pass

            if not remembered_allow:
                approval_id = uuid.uuid4().hex[:10]
                loop = asyncio.get_running_loop()
                fut: asyncio.Future[bool] = loop.create_future()
                self._pending[approval_id] = PendingApproval(
                    approval_id=approval_id,
                    tool_name=tool.name,
                    args=call_args,
                    summary=summary,
                    future=fut,
                )
                preview_info: dict[str, Any] | None = None
                if tool.preview_fn is not None:
                    try:
                        preview_info = tool.preview_fn(call_args)
                    except Exception:
                        preview_info = None
                wait_timeout = float(
                    tool.confirm_timeout_s
                    if tool.confirm_timeout_s is not None
                    else self.approval_timeout
                )
                emit_extra: dict[str, Any] = {}
                if isinstance(preview_info, dict):
                    if preview_info.get("preview_image_b64"):
                        emit_extra["preview_image_b64"] = preview_info[
                            "preview_image_b64"
                        ]
                    if preview_info.get("marker"):
                        emit_extra["marker"] = preview_info["marker"]
                if tool.confirm_timeout_s is not None:
                    emit_extra["timeout_seconds"] = wait_timeout

                await self.bus.emit(
                    "approval_request",
                    approval_id=approval_id,
                    tool_name=tool.name,
                    tier=tool.tier.value,
                    args=call_args,
                    summary=summary,
                    **emit_extra,
                )

                if self.on_prompt_voice:
                    try:
                        res = self.on_prompt_voice(
                            f"Sir, please confirm before I proceed: {summary}"
                        )
                        if inspect.isawaitable(res):
                            await res
                    except Exception as exc:
                        logger.debug("Approval voice prompt skipped: %s", exc)

                try:
                    approved = await asyncio.wait_for(fut, timeout=wait_timeout)
                except asyncio.TimeoutError:
                    self._pending.pop(approval_id, None)
                    approved = False
                    await self.bus.emit(
                        "approval_resolved",
                        approval_id=approval_id,
                        tool_name=tool.name,
                        approved=False,
                        timed_out=True,
                    )

                if not approved:
                    msg = f"User declined or timed out confirmation for: {summary}"
                    self._record_audit(
                        tool.name, tool.tier.value, call_args, "denied", msg
                    )
                    await self.bus.emit(
                        "tool_call",
                        name=tool.name,
                        args=call_args,
                        tier=tool.tier.value,
                        status="denied",
                        result_preview=msg,
                    )
                    return ToolExecutionResult(
                        output={"ok": False, "denied": True, "message": msg},
                        approved=False,
                    )

                if (
                    isinstance(preview_info, dict)
                    and preview_info.get("patch_rgb")
                    and preview_info.get("x") is not None
                    and preview_info.get("y") is not None
                ):
                    try:
                        from openjarvis.win32_hands.input_guard import PixelPatchGuard

                        after_rgb, _, _, _ = await asyncio.to_thread(
                            PixelPatchGuard.capture_patch_png_and_rgb,
                            int(preview_info["x"]),
                            int(preview_info["y"]),
                            240,
                            108,
                        )
                        if not PixelPatchGuard.patch_matches(
                            preview_info["patch_rgb"], after_rgb
                        ):
                            msg = "Paused — target changed during confirmation."
                            self._record_audit(
                                tool.name,
                                tool.tier.value,
                                call_args,
                                "stale_target",
                                msg,
                            )
                            return ToolExecutionResult(
                                output={
                                    "ok": False,
                                    "stale_target": True,
                                    "error": msg,
                                },
                                approved=False,
                            )
                    except Exception:
                        pass

        await self.bus.emit(
            "tool_call",
            name=tool.name,
            args=call_args,
            tier=tool.tier.value,
            status="running",
            result_preview=summary,
        )

        timeout_overrides = {"browser_use_task": 180.0}
        timeout_s = float(
            timeout_overrides.get(tool.name, getattr(self, "tool_timeout", 90.0))
        )
        try:
            if inspect.iscoroutinefunction(tool.handler):
                raw = await asyncio.wait_for(
                    tool.handler(**call_args), timeout=timeout_s
                )
            else:
                raw = await asyncio.wait_for(
                    asyncio.to_thread(tool.handler, **call_args), timeout=timeout_s
                )
                if inspect.isawaitable(raw):
                    raw = await asyncio.wait_for(raw, timeout=timeout_s)

            if isinstance(raw, ToolExecutionResult):
                exec_res = raw
            elif isinstance(raw, dict) and "_image_bytes" in raw:
                raw_copy = dict(raw)
                img = raw_copy.pop("_image_bytes")
                mime = raw_copy.pop("_image_mime", "image/png")
                if raw_copy.get("isError"):
                    raw_copy["ok"] = False
                exec_res = ToolExecutionResult(
                    output=raw_copy, image_bytes=img, image_mime=mime
                )
            elif isinstance(raw, dict) and raw.get("isError"):
                raw_copy = dict(raw)
                raw_copy["ok"] = False
                exec_res = ToolExecutionResult(output=raw_copy)
            else:
                exec_res = ToolExecutionResult(output=raw)

            preview = exec_res.to_text()[:240]
            decision = "approved" if tool.tier == PermissionTier.CONFIRM else "auto"
            self._record_audit(tool.name, tool.tier.value, call_args, decision, preview)
            await self.bus.emit(
                "tool_call",
                name=tool.name,
                args=call_args,
                tier=tool.tier.value,
                status="done",
                result_preview=preview,
            )
            return exec_res

        except asyncio.TimeoutError:
            err_msg = f"Tool '{tool.name}' timed out after {timeout_s:.0f}s."
            logger.warning(err_msg)
            self._record_audit(
                tool.name, tool.tier.value, call_args, "timeout", err_msg
            )
            await self.bus.emit(
                "tool_call",
                name=tool.name,
                args=call_args,
                tier=tool.tier.value,
                status="error",
                result_preview=err_msg,
            )
            return ToolExecutionResult(
                output={"ok": False, "error": err_msg, "timeout": True}
            )

        except Exception as exc:
            logger.exception("Tool '%s' raised an exception", tool.name)
            err_msg = f"{type(exc).__name__}: {exc}"
            self._record_audit(tool.name, tool.tier.value, call_args, "error", err_msg)
            await self.bus.emit(
                "tool_call",
                name=tool.name,
                args=call_args,
                tier=tool.tier.value,
                status="error",
                result_preview=err_msg,
            )
            return ToolExecutionResult(output={"ok": False, "error": err_msg})
