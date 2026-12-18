"""Unified LLM Router Adapter backed by OpenJarvis DualGearEngine + DesktopSecurityGuard."""

from __future__ import annotations

import asyncio
import base64
import inspect
import json
import logging
import os
import re
import uuid
from dataclasses import dataclass, field
from typing import Any, AsyncIterator

from openjarvis.core.types import Message, Role, ToolCall
from openjarvis.engine.dual_gear import DualGearEngine
from openjarvis.security.desktop_guard import DesktopSecurityGuard
from openjarvis.win32_hands.config import JarvisConfig
from openjarvis.win32_hands.permissions import ToolDef

logger = logging.getLogger("jarvis.llm")
_THINK_BLOCK_RE = re.compile(r"<think>.*?(?:</think>|$)", re.S | re.I)


def _strip_think_blocks(text: str) -> str:
    cleaned = _THINK_BLOCK_RE.sub("", text or "")
    cleaned = re.sub(r"</think>", "", cleaned, flags=re.I)
    return cleaned.strip()


@dataclass
class ToolCallRequest:
    call_id: str
    name: str
    args: dict[str, Any] = field(default_factory=dict)


@dataclass
class LLMResponse:
    text: str = ""
    tool_calls: list[ToolCallRequest] = field(default_factory=list)


def _accepts_kwarg(fn: Any, kwarg: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD or param.name == kwarg:
            return True
    return False


class LLMRouter:
    """Compatibility LLMRouter facade delegating directly to OpenJarvis DualGearEngine."""

    def __init__(
        self, config: JarvisConfig, engine: DualGearEngine | None = None
    ) -> None:
        self.config = config
        self._guard = DesktopSecurityGuard()
        self._engine = engine
        self._env_fingerprint: tuple[str, ...] | None = None
        self._pending_local_saved: list[tuple[int, str]] = []
        self.last_model_used: str = ""
        self.last_latency_ms: float = 0.0

    @staticmethod
    def _set_or_clear_env(key: str, value: str) -> None:
        clean = (value or "").strip()
        if clean:
            os.environ[key] = clean
        else:
            os.environ.pop(key, None)

    def _sync_env_and_engine(self) -> DualGearEngine:
        pref = (self.config.llm_provider or "groq").strip().lower()
        if pref == "local":
            eff_provider = "local"
        elif self.config.runtime.offline_mode or pref == "ollama":
            self.config.runtime.offline_mode = True
            eff_provider = "ollama"
        else:
            eff_provider = pref
        os.environ["LLM_PROVIDER"] = eff_provider

        self._set_or_clear_env("GEMINI_API_KEY", self.config.gemini_api_key)
        self._set_or_clear_env("GROQ_API_KEY", self.config.groq_api_key)
        self._set_or_clear_env(
            "CEREBRAS_API_KEY", getattr(self.config, "cerebras_api_key", "")
        )
        self._set_or_clear_env(
            "NVIDIA_API_KEY", getattr(self.config, "nvidia_api_key", "")
        )
        self._set_or_clear_env(
            "FREE_LLM_BASE_URL", getattr(self.config, "free_llm_base_url", "")
        )
        self._set_or_clear_env("OPENAI_API_KEY", self.config.openai_api_key)
        self._set_or_clear_env("OPENROUTER_API_KEY", self.config.openrouter_api_key)
        self._set_or_clear_env("LOCAL_LLM_BASE_URL", self.config.local_llm_base_url)
        self._set_or_clear_env("LOCAL_LLM_MODEL", self.config.local_llm_model)
        self._set_or_clear_env("LOCAL_LLM_API_KEY", self.config.local_llm_api_key)
        if self.config.gemini_model:
            os.environ["GEMINI_MODEL"] = self.config.gemini_model
        if getattr(self.config, "cerebras_model", ""):
            os.environ["CEREBRAS_MODEL"] = self.config.cerebras_model
        if getattr(self.config, "nvidia_model", ""):
            os.environ["NVIDIA_MODEL"] = self.config.nvidia_model
        if self.config.openrouter_model:
            os.environ["OPENROUTER_MODEL"] = self.config.openrouter_model
        if self.config.groq_model:
            os.environ["GROQ_MODEL"] = self.config.groq_model
        if self.config.ollama_model:
            os.environ["OLLAMA_MODEL"] = self.config.ollama_model
        if self.config.ollama_base_url:
            os.environ["OLLAMA_BASE_URL"] = self.config.ollama_base_url

        fp = (
            eff_provider,
            self.config.gemini_api_key.strip(),
            self.config.groq_api_key.strip(),
            getattr(self.config, "cerebras_api_key", "").strip(),
            getattr(self.config, "nvidia_api_key", "").strip(),
            getattr(self.config, "free_llm_base_url", "").strip(),
            self.config.openai_api_key.strip(),
            self.config.openrouter_api_key.strip(),
            self.config.local_llm_base_url.strip(),
            self.config.ollama_base_url.strip(),
        )
        if self._engine is None:
            self._engine = DualGearEngine()
            self._env_fingerprint = fp
        elif self._env_fingerprint is None or fp != self._env_fingerprint:
            self._engine.reload_from_env()
            self._env_fingerprint = fp
        if self._pending_local_saved and hasattr(
            self._engine, "record_local_tokens_saved"
        ):
            for tok_amt, tok_src in self._pending_local_saved:
                self._engine.record_local_tokens_saved(tok_amt, source=tok_src)
            self._pending_local_saved.clear()
        return self._engine

    def record_local_tokens_saved(self, tokens: int, source: str = "reflex") -> None:
        """Forward local/reflex saved token counts to the underlying engine."""
        amt = max(0, int(tokens))
        if amt <= 0:
            return
        eng = self._engine
        if eng is not None and hasattr(eng, "record_local_tokens_saved"):
            eng.record_local_tokens_saved(amt, source=source)
        else:
            self._pending_local_saved.append((amt, source))

    def get_token_stats(self) -> dict[str, Any]:
        """Return live in-memory token telemetry from the underlying engine."""
        eng = self._engine
        if eng is not None and hasattr(eng, "get_token_stats"):
            return dict(eng.get_token_stats())
        pending_total = sum(amt for amt, _ in self._pending_local_saved)
        return {
            "cloud_tokens_used": 0,
            "local_tokens_saved": pending_total,
            "provider_requests": {},
            "active_cooldowns": {},
        }

    @staticmethod
    def _gemini_candidates(configured_model: str) -> list[str]:
        primary = (configured_model or "gemini-3.5-flash-lite").strip()
        if primary in ("gemini-2.5-flash", "gemini-2.5-flash-lite"):
            primary = "gemini-3.5-flash-lite"
        ordered: list[str] = []
        for candidate in (
            primary,
            "gemini-3.5-flash-lite",
            "gemini-2.5-flash-lite",
            "gemini-flash-latest",
        ):
            if candidate and candidate not in ordered:
                ordered.append(candidate)
        return ordered

    def _provider_chain(self, *, multimodal: bool = False) -> list[str]:
        eng = self._sync_env_and_engine()
        order = list(eng._provider_order(multimodal=multimodal))
        if multimodal:
            order = [p for p in order if p != "groq"]
        pref = (self.config.llm_provider or "").strip().lower()
        if pref and pref in order:
            order.remove(pref)
            order.insert(0, pref)
        elif pref == "gemini" and self.config.gemini_api_key and "gemini" not in order:
            order.insert(0, "gemini")
        return order

    def active_provider_name(self) -> str:
        pref = self.config.llm_provider
        if pref == "free_llm":
            return "free_llm (localhost:4000)"
        if pref == "litellm":
            return "litellm (Groq→Cerebras→Gemini)"
        if pref == "local":
            lbl = self.config.local_llm_model or "server"
            return f"local ({lbl})"
        if pref == "hybrid":
            lbl = self.config.local_llm_model or "local"
            return f"hybrid ({lbl}+cloud)"
        if pref == "openrouter" and self.config.openrouter_api_key:
            return f"openrouter ({self.config.openrouter_model})"
        if self.config.runtime.offline_mode or pref == "ollama":
            return "ollama (unlimited)"
        if self.config.groq_api_key and self.config.gemini_api_key:
            return f"{pref}(groq+gemini)"
        if self.config.groq_api_key:
            return "groq"
        if self.config.gemini_api_key:
            return "gemini"
        if self.config.openai_api_key:
            return "openai"
        if self.config.openrouter_api_key:
            return "openrouter"
        if self.config.local_llm_base_url:
            return "local"
        return "unconfigured"

    def ollama_status(self, *, force: bool = False) -> dict[str, Any]:
        return self._sync_env_and_engine().ollama_status(force=force)

    def _to_openjarvis_messages(
        self, system_prompt: str, conversation: list[dict[str, Any]]
    ) -> list[Message]:
        msgs: list[Message] = [Message(role=Role.SYSTEM, content=system_prompt)]
        last_tr_idx = max(
            (i for i, t in enumerate(conversation) if t.get("role") == "tool_results"),
            default=-1,
        )
        for idx, turn in enumerate(conversation):
            role = turn.get("role", "user")
            if role == "tool_results":
                cap = 3000 if idx == last_tr_idx else 800
                for tr in turn.get("results") or []:
                    out_txt = json.dumps(
                        tr.get("output", ""), ensure_ascii=False, default=str
                    )
                    if len(out_txt) > cap:
                        out_txt = out_txt[:cap] + "\n...[truncated]..."
                    out_txt, _ = self._guard.guard_untrusted_tool_output(
                        str(tr.get("name") or "tool"), out_txt
                    )
                    meta: dict[str, Any] = {}
                    tr_images: list[str] | None = None
                    if tr.get("image_bytes"):
                        raw_img = bytes(tr["image_bytes"])
                        meta["image_bytes"] = raw_img
                        meta["image_mime"] = tr.get("image_mime", "image/png")
                        tr_images = [base64.b64encode(raw_img).decode("ascii")]
                    msgs.append(
                        Message(
                            role=Role.TOOL,
                            name=str(tr.get("name") or "tool"),
                            tool_call_id=str(tr.get("call_id") or uuid.uuid4().hex[:8]),
                            content=out_txt,
                            metadata=meta,
                            images=tr_images,
                        )
                    )
            elif role == "assistant_tool_calls":
                tcs = [
                    ToolCall(
                        id=str(tc.get("call_id") or uuid.uuid4().hex[:8]),
                        name=str(tc.get("name") or ""),
                        arguments=json.dumps(tc.get("args") or {}),
                    )
                    for tc in (turn.get("calls") or [])
                ]
                msgs.append(
                    Message(role=Role.ASSISTANT, content="", tool_calls=tcs or None)
                )
            elif role == "assistant":
                msgs.append(
                    Message(role=Role.ASSISTANT, content=str(turn.get("content") or ""))
                )
            else:
                txt = self._guard.scrub_outbound_text(str(turn.get("content") or ""))
                meta = {}
                images: list[str] | None = None
                if turn.get("image_bytes"):
                    raw_img = bytes(turn["image_bytes"])
                    meta["image_bytes"] = raw_img
                    meta["image_mime"] = turn.get("image_mime", "image/png")
                    images = [base64.b64encode(raw_img).decode("ascii")]
                msgs.append(
                    Message(role=Role.USER, content=txt, metadata=meta, images=images)
                )
        return msgs

    async def complete(
        self,
        *,
        system_prompt: str,
        conversation: list[dict[str, Any]],
        tools: list[ToolDef],
        prefer_local_simple: bool = False,
    ) -> LLMResponse:
        has_cloud = bool(
            self.config.gemini_api_key
            or self.config.groq_api_key
            or getattr(self.config, "cerebras_api_key", "")
            or getattr(self.config, "nvidia_api_key", "")
            or self.config.openai_api_key
            or self.config.openrouter_api_key
        )
        has_local = bool(
            self.config.local_llm_base_url
            or getattr(self.config, "free_llm_base_url", "")
        )
        openai_tools = [t.to_openai_schema() for t in tools] if tools else None
        if (
            not has_cloud
            and not has_local
            and self.config.llm_provider not in ("ollama", "local", "free_llm")
        ):
            try:
                eng = self._sync_env_and_engine()
                status = await asyncio.to_thread(eng.ollama_status)
                if not status.get("online"):
                    return LLMResponse(
                        text=(
                            "I'm online, Sir—everyday PC commands (volume, brightness, timers, lock, routines) work without any key, "
                            "and you can add a free Gemini/Groq key in Settings (or run Ollama / Free-LLM locally) for full AI reasoning."
                        )
                    )
                ol_model = eng._resolve_ollama_model()
                messages = self._to_openjarvis_messages(system_prompt, conversation)
                from openjarvis.engine.dual_gear import _estimate_ollama_num_ctx

                ol_kw: dict[str, Any] = {
                    "num_ctx": _estimate_ollama_num_ctx(messages, tools=openai_tools)
                }
                if openai_tools:
                    ol_kw["tools"] = openai_tools
                raw = await asyncio.wait_for(
                    asyncio.to_thread(
                        eng._ollama.generate,
                        messages,
                        model=ol_model,
                        **ol_kw,
                    ),
                    timeout=60.0,
                )
            except Exception as exc:
                return LLMResponse(
                    text=f"Local Ollama inference failed ({exc}), or add a free cloud API key in Settings."
                )
        else:
            eng = self._sync_env_and_engine()
            messages = self._to_openjarvis_messages(system_prompt, conversation)
            kw: dict[str, Any] = {}
            if openai_tools:
                kw["tools"] = openai_tools
                kw["tool_choice"] = "auto"
            if prefer_local_simple and _accepts_kwarg(
                eng.generate, "prefer_local_simple"
            ):
                kw["prefer_local_simple"] = True

            raw = await asyncio.wait_for(
                asyncio.to_thread(
                    eng.generate,
                    messages,
                    model="",
                    temperature=0.25,
                    max_tokens=700 if openai_tools else 1600,
                    **kw,
                ),
                timeout=95.0,
            )
        if isinstance(raw, dict):
            if raw.get("model"):
                self.last_model_used = str(raw["model"])
            if raw.get("latency_ms") is not None:
                self.last_latency_ms = float(raw["latency_ms"])
        elif hasattr(eng, "last_latency_ms") and eng.last_latency_ms:
            self.last_latency_ms = float(eng.last_latency_ms)
        parsed_calls: list[ToolCallRequest] = []
        for idx, tc in enumerate(raw.get("tool_calls") or []):
            args_raw = tc.get("arguments", "{}")
            try:
                parsed_args = (
                    json.loads(args_raw)
                    if isinstance(args_raw, str)
                    else dict(args_raw or {})
                )
            except (json.JSONDecodeError, TypeError):
                parsed_args = {}
            parsed_calls.append(
                ToolCallRequest(
                    call_id=str(tc.get("id") or f"tc_{idx}"),
                    name=str(tc.get("name") or ""),
                    args=parsed_args if isinstance(parsed_args, dict) else {},
                )
            )
        cleaned_text = _strip_think_blocks(str(raw.get("content") or ""))
        if not parsed_calls and cleaned_text:
            stripped_json = cleaned_text.strip()
            if stripped_json.startswith("```"):
                stripped_json = re.sub(
                    r"^```[a-zA-Z]*\s*|\s*```$", "", stripped_json, flags=re.S
                ).strip()
            if (
                stripped_json.startswith("{")
                and '"name"' in stripped_json
                and '"arguments"' in stripped_json
            ):
                try:
                    obj = json.loads(stripped_json)
                except (json.JSONDecodeError, TypeError):
                    obj = None
                if isinstance(obj, dict) and isinstance(obj.get("name"), str):
                    cand_name = obj["name"].strip()
                    valid_names = {t.name for t in tools} if tools else set()
                    raw_args = obj.get("arguments")
                    cand_args = raw_args if isinstance(raw_args, dict) else {}
                    if cand_name in valid_names:
                        parsed_calls.append(
                            ToolCallRequest(
                                call_id="tc_recovered_0", name=cand_name, args=cand_args
                            )
                        )
                        cleaned_text = ""
                    else:
                        cleaned_text = ""
        return LLMResponse(
            text=cleaned_text,
            tool_calls=parsed_calls,
        )

    async def stream_text(
        self,
        *,
        system_prompt: str,
        conversation: list[dict[str, Any]],
        prefer_local_simple: bool = False,
    ) -> AsyncIterator[str]:
        eng = self._sync_env_and_engine()
        messages = self._to_openjarvis_messages(system_prompt, conversation)
        has_cloud = bool(
            self.config.gemini_api_key
            or self.config.groq_api_key
            or self.config.openai_api_key
            or self.config.openrouter_api_key
        )
        has_local = bool(self.config.local_llm_base_url)
        if (
            not has_cloud
            and not has_local
            and self.config.llm_provider not in ("ollama", "local")
        ):
            fb = await self.complete(
                system_prompt=system_prompt,
                conversation=conversation,
                tools=[],
                prefer_local_simple=prefer_local_simple,
            )
            if fb.text:
                yield fb.text
            return

        stream_kw: dict[str, Any] = {}
        if prefer_local_simple and _accepts_kwarg(eng.stream, "prefer_local_simple"):
            stream_kw["prefer_local_simple"] = True

        async for token in eng.stream(
            messages, model="", temperature=0.25, max_tokens=1600, **stream_kw
        ):
            if token:
                yield token
        if getattr(eng, "last_model_used", ""):
            self.last_model_used = str(eng.last_model_used)
        if getattr(eng, "last_latency_ms", 0.0):
            self.last_latency_ms = float(eng.last_latency_ms)

    async def aclose(self) -> None:
        if self._engine is not None:
            self._engine.close()


__all__ = ["LLMResponse", "LLMRouter", "ToolCallRequest"]
