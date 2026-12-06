"""Unified LLM Router Adapter backed by OpenJarvis DualGearEngine + DesktopSecurityGuard."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import uuid
from dataclasses import dataclass, field
from typing import Any, AsyncIterator

from openjarvis.core.types import Message, Role, ToolCall
from openjarvis.engine.dual_gear import DualGearEngine
from openjarvis.security.desktop_guard import DesktopSecurityGuard
from openjarvis.win32_hands.config import JarvisConfig
from openjarvis.win32_hands.permissions import ToolDef

logger = logging.getLogger("jarvis.llm")


@dataclass
class ToolCallRequest:
    call_id: str
    name: str
    args: dict[str, Any] = field(default_factory=dict)


@dataclass
class LLMResponse:
    text: str = ""
    tool_calls: list[ToolCallRequest] = field(default_factory=list)


class LLMRouter:
    """Compatibility LLMRouter facade delegating directly to OpenJarvis DualGearEngine."""

    def __init__(self, config: JarvisConfig, engine: DualGearEngine | None = None) -> None:
        self.config = config
        self._guard = DesktopSecurityGuard()
        self._engine = engine
        self._dead_groq_models: set[str] = {
            "llama-3.3-70b-versatile",
            "llama-3.1-8b-instant",
            "meta-llama/llama-4-scout-17b-16e-instruct",
        }
        self._discovered_groq_models: list[str] | None = None

    def _sync_env_and_engine(self) -> DualGearEngine:
        if self.config.runtime.offline_mode:
            os.environ["LLM_PROVIDER"] = "ollama"
        elif self.config.llm_provider:
            os.environ["LLM_PROVIDER"] = self.config.llm_provider
            if self.config.llm_provider == "ollama":
                self.config.runtime.offline_mode = True
        if self.config.gemini_api_key:
            os.environ["GEMINI_API_KEY"] = self.config.gemini_api_key
        if self.config.groq_api_key:
            os.environ["GROQ_API_KEY"] = self.config.groq_api_key
        if self.config.openai_api_key:
            os.environ["OPENAI_API_KEY"] = self.config.openai_api_key
        if self.config.gemini_model:
            os.environ["GEMINI_MODEL"] = self.config.gemini_model
        if self.config.llm_provider:
            os.environ["LLM_PROVIDER"] = self.config.llm_provider
        if self.config.openrouter_api_key:
            os.environ["OPENROUTER_API_KEY"] = self.config.openrouter_api_key
        if self.config.openrouter_model:
            os.environ["OPENROUTER_MODEL"] = self.config.openrouter_model
        if self.config.local_llm_base_url:
            os.environ["LOCAL_LLM_BASE_URL"] = self.config.local_llm_base_url
        if self.config.local_llm_model:
            os.environ["LOCAL_LLM_MODEL"] = self.config.local_llm_model
        if self.config.local_llm_api_key:
            os.environ["LOCAL_LLM_API_KEY"] = self.config.local_llm_api_key
        if self.config.groq_model:
            os.environ["GROQ_MODEL"] = self.config.groq_model
        if self.config.ollama_model:
            os.environ["OLLAMA_MODEL"] = self.config.ollama_model
        if self.config.ollama_base_url:
            os.environ["OLLAMA_BASE_URL"] = self.config.ollama_base_url
        if self._engine is None:
            self._engine = DualGearEngine()
        return self._engine

    @staticmethod
    def _gemini_candidates(configured_model: str) -> list[str]:
        primary = (configured_model or "gemini-3.5-flash-lite").strip()
        if primary in ("gemini-2.5-flash", "gemini-2.5-flash-lite"):
            primary = "gemini-3.5-flash-lite"
        ordered: list[str] = []
        for candidate in (primary, "gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-3.8-flash"):
            if candidate and candidate not in ordered:
                ordered.append(candidate)
        return ordered

    @staticmethod
    def _needs_multimodal_or_long_ctx(conversation: list[dict[str, Any]]) -> bool:
        total_chars = 0
        for turn in conversation:
            if turn.get("image_bytes"):
                return True
            if turn.get("role") == "tool_results":
                for tr in turn.get("results") or []:
                    if tr.get("image_bytes"):
                        return True
                    total_chars += len(str(tr.get("output", "")))
            else:
                total_chars += len(str(turn.get("content", "")))
        return total_chars > 9500

    def _provider_chain(self, *, multimodal: bool = False) -> list[str]:
        eng = self._sync_env_and_engine()
        return eng._provider_order(multimodal=multimodal)

    def active_provider_name(self) -> str:
        pref = self.config.llm_provider
        if pref == "local":
            lbl = self.config.local_llm_model or "server"
            return f"local ({lbl})"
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
        for turn in conversation:
            role = turn.get("role", "user")
            if role == "tool_results":
                for tr in turn.get("results") or []:
                    out_txt = json.dumps(tr.get("output", ""), ensure_ascii=False, default=str)
                    if len(out_txt) > 6500:
                        out_txt = out_txt[:6500] + "\n...[truncated]..."
                    out_txt, _ = self._guard.guard_untrusted_tool_output(
                        str(tr.get("name") or "tool"), out_txt
                    )
                    meta: dict[str, Any] = {}
                    if tr.get("image_bytes"):
                        meta["image_bytes"] = tr["image_bytes"]
                        meta["image_mime"] = tr.get("image_mime", "image/png")
                    msgs.append(
                        Message(
                            role=Role.TOOL,
                            name=str(tr.get("name") or "tool"),
                            tool_call_id=str(tr.get("call_id") or uuid.uuid4().hex[:8]),
                            content=out_txt,
                            metadata=meta,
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
                msgs.append(Message(role=Role.ASSISTANT, content="", tool_calls=tcs or None))
            elif role == "assistant":
                msgs.append(Message(role=Role.ASSISTANT, content=str(turn.get("content") or "")))
            else:
                txt = self._guard.scrub_outbound_text(str(turn.get("content") or ""))
                meta = {}
                images: list[str] | None = None
                if turn.get("image_bytes"):
                    raw_img = bytes(turn["image_bytes"])
                    meta["image_bytes"] = raw_img
                    meta["image_mime"] = turn.get("image_mime", "image/png")
                    images = [base64.b64encode(raw_img).decode("ascii")]
                msgs.append(Message(role=Role.USER, content=txt, metadata=meta, images=images))
        return msgs

    async def complete(
        self,
        *,
        system_prompt: str,
        conversation: list[dict[str, Any]],
        tools: list[ToolDef],
    ) -> LLMResponse:
        has_cloud = bool(
            self.config.gemini_api_key
            or self.config.groq_api_key
            or self.config.openai_api_key
            or self.config.openrouter_api_key
        )
        has_local = bool(self.config.local_llm_base_url)
        if not has_cloud and not has_local and self.config.llm_provider not in ("ollama", "local"):
            try:
                eng = self._sync_env_and_engine()
                res = await asyncio.to_thread(
                    eng._ollama.generate,
                    self._to_openjarvis_messages(system_prompt, conversation),
                    model=self.config.ollama_model,
                    timeout=6.0,
                )
                return LLMResponse(text=str(res.get("content") or ""))
            except Exception:
                return LLMResponse(
                    text=(
                        "I'm online, Sir—everyday PC commands (volume, brightness, timers, lock, routines) work without any key, "
                        "and you can add a free Gemini/Groq key in Settings (or run Ollama locally) for full AI reasoning."
                    )
                )

        eng = self._sync_env_and_engine()
        messages = self._to_openjarvis_messages(system_prompt, conversation)
        openai_tools = [t.to_openai_schema() for t in tools] if tools else None
        kw: dict[str, Any] = {}
        if openai_tools:
            kw["tools"] = openai_tools
            kw["tool_choice"] = "auto"

        raw = await asyncio.to_thread(
            eng.generate,
            messages,
            model="",
            temperature=0.25,
            max_tokens=1600,
            **kw,
        )
        parsed_calls: list[ToolCallRequest] = []
        for idx, tc in enumerate(raw.get("tool_calls") or []):
            args_raw = tc.get("arguments", "{}")
            try:
                parsed_args = json.loads(args_raw) if isinstance(args_raw, str) else dict(args_raw or {})
            except (json.JSONDecodeError, TypeError):
                parsed_args = {}
            parsed_calls.append(
                ToolCallRequest(
                    call_id=str(tc.get("id") or f"tc_{idx}"),
                    name=str(tc.get("name") or ""),
                    args=parsed_args if isinstance(parsed_args, dict) else {},
                )
            )
        return LLMResponse(text=str(raw.get("content") or "").strip(), tool_calls=parsed_calls)

    async def stream_text(
        self,
        *,
        system_prompt: str,
        conversation: list[dict[str, Any]],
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
        if not has_cloud and not has_local and self.config.llm_provider not in ("ollama", "local"):
            fb = await self.complete(system_prompt=system_prompt, conversation=conversation, tools=[])
            if fb.text:
                yield fb.text
            return

        async for token in eng.stream(messages, model="", temperature=0.25, max_tokens=1600):
            if token:
                yield token

    async def aclose(self) -> None:
        if self._engine is not None:
            self._engine.close()


__all__ = ["LLMResponse", "LLMRouter", "ToolCallRequest"]
