"""Groq Cloud engine with live model discovery & 400/404 dead-model failover."""

from __future__ import annotations

import logging
import os
from collections.abc import AsyncIterator, Sequence
from typing import Any, Dict, List

import httpx

from openjarvis.core.registry import EngineRegistry
from openjarvis.core.types import Message
from openjarvis.engine._base import (
    EngineConnectionError,
    estimate_prompt_tokens,
    messages_to_dicts,
)
from openjarvis.engine._openai_compat import _OpenAICompatibleEngine
from openjarvis.engine._stubs import StreamChunk

logger = logging.getLogger(__name__)

_DEFAULT_GROQ_MODELS = (
    "openai/gpt-oss-20b",
    "openai/gpt-oss-120b",
    "llama-3.3-70b-versatile",
)


def _is_chat_groq_model(model_id: str) -> bool:
    low = (model_id or "").lower()
    return bool(low) and not any(
        tok in low
        for tok in (
            "whisper",
            "orpheus",
            "safeguard",
            "prompt-guard",
            "guard",
            "compound",
            "allam",
            "playai",
            "tts",
        )
    )


def _strip_unsupported_groq_kwargs(kwargs: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in kwargs.items() if k not in ("num_ctx", "think", "num_gpu")}


def _sanitize_groq_messages(messages: Sequence[Message]) -> List[Dict[str, Any]]:
    """Serialize messages for Groq without non-standard fields."""
    dicts = messages_to_dicts(messages)
    for d in dicts:
        d.pop("images", None)
    return dicts


@EngineRegistry.register("groq")
class GroqEngine(_OpenAICompatibleEngine):
    """Sub-second Groq inference engine (~300ms) with live chat model discovery."""

    engine_id = "groq"
    is_cloud = True
    _default_host = "https://api.groq.com/openai"
    _api_prefix = "/v1"

    def __init__(
        self,
        host: str | None = None,
        *,
        api_key: str | None = None,
        timeout: float = 24.0,
    ) -> None:
        resolved_key = (api_key or os.environ.get("GROQ_API_KEY", "")).strip() or None
        super().__init__(host=host, api_key=resolved_key, timeout=timeout)
        self._dead_models: set[str] = set()
        self._discovered_models: list[str] | None = None

    def _discover_chat_models(self) -> list[str]:
        if self._discovered_models is not None:
            return self._discovered_models
        if not self._api_key:
            return []
        try:
            resp = self._client.get(f"{self._api_prefix}/models", timeout=6.0)
            if resp.status_code == 200:
                found = [
                    str(item.get("id") or "").strip()
                    for item in resp.json().get("data") or []
                    if item.get("active", True)
                    and _is_chat_groq_model(str(item.get("id") or ""))
                ]
                ordered = [m for m in _DEFAULT_GROQ_MODELS if m in found] + [
                    m for m in found if m not in _DEFAULT_GROQ_MODELS
                ]
                self._discovered_models = ordered
                return ordered
        except Exception as exc:
            logger.debug("Groq model discovery skipped: %s", exc)
        return []

    def _candidate_models(self, primary_model: str) -> list[str]:
        if self._discovered_models is None and primary_model in self._dead_models:
            self._discover_chat_models()
        raw = [primary_model, *(self._discovered_models or ()), *_DEFAULT_GROQ_MODELS]
        out: list[str] = []
        for mid in raw:
            ms = (mid or "").strip()
            if ms and ms not in self._dead_models and ms not in out:
                out.append(ms)
        return out or ["openai/gpt-oss-20b"]

    def _record_bad_model_status(
        self, model_id: str, status_code: int, body: str = ""
    ) -> bool:
        low = (body or "").lower()
        is_missing_model = status_code == 404 or (
            status_code == 400
            and any(
                tok in low
                for tok in (
                    "model_not_found",
                    "model_decommissioned",
                    "decommissioned",
                    "does not exist",
                )
            )
        )
        if is_missing_model:
            self._dead_models.add(model_id)
            if self._discovered_models is None:
                self._discover_chat_models()
        return is_missing_model

    def generate(
        self,
        messages: Sequence[Message],
        *,
        model: str = "openai/gpt-oss-20b",
        temperature: float = 0.7,
        max_tokens: int = 1024,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        if not self._api_key:
            raise EngineConnectionError("GROQ_API_KEY is not configured")

        sanitized = _sanitize_groq_messages(messages)
        extra_kw = _strip_unsupported_groq_kwargs(kwargs)
        last_exc: Exception | None = None
        for candidate in self._candidate_models(model):
            payload: Dict[str, Any] = {
                "model": candidate,
                "messages": sanitized,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "stream": False,
                **extra_kw,
            }
            if "tools" in payload and "tool_choice" not in payload:
                payload["tool_choice"] = "auto"
            try:
                url = f"{self._api_prefix}/chat/completions"
                resp = self._client.post(url, json=payload)
                if resp.status_code == 413:
                    last_exc = EngineConnectionError(
                        f"groq payload too large for '{candidate}' "
                        f"({resp.status_code}); shift to long-context engine"
                    )
                    break
                if resp.status_code in (400, 404, 429):
                    body_low = resp.text.lower()
                    if resp.status_code == 429 or "tool_use_failed" in body_low:
                        last_exc = EngineConnectionError(
                            f"groq model '{candidate}' rejected "
                            f"({resp.status_code}): {resp.text[:240]}"
                        )
                        continue
                    last_exc = EngineConnectionError(
                        f"groq model '{candidate}' rejected "
                        f"({resp.status_code}): {resp.text[:240]}"
                    )
                    if self._record_bad_model_status(
                        candidate, resp.status_code, resp.text
                    ):
                        continue
                    break
                resp.raise_for_status()
                data = resp.json()
                choices = data.get("choices") or []
                if not choices:
                    return {
                        "content": "",
                        "usage": data.get("usage", {}),
                        "model": candidate,
                        "finish_reason": "stop",
                    }
                choice = choices[0]
                usage = data.get("usage") or {}
                reported_prompt = usage.get("prompt_tokens", 0)
                prompt_tokens = max(reported_prompt, estimate_prompt_tokens(messages))
                completion_tokens = usage.get("completion_tokens", 0)
                result: Dict[str, Any] = {
                    "content": choice["message"].get("content") or "",
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "prompt_tokens_evaluated": reported_prompt or prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "total_tokens": prompt_tokens + completion_tokens,
                    },
                    "model": data.get("model", candidate),
                    "finish_reason": choice.get("finish_reason", "stop"),
                    "cost_usd": 0.0,
                }
                raw_tcs = choice["message"].get("tool_calls") or []
                if raw_tcs:
                    result["tool_calls"] = [
                        {
                            "id": tc.get("id", ""),
                            "name": tc.get("function", {}).get("name", ""),
                            "arguments": tc.get("function", {}).get("arguments", "{}"),
                        }
                        for tc in raw_tcs
                    ]
                return result
            except httpx.HTTPError as exc:
                last_exc = EngineConnectionError(
                    f"groq request failed for '{candidate}': {exc}"
                )

        raise last_exc or EngineConnectionError("Groq completion failed")

    async def stream(
        self,
        messages: Sequence[Message],
        *,
        model: str = "openai/gpt-oss-20b",
        temperature: float = 0.7,
        max_tokens: int = 1024,
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        async for chunk in self.stream_full(
            messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs,
        ):
            if chunk.content:
                yield chunk.content

    async def stream_full(
        self,
        messages: Sequence[Message],
        *,
        model: str = "openai/gpt-oss-20b",
        temperature: float = 0.7,
        max_tokens: int = 1024,
        **kwargs: Any,
    ) -> AsyncIterator[StreamChunk]:
        if not self._api_key:
            raise EngineConnectionError("GROQ_API_KEY is not configured")

        extra_kw = _strip_unsupported_groq_kwargs(kwargs)
        clean_msgs = [
            Message(
                role=m.role,
                content=m.content,
                name=m.name,
                tool_calls=m.tool_calls,
                tool_call_id=m.tool_call_id,
                metadata=m.metadata,
            )
            for m in messages
        ]
        last_exc: Exception | None = None
        for candidate in self._candidate_models(model):
            emitted = False
            try:
                async for chunk in super().stream_full(
                    clean_msgs,
                    model=candidate,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    **extra_kw,
                ):
                    emitted = True
                    yield chunk
                if emitted:
                    return
            except EngineConnectionError as exc:
                if emitted:
                    raise
                last_exc = exc
                msg = str(exc)
                if self._record_bad_model_status(
                    candidate, 404 if "404" in msg else 400, msg
                ):
                    continue
                if "429" in msg or "tool_use_failed" in msg.lower():
                    continue
                break
        if last_exc is not None:
            raise last_exc

    def list_models(self) -> List[str]:
        discovered = self._discover_chat_models()
        return discovered or list(_DEFAULT_GROQ_MODELS)

    def can_serve(self, model: str) -> bool:
        return bool(self._api_key) and _is_chat_groq_model(model)

    def health(self) -> bool:
        return bool(self._api_key)


__all__ = ["GroqEngine"]
