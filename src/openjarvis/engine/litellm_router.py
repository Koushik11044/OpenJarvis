"""BerriAI LiteLLM Router bridge: Groq -> Cerebras -> Gemini -> OpenRouter -> OpenAI -> Local MX330."""

from __future__ import annotations

import logging
import os
import re
import time
from collections.abc import AsyncIterator, Sequence
from typing import Any

from openjarvis.core.types import Message
from openjarvis.engine._stubs import StreamChunk
from openjarvis.engine.openai_compat_engines import normalize_openai_base_url

logger = logging.getLogger("jarvis.litellm")
_THINK_TAG_RE = re.compile(r"<think>.*?(?:</think>|$)", re.S | re.I)


def _strip_think(text: str) -> str:
    cleaned = _THINK_TAG_RE.sub("", text or "")
    return re.sub(r"</think>", "", cleaned, flags=re.I).strip()


def _messages_to_openai(messages: Sequence[Message]) -> list[dict[str, Any]]:
    """Convert OpenJarvis `Message` objects into OpenAI-compatible dicts for LiteLLM."""
    out: list[dict[str, Any]] = []
    for m in messages:
        role = m.role.value if hasattr(m.role, "value") else str(m.role)
        raw_imgs: list[str] = list(getattr(m, "images", None) or [])
        meta = getattr(m, "metadata", None) or {}
        if not raw_imgs and isinstance(meta.get("image_bytes"), (bytes, bytearray)):
            import base64

            mime = str(meta.get("image_mime") or "image/png")
            b64 = base64.b64encode(bytes(meta["image_bytes"])).decode("ascii")
            raw_imgs.append(f"data:{mime};base64,{b64}")

        if raw_imgs and role == "user":
            content: Any = [{"type": "text", "text": m.text}]
            for img in raw_imgs:
                url = img if img.startswith("data:") else f"data:image/png;base64,{img}"
                content.append({"type": "image_url", "image_url": {"url": url}})
            out.append({"role": role, "content": content})
            continue

        msg_dict: dict[str, Any] = {"role": role, "content": m.text}
        if m.name:
            msg_dict["name"] = m.name
        if m.tool_call_id:
            msg_dict["tool_call_id"] = m.tool_call_id
        if m.tool_calls:
            msg_dict["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.name, "arguments": tc.arguments},
                }
                for tc in m.tool_calls
            ]
        out.append(msg_dict)
    return out


class LiteLLMRouterBridge:
    """Rate-limit-aware multi-provider Router wrapping `litellm.Router`."""

    def __init__(self) -> None:
        self._router: Any = None
        self._text_chain: list[str] = []
        self._vision_chain: list[str] = []
        self._signature: tuple[str, ...] = ()

    def _env_signature(self) -> tuple[str, ...]:
        keys = (
            "GROQ_API_KEY",
            "GROQ_MODEL",
            "CEREBRAS_API_KEY",
            "CEREBRAS_MODEL",
            "GEMINI_API_KEY",
            "GEMINI_MODEL",
            "OPENROUTER_API_KEY",
            "OPENROUTER_MODEL",
            "OPENAI_API_KEY",
            "OPENAI_MODEL",
            "LOCAL_LLM_BASE_URL",
            "LOCAL_LLM_MODEL",
            "LOCAL_LLM_API_KEY",
        )
        return tuple(os.environ.get(k, "").strip() for k in keys)

    def _ensure_router(self) -> Any:
        sig = self._env_signature()
        if self._router is not None and sig == self._signature:
            return self._router

        import litellm

        litellm.telemetry = False
        litellm.suppress_debug_info = True
        litellm.drop_params = True
        logging.getLogger("LiteLLM").setLevel(logging.WARNING)
        logging.getLogger("LiteLLM Router").setLevel(logging.WARNING)

        groq_key = os.environ.get("GROQ_API_KEY", "").strip()
        groq_model = (os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b").strip() or "openai/gpt-oss-120b")
        cerebras_key = os.environ.get("CEREBRAS_API_KEY", "").strip()
        cerebras_model = (os.environ.get("CEREBRAS_MODEL", "llama-3.3-70b").strip() or "llama-3.3-70b")
        gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
        gemini_model = (os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite")
        or_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
        or_model = (
            os.environ.get("OPENROUTER_MODEL", "meta-llama/llama-3.3-70b-instruct:free").strip()
            or "meta-llama/llama-3.3-70b-instruct:free"
        )
        openai_key = os.environ.get("OPENAI_API_KEY", "").strip()
        openai_model = (os.environ.get("OPENAI_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini")
        local_url = os.environ.get("LOCAL_LLM_BASE_URL", "").strip()
        local_model = (os.environ.get("LOCAL_LLM_MODEL", "Qwen3-1.7B-Q4_K_M").strip() or "Qwen3-1.7B-Q4_K_M")
        local_key = os.environ.get("LOCAL_LLM_API_KEY", "").strip() or "local"

        model_list: list[dict[str, Any]] = []
        text_chain: list[str] = []
        vision_chain: list[str] = []

        if groq_key:
            model_list.append(
                {
                    "model_name": "groq-primary",
                    "litellm_params": {
                        "model": f"groq/{groq_model}",
                        "api_key": groq_key,
                        "timeout": 25.0,
                    },
                }
            )
            text_chain.append("groq-primary")
            backup_groq = "qwen/qwen3.8-27b" if groq_model == "openai/gpt-oss-120b" else "openai/gpt-oss-120b"
            model_list.append(
                {
                    "model_name": "groq-backup",
                    "litellm_params": {
                        "model": f"groq/{backup_groq}",
                        "api_key": groq_key,
                        "timeout": 25.0,
                    },
                }
            )
            text_chain.append("groq-backup")

        if cerebras_key:
            model_list.append(
                {
                    "model_name": "cerebras-tier",
                    "litellm_params": {
                        "model": f"cerebras/{cerebras_model}",
                        "api_key": cerebras_key,
                        "timeout": 25.0,
                    },
                }
            )
            text_chain.append("cerebras-tier")

        if gemini_key:
            model_list.append(
                {
                    "model_name": "gemini-tier",
                    "litellm_params": {
                        "model": f"gemini/{gemini_model}",
                        "api_key": gemini_key,
                        "timeout": 30.0,
                    },
                }
            )
            text_chain.append("gemini-tier")
            vision_chain.append("gemini-tier")

        if or_key:
            model_list.append(
                {
                    "model_name": "openrouter-tier",
                    "litellm_params": {
                        "model": f"openrouter/{or_model}",
                        "api_key": or_key,
                        "timeout": 35.0,
                    },
                }
            )
            text_chain.append("openrouter-tier")
            vision_chain.append("openrouter-tier")

        if openai_key:
            model_list.append(
                {
                    "model_name": "openai-tier",
                    "litellm_params": {
                        "model": f"openai/{openai_model}",
                        "api_key": openai_key,
                        "timeout": 30.0,
                    },
                }
            )
            text_chain.append("openai-tier")
            vision_chain.append("openai-tier")

        if local_url:
            base = normalize_openai_base_url(local_url) + "/v1"
            model_list.append(
                {
                    "model_name": "local-mx330",
                    "litellm_params": {
                        "model": f"openai/{local_model}",
                        "api_base": base,
                        "api_key": local_key,
                        "timeout": 45.0,
                    },
                }
            )
            text_chain.append("local-mx330")
            vision_chain.append("local-mx330")

        fallbacks: list[dict[str, list[str]]] = []
        if len(text_chain) > 1:
            fallbacks.append({text_chain[0]: text_chain[1:]})
        if len(vision_chain) > 1 and vision_chain[0] != text_chain[0]:
            fallbacks.append({vision_chain[0]: vision_chain[1:]})

        self._text_chain = text_chain
        self._vision_chain = vision_chain or text_chain
        self._signature = sig
        self._router = litellm.Router(
            model_list=model_list,
            fallbacks=fallbacks,
            num_retries=1,
            allowed_fails=1,
            cooldown_time=30,
            set_verbose=False,
        )
        return self._router

    def configured_groups(self) -> list[str]:
        """Return ordered primary -> fallback deployment group names."""
        self._ensure_router()
        return list(self._text_chain)

    def _target_group(self, *, multimodal: bool) -> str:
        self._ensure_router()
        chain = self._vision_chain if multimodal else self._text_chain
        if not chain:
            raise RuntimeError("LiteLLM Router has no configured cloud or local providers.")
        return chain[0]

    def generate(
        self,
        messages: Sequence[Message],
        *,
        temperature: float = 0.25,
        max_tokens: int = 1024,
        tools: Any = None,
        tool_choice: Any = None,
        multimodal: bool = False,
    ) -> dict[str, Any]:
        router = self._ensure_router()
        group = self._target_group(multimodal=multimodal)
        kw: dict[str, Any] = {
            "model": group,
            "messages": _messages_to_openai(messages),
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if tools:
            kw["tools"] = tools
            kw["tool_choice"] = tool_choice or "auto"

        t0 = time.monotonic()
        resp = router.completion(**kw)
        elapsed = time.monotonic() - t0
        msg = resp.choices[0].message
        content = _strip_think(str(getattr(msg, "content", None) or ""))
        tool_calls: list[dict[str, Any]] = []
        for tc in getattr(msg, "tool_calls", None) or []:
            fn = getattr(tc, "function", None)
            if fn is None:
                continue
            tool_calls.append(
                {
                    "id": str(getattr(tc, "id", "") or f"tc_{len(tool_calls)}"),
                    "name": str(getattr(fn, "name", "") or ""),
                    "arguments": str(getattr(fn, "arguments", "{}") or "{}"),
                }
            )
        out: dict[str, Any] = {
            "content": content,
            "provider": "litellm",
            "model": str(getattr(resp, "model", group) or group),
            "ttft": elapsed,
        }
        if tool_calls:
            out["tool_calls"] = tool_calls
        return out

    async def stream_full(
        self,
        messages: Sequence[Message],
        *,
        temperature: float = 0.25,
        max_tokens: int = 1024,
        tools: Any = None,
        tool_choice: Any = None,
        multimodal: bool = False,
    ) -> AsyncIterator[StreamChunk]:
        router = self._ensure_router()
        group = self._target_group(multimodal=multimodal)
        kw: dict[str, Any] = {
            "model": group,
            "messages": _messages_to_openai(messages),
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }
        if tools:
            kw["tools"] = tools
            kw["tool_choice"] = tool_choice or "auto"
        resp = await router.acompletion(**kw)
        in_think = False
        buf = ""
        any_emitted = False
        async for chunk in resp:
            choices = getattr(chunk, "choices", None) or []
            if not choices:
                continue
            delta = getattr(choices[0], "delta", None)
            piece = str(getattr(delta, "content", None) or "") if delta else ""
            if not piece:
                continue
            buf += piece
            if "<think>" in buf:
                in_think = True
            if in_think:
                if "</think>" in buf:
                    after = _strip_think(buf)
                    buf = ""
                    in_think = False
                    if after:
                        any_emitted = True
                        yield StreamChunk(content=after)
                continue
            any_emitted = True
            yield StreamChunk(content=piece)
            buf = ""
        if any_emitted:
            yield StreamChunk(finish_reason="stop")
