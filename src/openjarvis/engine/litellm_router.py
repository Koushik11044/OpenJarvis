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
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
_THINK_TAG_RE = re.compile(r"<think>.*?(?:</think>|$)", re.S | re.I)


_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"


def _strip_think(text: str) -> str:
    cleaned = _THINK_TAG_RE.sub("", text or "")
    return re.sub(r"</think>", "", cleaned, flags=re.I).strip()


def _detect_image_mime(raw: bytes, fallback: str = "image/png") -> str:
    if raw.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if raw.startswith(b"RIFF") and raw[8:12] == b"WEBP":
        return "image/webp"
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    return fallback or "image/png"


def _trailing_tag_prefix_len(buf: str, tag: str) -> int:
    low = buf.lower()
    max_k = min(len(low), len(tag) - 1)
    for k in range(max_k, 0, -1):
        if tag.startswith(low[-k:]):
            return k
    return 0


class _ThinkStreamFilter:
    """Stateful tag-boundary `<think>...</think>` stripper safe across arbitrary token splits."""

    def __init__(self) -> None:
        self.buf = ""
        self.in_think = False

    def feed(self, piece: str) -> str:
        if not piece:
            return ""
        self.buf += piece
        out_parts: list[str] = []
        while self.buf:
            low = self.buf.lower()
            if self.in_think:
                end_idx = low.find(_THINK_CLOSE)
                if end_idx != -1:
                    self.buf = self.buf[end_idx + len(_THINK_CLOSE) :]
                    self.in_think = False
                    continue
                keep = _trailing_tag_prefix_len(self.buf, _THINK_CLOSE)
                self.buf = self.buf[-keep:] if keep else ""
                break
            start_idx = low.find(_THINK_OPEN)
            if start_idx != -1:
                if start_idx > 0:
                    out_parts.append(self.buf[:start_idx])
                self.buf = self.buf[start_idx + len(_THINK_OPEN) :]
                self.in_think = True
                continue
            keep = _trailing_tag_prefix_len(self.buf, _THINK_OPEN)
            if keep:
                emit = self.buf[:-keep]
                self.buf = self.buf[-keep:]
                if emit:
                    out_parts.append(emit)
                break
            out_parts.append(self.buf)
            self.buf = ""
        return "".join(out_parts)

    def flush(self) -> str:
        if self.in_think:
            self.buf = ""
            return ""
        rem = self.buf
        self.buf = ""
        return rem


def _probe_port_fast(host: str, port: int, timeout: float = 0.25) -> bool:
    import socket

    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _format_image_url(img: str) -> dict[str, Any]:
    url = img if img.startswith("data:") else f"data:image/png;base64,{img}"
    return {"type": "image_url", "image_url": {"url": url}}


def _messages_to_openai(messages: Sequence[Message]) -> list[dict[str, Any]]:
    """Convert OpenJarvis `Message` objects into OpenAI-compatible dicts for LiteLLM."""
    out: list[dict[str, Any]] = []
    for m in messages:
        role = m.role.value if hasattr(m.role, "value") else str(m.role)
        raw_imgs: list[str] = list(getattr(m, "images", None) or [])
        meta = getattr(m, "metadata", None) or {}
        if not raw_imgs and isinstance(meta.get("image_bytes"), (bytes, bytearray)):
            import base64

            raw_bytes = bytes(meta["image_bytes"])
            mime = _detect_image_mime(
                raw_bytes, str(meta.get("image_mime") or "image/png")
            )
            b64 = base64.b64encode(raw_bytes).decode("ascii")
            raw_imgs.append(f"data:{mime};base64,{b64}")

        if raw_imgs and role == "user":
            content: Any = [{"type": "text", "text": m.text}]
            content.extend(_format_image_url(img) for img in raw_imgs)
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
        if raw_imgs and role == "tool":
            # Providers reject image_url inside role='tool'; attach a follow-up user vision frame so tools aren't blind.
            vis_content: list[dict[str, Any]] = [
                {
                    "type": "text",
                    "text": f"[Visual screenshot captured by `{m.name or 'tool'}`]",
                }
            ]
            vis_content.extend(_format_image_url(img) for img in raw_imgs)
            out.append({"role": "user", "content": vis_content})
    return out


class LiteLLMRouterBridge:
    """Rate-limit-aware multi-provider Router wrapping `litellm.Router`."""

    def __init__(self) -> None:
        self._router: Any = None
        self._text_chain: list[str] = []
        self._vision_chain: list[str] = []
        self._signature: tuple[str, ...] = ()
        self._group_cooldown_until: dict[str, float] = {}
        self._free_live_cache: tuple[float, bool] | None = None
        self.last_model_used: str = ""
        self.last_latency_ms: float = 0.0

    def clear_cooldowns(self) -> None:
        """Clear all per-group 429 cooldown timers."""
        self._group_cooldown_until.clear()
        self._free_live_cache = None

    def _env_signature(self) -> tuple[str, ...]:
        keys = (
            "LLM_PROVIDER",
            "GROQ_API_KEY",
            "GROQ_MODEL",
            "CEREBRAS_API_KEY",
            "CEREBRAS_MODEL",
            "GEMINI_API_KEY",
            "GEMINI_MODEL",
            "OPENROUTER_API_KEY",
            "OPENROUTER_MODEL",
            "NVIDIA_API_KEY",
            "NVIDIA_MODEL",
            "FREE_LLM_BASE_URL",
            "OPENAI_API_KEY",
            "OPENAI_MODEL",
            "LOCAL_LLM_BASE_URL",
            "LOCAL_LLM_MODEL",
            "LOCAL_LLM_API_KEY",
        )
        return tuple(os.environ.get(k, "").strip() for k in keys)

    def _ensure_router(self) -> Any:
        env_sig = self._env_signature()
        free_url = os.environ.get("FREE_LLM_BASE_URL", "").strip()
        if free_url:
            free_live = True
        else:
            now = time.monotonic()
            cached_live = self._free_live_cache
            if (
                cached_live is not None
                and now < cached_live[0]
                and self._router is not None
                and len(self._signature) == len(env_sig) + 1
                and self._signature[:-1] == env_sig
            ):
                free_live = cached_live[1]
            else:
                free_live = _probe_port_fast("127.0.0.1", 4000)
                self._free_live_cache = (now + 15.0, free_live)
        sig = (*env_sig, "1" if free_live else "0")
        if self._router is not None and sig == self._signature:
            return self._router

        os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
        import litellm

        litellm.telemetry = False
        litellm.suppress_debug_info = True
        litellm.drop_params = True
        logging.getLogger("LiteLLM").setLevel(logging.WARNING)
        logging.getLogger("LiteLLM Router").setLevel(logging.WARNING)

        pref = os.environ.get("LLM_PROVIDER", "litellm").strip().lower()
        groq_key = os.environ.get("GROQ_API_KEY", "").strip()
        groq_model = (
            os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b").strip()
            or "openai/gpt-oss-120b"
        )
        cerebras_key = os.environ.get("CEREBRAS_API_KEY", "").strip()
        cerebras_model = (
            os.environ.get("CEREBRAS_MODEL", "gpt-oss-120b").strip() or "gpt-oss-120b"
        )
        if cerebras_model == "llama-3.3-70b":
            cerebras_model = "gpt-oss-120b"
        gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
        gemini_model = (
            os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
            or "gemini-3.5-flash-lite"
        )
        or_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
        or_model = (
            os.environ.get(
                "OPENROUTER_MODEL", "meta-llama/llama-3.3-70b-instruct:free"
            ).strip()
            or "meta-llama/llama-3.3-70b-instruct:free"
        )
        nvidia_key = os.environ.get("NVIDIA_API_KEY", "").strip()
        nvidia_model = (
            os.environ.get(
                "NVIDIA_MODEL", "nvidia/nemotron-3.5-super-vl-120b-a12b"
            ).strip()
            or "nvidia/nemotron-3.5-super-vl-120b-a12b"
        )
        openai_key = os.environ.get("OPENAI_API_KEY", "").strip()
        openai_model = (
            os.environ.get("OPENAI_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini"
        )
        local_url = os.environ.get("LOCAL_LLM_BASE_URL", "").strip()
        local_model = (
            os.environ.get("LOCAL_LLM_MODEL", "Qwen3-1.7B-Q4_K_M").strip()
            or "Qwen3-1.7B-Q4_K_M"
        )
        local_key = os.environ.get("LOCAL_LLM_API_KEY", "").strip() or "local"

        model_list: list[dict[str, Any]] = []
        text_chain: list[str] = []
        vision_chain: list[str] = []

        def _append_free_llm() -> None:
            base = (
                normalize_openai_base_url(free_url or "http://127.0.0.1:4000") + "/v1"
            )
            model_list.append(
                {
                    "model_name": "free-llm-router",
                    "litellm_params": {
                        "model": "openai/auto",
                        "api_base": base,
                        "api_key": "free-llm",
                        "timeout": 25.0,
                    },
                }
            )
            text_chain.append("free-llm-router")

        def _append_openai() -> None:
            model_list.append(
                {
                    "model_name": "openai-tier",
                    "litellm_params": {
                        "model": f"openai/{openai_model}",
                        "api_key": openai_key,
                        "timeout": 25.0,
                    },
                }
            )
            text_chain.append("openai-tier")
            vision_chain.append("openai-tier")

        if pref == "openai" and openai_key:
            _append_openai()

        if pref == "free_llm" and (free_url or free_live):
            _append_free_llm()

        if groq_key:
            backup_groq = (
                "openai/gpt-oss-20b"
                if groq_model == "openai/gpt-oss-120b"
                else "openai/gpt-oss-120b"
            )
            for group_name, model_id in (
                ("groq-primary", groq_model),
                ("groq-backup", backup_groq),
            ):
                groq_params: dict[str, Any] = {
                    "model": f"groq/{model_id}",
                    "api_key": groq_key,
                    "timeout": 20.0,
                }
                if "gpt-oss" in model_id.lower():
                    groq_params["reasoning_effort"] = "low"
                model_list.append(
                    {"model_name": group_name, "litellm_params": groq_params}
                )
                text_chain.append(group_name)

        if cerebras_key:
            model_list.append(
                {
                    "model_name": "cerebras-tier",
                    "litellm_params": {
                        "model": f"cerebras/{cerebras_model}",
                        "api_key": cerebras_key,
                        "timeout": 20.0,
                    },
                }
            )
            text_chain.append("cerebras-tier")

        if nvidia_key:
            nv_params: dict[str, Any] = {
                "model": f"nvidia_nim/{nvidia_model}",
                "api_key": nvidia_key,
                "timeout": 25.0,
            }
            if "nemotron" in nvidia_model.lower():
                nv_params["extra_body"] = {
                    "chat_template_kwargs": {"enable_thinking": False}
                }
            model_list.append(
                {
                    "model_name": "nvidia-nim-tier",
                    "litellm_params": nv_params,
                }
            )
            text_chain.append("nvidia-nim-tier")
            if any(v in nvidia_model.lower() for v in ("vl", "vision")):
                vision_chain.append("nvidia-nim-tier")

        if gemini_key:
            model_list.append(
                {
                    "model_name": "gemini-tier",
                    "litellm_params": {
                        "model": f"gemini/{gemini_model}",
                        "api_key": gemini_key,
                        "timeout": 25.0,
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
                        "timeout": 25.0,
                    },
                }
            )
            text_chain.append("openrouter-tier")
            if any(
                v in or_model.lower()
                for v in (
                    "vl",
                    "vision",
                    "gemini",
                    "gpt-4o",
                    "claude-3",
                    "claude-sonnet",
                )
            ):
                vision_chain.append("openrouter-tier")

        if pref != "free_llm" and (free_url or free_live):
            _append_free_llm()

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
            if any(v in local_model.lower() for v in ("vl", "vision", "llava")):
                vision_chain.append("local-mx330")

        if openai_key and pref != "openai":
            _append_openai()

        self._group_cooldown_until.clear()
        self._text_chain = text_chain
        self._vision_chain = vision_chain or text_chain
        self._signature = sig
        self._router = litellm.Router(
            model_list=model_list,
            num_retries=0,
            allowed_fails=1,
            cooldown_time=30,
            set_verbose=False,
        )
        return self._router

    def configured_groups(self) -> list[str]:
        """Return ordered primary -> fallback deployment group names."""
        self._ensure_router()
        return list(self._text_chain)

    def _candidate_groups(self, *, multimodal: bool) -> list[str]:
        self._ensure_router()
        chain = self._vision_chain if multimodal else self._text_chain
        if not chain:
            raise RuntimeError(
                "LiteLLM Router has no configured cloud or local providers."
            )
        ordered = list(dict.fromkeys(chain))
        cooldowns = getattr(self, "_group_cooldown_until", None)
        if not cooldowns:
            return ordered
        now = time.monotonic()
        active: list[str] = []
        for g in ordered:
            until = cooldowns.get(g)
            if until is None or until <= now:
                if until is not None:
                    cooldowns.pop(g, None)
                active.append(g)
        return active or ordered

    @staticmethod
    def _is_rate_limit_error(exc: Exception) -> bool:
        if getattr(exc, "status_code", None) == 429:
            return True
        if type(exc).__name__ == "RateLimitError":
            return True
        msg = str(exc).lower()
        return any(
            marker in msg
            for marker in (
                "429",
                "rate limit",
                "rate_limit",
                "ratelimit",
                "too many requests",
                "quota",
                "resource_exhausted",
            )
        )

    def _record_group_failure(self, group: str, exc: Exception) -> None:
        if not group.startswith("local") and self._is_rate_limit_error(exc):
            self._group_cooldown_until[group] = time.monotonic() + 45.0
            logger.warning(
                "LiteLLM group '%s' hit 429/quota (%s); cooling down 45s", group, exc
            )
        else:
            logger.warning("LiteLLM group '%s' failed (%s); failing over", group, exc)

    @staticmethod
    def _is_tool_parse_error(exc: Exception) -> bool:
        if isinstance(exc, ValueError):
            return True
        msg = str(exc).lower()
        return any(
            marker in msg
            for marker in (
                "tool_use_failed",
                "invalid literal for int",
                "failed_generation",
                "tool_calls",
                "function calling",
            )
        )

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
        groups = self._candidate_groups(multimodal=multimodal)
        formatted_messages = _messages_to_openai(messages)

        attempts: list[tuple[str, bool]] = [(g, bool(tools)) for g in groups]
        last_exc: Exception | None = None
        saw_tool_err = False
        t_start = time.monotonic()

        def _invoke(group: str, use_tools: bool) -> dict[str, Any]:
            kw: dict[str, Any] = {
                "model": group,
                "messages": formatted_messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            if use_tools and tools:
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
            resolved_model = str(getattr(resp, "model", None) or group)
            self._group_cooldown_until.pop(group, None)
            self.last_model_used = resolved_model
            self.last_latency_ms = round((time.monotonic() - t_start) * 1000.0, 1)
            out: dict[str, Any] = {
                "content": content,
                "provider": "litellm",
                "model": resolved_model,
                "ttft": elapsed,
                "latency_ms": self.last_latency_ms,
            }
            if tool_calls:
                out["tool_calls"] = tool_calls
            return out

        for group, use_tools in attempts:
            try:
                return _invoke(group, use_tools)
            except Exception as exc:
                last_exc = exc
                if self._is_tool_parse_error(exc):
                    saw_tool_err = True
                self._record_group_failure(group, exc)

        if tools and saw_tool_err and groups:
            now = time.monotonic()
            retry_group = next(
                (g for g in groups if self._group_cooldown_until.get(g, 0.0) <= now),
                groups[0],
            )
            try:
                return _invoke(retry_group, False)
            except Exception as exc:
                last_exc = exc

        assert last_exc is not None
        raise last_exc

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
        groups = self._candidate_groups(multimodal=multimodal)
        formatted_messages = _messages_to_openai(messages)
        attempts: list[tuple[str, bool]] = [(g, bool(tools)) for g in groups]
        if tools:
            attempts.append((groups[0], False))

        last_exc: Exception | None = None
        saw_tool_err = False
        t_start = time.monotonic()

        for idx_attempt, (group, use_tools) in enumerate(attempts):
            if idx_attempt == len(groups):
                if not saw_tool_err:
                    break
                now = time.monotonic()
                group = next(
                    (
                        g
                        for g in groups
                        if self._group_cooldown_until.get(g, 0.0) <= now
                    ),
                    groups[0],
                )
            kw: dict[str, Any] = {
                "model": group,
                "messages": formatted_messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "stream": True,
            }
            if use_tools and tools:
                kw["tools"] = tools
                kw["tool_choice"] = tool_choice or "auto"

            any_emitted = False
            completed = False
            try:
                resp = await router.acompletion(**kw)
                think_filter = _ThinkStreamFilter()
                tc_acc: dict[int, dict[str, str]] = {}
                resolved_model = group
                try:
                    async for chunk in resp:
                        ch_model = getattr(chunk, "model", None)
                        if ch_model:
                            resolved_model = str(ch_model)
                            self.last_model_used = resolved_model
                        choices = getattr(chunk, "choices", None) or []
                        if not choices:
                            continue
                        delta = getattr(choices[0], "delta", None)
                        if delta is None:
                            continue
                        for tc_delta in getattr(delta, "tool_calls", None) or []:
                            idx = int(getattr(tc_delta, "index", 0) or 0)
                            entry = tc_acc.setdefault(
                                idx, {"id": "", "name": "", "arguments": ""}
                            )
                            tc_id = getattr(tc_delta, "id", None)
                            if tc_id:
                                entry["id"] = str(tc_id)
                            fn = getattr(tc_delta, "function", None)
                            if fn is not None:
                                fn_name = getattr(fn, "name", None)
                                fn_args = getattr(fn, "arguments", None)
                                if fn_name:
                                    entry["name"] += str(fn_name)
                                if fn_args:
                                    entry["arguments"] += str(fn_args)

                        piece = str(getattr(delta, "content", None) or "")
                        if piece:
                            clean = think_filter.feed(piece)
                            if clean:
                                any_emitted = True
                                yield StreamChunk(content=clean)

                    rem = think_filter.flush()
                    if rem:
                        any_emitted = True
                        yield StreamChunk(content=rem)
                    completed = True
                    self._group_cooldown_until.pop(group, None)
                finally:
                    if any_emitted or completed:
                        self.last_model_used = resolved_model
                        self.last_latency_ms = round(
                            (time.monotonic() - t_start) * 1000.0, 1
                        )

                collected_tcs = [
                    {
                        "id": entry["id"] or f"tc_{idx}",
                        "name": entry["name"],
                        "arguments": entry["arguments"] or "{}",
                    }
                    for idx, entry in sorted(tc_acc.items())
                    if entry["name"]
                ]
                if collected_tcs:
                    any_emitted = True
                    yield StreamChunk(
                        tool_calls=collected_tcs, finish_reason="tool_calls"
                    )
                elif any_emitted:
                    yield StreamChunk(finish_reason="stop")
                return
            except Exception as exc:
                if any_emitted:
                    self.last_latency_ms = round(
                        (time.monotonic() - t_start) * 1000.0, 1
                    )
                    raise
                last_exc = exc
                if self._is_tool_parse_error(exc):
                    saw_tool_err = True
                self._record_group_failure(group, exc)

        if last_exc is not None:
            raise last_exc
