"""Dual-Gear Inference Engine: Fast Groq (<350ms) <-> Gemini Vision <-> Local Ollama failover."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import re
import time
from collections.abc import AsyncIterator, Sequence
from dataclasses import is_dataclass
from dataclasses import replace as _dc_replace
from typing import Any, Dict, List

import httpx

from openjarvis.core.registry import EngineRegistry
from openjarvis.core.types import Message, Role
from openjarvis.engine._base import EngineConnectionError, InferenceEngine
from openjarvis.engine._stubs import StreamChunk
from openjarvis.engine.cloud import CloudEngine
from openjarvis.engine.groq import GroqEngine
from openjarvis.engine.litellm_router import (
    TokenBudgetTracker,
    _detect_image_mime,
    _extract_usage_tokens,
    _is_local_loading_error,
    _probe_url_cached,
    _prompt_char_count,
    _ThinkStreamFilter,
    _wait_local_llama_ready_async,
    _wait_local_llama_ready_sync,
)
from openjarvis.engine.litellm_router import (
    _strip_think as _strip_think_tags,
)
from openjarvis.engine.ollama import OllamaEngine
from openjarvis.engine.openai_compat_engines import (
    OpenAICompatEngine,
    normalize_openai_base_url,
)

logger = logging.getLogger(__name__)

_GEMINI_CANDIDATES = (
    "gemini-3.5-flash-lite",
    "gemini-2.5-flash-lite",
    "gemini-flash-latest",
    "gemini-3-flash-preview",
)


def _estimate_ollama_num_ctx(
    messages: Sequence[Message],
    tools: Any = None,
    override: Any = None,
) -> int:
    """Compute Ollama ``num_ctx`` including serialized tool schemas to avoid silent truncation."""
    if override is not None:
        return int(override)
    env_val = os.environ.get("JARVIS_NUM_CTX", "").strip()
    if env_val:
        try:
            return int(env_val)
        except ValueError:
            pass
    msg_chars = sum(
        len(m.text) + (120 if getattr(m, "tool_calls", None) else 0) for m in messages
    )
    tool_chars = 0
    if tools:
        try:
            tool_chars = len(json.dumps(tools, ensure_ascii=False, default=str))
        except Exception:
            tool_chars = len(str(tools))
    total_chars = msg_chars + tool_chars
    has_images = any(
        getattr(m, "images", None) or (m.metadata and m.metadata.get("image_bytes"))
        for m in messages
    )
    if has_images or total_chars > 20000:
        return 16384
    if total_chars > 7500:
        return 8192
    return 4096


def _needs_multimodal(messages: Sequence[Message]) -> bool:
    for m in messages:
        if getattr(m, "images", None):
            return True
        if m.metadata and m.metadata.get("image_bytes"):
            return True
    return False


def _decode_image_b64(raw_b64: str) -> bytes:
    if raw_b64.startswith("data:") and "," in raw_b64:
        raw_b64 = raw_b64.split(",", 1)[1]
    return base64.b64decode(raw_b64)


def _compact_local_tools(tools: Any) -> Any:
    """Trim verbose tool/parameter descriptions to cut local KV & prefill bloat while preserving schemas."""
    if not isinstance(tools, list) or not tools:
        return tools
    compacted: list[Any] = []
    for item in tools:
        if not isinstance(item, dict):
            compacted.append(item)
            continue
        item_copy = dict(item)
        fn = item_copy.get("function")
        if isinstance(fn, dict):
            fn_copy = dict(fn)
            desc = fn_copy.get("description")
            if isinstance(desc, str) and len(desc) > 160:
                fn_copy["description"] = desc[:157].rstrip() + "..."
            params = fn_copy.get("parameters")
            if isinstance(params, dict) and isinstance(params.get("properties"), dict):
                params_copy = dict(params)
                props_copy: dict[str, Any] = {}
                for k, prop in params["properties"].items():
                    if isinstance(prop, dict):
                        p_copy = dict(prop)
                        pdesc = p_copy.get("description")
                        if isinstance(pdesc, str) and len(pdesc) > 80:
                            p_copy["description"] = pdesc[:77].rstrip() + "..."
                        props_copy[k] = p_copy
                    else:
                        props_copy[k] = prop
                params_copy["properties"] = props_copy
                fn_copy["parameters"] = params_copy
            item_copy["function"] = fn_copy
        compacted.append(item_copy)
    return compacted


def _msg_role(msg: Any) -> str:
    raw = msg.get("role") if isinstance(msg, dict) else getattr(msg, "role", "")
    return str(getattr(raw, "value", raw) or "").lower()


def _msg_content(msg: Any) -> str:
    if isinstance(msg, dict):
        return str(msg.get("content") or "")
    return str(getattr(msg, "content", None) or "")


def _with_msg_content(msg: Any, text: str) -> Any:
    if isinstance(msg, dict):
        return {**msg, "content": text}
    if is_dataclass(msg):
        return _dc_replace(msg, content=text)
    return msg


def _msg_chars(msg: Any) -> int:
    tcalls = (
        msg.get("tool_calls")
        if isinstance(msg, dict)
        else getattr(msg, "tool_calls", None)
    )
    tc_len = 0
    if tcalls:
        for tc in tcalls:
            tc_len += len(str(tc)) + 40
    return len(_msg_content(msg)) + tc_len + 24


_CTX_OVERFLOW_RE = re.compile(
    r"(?:available\s+context\s+size|n_ctx)[^0-9]{0,12}(\d+)", re.IGNORECASE
)


def _parse_local_ctx_overflow(exc: Exception) -> int | None:
    """Extract server context limit from llama.cpp/local HTTP 400 overflow errors."""
    m = _CTX_OVERFLOW_RE.search(str(exc))
    if not m:
        return None
    try:
        server_ctx = int(m.group(1))
    except ValueError:
        return None
    if server_ctx < 512:
        return None
    return max(1024, server_ctx - 256)


def _fit_messages_for_local(
    messages: Sequence[Message] | Sequence[dict[str, Any]],
    *,
    tools: Any = None,
    max_tokens: int | None = None,
    ctx_override: int | None = None,
) -> list[Any]:
    """Fit messages cleanly within `LOCAL_LLM_CTX_SIZE` without orphaning tool messages."""
    if ctx_override is not None:
        n_ctx = max(1024, int(ctx_override))
    else:
        raw_ctx = os.environ.get("LOCAL_LLM_CTX_SIZE", "8192").strip() or "8192"
        try:
            n_ctx = max(2048, int(raw_ctx))
        except ValueError:
            n_ctx = 8192
    reserve = max(512, min(1536, int(max_tokens or 1024))) + 400
    tool_tokens = 0
    if tools:
        try:
            tool_tokens = len(json.dumps(tools, ensure_ascii=False, default=str)) // 3
        except Exception:
            tool_tokens = len(str(tools)) // 3
    min_chars = 900 if ctx_override is not None else 2400
    char_budget = max(min_chars, (n_ctx - reserve - tool_tokens) * 3)

    msgs = list(messages)
    if sum(_msg_chars(m) for m in msgs) <= char_budget:
        return msgs

    # Pass 1: compact verbose tool outputs (keep latest tool result larger than older ones)
    tool_indices = [i for i, m in enumerate(msgs) if _msg_role(m) == Role.TOOL.value]
    last_tool_idx = tool_indices[-1] if tool_indices else -1
    suffix = "...[truncated for local ctx]"
    latest_cap = max(800, min(3000, char_budget // 2))
    for i in tool_indices:
        cap = latest_cap if i == last_tool_idx else 500
        txt = _msg_content(msgs[i])
        if len(txt) > cap:
            keep = max(100, cap - len(suffix))
            msgs[i] = _with_msg_content(msgs[i], txt[:keep] + suffix)

    if sum(_msg_chars(m) for m in msgs) <= char_budget:
        return msgs

    # Pass 2: preserve system message (capped) + trailing turns inside budget
    has_sys = bool(msgs and _msg_role(msgs[0]) == Role.SYSTEM.value)
    head: list[Any] = []
    used = 0
    if has_sys:
        sys_msg = msgs[0]
        sys_txt = _msg_content(sys_msg)
        sys_cap = max(800, char_budget // 2)
        if len(sys_txt) > sys_cap:
            sys_msg = _with_msg_content(
                sys_msg, sys_txt[: sys_cap - len(suffix)] + suffix
            )
        head = [sys_msg]
        used = _msg_chars(sys_msg)

    body = msgs[1:] if has_sys else msgs
    if not body:
        return head

    start_idx = len(body)
    for i in range(len(body) - 1, -1, -1):
        c = _msg_chars(body[i])
        if used + c > char_budget and start_idx < len(body):
            break
        used += c
        start_idx = i

    # Ensure tool message isn't separated from its preceding assistant tool_calls message
    while start_idx > 0 and _msg_role(body[start_idx]) == Role.TOOL.value:
        start_idx -= 1

    # If still over budget after keeping at least final turn, trim oversized non-system messages
    tail = body[start_idx:]
    total_tail = sum(_msg_chars(m) for m in tail)
    head_used = _msg_chars(head[0]) if head else 0
    avail_tail = max(800, char_budget - head_used)
    if total_tail > avail_tail and tail:
        per_cap = max(400, avail_tail // len(tail))
        trimmed_tail: list[Any] = []
        for m in tail:
            txt = _msg_content(m)
            if len(txt) > per_cap:
                trimmed_tail.append(
                    _with_msg_content(m, txt[: per_cap - len(suffix)] + suffix)
                )
            else:
                trimmed_tail.append(m)
        tail = trimmed_tail

    return head + tail


def _prepare_local_ctx_retry(
    messages: Sequence[Message],
    local_kw: dict[str, Any],
    max_tokens: int,
    retry_ctx: int,
) -> tuple[list[Any], int]:
    """Drop oversized tools if needed and re-fit messages to ``retry_ctx``."""
    if local_kw.get("tools"):
        tool_est = (
            len(json.dumps(local_kw["tools"], ensure_ascii=False, default=str)) // 3
        )
        if retry_ctx - tool_est < 1600:
            local_kw.pop("tools", None)
    fitted = _fit_messages_for_local(
        messages,
        tools=local_kw.get("tools"),
        max_tokens=max_tokens,
        ctx_override=retry_ctx,
    )
    return fitted, min(max_tokens, max(256, retry_ctx // 4))


@EngineRegistry.register("dual_gear")
class DualGearEngine(InferenceEngine):
    """Unified Dual-Gear Router preserving Groq speed, Gemini native vision, and Ollama offline failover."""

    engine_id = "dual_gear"
    is_cloud = True

    def __init__(self) -> None:
        self._gemini_key = ""
        self._groq_key = ""
        self._openai_key = ""
        self._openrouter_key = ""
        self._groq: GroqEngine | None = None
        self._cloud = CloudEngine()
        self._ollama_host = os.environ.get(
            "OLLAMA_HOST", os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
        )
        self._ollama = OllamaEngine(host=self._ollama_host)
        self._local: OpenAICompatEngine | None = None
        self._openrouter: OpenAICompatEngine | None = None
        self._local_model_cache: tuple[float, str] | None = None
        self._ollama_status_cache: tuple[float, Dict[str, Any]] | None = None
        self._google_client: Any = None
        self._thought_sigs: Dict[str, bytes] = {}
        self._native_gemini_calls: set[str] = set()
        self._dead_gemini_models: set[str] = set()
        self._litellm_bridge: Any = None
        self._token_tracker = TokenBudgetTracker()
        self._local_probe_cache: dict[str, tuple[float, bool]] = {}
        self.last_model_used: str = ""
        self.last_latency_ms: float = 0.0
        self.reload_from_env()

    def reload_from_env(self) -> None:
        """Refresh API keys, endpoints, and cached probes from environment variables."""
        if self._groq is not None:
            self._groq.close()
        if self._local is not None:
            self._local.close()
        if self._openrouter is not None:
            self._openrouter.close()

        if self._cloud is not None and hasattr(self._cloud, "close"):
            try:
                self._cloud.close()
            except Exception:
                pass

        self._gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
        self._groq_key = os.environ.get("GROQ_API_KEY", "").strip()
        self._openai_key = os.environ.get("OPENAI_API_KEY", "").strip()
        self._openrouter_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
        self._groq = GroqEngine(api_key=self._groq_key) if self._groq_key else None
        self._cloud = CloudEngine()
        ollama_host = os.environ.get(
            "OLLAMA_HOST", os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
        )
        if ollama_host != getattr(self, "_ollama_host", None):
            self._ollama.close()
            self._ollama = OllamaEngine(host=ollama_host)
            self._ollama_host = ollama_host
        local_url = os.environ.get("LOCAL_LLM_BASE_URL", "").strip()
        self._local = (
            OpenAICompatEngine(
                host=normalize_openai_base_url(local_url),
                api_key=os.environ.get("LOCAL_LLM_API_KEY", "local").strip() or "local",
                timeout=300.0,
            )
            if local_url
            else None
        )
        self._openrouter = (
            OpenAICompatEngine(
                host=normalize_openai_base_url("https://openrouter.ai/api/v1"),
                api_key=self._openrouter_key,
                timeout=25.0,
            )
            if self._openrouter_key
            else None
        )
        self._local_model_cache = None
        self._ollama_status_cache = None
        self._google_client = None
        self._thought_sigs.clear()
        self._native_gemini_calls.clear()
        self._dead_gemini_models.clear()
        self._local_probe_cache.clear()
        self._litellm_bridge = None

    def _get_litellm_bridge(self) -> Any:
        if self._litellm_bridge is None:
            from openjarvis.engine.litellm_router import LiteLLMRouterBridge

            self._litellm_bridge = LiteLLMRouterBridge(tracker=self._token_tracker)
        return self._litellm_bridge

    def record_local_tokens_saved(self, tokens: int, source: str = "reflex") -> None:
        """Record tokens saved by local inference, instant reflexes, or prompt diet."""
        self._token_tracker.record_local_tokens_saved(tokens, source=source)

    def get_token_stats(self) -> Dict[str, Any]:
        """Return in-memory cloud token usage, local savings, request counts, and cooldowns."""
        cooldowns = (
            self._litellm_bridge.active_cooldowns()
            if self._litellm_bridge is not None
            else {}
        )
        return self._token_tracker.snapshot(cooldowns)

    def ollama_status(self, *, force: bool = False) -> Dict[str, Any]:
        """Return cached local Ollama reachability and installed model list."""
        now = time.monotonic()
        if not force and self._ollama_status_cache is not None:
            ts, cached = self._ollama_status_cache
            if (now - ts) < 30.0:
                return dict(cached)

        configured = (
            os.environ.get("OLLAMA_MODEL", "qwen2.5:3b").strip() or "qwen2.5:3b"
        )
        models: list[str] = []
        online = False
        try:
            models = self._ollama.list_models()
            online = bool(models) or self._ollama.health()
        except Exception:
            online = False

        active = configured
        if models and configured not in models:
            prefix = configured.split(":", 1)[0]
            matched = next((m for m in models if m.startswith(prefix)), None)
            active = matched or models[0]

        info = {"online": online, "models": models, "active_model": active}
        self._ollama_status_cache = (now, info)
        return dict(info)

    def _resolve_ollama_model(self) -> str:
        st = self.ollama_status()
        return str(
            st.get("active_model") or os.environ.get("OLLAMA_MODEL", "qwen2.5:3b")
        ).strip()

    def _get_google_client(self) -> Any:
        if self._google_client is None and self._gemini_key:
            from google import genai
            from google.genai import types

            self._google_client = genai.Client(
                api_key=self._gemini_key,
                http_options=types.HttpOptions(
                    timeout=18000,
                    retry_options=types.HttpRetryOptions(attempts=1),
                ),
            )
        return self._google_client

    def _resolve_local_model(self) -> str:
        explicit = os.environ.get("LOCAL_LLM_MODEL", "").strip()
        if explicit:
            return explicit
        now = time.monotonic()
        if self._local_model_cache is not None:
            expires_at, cached_id = self._local_model_cache
            if now < expires_at and cached_id:
                return cached_id
        models: list[str] = []
        if self._local is not None:
            try:
                resp = httpx.get(
                    f"{self._local._host}{self._local._api_prefix}/models",
                    headers=self._local._headers,
                    timeout=2.5,
                )
                resp.raise_for_status()
                data = resp.json().get("data") or []
                models = [
                    str(m.get("id") or "")
                    for m in data
                    if isinstance(m, dict) and m.get("id")
                ]
            except Exception:
                models = []
        if models:
            self._local_model_cache = (now + 30.0, models[0])
            return models[0]
        self._local_model_cache = (now + 5.0, "default")
        return "default"

    @staticmethod
    def _resolve_openrouter_model(requested_model: str) -> str:
        or_default = (
            os.environ.get(
                "OPENROUTER_MODEL", "meta-llama/llama-3.3-70b-instruct:free"
            ).strip()
            or "meta-llama/llama-3.3-70b-instruct:free"
        )
        req = (requested_model or "").strip()
        if req and "/" in req and (req.endswith(":free") or req == or_default):
            return req
        return or_default

    def _local_reachable_fast(self) -> bool:
        """Cached fast reachability probe for LOCAL_LLM_BASE_URL."""
        local_url = os.environ.get("LOCAL_LLM_BASE_URL", "").strip()
        if not local_url or self._local is None:
            return False
        cache = getattr(self, "_local_probe_cache", None)
        if cache is None:
            cache = {}
            self._local_probe_cache = cache
        return _probe_url_cached(local_url, cache, default_port=80)

    def _ollama_reachable_fast(self) -> bool:
        """Non-blocking cached check so offline Ollama never stalls failover."""
        now = time.monotonic()
        if self._ollama_status_cache is not None:
            ts, cached = self._ollama_status_cache
            if (now - ts) < 30.0:
                return bool(cached.get("online"))
        cache = getattr(self, "_local_probe_cache", None)
        if cache is None:
            cache = {}
            self._local_probe_cache = cache
        ok = _probe_url_cached(self._ollama_host, cache, default_port=11434)
        if not ok:
            self._ollama_status_cache = (
                now,
                {
                    "online": False,
                    "models": [],
                    "active_model": os.environ.get("OLLAMA_MODEL", "qwen2.5:3b"),
                },
            )
        return ok

    def _provider_order(
        self, *, multimodal: bool = False, prefer_local_simple: bool = False
    ) -> list[str]:
        pref = os.environ.get("LLM_PROVIDER", "groq").strip().lower()
        has_local = self._local is not None
        keys = {
            "groq": bool(self._groq_key),
            "gemini": bool(self._gemini_key),
            "openai": bool(self._openai_key),
            "openrouter": bool(self._openrouter_key),
        }
        order: list[str]
        if pref in ("litellm", "free_llm"):
            chain: list[str] = ["litellm"]
            free_direct = (
                ("gemini", "openrouter")
                if multimodal
                else ("gemini", "groq", "openrouter")
            )
            for fb in free_direct:
                if keys.get(fb):
                    chain.append(fb)
            if has_local:
                chain.append("local")
            if self._ollama_reachable_fast():
                chain.append("ollama")
            if keys["openai"]:
                chain.append("openai")
            order = chain
        elif pref == "local":
            order = ["local", "ollama"] if has_local else ["local"]
        elif pref == "ollama":
            order = (
                ["local", "ollama"]
                if has_local and os.environ.get("LOCAL_LLM_PREFER", "") == "1"
                else ["ollama"]
            )
        elif pref == "hybrid":
            if multimodal:
                order = [p for p in ("gemini", "openrouter") if keys.get(p)]
                if has_local:
                    order.append("local")
                order.append("ollama")
                if keys["openai"]:
                    order.append("openai")
            else:
                chain = ["local"] if has_local else []
                for p in ("groq", "gemini", "openrouter"):
                    if keys.get(p):
                        chain.append(p)
                chain.append("ollama")
                if keys["openai"]:
                    chain.append("openai")
                order = chain
        elif pref == "openrouter":
            chain = ["openrouter"]
            fb_order = ("gemini",) if multimodal else ("groq", "gemini")
            for fb in fb_order:
                if keys.get(fb):
                    chain.append(fb)
            if has_local:
                chain.append("local")
            chain.append("ollama")
            if keys["openai"]:
                chain.append("openai")
            order = chain
        elif pref == "openai":
            priorities = (
                ("openai", "gemini", "openrouter")
                if multimodal
                else ("openai", "gemini", "groq", "openrouter")
            )
            chain = [p for p in priorities if keys.get(p)]
            if has_local:
                chain.append("local")
            chain.append("ollama")
            order = chain
        elif multimodal:
            order = []
            if keys["gemini"]:
                order.append("gemini")
            if self._openrouter is not None:
                order.append("openrouter")
            if has_local:
                order.append("local")
            order.append("ollama")
            if keys["openai"]:
                order.append("openai")
        else:
            priorities = (
                ("gemini", "groq", "openrouter")
                if pref == "gemini"
                else ("groq", "gemini", "openrouter")
            )
            chain = [p for p in priorities if keys.get(p)]
            if has_local:
                chain.append("local")
            chain.append("ollama")
            if keys["openai"]:
                chain.append("openai")
            order = chain

        if prefer_local_simple and not multimodal:
            local_head: list[str] = []
            if has_local and self._local_reachable_fast():
                local_head.append("local")
            if self._ollama_reachable_fast():
                local_head.append("ollama")
            if local_head:
                return list(dict.fromkeys([*local_head, *order]))
        return order

    def _gemini_model_candidates(self, requested_model: str) -> list[str]:
        primary = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
        if requested_model and "gemini" in requested_model.lower():
            primary = requested_model.strip()
        out: list[str] = []
        for c in (primary, *_GEMINI_CANDIDATES):
            if c and c not in self._dead_gemini_models and c not in out:
                out.append(c)
        return out or ["gemini-3.5-flash-lite", "gemini-flash-latest"]

    @staticmethod
    def _resolve_groq_model(requested_model: str) -> str:
        groq_model = (
            os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b").strip()
            or "openai/gpt-oss-120b"
        )
        req = (requested_model or "").strip()
        or_cfg = os.environ.get("OPENROUTER_MODEL", "").strip()
        if (
            req
            and req != or_cfg
            and not req.endswith(":free")
            and not req.startswith(("anthropic/", "google/"))
        ):
            return req
        return groq_model

    def _gemini_generate(
        self,
        messages: Sequence[Message],
        *,
        model: str,
        temperature: float,
        max_tokens: int,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        client = self._get_google_client()
        if client is None:
            raise EngineConnectionError("GEMINI_API_KEY is not configured")

        from google.genai import types as genai_types

        system_parts: list[str] = []
        contents: list[Any] = []
        unsigned_tool_call_ids: set[str] = set()

        def _append_user_parts(parts_list: list[Any]) -> None:
            if not parts_list:
                return
            if contents and getattr(contents[-1], "role", None) == "user":
                contents[-1].parts.extend(parts_list)
            else:
                contents.append(genai_types.Content(role="user", parts=parts_list))

        for m in messages:
            if m.role.value == "system":
                if m.text:
                    system_parts.append(m.text)
            elif m.role.value == "tool":
                t_name = m.name or "tool"
                t_cid = m.tool_call_id or ""
                if t_cid in unsigned_tool_call_ids or (
                    t_cid not in self._native_gemini_calls
                    and t_cid not in self._thought_sigs
                ):
                    parts_list: list[Any] = [
                        genai_types.Part.from_text(
                            text=f"[Tool Result ({t_name})]:\n{m.text}"
                        )
                    ]
                else:
                    fr = genai_types.Part.from_function_response(
                        name=t_name,
                        response={"result": m.text},
                    )
                    parts_list = [fr]
                raw_img = (m.metadata or {}).get("image_bytes")
                if isinstance(raw_img, (bytes, bytearray)):
                    parts_list.append(
                        genai_types.Part.from_bytes(
                            data=bytes(raw_img),
                            mime_type=str(
                                (m.metadata or {}).get("image_mime") or "image/png"
                            ),
                        )
                    )
                _append_user_parts(parts_list)
            elif m.role.value == "assistant":
                parts_list = []
                if m.text:
                    parts_list.append(genai_types.Part.from_text(text=m.text))
                tcs = m.tool_calls or []
                if tcs:
                    all_native = all(
                        (
                            tc.id in self._native_gemini_calls
                            or tc.id in self._thought_sigs
                        )
                        for tc in tcs
                    )
                    if all_native:
                        for tc in tcs:
                            try:
                                args = json.loads(tc.arguments) if tc.arguments else {}
                            except (json.JSONDecodeError, TypeError):
                                args = {}
                            sig = self._thought_sigs.get(tc.id)
                            part_kw: dict[str, Any] = {
                                "function_call": genai_types.FunctionCall(
                                    name=tc.name,
                                    args=args if isinstance(args, dict) else {},
                                )
                            }
                            if sig is not None:
                                part_kw["thought_signature"] = sig
                            parts_list.append(genai_types.Part(**part_kw))
                    else:
                        called_desc = []
                        for tc in tcs:
                            unsigned_tool_call_ids.add(tc.id)
                            called_desc.append(f"{tc.name}({tc.arguments})")
                        parts_list.append(
                            genai_types.Part.from_text(
                                text="[Previously executed tools: "
                                + "; ".join(called_desc)
                                + "]"
                            )
                        )
                if parts_list:
                    contents.append(genai_types.Content(role="model", parts=parts_list))
            else:
                parts_list = [
                    genai_types.Part.from_text(text=m.text or "Analyze attached image.")
                ]
                raw_img = (m.metadata or {}).get("image_bytes")
                if isinstance(raw_img, (bytes, bytearray)):
                    raw_b = bytes(raw_img)
                    mime = _detect_image_mime(
                        raw_b, str((m.metadata or {}).get("image_mime") or "image/png")
                    )
                    parts_list.append(
                        genai_types.Part.from_bytes(data=raw_b, mime_type=mime)
                    )
                else:
                    for b64 in getattr(m, "images", None) or ():
                        try:
                            raw_b = _decode_image_b64(b64)
                            parts_list.append(
                                genai_types.Part.from_bytes(
                                    data=raw_b, mime_type=_detect_image_mime(raw_b)
                                )
                            )
                        except Exception:
                            pass
                _append_user_parts(parts_list)

        config = genai_types.GenerateContentConfig(
            temperature=temperature,
            max_output_tokens=max_tokens,
        )
        if system_parts:
            config.system_instruction = "\n\n".join(system_parts)

        raw_tools = kwargs.get("tools")
        if raw_tools:
            from openjarvis.engine.cloud import _convert_tools_to_google

            config.tools = [
                {"function_declarations": _convert_tools_to_google(raw_tools)}
            ]

        last_exc: Exception | None = None
        unavail_attempts = 0
        for gem_model in self._gemini_model_candidates(model):
            try:
                t0 = time.monotonic()
                resp = client.models.generate_content(
                    model=gem_model,
                    contents=contents,
                    config=config,
                )
                elapsed = time.monotonic() - t0
                text_parts: list[str] = []
                tool_calls: list[Dict[str, Any]] = []
                cands = getattr(resp, "candidates", None) or []
                finish_reason = ""
                if cands:
                    finish_reason = str(getattr(cands[0], "finish_reason", "") or "")
                    for idx, part in enumerate(
                        getattr(cands[0].content, "parts", None) or []
                    ):
                        fc = getattr(part, "function_call", None)
                        if fc:
                            fc_args = dict(fc.args) if hasattr(fc.args, "items") else {}
                            tc_id = (
                                f"gem_{idx}_{fc.name}_{len(self._native_gemini_calls)}"
                            )
                            if len(self._native_gemini_calls) >= 256:
                                for old_id in list(self._thought_sigs.keys())[:-64]:
                                    self._thought_sigs.pop(old_id, None)
                                self._native_gemini_calls = set(
                                    list(self._native_gemini_calls)[-64:]
                                )
                            self._native_gemini_calls.add(tc_id)
                            sig = getattr(part, "thought_signature", None)
                            if sig is not None:
                                self._thought_sigs[tc_id] = sig
                            tool_calls.append(
                                {
                                    "id": tc_id,
                                    "name": fc.name,
                                    "arguments": json.dumps(fc_args),
                                }
                            )
                        elif getattr(part, "text", None):
                            text_parts.append(part.text)
                if (
                    not text_parts
                    and not tool_calls
                    and finish_reason
                    and "STOP" not in finish_reason.upper()
                ):
                    raise EngineConnectionError(
                        f"Gemini blocked or empty response (finish_reason={finish_reason})"
                    )
                um = getattr(resp, "usage_metadata", None)
                ptok = getattr(um, "prompt_token_count", 0) if um else 0
                ctok = getattr(um, "candidates_token_count", 0) if um else 0
                out: Dict[str, Any] = {
                    "content": "\n".join(text_parts).strip(),
                    "usage": {
                        "prompt_tokens": ptok,
                        "completion_tokens": ctok,
                        "total_tokens": ptok + ctok,
                    },
                    "model": gem_model,
                    "finish_reason": "tool_calls" if tool_calls else "stop",
                    "ttft": elapsed,
                }
                if tool_calls:
                    out["tool_calls"] = tool_calls
                return out
            except Exception as exc:
                last_exc = exc
                msg_low = str(exc).lower()
                if (
                    "404" in msg_low
                    or "not_found" in msg_low
                    or "no longer available" in msg_low
                ):
                    self._dead_gemini_models.add(gem_model)
                logger.warning("DualGear Gemini '%s' failed: %s", gem_model, exc)
                if "400" in msg_low or "invalid_argument" in msg_low:
                    break
                if "503" in msg_low or "unavailable" in msg_low:
                    unavail_attempts += 1
                    if unavail_attempts >= 2:
                        break
        raise EngineConnectionError(f"Gemini generation failed: {last_exc}")

    def _record_provider_tokens(
        self,
        provider: str,
        usage: Any,
        input_chars: int,
        out_chars: int,
    ) -> None:
        if provider == "litellm":
            return
        toks = _extract_usage_tokens(usage, fallback_chars=input_chars + out_chars)
        if provider in ("local", "ollama"):
            self._token_tracker.record_local_tokens_saved(
                toks, source=provider, count_request=True
            )
        else:
            self._token_tracker.record_cloud_usage(provider, toks)

    def generate(
        self,
        messages: Sequence[Message],
        *,
        model: str = "",
        temperature: float = 0.7,
        max_tokens: int = 1024,
        prefer_local_simple: bool = False,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        multimodal = _needs_multimodal(messages)
        input_chars = _prompt_char_count(messages)
        simple_local = bool(
            prefer_local_simple
            and not kwargs.get("tools")
            and not multimodal
            and input_chars < 2400
        )
        last_exc: Exception | None = None
        provider_errors: list[str] = []
        t_gen = time.monotonic()
        for provider in self._provider_order(
            multimodal=multimodal, prefer_local_simple=simple_local
        ):
            try:
                res: Dict[str, Any] | None = None
                fallback_model = ""
                if provider == "litellm":
                    bridge = self._get_litellm_bridge()
                    res = bridge.generate(
                        messages,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        tools=kwargs.get("tools"),
                        tool_choice=kwargs.get("tool_choice"),
                        multimodal=multimodal,
                    )
                    fallback_model = bridge.last_model_used
                elif provider == "groq" and self._groq is not None:
                    groq_model = self._resolve_groq_model(model)
                    fallback_model = groq_model
                    res = self._groq.generate(
                        messages,
                        model=groq_model,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        **kwargs,
                    )
                elif provider == "gemini" and self._gemini_key:
                    fallback_model = model or _GEMINI_CANDIDATES[0]
                    res = self._gemini_generate(
                        messages,
                        model=model,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        **kwargs,
                    )
                elif provider == "openai" and self._openai_key:
                    oai_model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini").strip()
                    fallback_model = oai_model
                    res = self._cloud.generate(
                        messages,
                        model=oai_model,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        **kwargs,
                    )
                elif provider == "openrouter":
                    if self._openrouter is None:
                        raise EngineConnectionError(
                            "OPENROUTER_API_KEY is not configured. Add it in Settings to use OpenRouter."
                        )
                    or_model = self._resolve_openrouter_model(model)
                    fallback_model = or_model
                    res = self._openrouter.generate(
                        messages,
                        model=or_model,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        **{k: v for k, v in kwargs.items() if k != "num_ctx"},
                    )
                elif provider == "local":
                    if self._local is None:
                        raise EngineConnectionError(
                            "LOCAL_LLM_BASE_URL is empty. Configure a local OpenAI-compatible server URL in Settings."
                        )
                    local_kw = {k: v for k, v in kwargs.items() if k != "num_ctx"}
                    if "tools" in local_kw and local_kw["tools"] is not None:
                        local_kw["tools"] = _compact_local_tools(local_kw["tools"])
                    fitted_msgs = _fit_messages_for_local(
                        messages, tools=local_kw.get("tools"), max_tokens=max_tokens
                    )
                    local_model = self._resolve_local_model()
                    fallback_model = local_model
                    local_max_tokens = max_tokens
                    waited_for_load = False
                    ctx_retried = False
                    for _attempt in range(3):
                        try:
                            res = self._local.generate(
                                fitted_msgs,
                                model=local_model,
                                temperature=temperature,
                                max_tokens=local_max_tokens,
                                **local_kw,
                            )
                            break
                        except Exception as exc:
                            if not waited_for_load and _is_local_loading_error(exc):
                                waited_for_load = True
                                local_base = os.environ.get(
                                    "LOCAL_LLM_BASE_URL", "http://127.0.0.1:8080/v1"
                                )
                                if _wait_local_llama_ready_sync(local_base):
                                    continue
                            retry_ctx = (
                                _parse_local_ctx_overflow(exc)
                                if not ctx_retried
                                else None
                            )
                            if retry_ctx is None:
                                raise
                            ctx_retried = True
                            fitted_msgs, local_max_tokens = _prepare_local_ctx_retry(
                                messages, local_kw, max_tokens, retry_ctx
                            )
                    if isinstance(res, dict) and res.get("content"):
                        res["content"] = _strip_think_tags(str(res["content"]))
                elif provider == "ollama":
                    ol_model = self._resolve_ollama_model()
                    fallback_model = ol_model
                    ol_kw = dict(kwargs)
                    ol_kw["num_ctx"] = _estimate_ollama_num_ctx(
                        messages,
                        tools=ol_kw.get("tools"),
                        override=ol_kw.get("num_ctx"),
                    )
                    res = self._ollama.generate(
                        messages,
                        model=ol_model,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        **ol_kw,
                    )
                if res is not None:
                    self.last_latency_ms = round((time.monotonic() - t_gen) * 1000.0, 1)
                    out_chars = 0
                    usage = None
                    if isinstance(res, dict):
                        resolved = str(res.get("model") or fallback_model or "")
                        if resolved:
                            self.last_model_used = resolved
                            res.setdefault("model", resolved)
                        res.setdefault("latency_ms", self.last_latency_ms)
                        out_chars = len(str(res.get("content") or ""))
                        usage = res.get("usage")
                    elif fallback_model:
                        self.last_model_used = fallback_model
                    self._record_provider_tokens(
                        provider, usage, input_chars, out_chars
                    )
                    return res
            except Exception as exc:
                last_exc = exc
                provider_errors.append(f"{provider}: {exc}")
                logger.warning(
                    "DualGear provider '%s' failed (%s); failing over", provider, exc
                )

        if len(provider_errors) > 1:
            raise EngineConnectionError(" | ".join(provider_errors[:3]))
        raise last_exc or EngineConnectionError(
            "No healthy AI provider available in DualGearEngine"
        )

    async def stream(
        self,
        messages: Sequence[Message],
        *,
        model: str = "",
        temperature: float = 0.7,
        max_tokens: int = 1024,
        prefer_local_simple: bool = False,
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        async for chunk in self.stream_full(
            messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            prefer_local_simple=prefer_local_simple,
            **kwargs,
        ):
            if chunk.content:
                yield chunk.content

    async def stream_full(
        self,
        messages: Sequence[Message],
        *,
        model: str = "",
        temperature: float = 0.7,
        max_tokens: int = 1024,
        prefer_local_simple: bool = False,
        **kwargs: Any,
    ) -> AsyncIterator[StreamChunk]:
        multimodal = _needs_multimodal(messages)
        input_chars = _prompt_char_count(messages)
        simple_local = bool(
            prefer_local_simple
            and not kwargs.get("tools")
            and not multimodal
            and input_chars < 2400
        )
        if simple_local:
            now = time.monotonic()
            cache = getattr(self, "_local_probe_cache", {})
            local_url = os.environ.get("LOCAL_LLM_BASE_URL", "").strip()
            if (
                local_url
                and self._local is not None
                and (local_url not in cache or now >= cache[local_url][0])
            ):
                await asyncio.to_thread(self._local_reachable_fast)
            if self._ollama_host not in cache or now >= cache[self._ollama_host][0]:
                await asyncio.to_thread(self._ollama_reachable_fast)
        last_exc: Exception | None = None
        provider_errors: list[str] = []
        t_stream = time.monotonic()
        for provider in self._provider_order(
            multimodal=multimodal, prefer_local_simple=simple_local
        ):
            emitted = False
            completed = False
            out_chars = 0
            stream_usage: Any = None
            try:
                if provider == "litellm":
                    bridge = self._get_litellm_bridge()
                    try:
                        async for ch in bridge.stream_full(
                            messages,
                            temperature=temperature,
                            max_tokens=max_tokens,
                            tools=kwargs.get("tools"),
                            tool_choice=kwargs.get("tool_choice"),
                            multimodal=multimodal,
                            prefer_local_simple=False,
                        ):
                            emitted = True
                            yield ch
                        completed = True
                    finally:
                        if emitted or completed:
                            self.last_model_used = (
                                bridge.last_model_used or self.last_model_used
                            )
                            self.last_latency_ms = round(
                                (time.monotonic() - t_stream) * 1000.0, 1
                            )
                    return
                elif provider == "groq" and self._groq is not None and not multimodal:
                    groq_model = self._resolve_groq_model(model)
                    try:
                        async for ch in self._groq.stream_full(
                            messages,
                            model=groq_model,
                            temperature=temperature,
                            max_tokens=max_tokens,
                            **kwargs,
                        ):
                            emitted = True
                            if ch.content:
                                out_chars += len(ch.content)
                            if ch.usage is not None:
                                stream_usage = ch.usage
                            yield ch
                    finally:
                        if emitted:
                            self.last_model_used = groq_model
                            self.last_latency_ms = round(
                                (time.monotonic() - t_stream) * 1000.0, 1
                            )
                            self._record_provider_tokens(
                                provider, stream_usage, input_chars, out_chars
                            )
                    if emitted:
                        return
                elif provider == "gemini" and self._gemini_key:
                    res = await asyncio.to_thread(
                        self._gemini_generate,
                        messages,
                        model=model,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        **kwargs,
                    )
                    if res.get("model"):
                        self.last_model_used = str(res["model"])
                    self.last_latency_ms = round(
                        (time.monotonic() - t_stream) * 1000.0, 1
                    )
                    if res.get("content"):
                        emitted = True
                        out_chars += len(str(res["content"]))
                        yield StreamChunk(content=res["content"])
                    emitted = True
                    self._record_provider_tokens(
                        provider, res.get("usage"), input_chars, out_chars
                    )
                    yield StreamChunk(
                        tool_calls=res.get("tool_calls"),
                        finish_reason=res.get("finish_reason", "stop"),
                        usage=res.get("usage"),
                    )
                    return
                elif provider == "openai" and self._openai_key:
                    oai_m = os.environ.get("OPENAI_MODEL", "gpt-4o-mini").strip()
                    try:
                        async for ch in self._cloud.stream_full(
                            messages,
                            model=oai_m,
                            temperature=temperature,
                            max_tokens=max_tokens,
                            **kwargs,
                        ):
                            emitted = True
                            if ch.content:
                                out_chars += len(ch.content)
                            if ch.usage is not None:
                                stream_usage = ch.usage
                            yield ch
                        completed = True
                    finally:
                        if emitted or completed:
                            self.last_model_used = oai_m
                            self.last_latency_ms = round(
                                (time.monotonic() - t_stream) * 1000.0, 1
                            )
                            self._record_provider_tokens(
                                provider, stream_usage, input_chars, out_chars
                            )
                    return
                elif provider == "openrouter":
                    if self._openrouter is None:
                        raise EngineConnectionError(
                            "OPENROUTER_API_KEY is not configured. Add it in Settings to use OpenRouter."
                        )
                    or_m = self._resolve_openrouter_model(model)
                    try:
                        async for ch in self._openrouter.stream_full(
                            messages,
                            model=or_m,
                            temperature=temperature,
                            max_tokens=max_tokens,
                            **{k: v for k, v in kwargs.items() if k != "num_ctx"},
                        ):
                            emitted = True
                            if ch.content:
                                out_chars += len(ch.content)
                            if ch.usage is not None:
                                stream_usage = ch.usage
                            yield ch
                        completed = True
                    finally:
                        if emitted or completed:
                            self.last_model_used = or_m
                            self.last_latency_ms = round(
                                (time.monotonic() - t_stream) * 1000.0, 1
                            )
                            self._record_provider_tokens(
                                provider, stream_usage, input_chars, out_chars
                            )
                    return
                elif provider == "local":
                    if self._local is None:
                        raise EngineConnectionError(
                            "LOCAL_LLM_BASE_URL is empty. Configure a local OpenAI-compatible server URL in Settings."
                        )
                    local_model = await asyncio.to_thread(self._resolve_local_model)
                    local_kw = {k: v for k, v in kwargs.items() if k != "num_ctx"}
                    if "tools" in local_kw and local_kw["tools"] is not None:
                        local_kw["tools"] = _compact_local_tools(local_kw["tools"])
                    fitted_msgs = _fit_messages_for_local(
                        messages, tools=local_kw.get("tools"), max_tokens=max_tokens
                    )
                    think_filter = _ThinkStreamFilter()
                    stream_max_tokens = max_tokens
                    waited_for_load = False
                    ctx_retried = False
                    try:
                        for _attempt in range(3):
                            try:
                                async for ch in self._local.stream_full(
                                    fitted_msgs,
                                    model=local_model,
                                    temperature=temperature,
                                    max_tokens=stream_max_tokens,
                                    **local_kw,
                                ):
                                    if ch.usage is not None:
                                        stream_usage = ch.usage
                                    if ch.content:
                                        cleaned = think_filter.feed(ch.content)
                                        if cleaned:
                                            emitted = True
                                            out_chars += len(cleaned)
                                            yield StreamChunk(
                                                content=cleaned,
                                                tool_calls=ch.tool_calls,
                                                finish_reason=ch.finish_reason,
                                                usage=ch.usage,
                                            )
                                        elif ch.tool_calls or ch.finish_reason:
                                            emitted = True
                                            yield StreamChunk(
                                                content="",
                                                tool_calls=ch.tool_calls,
                                                finish_reason=ch.finish_reason,
                                                usage=ch.usage,
                                            )
                                    else:
                                        emitted = True
                                        yield ch
                                break
                            except Exception as exc:
                                if (
                                    not emitted
                                    and not waited_for_load
                                    and _is_local_loading_error(exc)
                                ):
                                    waited_for_load = True
                                    local_base = os.environ.get(
                                        "LOCAL_LLM_BASE_URL", "http://127.0.0.1:8080/v1"
                                    )
                                    if await _wait_local_llama_ready_async(local_base):
                                        continue
                                retry_ctx = (
                                    _parse_local_ctx_overflow(exc)
                                    if not emitted and not ctx_retried
                                    else None
                                )
                                if retry_ctx is None:
                                    raise
                                ctx_retried = True
                                fitted_msgs, stream_max_tokens = (
                                    _prepare_local_ctx_retry(
                                        messages, local_kw, max_tokens, retry_ctx
                                    )
                                )
                        tail_txt = think_filter.flush()
                        if tail_txt:
                            emitted = True
                            out_chars += len(tail_txt)
                            yield StreamChunk(content=tail_txt)
                        completed = True
                    finally:
                        if emitted or completed:
                            self.last_model_used = local_model
                            self.last_latency_ms = round(
                                (time.monotonic() - t_stream) * 1000.0, 1
                            )
                            self._record_provider_tokens(
                                provider, stream_usage, input_chars, out_chars
                            )
                    return
                elif provider == "ollama":
                    ol_model = await asyncio.to_thread(self._resolve_ollama_model)
                    ol_kw = dict(kwargs)
                    ol_kw["num_ctx"] = _estimate_ollama_num_ctx(
                        messages,
                        tools=ol_kw.get("tools"),
                        override=ol_kw.get("num_ctx"),
                    )
                    try:
                        async for ch in self._ollama.stream_full(
                            messages,
                            model=ol_model,
                            temperature=temperature,
                            max_tokens=max_tokens,
                            **ol_kw,
                        ):
                            emitted = True
                            if ch.content:
                                out_chars += len(ch.content)
                            if ch.usage is not None:
                                stream_usage = ch.usage
                            yield ch
                        completed = True
                    finally:
                        if emitted or completed:
                            self.last_model_used = ol_model
                            self.last_latency_ms = round(
                                (time.monotonic() - t_stream) * 1000.0, 1
                            )
                            self._record_provider_tokens(
                                provider, stream_usage, input_chars, out_chars
                            )
                    return
            except Exception as exc:
                if emitted:
                    raise
                last_exc = exc
                provider_errors.append(f"{provider}: {exc}")
                logger.warning("DualGear stream '%s' failed (%s)", provider, exc)
        if len(provider_errors) > 1:
            raise EngineConnectionError(" | ".join(provider_errors[:3]))
        if last_exc is not None:
            raise last_exc

    def list_models(self) -> List[str]:
        models: list[str] = []
        if self._groq is not None:
            models.extend(self._groq.list_models())
        if self._gemini_key:
            models.extend(_GEMINI_CANDIDATES)
        return models

    def can_serve(self, model: str) -> bool:
        return True

    def health(self) -> bool:
        return bool(
            self._groq_key
            or self._gemini_key
            or self._openai_key
            or self._openrouter_key
            or self._local is not None
            or self._ollama.health()
        )

    def close(self) -> None:
        if self._groq is not None:
            self._groq.close()
        self._cloud.close()
        self._ollama.close()
        if self._local is not None:
            self._local.close()
        if self._openrouter is not None:
            self._openrouter.close()


__all__ = ["DualGearEngine"]
