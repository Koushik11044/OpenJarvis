"""BerriAI LiteLLM Router bridge: Groq -> Cerebras -> NVIDIA NIM -> Gemini -> OpenRouter -> Local -> OpenAI."""

from __future__ import annotations

import asyncio
import logging
import os
import re
import sys
import threading
import time
from collections.abc import AsyncIterator, Sequence
from typing import Any
from urllib.parse import urlparse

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


def _parse_key_pool(single_env: str, plural_env: str) -> list[str]:
    """Read `<NAME>_API_KEY` and comma-separated `<NAME>_API_KEYS`, deduplicated in order."""
    seen: set[str] = set()
    keys: list[str] = []
    for env_name in (single_env, plural_env):
        raw = os.environ.get(env_name, "").strip()
        if not raw:
            continue
        for part in raw.split(","):
            cleaned = part.strip()
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                keys.append(cleaned)
    return keys


def _pool_group_name(base: str, idx: int) -> str:
    return base if idx == 0 else f"{base}-k{idx + 1}"


def _prompt_char_count(messages: Sequence[Any]) -> int:
    total = 0
    for m in messages:
        if isinstance(m, dict):
            c = m.get("content")
            if isinstance(c, str):
                total += len(c)
            elif isinstance(c, list):
                total += sum(
                    len(str(p.get("text") or "")) for p in c if isinstance(p, dict)
                )
        else:
            total += len(getattr(m, "text", None) or getattr(m, "content", None) or "")
    return total


def _is_local_loading_error(exc: Exception) -> bool:
    """Return True when llama.cpp/local server returned HTTP 503 Loading model."""
    msg = str(exc).lower()
    if "loading model" in msg:
        return True
    return "503" in msg and "unavailable" in msg


def _probe_local_health_once(base_url: str, timeout: float = 1.5) -> str:
    """Return 'ready', 'loading', or 'down' from local llama-server /health."""
    raw = (base_url or "").strip()
    if not raw:
        return "down"
    import httpx

    health_url = f"{normalize_openai_base_url(raw)}/health"
    try:
        resp = httpx.get(health_url, timeout=timeout)
        if resp.status_code == 200:
            return "ready"
        if resp.status_code == 503:
            return "loading"
        return "down"
    except Exception:
        return "down"


def _wait_local_llama_ready_sync(
    base_url: str, *, timeout_s: float = 14.0, poll_s: float = 0.5
) -> bool:
    """Wait briefly until llama-server transitions from 503 Loading -> 200 OK."""
    deadline = time.monotonic() + max(0.5, float(timeout_s))
    down_streak = 0
    while time.monotonic() < deadline:
        state = _probe_local_health_once(base_url)
        if state == "ready":
            return True
        if state == "down":
            down_streak += 1
            if down_streak >= 3:
                return False
        else:
            down_streak = 0
        rem = deadline - time.monotonic()
        if rem > 0:
            time.sleep(min(float(poll_s), rem))
    return False


async def _wait_local_llama_ready_async(
    base_url: str, *, timeout_s: float = 14.0, poll_s: float = 0.5
) -> bool:
    """Async wait until llama-server transitions from 503 Loading -> 200 OK."""
    deadline = time.monotonic() + max(0.5, float(timeout_s))
    down_streak = 0
    while time.monotonic() < deadline:
        state = await asyncio.to_thread(_probe_local_health_once, base_url)
        if state == "ready":
            return True
        if state == "down":
            down_streak += 1
            if down_streak >= 3:
                return False
        else:
            down_streak = 0
        rem = deadline - time.monotonic()
        if rem > 0:
            await asyncio.sleep(min(float(poll_s), rem))
    return False


def _probe_url_cached(
    url: str,
    cache: dict[str, tuple[float, bool]],
    *,
    default_port: int = 80,
    ttl: float = 15.0,
) -> bool:
    raw = (url or "").strip()
    if not raw:
        return False
    now = time.monotonic()
    cached = cache.get(raw)
    if cached is not None and now < cached[0]:
        return cached[1]
    parsed = urlparse(raw)
    hostname = (parsed.hostname or "127.0.0.1").strip()
    if hostname in ("", "localhost", "::1"):
        hostname = "127.0.0.1"
    port = int(parsed.port or (443 if parsed.scheme == "https" else default_port))
    ok = _probe_port_fast(hostname, port, timeout=0.05)
    cache[raw] = (now + ttl, ok)
    return ok


def _extract_usage_tokens(usage: Any, fallback_chars: int = 0) -> int:
    if usage is not None:
        if isinstance(usage, dict):
            tot = usage.get("total_tokens")
            if tot:
                return int(tot)
            pt = int(usage.get("prompt_tokens") or 0)
            ct = int(usage.get("completion_tokens") or 0)
            if pt + ct > 0:
                return pt + ct
        else:
            tot = getattr(usage, "total_tokens", None)
            if tot:
                return int(tot)
            pt = int(getattr(usage, "prompt_tokens", 0) or 0)
            ct = int(getattr(usage, "completion_tokens", 0) or 0)
            if pt + ct > 0:
                return pt + ct
    return max(1, fallback_chars // 4) if fallback_chars > 0 else 0


class TokenBudgetTracker:
    """Thread-safe in-memory tracker for cloud token spend, local savings, and cooldowns."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cloud_tokens_used: int = 0
        self._local_tokens_saved: int = 0
        self._provider_requests: dict[str, int] = {}
        self._saved_by_source: dict[str, int] = {}

    def record_cloud_usage(self, provider: str, tokens: int) -> None:
        with self._lock:
            self._cloud_tokens_used += max(0, int(tokens))
            if provider:
                self._provider_requests[provider] = (
                    self._provider_requests.get(provider, 0) + 1
                )

    def record_local_tokens_saved(
        self, tokens: int, source: str = "reflex", *, count_request: bool = False
    ) -> None:
        amt = max(0, int(tokens))
        with self._lock:
            self._local_tokens_saved += amt
            if source:
                self._saved_by_source[source] = (
                    self._saved_by_source.get(source, 0) + amt
                )
            if count_request and source:
                self._provider_requests[source] = (
                    self._provider_requests.get(source, 0) + 1
                )

    def snapshot(
        self, active_cooldowns: dict[str, float] | None = None
    ) -> dict[str, Any]:
        with self._lock:
            return {
                "cloud_tokens_used": self._cloud_tokens_used,
                "local_tokens_saved": self._local_tokens_saved,
                "provider_requests": dict(self._provider_requests),
                "active_cooldowns": dict(active_cooldowns or {}),
                "saved_by_source": dict(self._saved_by_source),
            }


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

    def __init__(self, tracker: TokenBudgetTracker | None = None) -> None:
        self._router: Any = None
        self._text_chain: list[str] = []
        self._vision_chain: list[str] = []
        self._signature: tuple[str, ...] = ()
        self._group_cooldown_until: dict[str, float] = {}
        self._free_live_cache: tuple[float, bool] | None = None
        self._local_probe_cache: dict[str, tuple[float, bool]] = {}
        self._tracker = tracker or TokenBudgetTracker()
        self.last_model_used: str = ""
        self.last_latency_ms: float = 0.0

    def clear_cooldowns(self) -> None:
        """Clear all per-group 429 cooldown timers."""
        self._group_cooldown_until.clear()
        self._free_live_cache = None
        self._local_probe_cache.clear()

    def active_cooldowns(self) -> dict[str, float]:
        """Return currently active 429 cooldowns mapped to remaining seconds."""
        now = time.monotonic()
        active: dict[str, float] = {}
        for group, until in list(self._group_cooldown_until.items()):
            if until <= now:
                self._group_cooldown_until.pop(group, None)
            else:
                active[group] = round(until - now, 1)
        return active

    def record_local_tokens_saved(self, tokens: int, source: str = "reflex") -> None:
        """Record tokens saved by local execution or instant reflexes."""
        self._tracker.record_local_tokens_saved(tokens, source=source)

    def get_token_stats(self) -> dict[str, Any]:
        """Return current token usage, local savings, request counts, and cooldowns."""
        return self._tracker.snapshot(self.active_cooldowns())

    def _env_signature(self) -> tuple[str, ...]:
        keys = (
            "LLM_PROVIDER",
            "GROQ_API_KEY",
            "GROQ_API_KEYS",
            "GROQ_MODEL",
            "CEREBRAS_API_KEY",
            "CEREBRAS_API_KEYS",
            "CEREBRAS_MODEL",
            "GEMINI_API_KEY",
            "GEMINI_API_KEYS",
            "GEMINI_MODEL",
            "OPENROUTER_API_KEY",
            "OPENROUTER_API_KEYS",
            "OPENROUTER_MODEL",
            "NVIDIA_API_KEY",
            "NVIDIA_API_KEYS",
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
        if "litellm" not in sys.modules:
            pre_env = set(os.environ)
            import litellm

            for added_key in set(os.environ) - pre_env:
                if added_key.endswith(("_API_KEY", "_API_KEYS", "_BASE_URL", "_MODEL")):
                    os.environ.pop(added_key, None)
        else:
            import litellm

        litellm.telemetry = False
        litellm.suppress_debug_info = True
        litellm.drop_params = True
        logging.getLogger("LiteLLM").setLevel(logging.WARNING)
        logging.getLogger("LiteLLM Router").setLevel(logging.WARNING)

        pref = os.environ.get("LLM_PROVIDER", "litellm").strip().lower()
        groq_keys = _parse_key_pool("GROQ_API_KEY", "GROQ_API_KEYS")
        groq_model = (
            os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b").strip()
            or "openai/gpt-oss-120b"
        )
        cerebras_keys = _parse_key_pool("CEREBRAS_API_KEY", "CEREBRAS_API_KEYS")
        cerebras_model = (
            os.environ.get("CEREBRAS_MODEL", "gpt-oss-120b").strip() or "gpt-oss-120b"
        )
        if cerebras_model == "llama-3.3-70b":
            cerebras_model = "gpt-oss-120b"
        gemini_keys = _parse_key_pool("GEMINI_API_KEY", "GEMINI_API_KEYS")
        gemini_model = (
            os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
            or "gemini-3.5-flash-lite"
        )
        or_keys = _parse_key_pool("OPENROUTER_API_KEY", "OPENROUTER_API_KEYS")
        or_model = (
            os.environ.get(
                "OPENROUTER_MODEL", "meta-llama/llama-3.3-70b-instruct:free"
            ).strip()
            or "meta-llama/llama-3.3-70b-instruct:free"
        )
        nvidia_keys = _parse_key_pool("NVIDIA_API_KEY", "NVIDIA_API_KEYS")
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

        if groq_keys:
            backup_groq = (
                "openai/gpt-oss-20b"
                if groq_model == "openai/gpt-oss-120b"
                else "openai/gpt-oss-120b"
            )
            for base_group, model_id in (
                ("groq-primary", groq_model),
                ("groq-backup", backup_groq),
            ):
                for idx, g_key in enumerate(groq_keys):
                    group_name = _pool_group_name(base_group, idx)
                    groq_params: dict[str, Any] = {
                        "model": f"groq/{model_id}",
                        "api_key": g_key,
                        "timeout": 20.0,
                    }
                    if "gpt-oss" in model_id.lower():
                        groq_params["reasoning_effort"] = "low"
                    model_list.append(
                        {"model_name": group_name, "litellm_params": groq_params}
                    )
                    text_chain.append(group_name)

        for idx, c_key in enumerate(cerebras_keys):
            group_name = _pool_group_name("cerebras-tier", idx)
            model_list.append(
                {
                    "model_name": group_name,
                    "litellm_params": {
                        "model": f"cerebras/{cerebras_model}",
                        "api_key": c_key,
                        "timeout": 20.0,
                    },
                }
            )
            text_chain.append(group_name)

        for idx, nv_key in enumerate(nvidia_keys):
            group_name = _pool_group_name("nvidia-nim-tier", idx)
            nv_params: dict[str, Any] = {
                "model": f"nvidia_nim/{nvidia_model}",
                "api_key": nv_key,
                "timeout": 25.0,
            }
            if "nemotron" in nvidia_model.lower():
                nv_params["extra_body"] = {
                    "chat_template_kwargs": {"enable_thinking": False}
                }
            model_list.append(
                {
                    "model_name": group_name,
                    "litellm_params": nv_params,
                }
            )
            text_chain.append(group_name)
            if any(v in nvidia_model.lower() for v in ("vl", "vision")):
                vision_chain.append(group_name)

        for idx, gem_key in enumerate(gemini_keys):
            group_name = _pool_group_name("gemini-tier", idx)
            model_list.append(
                {
                    "model_name": group_name,
                    "litellm_params": {
                        "model": f"gemini/{gemini_model}",
                        "api_key": gem_key,
                        "timeout": 25.0,
                    },
                }
            )
            text_chain.append(group_name)
            vision_chain.append(group_name)

        for idx, ok_key in enumerate(or_keys):
            group_name = _pool_group_name("openrouter-tier", idx)
            model_list.append(
                {
                    "model_name": group_name,
                    "litellm_params": {
                        "model": f"openrouter/{or_model}",
                        "api_key": ok_key,
                        "timeout": 25.0,
                    },
                }
            )
            text_chain.append(group_name)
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
                vision_chain.append(group_name)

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

    def _local_reachable_fast(self) -> bool:
        local_url = os.environ.get("LOCAL_LLM_BASE_URL", "").strip()
        if not local_url:
            return False
        cache = getattr(self, "_local_probe_cache", None)
        if cache is None:
            cache = {}
            self._local_probe_cache = cache
        return _probe_url_cached(local_url, cache, default_port=80)

    def _candidate_groups(
        self,
        *,
        multimodal: bool,
        prefer_local_first: bool = False,
    ) -> list[str]:
        self._ensure_router()
        chain = self._vision_chain if multimodal else self._text_chain
        if not chain:
            raise RuntimeError(
                "LiteLLM Router has no configured cloud or local providers."
            )
        ordered = list(dict.fromkeys(chain))
        cooldowns = getattr(self, "_group_cooldown_until", None)
        if cooldowns:
            now = time.monotonic()
            active: list[str] = []
            for g in ordered:
                until = cooldowns.get(g)
                if until is None or until <= now:
                    if until is not None:
                        cooldowns.pop(g, None)
                    active.append(g)
            candidates = active or ordered
        else:
            candidates = ordered
        if prefer_local_first and not multimodal and "local-mx330" in candidates:
            candidates = [
                "local-mx330",
                *(g for g in candidates if g != "local-mx330"),
            ]
        return candidates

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
        if group.startswith("local") and _is_local_loading_error(exc):
            logger.info(
                "LiteLLM group '%s' is still loading model (%s); skipping cooldown",
                group,
                exc,
            )
        elif not group.startswith("local") and self._is_rate_limit_error(exc):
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
        prefer_local_simple: bool = False,
    ) -> dict[str, Any]:
        router = self._ensure_router()
        input_chars = _prompt_char_count(messages)
        prefer_local_first = bool(
            prefer_local_simple
            and not tools
            and not multimodal
            and input_chars < 2400
            and self._local_reachable_fast()
        )
        groups = self._candidate_groups(
            multimodal=multimodal, prefer_local_first=prefer_local_first
        )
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
            tracker = getattr(self, "_tracker", None)
            if tracker is not None:
                toks = _extract_usage_tokens(
                    getattr(resp, "usage", None),
                    fallback_chars=input_chars + len(content),
                )
                if group.startswith("local"):
                    tracker.record_local_tokens_saved(
                        toks, source=group, count_request=True
                    )
                else:
                    tracker.record_cloud_usage(group, toks)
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
                if (
                    group == "local-mx330"
                    and not prefer_local_first
                    and _is_local_loading_error(exc)
                ):
                    local_base = os.environ.get(
                        "LOCAL_LLM_BASE_URL", "http://127.0.0.1:8080/v1"
                    )
                    if _wait_local_llama_ready_sync(local_base, timeout_s=10.0):
                        try:
                            return _invoke(group, use_tools)
                        except Exception as retry_exc:
                            exc = retry_exc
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
        prefer_local_simple: bool = False,
    ) -> AsyncIterator[StreamChunk]:
        router = self._ensure_router()
        input_chars = _prompt_char_count(messages)
        prefer_local_first = False
        if (
            prefer_local_simple
            and not tools
            and not multimodal
            and input_chars < 2400
            and (local_url := os.environ.get("LOCAL_LLM_BASE_URL", "").strip())
        ):
            cached_probe = self._local_probe_cache.get(local_url)
            if cached_probe is not None and time.monotonic() < cached_probe[0]:
                prefer_local_first = cached_probe[1]
            else:
                prefer_local_first = await asyncio.to_thread(self._local_reachable_fast)
        groups = self._candidate_groups(
            multimodal=multimodal, prefer_local_first=prefer_local_first
        )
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
            retried_loading = False
            while True:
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
                out_chars = 0
                stream_usage: Any = None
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
                            ch_usage = getattr(chunk, "usage", None)
                            if ch_usage is not None:
                                stream_usage = ch_usage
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
                                    out_chars += len(clean)
                                    yield StreamChunk(content=clean)

                        rem = think_filter.flush()
                        if rem:
                            any_emitted = True
                            out_chars += len(rem)
                            yield StreamChunk(content=rem)
                        completed = True
                        self._group_cooldown_until.pop(group, None)
                    finally:
                        if any_emitted or completed:
                            self.last_model_used = resolved_model
                            self.last_latency_ms = round(
                                (time.monotonic() - t_start) * 1000.0, 1
                            )
                            tracker = getattr(self, "_tracker", None)
                            if tracker is not None:
                                toks = _extract_usage_tokens(
                                    stream_usage, fallback_chars=input_chars + out_chars
                                )
                                if group.startswith("local"):
                                    tracker.record_local_tokens_saved(
                                        toks, source=group, count_request=True
                                    )
                                else:
                                    tracker.record_cloud_usage(group, toks)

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
                    if (
                        group == "local-mx330"
                        and not prefer_local_first
                        and not retried_loading
                        and _is_local_loading_error(exc)
                    ):
                        retried_loading = True
                        local_base = os.environ.get(
                            "LOCAL_LLM_BASE_URL", "http://127.0.0.1:8080/v1"
                        )
                        if await _wait_local_llama_ready_async(
                            local_base, timeout_s=10.0
                        ):
                            continue
                    last_exc = exc
                    if self._is_tool_parse_error(exc):
                        saw_tool_err = True
                    self._record_group_failure(group, exc)
                    break

        if last_exc is not None:
            raise last_exc
