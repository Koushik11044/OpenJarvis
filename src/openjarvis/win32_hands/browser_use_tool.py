"""Autonomous Browser-Use 1.0 tool routed to Local Qwen3-4B / Ollama or Free Cloud Pool."""

from __future__ import annotations

import logging
import os
import re
from typing import Any
from urllib.parse import urlparse

from openjarvis.engine.openai_compat_engines import normalize_openai_base_url
from openjarvis.win32_hands.browser import resolve_browser_exe
from openjarvis.win32_hands.config import JarvisConfig
from openjarvis.win32_hands.permissions import PermissionTier, ToolRegistry

logger = logging.getLogger("jarvis.browser_use")

_RISKY_TASK_RE = re.compile(
    r"\b(?:buy|pay|checkout|place\s+order|confirm\s+payment|purchase|transfer\s+money|send\s+money|delete\s+account|wire\s+funds)\b",
    re.I,
)
_BLOCKED_SCHEMES = ("file:", "javascript:", "chrome:", "data:", "vbscript:")


def _openai_v1_url(raw_url: str) -> str:
    clean = normalize_openai_base_url(raw_url).rstrip("/")
    return clean if clean.endswith("/v1") else f"{clean}/v1"


def _build_browser_use_llm(cfg: JarvisConfig) -> tuple[Any, bool, str]:
    """Select Browser-Use 1.0 LLM matching active `JarvisConfig` (local-first in local/hybrid)."""
    from browser_use.llm import ChatGoogle, ChatOpenAI

    prov = (cfg.llm_provider or "groq").strip().lower()
    use_hybrid_local = prov == "hybrid" and bool(cfg.local_llm_base_url)

    if prov == "free_llm":
        free_base = _openai_v1_url(
            getattr(cfg, "free_llm_base_url", "") or "http://127.0.0.1:4000"
        )
        return (
            ChatOpenAI("auto", base_url=free_base, api_key="free-llm", temperature=0.2),
            False,
            "free_llm:auto",
        )

    if prov == "litellm":
        if cfg.groq_api_key:
            model = cfg.groq_model or "openai/gpt-oss-120b"
            return (
                ChatOpenAI(
                    model,
                    base_url="https://api.groq.com/openai/v1",
                    api_key=cfg.groq_api_key,
                    temperature=0.2,
                ),
                False,
                f"groq:{model}",
            )
        if cfg.gemini_api_key:
            model = cfg.gemini_model or "gemini-3.5-flash-lite"
            if model in ("gemini-2.5-flash", "gemini-2.5-flash-lite"):
                model = "gemini-3.5-flash-lite"
            return (
                ChatGoogle(model, api_key=cfg.gemini_api_key),
                True,
                f"gemini:{model}",
            )
        if cfg.openrouter_api_key:
            model = cfg.openrouter_model or "meta-llama/llama-3.3-70b-instruct:free"
            return (
                ChatOpenAI(
                    model,
                    base_url="https://openrouter.ai/api/v1",
                    api_key=cfg.openrouter_api_key,
                    temperature=0.2,
                ),
                False,
                f"openrouter:{model}",
            )
        if cfg.openai_api_key:
            model = cfg.openai_model or "gpt-4o-mini"
            return (
                ChatOpenAI(
                    model,
                    base_url="https://api.openai.com/v1",
                    api_key=cfg.openai_api_key,
                    temperature=0.2,
                ),
                True,
                f"openai:{model}",
            )
        if cfg.local_llm_base_url:
            base = _openai_v1_url(cfg.local_llm_base_url)
            model = (cfg.local_llm_model or "").strip() or "Qwen3-1.7B-Q4_K_M"
            key = (cfg.local_llm_api_key or "").strip() or "local"
            return (
                ChatOpenAI(model, base_url=base, api_key=key, temperature=0.2),
                False,
                f"local:{model}",
            )

    if (
        prov == "local"
        or use_hybrid_local
        or (prov == "ollama" and cfg.local_llm_base_url and not cfg.ollama_base_url)
    ):
        base = _openai_v1_url(cfg.local_llm_base_url or "http://127.0.0.1:8080/v1")
        model = (cfg.local_llm_model or "").strip() or "Qwen3-1.7B-Q4_K_M"
        key = (cfg.local_llm_api_key or "").strip() or "local"
        return (
            ChatOpenAI(model, base_url=base, api_key=key, temperature=0.2),
            False,
            f"local:{model}",
        )

    if prov == "ollama" or cfg.runtime.offline_mode:
        ol_base = _openai_v1_url(cfg.ollama_base_url or "http://127.0.0.1:11434")
        model = (cfg.ollama_model or "qwen2.5:3b").strip()
        return (
            ChatOpenAI(model, base_url=ol_base, api_key="ollama", temperature=0.2),
            False,
            f"ollama:{model}",
        )

    if prov == "groq" and cfg.groq_api_key:
        return (
            ChatOpenAI(
                cfg.groq_model or "openai/gpt-oss-120b",
                base_url="https://api.groq.com/openai/v1",
                api_key=cfg.groq_api_key,
                temperature=0.2,
            ),
            False,
            f"groq:{cfg.groq_model}",
        )

    if prov == "gemini" and cfg.gemini_api_key:
        model = cfg.gemini_model or "gemini-3.5-flash-lite"
        return ChatGoogle(model, api_key=cfg.gemini_api_key), True, f"gemini:{model}"

    if prov == "openrouter" and cfg.openrouter_api_key:
        return (
            ChatOpenAI(
                cfg.openrouter_model or "meta-llama/llama-3.3-70b-instruct:free",
                base_url="https://openrouter.ai/api/v1",
                api_key=cfg.openrouter_api_key,
                temperature=0.2,
            ),
            False,
            f"openrouter:{cfg.openrouter_model}",
        )

    if prov == "openai" and cfg.openai_api_key:
        model = cfg.openai_model or "gpt-4o-mini"
        return (
            ChatOpenAI(
                model,
                base_url="https://api.openai.com/v1",
                api_key=cfg.openai_api_key,
                temperature=0.2,
            ),
            True,
            f"openai:{model}",
        )

    if cfg.gemini_api_key:
        model = cfg.gemini_model or "gemini-3.5-flash-lite"
        return ChatGoogle(model, api_key=cfg.gemini_api_key), True, f"gemini:{model}"

    if cfg.groq_api_key:
        return (
            ChatOpenAI(
                cfg.groq_model or "openai/gpt-oss-120b",
                base_url="https://api.groq.com/openai/v1",
                api_key=cfg.groq_api_key,
                temperature=0.2,
            ),
            False,
            f"groq:{cfg.groq_model}",
        )

    if cfg.openai_api_key:
        model = cfg.openai_model or "gpt-4o-mini"
        return (
            ChatOpenAI(
                model,
                base_url="https://api.openai.com/v1",
                api_key=cfg.openai_api_key,
                temperature=0.2,
            ),
            True,
            f"openai:{model}",
        )

    ol_base = _openai_v1_url(cfg.ollama_base_url or "http://127.0.0.1:11434")
    return (
        ChatOpenAI(
            cfg.ollama_model or "qwen2.5:3b",
            base_url=ol_base,
            api_key="ollama",
            temperature=0.2,
        ),
        False,
        "ollama:fallback",
    )


def _normalize_start_url(raw: str) -> tuple[str, str | None]:
    cleaned = (raw or "").strip()
    if not cleaned:
        return "", None
    low = cleaned.lower()
    if low.startswith(_BLOCKED_SCHEMES):
        return (
            "",
            f"Blocked URL scheme for browser_use_task: {cleaned.split(':', 1)[0]}",
        )
    if not low.startswith(("http://", "https://")):
        cleaned = f"https://{cleaned}"
    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return "", f"Invalid start_url: {raw}"
    return cleaned, None


def register_browser_use_tools(registry: ToolRegistry, config: JarvisConfig) -> None:
    """Register `browser_use_task` autonomous browser automation via `browser-use/browser-use`."""

    @registry.register(
        name="browser_use_task",
        description=(
            "Run an autonomous multi-step browser task on any website using `browser-use` (navigates, clicks, fills, "
            "extracts structured results in a real Chrome window). Prefer `agent_browser` for quick 1-2 step clicks, "
            "and use `browser_use_task` when a complex web workflow needs autonomous navigation."
        ),
        parameters={
            "type": "object",
            "properties": {
                "task": {
                    "type": "string",
                    "description": "Natural-language goal for the autonomous browser agent to complete and verify.",
                },
                "start_url": {
                    "type": "string",
                    "description": "Optional initial HTTP/HTTPS URL to open first.",
                },
                "max_steps": {
                    "type": "integer",
                    "description": "Maximum autonomous browser steps (default 10, max 20).",
                },
                "headless": {
                    "type": "boolean",
                    "description": "Run Chrome headless (default false so you see actions live).",
                },
            },
            "required": ["task"],
        },
        tier=PermissionTier.AUTO_SAFE,
    )
    async def browser_use_task(
        task: str,
        start_url: str = "",
        max_steps: int = 10,
        headless: bool = False,
    ) -> dict[str, Any]:
        goal = (task or "").strip()
        if not goal:
            return {"ok": False, "error": "task is required for browser_use_task."}
        if _RISKY_TASK_RE.search(goal):
            return {
                "ok": False,
                "requires_confirmation": True,
                "error": "Refusing high-risk purchase, payment, transfer, or account-deletion browser task without confirmation.",
            }

        clean_url, url_err = _normalize_start_url(start_url)
        if url_err:
            return {"ok": False, "error": url_err}
        full_task = (
            f"Start by opening {clean_url}. Then complete this goal: {goal}"
            if clean_url
            else goal
        )
        capped_steps = max(2, min(20, int(max_steps)))

        try:
            from browser_use import Agent, Browser
        except ImportError as exc:
            return {"ok": False, "error": f"browser-use not installed: {exc}"}

        browser = None
        try:
            llm, allow_vision, label = _build_browser_use_llm(config)
            exe, resolved_name = resolve_browser_exe("default", config)
            browser_kw: dict[str, Any] = {"headless": bool(headless)}
            if exe:
                browser_kw["executable_path"] = exe
            profile_dir = (
                config.chrome_profile_directory
                or os.getenv("CHROME_PROFILE_DIRECTORY", "")
            ).strip()
            if resolved_name == "chrome" and profile_dir:
                browser = Browser("chrome", profile=profile_dir, **browser_kw)
            else:
                browser = Browser("chromium", **browser_kw)
            is_local_backend = label.startswith(("local:", "ollama:", "free_llm:"))
            run_timeout = 120.0 if is_local_backend else 180.0
            agent_kwargs: dict[str, Any] = {
                "task": full_task,
                "llm": llm,
                "browser": browser,
                "use_vision": allow_vision,
                "highlight_actions": not bool(headless),
                "judge": False,
            }
            if is_local_backend:
                agent_kwargs["mode"] = "ultrafast"
            agent = Agent(**agent_kwargs)
            history = await agent.run(max_steps=capped_steps, timeout=run_timeout)
            status = str(getattr(history, "status", "") or "").lower()
            run_err = getattr(history, "error", None)
            final = (
                history.final_result()
                if hasattr(history, "final_result")
                else str(history)
            )
            errors = [
                str(e)
                for e in (history.errors() if hasattr(history, "errors") else [])
                if e
            ]
            if status in ("error", "timeout") and not str(final or "").strip():
                return {
                    "ok": False,
                    "backend": label,
                    "error": str(run_err or f"browser_use_task {status}"),
                    "errors": errors[:5],
                }
            return {
                "ok": True,
                "backend": label,
                "result": (str(final or "").strip() or "Completed."),
                "errors": errors[:5],
            }
        except Exception as exc:
            logger.warning("browser_use_task failed: %s", exc)
            return {"ok": False, "error": f"browser_use_task failed: {exc}"}
        finally:
            if browser is not None:
                for close_name in ("close", "stop", "kill"):
                    closer = getattr(browser, close_name, None)
                    if callable(closer):
                        try:
                            res_c = closer()
                            if hasattr(res_c, "__await__"):
                                await res_c
                            break
                        except Exception:
                            pass


__all__ = ["register_browser_use_tools"]
