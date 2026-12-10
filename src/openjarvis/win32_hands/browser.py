"""Smart Browser & YouTube Picker (Google Chrome default) + Playwright Deep Page Automation."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import subprocess
from pathlib import Path
from typing import Any
from urllib.parse import quote_plus

import httpx

from openjarvis.win32_hands.config import BROWSER_PROFILE_DIR, JarvisConfig
from openjarvis.win32_hands.permissions import PermissionTier, ToolRegistry, ToolResult

logger = logging.getLogger("jarvis.browser")

_BROWSER_PATHS: dict[str, list[str]] = {
    "chrome": [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        os.path.expandvars(r"%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe"),
    ],
    "brave": [
        r"C:\Program Files\BraveSoftware\Brave-Browser\Application\brave.exe",
    ],
    "edge": [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ],
}

_COMMON_SITES: dict[str, str] = {
    "youtube": "https://www.youtube.com",
    "google": "https://www.google.com",
    "gemini": "https://gemini.google.com",
    "gmail": "https://mail.google.com",
    "github": "https://github.com",
    "chatgpt": "https://chatgpt.com",
    "spotify": "https://open.spotify.com",
    "whatsapp": "https://web.whatsapp.com",
    "linkedin": "https://www.linkedin.com",
    "reddit": "https://www.reddit.com",
    "leetcode": "https://leetcode.com",
}

_YT_VIDEO_RE = re.compile(
    r'"videoRenderer":\{"videoId":"([A-Za-z0-9_-]{11})".*?"title":\{"runs":\[\{"text":"((?:\\.|[^"\\])+)"'
)


def resolve_browser_exe(
    preference: str, config: JarvisConfig
) -> tuple[str | None, str]:
    """Resolve user browser name ('google'/'chrome', 'brave', 'edge', or 'default') to an executable."""
    pref = (preference or "").strip().lower()
    if pref in ("", "default", "auto"):
        pref = (config.default_browser or "chrome").strip().lower()
    if pref in ("google", "google chrome"):
        pref = "chrome"
    elif pref in ("microsoft edge", "msedge"):
        pref = "edge"

    order = [pref, *[k for k in ("chrome", "brave", "edge") if k != pref]]
    for name in order:
        candidates = list(_BROWSER_PATHS.get(name, []))
        if name == "brave" and config.brave_executable:
            candidates.insert(0, config.brave_executable)
        for p in candidates:
            if p and Path(p).exists():
                return p, name
    return None, pref


def launch_in_browser(url: str, browser: str, config: JarvisConfig) -> dict[str, Any]:
    """Open `url` directly inside the user's chosen real browser (Google Chrome by default) in <50ms."""
    cleaned = url.strip()
    target = (
        _COMMON_SITES[cleaned.lower()]
        if cleaned.lower() in _COMMON_SITES
        else cleaned
        if cleaned.startswith(("http://", "https://"))
        else f"https://{cleaned}"
    )
    exe, resolved_name = resolve_browser_exe(browser, config)
    if exe:
        cmd = [exe]
        profile_dir = (
            config.chrome_profile_directory or os.getenv("CHROME_PROFILE_DIRECTORY", "")
        ).strip()
        if resolved_name == "chrome" and profile_dir:
            cmd.append(f"--profile-directory={profile_dir}")
        cmd.append(target)
        subprocess.Popen(cmd, shell=False)  # noqa: S603
        res: dict[str, Any] = {"ok": True, "browser": resolved_name, "url": target}
        if resolved_name == "chrome" and profile_dir:
            res["profile_directory"] = profile_dir
        return res
    os.startfile(target)  # noqa: S606
    return {"ok": True, "browser": "system_default", "url": target}


async def resolve_youtube_videos(
    query: str, max_results: int = 5
) -> list[tuple[str, str]]:
    """Return top `(video_id, title)` matches from YouTube in ~0.35s without browser DOM wait."""
    try:
        async with httpx.AsyncClient(
            timeout=10.0,
            follow_redirects=True,
            headers={
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
                "Accept-Language": "en-US,en;q=0.9",
            },
        ) as client:
            resp = await client.get(
                "https://www.youtube.com/results",
                params={"search_query": query},
            )
            resp.raise_for_status()

        seen: set[str] = set()
        items: list[tuple[str, str]] = []
        for match in _YT_VIDEO_RE.finditer(resp.text):
            vid = match.group(1)
            if vid in seen:
                continue
            seen.add(vid)
            raw_title = match.group(2)
            try:
                title = json.loads(f'"{raw_title}"')
            except Exception:
                title = raw_title
            items.append((vid, title))
            if len(items) >= max_results:
                break
        return items
    except Exception as exc:
        logger.debug("Fast YouTube resolve fallback (%s)", exc)
        return []


async def resolve_top_youtube_video(query: str) -> tuple[str, str] | None:
    """Resolve the #1 YouTube `(video_id, title)` match."""
    videos = await resolve_youtube_videos(query, max_results=1)
    return videos[0] if videos else None


class BraveController:
    """Playwright persistent controller for deep DOM inspection & form interaction when needed."""

    def __init__(self, config: JarvisConfig) -> None:
        self.config = config
        self._playwright = None
        self._context = None
        self._lock: asyncio.Lock | None = None

    def _get_lock(self) -> asyncio.Lock:
        if self._lock is None:
            self._lock = asyncio.Lock()
        return self._lock

    def _resolve_executable(self) -> str | None:
        exe, _ = resolve_browser_exe(self.config.default_browser, self.config)
        return exe

    async def ensure_page(self):
        async with self._get_lock():
            if self._context is not None:
                try:
                    pages = [p for p in self._context.pages if not p.is_closed()]
                    if pages:
                        return pages[-1]
                    return await self._context.new_page()
                except Exception:
                    try:
                        await self._context.close()
                    except Exception:
                        pass
                    self._context = None

            from playwright.async_api import async_playwright

            if self._playwright is None:
                self._playwright = await async_playwright().start()

            exe = self._resolve_executable()
            BROWSER_PROFILE_DIR.mkdir(parents=True, exist_ok=True)
            launch_kwargs: dict[str, Any] = {
                "user_data_dir": str(BROWSER_PROFILE_DIR),
                "headless": False,
                "no_viewport": True,
                "args": ["--disable-blink-features=AutomationControlled"],
            }
            if exe:
                launch_kwargs["executable_path"] = exe

            self._context = await self._playwright.chromium.launch_persistent_context(
                **launch_kwargs
            )
            return (
                self._context.pages[0]
                if self._context.pages
                else await self._context.new_page()
            )

    async def close(self) -> None:
        if self._context is not None:
            try:
                await self._context.close()
            except Exception:
                pass
            self._context = None
        if self._playwright is not None:
            try:
                await self._playwright.stop()
            except Exception:
                pass
            self._playwright = None


def register_browser_tools(
    registry: ToolRegistry,
    controller: BraveController,
    *,
    chrome_hub: Any | None = None,
    tracker: Any | None = None,
) -> None:
    """Register 1-step Google Chrome / multi-browser launchers (reusing active tab by default) plus Playwright tools."""
    cfg = controller.config

    async def _open_in_current_or_new_tab(
        url: str, browser: str = "default", *, new_tab: bool = False
    ) -> dict[str, Any]:
        cleaned = (url or "").strip()
        target = (
            _COMMON_SITES[cleaned.lower()]
            if cleaned.lower() in _COMMON_SITES
            else cleaned
            if cleaned.startswith(("http://", "https://"))
            else f"https://{cleaned}"
        )
        pref = (browser or "default").strip().lower()
        if pref in ("", "default", "auto"):
            pref = (cfg.default_browser or "chrome").strip().lower()
        is_chrome = pref in ("chrome", "google", "google chrome")

        if not new_tab and is_chrome:
            if chrome_hub is not None and getattr(chrome_hub, "is_connected", False):
                res = await chrome_hub.call(
                    "navigate_tab",
                    {"url": target, "tab_query": "active", "new_tab": False},
                )
                if isinstance(res, dict) and res.get("ok"):
                    return {
                        **res,
                        "ok": True,
                        "browser": "chrome",
                        "url": target,
                        "reused_tab": True,
                        "via": "chrome_extension",
                    }
            try:
                from openjarvis.win32_hands.chrome_bridge import (
                    navigate_active_chrome_tab_win32,
                )

                reused = await asyncio.to_thread(
                    navigate_active_chrome_tab_win32, target, tracker
                )
                if isinstance(reused, dict) and reused.get("ok"):
                    return reused
            except Exception:
                pass

        return launch_in_browser(target, browser, cfg)

    @registry.register(
        name="open_url",
        description=(
            "Open a website URL or search URL directly inside the user's CURRENT active Chrome tab by default "
            "(set new_tab=true ONLY when explicitly asked to open in a new tab)."
        ),
        parameters={
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "Site keyword or HTTP/HTTPS URL (e.g. 'youtube', 'https://www.google.com/search?q=antigravity').",
                },
                "browser": {
                    "type": "string",
                    "enum": ["default", "chrome", "brave", "edge"],
                    "description": "Target browser ('default' or 'chrome' uses Google Chrome).",
                },
                "new_tab": {
                    "type": "boolean",
                    "description": "False (default) reuses the active tab; set true ONLY if user asks for a new tab.",
                },
            },
            "required": ["url"],
        },
        tier=PermissionTier.AUTO_SAFE,
    )
    async def open_url(
        url: str, browser: str = "default", new_tab: bool = False
    ) -> dict[str, Any]:
        cleaned = (url or "").strip()
        if not cleaned:
            return {"ok": False, "error": "url is required for open_url."}
        return await _open_in_current_or_new_tab(
            cleaned, browser, new_tab=bool(new_tab)
        )

    @registry.register(
        name="smart_open_web_or_youtube",
        description=(
            "Primary 1-step web & YouTube launcher reusing the user's CURRENT active Google Chrome tab by default "
            "(pass new_tab=true ONLY if asked to open a new tab; pass browser='brave' or 'edge' ONLY if explicitly asked). "
            "Modes: 'direct_url' navigates current tab to URL; 'youtube_search' shows YouTube search results "
            "WITHOUT auto-playing; 'youtube' finds & plays the #1 or Nth video immediately; 'web_search_open' opens a match; "
            "'google_search' opens Google search results."
        ),
        parameters={
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": [
                        "direct_url",
                        "youtube",
                        "youtube_search",
                        "web_search_open",
                        "google_search",
                    ],
                    "description": "Action mode ('youtube_search' shows search results; 'youtube' plays a video).",
                },
                "query_or_url": {
                    "type": "string",
                    "description": "URL/site name (e.g. 'youtube.com'), YouTube song/topic, or search query.",
                },
                "pick_rank": {
                    "type": "integer",
                    "description": "Which result to select & open (1 = top match, 2 = 2nd result, etc., max 5).",
                },
                "browser": {
                    "type": "string",
                    "enum": ["default", "chrome", "brave", "edge"],
                    "description": "Target browser ('default' uses Google Chrome; map 'in Google' -> 'chrome').",
                },
                "new_tab": {
                    "type": "boolean",
                    "description": "False (default) navigates the current active tab; true opens a new tab.",
                },
            },
            "required": ["mode", "query_or_url"],
        },
        tier=PermissionTier.AUTO_SAFE,
    )
    async def smart_open_web_or_youtube(
        mode: str,
        query_or_url: str,
        pick_rank: int = 1,
        browser: str = "default",
        new_tab: bool = False,
    ) -> dict[str, Any]:
        rank = max(1, min(5, int(pick_rank or 1)))
        q = query_or_url.strip()
        nt = bool(new_tab)

        if mode == "direct_url":
            return await _open_in_current_or_new_tab(q, browser, new_tab=nt)

        if mode == "google_search":
            g_url = f"https://www.google.com/search?q={quote_plus(q)}"
            res = await _open_in_current_or_new_tab(g_url, browser, new_tab=nt)
            return {**res, "mode": "google_search", "query": q}

        if mode == "youtube_search":
            search_url = f"https://www.youtube.com/results?search_query={quote_plus(q)}"
            res = await _open_in_current_or_new_tab(search_url, browser, new_tab=nt)
            return {
                **res,
                "mode": "youtube_search",
                "status": "opened_search",
                "query": q,
            }

        if mode == "youtube":
            videos = await resolve_youtube_videos(q, max_results=max(rank, 3))
            if videos:
                chosen_idx = min(rank - 1, len(videos) - 1)
                vid, title = videos[chosen_idx]
                watch_url = f"https://www.youtube.com/watch?v={vid}"
                res = await _open_in_current_or_new_tab(watch_url, browser, new_tab=nt)
                return {
                    **res,
                    "status": "playing",
                    "picked_rank": chosen_idx + 1,
                    "video_title": title,
                    "alternatives": [t for _, t in videos[:3]],
                }
            fallback_yt = (
                f"https://www.youtube.com/results?search_query={quote_plus(q)}"
            )
            res = await _open_in_current_or_new_tab(fallback_yt, browser, new_tab=nt)
            return {**res, "status": "opened_search", "query": q}

        # mode == "web_search_open"
        from openjarvis.win32_hands.web_info import search_ddg_items

        hits = await search_ddg_items(q, limit=max(rank, 4))
        if hits:
            chosen_idx = min(rank - 1, len(hits) - 1)
            picked = hits[chosen_idx]
            res = await _open_in_current_or_new_tab(picked["url"], browser, new_tab=nt)
            return {
                **res,
                "status": "opened_match",
                "picked_rank": chosen_idx + 1,
                "title": picked["title"],
            }
        g_url = f"https://www.google.com/search?q={quote_plus(q)}"
        return await _open_in_current_or_new_tab(g_url, browser, new_tab=nt)

    @registry.register(
        name="browser_navigate_url",
        description="Navigate the Playwright automation tab to an http/https URL so browser_inspect_page/browser_interact operate on it.",
        parameters={
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "Destination http/https URL."},
            },
            "required": ["url"],
        },
        tier=PermissionTier.AUTO_SAFE,
    )
    async def browser_navigate_url(url: str) -> dict[str, Any]:
        clean = (url or "").strip()
        if not clean:
            return {"ok": False, "error": "URL is required."}
        if not clean.lower().startswith(("http://", "https://")):
            clean = f"https://{clean}"
        page = await controller.ensure_page()
        await page.goto(clean, wait_until="domcontentloaded", timeout=20000)
        return {"ok": True, "url": page.url, "title": await page.title()}

    @registry.register(
        name="browser_inspect_page",
        description="Inspect the automation browser tab (optionally navigating to `url` first): returns URL, title, interactive elements, and screenshot.",
        parameters={
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "Optional URL to navigate to before inspecting.",
                },
            },
        },
        tier=PermissionTier.AUTO_READ,
    )
    async def browser_inspect_page(url: str = "") -> ToolResult:
        page = await controller.ensure_page()
        if url and url.strip():
            clean = url.strip()
            if not clean.lower().startswith(("http://", "https://")):
                clean = f"https://{clean}"
            await page.goto(clean, wait_until="domcontentloaded", timeout=20000)
        png_bytes = await page.screenshot(type="png", full_page=False)
        elements = await page.evaluate(
            """() => {
                const nodes = Array.from(document.querySelectorAll('a, button, input, textarea, select, [role="button"]'));
                return nodes.slice(0, 35).map(el => ({
                    tag: el.tagName.toLowerCase(),
                    text: (el.innerText || el.value || el.placeholder || el.getAttribute('aria-label') || '').trim().slice(0, 70),
                    id: el.id || undefined,
                    name: el.getAttribute('name') || undefined
                })).filter(x => x.text || x.id || x.name);
            }"""
        )
        return ToolResult(
            output={
                "url": page.url,
                "title": await page.title(),
                "interactive_elements": elements,
            },
            image_bytes=png_bytes,
            image_mime="image/png",
        )

    @registry.register(
        name="browser_interact",
        description="Click a link/button or fill an input inside the Playwright automation tab.",
        parameters={
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["click_text", "click_selector", "fill_selector"],
                    "description": "Interaction mode.",
                },
                "target": {
                    "type": "string",
                    "description": "Visible text or CSS selector.",
                },
                "value": {
                    "type": "string",
                    "description": "Text to fill when action='fill_selector'.",
                },
            },
            "required": ["action", "target"],
        },
        tier=PermissionTier.AUTO_SAFE,
    )
    async def browser_interact(
        action: str, target: str, value: str = ""
    ) -> dict[str, Any]:
        page = await controller.ensure_page()
        if action == "click_text":
            await page.get_by_text(target, exact=False).first.click(timeout=8000)
        elif action == "click_selector":
            await page.locator(target).first.click(timeout=8000)
        elif action == "fill_selector":
            await page.locator(target).first.fill(value, timeout=8000)
        return {"status": "done", "action": action, "target": target, "url": page.url}

    @registry.register(
        name="browser_submit_form",
        description="Submit a web form or checkout button in the automation tab (requires user confirmation).",
        parameters={
            "type": "object",
            "properties": {
                "button_text_or_selector": {
                    "type": "string",
                    "description": "Submit button text or CSS selector.",
                },
                "description": {
                    "type": "string",
                    "description": "Summary of what submitting this form does.",
                },
            },
            "required": ["button_text_or_selector", "description"],
        },
        tier=PermissionTier.CONFIRM,
        summary_fn=lambda a: (
            f"Submit Web Form: {a.get('description', a.get('button_text_or_selector'))}"
        ),
    )
    async def browser_submit_form(
        button_text_or_selector: str, description: str
    ) -> dict[str, Any]:
        page = await controller.ensure_page()
        loc = page.locator(button_text_or_selector)
        if await loc.count() > 0:
            await loc.first.click(timeout=8000)
        else:
            await page.get_by_role("button", name=button_text_or_selector).first.click(
                timeout=8000
            )
        return {"status": "submitted", "description": description, "url": page.url}
