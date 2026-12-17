"""Live Web Search, Webpage Reader, and Real-Time Weather tools."""

from __future__ import annotations

import asyncio
import html
import re
import xml.etree.ElementTree as ET
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

import httpx

from openjarvis.win32_hands.permissions import PermissionTier, ToolRegistry

_NEWS_QUERY_RE = re.compile(
    r"\b(?:news|headlines|latest|breaking|today|current|articles|updates?|trending|score|weather|election|budget)\b",
    re.I,
)

_WMO_WEATHER_CODES: dict[int, str] = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Foggy",
    48: "Depositing rime fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    61: "Slight rain",
    63: "Moderate rain",
    65: "Heavy rain",
    71: "Slight snow",
    73: "Moderate snow",
    75: "Heavy snow",
    80: "Rain showers",
    81: "Moderate rain showers",
    82: "Heavy rain showers",
    95: "Thunderstorm",
}


def _unwrap_search_url(raw_url: str) -> str:
    """Normalize search result links and decode DuckDuckGo ``uddg`` redirect URLs."""
    url = (raw_url or "").strip()
    if not url:
        return ""
    if url.startswith("//"):
        url = f"https:{url}"
    parsed = urlparse(url)
    if "duckduckgo.com" in parsed.netloc and parsed.path.startswith("/l/"):
        uddg = parse_qs(parsed.query).get("uddg")
        if uddg and uddg[0]:
            url = unquote(uddg[0])
            parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return ""
    return url


def _parse_soup(raw_html: str) -> Any:
    from bs4 import BeautifulSoup

    return BeautifulSoup(raw_html, "html.parser")


def _clean_snippet(raw_text: str) -> str:
    txt = html.unescape(raw_text or "")
    if "<" in txt and ">" in txt:
        txt = _parse_soup(txt).get_text(" ", strip=True)
    return re.sub(r"\s+", " ", txt).strip()[:400]


def _search_rss_sync(
    query: str, limit: int, *, news_preferred: bool
) -> list[dict[str, str]]:
    """Query open Google News / Bing Search RSS feeds as a resilient non-bot-gated fallback."""
    endpoints: list[tuple[str, dict[str, str]]] = [
        ("https://www.bing.com/search", {"q": query, "format": "rss"}),
        (
            "https://news.google.com/rss/search",
            {"q": query, "hl": "en-IN", "gl": "IN", "ceid": "IN:en"},
        ),
    ]
    if news_preferred:
        endpoints.reverse()

    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
    }
    results: list[dict[str, str]] = []
    seen_urls: set[str] = set()
    for endpoint, params in endpoints:
        try:
            r = httpx.get(
                endpoint,
                params=params,
                headers=headers,
                timeout=8.0,
                follow_redirects=True,
            )
            if r.status_code != 200 or "<item" not in r.text:
                continue
            root = ET.fromstring(r.text)
            for item in root.findall(".//item"):
                link = _unwrap_search_url(item.findtext("link") or "")
                title = _clean_snippet(item.findtext("title") or "")
                desc = _clean_snippet(item.findtext("description") or "")
                if not link or not title or link in seen_urls:
                    continue
                seen_urls.add(link)
                results.append({"title": title, "url": link, "snippet": desc})
                if len(results) >= limit:
                    return results
        except Exception:
            continue
    return results


def _search_ddg_sync(query: str, limit: int = 5) -> list[dict[str, str]]:
    capped = max(1, min(10, int(limit)))
    news_preferred = bool(_NEWS_QUERY_RE.search(query))

    ddgs_cls: Any = None
    try:
        from ddgs import DDGS as _DDGS

        ddgs_cls = _DDGS
    except ImportError:
        try:
            from duckduckgo_search import (
                DDGS as _LegacyDDGS,  # type: ignore[import-not-found]
            )

            ddgs_cls = _LegacyDDGS
        except ImportError:
            ddgs_cls = None

    collected: list[dict[str, str]] = []
    seen_urls: set[str] = set()
    if ddgs_cls is not None:
        search_modes = ("news", "text") if news_preferred else ("text", "news")
        for mode in search_modes:
            if len(collected) >= capped:
                break
            try:
                with ddgs_cls(timeout=6) as ddgs:
                    items = (
                        list(ddgs.news(query, max_results=capped))
                        if mode == "news"
                        else list(ddgs.text(query, max_results=capped))
                    )
                for it in items:
                    clean_url = _unwrap_search_url(
                        str(it.get("href") or it.get("url") or "")
                    )
                    if not clean_url or clean_url in seen_urls:
                        continue
                    seen_urls.add(clean_url)
                    collected.append(
                        {
                            "title": _clean_snippet(str(it.get("title", ""))),
                            "url": clean_url,
                            "snippet": _clean_snippet(
                                str(it.get("body") or it.get("snippet") or "")
                            ),
                        }
                    )
                    if len(collected) >= capped:
                        return collected
            except Exception:
                continue

    for hit in _search_rss_sync(query, capped, news_preferred=news_preferred):
        if hit["url"] not in seen_urls:
            seen_urls.add(hit["url"])
            collected.append(hit)
            if len(collected) >= capped:
                return collected

    if collected:
        return collected

    try:
        r = httpx.get(
            "https://html.duckduckgo.com/html/",
            params={"q": query},
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"},
            timeout=10.0,
            follow_redirects=True,
        )
        if r.status_code == 200:
            soup = _parse_soup(r.text)
            for block in soup.select(".result")[:capped]:
                a_tag = block.select_one(".result__a")
                snip = block.select_one(".result__snippet")
                if not a_tag:
                    continue
                clean_url = _unwrap_search_url(str(a_tag.get("href", "")))
                if not clean_url or clean_url in seen_urls:
                    continue
                seen_urls.add(clean_url)
                collected.append(
                    {
                        "title": _clean_snippet(a_tag.get_text(" ", strip=True)),
                        "url": clean_url,
                        "snippet": _clean_snippet(
                            snip.get_text(" ", strip=True) if snip else ""
                        ),
                    }
                )
    except Exception:
        pass
    return collected


async def search_ddg_items(query: str, limit: int = 5) -> list[dict[str, str]]:
    return await asyncio.to_thread(_search_ddg_sync, query, limit)


def _extract_readable_html(html_text: str, max_chars: int = 8000) -> str:
    raw_html = html_text or ""
    if raw_html.strip():
        try:
            import trafilatura

            extracted = trafilatura.extract(
                raw_html, include_comments=False, include_tables=True
            )
            if extracted and extracted.strip():
                return re.sub(r"\s+", " ", extracted).strip()[:max_chars]
        except Exception:
            pass
    soup = _parse_soup(raw_html)
    for tag in soup(
        ["script", "style", "noscript", "nav", "footer", "header", "aside"]
    ):
        tag.decompose()
    return re.sub(r"\s+", " ", soup.get_text(" ", strip=True))[:max_chars]


async def _fetch_clean_excerpt(
    client: httpx.AsyncClient, hit: dict[str, str], max_chars: int = 2000
) -> dict[str, str]:
    url = hit.get("url", "")
    try:
        resp = await client.get(url, timeout=7.5)
        resp.raise_for_status()
        prose = _extract_readable_html(resp.text, max_chars=max_chars)
        return {
            "title": hit.get("title", ""),
            "url": url,
            "excerpt": prose or hit.get("snippet", ""),
        }
    except Exception:
        return {
            "title": hit.get("title", ""),
            "url": url,
            "excerpt": hit.get("snippet", ""),
        }


def register_web_tools(registry: ToolRegistry) -> None:
    """Register zero-key live web search, parallel research synthesizer, page reader, and weather tools."""

    @registry.register(
        name="web_search",
        description="Quickly search the live web or news for links, current facts, or headlines.",
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query."},
                "max_results": {
                    "type": "integer",
                    "description": "Number of results to return (default 5, max 10).",
                },
            },
            "required": ["query"],
        },
        tier=PermissionTier.AUTO_READ,
    )
    def web_search(query: str, max_results: int = 5) -> dict[str, Any]:
        return {"query": query, "results": _search_ddg_sync(query, max_results)}

    @registry.register(
        name="deep_web_research",
        description=(
            "Search the web and read the top 3 full pages IN PARALLEL (~0.6s) to give an accurate, synthesized expert answer."
        ),
        parameters={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Research or technical question to investigate.",
                },
                "max_sources": {
                    "type": "integer",
                    "description": "Number of top pages to read concurrently (default 3, max 4).",
                },
            },
            "required": ["query"],
        },
        tier=PermissionTier.AUTO_READ,
    )
    async def deep_web_research(query: str, max_sources: int = 3) -> dict[str, Any]:
        count = max(1, min(4, int(max_sources)))
        hits = await search_ddg_items(query, limit=count)
        if not hits:
            return {"query": query, "sources": []}
        async with httpx.AsyncClient(
            follow_redirects=True,
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"},
        ) as client:
            sources = await asyncio.gather(
                *(_fetch_clean_excerpt(client, h) for h in hits)
            )
        return {"query": query, "sources": list(sources)}

    @registry.register(
        name="read_webpage",
        description="Fetch a URL and extract its clean readable article/page text.",
        parameters={
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "Full HTTP/HTTPS URL to read.",
                },
            },
            "required": ["url"],
        },
        tier=PermissionTier.AUTO_READ,
    )
    async def read_webpage(url: str) -> dict[str, Any]:
        target_url = (url or "").strip()
        if not target_url:
            return {"ok": False, "error": "URL is required."}
        if "://" not in target_url:
            target_url = f"https://{target_url}"
        scheme = target_url.split("://", 1)[0].lower()
        if scheme not in ("http", "https"):
            return {
                "ok": False,
                "error": f"Unsupported URL scheme '{scheme}'; only http/https allowed.",
            }

        async with httpx.AsyncClient(
            timeout=20.0,
            follow_redirects=True,
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"},
        ) as client:
            resp = await client.get(target_url)
            resp.raise_for_status()

        soup = _parse_soup(resp.text)
        title = soup.title.get_text(strip=True) if soup.title else target_url
        text = _extract_readable_html(resp.text, max_chars=8000)
        return {"url": target_url, "title": title, "content": text}

    @registry.register(
        name="get_weather",
        description="Get live current weather and high/low forecast for a city (or current IP location if city is omitted).",
        parameters={
            "type": "object",
            "properties": {
                "city": {
                    "type": "string",
                    "description": "City name (e.g., 'Bengaluru', 'Mumbai', 'London'). Leave empty to auto-detect location.",
                },
            },
        },
        tier=PermissionTier.AUTO_READ,
    )
    async def get_weather(city: str = "") -> dict[str, Any]:
        async with httpx.AsyncClient(timeout=15.0) as client:
            target_city = city.strip()
            lat: float | None = None
            lon: float | None = None
            resolved_name = target_city

            if not target_city:
                ip_resp = await client.get("https://ipapi.co/json/")
                if ip_resp.status_code == 200:
                    ip_data = ip_resp.json()
                    lat = ip_data.get("latitude")
                    lon = ip_data.get("longitude")
                    resolved_name = f"{ip_data.get('city', '')}, {ip_data.get('country_name', '')}".strip(
                        ", "
                    )

            if lat is None or lon is None:
                search_name = target_city or "New Delhi"
                geo_resp = await client.get(
                    "https://geocoding-api.open-meteo.com/v1/search",
                    params={
                        "name": search_name,
                        "count": 1,
                        "language": "en",
                        "format": "json",
                    },
                )
                geo_resp.raise_for_status()
                results = geo_resp.json().get("results") or []
                if not results:
                    return {
                        "ok": False,
                        "error": f"Could not find coordinates for '{search_name}'.",
                    }
                top = results[0]
                lat = top["latitude"]
                lon = top["longitude"]
                resolved_name = f"{top.get('name')}, {top.get('country', '')}".strip(
                    ", "
                )

            wx_resp = await client.get(
                "https://api.open-meteo.com/v1/forecast",
                params={
                    "latitude": lat,
                    "longitude": lon,
                    "current": "temperature_2m,relative_humidity_2m,apparent_temperature,weather_code,wind_speed_10m",
                    "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max",
                    "timezone": "auto",
                    "forecast_days": 2,
                },
            )
            wx_resp.raise_for_status()
            wx = wx_resp.json()

        cur = wx.get("current", {})
        daily = wx.get("daily", {})
        code = int(cur.get("weather_code", 0))
        return {
            "location": resolved_name,
            "condition": _WMO_WEATHER_CODES.get(code, f"Code {code}"),
            "temperature_c": cur.get("temperature_2m"),
            "feels_like_c": cur.get("apparent_temperature"),
            "humidity_percent": cur.get("relative_humidity_2m"),
            "wind_kmh": cur.get("wind_speed_10m"),
            "today_high_c": (daily.get("temperature_2m_max") or [None])[0],
            "today_low_c": (daily.get("temperature_2m_min") or [None])[0],
            "rain_chance_percent": (
                daily.get("precipitation_probability_max") or [None]
            )[0],
        }
