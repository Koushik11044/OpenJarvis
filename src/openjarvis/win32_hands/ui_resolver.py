"""Semantic @"target" UI resolver bridging Windows UIAutomation & Freefall's ordinal/role matcher."""

from __future__ import annotations

import ctypes
import logging
import re
from typing import Any

from freefall.live.agent import diff_box
from freefall.live.resolve import match_ax

from openjarvis.win32_hands.desktop_agent import (
    ExternalWindowTracker,
    _find_window_by_query,
    _get_hwnd_title,
    ensure_per_monitor_dpi_aware,
)

logger = logging.getLogger("jarvis.ui_resolver")

_UIA_TO_AX_ROLE: dict[int, str] = {
    50000: "AXButton",
    50002: "AXCheckBox",
    50003: "AXComboBox",
    50004: "AXTextField",
    50005: "AXLink",
    50007: "AXRow",
    50011: "AXMenuItem",
    50013: "AXRadioButton",
    50019: "AXTab",
    50020: "AXStaticText",
    50030: "AXTextArea",
}

_SECRET_LABEL_RE = re.compile(
    r"(?:\bsk-|gh[pousr]_|xox[baprs]-|password|passcode|otp\b|api[ _-]?key|verification code)",
    re.I,
)


def _scrub_label(text: str) -> str:
    clean = " ".join((text or "").split()).strip()
    if not clean or len(clean) > 120 or _SECRET_LABEL_RE.search(clean):
        return ""
    return clean


def resolve_window_hwnd(
    window_query: str = "active",
    tracker: ExternalWindowTracker | None = None,
) -> tuple[int, str]:
    q = (window_query or "active").strip()
    if q and q.lower() not in ("active", "current"):
        hwnd, title = _find_window_by_query(q)
        if hwnd:
            return hwnd, title
    if tracker is not None:
        try:
            tracker._sample_once()
        except Exception:
            pass
        if tracker.last_hwnd:
            return tracker.last_hwnd, tracker.last_title
    try:
        fg = int(ctypes.windll.user32.GetForegroundWindow() or 0)
        return fg, _get_hwnd_title(fg)
    except Exception:
        return 0, ""


def collect_uia_candidates_sync(
    hwnd: int, *, max_items: int = 80, max_depth: int = 6
) -> list[dict[str, Any]]:
    """Collect visible, non-password UIA elements formatted for `freefall.live.resolve.match_ax`."""
    if not hwnd:
        return []
    ensure_per_monitor_dpi_aware()
    try:
        import comtypes
        import comtypes.client

        comtypes.CoInitialize()
        try:
            uia_mod = comtypes.client.GetModule("UIAutomationCore.dll")
            uia = comtypes.client.CreateObject(
                uia_mod.CUIAutomation, interface=uia_mod.IUIAutomation
            )
            root = uia.ElementFromHandle(int(hwnd))
            if not root:
                return []
            walker = uia.ControlViewWalker
            out: list[dict[str, Any]] = []

            def _visit(el: Any, depth: int) -> None:
                if depth > max_depth or len(out) >= max_items or el is None:
                    return
                try:
                    if bool(getattr(el, "CurrentIsPassword", False)):
                        return
                    if bool(getattr(el, "CurrentIsOffscreen", False)):
                        return
                    ctype = int(el.CurrentControlType or 0)
                    role = _UIA_TO_AX_ROLE.get(ctype)
                    name = _scrub_label(getattr(el, "CurrentName", "") or "")
                    aid = _scrub_label(getattr(el, "CurrentAutomationId", "") or "")
                    if role and (name or aid):
                        rect = el.CurrentBoundingRectangle
                        bw = int(rect.right - rect.left)
                        bh = int(rect.bottom - rect.top)
                        if bw >= 4 and bh >= 4:
                            bx = int(rect.left)
                            by = int(rect.top)
                            out.append(
                                {
                                    "role": role,
                                    "title": name,
                                    "label": name or aid,
                                    "id": aid,
                                    "x": bx,
                                    "y": by,
                                    "w": bw,
                                    "h": bh,
                                    "cx": bx + bw // 2,
                                    "cy": by + bh // 2,
                                    "hwnd": int(hwnd),
                                }
                            )
                except Exception:
                    pass
                try:
                    ch = walker.GetFirstChildElement(el)
                    while ch is not None and len(out) < max_items:
                        _visit(ch, depth + 1)
                        ch = walker.GetNextSiblingElement(ch)
                except Exception:
                    pass

            _visit(root, 0)
            return out
        finally:
            comtypes.CoUninitialize()
    except Exception as exc:
        logger.debug("UIA candidate scan skipped: %s", exc)
        return []


def resolve_ui_target(
    target_desc: str,
    *,
    window_query: str = "active",
    hwnd: int | None = None,
    tracker: ExternalWindowTracker | None = None,
    candidates: list[dict[str, Any]] | None = None,
    ocr_fallback: bool = True,
) -> dict[str, Any] | None:
    """Locate a UI element using Freefall's `match_ax` over Windows UIA, then offline OCR."""
    needle = (target_desc or "").strip()
    if not needle:
        return None
    if hwnd is None:
        hwnd, _ = resolve_window_hwnd(window_query, tracker)

    pool = (
        candidates
        if candidates is not None
        else collect_uia_candidates_sync(int(hwnd or 0))
    )
    if pool:
        hit = match_ax(needle, pool)
        if hit is not None:
            cand, score = hit
            bx = int(cand.get("x", 0))
            by = int(cand.get("y", 0))
            bw = max(8, int(cand.get("w", 40)))
            bh = max(8, int(cand.get("h", 28)))
            cx = int(cand.get("cx", bx + bw // 2))
            cy = int(cand.get("cy", by + bh // 2))
            label = str(cand.get("title") or cand.get("label") or needle)
            return {
                "x": cx,
                "y": cy,
                "bounds": {"x": bx, "y": by, "width": bw, "height": bh},
                "label": label,
                "role": str(cand.get("role") or ""),
                "via": "uia",
                "score": round(float(score), 3),
                "hwnd": int(cand.get("hwnd") or hwnd or 0),
            }

    if ocr_fallback and candidates is None:
        try:
            from openjarvis.win32_hands.app_hands import ocr_find_in_target_sync

            ocr_hits = ocr_find_in_target_sync(
                needle, hwnd=int(hwnd or 0), find_all=False
            )
            if ocr_hits:
                hb = ocr_hits[0]["bounds"]
                bx, by, bw, bh = int(hb[0]), int(hb[1]), int(hb[2]), int(hb[3])
                return {
                    "x": bx + bw // 2,
                    "y": by + bh // 2,
                    "bounds": {"x": bx, "y": by, "width": bw, "height": bh},
                    "label": str(ocr_hits[0].get("text") or needle),
                    "role": "OCRText",
                    "via": "ocr",
                    "score": 0.75,
                    "hwnd": int(hwnd or 0),
                }
        except Exception as exc:
            logger.debug("OCR fallback skipped: %s", exc)
    return None


__all__ = [
    "collect_uia_candidates_sync",
    "diff_box",
    "resolve_ui_target",
    "resolve_window_hwnd",
]
