"""
Project Ultron SKY-FORGE v36.0 - Deterministic Automation Condition Waiter
Replaces blind `time.sleep()` delays in multi-step OS/browser automation with deterministic
condition polling (`0 MB VRAM`):
- `wait_for_window(query, timeout_sec, focus)`
- `wait_for_download(directory, timeout_sec)` (ignores `.crdownload`/`.part`/`.tmp` & checks size stability)
- `wait_for_screen_settle(timeout_ms, quiet_ms)` (waits for UI fade-ins/loading animations to stop)
- `wait_until_text(text, timeout_sec)` (polls LiveScreenObserver / OCR for expected text)
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

logger = logging.getLogger("Ultron.SmartWaiter")

_TEMP_EXTS = frozenset({".crdownload", ".part", ".tmp", ".download", ".partial"})


class SmartAutomationWaiter:
    """Zero-VRAM deterministic wait primitives for reliable OS & Browser execution."""

    @staticmethod
    def wait_for_window(
        query: str,
        timeout_sec: float = 5.0,
        focus: bool = True,
    ) -> Dict[str, Any]:
        from automation.win32_input import win32_input

        q = (query or "").strip()
        if not q:
            return {"success": False, "message": "Missing window query."}
        deadline = time.monotonic() + max(0.2, float(timeout_sec))
        while time.monotonic() < deadline:
            hwnd = win32_input.find_window_by_title_or_exe(q)
            if hwnd:
                if focus:
                    win32_input.focus_window(hwnd)
                fg = win32_input.get_foreground_info()
                return {
                    "success": True,
                    "hwnd": hwnd,
                    "exe": fg.get("exe", ""),
                    "title": fg.get("title", ""),
                    "message": f"Window '{q}' is ready (HWND={hwnd}).",
                }
            time.sleep(0.12)
        return {"success": False, "message": f"Timed out waiting for window '{q}'."}

    @staticmethod
    def wait_for_download(
        directory: Optional[Path | str] = None,
        timeout_sec: float = 15.0,
        since_ts: Optional[float] = None,
        stable_ms: int = 350,
    ) -> Dict[str, Any]:
        """Waits until a completed file (non-.crdownload/.part/.tmp) finishes writing in `directory`."""
        dl_dir = Path(directory) if directory else (Path.home() / "Downloads")
        if not dl_dir.exists():
            return {"success": False, "message": f"Directory not found: {dl_dir}"}

        cutoff = since_ts if since_ts is not None else (time.time() - 120.0)
        deadline = time.monotonic() + max(0.5, float(timeout_sec))
        tracked_sizes: Dict[Path, Tuple[int, float]] = {}

        while time.monotonic() < deadline:
            now_m = time.monotonic()
            candidates = []
            for p in dl_dir.iterdir():
                if not p.is_file() or p.suffix.lower() in _TEMP_EXTS or p.name.startswith("."):
                    continue
                try:
                    st = p.stat()
                    if st.st_mtime >= cutoff and st.st_size > 0:
                        candidates.append((st.st_mtime, st.st_size, p))
                except OSError:
                    continue

            if candidates:
                candidates.sort(key=lambda x: x[0], reverse=True)
                _mtime, sz, latest = candidates[0]
                prev = tracked_sizes.get(latest)
                if prev is None or prev[0] != sz:
                    tracked_sizes[latest] = (sz, now_m)
                elif (now_m - prev[1]) * 1000.0 >= float(stable_ms):
                    return {
                        "success": True,
                        "path": str(latest),
                        "name": latest.name,
                        "bytes": sz,
                        "message": f"Download ready: '{latest.name}' ({sz} bytes).",
                    }
            time.sleep(0.15)
        return {"success": False, "message": f"Timed out waiting for completed download in {dl_dir}."}

    @staticmethod
    def wait_for_screen_settle(
        cx: Optional[int] = None,
        cy: Optional[int] = None,
        timeout_ms: int = 900,
        quiet_ms: int = 160,
    ) -> Dict[str, Any]:
        """Waits cleanly until a UI animation or page transition settles visually."""
        from automation.input_stability_guard import input_stability_guard
        from automation.win32_input import win32_input

        if cx is None or cy is None:
            sw, sh = win32_input.get_screen_size()
            cx, cy = sw // 2, sh // 2

        deadline = time.perf_counter() + max(0.1, float(timeout_ms) / 1000.0)
        last_digest = input_stability_guard.capture_local_patch_digest(int(cx), int(cy), radius=120)
        if last_digest is None:
            return {"success": True, "settled": True, "message": "Screen settled (non-Win32 fast return)."}

        quiet_since = time.perf_counter()
        while time.perf_counter() < deadline:
            time.sleep(0.08)
            cur = input_stability_guard.capture_local_patch_digest(int(cx), int(cy), radius=120)
            if cur == last_digest:
                if (time.perf_counter() - quiet_since) * 1000.0 >= float(quiet_ms):
                    return {"success": True, "settled": True, "message": "Screen settled visually."}
            else:
                last_digest = cur
                quiet_since = time.perf_counter()
        return {"success": True, "settled": False, "message": "Settle wait bounded timeout reached."}

    @staticmethod
    def wait_until_text(text: str, timeout_sec: float = 6.0) -> Dict[str, Any]:
        """Polls `LiveScreenObserver` / `VisionSoMEngine` until target text/element appears."""
        from automation.live_screen_observer import live_screen_observer

        target = (text or "").strip()
        if not target:
            return {"success": False, "message": "Missing target text to wait for."}
        mark = live_screen_observer.wait_for_element(target, timeout_sec=timeout_sec)
        if mark is not None:
            return {
                "success": True,
                "label": mark.label,
                "coords": mark.center,
                "message": f"Target '{mark.label}' appeared at {mark.center}.",
            }
        return {"success": False, "message": f"Timed out waiting for '{target}' on screen."}


smart_waiter = SmartAutomationWaiter()
