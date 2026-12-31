"""
Project Ultron HYPER-GESTURE APEX v38.0 - Foreground App-Context Gesture Action Matrix
Fast (<0.05 ms cached, 0 API / 0 MB VRAM) classification of the active Win32 foreground window
so hand chords, spatial air-glyphs, rotary dials, and 6-DoF controls adapt automatically per app.
"""

from __future__ import annotations

import time
from typing import Any, Dict, Tuple

from automation.win32_input import win32_input

APP_CONTEXT_LABELS: Dict[str, str] = {
    "blender": "BLENDER 6-DOF",
    "ide": "CODE / IDE",
    "browser": "BROWSER NAV",
    "media": "MEDIA DECK",
    "presentation": "SLIDES / DOCS",
    "desktop": "OS SPATIAL",
}

_EXE_MAP: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("blender", ("blender",)),
    ("ide", ("code", "pycharm", "devenv", "cursor", "windsurf", "windowsterminal", "wt", "powershell", "cmd", "idea64")),
    ("browser", ("chrome", "msedge", "firefox", "brave", "opera", "vivaldi", "arc")),
    ("media", ("spotify", "vlc", "wmplayer", "mpc-hc", "potplayer", "music")),
    ("presentation", ("powerpnt", "acrobat", "acrord32", "winword", "foxit")),
)


class ContextActionResolver:
    """Short-TTL foreground app classifier routing gestures cleanly without Win32 polling jitter."""

    def __init__(self, ttl_sec: float = 0.12) -> None:
        self._ttl_sec = float(ttl_sec)
        self._last_ts: float = 0.0
        self._cached_exe: str = ""
        self._cached_ctx: str = "desktop"

    @staticmethod
    def classify_exe(exe_name: str) -> str:
        low = str(exe_name or "").strip().lower()
        for ctx, tokens in _EXE_MAP:
            if any(tok in low for tok in tokens):
                return ctx
        return "desktop"

    def get_context(self, force_refresh: bool = False) -> Tuple[str, str]:
        now = time.monotonic()
        if not force_refresh and (now - self._last_ts) <= self._ttl_sec:
            return self._cached_ctx, self._cached_exe
        try:
            fg = win32_input.get_foreground_info()
            exe_name = str((fg or {}).get("exe") or "").lower()
        except Exception:
            exe_name = ""
        ctx = self.classify_exe(exe_name)
        self._cached_exe = exe_name
        self._cached_ctx = ctx
        self._last_ts = now
        return ctx, exe_name

    @staticmethod
    def display_tag(ctx: str) -> str:
        return APP_CONTEXT_LABELS.get(ctx, "OS SPATIAL")


context_action_resolver = ContextActionResolver()
