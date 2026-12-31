"""
Project Ultron OMEGA-CORTEX v7.0 - Strict 1–3 Word Atomic Reflex Router
Intercepts ONLY exact 1 to 3 word hardware/UI/canonical-app reflexes in <1ms.
NEVER strips polite wrappers ("Can you", "please", "then") and NEVER hijacks
questions, conversational sentences, complaints, or multi-step utterances (>=4 words);
those flow completely intact to the Semantic Cache & Omega-Cortex AI Brain.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Any, Dict, FrozenSet, Optional, Tuple

from core.telemetry import telemetry


@dataclass(frozen=True, slots=True)
class ReflexMatch:
    """Fast-path micro-command classification result."""

    matched: bool
    intent: str = ""
    tool_name: str = ""
    args: Optional[Dict[str, Any]] = None
    spoken_reply: str = ""
    latency_ms: float = 0.0


class ReflexRouter:
    """Strict 1–3 word atomic hardware reflex classifier (<1ms, zero sentence stripping)."""

    # Any utterance containing these tokens, punctuation, or >= 4 words bypasses reflex immediately
    _BLOCKED_TOKENS: FrozenSet[str] = frozenset(
        {
            "can", "could", "would", "will", "should", "may", "might",
            "why", "how", "what", "who", "when", "where", "which",
            "please", "kindly", "sorry", "thanks", "thank",
            "and", "then", "also", "after", "before", "because", "but", "if",
            "not", "no", "never", "dont", "don't", "didnt", "didn't",
            "cant", "can't", "cannot", "wont", "won't", "isnt", "isn't",
            "unable", "failed", "broken", "working", "maybe", "perhaps",
        }
    )

    _EXACT_REFLEXES: Dict[str, Tuple[str, str, Dict[str, Any], str]] = {
        # Media & Volume
        "mute": ("mute", "system_media_or_volume", {"action": "mute"}, "Audio muted, Ishu."),
        "mute audio": ("mute", "system_media_or_volume", {"action": "mute"}, "Audio muted, Ishu."),
        "mute volume": ("mute", "system_media_or_volume", {"action": "mute"}, "Audio muted, Ishu."),
        "silence": ("mute", "system_media_or_volume", {"action": "mute"}, "Audio muted, Ishu."),
        "unmute": ("unmute", "system_media_or_volume", {"action": "unmute"}, "Audio unmuted, Ishu."),
        "unmute audio": ("unmute", "system_media_or_volume", {"action": "unmute"}, "Audio unmuted, Ishu."),
        "unmute volume": ("unmute", "system_media_or_volume", {"action": "unmute"}, "Audio unmuted, Ishu."),
        "pause": ("media_play_pause", "system_media_or_volume", {"action": "play_pause"}, "Paused, Ishu."),
        "play": ("media_play_pause", "system_media_or_volume", {"action": "play_pause"}, "Playing, Ishu."),
        "play pause": ("media_play_pause", "system_media_or_volume", {"action": "play_pause"}, "Toggled playback, Ishu."),
        "pause music": ("media_play_pause", "system_media_or_volume", {"action": "play_pause"}, "Paused playback, Ishu."),
        "play music": ("media_play_pause", "system_media_or_volume", {"action": "play_pause"}, "Playing music, Ishu."),
        "resume music": ("media_play_pause", "system_media_or_volume", {"action": "play_pause"}, "Resumed playback, Ishu."),
        "pause video": ("media_play_pause", "system_media_or_volume", {"action": "play_pause"}, "Paused video, Ishu."),
        "next track": ("media_next", "system_media_or_volume", {"action": "next_track"}, "Next track, Ishu."),
        "next song": ("media_next", "system_media_or_volume", {"action": "next_track"}, "Next track, Ishu."),
        "previous track": ("media_prev", "system_media_or_volume", {"action": "previous_track"}, "Previous track, Ishu."),
        "previous song": ("media_prev", "system_media_or_volume", {"action": "previous_track"}, "Previous track, Ishu."),
        "volume up": ("volume_up", "system_media_or_volume", {"action": "volume_up", "delta": 10}, "Volume up, Ishu."),
        "increase volume": ("volume_up", "system_media_or_volume", {"action": "volume_up", "delta": 10}, "Volume up, Ishu."),
        "louder": ("volume_up", "system_media_or_volume", {"action": "volume_up", "delta": 10}, "Volume up, Ishu."),
        "volume down": ("volume_down", "system_media_or_volume", {"action": "volume_down", "delta": 10}, "Lowering volume, Ishu."),
        "decrease volume": ("volume_down", "system_media_or_volume", {"action": "volume_down", "delta": 10}, "Lowering volume, Ishu."),
        "lower volume": ("volume_down", "system_media_or_volume", {"action": "volume_down", "delta": 10}, "Lowering volume, Ishu."),
        # Browser Tab Controls
        "new tab": ("tab_control", "browser_tab_control", {"action": "new_tab"}, "Opened a new tab, Ishu."),
        "close tab": ("tab_control", "browser_tab_control", {"action": "close_tab"}, "Closed the tab, Ishu."),
        "next tab": ("tab_control", "browser_tab_control", {"action": "next_tab"}, "Switched to the next tab, Ishu."),
        "change tab": ("tab_control", "browser_tab_control", {"action": "next_tab"}, "Switched tab, Ishu."),
        "switch tab": ("tab_control", "browser_tab_control", {"action": "next_tab"}, "Switched tab, Ishu."),
        "previous tab": ("tab_control", "browser_tab_control", {"action": "previous_tab"}, "Switched to the previous tab, Ishu."),
        "refresh tab": ("tab_control", "browser_tab_control", {"action": "refresh_tab"}, "Refreshed tab, Ishu."),
        "reload tab": ("tab_control", "browser_tab_control", {"action": "reload_tab"}, "Reloaded tab, Ishu."),
        # Window & Scroll Controls
        "minimize window": ("window_manage", "window_manage", {"action": "minimize_window"}, "Window minimized, Ishu."),
        "minimize this": ("window_manage", "window_manage", {"action": "minimize_this"}, "Window minimized, Ishu."),
        "maximize window": ("window_manage", "window_manage", {"action": "maximize_window"}, "Window maximized, Ishu."),
        "maximize this": ("window_manage", "window_manage", {"action": "maximize_this"}, "Window maximized, Ishu."),
        "close window": ("window_manage", "window_manage", {"action": "close_window"}, "Window closed, Ishu."),
        "close this": ("window_manage", "window_manage", {"action": "close_this"}, "Window closed, Ishu."),
        "snap left": ("window_manage", "window_manage", {"action": "snap_left"}, "Snapped window left, Ishu."),
        "snap right": ("window_manage", "window_manage", {"action": "snap_right"}, "Snapped window right, Ishu."),
        "show desktop": ("window_manage", "window_manage", {"action": "show_desktop"}, "Showing desktop, Ishu."),
        "scroll down": ("scroll_down", "keyboard_shortcut_or_type", {"mode": "scroll", "clicks": -5}, "Scrolling down, Ishu."),
        "scroll up": ("scroll_up", "keyboard_shortcut_or_type", {"mode": "scroll", "clicks": 5}, "Scrolling up, Ishu."),
        "page down": ("hotkey", "keyboard_shortcut_or_type", {"mode": "hotkey", "keys": ["pagedown"]}, "Page down, Ishu."),
        "page up": ("hotkey", "keyboard_shortcut_or_type", {"mode": "hotkey", "keys": ["pageup"]}, "Page up, Ishu."),
        "zoom in": ("hotkey", "keyboard_shortcut_or_type", {"mode": "hotkey", "keys": ["ctrl", "="]}, "Zooming in, Ishu."),
        "zoom out": ("hotkey", "keyboard_shortcut_or_type", {"mode": "hotkey", "keys": ["ctrl", "-"]}, "Zooming out, Ishu."),
        "reset zoom": ("hotkey", "keyboard_shortcut_or_type", {"mode": "hotkey", "keys": ["ctrl", "0"]}, "Zoom reset, Ishu."),
        "go back": ("hotkey", "keyboard_shortcut_or_type", {"mode": "hotkey", "keys": ["alt", "left"]}, "Going back, Ishu."),
        "go forward": ("hotkey", "keyboard_shortcut_or_type", {"mode": "hotkey", "keys": ["alt", "right"]}, "Going forward, Ishu."),
        "switch apps": ("hotkey", "keyboard_shortcut_or_type", {"mode": "hotkey", "keys": ["alt", "tab"]}, "Switching apps, Ishu."),
        "task view": ("hotkey", "keyboard_shortcut_or_type", {"mode": "hotkey", "keys": ["win", "tab"]}, "Task view open, Ishu."),
        "reopen tab": ("hotkey", "keyboard_shortcut_or_type", {"mode": "hotkey", "keys": ["ctrl", "shift", "t"]}, "Reopened closed tab, Ishu."),
        "scroll to top": ("hotkey", "keyboard_shortcut_or_type", {"mode": "hotkey", "keys": ["ctrl", "home"]}, "Scrolled to top, Ishu."),
        "scroll to bottom": ("hotkey", "keyboard_shortcut_or_type", {"mode": "hotkey", "keys": ["ctrl", "end"]}, "Scrolled to bottom, Ishu."),
        # Atomic 2–3 word Persona Switches
        "ai voice": ("persona_switch", "persona_switch", {"persona": "anime_girl"}, ""),
        "female voice": ("persona_switch", "persona_switch", {"persona": "anime_girl"}, ""),
        "girl voice": ("persona_switch", "persona_switch", {"persona": "anime_girl"}, ""),
        "anime voice": ("persona_switch", "persona_switch", {"persona": "anime_girl"}, ""),
        "switch to ai": ("persona_switch", "persona_switch", {"persona": "anime_girl"}, ""),
        "ultron voice": ("persona_switch", "persona_switch", {"persona": "ultron"}, ""),
        "male voice": ("persona_switch", "persona_switch", {"persona": "ultron"}, ""),
        "switch to ultron": ("persona_switch", "persona_switch", {"persona": "ultron"}, ""),
        # Fast Editor / Productivity Hotkey Reflexes (1-3 words)
        "copy": ("hotkey", "keyboard_shortcut_or_type", {"mode": "hotkey", "keys": ["ctrl", "c"]}, "Copied, Ishu."),
        "copy that": ("hotkey", "keyboard_shortcut_or_type", {"mode": "hotkey", "keys": ["ctrl", "c"]}, "Copied, Ishu."),
        "paste": ("hotkey", "keyboard_shortcut_or_type", {"mode": "hotkey", "keys": ["ctrl", "v"]}, "Pasted, Ishu."),
        "paste it": ("hotkey", "keyboard_shortcut_or_type", {"mode": "hotkey", "keys": ["ctrl", "v"]}, "Pasted, Ishu."),
        "undo": ("hotkey", "keyboard_shortcut_or_type", {"mode": "hotkey", "keys": ["ctrl", "z"]}, "Undone, Ishu."),
        "undo that": ("hotkey", "keyboard_shortcut_or_type", {"mode": "hotkey", "keys": ["ctrl", "z"]}, "Undone, Ishu."),
        "redo": ("hotkey", "keyboard_shortcut_or_type", {"mode": "hotkey", "keys": ["ctrl", "y"]}, "Redone, Ishu."),
        "save file": ("hotkey", "keyboard_shortcut_or_type", {"mode": "hotkey", "keys": ["ctrl", "s"]}, "Saved, Ishu."),
        "refresh page": ("hotkey", "keyboard_shortcut_or_type", {"mode": "hotkey", "keys": ["f5"]}, "Refreshed, Ishu."),
        "select all": ("hotkey", "keyboard_shortcut_or_type", {"mode": "hotkey", "keys": ["ctrl", "a"]}, "Selected all, Ishu."),
    }

    _CANONICAL_APP_TARGETS: Dict[str, str] = {
        "chrome": "chrome",
        "google chrome": "chrome",
        "edge": "edge",
        "microsoft edge": "edge",
        "firefox": "firefox",
        "brave": "brave",
        "notepad": "notepad",
        "calculator": "calculator",
        "calc": "calculator",
        "explorer": "explorer",
        "file explorer": "explorer",
        "terminal": "terminal",
        "windows terminal": "terminal",
        "powershell": "powershell",
        "cmd": "cmd",
        "task manager": "task manager",
        "vscode": "vscode",
        "vs code": "vscode",
        "blender": "blender",
        "spotify": "spotify",
        "discord": "discord",
        "whatsapp": "whatsapp",
        "paint": "paint",
        "settings": "settings",
        "word": "winword",
        "excel": "excel",
        "powerpoint": "powerpnt",
    }

    _RE_VOL_SET = re.compile(r"^(?:set\s+)?volume\s+(\d{1,3})\s*%?$", re.I)
    _RE_LAUNCH_APP = re.compile(r"^(?:open|launch|start|focus)\s+([a-z0-9 ._+-]{2,24})$", re.I)

    def __init__(self) -> None:
        self._last_scroll_ts: float = 0.0
        self._last_scroll_sign: int = 0

    def route_atomic(self, text: str) -> Optional[ReflexMatch]:
        """
        Strict 1–3 word atomic reflex matcher.
        Returns `ReflexMatch` ONLY for exact 1–3 word atomic commands; returns `None` otherwise
        without altering a single character of `text`.
        """
        t0 = time.perf_counter_ns()
        raw = (text or "").strip()
        if not raw or "?" in raw or "," in raw or ";" in raw:
            return None

        clean = raw.rstrip(".!").strip()
        if not clean:
            return None

        low = " ".join(clean.lower().split())
        words = low.split()

        # Hard Law 2: strict 1–3 word ceiling
        if not (1 <= len(words) <= 3):
            return None

        # Never intercept conversational, negated, polite, or compound phrasing
        if any(w in self._BLOCKED_TOKENS for w in words):
            return None

        def _done(intent: str, tool_name: str, args: Dict[str, Any], reply: str = "") -> ReflexMatch:
            ms = (time.perf_counter_ns() - t0) / 1_000_000.0
            telemetry.record_ms("reflex_route_ms", ms)
            return ReflexMatch(
                matched=True,
                intent=intent,
                tool_name=tool_name,
                args=args,
                spoken_reply=reply,
                latency_ms=round(ms, 4),
            )

        if self._last_scroll_sign and (time.monotonic() - self._last_scroll_ts) <= 15.0 and low in ("a little more", "scroll more", "little more"):
            self._last_scroll_ts = time.monotonic()
            clicks = 2 * self._last_scroll_sign
            act_name = "scroll_up" if clicks > 0 else "scroll_down"
            return _done(act_name, "keyboard_shortcut_or_type", {"mode": "scroll", "clicks": clicks}, "Scrolling a little more, Ishu.")

        exact = self._EXACT_REFLEXES.get(low)
        if exact is not None:
            intent, tool_name, args, reply = exact
            if intent in ("scroll_up", "scroll_down") and isinstance(args.get("clicks"), int):
                self._last_scroll_ts = time.monotonic()
                self._last_scroll_sign = 1 if int(args["clicks"]) > 0 else -1
            return _done(intent, tool_name, dict(args), reply)

        m_vol = self._RE_VOL_SET.match(low)
        if m_vol:
            lvl = max(0, min(100, int(m_vol.group(1))))
            return _done("volume_set", "system_media_or_volume", {"action": "volume_set", "level": lvl}, f"Volume set to {lvl} percent, Ishu.")

        m_app = self._RE_LAUNCH_APP.match(low)
        if m_app:
            target = m_app.group(1).strip().lower()
            if target == "youtube":
                return _done("open_url", "browser_open_url", {"url": "https://www.youtube.com"}, "Opening YouTube, Ishu.")
            canon = self._CANONICAL_APP_TARGETS.get(target)
            if canon:
                return _done("app_launch", "app_launch_or_focus", {"app_name": canon}, f"Opening {target}, Ishu.")

        return None

    def route_local_fast(self, text: str) -> Optional[str]:
        """
        Zero-API local responder for crisp single-intent OS queries (clock, date, active parallel tasks).
        Returns spoken reply or `None` cleanly without stripping or mutating conversational sentences.
        """
        low = " ".join((text or "").strip().lower().rstrip("?.!").split())
        if not low or len(low.split()) > 6:
            return None
        if low in ("what time is it", "current time", "what is the time", "time now", "tell me the time"):
            return f"It's {time.strftime('%I:%M %p').lstrip('0')}, Ishu."
        if low in ("what is the date", "today's date", "todays date", "what date is it", "current date"):
            return f"Today is {time.strftime('%A, %B %d, %Y')}, Ishu."
        if low in ("active tasks", "running tasks", "what is running", "list tasks", "task status"):
            try:
                from core.task_manager import task_manager
                return task_manager.describe_active_tasks()
            except Exception:
                return None
        if low in ("battery", "battery level", "battery status", "charge status", "check battery", "how much battery"):
            try:
                import psutil

                bat = psutil.sensors_battery() if hasattr(psutil, "sensors_battery") else None
                if bat is None:
                    return "Running on direct AC power with no battery sensor reported, Ishu."
                plug = "charging on AC" if bat.power_plugged else "on battery"
                return f"Battery is at {int(round(bat.percent))} percent, {plug}, Ishu."
            except Exception:
                return None
        if low in ("check vram", "vram usage", "ram usage", "memory usage", "system status", "system health"):
            try:
                import psutil
                from core.hardware_governor import hardware_governor

                ram_mb = psutil.Process().memory_info().rss / (1024.0 * 1024.0)
                cpu_pct = psutil.cpu_percent(interval=None)
                vram = hardware_governor.get_rtx3050_vram_mb()
                used_v = float(vram.get("used_mb", 0.0))
                return (
                    f"System health nominal, Ishu: CPU at {cpu_pct:.0f} percent, "
                    f"Ultron RAM at {ram_mb:.0f} megabytes, and RTX 3050 VRAM at {used_v:.0f} megabytes."
                )
            except Exception:
                return None
        if low in ("any alerts", "pending alerts", "staged alerts", "what did you catch"):
            try:
                from core.state_store import state_store

                staged = getattr(state_store.snapshot().brain, "staged_proactive_action", None)
                if isinstance(staged, dict) and (staged.get("summary") or staged.get("prompt")):
                    return f"Pending alert, Ishu: {staged.get('summary') or staged.get('prompt')}"
                return "No pending alerts right now, Ishu. Sentinel is watching cleanly."
            except Exception:
                return None
        return None

    def route(self, text: str) -> ReflexMatch:
        """Evaluates `text` against strict 1–3 word atomic reflexes; returns unmatched `ReflexMatch` otherwise."""
        hit = self.route_atomic(text)
        return hit if hit is not None else ReflexMatch(matched=False)


reflex_router = ReflexRouter()
