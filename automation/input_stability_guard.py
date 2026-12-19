"""
Project Ultron SKY-FORGE v36.0 - OS-Kernel Input Stability & User Takeover Guard
Inspired by OpenSky's `guard.js`, `input-guard.js`, and `controls/front.js`:
1. Full Physical Input Sentinel: detects active physical mouse buttons (`LMB/RMB/MMB`) and keyboard
   keystrokes (`GetAsyncKeyState` VK 8..222 excluding gamepad & noise) so Ultron yields immediately.
2. Window Settling Poller (`await_settled_foreground`): survives transient 5-25ms shell/taskbar swaps
   during focus handoffs without false target-mismatch failures.
3. Focus & UIA Control Anchor Lock: snapshots `(hwnd, root_rect, focused_ctrl_id, focused_rect)`
   prior to typing/hotkeys and aborts immediately if input focus silently jumps to another app/chat.
4. Duplicate-Click Circuit Breaker & Local Patch Settle: hashes `36x36` BGR patches around click
   coordinates before/after input, blocking blind repeat clicks when nothing visibly changed.
"""

from __future__ import annotations

import ctypes
import hashlib
import logging
import math
import sys
import time
from dataclasses import dataclass
from typing import Callable, Optional, Tuple

logger = logging.getLogger("Ultron.InputStabilityGuard")

_VK_MOUSE_BUTTONS = (0x01, 0x02, 0x04, 0x05, 0x06)  # LBUTTON, RBUTTON, MBUTTON, X1, X2
_VK_MODIFIERS = frozenset({0x10, 0x11, 0x12, 0x5B, 0x5C, 0xA0, 0xA1, 0xA2, 0xA3, 0xA4, 0xA5})
_POINTER_TOLERANCES = {"sensitive": 5.0, "standard": 10.0, "controller": 16.0}


@dataclass(frozen=True, slots=True)
class FocusAnchor:
    hwnd: int
    exe: str
    frame_rect: Tuple[int, int, int, int]
    field_id: str = ""
    field_rect: Optional[Tuple[int, int, int, int]] = None


def moved_during_action(expected_xy: Tuple[int, int], current_xy: Tuple[int, int], mode: str = "standard") -> bool:
    """Returns True if physical pointer moved beyond logical tolerance from expected position."""
    tol = _POINTER_TOLERANCES.get(mode, 10.0)
    return math.hypot(current_xy[0] - expected_xy[0], current_xy[1] - expected_xy[1]) > tol


class InputStabilityGuard:
    """Pre/post-input target verification, physical takeover sentinel, and repeat-click breaker."""

    def __init__(self) -> None:
        self.user32 = ctypes.windll.user32 if sys.platform == "win32" else None
        self._last_click_sig: Optional[Tuple[str, int, int, int]] = None
        self._last_click_unchanged: bool = False
        self._last_patch_digest: Optional[str] = None

    def _get_async_key_state(self, vk: int) -> int:
        if sys.platform != "win32" or self.user32 is None:
            return 0
        try:
            return int(self.user32.GetAsyncKeyState(int(vk)))
        except Exception:
            return 0

    def is_mouse_button_pressed(self) -> bool:
        """True if the user is actively holding any physical mouse button (drag/click safety)."""
        for vk in _VK_MOUSE_BUTTONS:
            if self._get_async_key_state(vk) < 0:
                return True
        return False

    def active_physical_keys(self, include_modifiers: bool = False) -> Tuple[int, ...]:
        """Returns virtual key codes currently pressed physically on the keyboard (excluding gamepad)."""
        if sys.platform != "win32" or self.user32 is None:
            return ()
        down = []
        for vk in range(0x08, 0xDF):
            if 0xC3 <= vk <= 0xDA:  # VK_GAMEPAD_* range
                continue
            if not include_modifiers and vk in _VK_MODIFIERS:
                continue
            if self._get_async_key_state(vk) < 0:
                down.append(vk)
        return tuple(down)

    def is_user_typing(self) -> bool:
        """True if any non-modifier physical key is currently held down."""
        return len(self.active_physical_keys(include_modifiers=False)) > 0

    def await_settled_foreground(
        self,
        expected_hwnd: Optional[int] = None,
        timeout_ms: int = 280,
        takeover_check: Optional[Callable[[], bool]] = None,
    ) -> int:
        """
        Polls foreground HWND cleanly across brief Windows 5-25ms shell transitions during focus switches.
        Aborts immediately and raises RuntimeError if `takeover_check()` returns True.
        """
        from automation.win32_input import win32_input

        if sys.platform != "win32":
            return int(expected_hwnd or 0)

        deadline = time.perf_counter() + max(0.02, float(timeout_ms) / 1000.0)
        last_hwnd = 0
        while True:
            if takeover_check is not None and takeover_check():
                raise RuntimeError("Paused: operator took manual control")
            fg = win32_input.get_foreground_info()
            hwnd = int(fg.get("hwnd") or 0)
            exe = str(fg.get("exe") or "").lower()
            is_transient_shell = hwnd == 0 or exe in ("shellexperiencehost.exe", "searchhost.exe", "taskmgr.exe")
            if hwnd and (expected_hwnd is None or hwnd == int(expected_hwnd) or not is_transient_shell):
                return hwnd
            last_hwnd = hwnd
            if time.perf_counter() >= deadline:
                return last_hwnd
            time.sleep(0.008)

    def capture_focus_anchor(self) -> Optional[FocusAnchor]:
        """Captures current foreground HWND + opaque focused UIA control identity before key input."""
        from automation.win32_input import win32_input

        fg = win32_input.get_foreground_info()
        hwnd = int(fg.get("hwnd") or 0)
        if not hwnd:
            return None
        exe = str(fg.get("exe") or "")
        rect = win32_input.get_window_rect(hwnd) or (0, 0, 1920, 1080)
        field_id = ""
        field_rect: Optional[Tuple[int, int, int, int]] = None
        if sys.platform == "win32":
            try:
                from automation.win_uia import win_uia

                uia = getattr(win_uia, "_com_uia", None)
                if uia is not None:
                    win_uia._ensure_thread_com()
                    el = uia.GetFocusedElement()
                    if el is not None:
                        aid = str(el.CurrentAutomationId or "")
                        ctype = int(el.CurrentControlType or 0)
                        r = el.CurrentBoundingRectangle
                        field_rect = (int(r.left), int(r.top), int(r.right - r.left), int(r.bottom - r.top))
                        sig_src = f"{hwnd}:{ctype}:{aid}:{field_rect}"
                        field_id = hashlib.sha256(sig_src.encode("utf-8")).hexdigest()[:16]
            except Exception:
                pass
        return FocusAnchor(hwnd=hwnd, exe=exe, frame_rect=rect, field_id=field_id, field_rect=field_rect)

    def verify_focus_anchor_intact(
        self,
        expected: Optional[FocusAnchor],
        allow_same_window_field_shift: bool = True,
    ) -> Tuple[bool, str]:
        """
        Verifies keys will still land in `expected` window (and optionally same UIA edit field).
        Returns `(ok, reason)`.
        """
        if expected is None or expected.hwnd <= 0:
            return True, "no_anchor"
        now_fg = self.await_settled_foreground(expected_hwnd=expected.hwnd, timeout_ms=160)
        if now_fg != expected.hwnd:
            return False, f"Paused: foreground window changed ({expected.hwnd} -> {now_fg})"
        if not allow_same_window_field_shift and expected.field_id:
            now_anchor = self.capture_focus_anchor()
            if now_anchor is not None and now_anchor.field_id and now_anchor.field_id != expected.field_id:
                return False, "Paused: focused input control changed inside window"
        return True, "intact"

    @staticmethod
    def capture_local_patch_digest(cx: int, cy: int, radius: int = 20) -> Optional[str]:
        """Captures an ultrafast small region around `(cx, cy)` and returns SHA-256 digest."""
        if sys.platform != "win32":
            return None
        try:
            import mss

            left = max(0, int(cx) - radius)
            top = max(0, int(cy) - radius)
            size = radius * 2
            sct_cls = getattr(mss, "MSS", None) or mss.mss
            with sct_cls() as sct:
                shot = sct.grab({"left": left, "top": top, "width": size, "height": size})
                raw = bytes(shot.rgb)
            return hashlib.sha256(raw).hexdigest()[:24]
        except Exception:
            return None

    def check_repeat_click_allowed(
        self,
        action: str,
        cx: int,
        cy: int,
        hwnd: int = 0,
        patch_digest: Optional[str] = None,
    ) -> Tuple[bool, str]:
        """
        Prevents blind repeated clicks on the same unchanged target (`Opensky Retry-Breaker`):
        If the previous click (<6px away in the same window) left its local screen patch unchanged
        AND the patch is still identical, reject a duplicate repeat click cleanly.
        """
        sig = (action, int(hwnd), int(cx), int(cy))
        if self._last_click_sig is not None and self._last_click_unchanged:
            prev_act, prev_hwnd, px, py = self._last_click_sig
            if prev_act == action and prev_hwnd == int(hwnd) and math.hypot(cx - px, cy - py) <= 6.0:
                cur_digest = patch_digest if patch_digest is not None else self.capture_local_patch_digest(cx, cy)
                if cur_digest is not None and cur_digest == self._last_patch_digest:
                    return False, "Paused: target did not respond to previous click"
        return True, "ok"

    def record_post_click_effect(
        self,
        action: str,
        cx: int,
        cy: int,
        hwnd: int,
        before_digest: Optional[str],
        after_digest: Optional[str],
    ) -> None:
        self._last_click_sig = (action, int(hwnd), int(cx), int(cy))
        self._last_patch_digest = after_digest
        self._last_click_unchanged = bool(
            before_digest is not None and after_digest is not None and before_digest == after_digest
        )

    def reset_repeat_breaker(self) -> None:
        self._last_click_sig = None
        self._last_click_unchanged = False
        self._last_patch_digest = None


input_stability_guard = InputStabilityGuard()
