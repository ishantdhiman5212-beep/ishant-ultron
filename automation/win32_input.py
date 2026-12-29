"""
Project Ultron OMEGA-OMNISCIENCE - Native Win32 `SendInput` Hardware Scan-Code Injector
Provides Per-Monitor DPI V2 locked physical coordinates, Virtual Desktop absolute mapping,
Fitts's Law + Minimum-Jerk 125 Hz cursor kinematics, and ScanCode/Unicode human-rhythm keyboard input.
"""

from __future__ import annotations

import atexit
import ctypes
import logging
import math
import os
import random
import sys
import threading
import time
from ctypes import wintypes
from typing import Any, Dict, List, Optional, Tuple

import psutil

from core.state_store import state_store
from core.telemetry import telemetry

logger = logging.getLogger("Ultron.Win32Input")

# Lock Per-Monitor DPI Awareness V2 at module import so mss, UIA, and SendInput share 1:1 physical pixels
if sys.platform == "win32":
    try:
        ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    except Exception:
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            pass

INPUT_MOUSE = 0
INPUT_KEYBOARD = 1

KEYEVENTF_EXTENDEDKEY = 0x0001
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_UNICODE = 0x0004
KEYEVENTF_SCANCODE = 0x0008

MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_RIGHTDOWN = 0x0008
MOUSEEVENTF_RIGHTUP = 0x0010
MOUSEEVENTF_MIDDLEDOWN = 0x0020
MOUSEEVENTF_MIDDLEUP = 0x0040
MOUSEEVENTF_WHEEL = 0x0800
MOUSEEVENTF_VIRTUALDESK = 0x4000
MOUSEEVENTF_ABSOLUTE = 0x8000

SM_XVIRTUALSCREEN = 76
SM_YVIRTUALSCREEN = 77
SM_CXVIRTUALSCREEN = 78
SM_CYVIRTUALSCREEN = 79

_COMMON_DIGRAPHS = frozenset({"th", "he", "in", "er", "an", "re", "on", "at", "en", "nd", "ti", "es", "or", "te", "of"})
_SLOW_AFTER_CHARS = frozenset({" ", ".", ",", "!", "?", ";", ":"})

MAPVK_VK_TO_VSC = 0
SW_RESTORE = 9
SPI_GETSTICKYKEYS = 0x003A
SPI_SETSTICKYKEYS = 0x003B
SKF_AVAILABLE = 0x00000002
SKF_HOTKEYACTIVE = 0x00000004
SKF_CONFIRMHOTKEY = 0x00000008
VK_CAPITAL = 0x14
VK_SHIFT = 0x10
VK_CONTROL = 0x11
VK_MENU = 0x12
VK_ESCAPE = 0x1B
VK_OEM_3 = 0xC0
VK_OEM_MINUS = 0xBD
VK_OEM_PERIOD = 0xBE

EXTENDED_VIRTUAL_KEYS = frozenset(
    {
        0x21,  # PageUp
        0x22,  # PageDown
        0x23,  # End
        0x24,  # Home
        0x25,  # Left
        0x26,  # Up
        0x27,  # Right
        0x28,  # Down
        0x2D,  # Insert
        0x2E,  # Delete
        0x5B,  # LWin
        0x5C,  # RWin
        0x6F,  # Numpad Divide
        0xA3,  # RCtrl
        0xA5,  # RAlt
    }
)

VK_MAP: Dict[str, int] = {
    "ctrl": 0x11,
    "control": 0x11,
    "lctrl": 0xA2,
    "rctrl": 0xA3,
    "alt": 0x12,
    "ralt": 0xA5,
    "shift": 0x10,
    "win": 0x5B,
    "lwin": 0x5B,
    "rwin": 0x5C,
    "enter": 0x0D,
    "return": 0x0D,
    "esc": 0x1B,
    "escape": 0x1B,
    "tab": 0x09,
    "space": 0x20,
    "backspace": 0x08,
    "capslock": VK_CAPITAL,
    "caps": VK_CAPITAL,
    "insert": 0x2D,
    "ins": 0x2D,
    "delete": 0x2E,
    "del": 0x2E,
    "up": 0x26,
    "down": 0x28,
    "left": 0x25,
    "right": 0x27,
    "home": 0x24,
    "end": 0x23,
    "pageup": 0x21,
    "pagedown": 0x22,
    "f1": 0x70,
    "f2": 0x71,
    "f3": 0x72,
    "f4": 0x73,
    "f5": 0x74,
    "f11": 0x7A,
    "f12": 0x7B,
    "printscreen": 0x2C,
    "prtsc": 0x2C,
    "~": VK_OEM_3,
    "`": VK_OEM_3,
    "tilde": VK_OEM_3,
    "oem_3": VK_OEM_3,
    "-": VK_OEM_MINUS,
    "minus": VK_OEM_MINUS,
    "oem_minus": VK_OEM_MINUS,
    "=": 0xBB,
    "equal": 0xBB,
    "plus": 0xBB,
    ".": VK_OEM_PERIOD,
    "period": VK_OEM_PERIOD,
    "oem_period": VK_OEM_PERIOD,
    "/": 0xBF,
    "numpad0": 0x60,
    "numpad1": 0x61,
    "numpad2": 0x62,
    "numpad3": 0x63,
    "numpad4": 0x64,
    "numpad5": 0x65,
    "numpad6": 0x66,
    "numpad7": 0x67,
    "numpad8": 0x68,
    "numpad9": 0x69,
    "numpad_divide": 0x6F,
    "volume_mute": 0xAD,
    "volume_down": 0xAE,
    "volume_up": 0xAF,
    "media_next": 0xB0,
    "media_prev": 0xB1,
    "media_play_pause": 0xB3,
}
for _c in "abcdefghijklmnopqrstuvwxyz0123456789":
    VK_MAP[_c] = ord(_c.upper())

ULONG_PTR = ctypes.c_size_t


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    ]


class STICKYKEYS(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.UINT),
        ("dwFlags", wintypes.DWORD),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [("mi", MOUSEINPUT), ("ki", KEYBDINPUT), ("hi", HARDWAREINPUT)]


class INPUT(ctypes.Structure):
    _fields_ = [("type", wintypes.DWORD), ("union", _INPUT_UNION)]


class Win32InputInjector:
    """Zero-sleep native Win32 `SendInput` & window focus manager."""

    def __init__(self) -> None:
        self.user32 = ctypes.windll.user32 if sys.platform == "win32" else None
        self.kernel32 = ctypes.windll.kernel32 if sys.platform == "win32" else None
        self.winmm = getattr(ctypes.windll, "winmm", None) if sys.platform == "win32" else None
        self._last_synthetic_xy: Optional[Tuple[int, int]] = None
        self._manual_override_until: float = 0.0
        self._timer_1ms_active: bool = False
        self._orig_stickykeys_flags: Optional[int] = None
        self._init_kernel_guards()
        atexit.register(self._atexit_cleanup)

    def _init_kernel_guards(self) -> None:
        """Locks 1ms multimedia timer granularity and suppresses 5x-Shift StickyKeys popup."""
        if sys.platform != "win32":
            return
        try:
            if self.winmm and int(self.winmm.timeBeginPeriod(1)) == 0:
                self._timer_1ms_active = True
        except Exception:
            pass
        try:
            if self.user32:
                sk = STICKYKEYS(cbSize=ctypes.sizeof(STICKYKEYS), dwFlags=0)
                if self.user32.SystemParametersInfoW(SPI_GETSTICKYKEYS, sk.cbSize, ctypes.byref(sk), 0):
                    self._orig_stickykeys_flags = int(sk.dwFlags)
                    sk.dwFlags = int(sk.dwFlags) & ~(SKF_HOTKEYACTIVE | SKF_CONFIRMHOTKEY)
                    self.user32.SystemParametersInfoW(SPI_SETSTICKYKEYS, sk.cbSize, ctypes.byref(sk), 0)
        except Exception:
            pass

    def _atexit_cleanup(self) -> None:
        """Releases held OS inputs, restores StickyKeys session state, and ends 1ms timer period."""
        try:
            self.release_all_inputs()
        except Exception:
            pass
        if sys.platform == "win32":
            try:
                if self.user32 and self._orig_stickykeys_flags is not None:
                    sk = STICKYKEYS(cbSize=ctypes.sizeof(STICKYKEYS), dwFlags=self._orig_stickykeys_flags)
                    self.user32.SystemParametersInfoW(SPI_SETSTICKYKEYS, sk.cbSize, ctypes.byref(sk), 0)
            except Exception:
                pass
            try:
                if self.winmm and self._timer_1ms_active:
                    self.winmm.timeEndPeriod(1)
                    self._timer_1ms_active = False
            except Exception:
                pass

    def get_screen_size(self) -> Tuple[int, int]:
        if sys.platform == "win32" and self.user32:
            w = int(self.user32.GetSystemMetrics(0) or 1920)
            h = int(self.user32.GetSystemMetrics(1) or 1080)
            return w, h
        return 1920, 1080

    def get_virtual_screen_rect(self) -> Tuple[int, int, int, int]:
        """Returns `(vx, vy, vw, vh)` across the entire Windows virtual desktop."""
        if sys.platform == "win32" and self.user32:
            vx = int(self.user32.GetSystemMetrics(SM_XVIRTUALSCREEN) or 0)
            vy = int(self.user32.GetSystemMetrics(SM_YVIRTUALSCREEN) or 0)
            vw = int(self.user32.GetSystemMetrics(SM_CXVIRTUALSCREEN) or 0)
            vh = int(self.user32.GetSystemMetrics(SM_CYVIRTUALSCREEN) or 0)
            if vw > 0 and vh > 0:
                return vx, vy, vw, vh
        w, h = self.get_screen_size()
        return 0, 0, w, h

    def _to_virtual_abs(self, x: int, y: int) -> Tuple[int, int]:
        """Maps physical `(x, y)` to 0..65535 normalized Virtual Desktop coordinates."""
        vx, vy, vw, vh = self.get_virtual_screen_rect()
        abs_x = int(max(0, min(65535, round(((x - vx) * 65535) / max(1, vw - 1)))))
        abs_y = int(max(0, min(65535, round(((y - vy) * 65535) / max(1, vh - 1)))))
        return abs_x, abs_y

    def _send_inputs(self, items: List[INPUT]) -> int:
        if sys.platform != "win32" or not self.user32 or not items:
            return 0
        arr = (INPUT * len(items))(*items)
        return int(self.user32.SendInput(len(items), arr, ctypes.sizeof(INPUT)))

    def _vk_to_scan(self, vk: int) -> int:
        if sys.platform != "win32" or not self.user32:
            return 0
        return int(self.user32.MapVirtualKeyW(vk, MAPVK_VK_TO_VSC))

    def build_key_input(self, key: str, key_up: bool = False) -> INPUT:
        """Builds KEYBDINPUT populating `wVk`, hardware `wScan`, and `KEYEVENTF_EXTENDEDKEY`."""
        low = key.lower().strip()
        vk = VK_MAP.get(low, ord(low[0].upper()) if len(low) == 1 else 0)
        scan = self._vk_to_scan(vk)
        flags = 0
        if vk in EXTENDED_VIRTUAL_KEYS:
            flags |= KEYEVENTF_EXTENDEDKEY
        if key_up:
            flags |= KEYEVENTF_KEYUP
        return INPUT(type=INPUT_KEYBOARD, union=_INPUT_UNION(ki=KEYBDINPUT(wVk=vk, wScan=scan, dwFlags=flags, time=0, dwExtraInfo=0)))

    def send_hotkey(self, keys: List[str]) -> bool:
        """Injects a multi-key chord (e.g. `['ctrl', 't']`) via Win32 `SendInput` scan codes."""
        if not keys:
            return False
        t0 = time.perf_counter_ns()
        downs = [self.build_key_input(k, key_up=False) for k in keys]
        ups = [self.build_key_input(k, key_up=True) for k in reversed(keys)]
        sent = self._send_inputs(downs + ups)
        telemetry.record_ms("win32_sendinput_ms", (time.perf_counter_ns() - t0) / 1_000_000.0)
        return sent == len(downs) + len(ups)

    def send_unicode_text(self, text: str) -> bool:
        """Types arbitrary Unicode text rapidly via `KEYEVENTF_UNICODE` without layout issues."""
        if not text:
            return True
        t0 = time.perf_counter_ns()
        items: List[INPUT] = []
        norm = text.replace("\r\n", "\n").replace("\r", "\n")
        for ch in norm:
            if ch == "\n":
                items.append(self.build_key_input("enter", key_up=False))
                items.append(self.build_key_input("enter", key_up=True))
                continue
            code = ord(ch)
            if code <= 0xFFFF:
                items.append(INPUT(type=INPUT_KEYBOARD, union=_INPUT_UNION(ki=KEYBDINPUT(wVk=0, wScan=code, dwFlags=KEYEVENTF_UNICODE, time=0, dwExtraInfo=0))))
                items.append(INPUT(type=INPUT_KEYBOARD, union=_INPUT_UNION(ki=KEYBDINPUT(wVk=0, wScan=code, dwFlags=KEYEVENTF_UNICODE | KEYEVENTF_KEYUP, time=0, dwExtraInfo=0))))
            else:
                # Encode supplementary Unicode planes (e.g., emojis) as UTF-16 surrogate pairs
                raw_units = ch.encode("utf-16-le")
                for idx in range(0, len(raw_units), 2):
                    unit = int.from_bytes(raw_units[idx : idx + 2], "little")
                    items.append(INPUT(type=INPUT_KEYBOARD, union=_INPUT_UNION(ki=KEYBDINPUT(wVk=0, wScan=unit, dwFlags=KEYEVENTF_UNICODE, time=0, dwExtraInfo=0))))
                    items.append(INPUT(type=INPUT_KEYBOARD, union=_INPUT_UNION(ki=KEYBDINPUT(wVk=0, wScan=unit, dwFlags=KEYEVENTF_UNICODE | KEYEVENTF_KEYUP, time=0, dwExtraInfo=0))))
        sent = 0
        # Send in bounded batches so Windows SendInput buffer limits never truncate long paragraphs
        batch_size = 128
        for start in range(0, len(items), batch_size):
            sent += self._send_inputs(items[start : start + batch_size])
        telemetry.record_ms("win32_sendinput_ms", (time.perf_counter_ns() - t0) / 1_000_000.0)
        return sent == len(items)

    def _send_mouse_abs(self, x: int, y: int) -> bool:
        """Moves cursor to physical `(x, y)` via Virtual Desktop absolute `SendInput`."""
        nx, ny = self._to_virtual_abs(int(x), int(y))
        inp = INPUT(
            type=INPUT_MOUSE,
            union=_INPUT_UNION(
                mi=MOUSEINPUT(
                    dx=nx,
                    dy=ny,
                    mouseData=0,
                    dwFlags=MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK,
                    time=0,
                    dwExtraInfo=0,
                )
            ),
        )
        ok = self._send_inputs([inp]) == 1
        if ok:
            self._last_synthetic_xy = (int(x), int(y))
        return ok

    def move_mouse_abs(self, x: int, y: int) -> bool:
        """Moves cursor to pixel `(x, y)` using normalized Virtual Desktop `MOUSEEVENTF_ABSOLUTE` coordinates."""
        return self._send_mouse_abs(x, y)

    def click_at(self, x: int, y: int, button: str = "left", double: bool = False) -> bool:
        """Moves cursor and injects hardware mouse click(s) at `(x, y)`."""
        self.move_mouse_abs(x, y)
        if button == "right":
            down_f, up_f = MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP
        elif button == "middle":
            down_f, up_f = MOUSEEVENTF_MIDDLEDOWN, MOUSEEVENTF_MIDDLEUP
        else:
            down_f, up_f = MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP

        click_pair = [
            INPUT(type=INPUT_MOUSE, union=_INPUT_UNION(mi=MOUSEINPUT(dx=0, dy=0, mouseData=0, dwFlags=down_f, time=0, dwExtraInfo=0))),
            INPUT(type=INPUT_MOUSE, union=_INPUT_UNION(mi=MOUSEINPUT(dx=0, dy=0, mouseData=0, dwFlags=up_f, time=0, dwExtraInfo=0))),
        ]
        seq = click_pair * 2 if double else click_pair
        return self._send_inputs(seq) == len(seq)

    def get_cursor_pos(self) -> Tuple[int, int]:
        """Returns current OS physical cursor coordinates `(x, y)` via Win32 `GetCursorPos`."""
        if sys.platform == "win32" and self.user32:
            try:
                pt = wintypes.POINT()
                if self.user32.GetCursorPos(ctypes.byref(pt)):
                    return int(pt.x), int(pt.y)
            except Exception:
                pass
        return (0, 0)

    def ballistic_move(self, x: int, y: int, duration_ms: Optional[int] = None, target_w: int = 32) -> bool:
        """
        Fitts's Law + Minimum-Jerk 125 Hz cursor trajectory with capped Cubic-Bezier arc
        (`min(30.0, dist * 0.07)`), explicit final absolute snap, and 18ms hover settle.
        """
        from core.state_machine import state_machine

        if state_machine.is_aborted():
            return False

        target_x, target_y = int(x), int(y)
        sx, sy = self.get_cursor_pos()
        dx, dy = float(target_x - sx), float(target_y - sy)
        dist = math.hypot(dx, dy)

        if duration_ms is not None and duration_ms < 50:
            dur_s = max(0.015, float(duration_ms) / 1000.0)
        else:
            fitts_t = 0.08 + 0.065 * math.log2(dist / max(8.0, float(target_w)) + 1.0)
            dur_s = max(0.09, min(0.50, fitts_t))

        dt = 0.008  # 125 Hz evaluation
        steps = max(3, int(round(dur_s / dt)))

        # Capped perpendicular Bézier arc offset so cursor avoids accidental hover popups
        arc_mag = min(30.0, dist * 0.07)
        if dist > 1e-3:
            perp_x, perp_y = -dy / dist, dx / dist
        else:
            perp_x, perp_y = 0.0, 0.0
        ctrl1_x = sx + dx * 0.35 + perp_x * arc_mag * 0.65
        ctrl1_y = sy + dy * 0.35 + perp_y * arc_mag * 0.65
        ctrl2_x = sx + dx * 0.78 + perp_x * arc_mag * 0.35
        ctrl2_y = sy + dy * 0.78 + perp_y * arc_mag * 0.35

        if dist > 4.0:
            for i in range(1, steps + 1):
                if state_machine.is_aborted():
                    return False
                u = float(i) / float(steps)
                # Minimum-Jerk polynomial bell curve velocity profile
                t = (10.0 * (u ** 3)) - (15.0 * (u ** 4)) + (6.0 * (u ** 5))
                inv = 1.0 - t
                bx = (
                    (inv ** 3) * sx
                    + 3.0 * (inv ** 2) * t * ctrl1_x
                    + 3.0 * inv * (t ** 2) * ctrl2_x
                    + (t ** 3) * target_x
                )
                by = (
                    (inv ** 3) * sy
                    + 3.0 * (inv ** 2) * t * ctrl1_y
                    + 3.0 * inv * (t ** 2) * ctrl2_y
                    + (t ** 3) * target_y
                )
                self.move_mouse_abs(int(round(bx)), int(round(by)))
                if i < steps:
                    time.sleep(dt)

        # Final explicit absolute snap + 18ms settle to prevent physical drift before clicking
        self._send_mouse_abs(target_x, target_y)
        time.sleep(0.018)
        return not state_machine.is_aborted()

    def ballistic_move_and_click(
        self,
        x: int,
        y: int,
        duration_ms: Optional[int] = None,
        button: str = "left",
        double: bool = False,
        emit_reticle: bool = True,
        target_w: int = 32,
        expected_hwnd: Optional[int] = None,
    ) -> bool:
        """
        Fitts's Law + Minimum-Jerk physical mouse glide to `(x, y)` + SoM reticle flash
        + final absolute snap & 18ms hover settle + pre-click HWND guard + `SendInput` click.
        """
        from core.state_machine import state_machine

        if state_machine.is_aborted():
            return False

        target_x, target_y = int(x), int(y)
        if emit_reticle:
            try:
                from core.event_bus import event_bus

                event_bus.publish(
                    "ui/som_marks",
                    {
                        "marks": [
                            {
                                "id": 0,
                                "rect": (max(0, target_x - 24), max(0, target_y - 16), 48, 32),
                                "label": "TARGET",
                                "source": "live_vision",
                            }
                        ]
                    },
                    source="win32_input",
                )
            except Exception:
                pass

        t0 = time.perf_counter_ns()
        if not self.ballistic_move(target_x, target_y, duration_ms=duration_ms, target_w=target_w):
            return False

        # Pre-click hover verification: abort click if foreground HWND shifted unexpectedly during glide
        if expected_hwnd and sys.platform == "win32" and self.user32:
            cur_hwnd = int(self.user32.GetForegroundWindow() or 0)
            if cur_hwnd and cur_hwnd != int(expected_hwnd):
                logger.warning(
                    "Pre-click HWND verification aborted click: expected=%s got=%s",
                    expected_hwnd,
                    cur_hwnd,
                )
                return False

        ok = self.click_at(target_x, target_y, button=button, double=double)
        telemetry.record_ms("ballistic_click_ms", (time.perf_counter_ns() - t0) / 1_000_000.0)
        return ok

    def borrow_pointer_and_click(
        self,
        x: int,
        y: int,
        *,
        button: str = "left",
        double: bool = False,
        duration_ms: Optional[int] = 65,
        restore_pointer: bool = True,
        expected_hwnd: Optional[int] = None,
        guard_duplicates: bool = True,
    ) -> bool:
        """
        OpenSky Pointer-Borrow Pattern:
        1. Waits cleanly if user is physically holding a mouse button (never interrupts a drag).
        2. Checks Duplicate-Click Circuit Breaker against unchanged local screen patch.
        3. Records `home` pointer position, glides to `(x, y)` with HWND guard, clicks once,
        4. Restores physical pointer cleanly back to `home` (+ any small user drift <= 200px).
        """
        from automation.input_stability_guard import input_stability_guard

        target_x, target_y = int(x), int(y)
        for _ in range(30):
            if not input_stability_guard.is_mouse_button_pressed():
                break
            time.sleep(0.015)
        else:
            logger.warning("borrow_pointer_and_click aborted: user is physically pressing mouse.")
            return False

        fg_hwnd = int(expected_hwnd or (self.get_foreground_info().get("hwnd") or 0))
        before_digest = input_stability_guard.capture_local_patch_digest(target_x, target_y) if guard_duplicates else None
        if guard_duplicates:
            allowed, reason = input_stability_guard.check_repeat_click_allowed(
                "double_click" if double else f"{button}_click",
                target_x,
                target_y,
                hwnd=fg_hwnd,
                patch_digest=before_digest,
            )
            if not allowed:
                logger.warning("Duplicate click blocked: %s", reason)
                return False

        home_x, home_y = self.get_cursor_pos()
        ok = False
        try:
            ok = self.ballistic_move_and_click(
                target_x,
                target_y,
                duration_ms=duration_ms,
                button=button,
                double=double,
                expected_hwnd=expected_hwnd,
            )
            if ok and guard_duplicates:
                time.sleep(0.03)
                after_digest = input_stability_guard.capture_local_patch_digest(target_x, target_y)
                input_stability_guard.record_post_click_effect(
                    "double_click" if double else f"{button}_click",
                    target_x,
                    target_y,
                    hwnd=fg_hwnd,
                    before_digest=before_digest,
                    after_digest=after_digest,
                )
        finally:
            if restore_pointer and ok:
                cur_x, cur_y = self.get_cursor_pos()
                dx = cur_x - target_x
                dy = cur_y - target_y
                if math.hypot(dx, dy) > 200.0 or (cur_x == home_x and cur_y == home_y):
                    dx, dy = 0, 0
                self._send_mouse_abs(int(home_x + dx), int(home_y + dy))
        return ok

    def drag_and_drop(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 180) -> bool:
        """Left-button press at `(x1, y1)`, Minimum-Jerk drag to `(x2, y2)`, and release."""
        if not self.ballistic_move(x1, y1, duration_ms=60):
            return False
        ax1, ay1 = self._to_virtual_abs(int(x1), int(y1))
        down_mi = MOUSEINPUT(
            dx=ax1, dy=ay1, mouseData=0,
            dwFlags=MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK | MOUSEEVENTF_LEFTDOWN,
            time=0, dwExtraInfo=0,
        )
        self._send_inputs([INPUT(type=INPUT_MOUSE, union=_INPUT_UNION(mi=down_mi))])
        time.sleep(0.025)
        self.ballistic_move(x2, y2, duration_ms=duration_ms)
        time.sleep(0.02)
        ax2, ay2 = self._to_virtual_abs(int(x2), int(y2))
        up_mi = MOUSEINPUT(
            dx=ax2, dy=ay2, mouseData=0,
            dwFlags=MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK | MOUSEEVENTF_LEFTUP,
            time=0, dwExtraInfo=0,
        )
        self._send_inputs([INPUT(type=INPUT_MOUSE, union=_INPUT_UNION(mi=up_mi))])
        return True

    def type_text(self, text: str, human_rhythm: bool = True) -> bool:
        """
        Types Unicode text via `KEYEVENTF_UNICODE` with natural human typing rhythm
        (~85 WPM baseline, 35% faster on common English digraphs, 40% slower after spaces/punctuation).
        """
        if not text:
            return True
        if not human_rhythm:
            return self.send_unicode_text(text)

        from core.state_machine import state_machine

        base_delay = 0.048  # ~85 WPM effective with digraph & punctuation modulation
        prev_ch = ""
        sent_ok = True
        for ch in text:
            if state_machine.is_aborted():
                return False
            if not self.send_unicode_text(ch):
                sent_ok = False
            delay = base_delay * random.uniform(0.85, 1.15)
            digraph = (prev_ch + ch).lower()
            if digraph in _COMMON_DIGRAPHS:
                delay *= 0.65  # 35% faster on common English digraphs
            elif prev_ch in _SLOW_AFTER_CHARS:
                delay *= 1.40  # 40% slower after punctuation/spaces
            time.sleep(delay)
            prev_ch = ch
        return sent_ok

    def press_key(self, key: str, hold_ms: int = 0) -> bool:
        """Presses and releases a single virtual key with ScanCode and optional hold duration."""
        if hold_ms <= 0:
            return self.send_hotkey([key])
        down = self.build_key_input(key, key_up=False)
        up = self.build_key_input(key, key_up=True)
        ok_down = self._send_inputs([down]) == 1
        time.sleep(max(0.001, float(hold_ms) / 1000.0))
        ok_up = self._send_inputs([up]) == 1
        return ok_down and ok_up

    def ensure_capslock_off(self) -> bool:
        """Checks CapsLock toggle bit and disables CapsLock so hotkeys (`Shift+A`, `G`, `E`, `S`) stay canonical."""
        if sys.platform != "win32" or not self.user32:
            return True
        try:
            if int(self.user32.GetKeyState(VK_CAPITAL)) & 1:
                return self.press_key("capslock")
            return True
        except Exception:
            return False

    def release_all_inputs(self) -> bool:
        """Fail-safe sanitizer: explicitly releases LMB, RMB, MMB and modifier/Pie/Escape scan codes."""
        items: List[INPUT] = [
            INPUT(type=INPUT_MOUSE, union=_INPUT_UNION(mi=MOUSEINPUT(dx=0, dy=0, mouseData=0, dwFlags=MOUSEEVENTF_LEFTUP, time=0, dwExtraInfo=0))),
            INPUT(type=INPUT_MOUSE, union=_INPUT_UNION(mi=MOUSEINPUT(dx=0, dy=0, mouseData=0, dwFlags=MOUSEEVENTF_RIGHTUP, time=0, dwExtraInfo=0))),
            INPUT(type=INPUT_MOUSE, union=_INPUT_UNION(mi=MOUSEINPUT(dx=0, dy=0, mouseData=0, dwFlags=MOUSEEVENTF_MIDDLEUP, time=0, dwExtraInfo=0))),
            self.build_key_input("shift", key_up=True),
            self.build_key_input("ctrl", key_up=True),
            self.build_key_input("alt", key_up=True),
            self.build_key_input("tilde", key_up=True),
            self.build_key_input("esc", key_up=True),
        ]
        sent = self._send_inputs(items)
        return sent == len(items)

    def check_user_mouse_override(self) -> bool:
        """Yields control for 3.0s if actual physical cursor moved >20px from last Ultron coordinate."""
        now = time.perf_counter()
        if self._last_synthetic_xy is not None:
            ax, ay = self.get_cursor_pos()
            lx, ly = self._last_synthetic_xy
            if math.hypot(ax - lx, ay - ly) > 20.0:
                self._manual_override_until = now + 3.0
                self._last_synthetic_xy = (ax, ay)
                return True
        return now < self._manual_override_until

    def reset_manual_override(self) -> None:
        """Clears any active physical-mouse override cooldown."""
        self._manual_override_until = 0.0
        self._last_synthetic_xy = None

    def _mouse_button_event(self, dw_flags: int, mouse_data: int = 0) -> bool:
        inp = INPUT(
            type=INPUT_MOUSE,
            union=_INPUT_UNION(mi=MOUSEINPUT(dx=0, dy=0, mouseData=mouse_data, dwFlags=dw_flags, time=0, dwExtraInfo=0)),
        )
        return self._send_inputs([inp]) == 1

    def middle_mouse_drag(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        hold_shift: bool = False,
        hold_ctrl: bool = False,
        duration: float = 0.20,
    ) -> bool:
        """Holds MMB (+ optional Shift for Pan / Ctrl for Dolly Zoom), glides via Minimum-Jerk, releases in finally."""
        if not self.ballistic_move(int(x1), int(y1), duration_ms=45):
            return False
        held_mods: List[str] = []
        mmb_down = False
        try:
            if hold_shift:
                self._send_inputs([self.build_key_input("shift", key_up=False)])
                held_mods.append("shift")
            if hold_ctrl:
                self._send_inputs([self.build_key_input("ctrl", key_up=False)])
                held_mods.append("ctrl")
            if held_mods:
                time.sleep(0.012)
            mmb_down = self._mouse_button_event(MOUSEEVENTF_MIDDLEDOWN)
            time.sleep(0.015)
            dur_ms = max(25, min(600, int(round(float(duration) * 1000.0))))
            return self.ballistic_move(int(x2), int(y2), duration_ms=dur_ms)
        finally:
            if mmb_down:
                self._mouse_button_event(MOUSEEVENTF_MIDDLEUP)
            for mod in reversed(held_mods):
                self._send_inputs([self.build_key_input(mod, key_up=True)])

    def box_select_drag(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        mode: str = "b",
        duration: float = 0.18,
    ) -> bool:
        """Moves to `(x1, y1)`, taps selection mode key (default `'b'`), drags LMB to `(x2, y2)`, releases cleanly."""
        if not self.ballistic_move(int(x1), int(y1), duration_ms=45):
            return False
        if mode:
            self.press_key(mode)
            time.sleep(0.025)
        lmb_down = False
        try:
            lmb_down = self._mouse_button_event(MOUSEEVENTF_LEFTDOWN)
            time.sleep(0.015)
            dur_ms = max(25, min(600, int(round(float(duration) * 1000.0))))
            return self.ballistic_move(int(x2), int(y2), duration_ms=dur_ms)
        finally:
            if lmb_down:
                self._mouse_button_event(MOUSEEVENTF_LEFTUP)

    def smooth_scroll(self, ticks: int, x: Optional[int] = None, y: Optional[int] = None) -> bool:
        """Fires `MOUSEEVENTF_WHEEL` in smooth `120 * sign` increments spaced `10ms` apart."""
        count = abs(int(ticks))
        if count <= 0:
            return True
        if x is not None and y is not None:
            if not self.ballistic_move(int(x), int(y), duration_ms=40):
                return False
        delta = 120 if int(ticks) > 0 else -120
        ok = True
        for i in range(count):
            if not self._mouse_button_event(MOUSEEVENTF_WHEEL, mouse_data=delta & 0xFFFFFFFF):
                ok = False
            if i + 1 < count:
                time.sleep(0.010)
        return ok

    def blender_pie_view(self, vcx: int, vcy: int, view_dir: str) -> bool:
        """
        Universal Numpad-free orthographic camera switcher via Blender's Backtick/Tilde (`~` / `VK_OEM_3`)
        View Pie Menu, with explicit support for `numpad1/3/7/5`.
        """
        self.ensure_capslock_off()
        norm = (view_dir or "").strip().lower()
        if norm in {"numpad1", "numpad3", "numpad5", "numpad7"}:
            if not self.ballistic_move(int(vcx), int(vcy), duration_ms=35):
                return False
            return self.press_key(norm)

        pie_offsets: Dict[str, Tuple[int, int]] = {
            "front": (-95, 0),
            "right": (95, 0),
            "top": (0, -95),
            "bottom": (0, 95),
            "frame_selected": (-70, 70),
            "left": (-70, -70),
            "back": (70, -70),
            "camera": (70, 70),
        }
        if norm not in pie_offsets:
            logger.warning("Unknown blender_pie_view direction: %s", view_dir)
            return False
        dx, dy = pie_offsets[norm]
        if not self.ballistic_move(int(vcx), int(vcy), duration_ms=40):
            return False
        held = False
        try:
            held = self._send_inputs([self.build_key_input("tilde", key_up=False)]) == 1
            time.sleep(0.045)
            ok = self.ballistic_move(int(vcx) + dx, int(vcy) + dy, duration_ms=40)
            time.sleep(0.015)
            return ok
        finally:
            if held:
                self._send_inputs([self.build_key_input("tilde", key_up=True)])

    def modal_transform_glide(
        self,
        vcx: int,
        vcy: int,
        key_str: str,
        dx: int = 0,
        dy: int = 0,
        axis: Optional[str] = None,
        numeric_val: Optional[Any] = None,
        wheel_ticks: int = 0,
        confirm: bool = True,
    ) -> bool:
        """
        Executes a Blender modal transform (`g`, `s`, `r`, `e`, `i`, `ctrl+b`, `ctrl+r`) with optional
        axis lock, visible Minimum-Jerk glide, smooth scroll ticks, ScanCode numeric input, and
        guaranteed modal termination (`Enter` or `Esc`).
        """
        self.ensure_capslock_off()
        if not self.ballistic_move(int(vcx), int(vcy), duration_ms=40):
            return False

        entered_modal = False
        try:
            chord = [part.strip().lower() for part in str(key_str).split("+") if part.strip()]
            if not chord:
                return False
            entered_modal = self.send_hotkey(chord) if len(chord) > 1 else self.press_key(chord[0])
            if not entered_modal:
                return False
            time.sleep(0.030)

            if axis:
                ax_parts = [part.strip().lower() for part in str(axis).split("+") if part.strip()]
                if len(ax_parts) > 1:
                    self.send_hotkey(ax_parts)
                elif ax_parts:
                    self.press_key(ax_parts[0])
                time.sleep(0.020)

            if dx != 0 or dy != 0:
                self.ballistic_move(int(vcx) + int(dx), int(vcy) + int(dy), duration_ms=90)

            if int(wheel_ticks) != 0:
                self.smooth_scroll(int(wheel_ticks))
                time.sleep(0.020)

            if numeric_val is not None:
                val_str = f"{float(numeric_val):.6f}".rstrip("0").rstrip(".") if isinstance(numeric_val, float) else str(numeric_val).strip()
                if val_str in {"", "-0"}:
                    val_str = "0"
                for ch in val_str:
                    if ch == "-":
                        self.press_key("oem_minus")
                    elif ch == ".":
                        self.press_key("oem_period")
                    elif ch.isdigit():
                        self.press_key(ch)
                    time.sleep(0.012)

            time.sleep(0.020)
            return True
        except Exception as exc:
            logger.warning("modal_transform_glide error: %s", exc)
            confirm = False
            return False
        finally:
            if entered_modal:
                self.press_key("enter" if confirm else "esc")
                time.sleep(0.020)

    def blender_f3_command(
        self,
        cmd_name: str,
        vcx: Optional[int] = None,
        vcy: Optional[int] = None,
    ) -> bool:
        """Executes a Blender F3 Operator Search command externally via ScanCodes (`F3` -> query -> `Enter`)."""
        cmd = (cmd_name or "").strip()
        if not cmd:
            return False
        self.ensure_capslock_off()
        if vcx is not None and vcy is not None:
            if not self.ballistic_move(int(vcx), int(vcy), duration_ms=35):
                return False
        if not self.press_key("f3"):
            return False
        time.sleep(0.090)
        ok_type = self.type_text(cmd, human_rhythm=False)
        time.sleep(0.060)
        ok_enter = self.press_key("enter")
        return ok_type and ok_enter

    def click_clear_and_write(
        self,
        x: int,
        y: int,
        text: str,
        clear_first: bool = True,
        submit_key: str = "enter",
        duration_ms: int = 90,
    ) -> bool:
        """Moves mouse to `(x, y)`, clicks, clears existing field via Ctrl+A + Backspace, types text, and submits."""
        from core.state_machine import state_machine

        if not self.ballistic_move_and_click(x, y, duration_ms=duration_ms, button="left", double=False):
            return False
        time.sleep(0.045)
        if state_machine.is_aborted():
            return False

        if clear_first:
            self.send_hotkey(["ctrl", "a"])
            time.sleep(0.015)
            self.send_hotkey(["backspace"])
            time.sleep(0.015)

        ok = self.send_unicode_text(str(text or ""))
        if submit_key and ok and not state_machine.is_aborted():
            key_norm = str(submit_key).strip().lower()
            if key_norm:
                time.sleep(0.020)
                self.send_hotkey([key_norm])
        return ok

    def scroll(self, clicks: int = -3) -> bool:
        """Scrolls mouse wheel (`clicks > 0` up, `clicks < 0` down)."""
        inp = INPUT(
            type=INPUT_MOUSE,
            union=_INPUT_UNION(mi=MOUSEINPUT(dx=0, dy=0, mouseData=int(clicks * 120) & 0xFFFFFFFF, dwFlags=MOUSEEVENTF_WHEEL, time=0, dwExtraInfo=0)),
        )
        return self._send_inputs([inp]) == 1

    def _safe_window_title(self, hwnd: int, pid_val: int = 0) -> str:
        """Reads window title without deadlocking on own blocked Qt UI thread or hung apps."""
        if sys.platform != "win32" or not self.user32 or not hwnd:
            return ""
        if pid_val == os.getpid() and threading.current_thread() is not threading.main_thread():
            return "Project Ultron"
        try:
            buf = ctypes.create_unicode_buffer(256)
            res = wintypes.DWORD(0)
            ok = self.user32.SendMessageTimeoutW(hwnd, 0x000D, 256, buf, 0x0002, 40, ctypes.byref(res))
            if ok:
                return buf.value
        except Exception:
            pass
        return ""

    def get_window_rect(self, hwnd: int) -> Tuple[int, int, int, int]:
        """Returns `(left, top, right, bottom)` for `hwnd`, falling back to full screen bounds."""
        if sys.platform == "win32" and self.user32 and hwnd:
            try:
                rect = wintypes.RECT()
                if self.user32.GetWindowRect(hwnd, ctypes.byref(rect)):
                    if rect.right > rect.left and rect.bottom > rect.top:
                        return (int(rect.left), int(rect.top), int(rect.right), int(rect.bottom))
            except Exception:
                pass
        w, h = self.get_screen_size()
        return (0, 0, w, h)

    def get_foreground_info(self) -> Dict[str, Any]:
        """Returns foreground HWND, title, PID, executable name, and bounding rect."""
        if sys.platform != "win32" or not self.user32:
            return {"hwnd": 0, "title": "", "pid": 0, "exe": "", "rect": (0, 0, 1920, 1080)}
        hwnd = int(self.user32.GetForegroundWindow())
        pid = wintypes.DWORD(0)
        if hwnd:
            self.user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        pid_val = int(pid.value)
        title = self._safe_window_title(hwnd, pid_val)
        exe_name = ""
        if pid_val:
            try:
                exe_name = psutil.Process(pid_val).name()
            except Exception:
                exe_name = ""
        rect = self.get_window_rect(hwnd)
        info = {"hwnd": hwnd, "title": title, "pid": pid_val, "exe": exe_name, "rect": rect}
        state_store.update_desktop(
            foreground_hwnd=hwnd,
            foreground_pid=pid_val,
            foreground_title=title,
            foreground_exe=exe_name,
        )
        return info

    def is_window_valid(self, hwnd: int) -> bool:
        """Checks whether a Win32 HWND currently exists and is visible."""
        if sys.platform != "win32" or not self.user32 or not hwnd:
            return False
        try:
            return bool(self.user32.IsWindow(int(hwnd)) and self.user32.IsWindowVisible(int(hwnd)))
        except Exception:
            return False

    def restore_last_external_focus(self) -> bool:
        """Restores foreground focus to the last active non-Ultron external application."""
        ext = state_store.get_last_external_target()
        hwnd = int(ext.get("hwnd", 0) or 0)
        if hwnd and self.is_window_valid(hwnd):
            if self.focus_window(hwnd):
                return True
        exe = (ext.get("exe") or "").strip()
        if exe:
            return self.force_foreground_window(exe, timeout_sec=1.5)
        title = (ext.get("title") or "").strip()
        if title:
            return self.force_foreground_window(title, timeout_sec=1.5)
        return False

    def focus_window(self, hwnd: int) -> bool:
        """Focuses a window reliably bypassing Windows foreground lock via `AttachThreadInput`."""
        if sys.platform != "win32" or not self.user32 or not self.kernel32 or not hwnd:
            return False
        fg_tid = 0
        target_tid = 0
        cur_tid = 0
        attached_fg = False
        attached_tgt = False
        try:
            if self.user32.IsIconic(hwnd):
                self.user32.ShowWindow(hwnd, SW_RESTORE)
            else:
                self.user32.ShowWindow(hwnd, 5)  # SW_SHOW
            fg = int(self.user32.GetForegroundWindow())
            fg_tid = int(self.user32.GetWindowThreadProcessId(fg, None)) if fg else 0
            target_tid = int(self.user32.GetWindowThreadProcessId(int(hwnd), None))
            cur_tid = int(self.kernel32.GetCurrentThreadId())
            if fg_tid and fg_tid != cur_tid:
                attached_fg = bool(self.user32.AttachThreadInput(cur_tid, fg_tid, True))
            if target_tid and target_tid != cur_tid and target_tid != fg_tid:
                attached_tgt = bool(self.user32.AttachThreadInput(cur_tid, target_tid, True))
            self.user32.BringWindowToTop(hwnd)
            ok = bool(self.user32.SetForegroundWindow(hwnd))
            return ok
        except Exception as exc:
            logger.debug("focus_window error: %s", exc)
            return False
        finally:
            if attached_tgt and target_tid:
                try:
                    self.user32.AttachThreadInput(cur_tid, target_tid, False)
                except Exception:
                    pass
            if attached_fg and fg_tid:
                try:
                    self.user32.AttachThreadInput(cur_tid, fg_tid, False)
                except Exception:
                    pass

    def find_window_by_title_or_exe(self, query: str) -> Optional[int]:
        """Enumerates visible top-level windows and returns best matching HWND."""
        if sys.platform != "win32" or not self.user32:
            return None
        q = (query or "").strip().lower()
        if not q:
            return None
        matches: List[Tuple[int, str, str]] = []
        WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

        def _cb(hwnd: int, _lparam: int) -> bool:
            if not self.user32.IsWindowVisible(hwnd):
                return True
            pid = wintypes.DWORD(0)
            self.user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
            pid_val = int(pid.value)
            if pid_val == 0 or pid_val == os.getpid():
                return True
            exe = ""
            try:
                exe = psutil.Process(pid_val).name().lower()
            except Exception:
                pass
            title = self._safe_window_title(hwnd, pid_val)
            if not title and not exe:
                return True
            if q in title.lower() or q in exe:
                matches.append((int(hwnd), title, exe))
            return True

        self.user32.EnumWindows(WNDENUMPROC(_cb), 0)
        return matches[0][0] if matches else None

    def force_foreground_window(self, target_exe_or_title: str, timeout_sec: float = 3.0) -> bool:
        """
        Polls until a window matching `target_exe_or_title` is found, focused,
        and verified in the Windows foreground (or `timeout_sec` expires).
        """
        q = (target_exe_or_title or "").strip().lower()
        if not q or sys.platform != "win32" or not self.user32:
            return False

        q_stem = q[:-4] if q.endswith(".exe") else q
        deadline = time.monotonic() + max(0.1, float(timeout_sec))
        while time.monotonic() < deadline:
            fg = self.get_foreground_info()
            fg_exe = (fg.get("exe") or "").lower()
            fg_title = (fg.get("title") or "").lower()
            if q_stem and (q_stem in fg_exe or q_stem in fg_title):
                return True

            hwnd = self.find_window_by_title_or_exe(q_stem)
            if hwnd:
                self.focus_window(hwnd)
                fg2 = self.get_foreground_info()
                fg2_exe = (fg2.get("exe") or "").lower()
                fg2_title = (fg2.get("title") or "").lower()
                if q_stem in fg2_exe or q_stem in fg2_title:
                    return True
            time.sleep(0.1)
        return False

    def get_clipboard_text(self) -> Optional[str]:
        """Reads CF_UNICODETEXT directly from the Win32 clipboard (empty-safe & lock-retried)."""
        if sys.platform != "win32" or not self.user32 or not self.kernel32:
            return None
        cf_unicode = 13
        user32 = self.user32
        kernel32 = self.kernel32
        kernel32.GlobalLock.argtypes = [ctypes.c_void_p]
        kernel32.GlobalLock.restype = ctypes.c_void_p
        kernel32.GlobalUnlock.argtypes = [ctypes.c_void_p]
        kernel32.GlobalUnlock.restype = wintypes.BOOL
        user32.GetClipboardData.argtypes = [wintypes.UINT]
        user32.GetClipboardData.restype = ctypes.c_void_p

        for _ in range(5):
            if user32.OpenClipboard(None):
                try:
                    if not user32.IsClipboardFormatAvailable(cf_unicode):
                        return None
                    handle = user32.GetClipboardData(cf_unicode)
                    if not handle:
                        return None
                    ptr = kernel32.GlobalLock(handle)
                    if not ptr:
                        return None
                    try:
                        return ctypes.wstring_at(ptr)
                    finally:
                        kernel32.GlobalUnlock(handle)
                except Exception:
                    return None
                finally:
                    user32.CloseClipboard()
            time.sleep(0.015)
        return None

    def _write_clipboard_bytes(self, cf_format: int, payload: bytes) -> bool:
        """Atomically writes raw bytes into Win32 clipboard under `cf_format`."""
        if sys.platform != "win32" or not self.user32 or not self.kernel32 or not payload:
            return False
        gmem_moveable = 0x0002
        user32 = self.user32
        kernel32 = self.kernel32
        kernel32.GlobalAlloc.argtypes = [wintypes.UINT, ctypes.c_size_t]
        kernel32.GlobalAlloc.restype = ctypes.c_void_p
        kernel32.GlobalLock.argtypes = [ctypes.c_void_p]
        kernel32.GlobalLock.restype = ctypes.c_void_p
        kernel32.GlobalUnlock.argtypes = [ctypes.c_void_p]
        kernel32.GlobalUnlock.restype = wintypes.BOOL
        kernel32.GlobalFree.argtypes = [ctypes.c_void_p]
        kernel32.GlobalFree.restype = ctypes.c_void_p
        user32.SetClipboardData.argtypes = [wintypes.UINT, ctypes.c_void_p]
        user32.SetClipboardData.restype = ctypes.c_void_p

        for _ in range(6):
            if user32.OpenClipboard(None):
                h_mem = None
                try:
                    user32.EmptyClipboard()
                    h_mem = kernel32.GlobalAlloc(gmem_moveable, len(payload))
                    if not h_mem:
                        return False
                    ptr = kernel32.GlobalLock(h_mem)
                    if not ptr:
                        kernel32.GlobalFree(h_mem)
                        return False
                    ctypes.memmove(ptr, payload, len(payload))
                    kernel32.GlobalUnlock(h_mem)
                    res = user32.SetClipboardData(cf_format, h_mem)
                    if not res:
                        kernel32.GlobalFree(h_mem)
                        return False
                    h_mem = None  # System now owns clipboard memory
                    return True
                except Exception:
                    if h_mem:
                        kernel32.GlobalFree(h_mem)
                    return False
                finally:
                    user32.CloseClipboard()
            time.sleep(0.015)
        return False

    def set_clipboard_text(self, text: str) -> bool:
        """Writes CF_UNICODETEXT atomically to the Win32 clipboard without third-party dependencies."""
        encoded = (str(text) + "\0").encode("utf-16-le")
        return self._write_clipboard_bytes(13, encoded)

    def set_clipboard_dib(self, dib_bytes: bytes) -> bool:
        """Writes a CF_DIB (BITMAPINFOHEADER + pixels) image payload atomically to Windows Clipboard."""
        return self._write_clipboard_bytes(8, dib_bytes)  # CF_DIB = 8

    def get_clipboard_sequence_number(self) -> int:
        """Returns Win32 clipboard ownership sequence counter (0 outside Win32 or unavailable)."""
        if sys.platform != "win32" or not self.user32:
            return 0
        try:
            return int(self.user32.GetClipboardSequenceNumber())
        except Exception:
            return 0

    def paste_text_preserve_clipboard(self, text: str, restore_delay_s: float = 0.08) -> bool:
        """
        Atomically pastes arbitrary multiline text via Ctrl+V while preserving the user's
        prior clipboard text afterwards. Verifies Win32 `GetClipboardSequenceNumber` ownership
        before pasting AND before restoring so a newer user copy is never overwritten.
        """
        if not text:
            return True
        prev_clip = self.get_clipboard_text()
        seq_before = self.get_clipboard_sequence_number()
        norm = str(text).replace("\r\n", "\n").replace("\r", "\n").replace("\n", "\r\n")
        if not self.set_clipboard_text(norm):
            return self.send_unicode_text(str(text))
        seq_after_set = self.get_clipboard_sequence_number()
        track_seq = seq_after_set != 0 and seq_after_set != seq_before
        time.sleep(0.025)
        try:
            if track_seq and self.get_clipboard_sequence_number() != seq_after_set:
                logger.warning("Clipboard changed externally before paste; aborting paste safely.")
                return False
            ok = self.send_hotkey(["ctrl", "v"])
            time.sleep(max(0.03, float(restore_delay_s)))
            return ok
        finally:
            if prev_clip is not None:
                if not track_seq or self.get_clipboard_sequence_number() == seq_after_set:
                    self.set_clipboard_text(prev_clip)

    def write_multiline_text(
        self,
        text: str,
        *,
        chat_mode: bool = False,
        speed: str = "fast",
        allow_paste: bool = True,
    ) -> bool:
        """
        Writes arbitrary text reliably on screen across any Windows application:
        - `chat_mode=True` uses Shift+Enter between lines so WhatsApp/Slack/Discord/Teams/ChatGPT never auto-send early.
        - `speed="fast"` uses clipboard-preserving Ctrl+V paste when safe (0.1s even for 5,000+ chars), with chunked Unicode fallback.
        - `speed="human"` streams natural keystrokes with minimum human cadence.
        """
        if not text:
            return True
        self.ensure_capslock_off()
        clean = str(text).replace("\r\n", "\n").replace("\r", "\n")

        if speed == "fast" and allow_paste and not chat_mode:
            if self.paste_text_preserve_clipboard(clean):
                return True

        lines = clean.split("\n")
        from core.state_machine import state_machine

        ok_all = True
        for idx, line in enumerate(lines):
            if state_machine.is_aborted():
                return False
            if line:
                if speed == "human" and len(line) <= 220:
                    ok = self.type_text(line, human_rhythm=True)
                elif allow_paste and len(line) > 80:
                    ok = self.paste_text_preserve_clipboard(line, restore_delay_s=0.04)
                else:
                    ok = self.send_unicode_text(line)
                ok_all = ok_all and ok
            if idx < len(lines) - 1:
                if chat_mode:
                    self.send_hotkey(["shift", "enter"])
                else:
                    self.press_key("enter")
                time.sleep(0.015)
        return ok_all

    def is_window_valid(self, hwnd: int) -> bool:
        """Returns True if `hwnd` refers to a currently existing Win32 window."""
        if not hwnd or sys.platform != "win32" or not self.user32:
            return False
        try:
            return bool(self.user32.IsWindow(ctypes.wintypes.HWND(int(hwnd))))
        except Exception:
            return False

    def is_window_visible(self, hwnd: int) -> bool:
        """Returns True if `hwnd` is visible via Win32 `IsWindowVisible`."""
        if not hwnd or sys.platform != "win32" or not self.user32:
            return False
        try:
            return bool(self.user32.IsWindowVisible(ctypes.wintypes.HWND(int(hwnd))))
        except Exception:
            return False

    def is_window_minimized(self, hwnd: int) -> bool:
        """Returns True if `hwnd` is minimized/iconic via Win32 `IsIconic`."""
        if not hwnd or sys.platform != "win32" or not self.user32:
            return False
        try:
            return bool(self.user32.IsIconic(ctypes.wintypes.HWND(int(hwnd))))
        except Exception:
            return False

    def get_top_root_hwnd_at_point(self, x: int, y: int) -> int:
        """Resolves the top-level ancestor HWND under desktop coordinates `(x, y)` for occlusion checks."""
        if sys.platform != "win32" or not self.user32:
            return 0
        try:
            pt = ctypes.wintypes.POINT(int(x), int(y))
            hit = self.user32.WindowFromPoint(pt)
            if not hit:
                return 0
            root = self.user32.GetAncestor(hit, 2)  # GA_ROOT = 2
            return int(root or hit or 0)
        except Exception:
            return 0

    def execute_keyboard(self, args: Dict[str, Any]) -> Dict[str, Any]:
        """Executes `type` or `hotkey` action dict from DAGExecutor."""
        mode = str(args.get("mode", "type")).lower()
        if mode == "hotkey":
            keys = [str(k) for k in args.get("keys", [])]
            ok = self.send_hotkey(keys)
            return {"success": ok, "message": f"Sent hotkey {'+'.join(keys)}"}
        text = str(args.get("text", ""))
        ok = self.send_unicode_text(text)
        return {"success": ok, "message": f"Typed {len(text)} chars"}


win32_input = Win32InputInjector()
