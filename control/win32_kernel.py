"""
Project Ultron v4.0 - Win32 Kernel & Window Management Bridge
Handles Per-Monitor DPI v2 awareness, WDA_EXCLUDEFROMCAPTURE window protection,
virtual desktop management, and low-level Win32 window operations.
"""

import sys
import ctypes
from ctypes import wintypes
import logging
from typing import List, Dict, Any, Optional, Tuple

logger = logging.getLogger("Ultron.Win32Kernel")

# Win32 Constants
WDA_NONE = 0x00000000
WDA_MONITOR = 0x00000001
WDA_EXCLUDEFROMCAPTURE = 0x00000011  # Windows 10 Version 2004+ / Windows 11

GWL_EXSTYLE = -20
WS_EX_LAYERED = 0x00080000
WS_EX_TRANSPARENT = 0x00000020
SWP_NOSIZE = 0x0001
SWP_NOMOVE = 0x0002
SWP_NOACTIVATE = 0x0010
SWP_FRAMECHANGED = 0x0020
HWND_TOPMOST = -1

SW_HIDE = 0
SW_NORMAL = 1
SW_MINIMIZE = 6
SW_RESTORE = 9
SW_MAXIMIZE = 3


class RECT(ctypes.Structure):
    _fields_ = [
        ("left", wintypes.LONG),
        ("top", wintypes.LONG),
        ("right", wintypes.LONG),
        ("bottom", wintypes.LONG)
    ]


class Win32Kernel:
    """Provides native Win32 window manipulation, DPI scaling, and capture masking."""

    def __init__(self) -> None:
        self.user32 = ctypes.windll.user32 if sys.platform == "win32" else None
        self.kernel32 = ctypes.windll.kernel32 if sys.platform == "win32" else None
        self.enable_dpi_awareness_v2()

    def enable_dpi_awareness_v2(self) -> bool:
        """Sets Per-Monitor DPI Awareness v2 for crystal-clear coordinate mapping."""
        if sys.platform != "win32":
            return False
        try:
            # -4 = DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2
            DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = ctypes.c_void_p(-4)
            res = self.user32.SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2)
            if res:
                logger.debug("Win32 Per-Monitor DPI Awareness v2 enabled.")
                return True
        except Exception:
            try:
                shcore = ctypes.windll.shcore
                shcore.SetProcessDpiAwareness(2)
                return True
            except Exception:
                pass
        return False

    def exclude_window_from_capture(self, hwnd: int) -> bool:
        """
        Applies Windows 11 SetWindowDisplayAffinity(hwnd, 0x11) so HUD window is visible
        to the user but 100% invisible to mss / screenshot tools (prevents self-occlusion).
        """
        if sys.platform != "win32" or not self.user32:
            return False
        try:
            res = self.user32.SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE)
            if res != 0:
                logger.info("Window HWND %d excluded from screen capture (WDA_EXCLUDEFROMCAPTURE).", hwnd)
                return True
            else:
                logger.warning("SetWindowDisplayAffinity failed on HWND %d.", hwnd)
        except Exception as exc:
            logger.error("Error setting window display affinity: %s", exc)
        return False

    def make_window_click_through(self, hwnd: int) -> bool:
        """Applies WS_EX_TRANSPARENT | WS_EX_LAYERED so mouse clicks pass through HUD to apps underneath."""
        if sys.platform != "win32" or not self.user32:
            return False
        try:
            style = self.user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
            self.user32.SetWindowLongW(hwnd, GWL_EXSTYLE, style | WS_EX_TRANSPARENT | WS_EX_LAYERED)
            self.user32.SetWindowPos(hwnd, HWND_TOPMOST, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_FRAMECHANGED)
            return True
        except Exception as exc:
            logger.error("Error setting click-through style on HWND %d: %s", hwnd, exc)
            return False

    def get_foreground_window_info(self) -> Dict[str, Any]:
        """Returns details on the currently focused foreground window."""
        if sys.platform != "win32" or not self.user32:
            return {"hwnd": 0, "title": "Unknown", "rect": (0, 0, 0, 0)}

        hwnd = self.user32.GetForegroundWindow()
        length = self.user32.GetWindowTextLengthW(hwnd)
        title_buf = ctypes.create_unicode_buffer(length + 1)
        self.user32.GetWindowTextW(hwnd, title_buf, length + 1)
        title = title_buf.value

        rect = RECT()
        self.user32.GetWindowRect(hwnd, ctypes.byref(rect))
        return {
            "hwnd": hwnd,
            "title": title,
            "rect": (rect.left, rect.top, rect.right - rect.left, rect.bottom - rect.top)
        }

    def focus_window_by_hwnd(self, hwnd: int) -> bool:
        """Brings target window to the foreground and gives it keyboard focus."""
        if sys.platform != "win32" or not self.user32:
            return False
        try:
            self.user32.ShowWindow(hwnd, SW_RESTORE)
            self.user32.SetForegroundWindow(hwnd)
            return True
        except Exception:
            return False

    def enumerate_visible_windows(self) -> List[Dict[str, Any]]:
        """Lists all visible top-level desktop windows with titles and coordinates."""
        if sys.platform != "win32" or not self.user32:
            return []

        results: List[Dict[str, Any]] = []

        WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

        def enum_windows_callback(hwnd: int, extra: int) -> bool:
            if not self.user32.IsWindowVisible(hwnd):
                return True
            length = self.user32.GetWindowTextLengthW(hwnd)
            if length == 0:
                return True
            title_buf = ctypes.create_unicode_buffer(length + 1)
            self.user32.GetWindowTextW(hwnd, title_buf, length + 1)
            title = title_buf.value
            if not title.strip():
                return True

            rect = RECT()
            self.user32.GetWindowRect(hwnd, ctypes.byref(rect))
            w = rect.right - rect.left
            h = rect.bottom - rect.top
            if w > 50 and h > 50:
                results.append({
                    "hwnd": hwnd,
                    "title": title,
                    "rect": (rect.left, rect.top, w, h)
                })
            return True

        self.user32.EnumWindows(WNDENUMPROC(enum_windows_callback), 0)
        return results

    def snap_window(self, hwnd: int, position: str = "left") -> bool:
        """Snaps window to left or right half of the primary monitor."""
        if sys.platform != "win32" or not self.user32:
            return False
        screen_w = self.user32.GetSystemMetrics(0)
        screen_h = self.user32.GetSystemMetrics(1)
        half_w = screen_w // 2

        if position == "left":
            self.user32.MoveWindow(hwnd, 0, 0, half_w, screen_h, True)
        elif position == "right":
            self.user32.MoveWindow(hwnd, half_w, 0, half_w, screen_h, True)
        elif position == "maximize":
            self.user32.ShowWindow(hwnd, SW_MAXIMIZE)
        return True


win32_kernel = Win32Kernel()
