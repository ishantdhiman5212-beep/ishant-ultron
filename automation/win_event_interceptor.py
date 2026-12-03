"""
Project Ultron HYPERION-CORE v21.0 - Zero-Polling Win32 OS Event Hook Bridge
Runs a lightweight `ctypes` `SetWinEventHook` message pump on a dedicated thread
pinned to Ryzen cores `[4..7]` listening for:
  - `EVENT_SYSTEM_FOREGROUND` (0x0003)
  - `EVENT_OBJECT_CREATE` (0x8000)
  - `EVENT_SYSTEM_ALERT` (0x0002)
  - `EVENT_OBJECT_VALUECHANGE` (0x800E)
and publishes structured OS events onto `EventBus` without active polling loops.
"""

from __future__ import annotations

import ctypes
import logging
import os
import sys
import threading
import time
from ctypes import wintypes
from typing import Any, Callable, Dict, List, Optional

from core.event_bus import EventPriority, event_bus
from core.hardware_governor import hardware_governor

logger = logging.getLogger("Ultron.WinEventInterceptor")

EVENT_SYSTEM_ALERT = 0x0002
EVENT_SYSTEM_FOREGROUND = 0x0003
EVENT_OBJECT_CREATE = 0x8000
EVENT_OBJECT_VALUECHANGE = 0x800E

WINEVENT_OUTOFCONTEXT = 0x0000
WINEVENT_SKIPOWNPROCESS = 0x0002
WM_QUIT = 0x0012

_EVENT_NAME_MAP = {
    EVENT_SYSTEM_ALERT: "alert",
    EVENT_SYSTEM_FOREGROUND: "foreground",
    EVENT_OBJECT_CREATE: "object_create",
    EVENT_OBJECT_VALUECHANGE: "value_change",
}


class WinEventInterceptor:
    """Thread-safe Win32 SetWinEventHook listener emitting low-latency `os/win_event` signals."""

    def __init__(self, debounce_ms: float = 45.0) -> None:
        self.debounce_sec = max(0.01, float(debounce_ms) / 1000.0)
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._pump_tid: int = 0
        self._hooks: List[Any] = []
        self._proc_ref: Optional[Any] = None
        self._lock = threading.Lock()
        self._last_emit_ts: Dict[str, float] = {}
        self._started = False
        self._callbacks: List[Callable[[Dict[str, Any]], None]] = []

    def subscribe(self, cb: Callable[[Dict[str, Any]], None]) -> None:
        with self._lock:
            if cb not in self._callbacks:
                self._callbacks.append(cb)

    def _emit_event(self, event_name: str, hwnd: int, id_object: int, id_child: int) -> None:
        now = time.monotonic()
        with self._lock:
            prev = self._last_emit_ts.get(event_name, 0.0)
            if event_name != "foreground" and (now - prev) < self.debounce_sec:
                return
            self._last_emit_ts[event_name] = now
            cbs = list(self._callbacks)

        payload = {
            "event": event_name,
            "hwnd": int(hwnd or 0),
            "id_object": int(id_object or 0),
            "id_child": int(id_child or 0),
            "ts": time.time(),
        }
        prio = EventPriority.HIGH if event_name in ("foreground", "alert") else EventPriority.LOW
        try:
            event_bus.publish("os/win_event", payload, priority=prio, source="win_event_interceptor")
        except Exception:
            pass
        for cb in cbs:
            try:
                cb(payload)
            except Exception:
                pass

    def start(self) -> bool:
        """Starts the background WinEvent message pump thread on cores `[4..7]`."""
        with self._lock:
            if self._started and self._thread and self._thread.is_alive():
                return True
            if sys.platform != "win32" or "pytest" in sys.modules:
                # In pytest environments keep interceptor passive unless explicitly triggered in unit tests
                self._started = True
                return True
            self._stop_event.clear()
            self._thread = threading.Thread(target=self._pump_loop, name="WinEventInterceptor", daemon=True)
            self._thread.start()
            self._started = True
            return True

    def stop(self) -> None:
        with self._lock:
            self._started = False
        self._stop_event.set()
        if sys.platform == "win32" and self._pump_tid:
            try:
                ctypes.windll.user32.PostThreadMessageW(int(self._pump_tid), WM_QUIT, 0, 0)
            except Exception:
                pass
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self._thread = None

    def _pump_loop(self) -> None:
        try:
            hardware_governor.pin_thread_affinity("vision")
        except Exception:
            pass
        if sys.platform != "win32":
            return

        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        self._pump_tid = int(kernel32.GetCurrentThreadId())

        WINEVENTPROC = ctypes.WINFUNCTYPE(
            None,
            wintypes.HANDLE,
            wintypes.DWORD,
            wintypes.HWND,
            wintypes.LONG,
            wintypes.LONG,
            wintypes.DWORD,
            wintypes.DWORD,
        )

        def _callback(h_hook, event, hwnd, id_obj, id_child, _ev_thread, _ev_time):
            name = _EVENT_NAME_MAP.get(int(event))
            if name and hwnd:
                # Filter noisy non-window child mutations unless foreground/alert
                if name in ("object_create", "value_change") and int(id_obj) != 0:
                    return
                self._emit_event(name, int(hwnd), int(id_obj), int(id_child))

        self._proc_ref = WINEVENTPROC(_callback)
        flags = WINEVENT_OUTOFCONTEXT | WINEVENT_SKIPOWNPROCESS

        user32.SetWinEventHook.restype = wintypes.HANDLE
        hook_ranges = [
            (EVENT_SYSTEM_ALERT, EVENT_SYSTEM_FOREGROUND),
            (EVENT_OBJECT_CREATE, EVENT_OBJECT_CREATE),
            (EVENT_OBJECT_VALUECHANGE, EVENT_OBJECT_VALUECHANGE),
        ]
        self._hooks = []
        for ev_min, ev_max in hook_ranges:
            hk = user32.SetWinEventHook(ev_min, ev_max, 0, self._proc_ref, 0, 0, flags)
            if hk:
                self._hooks.append(hk)

        msg = wintypes.MSG()
        while not self._stop_event.is_set():
            ret = user32.GetMessageW(ctypes.byref(msg), 0, 0, 0)
            if ret <= 0:
                break
            user32.TranslateMessage(ctypes.byref(msg))
            user32.DispatchMessageW(ctypes.byref(msg))

        for hk in self._hooks:
            try:
                user32.UnhookWinEvent(hk)
            except Exception:
                pass
        self._hooks.clear()
        self._proc_ref = None
        self._pump_tid = 0


win_event_interceptor = WinEventInterceptor()
