"""
Project Ultron v4.0 - Asynchronous Live Screen Vision & Active Window Tracker
Monitors the active foreground external window via Win32 (`GetForegroundWindow`),
streams changed window frames via thread-local MSS capture off the GUI thread,
and feeds active screen context + visual frames to Gemini Vision & action engines.
"""

import time
import logging
import threading
from pathlib import Path
from typing import Optional, Dict, Any, Tuple

from core.event_bus import event_bus
from vision.screen_grabber import screen_grabber

logger = logging.getLogger("Ultron.LiveScreenVision")


class LiveScreenVision:
    """Non-blocking background MSS screen-vision & foreground window tracker."""

    _instance: Optional["LiveScreenVision"] = None
    _lock = threading.Lock()

    def __new__(cls) -> "LiveScreenVision":
        with cls._lock:
            if cls._instance is None:
                cls._instance = super(LiveScreenVision, cls).__new__(cls)
                cls._instance._initialized = False
            return cls._instance

    def __init__(self) -> None:
        if getattr(self, "_initialized", False):
            return
        self._stop_event = threading.Event()
        self._worker_thread: Optional[threading.Thread] = None
        self._ctx_lock = threading.Lock()
        self._mini_orb_active: bool = False
        self._last_capture_ts: float = 0.0
        self._last_dhash: Optional[int] = None
        self._hwnd_proc_cache: Dict[int, Tuple[int, str]] = {}
        self._latest_context: Dict[str, Any] = {
            "window_title": "",
            "process_name": "",
            "pid": 0,
            "hwnd": 0,
            "rect": None,
            "frame_path": "",
            "updated_at": 0.0,
        }
        self.poll_interval_sec: float = 1.15
        self._initialized = True
        logger.info("LiveScreenVision engine initialized.")

    @staticmethod
    def get_foreground_window_info() -> Dict[str, Any]:
        """Queries active foreground Win32 window title, PID, process name, and bounding rect."""
        info: Dict[str, Any] = {
            "hwnd": 0,
            "title": "",
            "pid": 0,
            "process_name": "",
            "rect": None,
        }
        try:
            import win32gui
            import win32process
            import psutil

            hwnd = win32gui.GetForegroundWindow()
            if not hwnd:
                return info
            title = win32gui.GetWindowText(hwnd) or ""
            _, pid = win32process.GetWindowThreadProcessId(hwnd)
            rect = win32gui.GetWindowRect(hwnd)
            proc_name = ""
            if pid:
                cache = getattr(live_screen_vision, "_hwnd_proc_cache", None)
                cached_entry = cache.get(int(hwnd)) if isinstance(cache, dict) else None
                if cached_entry and cached_entry[0] == int(pid):
                    proc_name = cached_entry[1]
                else:
                    try:
                        proc_name = psutil.Process(pid).name()
                        if isinstance(cache, dict):
                            if len(cache) > 64:
                                cache.clear()
                            cache[int(hwnd)] = (int(pid), proc_name)
                    except Exception:
                        proc_name = ""
            info.update({
                "hwnd": int(hwnd),
                "title": title,
                "pid": int(pid or 0),
                "process_name": proc_name,
                "rect": tuple(int(v) for v in rect) if rect and len(rect) == 4 else None,
            })
        except Exception as exc:
            logger.debug("Foreground window query fallback: %s", exc)
        return info

    def start(self, mini_orb_mode: bool = True) -> None:
        """Starts non-blocking background MSS screen capture for active external app vision."""
        self._mini_orb_active = bool(mini_orb_mode)
        if self._worker_thread and self._worker_thread.is_alive():
            return
        self._stop_event.clear()
        self._worker_thread = threading.Thread(
            target=self._capture_loop,
            name="LiveScreenVisionWorker",
            daemon=True,
        )
        self._worker_thread.start()
        logger.info("LiveScreenVision background stream started (mini_orb_mode=%s).", self._mini_orb_active)

    def stop(self) -> None:
        """Stops background screen capture loop cleanly."""
        self._mini_orb_active = False
        self._stop_event.set()
        if self._worker_thread and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=1.5)
        self._worker_thread = None

    def is_running(self) -> bool:
        return bool(self._worker_thread and self._worker_thread.is_alive() and not self._stop_event.is_set())

    def get_latest_context(self) -> Dict[str, Any]:
        """Returns latest captured foreground window metadata and screenshot path."""
        with self._ctx_lock:
            return dict(self._latest_context)

    def capture_active_window_now(self, sct_instance: Optional[Any] = None) -> Dict[str, Any]:
        """Captures active window frame via MSS, skipping redundant SSD writes when visual dHash is unchanged."""
        fg = self.get_foreground_window_info()
        rect: Optional[Tuple[int, int, int, int]] = fg.get("rect")
        prev = self.get_latest_context()

        # Quick in-RAM dhash check when window hwnd matches previous capture (avoids unnecessary .webp SSD writes)
        if sct_instance is not None and rect and (rect[2] - rect[0]) >= 120 and (rect[3] - rect[1]) >= 120:
            if prev.get("hwnd") == fg.get("hwnd") and prev.get("frame_path") and self._last_dhash is not None:
                try:
                    import cv2
                    import numpy as np
                    reg = {"left": int(rect[0]), "top": int(rect[1]), "width": max(64, int(rect[2] - rect[0])), "height": max(64, int(rect[3] - rect[1]))}
                    sct_img = sct_instance.grab(reg)
                    img_np = np.array(sct_img, dtype=np.uint8)[:, :, :3]
                    del sct_img
                    cur_hash = screen_grabber.compute_dhash(cv2.cvtColor(img_np, cv2.COLOR_BGR2GRAY))
                    del img_np
                    if screen_grabber.hamming_distance(self._last_dhash, cur_hash) < 2:
                        with self._ctx_lock:
                            self._latest_context["updated_at"] = time.time()
                            self._latest_context["window_title"] = fg.get("title", "")
                            return dict(self._latest_context)
                except Exception:
                    pass

        if rect and (rect[2] - rect[0]) >= 120 and (rect[3] - rect[1]) >= 120:
            frame_path, dhash = screen_grabber.capture_region_to_disk(rect, sct_instance=sct_instance)
        else:
            frame_path, dhash = screen_grabber.capture_screen_to_disk()

        ctx = {
            "window_title": fg.get("title", ""),
            "process_name": fg.get("process_name", ""),
            "pid": fg.get("pid", 0),
            "hwnd": fg.get("hwnd", 0),
            "rect": rect,
            "frame_path": str(frame_path),
            "dhash": dhash,
            "updated_at": time.time(),
        }
        with self._ctx_lock:
            self._latest_context = ctx
            self._last_capture_ts = ctx["updated_at"]
            self._last_dhash = dhash

        event_bus.publish(
            topic="vision/active_window_frame",
            payload={
                "window_title": ctx["window_title"],
                "process_name": ctx["process_name"],
                "frame_path": ctx["frame_path"],
            },
            source="live_screen_vision",
        )
        return ctx

    def _capture_loop(self) -> None:
        """Runs thread-local MSS capture loop off the Qt GUI thread."""
        import mss

        sct = None
        try:
            sct_cls = getattr(mss, "MSS", None) or mss.mss
            sct = sct_cls()
        except Exception as exc:
            logger.debug("LiveScreenVision thread-local MSS unavailable (%s).", exc)

        while not self._stop_event.is_set():
            try:
                self.capture_active_window_now(sct_instance=sct)
            except Exception as exc:
                logger.debug("LiveScreenVision loop iteration skipped: %s", exc)
            self._stop_event.wait(self.poll_interval_sec)

        if sct is not None:
            try:
                sct.close()
            except Exception:
                pass


live_screen_vision = LiveScreenVision()
