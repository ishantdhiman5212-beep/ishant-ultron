"""
Project Ultron v4.0 - Smart Dual-Camera DirectShow Pipeline
Manages 1080p External USB primary webcam with seamless <200ms failover to 720p
internal ASUS TUF webcam, pinned to Ryzen 7 7435HS Threads 4-7.
"""

import time
import logging
import threading
from pathlib import Path
from typing import Tuple, Optional, Dict, Any, List
import cv2
import numpy as np

from config.settings import settings
from core.hardware_governor import hardware_governor
from core.event_bus import event_bus, EventPriority

logger = logging.getLogger("Ultron.DualCameraManager")


class DualCameraManager:
    """Probes, configures, streams, and hot-swaps between 1080p external and 720p internal webcams."""

    _instance: Optional["DualCameraManager"] = None
    _lock = threading.Lock()

    def __new__(cls) -> "DualCameraManager":
        with cls._lock:
            if cls._instance is None:
                cls._instance = super(DualCameraManager, cls).__new__(cls)
                cls._instance._initialized = False
            return cls._instance

    def __init__(self) -> None:
        if getattr(self, "_initialized", False):
            return

        self.primary_index = 0
        self.failover_index = 1
        self.active_index = self.primary_index
        self.is_using_primary = True

        self.cap: Optional[cv2.VideoCapture] = None
        self.consecutive_dropped_frames = 0
        self.max_dropped_threshold = 3
        self._fail_streak_start: float = 0.0
        self._paused_for_subprocess: bool = False

        self._frame_lock = threading.Lock()
        self._latest_raw_frame: Optional[np.ndarray] = None
        self._latest_downscaled_frame: Optional[np.ndarray] = None
        self._latest_timestamp = 0.0
        self._last_consumer_read_ts = time.time()

        self._stop_event = threading.Event()
        self._capture_thread: Optional[threading.Thread] = None
        self._initialized = True
        logger.info("DualCameraManager initialized.")

    def probe_available_cameras(self) -> List[Dict[str, Any]]:
        """Scans cameras via Media Foundation matching OS indices cleanly and skipping phone/virtual streams by default."""
        from vision.camera_registry import enumerate_camera_devices, resolve_camera_selection

        available: List[Dict[str, Any]] = []
        devices = enumerate_camera_devices(force_refresh=True)
        for dev in devices:
            available.append(
                {
                    "index": dev.index,
                    "name": dev.name,
                    "kind": dev.kind,
                    "is_virtual_or_phone": dev.is_virtual_or_phone,
                    "max_width": 1280 if dev.is_virtual_or_phone else 640,
                    "max_height": 720 if dev.is_virtual_or_phone else 480,
                    "fps": 30.0,
                    "is_1080p": False,
                }
            )

        logger.info("Camera Registry Probe Results: %s", available)
        preferred, _ = resolve_camera_selection(allow_virtual_fallback=False)
        physical = [d for d in available if not d.get("is_virtual_or_phone")]
        if preferred is not None:
            self.primary_index = preferred.index
            self.failover_index = physical[-1]["index"] if physical else preferred.index
        elif physical:
            self.primary_index = physical[0]["index"]
            self.failover_index = physical[-1]["index"]
        else:
            self.primary_index = 0
            self.failover_index = 0
        return available

    def open_camera(self, index: int, width: int = 1280, height: int = 720, target_fps: int = 60) -> bool:
        """Initializes exact selected camera index via MSMF matching OS device list 1:1."""
        from vision.camera_registry import open_camera_capture

        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None

        logger.info("Opening Camera Index %d (%dx%d @ %d FPS)...", index, width, height, target_fps)
        cap = open_camera_capture(index, target_fps=target_fps, width=width, height=height)
        if cap is None:
            logger.warning("Failed to open camera index %d.", index)
            return False

        self.cap = cap
        self.active_index = index
        self.is_using_primary = (index == self.primary_index)
        self.consecutive_dropped_frames = 0
        self._fail_streak_start = 0.0
        return True

    def release_for_subprocess(self) -> bool:
        """Pauses streaming and releases DirectShow handle so isolated subprocess worker owns camera cleanly."""
        self._paused_for_subprocess = True
        with self._frame_lock:
            if self.cap is not None:
                try:
                    self.cap.release()
                except Exception:
                    pass
                self.cap = None
            self._latest_raw_frame = None
            self._latest_downscaled_frame = None
        logger.info("DualCameraManager released hardware handle for isolated subprocess.")
        return True

    def reacquire_after_subprocess(self) -> bool:
        """Re-acquires DirectShow camera after isolated hand tracker exits."""
        self._paused_for_subprocess = False
        if not self.is_streaming:
            return True
        ok = self.open_camera(
            self.primary_index,
            width=settings.GESTURE_CAM_RESOLUTION[0],
            height=settings.GESTURE_CAM_RESOLUTION[1],
        )
        if not ok and self.failover_index != self.primary_index:
            ok = self.open_camera(
                self.failover_index,
                width=settings.GESTURE_CAM_RESOLUTION[0],
                height=settings.GESTURE_CAM_RESOLUTION[1],
            )
        return ok

    def hot_swap_to_failover(self) -> bool:
        """Seamlessly hot-swaps to internal ASUS TUF 720p webcam in <200ms."""
        t0 = time.perf_counter()
        logger.warning(
            "Optical connection to camera index %d lost (%d drops). Commencing hot-swap to failover (index %d)...",
            self.active_index,
            self.consecutive_dropped_frames,
            self.failover_index
        )
        success = self.open_camera(self.failover_index, width=1280, height=720, target_fps=30)
        swap_latency_ms = (time.perf_counter() - t0) * 1000
        if success:
            logger.info("Hot-swap completed in %.2f ms. Now streaming on FAILOVER camera.", swap_latency_ms)
            event_bus.publish(
                topic="vision/camera_swapped",
                payload={"new_index": self.failover_index, "mode": "FAILOVER_720P", "latency_ms": swap_latency_ms},
                priority=EventPriority.HIGH,
                source="dual_camera_manager"
            )
        return success

    def capture_macro_1080p(self) -> Optional[Path]:
        """
        Switches camera to uncompressed 1080p, captures high-detail macro inspection frame,
        saves to disk-backed .webp, and restores gesture mode.
        """
        logger.info("Engaging 1080p Macro Visual Inspection Mode...")
        with self._frame_lock:
            # Temporarily set camera to 1920x1080
            if self.cap and self.cap.isOpened():
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
                time.sleep(0.1)  # Let sensor auto-focus and auto-expose
                ret, frame = self.cap.read()
                # Restore gesture streaming resolution
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, settings.GESTURE_CAM_RESOLUTION[0])
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, settings.GESTURE_CAM_RESOLUTION[1])

                if ret and frame is not None:
                    # Save to disk as .webp
                    timestamp_str = time.strftime("%Y%m%d_%H%M%S")
                    out_path = settings.DATA_ROOT / "runtime_cache" / "frames" / f"macro_{timestamp_str}.webp"
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(out_path), frame, [cv2.IMWRITE_WEBP_QUALITY, 85])
                    logger.info("Macro frame saved to: %s", out_path)
                    del frame
                    return out_path
        return None

    def start_streaming(self) -> None:
        """Starts background frame capture thread pinned to Ryzen Threads 4-7."""
        if self._capture_thread and self._capture_thread.is_alive():
            return

        # Attempt to probe and open primary camera
        self.probe_available_cameras()
        opened = self.open_camera(self.primary_index, width=settings.GESTURE_CAM_RESOLUTION[0], height=settings.GESTURE_CAM_RESOLUTION[1])
        if not opened and self.failover_index != self.primary_index:
            opened = self.open_camera(self.failover_index, width=settings.GESTURE_CAM_RESOLUTION[0], height=settings.GESTURE_CAM_RESOLUTION[1])

        self._stop_event.clear()
        self._capture_thread = threading.Thread(
            target=self._capture_loop,
            name="DualCameraCaptureDaemon",
            daemon=True
        )
        self._capture_thread.start()
        logger.info("DualCamera capture daemon started (Camera Active: %s).", opened)
        return opened

    def stop_streaming(self) -> None:
        """Stops video streaming and releases hardware camera handles."""
        self._stop_event.set()
        if self._capture_thread:
            self._capture_thread.join(timeout=2.0)
        if self.cap:
            self.cap.release()
            self.cap = None
        logger.info("DualCamera streaming stopped and camera released.")

    @property
    def is_streaming(self) -> bool:
        return bool(self._capture_thread and self._capture_thread.is_alive() and not self._stop_event.is_set())

    def get_latest_frame(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], float]:
        """
        Returns (raw_frame, downscaled_640x360_frame, timestamp).
        The downscaled frame is low-resolution for CPU-light MediaPipe gesture analysis.
        """
        self._last_consumer_read_ts = time.time()
        with self._frame_lock:
            return self._latest_raw_frame, self._latest_downscaled_frame, self._latest_timestamp

    def _capture_loop(self) -> None:
        """Worker loop pinned to Ryzen 7 7435HS Threads 4-7."""
        hardware_governor.pin_thread_affinity("vision")

        target_w, target_h = settings.GESTURE_CV_DOWNSCALE  # (640, 360)

        while not self._stop_event.is_set():
            if self._paused_for_subprocess or self.cap is None or not self.cap.isOpened():
                if self._stop_event.wait(timeout=0.1):
                    break
                continue

            ret, frame = self.cap.read()
            if not ret or frame is None:
                now_mono = time.monotonic()
                if self.consecutive_dropped_frames == 0:
                    self._fail_streak_start = now_mono
                self.consecutive_dropped_frames += 1
                stall_elapsed = now_mono - self._fail_streak_start
                if self.consecutive_dropped_frames >= self.max_dropped_threshold or stall_elapsed >= 0.090:
                    try:
                        from automation.win32_input import win32_input

                        win32_input.release_all_inputs()
                    except Exception:
                        pass
                    backup_idx = self.failover_index if self.active_index != self.failover_index else (1 if self.active_index == 0 else 0)
                    if backup_idx != self.active_index and self.open_camera(backup_idx, width=1280, height=720, target_fps=30):
                        event_bus.publish(
                            topic="vision/camera_swapped",
                            payload={"new_index": backup_idx, "mode": "FAILOVER_720P", "latency_ms": round(stall_elapsed * 1000.0, 2)},
                            priority=EventPriority.HIGH,
                            source="dual_camera_manager",
                        )
                    else:
                        if self._stop_event.wait(timeout=0.35):
                            break
                        self.open_camera(self.primary_index)
                continue

            self.consecutive_dropped_frames = 0
            self._fail_streak_start = 0.0
            ts = time.time()
            consumer_active = (ts - self._last_consumer_read_ts) <= 3.0

            # Downscale only when an active vision/gesture consumer is reading frames; release idle RAM
            if consumer_active:
                downscaled = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
            else:
                downscaled = None
                del frame
                frame = None

            with self._frame_lock:
                self._latest_raw_frame = frame
                self._latest_downscaled_frame = downscaled
                self._latest_timestamp = ts

            # Adaptive frame pacing: 60 FPS only when consumed, 2 FPS idle keep-warm otherwise (<0.3% CPU)
            self._stop_event.wait(timeout=0.014 if consumer_active else 0.5)


dual_camera_manager = DualCameraManager()
