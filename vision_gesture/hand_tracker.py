"""
Project Ultron OMEGA-SPEC v5.0 - Isolated 60 FPS MediaPipe Hand Tracker Worker
Runs camera capture + MediaPipe Hands (`model_complexity=0`, XNNPACK CPU-only, 0 MB VRAM)
inside an isolated `multiprocessing.Process`, streaming landmarks via SeqLock SHM telemetry
and optional 320x180x3 BGR preview SHM with zero-copy safety on Windows.
"""

from __future__ import annotations

import ctypes
import logging
import math
import multiprocessing as mp
import os
import sys
import time
from typing import Any, List, Optional, Tuple

import numpy as np

from core.config import settings
from core.shm_bridge import (
    HandLandmarkSnapshot,
    ShmCameraPreviewBuffer,
    ShmVisionTelemetryBuffer,
)

logger = logging.getLogger("Ultron.HandTrackerWorker")

# Precomputed <0.1ms adaptive gamma LUT tables for dark/overexposed lighting
_LUT_BRIGHTEN = np.array([min(255, int(round(((i / 255.0) ** 0.72) * 255.0))) for i in range(256)], dtype=np.uint8)
_LUT_DARKEN = np.array([min(255, int(round(((i / 255.0) ** 1.35) * 255.0))) for i in range(256)], dtype=np.uint8)

PALM_SCALE_MIN = 0.065
WRIST_Y_MAX = 0.90
HAND_CONF_MIN = 0.55

_SYNCHRONIZE = 0x00100000
_WAIT_OBJECT_0 = 0x00000000


def apply_fast_gamma_lut(frame_bgr: np.ndarray) -> np.ndarray:
    """Applies `<0.1ms` adaptive `cv2.LUT` gamma normalization if sampled mean luma `<65` or `>195`."""
    import cv2

    if frame_bgr is None or frame_bgr.size == 0:
        return frame_bgr
    sample = frame_bgr[::8, ::8]
    luma = float(sample.mean())
    if luma < 65.0:
        return cv2.LUT(frame_bgr, _LUT_BRIGHTEN)
    if luma > 195.0:
        return cv2.LUT(frame_bgr, _LUT_DARKEN)
    return frame_bgr


def extract_hand_metrics(
    pts: List[Tuple[float, float, float]],
    confidence: float = 1.0,
) -> Tuple[bool, float, Tuple[float, float]]:
    """
    Computes 3D Operator Engagement Gate and Knuckle Cursor Anchor:
    - `S_palm = ||L9 - L0|| >= 0.065`
    - Wrist elevation `L0.y <= 0.90`
    - Handedness confidence `>= 0.55`
    - Knuckle anchor `(L5 + L9) / 2`
    """
    if not pts or len(pts) < 10:
        return False, 0.0, (0.0, 0.0)
    dx = float(pts[9][0]) - float(pts[0][0])
    dy = float(pts[9][1]) - float(pts[0][1])
    s_palm = math.hypot(dx, dy)
    l0_y = float(pts[0][1])
    knuckle = (0.5 * (float(pts[5][0]) + float(pts[9][0])), 0.5 * (float(pts[5][1]) + float(pts[9][1])))
    engaged = (s_palm >= PALM_SCALE_MIN) and (l0_y <= WRIST_Y_MAX) and (float(confidence) >= HAND_CONF_MIN)
    return engaged, s_palm, knuckle


def _is_parent_alive(parent_pid: int) -> bool:
    """Checks parent PID liveness cleanly on Windows via `OpenProcess(SYNCHRONIZE)`."""
    if parent_pid <= 0:
        return True
    if sys.platform != "win32":
        try:
            os.kill(parent_pid, 0)
            return True
        except OSError:
            return False
    try:
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(_SYNCHRONIZE, False, int(parent_pid))
        if not handle:
            return False
        try:
            res = int(kernel32.WaitForSingleObject(handle, 0))
            return res != _WAIT_OBJECT_0
        finally:
            kernel32.CloseHandle(handle)
    except Exception:
        return True


def _open_selected_camera(index: int, target_fps: int) -> Any:
    """Opens exact resolved camera index via MSMF so laptop camera never silently jumps to virtual phone streams."""
    from vision.camera_registry import open_camera_capture

    return open_camera_capture(int(index), target_fps=target_fps, width=640, height=360)


def _hand_worker_loop(
    shm_name: str,
    stop_evt: object,
    camera_index: int,
    target_fps: int,
    parent_pid: int = 0,
    preview_shm_name: Optional[str] = None,
    camera_selector: Optional[str] = None,
) -> None:
    """Child process entry point: CPU-only MediaPipe + SeqLock SHM landmarks + optional 320x180 preview."""
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
    os.environ.setdefault("MEDIAPIPE_DISABLE_GPU", "1")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")

    import cv2
    from pathlib import Path
    from vision.camera_registry import resolve_camera_selection

    shm = ShmVisionTelemetryBuffer(name=shm_name, create=False)
    preview_shm = ShmCameraPreviewBuffer(name=preview_shm_name, create=False) if preview_shm_name else None
    cap = None
    hands_detector = None
    detector_mode = "none"
    mp_lib = None

    resolved_dev, _ = resolve_camera_selection(
        camera_selector if camera_selector is not None else camera_index,
        allow_virtual_fallback=False,
    )
    active_cam_idx = int(resolved_dev.index) if resolved_dev is not None else int(camera_index)
    if resolved_dev is None and (camera_selector is None or str(camera_selector).lower() in ("auto_laptop", "laptop", "auto")):
        logger.warning("Hand worker halted: no physical laptop camera found (phone/virtual cameras excluded).")
        active_cam_idx = -1

    try:
        import mediapipe as mp_lib

        if hasattr(mp_lib, "solutions") and hasattr(mp_lib.solutions, "hands"):
            hands_detector = mp_lib.solutions.hands.Hands(
                static_image_mode=False,
                max_num_hands=2,
                model_complexity=0,
                min_detection_confidence=0.60,
                min_tracking_confidence=0.58,
            )
            detector_mode = "solutions"
        elif hasattr(mp_lib, "tasks"):
            from mediapipe.tasks.python import BaseOptions
            from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions, RunningMode

            model_path = Path(settings.DATA_ROOT) / "models" / "hand_landmarker.task"
            if model_path.exists():
                opts = HandLandmarkerOptions(
                    base_options=BaseOptions(
                        model_asset_path=str(model_path),
                        delegate=BaseOptions.Delegate.CPU,
                    ),
                    running_mode=RunningMode.VIDEO,
                    num_hands=2,
                    min_hand_detection_confidence=0.60,
                    min_hand_presence_confidence=0.58,
                    min_tracking_confidence=0.58,
                )
                hands_detector = HandLandmarker.create_from_options(opts)
                detector_mode = "tasks"
            else:
                logger.warning("HandLandmarker model missing at %s", model_path)
    except Exception as exc:
        logger.debug("MediaPipe hand detector init note: %s", exc)
        hands_detector = None

    try:
        if active_cam_idx >= 0:
            cap = _open_selected_camera(active_cam_idx, target_fps)
    except Exception:
        cap = None

    frame_budget = 1.0 / max(15, target_fps)
    fps_ema = float(target_fps)
    last_watchdog_ts = time.monotonic()
    last_video_ts_ms = 0
    fail_count = 0
    fail_start_ts = 0.0
    hand_connections = [
        # Thumb
        (0, 1), (1, 2), (2, 3), (3, 4),
        # Index
        (0, 5), (5, 6), (6, 7), (7, 8),
        # Middle
        (0, 9), (9, 10), (10, 11), (11, 12),
        # Ring
        (0, 13), (13, 14), (14, 15), (15, 16),
        # Pinky
        (0, 17), (17, 18), (18, 19), (19, 20),
        # Palm truss & pinch bridge
        (5, 9), (9, 13), (13, 17), (4, 8),
    ]

    try:
        while not stop_evt.is_set():  # type: ignore[attr-defined]
            now_m = time.monotonic()
            if (now_m - last_watchdog_ts) >= 0.5:
                last_watchdog_ts = now_m
                if not _is_parent_alive(parent_pid):
                    break

            t0 = time.perf_counter()
            if cap is None or not cap.isOpened():
                time.sleep(0.05)
                continue

            ok, frame = cap.read()
            if not ok or frame is None:
                if fail_count == 0:
                    fail_start_ts = now_m
                fail_count += 1
                # Re-open ONLY the chosen device index after genuine stall (>=1.0s); never hijack a phone camera
                if active_cam_idx >= 0 and fail_count >= 15 and (now_m - fail_start_ts) >= 1.0:
                    try:
                        cap.release()
                    except Exception:
                        pass
                    cap = _open_selected_camera(active_cam_idx, target_fps)
                    fail_count = 0
                    fail_start_ts = 0.0
                time.sleep(0.01)
                continue

            fail_count = 0
            fail_start_ts = 0.0

            downscaled = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_LINEAR) if (frame.shape[1] != 640 or frame.shape[0] != 360) else frame
            mirrored = cv2.flip(downscaled, 1)
            norm_bgr = apply_fast_gamma_lut(mirrored)
            rgb = cv2.cvtColor(norm_bgr, cv2.COLOR_BGR2RGB)

            hands_out: List[List[Tuple[float, float, float]]] = []
            handedness_out: List[int] = []
            conf_out: List[float] = []
            scales_out: List[float] = []
            anchors_out: List[Tuple[float, float]] = []

            if hands_detector is not None and detector_mode == "tasks" and mp_lib is not None:
                cur_ms = max(last_video_ts_ms + 1, int(time.monotonic() * 1000.0))
                last_video_ts_ms = cur_ms
                mp_img = mp_lib.Image(image_format=mp_lib.ImageFormat.SRGB, data=rgb)
                res = hands_detector.detect_for_video(mp_img, cur_ms)
                raw_hands = getattr(res, "hand_landmarks", None) or []
                raw_handed = getattr(res, "handedness", None) or []
                for idx, h_lms in enumerate(raw_hands):
                    pts = [(float(lm.x), float(lm.y), float(lm.z)) for lm in h_lms]
                    label_code = 1
                    conf = 1.0
                    if idx < len(raw_handed) and raw_handed[idx]:
                        cat0 = raw_handed[idx][0]
                        lbl = str(getattr(cat0, "category_name", getattr(cat0, "display_name", "right")) or "right").lower()
                        label_code = 0 if lbl == "left" else 1
                        conf = float(getattr(cat0, "score", 1.0))

                    engaged, s_palm, knuckle = extract_hand_metrics(pts, confidence=conf)
                    if not engaged:
                        continue
                    hands_out.append(pts)
                    handedness_out.append(label_code)
                    conf_out.append(conf)
                    scales_out.append(s_palm)
                    anchors_out.append(knuckle)
                    if len(hands_out) >= 2:
                        break
            elif hands_detector is not None and detector_mode == "solutions":
                res = hands_detector.process(rgb)
                if res and getattr(res, "multi_hand_landmarks", None):
                    for idx, h_lms in enumerate(res.multi_hand_landmarks):
                        pts = [(float(lm.x), float(lm.y), float(lm.z)) for lm in h_lms.landmark]
                        label_code = 1
                        conf = 1.0
                        if getattr(res, "multi_handedness", None) and idx < len(res.multi_handedness):
                            cls0 = res.multi_handedness[idx].classification[0]
                            lbl = cls0.label.lower()
                            label_code = 0 if lbl == "left" else 1
                            conf = float(getattr(cls0, "score", 1.0))

                        engaged, s_palm, knuckle = extract_hand_metrics(pts, confidence=conf)
                        if not engaged:
                            continue
                        hands_out.append(pts)
                        handedness_out.append(label_code)
                        conf_out.append(conf)
                        scales_out.append(s_palm)
                        anchors_out.append(knuckle)
                        if len(hands_out) >= 2:
                            break

            dt = max(1e-4, time.perf_counter() - t0)
            fps_ema = 0.85 * fps_ema + 0.15 * min(120.0, 1.0 / dt)
            shm.publish(
                hands_out,
                handedness=handedness_out,
                fps=fps_ema,
                frame_width=640,
                frame_height=360,
                confidences=conf_out,
                palm_scales=scales_out,
                knuckle_anchors=anchors_out,
            )

            if preview_shm is not None:
                prev_img = cv2.resize(norm_bgr, (320, 180), interpolation=cv2.INTER_AREA)
                # Subtle Ultron holographic cyan corner scan brackets on PiP
                b_col = (240, 200, 35)  # BGR Cyan-Gold accent
                for (cx0, cy0, dx0, dy0) in ((6, 6, 14, 14), (313, 6, -14, 14), (6, 173, 14, -14), (313, 173, -14, -14)):
                    cv2.line(prev_img, (cx0, cy0), (cx0 + dx0, cy0), b_col, 1, cv2.LINE_AA)
                    cv2.line(prev_img, (cx0, cy0), (cx0, cy0 + dy0), b_col, 1, cv2.LINE_AA)
                for h_i, pts in enumerate(hands_out):
                    is_right = h_i < len(handedness_out) and handedness_out[h_i] == 1
                    bone_col = (255, 225, 45) if is_right else (90, 235, 175)
                    for a, b in hand_connections:
                        p1 = (int(pts[a][0] * 320), int(pts[a][1] * 180))
                        p2 = (int(pts[b][0] * 320), int(pts[b][1] * 180))
                        cv2.line(prev_img, p1, p2, bone_col, 1, cv2.LINE_AA)
                    for j_idx, lm in enumerate(pts[:21]):
                        jx, jy = int(lm[0] * 320), int(lm[1] * 180)
                        if j_idx in (4, 8, 12, 16, 20):
                            cv2.circle(prev_img, (jx, jy), 3, (0, 210, 255), -1, cv2.LINE_AA)
                        else:
                            cv2.circle(prev_img, (jx, jy), 2, bone_col, -1, cv2.LINE_AA)
                    kx, ky = anchors_out[h_i]
                    kpx, kpy = int(kx * 320), int(ky * 180)
                    cv2.circle(prev_img, (kpx, kpy), 7, (0, 220, 255), 1, cv2.LINE_AA)
                    cv2.circle(prev_img, (kpx, kpy), 3, (0, 255, 255), -1, cv2.LINE_AA)
                preview_shm.write_frame(prev_img)
                del prev_img

            del rgb, mirrored, norm_bgr

            rem = frame_budget - (time.perf_counter() - t0)
            if rem > 0.001:
                time.sleep(rem)
    finally:
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass
        if hands_detector is not None:
            try:
                hands_detector.close()
            except Exception:
                pass
        # CRITICAL: Child ONLY closes handles, NEVER unlinks Windows SHM backing segments
        shm.close(unlink=False)
        if preview_shm is not None:
            preview_shm.close(unlink=False)


class IsolatedHandTracker:
    """Supervises the isolated 60 FPS CPU-only MediaPipe worker process and SeqLock SHM readers."""

    def __init__(
        self,
        camera_index: int = 0,
        target_fps: int = 60,
        enable_preview: bool = True,
        camera_selector: Optional[str] = None,
    ) -> None:
        self.camera_index = camera_index
        self.camera_selector = camera_selector
        self.target_fps = target_fps
        self.enable_preview = enable_preview
        self._shm: Optional[ShmVisionTelemetryBuffer] = None
        self._preview_shm: Optional[ShmCameraPreviewBuffer] = None
        self._stop_event: Optional[mp.synchronize.Event] = None
        self._process: Optional[mp.Process] = None

    @property
    def preview_shm_name(self) -> Optional[str]:
        return self._preview_shm.name if self._preview_shm is not None else None

    def start(self) -> bool:
        if self._process is not None and self._process.is_alive():
            return True
        try:
            from vision.dual_camera_manager import dual_camera_manager

            dual_camera_manager.release_for_subprocess()
        except Exception:
            pass
        self._shm = ShmVisionTelemetryBuffer(create=True)
        self._preview_shm = ShmCameraPreviewBuffer(create=True) if self.enable_preview else None
        ctx = mp.get_context("spawn")
        self._stop_event = ctx.Event()
        self._process = ctx.Process(
            target=_hand_worker_loop,
            args=(
                self._shm.name,
                self._stop_event,
                self.camera_index,
                self.target_fps,
                os.getpid(),
                self._preview_shm.name if self._preview_shm is not None else None,
                self.camera_selector,
            ),
            name="UltronHandTracker60FPS",
            daemon=True,
        )
        self._process.start()
        logger.info("IsolatedHandTracker started (PID=%s, SHM=%s).", self._process.pid, self._shm.name)
        return True

    def read_latest(self) -> Optional[HandLandmarkSnapshot]:
        if self._shm is None:
            return None
        return self._shm.read()

    def read_preview_frame(self) -> Tuple[int, Optional[np.ndarray]]:
        if self._preview_shm is None:
            return 0, None
        return self._preview_shm.read_frame()

    def stop(self) -> None:
        if self._stop_event is not None:
            self._stop_event.set()
        if self._process is not None:
            self._process.join(timeout=2.0)
            if self._process.is_alive():
                self._process.terminate()
            self._process = None
        if self._shm is not None:
            self._shm.close(unlink=True)
            self._shm = None
        if self._preview_shm is not None:
            self._preview_shm.close(unlink=True)
            self._preview_shm = None
        try:
            from vision.dual_camera_manager import dual_camera_manager

            dual_camera_manager.reacquire_after_subprocess()
        except Exception:
            pass
        logger.info("IsolatedHandTracker stopped.")
