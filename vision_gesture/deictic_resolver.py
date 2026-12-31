"""
Project Ultron HYPERION-CORE v21.0 - Deictic Co-Reference Spatial Ring & Resolver
Maintains a 5-second, 60 Hz circular buffer (`DeicticSpatialBuffer`, 300 slots) backed
by a pre-allocated `numpy.ndarray` / lock-free `ShmSeqLockBridge` tracking `(ts_ns,
cursor_x, cursor_y, gesture_state, hand_xyz, hovered_hwnd)` so deictic pronouns
("this", "that", "here", "there", "selected", "pointed") bind deterministically
at `t_utterance_ns - 85 ms` even if the user lowers their hand before finishing speech.
"""

from __future__ import annotations

import logging
import re
import threading
import time
from typing import Any, Dict, Optional, Tuple

import numpy as np

from core.shm_bridge import ShmSeqLockBridge

logger = logging.getLogger("Ultron.DeicticResolver")

DEICTIC_DTYPE = np.dtype(
    [
        ("ts_ns", "<i8"),          # 8B: monotonic perf_counter_ns
        ("cursor_x", "<i4"),       # 4B: physical screen X
        ("cursor_y", "<i4"),       # 4B: physical screen Y
        ("gesture_state", "<u1"),  # 1B: GestureStateEnum integer code
        ("_pad", "3u1"),           # 3B: alignment padding
        ("hand_xyz", "<3f4"),      # 12B: normalized 3D hand/knuckle vector
        ("hovered_hwnd", "<i8"),   # 8B: Win32 HWND under cursor
    ]
)

DEICTIC_CAPACITY = 300  # 5.0 seconds @ 60 Hz
MOTOR_VOCAL_SYNC_OFFSET_NS = 85_000_000  # 85 ms motor-vocal lead time

_DEICTIC_TRIGGER_RE = re.compile(
    r"\b(?:this|that|here|there|selected|pointed|circled|framed)\b",
    re.I,
)


class DeicticSpatialBuffer:
    """5-second, 60 Hz pre-allocated SoA ring buffer using lock-free SeqLock SHM or local ndarray."""

    def __init__(self, *, use_shm: bool = True, shm_name: Optional[str] = None, capacity: int = DEICTIC_CAPACITY) -> None:
        self.capacity = max(16, int(capacity))
        self._lock = threading.Lock()
        self._shm_bridge: Optional[ShmSeqLockBridge] = None
        if use_shm:
            try:
                self._shm_bridge = ShmSeqLockBridge(
                    name=shm_name or "ultron_deictic_spatial_v21",
                    capacity=self.capacity,
                    row_dtype=DEICTIC_DTYPE,
                    create=True,
                )
            except Exception as exc:
                logger.debug("DeicticSpatialBuffer SHM fallback to local ndarray: %s", exc)
                self._shm_bridge = None
        self._local_ring = np.zeros(self.capacity, dtype=DEICTIC_DTYPE)
        self._local_idx = 0
        self._local_count = 0

    def push(
        self,
        cursor_x: int,
        cursor_y: int,
        *,
        gesture_state: int = 0,
        hand_xyz: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        hovered_hwnd: int = 0,
        ts_ns: Optional[int] = None,
    ) -> int:
        """Records one 60 Hz pointer/hand sample into the circular spatial buffer."""
        stamp = int(ts_ns if ts_ns is not None else time.perf_counter_ns())
        row = np.zeros((), dtype=DEICTIC_DTYPE)
        row["ts_ns"] = stamp
        row["cursor_x"] = int(cursor_x)
        row["cursor_y"] = int(cursor_y)
        row["gesture_state"] = int(gesture_state) & 0xFF
        row["hand_xyz"] = (float(hand_xyz[0]), float(hand_xyz[1]), float(hand_xyz[2]))
        row["hovered_hwnd"] = int(hovered_hwnd)

        with self._lock:
            slot = self._local_idx % self.capacity
            self._local_ring[slot] = row
            self._local_idx += 1
            self._local_count = min(self.capacity, self._local_count + 1)
            if self._shm_bridge is not None:
                try:
                    self._shm_bridge.write_row(row)
                except Exception:
                    pass
        return stamp

    def query_at(self, target_ts_ns: int) -> Optional[Dict[str, Any]]:
        """Returns the spatial snapshot closest in time to `target_ts_ns` (O(N=300) vectorized NumPy)."""
        snap: np.ndarray
        if self._shm_bridge is not None:
            try:
                _, valid, ordered = self._shm_bridge.read_ring_snapshot()
                snap = ordered if valid > 0 else np.zeros(0, dtype=DEICTIC_DTYPE)
            except Exception:
                snap = np.zeros(0, dtype=DEICTIC_DTYPE)
        else:
            snap = np.zeros(0, dtype=DEICTIC_DTYPE)

        if len(snap) == 0:
            with self._lock:
                if self._local_count == 0:
                    return None
                snap = self._local_ring[: self._local_count].copy()

        timestamps = snap["ts_ns"]
        valid_mask = timestamps > 0
        if not np.any(valid_mask):
            return None
        valid_rows = snap[valid_mask]
        idx = int(np.argmin(np.abs(valid_rows["ts_ns"] - np.int64(target_ts_ns))))
        best = valid_rows[idx]
        return {
            "ts_ns": int(best["ts_ns"]),
            "delta_ms": round(abs(float(best["ts_ns"]) - float(target_ts_ns)) / 1_000_000.0, 2),
            "cursor_x": int(best["cursor_x"]),
            "cursor_y": int(best["cursor_y"]),
            "gesture_state": int(best["gesture_state"]),
            "hand_xyz": (
                float(best["hand_xyz"][0]),
                float(best["hand_xyz"][1]),
                float(best["hand_xyz"][2]),
            ),
            "hovered_hwnd": int(best["hovered_hwnd"]),
        }

    def query_velocity_valley(self, utter_ts_ns: int, window_ns: int = 280_000_000) -> Optional[Dict[str, Any]]:
        """
        SERAPHIM-APEX v30.0: Scans `[utter_ts_ns - window_ns .. utter_ts_ns]` and selects the
        minimum cursor-velocity inflection (dwell valley) weighted by proximity to `t - 85ms`.
        """
        snap: np.ndarray
        if self._shm_bridge is not None:
            try:
                _, valid, ordered = self._shm_bridge.read_ring_snapshot()
                snap = ordered if valid > 0 else np.zeros(0, dtype=DEICTIC_DTYPE)
            except Exception:
                snap = np.zeros(0, dtype=DEICTIC_DTYPE)
        else:
            snap = np.zeros(0, dtype=DEICTIC_DTYPE)

        if len(snap) == 0:
            with self._lock:
                if self._local_count == 0:
                    return None
                snap = self._local_ring[: self._local_count].copy()

        ts = snap["ts_ns"]
        lo = int(utter_ts_ns) - int(window_ns)
        mask = (ts > 0) & (ts >= lo) & (ts <= int(utter_ts_ns))
        win_rows = snap[mask]
        if len(win_rows) < 2:
            return self.query_at(int(utter_ts_ns) - MOTOR_VOCAL_SYNC_OFFSET_NS)

        order = np.argsort(win_rows["ts_ns"])
        rows = win_rows[order]
        dts = np.maximum(1.0, np.diff(rows["ts_ns"]).astype(np.float64) / 1_000_000_000.0)
        dx = np.diff(rows["cursor_x"].astype(np.float64))
        dy = np.diff(rows["cursor_y"].astype(np.float64))
        speeds = np.hypot(dx, dy) / dts  # px/sec
        # Assign speed[i] from incoming step (index 0 shares speed[0])
        pt_speeds = np.empty(len(rows), dtype=np.float64)
        pt_speeds[0] = speeds[0]
        pt_speeds[1:] = speeds

        target_anchor = float(int(utter_ts_ns) - MOTOR_VOCAL_SYNC_OFFSET_NS)
        norm_speed = pt_speeds / max(1.0, float(pt_speeds.max()) if pt_speeds.max() > 0 else 1.0)
        time_penalty = np.abs(rows["ts_ns"].astype(np.float64) - target_anchor) / float(MOTOR_VOCAL_SYNC_OFFSET_NS)
        cost = norm_speed + 0.35 * time_penalty
        best_idx = int(np.argmin(cost))
        best = rows[best_idx]
        return {
            "ts_ns": int(best["ts_ns"]),
            "delta_ms": round(abs(float(best["ts_ns"]) - target_anchor) / 1_000_000.0, 2),
            "cursor_x": int(best["cursor_x"]),
            "cursor_y": int(best["cursor_y"]),
            "gesture_state": int(best["gesture_state"]),
            "hand_xyz": (
                float(best["hand_xyz"][0]),
                float(best["hand_xyz"][1]),
                float(best["hand_xyz"][2]),
            ),
            "hovered_hwnd": int(best["hovered_hwnd"]),
            "valley_speed_px_s": round(float(pt_speeds[best_idx]), 2),
        }

    def close(self) -> None:
        if self._shm_bridge is not None:
            self._shm_bridge.close(unlink=True)
            self._shm_bridge = None


class DeicticCoRefResolver:
    """Resolves spoken deictic pronouns to exact screen coordinates, UIA controls & window handles."""

    def __init__(self, spatial_buffer: Optional[DeicticSpatialBuffer] = None) -> None:
        self.buffer = spatial_buffer or DeicticSpatialBuffer(use_shm=True)
        self._last_region_capture: Optional[Dict[str, Any]] = None
        self._last_region_ts: float = 0.0

    def get_recent_region_capture(self, max_age_sec: float = 45.0) -> Optional[Dict[str, Any]]:
        if self._last_region_capture is not None and (time.monotonic() - self._last_region_ts) <= max_age_sec:
            return dict(self._last_region_capture)
        return None

    @staticmethod
    def contains_deictic(text: str) -> bool:
        return bool(_DEICTIC_TRIGGER_RE.search(text or ""))

    def resolve_at_timestamp(
        self,
        ts_ns: Optional[int] = None,
        *,
        trigger: str = "this",
    ) -> Optional[Dict[str, Any]]:
        """
        SERAPHIM-APEX v30.0: Scans velocity-valley dwell point across `[ts_ns - 280ms .. ts_ns]`.
        Honors `PALM_HALO_FREEZE` / `BIMANUAL_L_FRAME` active locks with confidence=1.0.
        """
        t_ref = int(ts_ns if ts_ns is not None else time.perf_counter_ns())
        try:
            from core.state_store import state_store

            gs = state_store.snapshot().gesture
            if getattr(gs, "halo_frozen", False) and (gs.cursor_x > 0 or gs.cursor_y > 0):
                cx, cy = int(round(gs.cursor_x)), int(round(gs.cursor_y))
                uia_info = None
                try:
                    from automation.win_uia import win_uia

                    uia_info = win_uia.element_from_point(cx, cy)
                except Exception:
                    pass
                return {
                    "trigger": trigger,
                    "lookup_ts_ns": t_ref,
                    "ts_ns": t_ref,
                    "delta_ms": 0.0,
                    "cursor_x": cx,
                    "cursor_y": cy,
                    "gesture_state": 0,
                    "hand_xyz": (0.0, 0.0, 0.0),
                    "hovered_hwnd": 0,
                    "confidence": 1.0,
                    "locked_mode": "PALM_HALO_FREEZE",
                    "uia_element": uia_info,
                }
            lframe = getattr(gs, "lframe_bbox", None)
            if lframe and len(lframe) == 4:
                x1, y1, x2, y2 = [int(v) for v in lframe]
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                return {
                    "trigger": trigger,
                    "lookup_ts_ns": t_ref,
                    "ts_ns": t_ref,
                    "delta_ms": 0.0,
                    "cursor_x": cx,
                    "cursor_y": cy,
                    "lframe_bbox": (x1, y1, x2, y2),
                    "confidence": 1.0,
                    "locked_mode": "BIMANUAL_L_FRAME",
                    "uia_element": None,
                }
        except Exception:
            pass

        sample = self.buffer.query_velocity_valley(t_ref)
        if sample is None:
            return None

        uia_info: Optional[Dict[str, Any]] = None
        try:
            from automation.win_uia import win_uia

            uia_info = win_uia.element_from_point(sample["cursor_x"], sample["cursor_y"])
        except Exception:
            uia_info = None

        blender_hit = self._read_blender_raycast_hit(sample["cursor_x"], sample["cursor_y"])
        res = {
            "trigger": trigger,
            "lookup_ts_ns": t_ref - MOTOR_VOCAL_SYNC_OFFSET_NS,
            "confidence": 0.92,
            **sample,
            "uia_element": uia_info,
        }
        if blender_hit is not None:
            res["blender_raycast"] = blender_hit
            res["confidence"] = 0.98
        return res

    @staticmethod
    def _read_blender_raycast_hit(cursor_x: int, cursor_y: int) -> Optional[Dict[str, Any]]:
        """Reads 3D viewport raycast intersection (`hit_obj_name`, `hit_face_idx`, `hit_normal_xyz`) if available."""
        try:
            from agent.blender_visual_critic import BlenderOpCode, blender_command_bridge, blender_telemetry_bridge
            from core.state_store import state_store

            blender_command_bridge.send_command(
                int(BlenderOpCode.RAYCAST_INSPECT),
                screen_xy=(int(cursor_x), int(cursor_y)),
            )
            hit = blender_telemetry_bridge.read_latest_raycast()
            if hit is not None and hit.get("obj_name"):
                target_lbl = f"{hit['obj_name']}:face#{hit.get('face_idx', -1)}"
                try:
                    state_store.update_gesture(blender_raycast_target=target_lbl)
                except Exception:
                    pass
                return hit
        except Exception:
            pass
        return None

    def resolve_region_bbox(self, bbox: Tuple[int, int, int, int]) -> Dict[str, Any]:
        """
        HYPER-GESTURE APEX v38.0: Captures & extracts text/UIA context inside an
        `AIR_LASSO_CIRCLE` or `BIMANUAL_L_FRAME` bounding box strictly on CPU (0 MB VRAM).
        """
        if not bbox or len(bbox) != 4:
            return {"bbox": bbox, "ocr_text": "", "center_xy": (0, 0), "uia_element": None}
        x1, y1, x2, y2 = [int(v) for v in bbox]
        lx, rx = min(x1, x2), max(x1, x2)
        ty, by = min(y1, y2), max(y1, y2)
        cx, cy = (lx + rx) // 2, (ty + by) // 2
        w, h = max(12, rx - lx), max(12, by - ty)

        uia_info = None
        try:
            from automation.win_uia import win_uia

            uia_info = win_uia.element_from_point(cx, cy)
        except Exception:
            uia_info = None

        ocr_text = ""
        try:
            import mss
            from automation.live_screen_observer import get_rapid_ocr_engine

            with mss.MSS() as sct:
                raw = sct.grab({"left": lx, "top": ty, "width": w, "height": h})
                img_np = np.asarray(raw, dtype=np.uint8)[:, :, :3]
            engine = get_rapid_ocr_engine()
            if engine is not None:
                res, _ = engine(img_np)
                if res:
                    ocr_text = " ".join(str(item[1]).strip() for item in res if len(item) >= 2 and str(item[1]).strip())
        except Exception:
            ocr_text = ""

        res_region = {
            "bbox": (lx, ty, rx, by),
            "center_xy": (cx, cy),
            "ocr_text": ocr_text[:600],
            "uia_element": uia_info,
        }
        self._last_region_capture = dict(res_region)
        self._last_region_ts = time.monotonic()
        return res_region

    def resolve_for_utterance(
        self,
        text: str,
        *,
        utterance_ts_ns: Optional[int] = None,
        word_timestamps_ns: Optional[Dict[str, int]] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Resolves deictic references via velocity-valley inflection scanning around `t_trigger - 85ms`,
        probing UIA element metadata and any recent Lasso/L-Frame region OCR without changing focus.
        """
        m = _DEICTIC_TRIGGER_RE.search(text or "")
        if not m:
            return None
        tok = m.group(0).lower()
        t_ref = int(utterance_ts_ns if utterance_ts_ns is not None else time.perf_counter_ns())
        if word_timestamps_ns and tok in word_timestamps_ns:
            t_ref = int(word_timestamps_ns[tok])
        res = self.resolve_at_timestamp(t_ref, trigger=tok)
        recent_reg = self.get_recent_region_capture(max_age_sec=45.0)
        if recent_reg is not None:
            if res is None:
                bb = recent_reg.get("bbox") or (0, 0, 0, 0)
                cxy = recent_reg.get("center_xy") or (
                    (int(bb[0]) + int(bb[2])) // 2,
                    (int(bb[1]) + int(bb[3])) // 2,
                )
                res = {
                    "trigger": tok,
                    "lookup_ts_ns": t_ref,
                    "cursor_x": int(cxy[0]),
                    "cursor_y": int(cxy[1]),
                    "uia_element": recent_reg.get("uia_element"),
                    "confidence": 0.94,
                }
            res["region_capture"] = recent_reg
        return res


deictic_spatial_buffer = DeicticSpatialBuffer(use_shm=True)
deictic_resolver = DeicticCoRefResolver(deictic_spatial_buffer)
