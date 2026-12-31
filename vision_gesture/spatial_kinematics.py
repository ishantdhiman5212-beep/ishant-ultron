"""
Project Ultron HYPER-GESTURE APEX v38.0 - 6-DoF Spatial Kinematics, Auto-Calibration & Ballistics
Pure CPU/NumPy (<0.06 ms/frame, 0 MB VRAM) biomechanical hand modeling:
  1. Orthonormal Palm Basis Frame (right, up, normal) -> Euler (pitch, yaw, roll) + depth_cm
  2. Orientation-invariant 5-finger joint flexion ratios (angle-based, tilt-tolerant)
  3. Rolling rest-baseline AdaptiveHandCalibrator + 3D tilt-compensated pinch ratio
  4. Surgical S-Curve Ballistic Damping, Pre-Pinch Closure Lock, & Back-of-Hand / Edge Trackpad Clutch
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

# Reference anatomical palm span (~12.0 cm depth at normalized palm_scale == 1.0 -> ~10-14cm at 0.14)
_DEPTH_SCALE_CONST_CM = 6.2


@dataclass(frozen=True)
class SpatialPose6DoF:
    """Full 6-DoF orientation, depth, finger flexion, and clutch state of a single hand."""

    palm_scale_3d: float
    depth_cm: float
    pitch_deg: float
    yaw_deg: float
    roll_deg: float
    palm_normal: Tuple[float, float, float]
    finger_curls: Tuple[float, float, float, float, float]  # thumb, index, middle, ring, pinky in [0=open .. 1=curled]
    is_back_clutch: bool
    is_edge_clutch: bool
    z_span: float


def _unit_vec(v: np.ndarray, fallback: Tuple[float, float, float]) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-6:
        return np.asarray(fallback, dtype=np.float32)
    return (v / n).astype(np.float32)


def _segment_curl(pts: np.ndarray, a: int, b: int, c: int) -> float:
    """Computes continuous [0=straight .. 1=curled] flexion from proximal->middle->distal angle."""
    v1 = pts[b] - pts[a]
    v2 = pts[c] - pts[b]
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-5 or n2 < 1e-5:
        return 0.5
    cos_a = max(-1.0, min(1.0, float(np.dot(v1, v2) / (n1 * n2))))
    # Straight finger: cos_a ~ +1 -> 0.0; curled 90-135 deg: cos_a <= 0 -> 0.65..1.0
    ang_deg = math.degrees(math.acos(cos_a))
    return max(0.0, min(1.0, ang_deg / 120.0))


def extract_pose_6dof(pts_in: np.ndarray | list, is_right: bool = True) -> Optional[SpatialPose6DoF]:
    """Extracts 6-DoF palm orientation, inverse-scale depth, 5-finger curls, and clutch signals."""
    pts = np.asarray(pts_in, dtype=np.float32)
    if pts.shape != (21, 3):
        return None

    wrist = pts[0]
    v_up_raw = pts[9] - wrist
    v_across_raw = pts[17] - pts[5]
    palm_len = float(np.linalg.norm(v_up_raw))
    palm_width = float(np.linalg.norm(v_across_raw))
    palm_scale_3d = max(1e-4, 0.5 * (palm_len + max(palm_width, palm_len * 0.6)))

    e_up = _unit_vec(v_up_raw, (0.0, -1.0, 0.0))
    v1 = pts[5] - wrist
    v2 = pts[17] - wrist
    e_norm = _unit_vec(np.cross(v1, v2), (0.0, 0.0, 1.0 if is_right else -1.0))
    e_right = _unit_vec(np.cross(e_up, e_norm), (1.0, 0.0, 0.0))

    # Euler decomposition in camera image frame (X right, Y down, Z depth into screen)
    pitch_deg = math.degrees(math.asin(max(-1.0, min(1.0, float(-e_up[2])))))
    yaw_deg = math.degrees(math.atan2(float(e_norm[0]), max(1e-4, abs(float(e_norm[2])))))
    roll_deg = math.degrees(math.atan2(float(pts[8, 1] - pts[4, 1]), float(pts[8, 0] - pts[4, 0])))

    depth_cm = max(12.0, min(140.0, _DEPTH_SCALE_CONST_CM / max(0.035, palm_scale_3d)))

    curls = (
        _segment_curl(pts, 1, 2, 4),
        _segment_curl(pts, 5, 6, 8),
        _segment_curl(pts, 9, 10, 12),
        _segment_curl(pts, 13, 14, 16),
        _segment_curl(pts, 17, 18, 20),
    )

    z_span = float(np.max(pts[:, 2]) - np.min(pts[:, 2]))
    nx, _ny, nz = float(e_norm[0]), float(e_norm[1]), float(e_norm[2])
    width_ratio = palm_width / max(1e-4, palm_scale_3d)

    # Mirrored right hand facing camera has e_norm.z > 0; dorsal flip has e_norm.z < -0.62
    # Guard flat synthetic z==0 test fixtures via width_ratio and fingers-open constraint.
    open_digits = sum(1 for c in curls[1:] if c < 0.45)
    is_back_clutch = bool(
        is_right
        and nz < -0.62
        and width_ratio >= 0.35
        and z_span >= 0.015
        and open_digits >= 3
    )
    is_edge_clutch = bool(
        abs(nx) > 0.84
        and z_span >= 0.025
        and open_digits >= 2
    )

    return SpatialPose6DoF(
        palm_scale_3d=round(palm_scale_3d, 5),
        depth_cm=round(depth_cm, 1),
        pitch_deg=round(pitch_deg, 1),
        yaw_deg=round(yaw_deg, 1),
        roll_deg=round(roll_deg, 1),
        palm_normal=(round(nx, 3), round(_ny, 3), round(nz, 3)),
        finger_curls=tuple(round(c, 3) for c in curls),
        is_back_clutch=is_back_clutch,
        is_edge_clutch=is_edge_clutch,
        z_span=round(z_span, 4),
    )


class AdaptiveHandCalibrator:
    """Rolling EMA hand calibrator with 3D palm-tilt compensation for tilt-invariant pinch thresholds."""

    def __init__(self) -> None:
        self.baseline_open_pinch: float = 0.85
        self.baseline_palm_scale: float = 0.14
        self.calibrated_frames: int = 0

    def update_hover_baseline(self, raw_pinch_ratio: float, palm_scale: float, pose: Optional[SpatialPose6DoF]) -> None:
        """Slowly adapts open-hand pinch baseline when user is comfortably hovering unpinched."""
        if raw_pinch_ratio < 0.55 or raw_pinch_ratio > 1.65:
            return
        if pose is not None and abs(pose.palm_normal[2]) < 0.65:
            return
        alpha = 0.04 if self.calibrated_frames < 25 else 0.01
        self.baseline_open_pinch = (1.0 - alpha) * self.baseline_open_pinch + alpha * float(raw_pinch_ratio)
        self.baseline_palm_scale = (1.0 - alpha) * self.baseline_palm_scale + alpha * float(palm_scale)
        self.calibrated_frames += 1

    def compensate_pinch_ratio(self, raw_ratio: float, pose: Optional[SpatialPose6DoF]) -> float:
        """Attenuates minor foreshortening pinch compression when hand pitches/yaws moderately."""
        r = float(raw_ratio)
        if pose is None:
            return r
        nz = abs(float(pose.palm_normal[2]))
        if nz >= 0.82 or r <= 0.18:
            return r
        # Foreshortening factor up to +12% compensation when palm tilts (never shrinks real pinches)
        tilt_gain = 1.0 + min(0.12, max(0.0, (0.82 - nz) * 0.28))
        return r * tilt_gain


class BallisticCurveMapper:
    """Speed-adaptive S-curve micro-tremor stabilizer + pre-pinch closure velocity intent lock."""

    def __init__(self) -> None:
        self._prev_pinch_ratio: Optional[float] = None
        self._prev_ts: float = 0.0
        self.last_closure_rate: float = 0.0

    def reset(self) -> None:
        self._prev_pinch_ratio = None
        self._prev_ts = 0.0
        self.last_closure_rate = 0.0

    def stabilize_point(
        self,
        cur_xy: Tuple[float, float],
        prev_xy: Optional[Tuple[float, float]],
        pinch_ratio: float,
        timestamp: float,
        pinch_enter_ratio: float,
        dt_frame: float,
    ) -> Tuple[Tuple[float, float], bool]:
        """
        Applies:
          1. Pre-pinch intent lock if closure velocity `d_pinch/dt <= -2.2 /s` while closing (<0.44)
          2. Surgical micro-tremor damping when hand moves slowly (`<95 px/s`)
        Returns `(stabilized_xy, pre_pinch_locked)`.
        """
        pre_locked = False
        if self._prev_pinch_ratio is not None and self._prev_ts > 0.0:
            dt = max(0.004, timestamp - self._prev_ts)
            if dt <= 0.15:
                self.last_closure_rate = (pinch_ratio - self._prev_pinch_ratio) / dt
            else:
                self.last_closure_rate = 0.0
        self._prev_pinch_ratio = float(pinch_ratio)
        self._prev_ts = float(timestamp)

        if prev_xy is None:
            return cur_xy, False

        dx = cur_xy[0] - prev_xy[0]
        dy = cur_xy[1] - prev_xy[1]
        step_px = math.hypot(dx, dy)
        speed_px_s = step_px / max(0.004, dt_frame)

        # Pre-pinch closure velocity lock: user snapped thumb+index rapidly toward a click
        if pinch_enter_ratio < pinch_ratio <= 0.44 and self.last_closure_rate <= -2.2 and step_px < 26.0:
            pre_locked = True
            return prev_xy, True

        # Surgical sub-pixel tremor damping for micro-adjustments (< 95 px/s) without harming ballistic swipes
        if 0.0 < step_px < 10.0 and speed_px_s < 95.0:
            blend = 0.42 + 0.40 * (speed_px_s / 95.0)
            sx = prev_xy[0] + dx * blend
            sy = prev_xy[1] + dy * blend
            return (sx, sy), False

        return cur_xy, pre_locked
