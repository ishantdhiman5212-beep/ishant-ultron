"""
Project Ultron OMEGA-SPEC v5.0 - JARVIS Bimanual 6-DoF Spatial Gesture FSM
Features:
1. Knuckle Cursor Anchor `(L5 + L9)/2` + Scale-invariant `S_palm` ratios
2. Confidence-weighted 3D One-Euro Filter (`min_cutoff=0.85, beta=0.045`) + 120Hz Taylor dead-reckoning
3. 250ms Lookback Buffer + 85ms Pinch-Down Freeze (0.0px click drift)
4. 100ms Occlusion Coasting + >120ms fail-safe `release_all_inputs()`
5. Edge-latched Bimanual 6-DoF Controls:
   - Right 3-Finger Pinch -> `SCULPT_MODAL_ACTIVE`
   - Left Fist -> `ORBIT_3D` (`MMB`)
   - Left Peace Sign -> `PAN_3D` (`Shift+MMB`)
   - Dual-Hand Pinch Spread -> `ZOOM_3D` (`Wheel`)
   - Dual-Fist Hold (400ms) -> `KILL_SWITCH`
"""

from __future__ import annotations

import logging
import math
import time
from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Deque, List, Optional, Tuple

import numpy as np

from core.event_bus import EventPriority, event_bus
from core.state_store import state_store
from vision_gesture.one_euro_filter import VectorOneEuroFilter
from vision_gesture.spatial_kinematics import (
    AdaptiveHandCalibrator,
    BallisticCurveMapper,
    SpatialPose6DoF,
    extract_pose_6dof,
)
from vision_gesture.trajectory_classifier import TrajectoryClassifier

logger = logging.getLogger("Ultron.GestureFSM")


class GestureStateEnum(str, Enum):
    IDLE = "IDLE"
    HOVER = "HOVER"
    PINCH_CLICK = "PINCH_CLICK"
    DRAGGING = "DRAGGING"
    RIGHT_CLICK = "RIGHT_CLICK"
    SCROLLING = "SCROLLING"
    SCULPT_MODAL_ACTIVE = "SCULPT_MODAL_ACTIVE"
    ORBIT_3D = "ORBIT_3D"
    PAN_3D = "PAN_3D"
    ZOOM_3D = "ZOOM_3D"
    KILL_SWITCH = "KILL_SWITCH"
    # SERAPHIM-APEX v30.0 Spatio-Temporal Primitives (14+ total active modes)
    AIR_DIAL_ROTARY = "AIR_DIAL_ROTARY"
    BIMANUAL_L_FRAME = "BIMANUAL_L_FRAME"
    AIR_LASSO_CIRCLE = "AIR_LASSO_CIRCLE"
    THREE_FINGER_SWIPE = "THREE_FINGER_SWIPE"
    PALM_HALO_FREEZE = "PALM_HALO_FREEZE"
    FLICK_DISMISS_UP_DOWN = "FLICK_DISMISS_UP_DOWN"
    BIMANUAL_CLAP_MERGE = "BIMANUAL_CLAP_MERGE"
    # STARK-MARK-X Whole-OS Spatial Control Primitives
    STARK_RADIAL_MENU = "STARK_RADIAL_MENU"
    WINDOW_GRAB = "WINDOW_GRAB"
    THUMB_COMMAND = "THUMB_COMMAND"
    BIMANUAL_SPREAD = "BIMANUAL_SPREAD"
    # HYPER-GESTURE APEX v38.0 Spatial Intelligence Primitives
    PALM_CLUTCH_PAUSE = "PALM_CLUTCH_PAUSE"
    AIR_GLYPH_RUNE = "AIR_GLYPH_RUNE"
    RING_PINCH_ACTION = "RING_PINCH_ACTION"
    PINKY_PINCH_VOICE = "PINKY_PINCH_VOICE"
    BIMANUAL_STEERING_6DOF = "BIMANUAL_STEERING_6DOF"


@dataclass(frozen=True)
class GestureFrameOutput:
    state: GestureStateEnum
    cursor_xy: Tuple[float, float]
    click_xy: Optional[Tuple[float, float]]
    pinch_ratio: float
    event: str = ""
    scroll_clicks: int = 0
    modal_action: str = ""
    zoom_ticks: int = 0
    delta_xy: Tuple[float, float] = (0.0, 0.0)
    dial_delta_deg: float = 0.0
    lasso_bbox: Optional[Tuple[int, int, int, int]] = None
    lframe_bbox: Optional[Tuple[int, int, int, int]] = None
    direction: str = ""
    radial_sector: int = -1
    radial_center_xy: Optional[Tuple[float, float]] = None
    speed_px_s: float = 0.0
    roll_delta_deg: float = 0.0
    depth_cm: float = 0.0
    palm_pitch_deg: float = 0.0
    palm_yaw_deg: float = 0.0
    palm_roll_deg: float = 0.0
    glyph_name: str = ""
    clutch_active: bool = False


class SpatialGestureFSM:
    """Knuckle-anchored bimanual Schmitt-trigger gesture state machine with dead-reckoning."""

    def __init__(
        self,
        screen_w: int = 1920,
        screen_h: int = 1080,
        pinch_enter_ratio: float = 0.28,
        pinch_exit_ratio: float = 0.42,
        lookback_ms: float = 250.0,
        drag_hold_sec: float = 0.28,
        pinch_freeze_ms: float = 85.0,
        occlusion_coast_ms: float = 100.0,
        occlusion_release_ms: float = 120.0,
        on_click_callback: Optional[Callable[[int, int, str], None]] = None,
    ) -> None:
        self.screen_w = int(screen_w)
        self.screen_h = int(screen_h)
        self.pinch_enter_ratio = float(pinch_enter_ratio)
        self.pinch_exit_ratio = float(pinch_exit_ratio)
        self.lookback_sec = float(lookback_ms) / 1000.0
        self.drag_hold_sec = float(drag_hold_sec)
        self.pinch_freeze_sec = float(pinch_freeze_ms) / 1000.0
        self.occlusion_coast_sec = float(occlusion_coast_ms) / 1000.0
        self.occlusion_release_sec = float(occlusion_release_ms) / 1000.0
        self.on_click_callback = on_click_callback

        self.filter_3d = VectorOneEuroFilter(freq=60.0, min_cutoff=0.85, beta=0.045, d_cutoff=1.0)
        self._lookback_ring: Deque[Tuple[float, float, float, float]] = deque(maxlen=64)

        self.state: GestureStateEnum = GestureStateEnum.IDLE
        self._pinch_active: bool = False
        self._pinch_start_ts: float = 0.0
        self._pinch_freeze_until: float = 0.0
        self._locked_click_xy: Optional[Tuple[float, float]] = None
        self._dual_fist_start_ts: Optional[float] = None
        self._last_right_pinch_ts: float = 0.0
        self._two_finger_prev_xy: Optional[Tuple[float, float]] = None
        self._last_tab_swipe_ts: float = 0.0

        # Occlusion coasting & edge-latched bimanual state
        self._last_hand_seen_ts: float = 0.0
        self._occlusion_released: bool = True
        self._last_cursor_xy: Tuple[float, float] = (0.0, 0.0)
        self._prev_cursor_xy: Optional[Tuple[float, float]] = None
        self._active_left_mode: str = ""  # "", "orbit", "pan"
        self._sculpt_active: bool = False
        self._dual_spread_prev: Optional[float] = None
        self.trajectory = TrajectoryClassifier(screen_w=self.screen_w, screen_h=self.screen_h)
        self._halo_locked_xy: Optional[Tuple[float, float]] = None
        self._suppress_release_click: bool = False
        self._dial_accum_deg: float = 0.0

        # Stark-Mark-X state: Radial Wheel, Window Grab Snap, Double-Click, Smooth Scroll, HUD Trail
        self._last_frame_ts: float = 0.0
        self._last_speed_px_s: float = 0.0
        self._radial_active: bool = False
        self._radial_center_xy: Optional[Tuple[float, float]] = None
        self._radial_sector: int = -1
        self._last_window_snap_ts: float = 0.0
        self._last_left_click_ts: float = 0.0
        self._last_left_click_xy: Tuple[float, float] = (0.0, 0.0)
        self._scroll_accum: float = 0.0
        self.cursor_trail: Deque[Tuple[float, float]] = deque(maxlen=14)
        self.latest_hands: List[List[Tuple[float, float, float]]] = []
        self.latest_handedness: List[int] = []

        # HYPER-GESTURE APEX v38.0 Calibration, Ballistics, Clutch & Chord states
        self.calibrator = AdaptiveHandCalibrator()
        self.ballistics = BallisticCurveMapper()
        self._clutch_locked_xy: Optional[Tuple[float, float]] = None
        self._last_ring_pinch_ts: float = 0.0
        self._last_pinky_pinch_ts: float = 0.0
        self._last_pose_6dof: Optional[SpatialPose6DoF] = None

    @staticmethod
    def _dist3(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> float:
        return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)

    @staticmethod
    def _is_two_finger_scroll_posture(pts: List[Tuple[float, float, float]], palm_scale: float) -> bool:
        """Index + middle extended side-by-side while ring finger is curled."""
        index_extended = pts[8][1] < pts[6][1] - 0.02
        middle_extended = pts[12][1] < pts[10][1] - 0.02
        ring_curled = pts[16][1] > pts[14][1] - 0.01 or SpatialGestureFSM._dist3(pts[0], pts[16]) < palm_scale * 1.25
        together = (SpatialGestureFSM._dist3(pts[8], pts[12]) / max(1e-4, palm_scale)) < 0.38
        return index_extended and middle_extended and ring_curled and together

    @staticmethod
    def _is_peace_sign(pts: List[Tuple[float, float, float]], palm_scale: float) -> bool:
        """Left-hand Peace Sign: index & middle clearly extended, ring & pinky curled."""
        idx_ext = SpatialGestureFSM._dist3(pts[0], pts[8]) / max(1e-4, palm_scale) > 1.35
        mid_ext = SpatialGestureFSM._dist3(pts[0], pts[12]) / max(1e-4, palm_scale) > 1.35
        ring_curled = SpatialGestureFSM._dist3(pts[0], pts[16]) / max(1e-4, palm_scale) < 1.20
        pinky_curled = SpatialGestureFSM._dist3(pts[0], pts[20]) / max(1e-4, palm_scale) < 1.20
        return idx_ext and mid_ext and ring_curled and pinky_curled

    @staticmethod
    def _is_fist(pts: List[Tuple[float, float, float]]) -> bool:
        wrist = pts[0]
        palm = max(1e-4, SpatialGestureFSM._dist3(wrist, pts[9]))
        tips = (pts[8], pts[12], pts[16], pts[20])
        return all(SpatialGestureFSM._dist3(wrist, tip) / palm < 1.15 for tip in tips)

    @staticmethod
    def _is_three_finger_sculpt(pts: List[Tuple[float, float, float]], palm_scale: float) -> bool:
        """3-finger pinch (thumb + index + middle pinched together)."""
        r_idx = SpatialGestureFSM._dist3(pts[4], pts[8]) / max(1e-4, palm_scale)
        r_mid = SpatialGestureFSM._dist3(pts[4], pts[12]) / max(1e-4, palm_scale)
        r_im = SpatialGestureFSM._dist3(pts[8], pts[12]) / max(1e-4, palm_scale)
        return r_idx <= 0.34 and r_mid <= 0.36 and r_im <= 0.34

    def _select_lookback_coordinate(self, now: float, fallback_xy: Tuple[float, float]) -> Tuple[float, float]:
        cutoff_oldest = now - self.lookback_sec
        valid = [entry for entry in self._lookback_ring if entry[0] >= cutoff_oldest]
        if not valid:
            return fallback_xy
        for _ts, x, y, ratio in valid:
            if ratio >= self.pinch_exit_ratio:
                return (x, y)
        return (valid[0][1], valid[0][2])

    @staticmethod
    def _safe_release_inputs() -> None:
        try:
            from automation.win32_input import win32_input

            win32_input.release_all_inputs()
        except Exception:
            pass

    def _split_hands(
        self,
        hands: List[List[Tuple[float, float, float]]],
        handedness: Optional[List[int]],
        confidences: Optional[Tuple[float, float] | List[float]],
    ) -> Tuple[List[Tuple[float, float, float]], float, Optional[List[Tuple[float, float, float]]]]:
        """Assigns primary pointer hand (Right=1 preferred, else hands[0]) and optional Left modifier hand."""
        if not hands:
            return [], 1.0, None
        c0 = float(confidences[0]) if confidences and len(confidences) > 0 else 1.0
        c1 = float(confidences[1]) if confidences and len(confidences) > 1 else 1.0
        if len(hands) == 1:
            return hands[0], c0, None

        if handedness and len(handedness) >= 2:
            if handedness[0] == 1 and handedness[1] == 0:
                return hands[0], c0, hands[1]
            if handedness[1] == 1 and handedness[0] == 0:
                return hands[1], c1, hands[0]
        # Default fallback: first hand primary, second hand modifier
        return hands[0], c0, hands[1]

    def update(
        self,
        hands: List[List[Tuple[float, float, float]]],
        timestamp: Optional[float] = None,
        handedness: Optional[List[int]] = None,
        confidences: Optional[Tuple[float, float] | List[float]] = None,
    ) -> GestureFrameOutput:
        """Processes 1-2 hands of 21-point 3D landmarks through One-Euro + Bimanual 6-DoF FSM."""
        now = time.perf_counter() if timestamp is None else float(timestamp)

        if not hands or len(hands[0]) < 21:
            lost_elapsed = (now - self._last_hand_seen_ts) if self._last_hand_seen_ts > 0 else 999.0
            if self._last_hand_seen_ts > 0 and lost_elapsed <= self.occlusion_coast_sec:
                pred = self.filter_3d.predict(lost_elapsed)
                if pred is not None:
                    cx = max(0.0, min(float(self.screen_w), float(pred[0])))
                    cy = max(0.0, min(float(self.screen_h), float(pred[1])))
                    self._last_cursor_xy = (cx, cy)
                    return GestureFrameOutput(self.state, (cx, cy), None, 1.0, "")

            modal_evt = ""
            if not self._occlusion_released and lost_elapsed > self.occlusion_release_sec:
                self._occlusion_released = True
                modal_evt = "occlusion_release"
                self._safe_release_inputs()

            self.state = GestureStateEnum.IDLE
            self._pinch_active = False
            self._dual_fist_start_ts = None
            self._active_left_mode = ""
            self._sculpt_active = False
            self._dual_spread_prev = None
            self._prev_cursor_xy = None
            self._radial_active = False
            self._radial_sector = -1
            self._scroll_accum = 0.0
            self._clutch_locked_xy = None
            self._last_pose_6dof = None
            self.ballistics.reset()
            self.trajectory.reset_bimanual_steering()
            self.latest_hands = []
            self.latest_handedness = []
            self.cursor_trail.clear()
            state_store.update_gesture(hand_detected=False, active_gesture="IDLE", radial_sector=-1, clutch_active=False)
            return GestureFrameOutput(self.state, (0.0, 0.0), None, 1.0, modal_evt, modal_action=modal_evt)

        self._last_hand_seen_ts = now
        self._occlusion_released = False
        self.latest_hands = [list(h) for h in hands[:2]]
        self.latest_handedness = list(handedness[:2]) if handedness else [1] * min(2, len(hands))

        # Dual-fist emergency kill switch (400ms hold)
        if len(hands) >= 2 and len(hands[1]) >= 21:
            if self._is_fist(hands[0]) and self._is_fist(hands[1]):
                if self._dual_fist_start_ts is None:
                    self._dual_fist_start_ts = now
                elif (now - self._dual_fist_start_ts) >= 0.40:
                    self.state = GestureStateEnum.KILL_SWITCH
                    self._safe_release_inputs()
                    event_bus.publish(
                        "security/kill_switch",
                        {"reason": "dual_fist_gesture"},
                        priority=EventPriority.EMERGENCY,
                        source="gesture_fsm",
                    )
                    return GestureFrameOutput(self.state, (0.0, 0.0), None, 0.0, "kill_switch", modal_action="kill_switch")
            else:
                self._dual_fist_start_ts = None

        pts, ptr_conf, left_pts = self._split_hands(hands, handedness, confidences)
        wrist = pts[0]
        thumb_tip = pts[4]
        index_mcp = pts[5]
        index_tip = pts[8]
        middle_mcp = pts[9]
        middle_tip = pts[12]

        # Scale-invariant palm scale + Knuckle Cursor Anchor (L5 + L9) / 2
        palm_scale = max(1e-4, self._dist3(wrist, middle_mcp))
        anchor_x = 0.5 * (index_mcp[0] + middle_mcp[0])
        anchor_y = 0.5 * (index_mcp[1] + middle_mcp[1])
        anchor_z = 0.5 * (index_mcp[2] + middle_mcp[2])

        # 6-DoF Pose, depth, 5-finger curls & adaptive tilt calibration
        pose_6d = extract_pose_6dof(pts, is_right=True)
        self._last_pose_6dof = pose_6d

        # Active screen ROI mapping (0.15..0.85 normalized camera box -> full screen)
        norm_x = max(0.0, min(1.0, (anchor_x - 0.15) / 0.70))
        norm_y = max(0.0, min(1.0, (anchor_y - 0.15) / 0.70))
        raw_x = norm_x * self.screen_w
        raw_y = norm_y * self.screen_h

        smooth_xyz = self.filter_3d.filter((raw_x, raw_y, anchor_z * 1000.0), timestamp=now, confidence=ptr_conf)
        cur_xy = (float(smooth_xyz[0]), float(smooth_xyz[1]))
        raw_pinch_ratio = self._dist3(thumb_tip, index_tip) / palm_scale
        pinch_ratio = self.calibrator.compensate_pinch_ratio(raw_pinch_ratio, pose_6d)
        right_ratio = self._dist3(thumb_tip, middle_tip) / palm_scale

        dt_frame = max(0.004, now - self._last_frame_ts) if self._last_frame_ts > 0.0 else 0.016
        self._last_frame_ts = now

        # Virtual Trackpad Clutch: dorsal flip or side-edge slice freezes cursor safely to reposition hand
        if (
            left_pts is None
            and not self._pinch_active
            and pose_6d is not None
            and (pose_6d.is_back_clutch or pose_6d.is_edge_clutch)
        ):
            if self._clutch_locked_xy is None:
                self._clutch_locked_xy = self._last_cursor_xy if self._last_cursor_xy != (0.0, 0.0) else cur_xy
            locked = self._clutch_locked_xy
            self._prev_cursor_xy = locked
            self.state = GestureStateEnum.PALM_CLUTCH_PAUSE
            return self._emit_output(locked, None, pinch_ratio, "palm_clutch_pause", 0, "palm_clutch_pause", 0, (0.0, 0.0), clutch_active=True)
        self._clutch_locked_xy = None

        # Pre-pinch stabilization + closure velocity lock + slow-speed surgical damping
        if not self._pinch_active and self._prev_cursor_xy is not None:
            cur_xy, _pre_locked = self.ballistics.stabilize_point(
                cur_xy,
                self._prev_cursor_xy,
                pinch_ratio,
                now,
                self.pinch_enter_ratio,
                dt_frame,
            )
            if self.pinch_enter_ratio < pinch_ratio <= 0.45:
                step_d = math.hypot(cur_xy[0] - self._prev_cursor_xy[0], cur_xy[1] - self._prev_cursor_xy[1])
                if step_d < 14.0:
                    cur_xy = (
                        0.72 * self._prev_cursor_xy[0] + 0.28 * cur_xy[0],
                        0.72 * self._prev_cursor_xy[1] + 0.28 * cur_xy[1],
                    )

        dx_px = cur_xy[0] - self._prev_cursor_xy[0] if self._prev_cursor_xy is not None else 0.0
        dy_px = cur_xy[1] - self._prev_cursor_xy[1] if self._prev_cursor_xy is not None else 0.0
        self._last_speed_px_s = math.hypot(dx_px, dy_px) / dt_frame
        self._prev_cursor_xy = cur_xy
        self.cursor_trail.append(cur_xy)

        self._lookback_ring.append((now, cur_xy[0], cur_xy[1], pinch_ratio))

        event_name = ""
        modal_action = ""
        scroll_clicks = 0
        zoom_ticks = 0
        click_xy: Optional[Tuple[float, float]] = None

        if not self._pinch_active and pinch_ratio >= 0.55:
            self.calibrator.update_hover_baseline(raw_pinch_ratio, palm_scale, pose_6d)

        # --- Spatio-Temporal 32-Frame Trajectory Classifier (SERAPHIM-APEX v30.0) ---
        traj = self.trajectory.update(pts, left_pts, now)
        if traj.gesture_name != "PALM_HALO_FREEZE":
            if self._halo_locked_xy is not None:
                self._halo_locked_xy = None
                state_store.update_gesture(halo_frozen=False)
        else:
            if self._halo_locked_xy is None:
                self._halo_locked_xy = cur_xy
            cur_xy = self._halo_locked_xy
            halo_evt = "palm_halo_freeze"
            halo_modal = "palm_halo_freeze"
            halo_click: Optional[Tuple[float, float]] = None
            if not self._pinch_active and pinch_ratio <= self.pinch_enter_ratio:
                self._pinch_active = True
                self._pinch_start_ts = now
                halo_evt = "halo_pinch_down"
                halo_click = cur_xy
            elif self._pinch_active and pinch_ratio >= self.pinch_exit_ratio:
                self._pinch_active = False
                halo_evt = "left_click"
                halo_click = cur_xy
                if self.on_click_callback:
                    self.on_click_callback(int(cur_xy[0]), int(cur_xy[1]), "left")
            self.state = GestureStateEnum.PALM_HALO_FREEZE
            return self._emit_output(cur_xy, halo_click, pinch_ratio, halo_evt, 0, halo_modal, 0, (0.0, 0.0), halo_frozen=True)

        if traj.gesture_name == "BIMANUAL_CLAP_MERGE":
            self.state = GestureStateEnum.BIMANUAL_CLAP_MERGE
            self._push_blender_shm_cmd(4, delta_vec=(dx_px, dy_px, 0.0), screen_xy=(int(round(cur_xy[0])), int(round(cur_xy[1]))))
            return self._emit_output(cur_xy, None, pinch_ratio, traj.event_name, 0, "clap_merge", 0, (dx_px, dy_px))

        if traj.gesture_name == "BIMANUAL_L_FRAME":
            self.state = GestureStateEnum.BIMANUAL_L_FRAME
            return self._emit_output(cur_xy, None, pinch_ratio, traj.event_name, 0, "lframe_box", 0, (dx_px, dy_px), lframe_bbox=traj.bbox)

        if traj.gesture_name == "FLICK_DISMISS_UP_DOWN":
            self.state = GestureStateEnum.FLICK_DISMISS_UP_DOWN
            return self._emit_output(cur_xy, None, pinch_ratio, traj.event_name, 0, traj.event_name, 0, (dx_px, dy_px), direction=traj.direction)

        if traj.gesture_name == "THREE_FINGER_SWIPE":
            self.state = GestureStateEnum.THREE_FINGER_SWIPE
            return self._emit_output(cur_xy, None, pinch_ratio, traj.event_name, 0, traj.event_name, 0, (dx_px, dy_px), direction=traj.direction)

        if traj.gesture_name == "AIR_LASSO_CIRCLE":
            self.state = GestureStateEnum.AIR_LASSO_CIRCLE
            return self._emit_output(cur_xy, None, pinch_ratio, traj.event_name, 0, "circle_to_analyze", 0, (dx_px, dy_px), lasso_bbox=traj.bbox)

        if traj.gesture_name == "AIR_GLYPH_RUNE":
            self.state = GestureStateEnum.AIR_GLYPH_RUNE
            return self._emit_output(
                cur_xy,
                None,
                pinch_ratio,
                traj.event_name,
                0,
                f"glyph_{traj.direction}",
                0,
                (dx_px, dy_px),
                lasso_bbox=traj.bbox,
                direction=traj.direction,
                glyph_name=traj.glyph_name,
            )

        if traj.gesture_name == "BIMANUAL_SPREAD":
            self.state = GestureStateEnum.BIMANUAL_SPREAD
            return self._emit_output(cur_xy, None, pinch_ratio, traj.event_name, 0, "task_view_spread", 0, (dx_px, dy_px))

        if traj.gesture_name == "THUMB_COMMAND":
            self.state = GestureStateEnum.THUMB_COMMAND
            return self._emit_output(
                cur_xy,
                None,
                pinch_ratio,
                traj.event_name,
                0,
                f"thumb_{traj.direction}",
                0,
                (dx_px, dy_px),
                direction=traj.direction,
            )

        if traj.gesture_name == "AIR_DIAL_ROTARY" and abs(traj.dial_delta_deg) >= 3.5 and self.state != GestureStateEnum.DRAGGING:
            self._suppress_release_click = True
            self._dial_accum_deg += traj.dial_delta_deg
            self.state = GestureStateEnum.AIR_DIAL_ROTARY
            self._push_blender_shm_cmd(
                2,
                dial_deg=float(traj.dial_delta_deg),
                param_val=float(self._dial_accum_deg),
                screen_xy=(int(round(cur_xy[0])), int(round(cur_xy[1]))),
            )
            return self._emit_output(cur_xy, None, pinch_ratio, traj.event_name, 0, "air_dial", 0, (dx_px, dy_px), dial_delta_deg=traj.dial_delta_deg)

        # --- Bimanual 6-DoF Modifiers when 2nd/Left hand present ---
        if left_pts is not None and len(left_pts) >= 21:
            l_palm = max(1e-4, self._dist3(left_pts[0], left_pts[9]))
            l_pinch = self._dist3(left_pts[4], left_pts[8]) / l_palm

            # 1) Dual-Pinch Spread / Steering 6-DoF Roll -> 3D Zoom & CAD Roll
            if pinch_ratio <= self.pinch_exit_ratio and l_pinch <= self.pinch_exit_ratio:
                l_knuckle = (0.5 * (left_pts[5][0] + left_pts[9][0]), 0.5 * (left_pts[5][1] + left_pts[9][1]))
                spread = math.hypot(anchor_x - l_knuckle[0], anchor_y - l_knuckle[1])
                steer_deg = self.trajectory.update_bimanual_steering(
                    np.asarray(pts, dtype=np.float32),
                    np.asarray(left_pts, dtype=np.float32),
                )
                d_spread = 0.0
                if self._dual_spread_prev is not None:
                    d_spread = spread - self._dual_spread_prev
                    if abs(d_spread) >= 0.012:
                        zoom_ticks = max(-6, min(6, int(round(d_spread * 120.0))))
                        modal_action = "wheel_zoom"
                self._dual_spread_prev = spread
                if abs(steer_deg) >= 2.2 and (zoom_ticks == 0 or (abs(steer_deg) >= 4.0 and abs(steer_deg) > abs(d_spread) * 220.0)):
                    self.state = GestureStateEnum.BIMANUAL_STEERING_6DOF
                    zoom_ticks = 0
                    modal_action = "bimanual_steer_roll"
                    event_name = "bimanual_steer_roll"
                    self._push_blender_shm_cmd(
                        1,
                        axis_mask=0x04,
                        delta_vec=(0.0, 0.0, steer_deg * 0.017453),
                        dial_deg=float(steer_deg),
                        screen_xy=(int(round(cur_xy[0])), int(round(cur_xy[1]))),
                    )
                else:
                    self.state = GestureStateEnum.ZOOM_3D
                if self._active_left_mode:
                    modal_action = f"mmb_{self._active_left_mode}_end"
                    self._active_left_mode = ""
                return self._emit_output(
                    cur_xy,
                    click_xy,
                    pinch_ratio,
                    event_name,
                    scroll_clicks,
                    modal_action,
                    zoom_ticks,
                    (dx_px, dy_px),
                    roll_delta_deg=steer_deg,
                )
            self._dual_spread_prev = None
            self.trajectory.reset_bimanual_steering()

            # 2) Left Fist -> Edge-latched MMB Orbit
            if self._is_fist(left_pts):
                if self._active_left_mode == "pan":
                    modal_action = "shift_mmb_pan_end"
                elif self._active_left_mode != "orbit":
                    modal_action = "mmb_orbit_start"
                else:
                    modal_action = "mmb_orbit_drag"
                self._active_left_mode = "orbit"
                self.state = GestureStateEnum.ORBIT_3D
                return self._emit_output(cur_xy, click_xy, pinch_ratio, event_name, scroll_clicks, modal_action, 0, (dx_px, dy_px))

            # 3) Left Peace Sign -> Edge-latched Shift+MMB Pan
            if self._is_peace_sign(left_pts, l_palm):
                if self._active_left_mode == "orbit":
                    modal_action = "mmb_orbit_end"
                elif self._active_left_mode != "pan":
                    modal_action = "shift_mmb_pan_start"
                else:
                    modal_action = "shift_mmb_pan_drag"
                self._active_left_mode = "pan"
                self.state = GestureStateEnum.PAN_3D
                return self._emit_output(cur_xy, click_xy, pinch_ratio, event_name, scroll_clicks, modal_action, 0, (dx_px, dy_px))

        # Falling edge release if left modifier deactivated
        if self._active_left_mode:
            modal_action = "mmb_orbit_end" if self._active_left_mode == "orbit" else "shift_mmb_pan_end"
            self._active_left_mode = ""
        self._dual_spread_prev = None
        self.trajectory.reset_bimanual_steering()

        # --- Right-hand 3-Finger Sculpt Modal (edge-latched) ---
        if self._is_three_finger_sculpt(pts, palm_scale):
            if not self._sculpt_active:
                self._sculpt_active = True
                modal_action = "sculpt_modal_start"
            else:
                modal_action = "sculpt_modal_drag"
            self.state = GestureStateEnum.SCULPT_MODAL_ACTIVE
            self._push_blender_shm_cmd(
                1,
                axis_mask=0x07,
                delta_vec=(dx_px * 0.01, dy_px * 0.01, 0.0),
                screen_xy=(int(round(cur_xy[0])), int(round(cur_xy[1]))),
                param_val=float(palm_scale),
            )
            return self._emit_output(cur_xy, None, pinch_ratio, "", 0, modal_action, 0, (dx_px, dy_px))
        if self._sculpt_active:
            self._sculpt_active = False
            modal_action = "sculpt_modal_end"

        # --- Stark Holographic Radial Command Wheel (Index + Pinky Summon) ---
        r_np = np.asarray(pts, dtype=np.float32)
        if TrajectoryClassifier.is_stark_radial_pose(r_np, palm_scale):
            if not self._radial_active:
                self._radial_active = True
                self._radial_center_xy = cur_xy
                self._radial_sector = -1
                event_name = "radial_open"
            cx0, cy0 = self._radial_center_xy or cur_xy
            ox = cur_xy[0] - cx0
            oy = cur_xy[1] - cy0
            if math.hypot(ox, oy) >= 34.0:
                deg = (math.degrees(math.atan2(oy, ox)) + 90.0 + 22.5) % 360.0
                self._radial_sector = int(deg // 45.0) % 8
            else:
                self._radial_sector = -1
            self.state = GestureStateEnum.STARK_RADIAL_MENU
            return self._emit_output(
                (cx0, cy0),
                None,
                pinch_ratio,
                event_name,
                0,
                f"radial_sector:{self._radial_sector}",
                0,
                (dx_px, dy_px),
                radial_sector=self._radial_sector,
                radial_center_xy=(cx0, cy0),
            )
        elif self._radial_active:
            sel_sector = self._radial_sector
            sel_center = self._radial_center_xy
            self._radial_active = False
            self._radial_sector = -1
            self._radial_center_xy = None
            if sel_sector >= 0:
                self.state = GestureStateEnum.HOVER
                return self._emit_output(
                    cur_xy,
                    None,
                    pinch_ratio,
                    "radial_execute",
                    0,
                    f"radial_exec:{sel_sector}",
                    0,
                    (dx_px, dy_px),
                    radial_sector=sel_sector,
                    radial_center_xy=sel_center,
                )

        # --- Single-Hand Window Grab & Throw Snap (Right Fist without left modifier & unpinched) ---
        if (
            left_pts is None
            and not self._pinch_active
            and pinch_ratio > self.pinch_enter_ratio
            and not TrajectoryClassifier.detect_thumb_command(r_np, palm_scale)
            and self._is_fist(pts)
        ):
            self._two_finger_prev_xy = None
            self.state = GestureStateEnum.WINDOW_GRAB
            mvx = float(self.trajectory._last_metrics["wrist_vx"])
            mvy = float(self.trajectory._last_metrics["wrist_vy"])
            snap_dir = ""
            if (now - self._last_window_snap_ts) >= 0.45:
                if abs(mvx) >= 1.15 and abs(mvx) >= abs(mvy) * 1.15:
                    snap_dir = "right" if mvx > 0 else "left"
                elif abs(mvy) >= 1.15 and abs(mvy) > abs(mvx) * 1.15:
                    snap_dir = "up" if mvy < 0 else "down"
                if snap_dir:
                    self._last_window_snap_ts = now
                    modal_action = f"window_snap_{snap_dir}"
                    event_name = modal_action
            if not modal_action:
                modal_action = "window_grab_hold"
            return self._emit_output(
                cur_xy, None, pinch_ratio, event_name, 0, modal_action, 0, (dx_px, dy_px), direction=snap_dir
            )

        # --- Single-Hand Schmitt Trigger Click / Drag / Scroll ---
        if not self._pinch_active:
            if pinch_ratio <= self.pinch_enter_ratio:
                self._two_finger_prev_xy = None
                self._pinch_active = True
                self._pinch_start_ts = now
                self._pinch_freeze_until = now + self.pinch_freeze_sec
                self._locked_click_xy = self._select_lookback_coordinate(now, cur_xy)
                self.state = GestureStateEnum.PINCH_CLICK
                click_xy = self._locked_click_xy
                cur_xy = self._locked_click_xy
            elif right_ratio <= self.pinch_enter_ratio and (now - self._last_right_pinch_ts) >= 0.45:
                self._two_finger_prev_xy = None
                self._last_right_pinch_ts = now
                self.state = GestureStateEnum.RIGHT_CLICK
                click_xy = self._select_lookback_coordinate(now, cur_xy)
                event_name = "right_click"
                if self.on_click_callback:
                    self.on_click_callback(int(click_xy[0]), int(click_xy[1]), "right")
            elif (
                left_pts is None
                and right_ratio > self.pinch_exit_ratio
                and self._dist3(wrist, index_tip) / palm_scale >= 1.25
                and self._dist3(wrist, middle_tip) / palm_scale >= 1.25
                and self._dist3(thumb_tip, pts[16]) / palm_scale <= 0.28
                and (now - self._last_ring_pinch_ts) >= 0.65
            ):
                self._two_finger_prev_xy = None
                self._last_ring_pinch_ts = now
                self.state = GestureStateEnum.RING_PINCH_ACTION
                event_name = "ring_pinch_action"
                modal_action = "ring_chord_copy_or_extrude"
            elif (
                left_pts is None
                and right_ratio > self.pinch_exit_ratio
                and self._dist3(wrist, index_tip) / palm_scale >= 1.25
                and self._dist3(wrist, middle_tip) / palm_scale >= 1.25
                and self._dist3(thumb_tip, pts[20]) / palm_scale <= 0.28
                and (now - self._last_pinky_pinch_ts) >= 0.85
            ):
                self._two_finger_prev_xy = None
                self._last_pinky_pinch_ts = now
                self.state = GestureStateEnum.PINKY_PINCH_VOICE
                event_name = "pinky_pinch_voice"
                modal_action = "voice_ptt_summon"
            elif pinch_ratio > self.pinch_exit_ratio and right_ratio > self.pinch_exit_ratio and self._is_two_finger_scroll_posture(pts, palm_scale):
                self.state = GestureStateEnum.SCROLLING
                mid_xy = (0.5 * (index_tip[0] + middle_tip[0]), 0.5 * (index_tip[1] + middle_tip[1]))
                if self._two_finger_prev_xy is not None:
                    dx = mid_xy[0] - self._two_finger_prev_xy[0]
                    dy = mid_xy[1] - self._two_finger_prev_xy[1]
                    if abs(dx) >= 0.085 and abs(dx) > abs(dy) * 1.4 and (now - self._last_tab_swipe_ts) >= 0.65:
                        self._last_tab_swipe_ts = now
                        event_name = "tab_next" if dx > 0 else "tab_prev"
                    elif abs(dy) >= 0.012:
                        self._scroll_accum += -dy * 90.0
                        if abs(dy) >= 0.025 or abs(self._scroll_accum) >= 1.0:
                            raw_clicks = int(-dy * 90) if abs(dy) >= 0.025 else int(self._scroll_accum)
                            if raw_clicks != 0:
                                scroll_clicks = max(-8, min(8, raw_clicks))
                                self._scroll_accum = 0.0 if abs(dy) >= 0.025 else (self._scroll_accum - raw_clicks)
                                event_name = "scroll_up" if scroll_clicks > 0 else "scroll_down"
                self._two_finger_prev_xy = mid_xy
            else:
                self._two_finger_prev_xy = None
                self._scroll_accum = 0.0
                self.state = GestureStateEnum.HOVER
        else:
            self._two_finger_prev_xy = None
            self._scroll_accum = 0.0
            if pinch_ratio >= self.pinch_exit_ratio:
                held = now - self._pinch_start_ts
                click_xy = self._locked_click_xy or cur_xy
                if self._suppress_release_click:
                    self._suppress_release_click = False
                    event_name = "dial_end"
                elif held < self.drag_hold_sec:
                    event_name = "left_click"
                    if (
                        (now - self._last_left_click_ts) <= 0.38
                        and math.hypot(click_xy[0] - self._last_left_click_xy[0], click_xy[1] - self._last_left_click_xy[1]) <= 28.0
                    ):
                        modal_action = "double_click"
                    self._last_left_click_ts = now
                    self._last_left_click_xy = click_xy
                    if self.on_click_callback:
                        self.on_click_callback(int(click_xy[0]), int(click_xy[1]), "left")
                else:
                    event_name = "drag_end"
                self._pinch_active = False
                self._locked_click_xy = None
                self.state = GestureStateEnum.HOVER
            else:
                held = now - self._pinch_start_ts
                if held >= self.drag_hold_sec:
                    if self.state != GestureStateEnum.DRAGGING:
                        event_name = "drag_start"
                    self.state = GestureStateEnum.DRAGGING
                else:
                    # 85ms pinch-down cursor freeze prevents closure drift
                    if now <= self._pinch_freeze_until or held < self.drag_hold_sec:
                        cur_xy = self._locked_click_xy or cur_xy
                    self.state = GestureStateEnum.PINCH_CLICK

        return self._emit_output(cur_xy, click_xy, pinch_ratio, event_name, scroll_clicks, modal_action, zoom_ticks, (dx_px, dy_px))

    def predict_interpolated_cursor(self, dt_ahead: float) -> Optional[GestureFrameOutput]:
        """Sub-frame 120 Hz Taylor dead-reckoning cursor interpolation between 30/60 FPS camera captures."""
        if dt_ahead <= 0.004 or dt_ahead > 0.042:
            return None
        if self.state not in (
            GestureStateEnum.HOVER,
            GestureStateEnum.DRAGGING,
            GestureStateEnum.ORBIT_3D,
            GestureStateEnum.PAN_3D,
        ):
            return None
        if not (25.0 <= self._last_speed_px_s <= 2600.0):
            return None
        pred = self.filter_3d.predict(dt_ahead, decay_hz=55.0)
        if pred is None:
            return None
        cx = max(0.0, min(float(self.screen_w), float(pred[0])))
        cy = max(0.0, min(float(self.screen_h), float(pred[1])))
        if math.hypot(cx - self._last_cursor_xy[0], cy - self._last_cursor_xy[1]) < 0.8:
            return None
        return GestureFrameOutput(
            state=self.state,
            cursor_xy=(cx, cy),
            click_xy=None,
            pinch_ratio=1.0,
            speed_px_s=round(self._last_speed_px_s, 1),
        )

    @staticmethod
    def _push_blender_shm_cmd(
        op_code: int,
        *,
        axis_mask: int = 0,
        delta_vec: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        dial_deg: float = 0.0,
        screen_xy: Tuple[int, int] = (0, 0),
        param_val: float = 0.0,
    ) -> None:
        try:
            from agent.blender_visual_critic import blender_command_bridge

            blender_command_bridge.send_command(
                op_code,
                axis_mask=axis_mask,
                delta_vec=delta_vec,
                dial_deg=dial_deg,
                screen_xy=screen_xy,
                param_val=param_val,
            )
        except Exception:
            pass

    def _emit_output(
        self,
        cur_xy: Tuple[float, float],
        click_xy: Optional[Tuple[float, float]],
        pinch_ratio: float,
        event_name: str,
        scroll_clicks: int,
        modal_action: str,
        zoom_ticks: int,
        delta_xy: Tuple[float, float],
        dial_delta_deg: float = 0.0,
        lasso_bbox: Optional[Tuple[int, int, int, int]] = None,
        lframe_bbox: Optional[Tuple[int, int, int, int]] = None,
        direction: str = "",
        halo_frozen: bool = False,
        radial_sector: int = -1,
        radial_center_xy: Optional[Tuple[float, float]] = None,
        roll_delta_deg: float = 0.0,
        glyph_name: str = "",
        clutch_active: bool = False,
    ) -> GestureFrameOutput:
        self._last_cursor_xy = cur_xy
        p6 = self._last_pose_6dof
        depth_cm = p6.depth_cm if p6 is not None else 0.0
        pitch_deg = p6.pitch_deg if p6 is not None else 0.0
        yaw_deg = p6.yaw_deg if p6 is not None else 0.0
        roll_deg = p6.roll_deg if p6 is not None else 0.0
        state_store.update_gesture(
            enabled=True,
            hand_detected=True,
            active_gesture=self.state.value,
            cursor_x=round(cur_xy[0], 1),
            cursor_y=round(cur_xy[1], 1),
            pinch_ratio=round(pinch_ratio, 3),
            dial_deg=round(self._dial_accum_deg, 1),
            lframe_bbox=lframe_bbox,
            halo_frozen=bool(halo_frozen),
            radial_sector=int(radial_sector),
            depth_cm=depth_cm,
            clutch_active=bool(clutch_active),
            last_glyph=glyph_name or state_store.snapshot().gesture.last_glyph,
        )
        return GestureFrameOutput(
            state=self.state,
            cursor_xy=cur_xy,
            click_xy=click_xy,
            pinch_ratio=round(pinch_ratio, 4),
            event=event_name,
            scroll_clicks=scroll_clicks,
            modal_action=modal_action,
            zoom_ticks=zoom_ticks,
            delta_xy=delta_xy,
            dial_delta_deg=round(float(dial_delta_deg), 2),
            lasso_bbox=lasso_bbox,
            lframe_bbox=lframe_bbox,
            direction=direction,
            radial_sector=int(radial_sector),
            radial_center_xy=radial_center_xy,
            speed_px_s=round(self._last_speed_px_s, 1),
            roll_delta_deg=round(float(roll_delta_deg), 2),
            depth_cm=depth_cm,
            palm_pitch_deg=pitch_deg,
            palm_yaw_deg=yaw_deg,
            palm_roll_deg=roll_deg,
            glyph_name=glyph_name,
            clutch_active=bool(clutch_active),
        )
