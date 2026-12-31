"""
Project Ultron HYPER-GESTURE APEX v38.0 Comprehensive Verification Suite:
Validates 6-DoF spatial kinematics, rolling adaptive calibration, pre-pinch closure lock,
trackpad clutch freeze, unistroke Air-Glyph runes ('CHECKMARK', 'ZIGZAG_Z', 'CARET_UP'),
one-handed Ring & Pinky neural-chords, bimanual steering roll, app-context action routing,
multimodal region OCR grounding, NumPy skeleton draw bugfix, and 60 FPS offscreen HUD paint.
"""

from __future__ import annotations

import math
import os
import sys
import time
from pathlib import Path
from typing import List, Tuple
from unittest.mock import patch

import numpy as np

os.environ.setdefault("QT_OPENGL", "software")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PySide6.QtCore import QRectF
from PySide6.QtGui import QImage, QPainter
from PySide6.QtWidgets import QApplication

from core.event_bus import event_bus
from core.state_store import state_store


def _make_pose_hand(
    wrist=(0.50, 0.72, 0.0),
    palm_scale=0.14,
    *,
    thumb_ext=True,
    index_ext=True,
    middle_ext=True,
    ring_ext=True,
    pinky_ext=True,
    index_tip_xy=None,
    thumb_tip_xy=None,
    ring_tip_xy=None,
    pinky_tip_xy=None,
    dorsal_flip=False,
) -> List[Tuple[float, float, float]]:
    pts = [(float(wrist[0]), float(wrist[1]), float(wrist[2])) for _ in range(21)]
    wx, wy, wz = float(wrist[0]), float(wrist[1]), float(wrist[2])
    pts[2] = (wx - 0.04, wy - 0.04, wz - 0.01)
    if dorsal_flip:
        # Dorsal flip of mirrored right hand: L5 moves right of L17 -> palm normal z < -0.62
        pts[5] = (wx + 0.05, wy - palm_scale, wz + 0.025)
        pts[17] = (wx - 0.05, wy - palm_scale, wz - 0.01)
    else:
        pts[5] = (wx - 0.04, wy - palm_scale, wz - 0.01)
        pts[17] = (wx + 0.05, wy - palm_scale, wz + 0.01)
    pts[9] = (wx, wy - palm_scale, wz)
    pts[13] = (wx + 0.03, wy - palm_scale, wz)

    def _set_finger(mcp_i: int, pip_i: int, tip_i: int, ext: bool, dx_bias: float = 0.0) -> None:
        mx, my, mz = pts[mcp_i]
        if ext:
            pts[pip_i] = (mx + dx_bias * 0.5, my - palm_scale * 0.55, mz)
            pts[tip_i] = (mx + dx_bias, my - palm_scale * 1.25, mz)
        else:
            pts[pip_i] = (mx, my + 0.02, mz)
            pts[tip_i] = (wx + dx_bias * 0.2, wy - palm_scale * 0.32, mz)

    _set_finger(2, 3, 4, thumb_ext, dx_bias=-palm_scale * 0.9 if thumb_ext else 0.0)
    _set_finger(5, 6, 8, index_ext)
    _set_finger(9, 10, 12, middle_ext)
    _set_finger(13, 14, 16, ring_ext)
    _set_finger(17, 18, 20, pinky_ext)

    if thumb_tip_xy is not None:
        pts[4] = (float(thumb_tip_xy[0]), float(thumb_tip_xy[1]), wz)
    if index_tip_xy is not None:
        pts[8] = (float(index_tip_xy[0]), float(index_tip_xy[1]), wz)
    if ring_tip_xy is not None:
        pts[16] = (float(ring_tip_xy[0]), float(ring_tip_xy[1]), wz)
    if pinky_tip_xy is not None:
        pts[20] = (float(pinky_tip_xy[0]), float(pinky_tip_xy[1]), wz)
    return pts


def test_holo_overlay_accepts_numpy_array_landmarks_without_value_error() -> None:
    from vision_gesture.ultron_holo_overlay import draw_stark_hand_skeleton

    app = QApplication.instance() or QApplication([])
    assert app is not None
    arr = np.asarray(_make_pose_hand(), dtype=np.float32)
    img = QImage(320, 180, QImage.Format.Format_ARGB32_Premultiplied)
    img.fill(0)
    p = QPainter(img)
    draw_stark_hand_skeleton(p, arr, QRectF(0, 0, 320, 180))
    p.end()
    px = np.frombuffer(img.constBits(), dtype=np.uint8).reshape((180, 320, 4))
    assert int(px[:, :, 3].max()) > 0


def test_spatial_kinematics_6dof_depth_curls_and_calibration() -> None:
    from vision_gesture.spatial_kinematics import AdaptiveHandCalibrator, extract_pose_6dof

    open_hand = _make_pose_hand(palm_scale=0.14)
    p_open = extract_pose_6dof(open_hand, is_right=True)
    assert p_open is not None
    assert 20.0 <= p_open.depth_cm <= 80.0
    assert p_open.finger_curls[1] < 0.25  # index extended
    assert p_open.is_back_clutch is False

    cal = AdaptiveHandCalibrator()
    for _ in range(10):
        cal.update_hover_baseline(0.95, 0.14, p_open)
    assert cal.calibrated_frames == 10
    assert cal.compensate_pinch_ratio(0.24, p_open) >= 0.24


def test_palm_clutch_pause_freezes_cursor_on_dorsal_flip_and_resumes_cleanly() -> None:
    from vision_gesture.gesture_fsm import GestureStateEnum, SpatialGestureFSM

    fsm = SpatialGestureFSM(screen_w=1920, screen_h=1080)
    o1 = fsm.update([_make_pose_hand(wrist=(0.50, 0.72, 0.0))], timestamp=10.0)
    assert o1.state == GestureStateEnum.HOVER
    saved_xy = o1.cursor_xy

    # Flip right hand backward while moving across desk -> clutch freezes pointer in place
    flipped = _make_pose_hand(wrist=(0.68, 0.60, 0.0), dorsal_flip=True)
    o_clutch = fsm.update([flipped], timestamp=10.02)
    assert o_clutch.state == GestureStateEnum.PALM_CLUTCH_PAUSE
    assert o_clutch.clutch_active is True
    assert o_clutch.cursor_xy == saved_xy


def test_ballistic_pre_pinch_closure_lock_prevents_slip() -> None:
    from vision_gesture.spatial_kinematics import BallisticCurveMapper

    bm = BallisticCurveMapper()
    _, locked0 = bm.stabilize_point((900.0, 500.0), None, 0.75, 1.000, 0.28, 0.016)
    assert locked0 is False
    # Fast closing velocity (-18.75 / s) while closing below 0.44 triggers pre-pinch lock
    pt, pre_locked = bm.stabilize_point((912.0, 510.0), (900.0, 500.0), 0.36, 1.020, 0.28, 0.020)
    assert pre_locked is True
    assert pt == (900.0, 500.0)


def test_air_glyph_runes_checkmark_zigzag_caret_and_cpu_speed() -> None:
    from vision_gesture.gesture_fsm import GestureStateEnum, SpatialGestureFSM

    def _run_stroke(points_xy: List[Tuple[float, float]], base_t: float) -> List[object]:
        fsm = SpatialGestureFSM(screen_w=1920, screen_h=1080)
        outs = []
        for idx, pt in enumerate(points_xy):
            hand = _make_pose_hand(
                wrist=(0.50, 0.82, 0.0),
                thumb_ext=True,
                index_ext=True,
                middle_ext=False,
                ring_ext=False,
                pinky_ext=False,
                thumb_tip_xy=(0.35, 0.78),
                index_tip_xy=pt,
            )
            outs.append(fsm.update([hand], timestamp=base_t + idx * 0.02))
        return outs

    # 1. Checkmark rune ('confirm')
    check_pts = [
        (0.40, 0.42), (0.42, 0.45), (0.44, 0.48), (0.46, 0.52),
        (0.49, 0.48), (0.52, 0.44), (0.56, 0.39), (0.60, 0.34), (0.64, 0.30),
    ]
    outs_c = _run_stroke(check_pts, 20.0)
    assert any(o.state == GestureStateEnum.AIR_GLYPH_RUNE and o.glyph_name == "CHECKMARK" and o.direction == "confirm" for o in outs_c)

    # 2. ZIGZAG_Z rune ('undo')
    z_pts = [
        (0.36, 0.34), (0.44, 0.34), (0.52, 0.34), (0.58, 0.34),
        (0.51, 0.40), (0.44, 0.46), (0.37, 0.52),
        (0.45, 0.52), (0.53, 0.52), (0.61, 0.52),
    ]
    outs_z = _run_stroke(z_pts, 30.0)
    assert any(o.state == GestureStateEnum.AIR_GLYPH_RUNE and o.glyph_name == "ZIGZAG_Z" and o.direction == "undo" for o in outs_z)

    # 3. CARET_UP rune ('maximize')
    caret_pts = [
        (0.36, 0.52), (0.40, 0.47), (0.44, 0.41), (0.48, 0.35),
        (0.52, 0.40), (0.56, 0.46), (0.60, 0.51), (0.63, 0.52),
    ]
    outs_u = _run_stroke(caret_pts, 40.0)
    assert any(o.state == GestureStateEnum.AIR_GLYPH_RUNE and o.glyph_name == "CARET_UP" and o.direction == "maximize" for o in outs_u)


def test_ring_pinch_pinky_pinch_chords_and_bimanual_steering_6dof() -> None:
    from vision_gesture.gesture_fsm import GestureStateEnum, SpatialGestureFSM

    fsm = SpatialGestureFSM()
    # Ring-thumb pinch with index & middle straight -> RING_PINCH_ACTION
    ring_hand = _make_pose_hand(
        wrist=(0.50, 0.72, 0.0),
        thumb_tip_xy=(0.52, 0.56),
        ring_tip_xy=(0.53, 0.57),
    )
    o_ring = fsm.update([ring_hand], timestamp=50.0)
    assert o_ring.state == GestureStateEnum.RING_PINCH_ACTION

    # Pinky-thumb pinch with index & middle straight -> PINKY_PINCH_VOICE
    pinky_hand = _make_pose_hand(
        wrist=(0.50, 0.72, 0.0),
        thumb_tip_xy=(0.54, 0.56),
        pinky_tip_xy=(0.55, 0.57),
    )
    o_pinky = fsm.update([pinky_hand], timestamp=51.0)
    assert o_pinky.state == GestureStateEnum.PINKY_PINCH_VOICE

    # Bimanual dual-pinch wheel rotation -> BIMANUAL_STEERING_6DOF
    l_pinch = _make_pose_hand(wrist=(0.35, 0.65, 0.0), thumb_tip_xy=(0.31, 0.49), index_tip_xy=(0.32, 0.49))
    r_pinch = _make_pose_hand(wrist=(0.65, 0.65, 0.0), thumb_tip_xy=(0.61, 0.49), index_tip_xy=(0.62, 0.49))
    fsm.update([r_pinch, l_pinch], timestamp=52.0, handedness=[1, 0])

    # Rotate right hand up & left hand down at fixed separation (steering roll > 10 deg)
    l_rot = _make_pose_hand(wrist=(0.35, 0.72, 0.0), thumb_tip_xy=(0.31, 0.56), index_tip_xy=(0.32, 0.56))
    r_rot = _make_pose_hand(wrist=(0.65, 0.58, 0.0), thumb_tip_xy=(0.61, 0.42), index_tip_xy=(0.62, 0.42))
    o_steer = fsm.update([r_rot, l_rot], timestamp=52.04, handedness=[1, 0])
    assert o_steer.state == GestureStateEnum.BIMANUAL_STEERING_6DOF
    assert abs(o_steer.roll_delta_deg) >= 8.0


def test_context_action_resolver_and_controller_routing() -> None:
    from vision_gesture.context_actions import ContextActionResolver
    from vision_gesture.gesture_controller import GestureControllerManager
    from vision_gesture.gesture_fsm import GestureFrameOutput, GestureStateEnum

    assert ContextActionResolver.classify_exe("Code.exe") == "ide"
    assert ContextActionResolver.classify_exe("Spotify.exe") == "media"
    assert ContextActionResolver.classify_exe("blender.exe") == "blender"
    assert ContextActionResolver.classify_exe("chrome.exe") == "browser"

    mgr = GestureControllerManager(inject_os_input=True)
    voice_events = []
    event_bus.subscribe("gesture/stark_voice_trigger", lambda ev: voice_events.append(ev.payload))

    with patch("automation.win32_input.win32_input.check_user_mouse_override", return_value=False), \
         patch("automation.win32_input.win32_input.send_hotkey") as m_hk, \
         patch("automation.win32_input.win32_input.press_key") as m_pk:
        # Media context + auto dial adjusts volume automatically
        with patch("automation.win32_input.win32_input.get_foreground_info", return_value={"exe": "spotify.exe"}):
            mgr.set_dial_mode("auto")
            mgr.handle_frame_output(GestureFrameOutput(GestureStateEnum.AIR_DIAL_ROTARY, (500, 500), None, 0.2, "air_dial_rotary", dial_delta_deg=14.0))
            m_pk.assert_any_call("volume_up")

        # IDE context: Ring pinch copies (Ctrl+C), ZIGZAG_Z undoes (Ctrl+Z)
        with patch("automation.win32_input.win32_input.get_foreground_info", return_value={"exe": "code.exe"}):
            mgr.handle_frame_output(GestureFrameOutput(GestureStateEnum.RING_PINCH_ACTION, (500, 500), None, 0.9, "ring_pinch_action"))
            m_hk.assert_any_call(["ctrl", "c"])
            mgr.handle_frame_output(GestureFrameOutput(GestureStateEnum.AIR_GLYPH_RUNE, (500, 500), None, 0.9, "glyph_undo", direction="undo", glyph_name="ZIGZAG_Z"))
            m_hk.assert_any_call(["ctrl", "z"])

        # Pinky pinch summons Ultron voice trigger
        with patch("automation.win32_input.win32_input.get_foreground_info", return_value={"exe": "explorer.exe"}):
            mgr.handle_frame_output(GestureFrameOutput(GestureStateEnum.PINKY_PINCH_VOICE, (320, 240), None, 0.9, "pinky_pinch_voice"))

    time.sleep(0.05)
    assert any(ev.get("source") == "pinky_pinch_ptt" for ev in voice_events)


def test_multimodal_lasso_ocr_grounding_and_hud_60fps_budget() -> None:
    from agent.omni_orchestrator import OmniOrchestrator
    from vision_gesture.jarvis_gesture_hud import UltronGestureHUD
    from vision_gesture.ultron_holo_overlay import UltronHoloProjectionOverlay

    app = QApplication.instance() or QApplication([])
    assert app is not None

    orch = OmniOrchestrator()
    state_store.update_brain(staged_proactive_action=None)
    fake_reg = {"bbox": (10, 20, 300, 200), "ocr_text": "TypeError: invalid matrix", "uia_element": {"name": "Terminal"}}
    with patch("vision_gesture.deictic_resolver.deictic_resolver.resolve_region_bbox", return_value=fake_reg):
        orch._on_circle_to_analyze({"bbox": (10, 20, 300, 200)})
    snap_b = state_store.snapshot().brain
    assert snap_b.swarm_blackboard.get("circle_lasso_ocr") == "TypeError: invalid matrix"
    assert "TypeError" in (state_store.snapshot().desktop.under_cursor_element or "")
    assert isinstance(snap_b.staged_proactive_action, dict)
    assert snap_b.staged_proactive_action.get("source") == "gesture_region_ocr"
    state_store.update_brain(staged_proactive_action=None)

    ov = UltronHoloProjectionOverlay()
    hud = UltronGestureHUD()
    try:
        ov.resize(1280, 720)
        ov.update_telemetry({
            "active_gesture": "BIMANUAL_STEERING_6DOF",
            "cursor_xy": (640.0, 360.0),
            "depth_cm": 44.0,
            "app_context": "blender",
            "clutch_active": False,
            "fps": 60.0,
        })
        assert ov.render_benchmark(iterations=10) < 16.0
        hud._telem_strip.set_telemetry({"active_gesture": "AIR_GLYPH_RUNE", "depth_cm": 42.0, "app_context": "ide", "pinch_ratio": 0.5, "speed_px_s": 120.0})
        hud.lbl_preview.set_telemetry({"active_gesture": "PALM_CLUTCH_PAUSE", "clutch_active": True, "fps": 60.0}, 15.0)
        hud.grab()
    finally:
        ov.close()
        hud.close()


def test_bugfixes_drag_not_hijacked_by_dial_and_halo_sniper_click() -> None:
    from vision_gesture.gesture_fsm import GestureStateEnum, SpatialGestureFSM

    clicks = []
    fsm = SpatialGestureFSM(screen_w=1920, screen_h=1080, on_click_callback=lambda x, y, b: clicks.append((x, y, b)))

    # 1. Start pinch & hold >= 0.28s to enter DRAGGING
    p_start = _make_pose_hand(wrist=(0.50, 0.72, 0.0), thumb_tip_xy=(0.50, 0.50), index_tip_xy=(0.52, 0.50), middle_ext=False, ring_ext=False, pinky_ext=False)
    fsm.update([p_start], timestamp=100.0)
    fsm.update([p_start], timestamp=100.32)
    assert fsm.state == GestureStateEnum.DRAGGING

    # Rotating wrist 15 deg during active DRAGGING must NOT drop the drag into AIR_DIAL_ROTARY
    ang = math.radians(15.0)
    p_rot = _make_pose_hand(
        wrist=(0.52, 0.72, 0.0),
        thumb_tip_xy=(0.50, 0.50),
        index_tip_xy=(0.50 + 0.02 * math.cos(ang), 0.50 + 0.02 * math.sin(ang)),
        middle_ext=False,
        ring_ext=False,
        pinky_ext=False,
    )
    o_drag = fsm.update([p_rot], timestamp=100.35)
    assert o_drag.state == GestureStateEnum.DRAGGING

    # 2. Release drag, then engage PALM_HALO_FREEZE + sniper pinch-click at exact locked coord
    p_open = _make_pose_hand(wrist=(0.52, 0.72, 0.0))
    fsm.update([p_open], timestamp=100.40)

    # Left open palm facing camera (cross z < -0.4) -> dorsal_flip=True puts L5 right of L17 -> negative z
    left_palm = _make_pose_hand(wrist=(0.25, 0.65, 0.0), dorsal_flip=True)
    r_aim = _make_pose_hand(wrist=(0.55, 0.68, 0.0), thumb_tip_xy=(0.45, 0.52), index_tip_xy=(0.56, 0.52))
    o_lock = fsm.update([r_aim, left_palm], timestamp=100.50, handedness=[1, 0])
    assert o_lock.state == GestureStateEnum.PALM_HALO_FREEZE
    locked_xy = o_lock.cursor_xy

    # Pinch & release while moving right hand slightly -> click fires at EXACT locked_xy!
    r_p1 = _make_pose_hand(wrist=(0.62, 0.62, 0.0), thumb_tip_xy=(0.50, 0.50), index_tip_xy=(0.51, 0.50))
    fsm.update([r_p1, left_palm], timestamp=100.54, handedness=[1, 0])
    r_p2 = _make_pose_hand(wrist=(0.64, 0.60, 0.0), thumb_tip_xy=(0.45, 0.52), index_tip_xy=(0.56, 0.52))
    o_clk = fsm.update([r_p2, left_palm], timestamp=100.58, handedness=[1, 0])
    assert o_clk.state == GestureStateEnum.PALM_HALO_FREEZE
    assert o_clk.event == "left_click"
    assert o_clk.cursor_xy == locked_xy
    assert clicks[-1] == (int(locked_xy[0]), int(locked_xy[1]), "left")


def test_bugfixes_slow_pointing_no_rune_and_hover_drawer_persistence() -> None:
    from PySide6.QtCore import QEvent
    from vision_gesture.gesture_fsm import GestureStateEnum, SpatialGestureFSM
    from vision_gesture.jarvis_gesture_hud import UltronGestureHUD

    # 1. Slow casual single-finger pointing across screen (> 1.4s duration for 0.30 len -> speed < 0.55/s)
    fsm = SpatialGestureFSM()
    slow_pts = [
        (0.40, 0.44), (0.42, 0.46), (0.44, 0.49), (0.46, 0.52),
        (0.49, 0.48), (0.52, 0.44), (0.55, 0.40), (0.58, 0.36), (0.61, 0.33),
    ]
    outs = []
    for i, pt in enumerate(slow_pts):
        h = _make_pose_hand(
            wrist=(0.50, 0.82, 0.0),
            thumb_ext=True,
            index_ext=True,
            middle_ext=False,
            ring_ext=False,
            pinky_ext=False,
            thumb_tip_xy=(0.35, 0.78),
            index_tip_xy=pt,
        )
        outs.append(fsm.update([h], timestamp=200.0 + i * 0.075))
    assert not any(o.state == GestureStateEnum.AIR_GLYPH_RUNE for o in outs)

    # 2. Hover drawer opens on Enter(btn_drawer) and respects _menu_active during menu popup
    app = QApplication.instance() or QApplication([])
    assert app is not None
    hud = UltronGestureHUD()
    try:
        hud.show()
        app.processEvents()
        assert hud._drawer_open is False
        hud.eventFilter(hud.btn_drawer, QEvent(QEvent.Type.Enter))
        assert hud._hover_open is True and hud._drawer_open is True
        hud._menu_active = True
        hud._on_hover_close_timeout()
        assert hud._drawer_open is True  # Must NOT close while popup menu active!
        hud._menu_active = False
    finally:
        hud.close()


def test_smart_deictic_region_memory_and_voice_dial_mode_command() -> None:
    from agent.omni_orchestrator import OmniOrchestrator
    from vision_gesture.deictic_resolver import DeicticCoRefResolver, DeicticSpatialBuffer
    from vision_gesture.gesture_controller import gesture_controller_manager

    buf = DeicticSpatialBuffer(use_shm=False)
    resolver = DeicticCoRefResolver(buf)
    fake_grab = {"bbox": (20, 40, 320, 240), "ocr_text": "SyntaxError: unexpected indent", "uia_element": {"name": "Editor"}}
    with patch("automation.win_uia.win_uia.element_from_point", return_value={"name": "Editor"}):
        with patch.object(resolver, "resolve_region_bbox", return_value=fake_grab):
            reg = resolver.resolve_region_bbox((20, 40, 320, 240))
        resolver._last_region_capture = reg
        resolver._last_region_ts = time.monotonic()
        res = resolver.resolve_for_utterance("fix what I circled here")
        assert res is not None and res.get("region_capture", {}).get("ocr_text") == "SyntaxError: unexpected indent"

    orch = OmniOrchestrator()
    with patch("agent.omni_orchestrator.ultron_voice.speak"), patch("core.event_bus.event_bus.publish_sync"):
        r_dial = orch.execute_directive("switch gesture dial mode to volume")
        assert r_dial.success is True
        assert gesture_controller_manager.dial_mode == "volume"
        gesture_controller_manager.set_dial_mode("auto")
