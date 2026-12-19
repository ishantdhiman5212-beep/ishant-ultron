"""
Project Ultron STARK-MARK-X Verification Suite:
Tests the redesigned ULTRON Iron Man Holographic HUD (`JarvisGestureHUD` / `UltronGestureHUD`),
full-screen transparent `UltronHoloProjectionOverlay` (60 FPS CPU software raster benchmark),
and advanced Tony Stark whole-PC spatial gesture controls without any regression.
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
import pytest

os.environ.setdefault("QT_OPENGL", "software")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.event_bus import event_bus
from core.state_store import state_store
from PySide6.QtCore import QRect, Qt
from PySide6.QtGui import QImage, QPainter
from PySide6.QtWidgets import QApplication


def _make_hand_pts(
    wrist=(0.50, 0.70, 0.0),
    palm_scale=0.14,
    *,
    thumb_ext=True,
    index_ext=True,
    middle_ext=True,
    ring_ext=True,
    pinky_ext=True,
    index_tip_xy=None,
    thumb_tip_xy=None,
    middle_tip_xy=None,
    palm_normal_neg_z=False,
) -> List[Tuple[float, float, float]]:
    pts = [(float(wrist[0]), float(wrist[1]), float(wrist[2])) for _ in range(21)]
    wx, wy, wz = float(wrist[0]), float(wrist[1]), float(wrist[2])
    pts[2] = (wx - 0.04, wy - 0.04, wz)
    if palm_normal_neg_z:
        pts[5] = (wx + 0.05, wy - palm_scale, wz)
        pts[17] = (wx - 0.05, wy - palm_scale, wz)
    else:
        pts[5] = (wx - 0.03, wy - palm_scale, wz)
        pts[17] = (wx + 0.05, wy - palm_scale, wz)
    pts[9] = (wx, wy - palm_scale, wz)
    pts[13] = (wx + 0.03, wy - palm_scale, wz)

    def _set_finger(mcp_i: int, pip_i: int, tip_i: int, ext: bool, dx_bias: float = 0.0) -> None:
        mx, my, mz = pts[mcp_i]
        if ext:
            pts[pip_i] = (mx + dx_bias * 0.5, my - palm_scale * 0.5, mz)
            pts[tip_i] = (mx + dx_bias, my - palm_scale * 1.15, mz)
        else:
            pts[pip_i] = (mx, my + 0.02, mz)
            pts[tip_i] = (wx + dx_bias * 0.2, wy - palm_scale * 0.35, mz)

    _set_finger(2, 3, 4, thumb_ext, dx_bias=-palm_scale * 0.9 if thumb_ext else 0.0)
    _set_finger(5, 6, 8, index_ext)
    _set_finger(9, 10, 12, middle_ext)
    _set_finger(13, 14, 16, ring_ext)
    _set_finger(17, 18, 20, pinky_ext)

    if index_tip_xy is not None:
        pts[8] = (float(index_tip_xy[0]), float(index_tip_xy[1]), wz)
    if thumb_tip_xy is not None:
        pts[4] = (float(thumb_tip_xy[0]), float(thumb_tip_xy[1]), wz)
    if middle_tip_xy is not None:
        pts[12] = (float(middle_tip_xy[0]), float(middle_tip_xy[1]), wz)
    return pts


def test_ultron_gesture_hud_branding_and_focus_safe_controls() -> None:
    from vision_gesture.jarvis_gesture_hud import JarvisGestureHUD, UltronGestureHUD

    assert UltronGestureHUD is JarvisGestureHUD
    app = QApplication.instance() or QApplication([])
    assert app is not None

    hud = UltronGestureHUD()
    try:
        assert "ULTRON" in hud.lbl_title.text().upper()
        assert "JARVIS" not in hud.lbl_title.text().upper()
        assert "ULTRON" in hud.windowTitle().upper()
        assert bool(hud.windowFlags() & Qt.WindowType.WindowDoesNotAcceptFocus)
        assert hud.testAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        assert hud.testAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        assert hasattr(hud, "btn_dial_mode")
        assert hasattr(hud, "btn_projection")
        assert hasattr(hud, "_telem_strip")
        assert hasattr(hud, "_arc_badge")
    finally:
        hud.close()


def test_stark_holo_overlay_renders_all_modes_under_60fps_budget() -> None:
    from vision_gesture.ultron_holo_overlay import UltronHoloProjectionOverlay

    app = QApplication.instance() or QApplication([])
    assert app is not None

    ov = UltronHoloProjectionOverlay()
    try:
        assert os.environ.get("QT_OPENGL", "software") == "software"
        assert bool(ov.windowFlags() & Qt.WindowType.WindowDoesNotAcceptFocus)
        assert ov.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)

        r_hand = _make_hand_pts(wrist=(0.58, 0.70, 0.0))
        l_hand = _make_hand_pts(wrist=(0.35, 0.70, 0.0))
        ov.resize(1280, 720)
        ov.update_telemetry(
            {
                "hands": [r_hand, l_hand],
                "handedness": [1, 0],
                "active_gesture": "STARK_RADIAL_MENU",
                "cursor_xy": (740.0, 390.0),
                "cursor_trail": [(600 + i * 10, 380 + i * 2) for i in range(12)],
                "pinch_ratio": 0.35,
                "dial_deg": 42.0,
                "dial_mode": "volume",
                "radial_active": True,
                "radial_center_xy": (640.0, 360.0),
                "radial_sector": 6,
                "lframe_bbox": (180, 140, 560, 420),
                "lasso_bbox": (620, 180, 880, 440),
                "fps": 60.0,
                "last_action_label": "SNAP LEFT",
            }
        )
        avg_ms = ov.render_benchmark(iterations=15)
        assert avg_ms < 16.0, f"Stark HoloOverlay frame paint took {avg_ms:.2f}ms (>16ms 60FPS limit)"

        # Also benchmark AIR_DIAL_ROTARY vernier paint
        ov.update_telemetry({"active_gesture": "AIR_DIAL_ROTARY", "radial_active": False})
        avg_dial_ms = ov.render_benchmark(iterations=10)
        assert avg_dial_ms < 16.0
    finally:
        ov.close()


def test_hud_console_custom_widgets_paint_cleanly_offscreen() -> None:
    from vision_gesture.jarvis_gesture_hud import UltronGestureHUD

    app = QApplication.instance() or QApplication([])
    assert app is not None

    hud = UltronGestureHUD()
    try:
        r_hand = _make_hand_pts(wrist=(0.55, 0.68, 0.0))
        telem = {
            "hands": [r_hand],
            "handedness": [1],
            "active_gesture": "AIR_DIAL_ROTARY",
            "cursor_xy": (960.0, 540.0),
            "pinch_ratio": 0.30,
            "dial_deg": 28.0,
            "speed_px_s": 145.0,
            "radial_sector": 2,
            "last_action_label": "PLAY / PAUSE",
        }
        hud.lbl_preview.set_telemetry(telem, 45.0)
        hud._telem_strip.set_telemetry(telem)
        hud._arc_badge.set_state(45.0, "AIR_DIAL_ROTARY")

        for widget in (hud, hud.lbl_preview, hud._telem_strip, hud._arc_badge):
            w = max(32, widget.width() or 416)
            h = max(26, widget.height() or 200)
            img = QImage(w, h, QImage.Format.Format_ARGB32_Premultiplied)
            img.fill(0)
            widget.render(img)
            arr = np.frombuffer(img.constBits(), dtype=np.uint8).reshape((h, w, 4))
            assert int(arr[:, :, 3].max()) > 0
    finally:
        hud.close()


def test_stark_radial_menu_opens_selects_sector_and_executes_on_release() -> None:
    from vision_gesture.gesture_controller import GestureControllerManager
    from vision_gesture.gesture_fsm import GestureStateEnum, SpatialGestureFSM

    fsm = SpatialGestureFSM(screen_w=1920, screen_h=1080)
    # 1. Index + Pinky ("Stark Holo-Summon") at center (0.50, 0.50) opens radial wheel
    p_open = _make_hand_pts(
        wrist=(0.50, 0.65, 0.0),
        thumb_ext=True,
        index_ext=True,
        middle_ext=False,
        ring_ext=False,
        pinky_ext=True,
    )
    o1 = fsm.update([p_open], timestamp=10.0)
    assert o1.state == GestureStateEnum.STARK_RADIAL_MENU
    assert o1.event == "radial_open"

    # 2. Tilt/move hand cleanly West (left of hub -> sector 6: "SNAP LEFT")
    o2 = None
    for i in range(1, 5):
        p_tilt = _make_hand_pts(
            wrist=(0.50 - 0.03 * i, 0.65, 0.0),
            thumb_ext=True,
            index_ext=True,
            middle_ext=False,
            ring_ext=False,
            pinky_ext=True,
        )
        o2 = fsm.update([p_tilt], timestamp=10.0 + i * 0.02)
    assert o2 is not None
    assert o2.state == GestureStateEnum.STARK_RADIAL_MENU
    assert o2.radial_sector == 6

    # 3. Release into open palm -> executes selected radial sector 6 ("win + left")
    p_rel = _make_hand_pts(wrist=(0.38, 0.65, 0.0))
    o3 = fsm.update([p_rel], timestamp=10.12)
    assert o3.event == "radial_execute"
    assert o3.radial_sector == 6

    mgr = GestureControllerManager(inject_os_input=True)
    with patch("automation.win32_input.win32_input.check_user_mouse_override", return_value=False), \
         patch("automation.win32_input.win32_input.send_hotkey") as m_hk:
        mgr.handle_frame_output(o3)
        m_hk.assert_called_once_with(["win", "left"])


def test_stark_radial_volume_dial_toggle_and_voice_trigger() -> None:
    from vision_gesture.gesture_controller import GestureControllerManager
    from vision_gesture.gesture_fsm import GestureFrameOutput, GestureStateEnum

    mgr = GestureControllerManager(inject_os_input=True)
    voice_events = []
    event_bus.subscribe("gesture/stark_voice_trigger", lambda ev: voice_events.append(ev.payload))

    with patch("automation.win32_input.win32_input.check_user_mouse_override", return_value=False), \
         patch("automation.win32_input.win32_input.press_key") as m_pk:
        # Sector 3 toggles dial_mode to "volume"
        mgr.handle_frame_output(GestureFrameOutput(GestureStateEnum.HOVER, (500, 500), None, 0.9, "radial_execute", radial_sector=3))
        assert mgr.dial_mode == "volume"

        # Rotating dial now drives Windows Master Volume up/down
        mgr.handle_frame_output(GestureFrameOutput(GestureStateEnum.AIR_DIAL_ROTARY, (500, 500), None, 0.2, "air_dial_rotary", dial_delta_deg=14.0))
        m_pk.assert_any_call("volume_up")
        mgr.handle_frame_output(GestureFrameOutput(GestureStateEnum.AIR_DIAL_ROTARY, (500, 500), None, 0.2, "air_dial_rotary", dial_delta_deg=-14.0))
        m_pk.assert_any_call("volume_down")

        # Sector 7 fires Ultron Stark voice trigger event
        mgr.handle_frame_output(GestureFrameOutput(GestureStateEnum.HOVER, (420, 310), None, 0.9, "radial_execute", radial_sector=7))

    time.sleep(0.05)
    assert any(ev.get("cursor_xy") == (420, 310) for ev in voice_events)
    mgr.set_dial_mode("auto")


def test_window_grab_hold_and_directional_snap() -> None:
    from vision_gesture.gesture_controller import GestureControllerManager
    from vision_gesture.gesture_fsm import GestureStateEnum, SpatialGestureFSM

    fsm = SpatialGestureFSM()
    # Closed single right fist without pinch (thumb folded across palm)
    fist1 = _make_hand_pts(wrist=(0.50, 0.70, 0.0), thumb_ext=False, index_ext=False, middle_ext=False, ring_ext=False, pinky_ext=False)
    fist1[4] = (0.50, 0.65, 0.0)
    fist1[8] = (0.50, 0.60, 0.0)
    o1 = fsm.update([fist1], timestamp=20.0)
    assert o1.state == GestureStateEnum.WINDOW_GRAB
    assert o1.modal_action == "window_grab_hold"

    # Throw fist rapidly right -> snap right window (Win+Right)
    fist2 = _make_hand_pts(wrist=(0.64, 0.70, 0.0), thumb_ext=False, index_ext=False, middle_ext=False, ring_ext=False, pinky_ext=False)
    fist2[4] = (0.64, 0.65, 0.0)
    fist2[8] = (0.64, 0.60, 0.0)
    o2 = fsm.update([fist2], timestamp=20.04)  # vx = 3.5 > 1.15/s
    assert o2.state == GestureStateEnum.WINDOW_GRAB
    assert o2.modal_action == "window_snap_right"
    assert o2.direction == "right"

    mgr = GestureControllerManager(inject_os_input=True)
    with patch("automation.win32_input.win32_input.check_user_mouse_override", return_value=False), \
         patch("automation.win32_input.win32_input.send_hotkey") as m_hk:
        mgr.handle_frame_output(o2)
        m_hk.assert_called_once_with(["win", "right"])


def test_thumb_command_media_mute_and_sentinel_confirm() -> None:
    from vision_gesture.gesture_controller import GestureControllerManager
    from vision_gesture.gesture_fsm import GestureStateEnum, SpatialGestureFSM

    fsm = SpatialGestureFSM()
    # 2 consecutive Thumbs-Up frames (all 4 fingers curled, thumb high above MCP)
    t_up = _make_hand_pts(wrist=(0.50, 0.72, 0.0), thumb_ext=True, index_ext=False, middle_ext=False, ring_ext=False, pinky_ext=False)
    t_up[2] = (0.46, 0.66, 0.0)
    t_up[4] = (0.45, 0.48, 0.0)  # High vertical thumb extension!

    fsm.update([t_up], timestamp=30.0)
    o_up = fsm.update([t_up], timestamp=30.02)
    assert o_up.state == GestureStateEnum.THUMB_COMMAND
    assert o_up.direction == "up"

    t_dn = _make_hand_pts(wrist=(0.50, 0.55, 0.0), thumb_ext=True, index_ext=False, middle_ext=False, ring_ext=False, pinky_ext=False)
    t_dn[2] = (0.46, 0.52, 0.0)
    t_dn[4] = (0.45, 0.70, 0.0)  # Thumbs-down!
    fsm.update([t_dn], timestamp=30.72)
    o_dn = fsm.update([t_dn], timestamp=30.74)
    assert o_dn.state == GestureStateEnum.THUMB_COMMAND
    assert o_dn.direction == "down"

    mgr = GestureControllerManager(inject_os_input=True)
    state_store.update_brain(staged_proactive_action=None)
    with patch("automation.win32_input.win32_input.check_user_mouse_override", return_value=False), \
         patch("automation.win32_input.win32_input.press_key") as m_pk:
        mgr.handle_frame_output(o_up)
        m_pk.assert_any_call("media_play_pause")
        mgr.handle_frame_output(o_dn)
        m_pk.assert_any_call("volume_mute")


def test_bimanual_spread_triggers_task_view_and_context_zoom_holds_ctrl() -> None:
    from vision_gesture.gesture_controller import GestureControllerManager
    from vision_gesture.gesture_fsm import GestureFrameOutput, GestureStateEnum, SpatialGestureFSM

    fsm = SpatialGestureFSM()
    fsm.update(
        [_make_hand_pts(wrist=(0.58, 0.65, 0.0)), _make_hand_pts(wrist=(0.42, 0.65, 0.0))],
        timestamp=40.0,
        handedness=[1, 0],
    )
    o_spread = fsm.update(
        [_make_hand_pts(wrist=(0.76, 0.65, 0.0)), _make_hand_pts(wrist=(0.24, 0.65, 0.0))],
        timestamp=40.04,
        handedness=[1, 0],
    )
    assert o_spread.state == GestureStateEnum.BIMANUAL_SPREAD
    assert o_spread.modal_action == "task_view_spread"

    mgr = GestureControllerManager(inject_os_input=True)
    with patch("automation.win32_input.win32_input.check_user_mouse_override", return_value=False), \
         patch("automation.win32_input.win32_input.send_hotkey") as m_hk, \
         patch("automation.win32_input.win32_input.smooth_scroll") as m_sc, \
         patch("automation.win32_input.win32_input._send_inputs") as m_raw:
        mgr.handle_frame_output(o_spread)
        m_hk.assert_called_once_with(["win", "tab"])

        # Browser foreground -> Ctrl + smooth_scroll
        with patch("automation.win32_input.win32_input.get_foreground_info", return_value={"exe": "msedge.exe"}):
            mgr.handle_frame_output(GestureFrameOutput(GestureStateEnum.ZOOM_3D, (500, 500), None, 0.2, modal_action="wheel_zoom", zoom_ticks=3))
        assert m_raw.call_count == 2  # ctrl down + ctrl up
        m_sc.assert_called_once_with(3)

        # Blender foreground -> raw 3D dolly smooth_scroll without Ctrl
        m_raw.reset_mock()
        m_sc.reset_mock()
        with patch("automation.win32_input.win32_input.get_foreground_info", return_value={"exe": "blender.exe"}):
            mgr.handle_frame_output(GestureFrameOutput(GestureStateEnum.ZOOM_3D, (500, 500), None, 0.2, modal_action="wheel_zoom", zoom_ticks=-2))
        assert m_raw.call_count == 0
        m_sc.assert_called_once_with(-2)


def test_double_click_cadence_and_dial_mode_tab_media_routing() -> None:
    from vision_gesture.gesture_controller import GestureControllerManager
    from vision_gesture.gesture_fsm import GestureFrameOutput, GestureStateEnum, SpatialGestureFSM

    fsm = SpatialGestureFSM()
    open_h = _make_hand_pts(wrist=(0.50, 0.65, 0.0), thumb_tip_xy=(0.45, 0.50), index_tip_xy=(0.55, 0.50))
    pinch_h = _make_hand_pts(wrist=(0.50, 0.65, 0.0), thumb_tip_xy=(0.50, 0.50), index_tip_xy=(0.51, 0.50))

    fsm.update([open_h], timestamp=50.0)
    fsm.update([pinch_h], timestamp=50.02)
    c1 = fsm.update([open_h], timestamp=50.06)
    assert c1.event == "left_click"
    assert c1.modal_action == ""

    fsm.update([pinch_h], timestamp=50.14)
    c2 = fsm.update([open_h], timestamp=50.18)
    assert c2.event == "left_click"
    assert c2.modal_action == "double_click"

    mgr = GestureControllerManager(inject_os_input=True)
    with patch("automation.win32_input.win32_input.check_user_mouse_override", return_value=False), \
         patch("automation.win32_input.win32_input.send_hotkey") as m_hk, \
         patch("automation.win32_input.win32_input.press_key") as m_pk:
        mgr.set_dial_mode("tab_scrub")
        mgr.handle_frame_output(GestureFrameOutput(GestureStateEnum.AIR_DIAL_ROTARY, (500, 500), None, 0.2, "air_dial_rotary", dial_delta_deg=16.0))
        m_hk.assert_called_with(["ctrl", "tab"])
        mgr.handle_frame_output(GestureFrameOutput(GestureStateEnum.AIR_DIAL_ROTARY, (500, 500), None, 0.2, "air_dial_rotary", dial_delta_deg=-16.0))
        m_hk.assert_called_with(["ctrl", "shift", "tab"])

        mgr.set_dial_mode("media")
        mgr.handle_frame_output(GestureFrameOutput(GestureStateEnum.AIR_DIAL_ROTARY, (500, 500), None, 0.2, "air_dial_rotary", dial_delta_deg=18.0))
        m_pk.assert_called_with("media_next")
        mgr.handle_frame_output(GestureFrameOutput(GestureStateEnum.AIR_DIAL_ROTARY, (500, 500), None, 0.2, "air_dial_rotary", dial_delta_deg=-18.0))
        m_pk.assert_called_with("media_prev")
    mgr.set_dial_mode("auto")


def test_hud_dial_menu_selection_updates_controller_and_state_store() -> None:
    from vision_gesture.gesture_controller import gesture_controller_manager
    from vision_gesture.jarvis_gesture_hud import UltronGestureHUD

    app = QApplication.instance() or QApplication([])
    assert app is not None
    hud = UltronGestureHUD()
    try:
        hud._select_dial_mode("volume")
        assert gesture_controller_manager.dial_mode == "volume"
        assert state_store.snapshot().gesture.dial_mode == "volume"
        assert "Volume" in hud.btn_dial_mode.text()
    finally:
        hud._select_dial_mode("auto")
        hud.close()
