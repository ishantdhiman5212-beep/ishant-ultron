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


def test_minimal_camera_only_layout_presets_dock_and_drawer(tmp_path) -> None:
    from config.settings import settings
    from vision_gesture.jarvis_gesture_hud import HEADER_HEIGHT_PX, HUD_SIZE_PRESETS, UltronGestureHUD

    app = QApplication.instance() or QApplication([])
    assert app is not None

    with patch("core.config._gesture_hud_prefs_path", return_value=tmp_path / "hud_prefs.json"):
        settings.GESTURE_HUD_WIDTH = 380
        settings.GESTURE_HUD_HEIGHT = 214
        settings.GESTURE_HUD_DOCK_SIDE = "right"
        hud = UltronGestureHUD()
        try:
            hud.show()
            app.processEvents()

            # Default view: minimal camera-only HUD (drawer hidden, M=380x214, 24px micro-header)
            assert hud._drawer_widget.isVisible() is False
            assert hud._header_bar.height() == HEADER_HEIGHT_PX == 24
            assert hud.width() == 380 and hud.height() == 214

            # Size presets [S]=256x144, [L]=560x315, [M]=380x214 + persistence in config/settings
            for key, (pw, ph) in HUD_SIZE_PRESETS.items():
                hud.apply_size_preset(key, animate=False)
                app.processEvents()
                assert (hud.width(), hud.height()) == (pw, ph)
                assert (settings.GESTURE_HUD_WIDTH, settings.GESTURE_HUD_HEIGHT) == (pw, ph)

            # Camera viewport occupies ~86-90% of vertical height in minimal mode ([M] / [L])
            hud.apply_size_preset("L", animate=False)
            app.processEvents()
            assert hud.lbl_preview.height() >= int(hud.height() * 0.88)
            hud.apply_size_preset("M", animate=False)
            app.processEvents()
            assert hud.lbl_preview.height() >= int(hud.height() * 0.85)

            # Collapsible [gear] drawer reveals secondary controls cleanly
            assert hud.toggle_drawer() is True
            app.processEvents()
            assert hud._drawer_widget.isVisible() is True
            assert hud.toggle_drawer() is False
            app.processEvents()
            assert hud._drawer_widget.isVisible() is False

            # Dock side toggle & Minimize-to-Edge tab preserve geometry and stay edge-anchored
            with patch("automation.win32_input.win32_input.get_screen_size", return_value=(1920, 1080)):
                assert hud.toggle_dock_side() == "left"
                app.processEvents()
                assert hud.x() <= 20
                assert hud.toggle_dock_side() == "right"
                app.processEvents()
                assert hud.x() + hud.width() >= 1890

                assert hud.toggle_minimize_to_edge() is True
                app.processEvents()
                assert hud._edge_tab_widget.isVisible() is True
                assert hud._expanded_container.isVisible() is False
                assert hud.width() <= 36

                assert hud.toggle_minimize_to_edge() is False
                app.processEvents()
                assert hud._expanded_container.isVisible() is True
                assert (hud.width(), hud.height()) == (380, 214)
        finally:
            settings.GESTURE_HUD_WIDTH = 380
            settings.GESTURE_HUD_HEIGHT = 214
            settings.GESTURE_HUD_DOCK_SIDE = "right"
            hud.close()


def test_dynamic_drag_resize_clamping_shift_16_9_and_ctrl_wheel(tmp_path) -> None:
    from config.settings import settings
    from PySide6.QtCore import QPoint
    from PySide6.QtGui import QWheelEvent
    from vision_gesture.jarvis_gesture_hud import UltronGestureHUD

    app = QApplication.instance() or QApplication([])
    assert app is not None

    with patch("core.config._gesture_hud_prefs_path", return_value=tmp_path / "hud_prefs.json"), \
         patch("automation.win32_input.win32_input.get_screen_size", return_value=(1920, 1080)):
        settings.GESTURE_HUD_WIDTH = 380
        settings.GESTURE_HUD_HEIGHT = 214
        settings.GESTURE_HUD_DOCK_SIDE = "right"
        hud = UltronGestureHUD()
        try:
            hud.show_hud()

            # 1. Edge & corner hit-testing (8px border zone)
            r = hud.rect()
            assert hud._hit_test_edge_in_rect(QPoint(2, 2), r) == "TL"
            assert hud._hit_test_edge_in_rect(QPoint(r.right() - 2, r.bottom() - 2), r) == "BR"
            assert hud._hit_test_edge_in_rect(QPoint(r.center().x(), r.center().y()), r) == ""

            # 2. Corner drag clamping to [200x120 .. 960x540] & Shift 16:9 aspect lock
            start_pt = hud.mapToGlobal(QPoint(0, 0))
            hud._begin_drag_resize("TL", start_pt)
            # Drag far top-left to exceed max -> clamps at 960x540
            hud._step_drag_resize(start_pt + QPoint(-900, -700), lock_16_9=True)
            assert (hud.width(), hud.height()) == (960, 540)

            # Drag inward past minimum -> clamps cleanly at 200x120
            hud._step_drag_resize(start_pt + QPoint(300, 300), lock_16_9=False)
            assert (hud.width(), hud.height()) == (200, 120)

            # Shift 16:9 drag resize to ~480 width locks height near 270
            hud._step_drag_resize(start_pt + QPoint(-100, -10), lock_16_9=True)
            assert abs((hud.width() / max(1, hud.height())) - (16.0 / 9.0)) < 0.04
            hud._end_drag()

            # 3. Ctrl + MouseWheel +-8% smooth scaling anchored to docked right edge
            hud.apply_size_preset("M", animate=False)
            anchored_right = hud.x() + hud.width()
            we_up = QWheelEvent(
                QPoint(100, 100),
                hud.mapToGlobal(QPoint(100, 100)),
                QPoint(0, 0),
                QPoint(0, 120),
                Qt.MouseButton.NoButton,
                Qt.KeyboardModifier.ControlModifier,
                Qt.ScrollPhase.NoScrollPhase,
                False,
            )
            hud.wheelEvent(we_up)
            assert hud.width() == int(round(380 * 1.08))
            assert hud.height() == int(round(214 * 1.08))
            assert abs((hud.x() + hud.width()) - anchored_right) <= 1

            we_dn = QWheelEvent(
                QPoint(100, 100),
                hud.mapToGlobal(QPoint(100, 100)),
                QPoint(0, 0),
                QPoint(0, -120),
                Qt.MouseButton.NoButton,
                Qt.KeyboardModifier.ControlModifier,
                Qt.ScrollPhase.NoScrollPhase,
                False,
            )
            prev_w = hud.width()
            hud.wheelEvent(we_dn)
            assert hud.width() < prev_w
        finally:
            settings.GESTURE_HUD_WIDTH = 380
            settings.GESTURE_HUD_HEIGHT = 214
            settings.GESTURE_HUD_DOCK_SIDE = "right"
            hud.close()


def test_gesture_resize_hud_mode_persona_accent_and_shm_frame_ingest(tmp_path) -> None:
    from config.settings import settings
    from vision_gesture.gesture_controller import GestureControllerManager
    from vision_gesture.gesture_fsm import GestureFrameOutput, GestureStateEnum
    from vision_gesture.jarvis_gesture_hud import _resolve_persona_accent, UltronGestureHUD

    app = QApplication.instance() or QApplication([])
    assert app is not None

    # Mock SHM 320x180 BGR frame reader
    seq_ctr = {"seq": 1}
    bgr = np.zeros((180, 320, 3), dtype=np.uint8)
    bgr[:, :, 0] = 220  # bright cyan-blue channel

    def _reader():
        seq_ctr["seq"] += 1
        return seq_ctr["seq"], bgr

    with patch("core.config._gesture_hud_prefs_path", return_value=tmp_path / "hud_prefs.json"), \
         patch("automation.win32_input.win32_input.get_screen_size", return_value=(1920, 1080)):
        settings.GESTURE_HUD_WIDTH = 380
        settings.GESTURE_HUD_HEIGHT = 214
        hud = UltronGestureHUD(preview_reader=_reader)
        mgr = GestureControllerManager(inject_os_input=True)
        mgr.attach_hud(hud)
        try:
            # Persona-aware accent switching (ULTRON Gold vs AI HOSHINO Neon Pink)
            state_store.update_brain(active_persona="ultron")
            is_ai_u, col_u, _, brand_u = _resolve_persona_accent()
            assert is_ai_u is False and brand_u == "ULTRON" and col_u.red() > 200 and col_u.green() > 150

            state_store.update_brain(active_persona="anime_girl")
            is_ai_a, col_a, _, brand_a = _resolve_persona_accent()
            assert is_ai_a is True and brand_a == "AI HOSHINO" and col_a.red() > 200 and col_a.blue() > 140
            hud._apply_persona_chrome(force=True)
            assert "AI HOSHINO" in hud.lbl_title.text()

            # Restore ULTRON persona & test SHM BGR/BGRA ingestion + zero-VRAM paint
            state_store.update_brain(active_persona="ultron")
            hud.set_dial_mode_res = mgr.set_dial_mode("resize_hud")
            assert hud.set_dial_mode_res == "resize_hud"

            w0 = hud.width()
            mgr.handle_frame_output(
                GestureFrameOutput(GestureStateEnum.AIR_DIAL_ROTARY, (500, 500), None, 0.2, "air_dial_rotary", dial_delta_deg=18.0)
            )
            hud._on_poll_tick()
            assert hud.width() > w0
            assert hud.lbl_preview._has_frame is True

            # Bimanual spread also scales HUD in RESIZE_HUD mode cleanly instead of firing Task View
            w1 = hud.width()
            with patch("automation.win32_input.win32_input.send_hotkey") as m_hk:
                mgr.handle_frame_output(GestureFrameOutput(GestureStateEnum.BIMANUAL_SPREAD, (500, 500), None, 0.9, "bimanual_spread"))
                m_hk.assert_not_called()
            hud._on_poll_tick()
            assert hud.width() > w1

            # BGRA 4-channel ingest & locked 60 FPS interval check
            assert hud._poll_timer.interval() == 16
            bgra = np.full((180, 320, 4), 255, dtype=np.uint8)
            hud.lbl_preview.ingest_frame(bgra)
            assert hud.lbl_preview._bgra_view.shape == (180, 320, 4)
        finally:
            mgr.set_dial_mode("auto")
            state_store.update_brain(active_persona="ultron")
            settings.GESTURE_HUD_WIDTH = 380
            settings.GESTURE_HUD_HEIGHT = 214
            settings.GESTURE_HUD_DOCK_SIDE = "right"
            hud.close()
