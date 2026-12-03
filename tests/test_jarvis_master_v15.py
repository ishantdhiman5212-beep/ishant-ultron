"""
End-to-end verification tests for Master Production Upgrade (Phases 1-4):
- Phase 1: Win32 kernel guards, ExtendedKey scan codes, manual mouse override, 3D CAD primitives
- Phase 2: Per-thread UIA CoInitializeEx, Secure Desktop guard, External CAD Blender Architect & 2x2 WebP
- Phase 3: SeqLock SHM + preview SHM, child-no-unlink, adaptive LUT gamma, 3D Engagement Gate, OneEuro Taylor dead-reckoning, Bimanual 6-DoF FSM & occlusion fail-safe
- Phase 4: Non-activating WS_EX_NOACTIVATE JarvisGestureHUD, last_external_hwnd focus preservation, Hull-Gated Magnetic Snap
"""

from __future__ import annotations

import os
import sys
import time
from unittest.mock import MagicMock, patch

import numpy as np
import pytest


def _make_open_hand(cx: float = 0.5, cy: float = 0.5, palm: float = 0.14):
    """Generates synthetic 21-point open hand landmarks anchored around wrist `(cx, cy + palm)`."""
    pts = [(cx, cy, 0.0) for _ in range(21)]
    pts[0] = (cx, cy + palm, 0.0)  # Wrist
    pts[2] = (cx - 0.04, cy + palm * 0.5, 0.0)
    pts[4] = (cx - 0.08, cy, 0.0)  # Thumb tip
    pts[5] = (cx - 0.03, cy, 0.0)  # Index MCP
    pts[6] = (cx - 0.03, cy - 0.06, 0.0)
    pts[8] = (cx - 0.03, cy - 0.13, 0.0)  # Index tip
    pts[9] = (cx, cy, 0.0)  # Middle MCP (S_palm = ||L9 - L0|| = palm)
    pts[10] = (cx, cy - 0.07, 0.0)
    pts[12] = (cx, cy - 0.15, 0.0)  # Middle tip
    pts[14] = (cx + 0.03, cy - 0.05, 0.0)
    pts[16] = (cx + 0.03, cy - 0.12, 0.0)
    pts[18] = (cx + 0.06, cy - 0.03, 0.0)
    pts[20] = (cx + 0.06, cy - 0.09, 0.0)
    return pts


def _make_fist(cx: float = 0.28, cy: float = 0.52, palm: float = 0.12):
    pts = [(cx, cy, 0.0) for _ in range(21)]
    pts[0] = (cx, cy + palm, 0.0)
    pts[5] = (cx - 0.02, cy, 0.0)
    pts[9] = (cx, cy, 0.0)
    for tip_idx in (4, 8, 12, 16, 20):
        pts[tip_idx] = (cx, cy + palm * 0.55, 0.0)
    return pts


def _make_peace(cx: float = 0.28, cy: float = 0.52, palm: float = 0.12):
    pts = _make_fist(cx, cy, palm)
    pts[8] = (cx - 0.03, cy - palm * 1.1, 0.0)
    pts[12] = (cx + 0.03, cy - palm * 1.1, 0.0)
    return pts


def test_phase1_extended_keys_override_and_3d_primitives() -> None:
    from automation.win32_input import (
        EXTENDED_VIRTUAL_KEYS,
        KEYEVENTF_EXTENDEDKEY,
        KEYEVENTF_KEYUP,
        Win32InputInjector,
    )

    assert {0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28, 0x2D, 0x2E, 0x5B, 0x5C, 0x6F}.issubset(
        EXTENDED_VIRTUAL_KEYS
    )

    inj = Win32InputInjector()
    for key_name in ("up", "delete", "insert", "rwin", "numpad_divide"):
        ki_down = inj.build_key_input(key_name, key_up=False)
        ki_up = inj.build_key_input(key_name, key_up=True)
        assert ki_down.union.ki.dwFlags & KEYEVENTF_EXTENDEDKEY
        assert (ki_up.union.ki.dwFlags & (KEYEVENTF_EXTENDEDKEY | KEYEVENTF_KEYUP)) == (
            KEYEVENTF_EXTENDEDKEY | KEYEVENTF_KEYUP
        )

    # Manual mouse override triggers 3s yield when physical cursor jumps >20px from last synthetic XY
    inj._last_synthetic_xy = (500, 500)
    with patch.object(inj, "get_cursor_pos", return_value=(640, 500)):
        assert inj.check_user_mouse_override() is True
    assert inj._manual_override_until > time.perf_counter()
    inj.reset_manual_override()

    # Verify modal_transform_glide always fires Enter/Esc even on axis + numeric ScanCodes
    sent_keys = []
    with (
        patch.object(inj, "ensure_capslock_off", return_value=True),
        patch.object(inj, "ballistic_move", return_value=True),
        patch.object(inj, "press_key", side_effect=lambda k, **kw: sent_keys.append(k) or True),
        patch.object(inj, "send_hotkey", side_effect=lambda ks: sent_keys.append("+".join(ks)) or True),
        patch.object(inj, "smooth_scroll", return_value=True),
    ):
        ok = inj.modal_transform_glide(700, 500, "ctrl+b", dx=24, axis="shift+z", numeric_val=-0.25, wheel_ticks=2)
        assert ok is True
        assert sent_keys[0] == "ctrl+b"
        assert "shift+z" in sent_keys
        assert "oem_minus" in sent_keys and "oem_period" in sent_keys
        assert sent_keys[-1] == "enter"

        # Pie menu view holds/releases tilde & moves cursor
        sent_events = []
        with patch.object(inj, "_send_inputs", side_effect=lambda items: sent_events.append(len(items)) or len(items)):
            assert inj.blender_pie_view(700, 500, "front") is True
            assert len(sent_events) >= 2
            assert inj.blender_pie_view(700, 500, "invalid_dir") is False
            assert inj.release_all_inputs() is True
            assert sent_events[-1] == 8


def test_phase2_external_blender_cad_architect_and_quadrant_webp() -> None:
    import cv2
    from automation.gui_agent_loop import gui_agent_loop
    from automation.win32_input import win32_input

    fake_frame = np.full((720, 1280, 3), 48, dtype=np.uint8)
    fake_hwnd = 91919

    # Foreground HWND sentinel aborts cleanly if focus shifts mid-plan
    with (
        patch.object(win32_input, "find_window_by_title_or_exe", return_value=fake_hwnd),
        patch.object(win32_input, "get_window_rect", return_value=(0, 0, 1280, 720)),
        patch.object(win32_input, "get_foreground_info", return_value={"hwnd": 11111, "exe": "notepad.exe", "title": "Note"}),
        patch.object(win32_input, "focus_window", return_value=False),
        patch.object(win32_input, "release_all_inputs", return_value=True) as mock_rel,
    ):
        res_abort = gui_agent_loop.execute_blender_cad_plan("arc reactor", verify_views=False, allow_llm_plan=False)
        assert res_abort["success"] is False
        assert res_abort["error"] == "FOREGROUND_LOST"
        mock_rel.assert_called()

    # Full external CAD execution + 2x2 Quadrant Multi-View WebP encode
    with (
        patch.object(win32_input, "find_window_by_title_or_exe", return_value=fake_hwnd),
        patch.object(win32_input, "get_window_rect", return_value=(0, 0, 1280, 720)),
        patch.object(win32_input, "get_foreground_info", return_value={"hwnd": fake_hwnd, "exe": "blender.exe", "title": "Blender"}),
        patch.object(win32_input, "ensure_capslock_off", return_value=True),
        patch.object(win32_input, "ballistic_move", return_value=True),
        patch.object(win32_input, "press_key", return_value=True),
        patch.object(win32_input, "send_hotkey", return_value=True),
        patch.object(win32_input, "blender_f3_command", return_value=True),
        patch.object(win32_input, "modal_transform_glide", return_value=True),
        patch.object(win32_input, "blender_pie_view", return_value=True),
        patch.object(win32_input, "middle_mouse_drag", return_value=True),
        patch("automation.vision_som.vision_som.capture_frame_bgr", return_value=(fake_frame.copy(), None)),
    ):
        res = gui_agent_loop.execute_blender_cad_plan("Build an arc reactor", verify_views=True, allow_llm_plan=False)
        assert res["success"] is True
        assert res["blueprint"] == "arc_reactor"
        assert res["steps_executed"] == res["total_steps"]
        webp = res["multiview_webp_bytes"]
        assert len(webp) > 200
        decoded = cv2.imdecode(np.frombuffer(webp, dtype=np.uint8), cv2.IMREAD_COLOR)
        assert decoded is not None and decoded.shape[:2] == (1024, 1024)


def test_phase3_lut_engagement_gate_seqlock_and_bimanual_fsm() -> None:
    from core.shm_bridge import ShmCameraPreviewBuffer, ShmVisionTelemetryBuffer
    from vision_gesture.gesture_fsm import GestureStateEnum, SpatialGestureFSM
    from vision_gesture.hand_tracker import apply_fast_gamma_lut, extract_hand_metrics
    from vision_gesture.one_euro_filter import VectorOneEuroFilter

    # 1. Fast LUT gamma
    dark = np.full((64, 64, 3), 25, dtype=np.uint8)
    brightened = apply_fast_gamma_lut(dark)
    assert float(brightened.mean()) > float(dark.mean()) + 20.0

    # 2. 3D Operator Engagement Gate & Knuckle Anchor
    engaged, s_palm, knuckle = extract_hand_metrics(_make_open_hand(0.5, 0.45, palm=0.14), confidence=0.9)
    assert engaged is True and s_palm >= 0.065
    assert 0.45 <= knuckle[0] <= 0.55

    too_small, s_small, _ = extract_hand_metrics(_make_open_hand(0.5, 0.45, palm=0.02), confidence=0.9)
    assert too_small is False and s_small < 0.065

    # 3. SeqLock telemetry & preview SHM roundtrip
    shm = ShmVisionTelemetryBuffer(create=True)
    prev = ShmCameraPreviewBuffer(create=True)
    try:
        seq = shm.publish([_make_open_hand()], handedness=[1], fps=60.0)
        assert (seq & 1) == 0
        snap = shm.read()
        assert snap.seq == seq and len(snap.hands) == 1
        assert snap.palm_scales[0] >= 0.065

        p_img = np.full((180, 320, 3), 120, dtype=np.uint8)
        p_seq = prev.write_frame(p_img)
        got_seq, got_frame = prev.read_frame()
        assert got_seq == p_seq and got_frame is not None and got_frame.shape == (180, 320, 3)
    finally:
        shm.close(unlink=True)
        prev.close(unlink=True)

    # 4. OneEuro Taylor dead-reckoning
    filt = VectorOneEuroFilter(freq=60.0, min_cutoff=0.85, beta=0.045)
    filt.filter((100.0, 100.0, 0.0), timestamp=1.0, confidence=0.9)
    x_filtered = filt.filter((116.0, 100.0, 0.0), timestamp=1.016, confidence=0.9)
    pred = filt.predict(0.016)
    assert pred is not None and pred[0] > float(x_filtered[0]) > 100.0

    # 5. Bimanual FSM: Left Fist -> ORBIT_3D, Left Peace -> PAN_3D, 3-finger -> SCULPT, occlusion >120ms -> release
    fsm = SpatialGestureFSM(screen_w=1920, screen_h=1080)
    r_hand = _make_open_hand(0.5, 0.5, palm=0.14)
    l_fist = _make_fist(0.25, 0.5, palm=0.12)
    l_peace = _make_peace(0.25, 0.5, palm=0.12)

    out_orb = fsm.update([l_fist, r_hand], timestamp=1.00, handedness=[0, 1])
    assert out_orb.state == GestureStateEnum.ORBIT_3D
    assert out_orb.modal_action == "mmb_orbit_start"

    out_pan = fsm.update([l_peace, r_hand], timestamp=1.02, handedness=[0, 1])
    assert out_pan.state == GestureStateEnum.PAN_3D

    # Drop hands briefly (<100ms) -> occlusion coasting
    out_coast = fsm.update([], timestamp=1.06)
    assert out_coast.state == GestureStateEnum.PAN_3D

    # Drop hands past >120ms -> release_all_inputs fail-safe
    with patch.object(SpatialGestureFSM, "_safe_release_inputs") as mock_rel:
        out_lost = fsm.update([], timestamp=1.25)
        assert out_lost.state == GestureStateEnum.IDLE
        assert out_lost.modal_action == "occlusion_release"
        mock_rel.assert_called_once()


def test_phase4_non_activating_jarvis_hud_and_magnetic_snap() -> None:
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication
    from automation.win32_input import win32_input
    from vision_gesture.jarvis_gesture_hud import JarvisGestureHUD

    app = QApplication.instance() or QApplication([])
    assert app is not None

    hud = JarvisGestureHUD()
    try:
        assert bool(hud.windowFlags() & Qt.WindowType.WindowDoesNotAcceptFocus)
        assert hud.testAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)

        # Tracks external HWND and switches automatically to Blender deck
        with patch.object(
            win32_input,
            "get_foreground_info",
            return_value={"hwnd": 77777, "pid": os.getpid() + 500, "exe": "blender.exe", "title": "Blender 4.2"},
        ):
            hud.update_foreground_context()
            assert hud.last_external_hwnd == 77777
            assert hud._current_deck_mode == "blender"

        # Hull-gated magnetic snap (<280 px/s pulls inside 35px; fast swipe bypasses cleanly)
        cards = [(100, 100, 220, 140)]
        sx, sy, snapped = hud.compute_magnetic_snap(235.0, 120.0, speed_px_s=90.0, card_rects=cards)
        assert snapped is True and (sx, sy) == (160.0, 120.0)

        fx, fy, f_snap = hud.compute_magnetic_snap(235.0, 120.0, speed_px_s=450.0, card_rects=cards)
        assert f_snap is False and (fx, fy) == (235.0, 120.0)
    finally:
        hud.close()
