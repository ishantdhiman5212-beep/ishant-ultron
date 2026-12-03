"""
Tests for Laptop-Only Default & Selectable Camera Device Picker across:
  - vision/camera_registry.py
  - vision/dual_camera_manager.py
  - vision_gesture/hand_tracker.py
  - vision_gesture/gesture_controller.py
  - vision_gesture/jarvis_gesture_hud.py
  - desktop_app.py (both Ultron Gold & Ai Hoshino Pink camera selectors)
"""

from __future__ import annotations

import os
from unittest.mock import patch

import pytest

from core.state_store import state_store
from vision.camera_registry import (
    AUTO_LAPTOP_SELECTOR,
    CameraDeviceInfo,
    classify_camera_device,
    enumerate_camera_devices,
    resolve_camera_selection,
)


def _mock_devices_phone_first() -> list[CameraDeviceInfo]:
    """Simulates a system where the phone virtual camera sits at index 0 ahead of the laptop cam."""
    return [
        CameraDeviceInfo(
            index=0,
            name="motorola edge 60 pro (Windows Virtual Camera)",
            device_id=r"\\?\swd#vcamdevapi#1234",
            kind="phone_virtual",
            is_virtual_or_phone=True,
        ),
        CameraDeviceInfo(
            index=1,
            name="USB2.0 HD UVC WebCam",
            device_id=r"\\?\usb#vid_3277&pid_0029",
            kind="laptop",
            is_virtual_or_phone=False,
        ),
    ]


def test_classify_phone_virtual_vs_laptop_camera() -> None:
    k1, v1 = classify_camera_device(
        "motorola edge 60 pro (Windows Virtual Camera)",
        r"\\?\swd#vcamdevapi#abc",
        index=0,
    )
    assert k1 == "phone_virtual" and v1 is True

    k2, v2 = classify_camera_device("DroidCam Source 3", "", index=0)
    assert k2 == "phone_virtual" and v2 is True

    k3, v3 = classify_camera_device(
        "USB2.0 HD UVC WebCam",
        r"\\?\usb#vid_3277&pid_0029&mi_00",
        index=0,
        is_default=True,
    )
    assert k3 == "laptop" and v3 is False


def test_auto_laptop_never_picks_phone_even_if_phone_is_index_zero() -> None:
    devs = _mock_devices_phone_first()
    picked, _ = resolve_camera_selection(AUTO_LAPTOP_SELECTOR, devices=devs, allow_virtual_fallback=False)
    assert picked is not None
    assert picked.index == 1
    assert picked.name == "USB2.0 HD UVC WebCam"
    assert picked.is_virtual_or_phone is False


def test_auto_laptop_refuses_phone_when_no_physical_camera_exists() -> None:
    only_phone = [
        CameraDeviceInfo(
            index=0,
            name="motorola edge 60 pro (Windows Virtual Camera)",
            device_id=r"\\?\swd#vcamdevapi#1234",
            kind="phone_virtual",
            is_virtual_or_phone=True,
        )
    ]
    picked, _ = resolve_camera_selection(AUTO_LAPTOP_SELECTOR, devices=only_phone, allow_virtual_fallback=False)
    assert picked is None

    from vision_gesture.gesture_controller import GestureControllerManager

    with patch("vision.camera_registry.enumerate_camera_devices", return_value=only_phone):
        mgr = GestureControllerManager(camera_selector=AUTO_LAPTOP_SELECTOR, inject_os_input=False)
        assert mgr.start(start_tracker_process=False) is False


def test_explicit_phone_or_laptop_device_selection_works_and_persists(tmp_path) -> None:
    from vision_gesture.gesture_controller import GestureControllerManager

    devs = _mock_devices_phone_first()
    with (
        patch("vision.camera_registry.enumerate_camera_devices", return_value=devs),
        patch("vision.camera_registry._prefs_file", return_value=tmp_path / "camera_prefs.json"),
    ):
        mgr = GestureControllerManager(camera_selector=AUTO_LAPTOP_SELECTOR, inject_os_input=False)
        assert mgr.get_camera_selection()["index"] == 1
        assert mgr.get_camera_selection()["name"] == "USB2.0 HD UVC WebCam"

        # User explicitly picks the phone camera option
        chosen = mgr.set_camera("idx:0", restart_if_running=False)
        assert chosen["index"] == 0
        assert "motorola edge 60 pro" in chosen["name"]
        assert state_store.snapshot().gesture.camera_index == 0

        # Switching back to laptop-only auto returns strictly to physical webcam
        back = mgr.set_camera(AUTO_LAPTOP_SELECTOR, restart_if_running=False)
        assert back["index"] == 1
        assert back["is_virtual_or_phone"] is False


def test_live_system_camera_enumeration_prefers_laptop_by_default() -> None:
    devs = enumerate_camera_devices(force_refresh=True)
    if not devs:
        pytest.skip("No cameras present in CI/headless environment")
    picked, _ = resolve_camera_selection(AUTO_LAPTOP_SELECTOR, devices=devs, allow_virtual_fallback=False)
    if any(not d.is_virtual_or_phone for d in devs):
        assert picked is not None
        assert picked.is_virtual_or_phone is False


def test_desktop_app_and_hud_expose_camera_selector_offscreen(tmp_path) -> None:
    os.environ.setdefault("QT_OPENGL", "software")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    import desktop_app
    from main import UltronSupervisor
    from vision_gesture.jarvis_gesture_hud import JarvisGestureHUD

    app = QApplication.instance() or QApplication([])
    devs = _mock_devices_phone_first()

    with (
        patch("vision.camera_registry.enumerate_camera_devices", return_value=devs),
        patch("vision.camera_registry._prefs_file", return_value=tmp_path / "cam.json"),
    ):
        sup = UltronSupervisor(start_daemons=False) if "start_daemons" in UltronSupervisor.__init__.__code__.co_varnames else UltronSupervisor()
        win = desktop_app.UltronDesktopApp(sup)
        try:
            for v in (win.ultron_view, win.ai_view):
                assert hasattr(v, "cam_selector")
                assert v.cam_selector.count() >= 4  # auto_laptop + 2 devices + Refresh
                assert v.cam_selector.itemData(0) == AUTO_LAPTOP_SELECTOR

            # Select phone explicitly via UI callback, then back to laptop
            phone_combo_idx = win.ultron_view.cam_selector.findData("idx:0")
            assert phone_combo_idx > 0
            win._on_camera_selector_activated(win.ultron_view.cam_selector, phone_combo_idx)
            assert desktop_app.gesture_controller_manager.camera_selector == "idx:0"

            win._on_camera_selector_activated(win.ultron_view.cam_selector, 0)
            assert desktop_app.gesture_controller_manager.camera_selector == AUTO_LAPTOP_SELECTOR

            hud = JarvisGestureHUD()
            assert hasattr(hud, "btn_camera")
            hud.close()
        finally:
            try:
                desktop_app.gesture_controller_manager.set_camera(AUTO_LAPTOP_SELECTOR, restart_if_running=False)
            except Exception:
                pass
            win.close()
            app.processEvents()
