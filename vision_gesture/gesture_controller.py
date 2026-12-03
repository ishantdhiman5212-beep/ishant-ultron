"""
Project Ultron OMEGA-SPEC v5.0 - Live Hand-Gesture Controller Manager
Supervises the 60 FPS CPU-only `IsolatedHandTracker` (MediaPipe process + SeqLock SHM),
consumes landmark frames through `SpatialGestureFSM` (1-Euro + 250ms lookback + Bimanual 6-DoF),
drives live OS mouse/scroll/3D-viewport controls via `Win32InputInjector`,
and connects to the non-activating `JarvisGestureHUD`.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from typing import Any, Callable, Dict, Optional, Tuple

from automation.win32_input import (
    MOUSEEVENTF_LEFTDOWN,
    MOUSEEVENTF_LEFTUP,
    MOUSEEVENTF_MIDDLEDOWN,
    MOUSEEVENTF_MIDDLEUP,
    win32_input,
)
from core.event_bus import EventPriority, event_bus
from core.state_store import state_store
from vision_gesture.gesture_fsm import GestureFrameOutput, GestureStateEnum, SpatialGestureFSM
from vision_gesture.hand_tracker import IsolatedHandTracker

logger = logging.getLogger("Ultron.GestureController")


class GestureControllerManager:
    """
    Live lifecycle manager connecting `IsolatedHandTracker` -> `SpatialGestureFSM` -> `Win32InputInjector`.
    Can be toggled from the Desktop GUI button, HUD, or voice commands ("turn on/off hand gestures").
    """

    def __init__(
        self,
        camera_index: Optional[int] = None,
        target_fps: int = 60,
        inject_os_input: bool = True,
        camera_selector: Optional[str] = None,
    ) -> None:
        from vision.camera_registry import AUTO_LAPTOP_SELECTOR, load_camera_preference

        if camera_selector is not None:
            self.camera_selector = str(camera_selector)
        elif camera_index is not None:
            self.camera_selector = f"idx:{int(camera_index)}"
        else:
            self.camera_selector = load_camera_preference() or AUTO_LAPTOP_SELECTOR

        self.camera_index = int(camera_index) if camera_index is not None else 0
        self.camera_name = ""
        self.target_fps = target_fps
        self.inject_os_input = inject_os_input

        self._lock = threading.RLock()
        self._running = False
        self._stop_evt = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._tracker: Optional[IsolatedHandTracker] = None
        self._hud: Optional[Any] = None

        w, h = win32_input.get_screen_size()
        self._fsm = SpatialGestureFSM(
            screen_w=w,
            screen_h=h,
            on_click_callback=self._on_fsm_click,
        )
        self._drag_down = False
        self._mmb_down = False
        self._shift_down = False
        self._last_timestamp_ns = 0
        self._last_frame_mono = 0.0
        self.on_state_changed: Optional[Callable[[bool], None]] = None

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._running

    def attach_hud(self, hud: Optional[Any]) -> None:
        """Attaches `JarvisGestureHUD` for hull-gated magnetic snap."""
        self._hud = hud

    def read_preview_frame(self) -> Tuple[int, Optional[Any]]:
        """Reads latest 320x180x3 BGR preview frame from active `IsolatedHandTracker` SHM."""
        tracker = self._tracker
        if tracker is None:
            return 0, None
        return tracker.read_preview_frame()

    def _on_fsm_click(self, x: int, y: int, button: str) -> None:
        if not self.inject_os_input:
            return
        try:
            win32_input.click_at(x, y, button=button)
        except Exception as exc:
            logger.debug("Gesture click dispatch error: %s", exc)

    def _release_modal_holds(self) -> None:
        if self._drag_down:
            win32_input._mouse_button_event(MOUSEEVENTF_LEFTUP)
            self._drag_down = False
        if self._mmb_down:
            win32_input._mouse_button_event(MOUSEEVENTF_MIDDLEUP)
            self._mmb_down = False
        if self._shift_down:
            win32_input._send_inputs([win32_input.build_key_input("shift", key_up=True)])
            self._shift_down = False

    def handle_frame_output(self, out: GestureFrameOutput, frame_dt: float = 0.016) -> None:
        """Applies one `GestureFrameOutput` frame to OS cursor, scroll, tabs, and 3D modal controls."""
        if out.event == "kill_switch":
            self._release_modal_holds()
            if self.inject_os_input:
                win32_input.release_all_inputs()
            logger.warning("Dual-fist gesture kill switch triggered!")
            return

        if out.modal_action == "occlusion_release" or out.event == "occlusion_release":
            self._release_modal_holds()
            return

        if not self.inject_os_input:
            return

        if win32_input.check_user_mouse_override():
            self._release_modal_holds()
            return

        if out.event == "tab_next":
            win32_input.send_hotkey(["ctrl", "tab"])
            return
        if out.event == "tab_prev":
            win32_input.send_hotkey(["ctrl", "shift", "tab"])
            return
        if out.event in ("scroll_up", "scroll_down") and out.scroll_clicks:
            win32_input.scroll(out.scroll_clicks)
            return
        if out.modal_action == "wheel_zoom" and out.zoom_ticks:
            win32_input.smooth_scroll(out.zoom_ticks)
            return

        # SERAPHIM-APEX v30.0 Spatio-Temporal Actuation Hooks
        if out.state == GestureStateEnum.AIR_DIAL_ROTARY and abs(out.dial_delta_deg) >= 3.5:
            ticks = max(-5, min(5, int(round(out.dial_delta_deg / 7.0)))) or (1 if out.dial_delta_deg > 0 else -1)
            win32_input.smooth_scroll(ticks)
            event_bus.publish("gesture/spatiotemporal", {"mode": "AIR_DIAL_ROTARY", "delta_deg": out.dial_delta_deg}, source="gesture_controller")
            return
        if out.state == GestureStateEnum.BIMANUAL_L_FRAME and out.lframe_bbox is not None:
            if self._hud is not None and hasattr(self._hud, "set_spatial_selection_box"):
                self._hud.set_spatial_selection_box(out.lframe_bbox, "BIMANUAL_L_FRAME")
            event_bus.publish("gesture/spatiotemporal", {"mode": "BIMANUAL_L_FRAME", "bbox": out.lframe_bbox}, source="gesture_controller")
            return
        if out.state == GestureStateEnum.AIR_LASSO_CIRCLE and out.lasso_bbox is not None:
            if self._hud is not None and hasattr(self._hud, "set_spatial_selection_box"):
                self._hud.set_spatial_selection_box(out.lasso_bbox, "CIRCLE_TO_ANALYZE")
            event_bus.publish("gesture/circle_to_analyze", {"bbox": out.lasso_bbox}, source="gesture_controller")
            return
        if out.state == GestureStateEnum.THREE_FINGER_SWIPE and out.direction in ("left", "right"):
            win32_input.send_hotkey(["ctrl", "win", out.direction])
            event_bus.publish("gesture/spatiotemporal", {"mode": "THREE_FINGER_SWIPE", "direction": out.direction}, source="gesture_controller")
            return
        if out.state == GestureStateEnum.FLICK_DISMISS_UP_DOWN:
            if out.direction == "up":
                staged = getattr(state_store.snapshot().brain, "staged_proactive_action", None)
                if staged:
                    event_bus.publish("sentinel/flick_confirm", {"staged": staged}, priority=EventPriority.HIGH, source="gesture_controller")
                else:
                    win32_input.send_hotkey(["win", "up"])
            elif out.direction == "down":
                state_store.update_brain(staged_proactive_action=None)
                win32_input.send_hotkey(["win", "down"])
            return
        if out.state == GestureStateEnum.BIMANUAL_CLAP_MERGE:
            fg = win32_input.get_foreground_info()
            exe_low = str((fg or {}).get("exe") or "").lower()
            if "blender" in exe_low:
                win32_input.send_hotkey(["ctrl", "j"])
            else:
                win32_input.send_hotkey(["win", "left"])
            return

        cx, cy = float(out.cursor_xy[0]), float(out.cursor_xy[1])
        if self._hud is not None and out.state == GestureStateEnum.HOVER:
            try:
                speed_px_s = math.hypot(out.delta_xy[0], out.delta_xy[1]) / max(0.004, float(frame_dt))
                cx, cy = self._hud.snap_cursor_if_near(cx, cy, speed_px_s)
            except Exception:
                pass
        ix, iy = int(round(cx)), int(round(cy))

        # Edge-latched Bimanual 3D Viewport & Sculpt controls
        if out.modal_action == "mmb_orbit_start":
            if self._shift_down:
                win32_input._send_inputs([win32_input.build_key_input("shift", key_up=True)])
                self._shift_down = False
            if not self._mmb_down:
                win32_input._mouse_button_event(MOUSEEVENTF_MIDDLEDOWN)
                self._mmb_down = True
        elif out.modal_action == "mmb_orbit_end":
            if self._mmb_down:
                win32_input._mouse_button_event(MOUSEEVENTF_MIDDLEUP)
                self._mmb_down = False
        elif out.modal_action == "shift_mmb_pan_start":
            if not self._shift_down:
                win32_input._send_inputs([win32_input.build_key_input("shift", key_up=False)])
                self._shift_down = True
            if not self._mmb_down:
                win32_input._mouse_button_event(MOUSEEVENTF_MIDDLEDOWN)
                self._mmb_down = True
        elif out.modal_action == "shift_mmb_pan_end":
            if self._mmb_down:
                win32_input._mouse_button_event(MOUSEEVENTF_MIDDLEUP)
                self._mmb_down = False
            if self._shift_down:
                win32_input._send_inputs([win32_input.build_key_input("shift", key_up=True)])
                self._shift_down = False
        elif out.modal_action == "sculpt_modal_start":
            if not self._drag_down:
                win32_input._mouse_button_event(MOUSEEVENTF_LEFTDOWN)
                self._drag_down = True
        elif out.modal_action == "sculpt_modal_end":
            if self._drag_down:
                win32_input._mouse_button_event(MOUSEEVENTF_LEFTUP)
                self._drag_down = False
        elif out.event == "drag_start":
            if not self._drag_down:
                win32_input._mouse_button_event(MOUSEEVENTF_LEFTDOWN)
                self._drag_down = True
        elif out.event == "drag_end":
            if self._drag_down:
                win32_input._mouse_button_event(MOUSEEVENTF_LEFTUP)
                self._drag_down = False

        if out.state in (
            GestureStateEnum.HOVER,
            GestureStateEnum.PINCH_CLICK,
            GestureStateEnum.DRAGGING,
            GestureStateEnum.ORBIT_3D,
            GestureStateEnum.PAN_3D,
            GestureStateEnum.SCULPT_MODAL_ACTIVE,
        ):
            if ix > 0 or iy > 0:
                win32_input.move_mouse_abs(ix, iy)
            if out.state in (
                GestureStateEnum.ORBIT_3D,
                GestureStateEnum.PAN_3D,
                GestureStateEnum.SCULPT_MODAL_ACTIVE,
                GestureStateEnum.ZOOM_3D,
            ):
                event_bus.publish(
                    "blender/gesture_6dof",
                    {"state": out.state.value, "x": int(ix), "y": int(iy)},
                    source="gesture_controller",
                )

    def _poll_loop(self) -> None:
        # 120Hz consumer tick with 60Hz SHM read + Taylor dead-reckoning interpolation
        sleep_dt = 1.0 / max(60, self.target_fps * 2)
        while not self._stop_evt.is_set():
            tracker = self._tracker
            now_mono = time.perf_counter()
            if tracker is not None:
                snap = tracker.read_latest()
                if snap is not None and snap.timestamp_ns != self._last_timestamp_ns:
                    frame_dt = (now_mono - self._last_frame_mono) if self._last_frame_mono > 0 else 0.016
                    self._last_frame_mono = now_mono
                    self._last_timestamp_ns = snap.timestamp_ns
                    if snap.fps > 0.0:
                        state_store.update_gesture(fps=round(snap.fps, 1))
                    out = self._fsm.update(
                        snap.hands,
                        timestamp=snap.timestamp_ns / 1_000_000_000.0,
                        handedness=snap.handedness,
                        confidences=snap.confidences,
                    )
                    try:
                        from vision_gesture.deictic_resolver import deictic_spatial_buffer

                        h_xyz = snap.hands[0][8] if (snap.hands and len(snap.hands[0]) > 8) else (0.0, 0.0, 0.0)
                        st_code = list(GestureStateEnum).index(out.state) if out.state in GestureStateEnum else 0
                        fg_hwnd = int(state_store.snapshot().desktop.foreground_hwnd or 0)
                        deictic_spatial_buffer.push(
                            int(round(out.cursor_xy[0])),
                            int(round(out.cursor_xy[1])),
                            gesture_state=st_code,
                            hand_xyz=h_xyz,
                            hovered_hwnd=fg_hwnd,
                            ts_ns=snap.timestamp_ns,
                        )
                    except Exception:
                        pass
                    self.handle_frame_output(out, frame_dt=frame_dt)
            self._stop_evt.wait(timeout=sleep_dt)

    def list_cameras(self, force_refresh: bool = True) -> list[Dict[str, Any]]:
        """Returns all detected cameras (`laptop`, `usb_external`, `phone_virtual`) for UI/voice choice."""
        from vision.camera_registry import enumerate_camera_devices

        return [d.to_dict() for d in enumerate_camera_devices(force_refresh=force_refresh)]

    def get_camera_selection(self) -> Dict[str, Any]:
        """Returns current persisted camera selector plus resolved device info."""
        from vision.camera_registry import resolve_camera_selection

        dev, devs = resolve_camera_selection(self.camera_selector, allow_virtual_fallback=False)
        return {
            "selector": self.camera_selector,
            "index": dev.index if dev is not None else self.camera_index,
            "name": dev.name if dev is not None else (self.camera_name or "Unavailable"),
            "kind": dev.kind if dev is not None else "none",
            "is_virtual_or_phone": bool(dev.is_virtual_or_phone) if dev is not None else False,
            "available_count": len(devs),
        }

    def set_camera(self, selector: Any, restart_if_running: bool = True, persist: bool = True) -> Dict[str, Any]:
        """Selects a specific camera (`auto_laptop`, `idx:<n>`, or device name) and hot-restarts tracker if active."""
        from vision.camera_registry import resolve_camera_selection, save_camera_preference

        with self._lock:
            was_running = self._running
            sel_str = f"idx:{selector}" if isinstance(selector, int) else str(selector or "auto_laptop")
            dev, _ = resolve_camera_selection(sel_str, allow_virtual_fallback=False)
            self.camera_selector = sel_str
            if dev is not None:
                self.camera_index = dev.index
                self.camera_name = dev.name
            else:
                self.camera_name = "No physical laptop camera detected"
            if persist:
                save_camera_preference(sel_str, self.camera_name)

            state_store.update_gesture(
                camera_selector=self.camera_selector,
                camera_index=self.camera_index,
                camera_name=self.camera_name,
            )

        info = self.get_camera_selection()
        event_bus.publish(
            "vision/camera_selected",
            info,
            priority=EventPriority.HIGH,
            source="gesture_controller",
        )
        if was_running and restart_if_running:
            self.stop()
            if dev is not None:
                self.start()
        return info

    def start(self, start_tracker_process: bool = True) -> bool:
        """Starts the 60 FPS SHM hand tracker worker and FSM polling thread using the selected camera."""
        from vision.camera_registry import AUTO_LAPTOP_SELECTOR, resolve_camera_selection

        with self._lock:
            if self._running:
                return True

            dev, _ = resolve_camera_selection(self.camera_selector, allow_virtual_fallback=False)
            if dev is None and self.camera_selector.lower() in (AUTO_LAPTOP_SELECTOR, "laptop", "auto"):
                logger.warning(
                    "GestureControllerManager refused auto-start: no physical laptop camera available (phone/virtual camera skipped)."
                )
                return False
            if dev is not None:
                self.camera_index = dev.index
                self.camera_name = dev.name

            win32_input.reset_manual_override()
            if start_tracker_process:
                self._tracker = IsolatedHandTracker(
                    camera_index=self.camera_index,
                    target_fps=self.target_fps,
                    camera_selector=self.camera_selector,
                )
                self._tracker.start()

            self._stop_evt.clear()
            self._running = True
            self._last_timestamp_ns = 0
            self._last_frame_mono = 0.0
            state_store.update_gesture(
                enabled=True,
                active_gesture="HOVER",
                camera_selector=self.camera_selector,
                camera_index=self.camera_index,
                camera_name=self.camera_name,
            )

            self._thread = threading.Thread(target=self._poll_loop, name="GestureControllerThread", daemon=True)
            self._thread.start()

            event_bus.publish(
                "vision/gesture_state",
                {"enabled": True, "camera_index": self.camera_index, "camera_name": self.camera_name},
                priority=EventPriority.HIGH,
                source="gesture_controller",
            )
            if self.on_state_changed:
                try:
                    self.on_state_changed(True)
                except Exception:
                    pass
            logger.info(
                "GestureControllerManager LIVE (camera_index=%s, camera_name=%s, selector=%s, fps=%s).",
                self.camera_index,
                self.camera_name,
                self.camera_selector,
                self.target_fps,
            )
            return True

    def stop(self) -> bool:
        """Stops polling thread, releases held OS inputs cleanly, and tears down worker + SHM."""
        with self._lock:
            was_running = self._running
            self._running = False
            self._stop_evt.set()
            thr = self._thread
            self._thread = None
            tracker = self._tracker
            self._tracker = None

        if thr is not None and thr.is_alive():
            thr.join(timeout=1.5)
        self._release_modal_holds()
        if self.inject_os_input:
            win32_input.release_all_inputs()
        if tracker is not None:
            try:
                tracker.stop()
            except Exception as exc:
                logger.debug("Tracker stop note: %s", exc)

        import gc

        gc.collect()
        state_store.update_gesture(enabled=False, hand_detected=False, active_gesture="IDLE", fps=0.0)
        event_bus.publish(
            "vision/gesture_state",
            {"enabled": False},
            priority=EventPriority.HIGH,
            source="gesture_controller",
        )
        if was_running and self.on_state_changed:
            try:
                self.on_state_changed(False)
            except Exception:
                pass
        logger.info("GestureControllerManager STOPPED.")
        return True

    def toggle(self, start_tracker_process: bool = True) -> bool:
        """Toggles hand-gesture control ON/OFF and returns the new enabled boolean."""
        if self.is_running:
            self.stop()
            return False
        return bool(self.start(start_tracker_process=start_tracker_process))

    def status_dict(self) -> Dict[str, Any]:
        snap = state_store.snapshot().gesture
        return {
            "enabled": self.is_running,
            "active_gesture": snap.active_gesture,
            "hand_detected": snap.hand_detected,
            "fps": snap.fps,
            "camera_index": snap.camera_index,
            "camera_name": snap.camera_name,
            "camera_selector": snap.camera_selector,
        }


gesture_controller_manager = GestureControllerManager()
