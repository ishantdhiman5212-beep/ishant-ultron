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
from vision_gesture.context_actions import context_action_resolver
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
        self._last_lframe_pub_ts = 0.0
        self._last_subframe_mono = 0.0
        self.dial_mode: str = "auto"
        self._tab_dial_accum: float = 0.0
        self._media_dial_accum: float = 0.0
        self._last_action_label: str = ""
        self._last_action_ts: float = 0.0
        self._hud_telem_lock = threading.Lock()
        self._latest_hud_telemetry: Dict[str, Any] = {
            "hands": [],
            "handedness": [],
            "active_gesture": "IDLE",
            "cursor_xy": (0.0, 0.0),
            "cursor_trail": [],
            "pinch_ratio": 1.0,
            "dial_deg": 0.0,
            "dial_delta_deg": 0.0,
            "dial_mode": "auto",
            "radial_active": False,
            "radial_center_xy": None,
            "radial_sector": -1,
            "lframe_bbox": None,
            "lasso_bbox": None,
            "halo_frozen": False,
            "direction": "",
            "fps": 0.0,
            "speed_px_s": 0.0,
            "last_action_label": "",
            "depth_cm": 0.0,
            "palm_pitch_deg": 0.0,
            "palm_yaw_deg": 0.0,
            "palm_roll_deg": 0.0,
            "glyph_name": "",
            "clutch_active": False,
            "roll_delta_deg": 0.0,
            "app_context": "desktop",
        }
        self.on_state_changed: Optional[Callable[[bool], None]] = None

    STARK_RADIAL_ACTIONS: Tuple[Tuple[str, str, Any], ...] = (
        ("TASK VIEW", "hotkey", ["win", "tab"]),
        ("SNAP RIGHT", "hotkey", ["win", "right"]),
        ("PLAY / PAUSE", "key", "media_play_pause"),
        ("VOL DIAL", "toggle_dial_volume", None),
        ("SHOW DESK", "hotkey", ["win", "d"]),
        ("CAPTURE", "hotkey", ["win", "shift", "s"]),
        ("SNAP LEFT", "hotkey", ["win", "left"]),
        ("ULTRON AI", "voice_deictic", None),
    )

    def set_dial_mode(self, mode: str) -> str:
        allowed = ("auto", "scroll", "volume", "tab_scrub", "media", "blender_3d", "resize_hud")
        norm = str(mode or "auto").strip().lower()
        if norm not in allowed:
            norm = "auto"
        self.dial_mode = norm
        self._tab_dial_accum = 0.0
        self._media_dial_accum = 0.0
        state_store.update_gesture(dial_mode=norm)
        self._record_action(f"DIAL MODE: {norm.upper()}")
        return norm

    def _record_action(self, label: str) -> None:
        self._last_action_label = str(label)
        self._last_action_ts = time.monotonic()

    def get_hud_telemetry(self) -> Dict[str, Any]:
        with self._hud_telem_lock:
            snap = dict(self._latest_hud_telemetry)
        if self._last_action_label and (time.monotonic() - self._last_action_ts) <= 2.2:
            snap["last_action_label"] = self._last_action_label
        else:
            snap["last_action_label"] = ""
        return snap

    def _execute_radial_sector(self, sector: int, cursor_xy: Tuple[float, float]) -> None:
        if not (0 <= sector < len(self.STARK_RADIAL_ACTIONS)):
            return
        label, kind, payload = self.STARK_RADIAL_ACTIONS[sector]
        self._record_action(label)
        if kind == "hotkey" and self.inject_os_input:
            win32_input.send_hotkey(list(payload))
        elif kind == "key" and self.inject_os_input:
            win32_input.press_key(str(payload))
        elif kind == "toggle_dial_volume":
            self.set_dial_mode("volume" if self.dial_mode != "volume" else "auto")
        elif kind == "voice_deictic":
            event_bus.publish(
                "gesture/stark_voice_trigger",
                {"cursor_xy": cursor_xy, "source": "stark_radial"},
                priority=EventPriority.HIGH,
                source="gesture_controller",
            )
        event_bus.publish(
            "gesture/spatiotemporal",
            {"mode": "STARK_RADIAL_EXECUTE", "sector": sector, "label": label},
            source="gesture_controller",
        )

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
        """Applies one `GestureFrameOutput` frame to OS cursor, scroll, tabs, radial wheel, and 3D modal controls."""
        app_ctx, app_exe = context_action_resolver.get_context(force_refresh=(out.state in (
            GestureStateEnum.AIR_DIAL_ROTARY,
            GestureStateEnum.AIR_GLYPH_RUNE,
            GestureStateEnum.RING_PINCH_ACTION,
            GestureStateEnum.BIMANUAL_CLAP_MERGE,
            GestureStateEnum.BIMANUAL_STEERING_6DOF,
        )))
        state_store.update_gesture(app_context=app_ctx)

        # Update live telemetry cache for 60 FPS Stark Holo Overlay & HUD Console
        with self._hud_telem_lock:
            self._latest_hud_telemetry.update(
                {
                    "hands": [list(h) for h in self._fsm.latest_hands],
                    "handedness": list(self._fsm.latest_handedness),
                    "active_gesture": out.state.value,
                    "cursor_xy": out.cursor_xy,
                    "cursor_trail": list(self._fsm.cursor_trail),
                    "pinch_ratio": out.pinch_ratio,
                    "dial_deg": state_store.snapshot().gesture.dial_deg,
                    "dial_delta_deg": out.dial_delta_deg,
                    "dial_mode": self.dial_mode,
                    "radial_active": out.state == GestureStateEnum.STARK_RADIAL_MENU,
                    "radial_center_xy": out.radial_center_xy,
                    "radial_sector": out.radial_sector,
                    "lframe_bbox": out.lframe_bbox,
                    "lasso_bbox": out.lasso_bbox,
                    "halo_frozen": out.state == GestureStateEnum.PALM_HALO_FREEZE,
                    "direction": out.direction,
                    "fps": state_store.snapshot().gesture.fps,
                    "speed_px_s": out.speed_px_s,
                    "depth_cm": out.depth_cm,
                    "palm_pitch_deg": out.palm_pitch_deg,
                    "palm_yaw_deg": out.palm_yaw_deg,
                    "palm_roll_deg": out.palm_roll_deg,
                    "glyph_name": out.glyph_name,
                    "clutch_active": out.clutch_active,
                    "roll_delta_deg": out.roll_delta_deg,
                    "app_context": app_ctx,
                }
            )

        if out.event == "kill_switch":
            self._release_modal_holds()
            self._record_action("EMERGENCY KILL SWITCH")
            if self.inject_os_input:
                win32_input.release_all_inputs()
            logger.warning("Dual-fist gesture kill switch triggered!")
            return

        if out.modal_action == "occlusion_release" or out.event == "occlusion_release":
            self._release_modal_holds()
            return

        if out.event == "radial_execute" and out.radial_sector >= 0:
            self._execute_radial_sector(out.radial_sector, out.cursor_xy)
            return

        if out.state == GestureStateEnum.STARK_RADIAL_MENU:
            return

        if out.state == GestureStateEnum.PALM_CLUTCH_PAUSE:
            self._release_modal_holds()
            self._record_action("CLUTCH // RECENTER")
            return

        if not self.inject_os_input:
            return

        if win32_input.check_user_mouse_override():
            self._release_modal_holds()
            self._record_action("MOUSE OVERRIDE (3s)")
            return

        if out.event == "tab_next":
            self._record_action("NEXT TAB >>")
            win32_input.send_hotkey(["ctrl", "tab"])
            return
        if out.event == "tab_prev":
            self._record_action("<< PREV TAB")
            win32_input.send_hotkey(["ctrl", "shift", "tab"])
            return
        if out.event in ("scroll_up", "scroll_down") and out.scroll_clicks:
            self._record_action("SCROLL UP" if out.scroll_clicks > 0 else "SCROLL DOWN")
            win32_input.scroll(out.scroll_clicks)
            return
        if out.modal_action == "wheel_zoom" and out.zoom_ticks:
            if self.dial_mode == "resize_hud":
                if self._hud is not None and hasattr(self._hud, "queue_gesture_resize"):
                    self._hud.queue_gesture_resize(spread_step=float(out.zoom_ticks) * 0.25)
                self._record_action("HUD ZOOM +" if out.zoom_ticks > 0 else "HUD ZOOM -")
                return
            fg_zoom = win32_input.get_foreground_info()
            exe_zoom = str((fg_zoom or {}).get("exe") or "").lower()
            is_app_zoom = any(k in exe_zoom for k in ("msedge", "chrome", "firefox", "code", "explorer", "winword", "excel", "powerpnt", "notepad"))
            self._record_action("ZOOM IN" if out.zoom_ticks > 0 else "ZOOM OUT")
            if is_app_zoom:
                win32_input._send_inputs([win32_input.build_key_input("ctrl", key_up=False)])
                try:
                    win32_input.smooth_scroll(out.zoom_ticks)
                finally:
                    win32_input._send_inputs([win32_input.build_key_input("ctrl", key_up=True)])
            else:
                win32_input.smooth_scroll(out.zoom_ticks)
            return

        # SERAPHIM-APEX v30.0 & STARK-MARK-X Whole-PC Actuation Hooks
        if out.state == GestureStateEnum.AIR_DIAL_ROTARY and abs(out.dial_delta_deg) >= 3.5:
            if self.dial_mode == "resize_hud":
                if self._hud is not None and hasattr(self._hud, "queue_gesture_resize"):
                    self._hud.queue_gesture_resize(dial_delta_deg=float(out.dial_delta_deg))
                self._record_action(f"HUD SIZE {out.dial_delta_deg:+.1f}°")
                event_bus.publish(
                    "gesture/spatiotemporal",
                    {"mode": "RESIZE_HUD", "source": "AIR_DIAL_ROTARY", "dial_delta_deg": out.dial_delta_deg},
                    source="gesture_controller",
                )
                return
            if self.dial_mode == "volume":
                steps = max(1, min(3, int(round(abs(out.dial_delta_deg) / 7.0))))
                vkey = "volume_up" if out.dial_delta_deg > 0 else "volume_down"
                for _ in range(steps):
                    win32_input.press_key(vkey)
                self._record_action(f"VOL {'+' if out.dial_delta_deg > 0 else '-'}{steps}")
            elif self.dial_mode == "tab_scrub":
                self._tab_dial_accum += out.dial_delta_deg
                if self._tab_dial_accum >= 14.0:
                    self._tab_dial_accum = 0.0
                    win32_input.send_hotkey(["ctrl", "tab"])
                    self._record_action("DIAL: NEXT TAB")
                elif self._tab_dial_accum <= -14.0:
                    self._tab_dial_accum = 0.0
                    win32_input.send_hotkey(["ctrl", "shift", "tab"])
                    self._record_action("DIAL: PREV TAB")
            elif self.dial_mode == "media":
                self._media_dial_accum += out.dial_delta_deg
                if self._media_dial_accum >= 16.0:
                    self._media_dial_accum = 0.0
                    win32_input.press_key("media_next")
                    self._record_action("MEDIA: NEXT")
                elif self._media_dial_accum <= -16.0:
                    self._media_dial_accum = 0.0
                    win32_input.press_key("media_prev")
                    self._record_action("MEDIA: PREV")
            elif self.dial_mode == "auto" and app_ctx == "media":
                steps = max(1, min(3, int(round(abs(out.dial_delta_deg) / 7.0))))
                vkey = "volume_up" if out.dial_delta_deg > 0 else "volume_down"
                for _ in range(steps):
                    win32_input.press_key(vkey)
                self._record_action(f"MEDIA VOL {'+' if out.dial_delta_deg > 0 else '-'}{steps}")
            elif self.dial_mode == "auto" and app_ctx == "presentation":
                slide_key = "right" if out.dial_delta_deg > 0 else "left"
                win32_input.press_key(slide_key)
                self._record_action(f"SLIDE {'NEXT' if out.dial_delta_deg > 0 else 'PREV'}")
            else:
                ticks = max(-5, min(5, int(round(out.dial_delta_deg / 7.0)))) or (1 if out.dial_delta_deg > 0 else -1)
                win32_input.smooth_scroll(ticks)
                self._record_action(f"DIAL {out.dial_delta_deg:+.1f}°")
            event_bus.publish("gesture/spatiotemporal", {"mode": "AIR_DIAL_ROTARY", "delta_deg": out.dial_delta_deg, "dial_mode": self.dial_mode, "app_context": app_ctx}, source="gesture_controller")
            return

        if out.state == GestureStateEnum.AIR_GLYPH_RUNE:
            g_dir = out.direction
            if g_dir == "confirm":
                staged = getattr(state_store.snapshot().brain, "staged_proactive_action", None)
                if staged:
                    event_bus.publish("sentinel/flick_confirm", {"staged": staged}, priority=EventPriority.HIGH, source="gesture_controller")
                    self._record_action("RUNE ✓ CONFIRM")
                else:
                    win32_input.press_key("enter")
                    self._record_action("RUNE ✓ ENTER")
            elif g_dir == "undo":
                if app_ctx == "blender":
                    self._fsm._push_blender_shm_cmd(6)
                win32_input.send_hotkey(["ctrl", "z"])
                self._record_action("RUNE Z // UNDO")
            elif g_dir == "maximize":
                if app_ctx == "blender":
                    win32_input.send_hotkey(["ctrl", "space"])
                else:
                    win32_input.send_hotkey(["win", "up"])
                self._record_action("RUNE ^ // MAXIMIZE")
            event_bus.publish("gesture/air_glyph", {"glyph": out.glyph_name, "direction": g_dir, "app_context": app_ctx}, source="gesture_controller")
            return

        if out.state == GestureStateEnum.RING_PINCH_ACTION:
            if app_ctx == "blender":
                self._fsm._push_blender_shm_cmd(5, param_val=0.25)
                win32_input.press_key("e")
                self._record_action("RING // EXTRUDE")
            else:
                win32_input.send_hotkey(["ctrl", "c"])
                self._record_action("RING // COPY")
            event_bus.publish("gesture/spatiotemporal", {"mode": "RING_PINCH_ACTION", "app_context": app_ctx}, source="gesture_controller")
            return

        if out.state == GestureStateEnum.PINKY_PINCH_VOICE:
            self._record_action("PINKY // ULTRON VOICE")
            event_bus.publish(
                "gesture/stark_voice_trigger",
                {"cursor_xy": out.cursor_xy, "source": "pinky_pinch_ptt"},
                priority=EventPriority.HIGH,
                source="gesture_controller",
            )
            return

        if out.state == GestureStateEnum.BIMANUAL_STEERING_6DOF:
            self._record_action(f"6-DOF STEER {out.roll_delta_deg:+.1f}°")
            event_bus.publish(
                "blender/gesture_6dof",
                {"state": "BIMANUAL_STEERING_6DOF", "roll_delta_deg": out.roll_delta_deg, "app_context": app_ctx},
                source="gesture_controller",
            )
            return
        if out.state == GestureStateEnum.WINDOW_GRAB:
            if out.modal_action.startswith("window_snap_") and out.direction in ("left", "right", "up", "down"):
                win32_input.send_hotkey(["win", out.direction])
                self._record_action(f"WIN SNAP {out.direction.upper()}")
                event_bus.publish("gesture/spatiotemporal", {"mode": "WINDOW_GRAB", "direction": out.direction}, source="gesture_controller")
            return
        if out.state == GestureStateEnum.THUMB_COMMAND:
            staged = getattr(state_store.snapshot().brain, "staged_proactive_action", None)
            if out.direction == "up":
                if staged:
                    event_bus.publish("sentinel/flick_confirm", {"staged": staged}, priority=EventPriority.HIGH, source="gesture_controller")
                    self._record_action("PROACTIVE APPROVED")
                else:
                    win32_input.press_key("media_play_pause")
                    self._record_action("MEDIA PLAY/PAUSE")
            elif out.direction == "down":
                if staged:
                    state_store.update_brain(staged_proactive_action=None)
                    self._record_action("ALERT DISMISSED")
                else:
                    win32_input.press_key("volume_mute")
                    self._record_action("AUDIO MUTE")
            event_bus.publish("gesture/spatiotemporal", {"mode": "THUMB_COMMAND", "direction": out.direction}, source="gesture_controller")
            return
        if out.state == GestureStateEnum.BIMANUAL_SPREAD:
            if self.dial_mode == "resize_hud":
                if self._hud is not None and hasattr(self._hud, "queue_gesture_resize"):
                    self._hud.queue_gesture_resize(spread_step=1.0)
                self._record_action("HUD SPREAD +16%")
                event_bus.publish(
                    "gesture/spatiotemporal",
                    {"mode": "RESIZE_HUD", "source": "BIMANUAL_SPREAD"},
                    source="gesture_controller",
                )
                return
            win32_input.send_hotkey(["win", "tab"])
            self._record_action("TASK VIEW")
            event_bus.publish("gesture/spatiotemporal", {"mode": "BIMANUAL_SPREAD"}, source="gesture_controller")
            return
        if out.state == GestureStateEnum.BIMANUAL_L_FRAME and out.lframe_bbox is not None:
            if self._hud is not None and hasattr(self._hud, "set_spatial_selection_box"):
                self._hud.set_spatial_selection_box(out.lframe_bbox, "BIMANUAL_L_FRAME")
            event_bus.publish("gesture/spatiotemporal", {"mode": "BIMANUAL_L_FRAME", "bbox": out.lframe_bbox}, source="gesture_controller")
            now_lf = time.monotonic()
            if (now_lf - self._last_lframe_pub_ts) >= 0.45:
                self._last_lframe_pub_ts = now_lf
                event_bus.publish("gesture/lframe_capture", {"bbox": out.lframe_bbox}, source="gesture_controller")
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

        if out.modal_action == "double_click":
            self._record_action("DOUBLE CLICK")
            event_bus.publish("gesture/double_click", {"xy": out.click_xy or out.cursor_xy}, source="gesture_controller")
        elif out.event == "left_click":
            self._record_action("LEFT CLICK")
        elif out.event == "right_click":
            self._record_action("RIGHT CLICK")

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
                elif self._last_frame_mono > 0.0 and self.inject_os_input:
                    dt_sub = now_mono - self._last_frame_mono
                    if 0.008 <= dt_sub <= 0.040 and (now_mono - self._last_subframe_mono) >= 0.008:
                        interp = self._fsm.predict_interpolated_cursor(dt_sub)
                        if interp is not None and not win32_input.check_user_mouse_override():
                            self._last_subframe_mono = now_mono
                            ix, iy = int(round(interp.cursor_xy[0])), int(round(interp.cursor_xy[1]))
                            if ix > 0 or iy > 0:
                                win32_input.move_mouse_abs(ix, iy)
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
