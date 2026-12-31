"""
Project Ultron STARK-MARK-X v37.0 - Minimal, Freely Resizable Side-Docked Camera HUD
Design & Kernel Invariants:
- 0 MB Idle VRAM: QT_OPENGL=software compatible, pure QPainter over pre-allocated
  QImage(Format_ARGB32_Premultiplied) NumPy BGRA slice at 60 FPS (HUD_UPDATE_INTERVAL_MS = 16).
- Focus & Capture Hygiene: Win32 WS_EX_NOACTIVATE | WS_EX_TOPMOST | WDA_EXCLUDEFROMCAPTURE
  so dragging, resizing, or clicking never steals focus from `last_external_hwnd` or
  pollutes `LiveScreenObserver` OCR frames.
- Camera-Only Minimal Side Dock:
  * 24px Micro-Header Bar (persona accent dot + CAM name + [S][M][L] + [◀/▶] + [⚙] + [–])
  * ~90% Live 320x180 Camera + 21-Point Hand Skeleton Viewport with corner badges & pinch bar
  * Hidden Collapsible Drawer (`[⚙]`) for Dial Mode, Camera Selector, Holo Toggle & Telemetry
- 4 Dynamic Resize Channels:
  1. 8px border & corner drag resizing (`200x120`..`960x540`, `Shift` locks 16:9)
  2. `Ctrl + MouseWheel` smooth +/-8% edge-anchored scaling
  3. `[S]` (`256x144`), `[M]` (`380x214`), `[L]` (`560x315`) presets persisted to config/settings
  4. Hand Gesture Resizing (`AIR_DIAL_ROTARY` & `BIMANUAL_SPREAD` in `RESIZE_HUD` mode)
"""

from __future__ import annotations

import ctypes
import logging
import math
import os
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from PySide6.QtCore import (
    QEasingCurve,
    QEvent,
    QPoint,
    QPointF,
    QRect,
    QRectF,
    Qt,
    QTimer,
    QVariantAnimation,
    Signal,
    Slot,
)
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from automation.win32_input import win32_input
from config.persona import persona
from config.settings import load_gesture_hud_prefs, save_gesture_hud_prefs, settings
from core.state_store import state_store
from vision_gesture.ultron_holo_overlay import (
    STARK_RADIAL_LABELS,
    UltronHoloProjectionOverlay,
    draw_stark_hand_skeleton,
    mode_palette,
)

logger = logging.getLogger("Ultron.UltronGestureHUD")

GWL_EXSTYLE = -20
WS_EX_NOACTIVATE = 0x08000000
WS_EX_TOPMOST = 0x00000008
WS_EX_TOOLWINDOW = 0x00000080
WDA_EXCLUDEFROMCAPTURE = 0x00000011
HWND_TOPMOST = -1
SWP_NOSIZE = 0x0001
SWP_NOMOVE = 0x0002
SWP_NOACTIVATE = 0x0010

HUD_SIZE_PRESETS: Dict[str, Tuple[int, int]] = {
    "S": (256, 144),
    "M": (380, 214),
    "L": (560, 315),
}
RESIZE_BORDER_PX = 8
HEADER_HEIGHT_PX = 24
EDGE_TAB_W = 28
EDGE_TAB_H = 112
DOCK_MARGIN_X = 10
DOCK_MARGIN_Y = 56
ASPECT_16_9 = 16.0 / 9.0

_COINIT_TLS = threading.local()


def _ensure_worker_com() -> None:
    if sys.platform != "win32" or getattr(_COINIT_TLS, "done", False):
        return
    try:
        ctypes.windll.ole32.CoInitializeEx(None, 0)
    except Exception:
        pass
    _COINIT_TLS.done = True


def _resolve_persona_accent() -> Tuple[bool, QColor, QColor, str]:
    """Returns `(is_ai, primary_accent, secondary_accent, persona_brand)` without blocking."""
    raw_persona = ""
    try:
        raw_persona = str(getattr(state_store.snapshot().brain, "active_persona", "") or "")
    except Exception:
        raw_persona = ""
    if not raw_persona:
        raw_persona = str(getattr(persona, "active_persona", "ultron") or "ultron")
    low = raw_persona.strip().lower()
    if low in ("anime_girl", "ai", "ai_hoshino", "aiko", "girl"):
        # AI HOSHINO Neon Pink
        return True, QColor(255, 77, 166), QColor(255, 168, 218), "AI HOSHINO"
    # ULTRON Tactical Gold + Cyan
    return False, QColor(255, 184, 48), QColor(0, 229, 255), "ULTRON"


def _clamp_hud_size(
    width: int,
    height: int,
    *,
    lock_aspect: bool = False,
    drive_by: str = "width",
) -> Tuple[int, int]:
    """Clamps `(width, height)` cleanly inside configured `[min..max]` bounds with optional 16:9 lock."""
    min_w = int(getattr(settings, "GESTURE_HUD_MIN_WIDTH", 200))
    min_h = int(getattr(settings, "GESTURE_HUD_MIN_HEIGHT", 120))
    max_w = int(getattr(settings, "GESTURE_HUD_MAX_WIDTH", 960))
    max_h = int(getattr(settings, "GESTURE_HUD_MAX_HEIGHT", 540))

    w = max(min_w, min(max_w, int(width)))
    h = max(min_h, min(max_h, int(height)))
    if lock_aspect:
        if drive_by == "height":
            w = max(min_w, min(max_w, int(round(h * ASPECT_16_9))))
            h = max(min_h, min(max_h, int(round(w / ASPECT_16_9))))
        else:
            h = max(min_h, min(max_h, int(round(w / ASPECT_16_9))))
            w = max(min_w, min(max_w, int(round(h * ASPECT_16_9))))
    return w, h


class _StarkArcHeaderBadge(QWidget):
    """Compact persona-aware rotating Arc Reactor dot painted strictly on CPU."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setFixedSize(18, 18)
        self._phase: float = 0.0
        self._mode: str = "IDLE"
        self._is_ai: bool = False

    def set_state(self, phase: float, mode: str, is_ai: Optional[bool] = None) -> None:
        self._phase = phase
        self._mode = mode
        if is_ai is not None:
            self._is_ai = bool(is_ai)
        self.update()

    def paintEvent(self, _event: Any) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        if self._is_ai:
            c_dot = QColor(255, 77, 166)
            c_ring = QColor(255, 168, 218)
        else:
            c_dot = QColor(255, 184, 48)
            c_ring = QColor(0, 229, 255)
        c = QPointF(9.0, 9.0)

        p.setBrush(QColor(8, 14, 24, 220))
        p.setPen(QPen(c_ring, 1.2))
        p.drawEllipse(c, 7.5, 7.5)

        p.setPen(QPen(c_dot, 1.5))
        p.drawArc(QRectF(2.5, 2.5, 13.0, 13.0), int(self._phase * 16), 210 * 16)

        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(c_dot if self._mode != "IDLE" else c_ring)
        p.drawEllipse(c, 2.8, 2.8)
        p.end()


class _StarkCameraHoloViewport(QWidget):
    """
    Zero-allocation NumPy ARGB32_Premultiplied camera PiP + 21-point Stark hand skeleton viewport.
    Supports smooth dynamic scaling, pinch ratio gauge, active state badge, and corner resize grips.
    """

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(160, 72)

        # Pre-allocate reusable 320x180 ARGB32_Premultiplied backing QImage & NumPy BGRA view
        self._buf_w: int = 320
        self._buf_h: int = 180
        self._qimg = QImage(self._buf_w, self._buf_h, QImage.Format.Format_ARGB32_Premultiplied)
        self._qimg.fill(0)
        self._bgra_view = self._bind_numpy_view(self._qimg, self._buf_w, self._buf_h)
        self._has_frame: bool = False

        self._telemetry: Dict[str, Any] = {}
        self._phase: float = 0.0
        self._is_ai: bool = False
        self._persona_col: QColor = QColor(255, 184, 48)
        self._font_badge = QFont("Consolas", 8, QFont.Weight.Bold)
        self._font_micro = QFont("Consolas", 7, QFont.Weight.Bold)

    @staticmethod
    def _bind_numpy_view(img: QImage, w: int, h: int) -> np.ndarray:
        ptr = img.bits()
        stride = img.bytesPerLine()
        raw = np.frombuffer(ptr, dtype=np.uint8, count=stride * h)
        return raw.reshape((h, stride // 4, 4))[:, :w, :]

    def ingest_frame(self, frame: Optional[np.ndarray]) -> None:
        """Copies 3-ch BGR or 4-ch BGRA camera frame into pre-allocated ARGB32 buffer with 0 heap churn."""
        if frame is None or getattr(frame, "ndim", 0) != 3:
            return
        fh, fw, fc = int(frame.shape[0]), int(frame.shape[1]), int(frame.shape[2])
        if fh <= 0 or fw <= 0 or fc not in (3, 4):
            return
        if fw != self._buf_w or fh != self._buf_h:
            self._buf_w, self._buf_h = fw, fh
            self._qimg = QImage(fw, fh, QImage.Format.Format_ARGB32_Premultiplied)
            self._qimg.fill(0)
            self._bgra_view = self._bind_numpy_view(self._qimg, fw, fh)

        if fc == 4:
            np.copyto(self._bgra_view, frame)
        else:
            np.copyto(self._bgra_view[:, :, :3], frame)
            self._bgra_view[:, :, 3] = 255
        self._has_frame = True
        self.update()

    def set_telemetry(
        self,
        telem: Dict[str, Any],
        phase: float,
        *,
        is_ai: Optional[bool] = None,
        persona_col: Optional[QColor] = None,
    ) -> None:
        self._telemetry = telem
        self._phase = phase
        if is_ai is not None:
            self._is_ai = bool(is_ai)
        if persona_col is not None:
            self._persona_col = persona_col
        self.update()

    def paintEvent(self, _event: Any) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        w, h = float(self.width()), float(self.height())
        t = self._telemetry
        mode = str(t.get("active_gesture") or "IDLE")
        c_main, c_acc, tag = mode_palette(mode)
        if self._is_ai:
            c_acc = self._persona_col

        # Video background rect
        vp_rect = QRectF(1.0, 1.0, max(1.0, w - 2.0), max(1.0, h - 2.0))
        p.setBrush(QColor(5, 10, 18, 240))
        p.setPen(QPen(QColor(c_main.red(), c_main.green(), c_main.blue(), 110), 1.0))
        p.drawRoundedRect(vp_rect, 5.0, 5.0)

        clip_path = QPainterPath()
        clip_path.addRoundedRect(vp_rect.adjusted(1.0, 1.0, -1.0, -1.0), 4.0, 4.0)
        p.save()
        p.setClipPath(clip_path)

        if self._has_frame:
            # Aspect-fill centered crop of 320x180 SHM image cleanly inside resized viewport
            src_w, src_h = float(self._buf_w), float(self._buf_h)
            scale = max(vp_rect.width() / max(1.0, src_w), vp_rect.height() / max(1.0, src_h))
            draw_w, draw_h = src_w * scale, src_h * scale
            dx = vp_rect.left() + 0.5 * (vp_rect.width() - draw_w)
            dy = vp_rect.top() + 0.5 * (vp_rect.height() - draw_h)
            p.drawImage(QRectF(dx, dy, draw_w, draw_h), self._qimg)
        else:
            # Subtle tactical standby grid so HUD stays informative prior to camera stream start
            p.setPen(QPen(QColor(c_main.red(), c_main.green(), c_main.blue(), 22), 1.0))
            step = 24.0
            gx = step
            while gx < w:
                p.drawLine(QPointF(gx, 0.0), QPointF(gx, h))
                gx += step
            gy = step
            while gy < h:
                p.drawLine(QPointF(0.0, gy), QPointF(w, gy))
                gy += step
            p.setFont(self._font_micro)
            p.setPen(QColor(115, 165, 195, 175))
            p.drawText(vp_rect, Qt.AlignmentFlag.AlignCenter, "CAMERA STANDBY // 320x180 SHM")

        # Subtle ROI box (0.15..0.85 normalized interaction frame)
        roi = QRectF(w * 0.15, h * 0.15, w * 0.70, h * 0.70)
        roi_col = QColor(c_main)
        roi_col.setAlpha(44)
        p.setPen(QPen(roi_col, 1.0, Qt.PenStyle.DashLine))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRect(roi)

        # Dual-hand 21-point Stark skeletal wireframe overlay
        hands = t.get("hands") or []
        handedness = t.get("handedness") or []
        for idx, pts in enumerate(hands[:2]):
            is_right = (handedness[idx] == 1) if idx < len(handedness) else (idx == 0)
            draw_stark_hand_skeleton(
                p,
                pts,
                vp_rect,
                is_right=is_right,
                roi_map=False,
                primary=self._persona_col if (self._is_ai and is_right) else (c_main if is_right else QColor(80, 255, 182)),
                accent=c_acc,
            )

        # Vertical Pinch Ratio gauge along right edge
        pinch_ratio = float(t.get("pinch_ratio", 1.0))
        force = max(0.0, min(1.0, 1.0 - (pinch_ratio - 0.24) / 0.55))
        bar_h = max(20.0, h - 28.0)
        bx = w - 9.0
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(10, 18, 30, 185))
        p.drawRoundedRect(QRectF(bx, 14.0, 4.0, bar_h), 2.0, 2.0)
        if force > 0.02:
            fill_h = bar_h * force
            p.setBrush(c_acc if force > 0.6 else c_main)
            p.drawRoundedRect(QRectF(bx, 14.0 + (bar_h - fill_h), 4.0, fill_h), 2.0, 2.0)

        # Optical corner brackets inside video frame
        p.setPen(QPen(c_main, 1.6))
        b = min(12.0, max(6.0, min(w, h) * 0.08))
        for x0, y0, sx, sy in ((4, 4, 1, 1), (w - 4, 4, -1, 1), (4, h - 4, 1, -1), (w - 4, h - 4, -1, -1)):
            p.drawLine(QPointF(x0, y0), QPointF(x0 + sx * b, y0))
            p.drawLine(QPointF(x0, y0), QPointF(x0, y0 + sy * b))

        # Top-left clean GestureStateEnum + FPS badge pill
        fps_i = int(round(float(t.get("fps", 0.0) or 0.0)))
        badge_txt = f"{mode} · {fps_i} FPS" if mode != "IDLE" else f"{tag} · {fps_i} FPS"
        p.setFont(self._font_badge)
        fm = p.fontMetrics()
        bw = min(w - 26.0, float(fm.horizontalAdvance(badge_txt)) + 12.0)
        pill_r = QRectF(7.0, 6.0, bw, 17.0)
        p.setBrush(QColor(6, 12, 22, 195))
        p.setPen(QPen(QColor(c_acc.red(), c_acc.green(), c_acc.blue(), 170), 1.0))
        p.drawRoundedRect(pill_r, 4.0, 4.0)
        p.setPen(c_acc)
        p.drawText(pill_r, Qt.AlignmentFlag.AlignCenter, badge_txt)

        # Bottom-left contextual status pill (RESIZE_HUD / CLUTCH / GLYPH / EXEC)
        dial_mode = str(t.get("dial_mode") or "auto").lower()
        action_lbl = str(t.get("last_action_label") or "").strip()
        glyph_name = str(t.get("glyph_name") or "").strip()
        clutch_active = bool(t.get("clutch_active", False))
        if clutch_active:
            bottom_txt = "CLUTCH PAUSED // RECENTER HAND"
        elif glyph_name and mode == "AIR_GLYPH_RUNE":
            bottom_txt = f"RUNE >> {glyph_name}"
        elif dial_mode == "resize_hud":
            bottom_txt = "RESIZE_HUD ACTIVE · DIAL / SPREAD"
        elif action_lbl:
            bottom_txt = f">> {action_lbl}"
        else:
            ctx = str(t.get("app_context") or "").upper()
            bottom_txt = f"CTX: {ctx}" if ctx and ctx != "DESKTOP" else ""
        if bottom_txt:
            p.setFont(self._font_micro)
            fm2 = p.fontMetrics()
            btw = min(w - 28.0, float(fm2.horizontalAdvance(bottom_txt)) + 10.0)
            br = QRectF(7.0, h - 22.0, btw, 15.0)
            p.setBrush(QColor(6, 12, 22, 200))
            p.setPen(QPen(QColor(c_main.red(), c_main.green(), c_main.blue(), 150), 1.0))
            p.drawRoundedRect(br, 3.5, 3.5)
            p.setPen(QColor(225, 248, 255))
            p.drawText(br, Qt.AlignmentFlag.AlignCenter, bottom_txt)

        # Subtle bottom corner resize grip notches
        grip_col = QColor(c_acc.red(), c_acc.green(), c_acc.blue(), 145)
        p.setPen(QPen(grip_col, 1.3))
        for off in (4.0, 8.0):
            p.drawLine(QPointF(w - off - 2.0, h - 3.0), QPointF(w - 3.0, h - off - 2.0))
            p.drawLine(QPointF(3.0, h - off - 2.0), QPointF(off + 2.0, h - 3.0))

        p.restore()
        p.end()


class _StarkTelemetryStrip(QWidget):
    """Compact optional telemetry readout bar inside the collapsible settings drawer."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setFixedHeight(28)
        self.setMinimumWidth(200)
        self.resize(360, 28)
        self._telemetry: Dict[str, Any] = {}
        self._font_lbl = QFont("Consolas", 7, QFont.Weight.Bold)

    def set_telemetry(self, telem: Dict[str, Any]) -> None:
        self._telemetry = telem
        self.update()

    def paintEvent(self, _event: Any) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w, h = float(self.width()), float(self.height())
        t = self._telemetry
        mode = str(t.get("active_gesture") or "IDLE")
        c_main, c_acc, _ = mode_palette(mode)

        p.setBrush(QColor(8, 16, 28, 220))
        p.setPen(QPen(QColor(c_main.red(), c_main.green(), c_main.blue(), 110), 1.0))
        p.drawRoundedRect(QRectF(0.5, 0.5, w - 1.0, h - 1.0), 4.0, 4.0)

        pinch_ratio = float(t.get("pinch_ratio", 1.0))
        pinch_pct = int(round(max(0.0, min(1.0, 1.0 - (pinch_ratio - 0.24) / 0.55)) * 100.0))
        dial_deg = float(t.get("dial_deg", 0.0))
        speed = int(round(float(t.get("speed_px_s", 0.0))))
        depth_cm = float(t.get("depth_cm", 0.0))
        app_ctx = str(t.get("app_context") or "desktop").upper()
        r_sec = int(t.get("radial_sector", -1))
        rad_lbl = STARK_RADIAL_LABELS[r_sec] if 0 <= r_sec < len(STARK_RADIAL_LABELS) else app_ctx

        cols = [
            ("PINCH", f"{pinch_pct}%", c_acc if pinch_pct >= 70 else c_main),
            ("DIAL", f"{dial_deg:+.0f}°", c_main),
            ("VEL", f"{speed}px/s", c_main),
            ("DEPTH", f"{depth_cm:.0f}cm" if depth_cm > 0 else "--cm", c_main),
            ("WHEEL" if r_sec >= 0 else "CTX", rad_lbl[:9], c_acc if r_sec >= 0 else QColor(150, 210, 230)),
        ]
        cw = w / len(cols)
        p.setFont(self._font_lbl)
        for i, (k, v, col) in enumerate(cols):
            x0 = i * cw
            if i > 0:
                p.setPen(QPen(QColor(c_main.red(), c_main.green(), c_main.blue(), 55), 1.0))
                p.drawLine(QPointF(x0, 4.0), QPointF(x0, h - 4.0))
            p.setPen(QColor(135, 185, 210))
            p.drawText(QRectF(x0 + 3, 1, cw - 6, 11), Qt.AlignmentFlag.AlignCenter, k)
            p.setPen(col)
            p.drawText(QRectF(x0 + 3, 13, cw - 6, 13), Qt.AlignmentFlag.AlignCenter, v)
        p.end()


class JarvisGestureHUD(QWidget):
    """
    Minimal, freely resizable, edge-docked Camera PiP HUD for Project Ultron STARK-MARK-X.
    Preserves WS_EX_NOACTIVATE | WS_EX_TOPMOST | WDA_EXCLUDEFROMCAPTURE and 0 MB idle VRAM.
    """

    status_note_signal = Signal(str)

    def __init__(
        self,
        preview_reader: Optional[Callable[[], Tuple[int, Optional[np.ndarray]]]] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._preview_reader = preview_reader
        self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="UltronHUDWorker")

        prefs = load_gesture_hud_prefs()
        self._hud_w, self._hud_h = _clamp_hud_size(
            int(prefs.get("width", 380)),
            int(prefs.get("height", 214)),
        )
        side = str(prefs.get("dock_side", "right")).lower()
        self._dock_side: str = side if side in ("left", "right") else "right"
        self._dock_y: int = DOCK_MARGIN_Y

        self._minimized_to_edge: bool = False
        self._drawer_pinned: bool = False
        self._drawer_open: bool = False
        self._hover_open: bool = False
        self._menu_active: bool = False
        self._resizing_edge: str = ""
        self._moving_window: bool = False
        self._drag_start_global: QPoint = QPoint()
        self._drag_start_geo: QRect = QRect()
        self._move_offset: QPoint = QPoint()

        self._last_preview_seq: int = 0
        self._arc_phase: float = 0.0
        self._active_mode_cached: str = "IDLE"
        self._last_cam_name_cached: str = ""
        self._last_persona_is_ai: Optional[bool] = None
        self._capture_excluded_hwnd: int = 0
        self._spatial_bbox: Optional[Tuple[int, int, int, int]] = None
        self._spatial_mode: str = ""
        self._projection_enabled: bool = True
        self._holo_overlay: Optional[UltronHoloProjectionOverlay] = None
        self._current_deck_mode: str = "launcher"
        self._manual_launcher_pinned: bool = False
        self._resize_hud_mode: bool = False
        self._action_buttons: List[QPushButton] = []

        # Thread-safe 60 FPS gesture resize accumulator (written by controller thread, consumed on Qt UI thread)
        self._gesture_resize_lock = threading.Lock()
        self._pending_dial_deg: float = 0.0
        self._pending_spread_step: float = 0.0

        self.last_external_hwnd: int = 0
        self.last_external_exe: str = ""
        self.last_external_title: str = ""

        self._geom_anim: Optional[QVariantAnimation] = None

        self.setWindowTitle("ULTRON // MARK-X CAMERA HUD")
        self.setWindowFlags(
            Qt.WindowType.Tool
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setMouseTracking(True)

        min_w = int(getattr(settings, "GESTURE_HUD_MIN_WIDTH", 200))
        min_h = int(getattr(settings, "GESTURE_HUD_MIN_HEIGHT", 120))
        max_w = int(getattr(settings, "GESTURE_HUD_MAX_WIDTH", 960))
        max_h = int(getattr(settings, "GESTURE_HUD_MAX_HEIGHT", 540))
        self.setMinimumSize(EDGE_TAB_W, min_h)
        self.setMaximumSize(max_w, max_h)
        self._base_min_w = min_w
        self._base_min_h = min_h
        self._base_max_w = max_w
        self._base_max_h = max_h

        self._hover_close_timer = QTimer(self)
        self._hover_close_timer.setSingleShot(True)
        self._hover_close_timer.setInterval(260)
        self._hover_close_timer.timeout.connect(self._on_hover_close_timeout)

        self._build_ui()
        self.resize(self._hud_w, self._hud_h)
        self._sync_preset_pills()
        self._sync_dock_button()
        self._apply_persona_chrome(force=True)
        self.status_note_signal.connect(self._on_status_note)

        self._poll_timer = QTimer(self)
        interval_ms = max(10, int(getattr(settings, "HUD_UPDATE_INTERVAL_MS", 16) or 16))
        self._poll_timer.setInterval(interval_ms)  # Locked 60 FPS CPU paint loop
        self._poll_timer.timeout.connect(self._on_poll_tick)

    def _build_ui(self) -> None:
        self.setStyleSheet(
            "QLabel { color: #e6f7ff; font-family: 'Consolas', 'Segoe UI'; }"
            "QPushButton { background-color: rgba(12, 24, 42, 220); color: #d8f4ff; "
            "border: 1px solid rgba(0, 225, 255, 110); border-radius: 3px; "
            "font-family: 'Consolas', 'Segoe UI'; font-size: 9px; font-weight: 700; padding: 1px 4px; }"
            "QPushButton:hover { background-color: rgba(0, 175, 220, 120); border-color: #ffb830; color: #ffffff; }"
        )
        root = QVBoxLayout(self)
        root.setContentsMargins(3, 2, 3, 3)
        root.setSpacing(1)
        self._root_layout = root

        # 1. Minimized-to-Edge vertical slim tab (hidden until `[–]` clicked)
        self._edge_tab_widget = QFrame(self)
        self._edge_tab_widget.setFixedSize(EDGE_TAB_W - 8, EDGE_TAB_H)
        self._edge_tab_widget.setVisible(False)
        edge_lay = QVBoxLayout(self._edge_tab_widget)
        edge_lay.setContentsMargins(2, 6, 2, 6)
        edge_lay.setSpacing(4)
        self.btn_restore_edge = QPushButton("◀", self._edge_tab_widget)
        self.btn_restore_edge.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_restore_edge.setFixedSize(18, 22)
        self.btn_restore_edge.setToolTip("Expand Camera HUD")
        self.btn_restore_edge.clicked.connect(self.toggle_minimize_to_edge)
        self._lbl_edge_tag = QLabel("CAM", self._edge_tab_widget)
        self._lbl_edge_tag.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._lbl_edge_tag.setStyleSheet("font-size: 8px; font-weight: 800; color: #ffb830;")
        edge_lay.addWidget(self.btn_restore_edge, alignment=Qt.AlignmentFlag.AlignHCenter)
        edge_lay.addStretch(1)
        edge_lay.addWidget(self._lbl_edge_tag, alignment=Qt.AlignmentFlag.AlignHCenter)
        root.addWidget(self._edge_tab_widget, alignment=Qt.AlignmentFlag.AlignCenter)

        # 2. Expanded Container (24px Micro-Header + ~90% Camera Viewport + Optional Collapsible Drawer)
        self._expanded_container = QWidget(self)
        self._expanded_container.setMouseTracking(True)
        exp_lay = QVBoxLayout(self._expanded_container)
        exp_lay.setContentsMargins(0, 0, 0, 0)
        exp_lay.setSpacing(2)

        # 24px Micro-Header Bar
        self._header_bar = QFrame(self._expanded_container)
        self._header_bar.setFixedHeight(HEADER_HEIGHT_PX)
        self._header_bar.setMouseTracking(True)
        hdr = QHBoxLayout(self._header_bar)
        hdr.setContentsMargins(4, 1, 4, 1)
        hdr.setSpacing(3)

        self._arc_badge = _StarkArcHeaderBadge(self._header_bar)
        self.lbl_title = QLabel("ULTRON · CAM: Laptop", self._header_bar)
        self.lbl_title.setStyleSheet("font-size: 9px; font-weight: 800; color: #ffb830;")
        self.lbl_title.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.lbl_title.setMinimumWidth(52)

        self.btn_size_s = QPushButton("S", self._header_bar)
        self.btn_size_m = QPushButton("M", self._header_bar)
        self.btn_size_l = QPushButton("L", self._header_bar)
        for key, btn in (("S", self.btn_size_s), ("M", self.btn_size_m), ("L", self.btn_size_l)):
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            btn.setFixedSize(19, 17)
            btn.setToolTip(f"Snap HUD size preset {key} ({HUD_SIZE_PRESETS[key][0]}x{HUD_SIZE_PRESETS[key][1]})")
            btn.clicked.connect(lambda _c=False, k=key: self.apply_size_preset(k))

        self.btn_dock_side = QPushButton("◀", self._header_bar)
        self.btn_dock_side.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_dock_side.setFixedSize(19, 17)
        self.btn_dock_side.setToolTip("Toggle Dock Side (Left / Right screen edge)")
        self.btn_dock_side.clicked.connect(self.toggle_dock_side)

        self.btn_drawer = QPushButton("⚙", self._header_bar)
        self.btn_drawer.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_drawer.setFixedSize(19, 17)
        self.btn_drawer.setToolTip("Toggle HUD Settings Drawer")
        self.btn_drawer.clicked.connect(self.toggle_drawer)

        self.btn_minimize = QPushButton("–", self._header_bar)
        self.btn_minimize.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_minimize.setFixedSize(19, 17)
        self.btn_minimize.setToolTip("Minimize Camera HUD to screen edge")
        self.btn_minimize.clicked.connect(self.toggle_minimize_to_edge)

        hdr.addWidget(self._arc_badge)
        hdr.addWidget(self.lbl_title, stretch=1)
        hdr.addWidget(self.btn_size_s)
        hdr.addWidget(self.btn_size_m)
        hdr.addWidget(self.btn_size_l)
        hdr.addWidget(self.btn_dock_side)
        hdr.addWidget(self.btn_drawer)
        hdr.addWidget(self.btn_minimize)
        exp_lay.addWidget(self._header_bar)

        # Live Camera + 21-Point Hand Skeleton Viewport (~90% of default widget height)
        self.lbl_preview = _StarkCameraHoloViewport(self._expanded_container)
        exp_lay.addWidget(self.lbl_preview, stretch=1)

        # Optional Collapsible Drawer (hidden by default; revealed via [⚙] or header/edge controls hover)
        self._drawer_widget = QFrame(self._expanded_container)
        self._drawer_widget.setVisible(False)
        self._drawer_widget.setMouseTracking(True)
        drw = QVBoxLayout(self._drawer_widget)
        drw.setContentsMargins(3, 4, 3, 2)
        drw.setSpacing(4)

        row_c1 = QHBoxLayout()
        row_c1.setSpacing(4)
        self.btn_dial_mode = QPushButton("Dial: Auto ▾", self._drawer_widget)
        self.btn_dial_mode.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_dial_mode.setFixedHeight(20)
        self.btn_dial_mode.clicked.connect(self._open_dial_menu)

        self.btn_camera = QPushButton("💻 Laptop ▾", self._drawer_widget)
        self.btn_camera.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_camera.setFixedHeight(20)
        self.btn_camera.setToolTip("Choose which camera device Hand Gestures should use")
        self.btn_camera.clicked.connect(self._open_camera_menu)

        self.btn_projection = QPushButton("Holo: ON", self._drawer_widget)
        self.btn_projection.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_projection.setFixedHeight(20)
        self.btn_projection.clicked.connect(self.toggle_projection_overlay)

        self.btn_resize_hud = QPushButton("Resize: OFF", self._drawer_widget)
        self.btn_resize_hud.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_resize_hud.setFixedHeight(20)
        self.btn_resize_hud.setToolTip("Enable Air-Dial / Bimanual Spread HUD resizing (RESIZE_HUD)")
        self.btn_resize_hud.clicked.connect(self.toggle_resize_hud_mode)

        row_c1.addWidget(self.btn_dial_mode)
        row_c1.addWidget(self.btn_camera)
        row_c1.addWidget(self.btn_projection)
        row_c1.addWidget(self.btn_resize_hud)
        drw.addLayout(row_c1)

        row_info = QHBoxLayout()
        row_info.setSpacing(4)
        self.lbl_target = QLabel("Target: Desktop (Focus-Safe)", self._drawer_widget)
        self.lbl_target.setStyleSheet("font-size: 8.5px; color: #8ecae6;")
        self.lbl_gesture = QLabel("IDLE | 0 FPS", self._drawer_widget)
        self.lbl_gesture.setStyleSheet("font-size: 8.5px; font-weight: 800; color: #ffd166;")
        row_info.addWidget(self.lbl_target, stretch=1)
        row_info.addWidget(self.lbl_gesture)
        drw.addLayout(row_info)

        self._telem_strip = _StarkTelemetryStrip(self._drawer_widget)
        drw.addWidget(self._telem_strip)
        exp_lay.addWidget(self._drawer_widget)

        root.addWidget(self._expanded_container, stretch=1)

        # Install lightweight eventFilter on interior widgets so border/corner drag, hover drawer & Ctrl+Wheel work smoothly
        for child in (
            self._expanded_container,
            self._header_bar,
            self._arc_badge,
            self.lbl_preview,
            self.lbl_title,
            self._drawer_widget,
            self.btn_drawer,
            self.btn_dial_mode,
            self.btn_camera,
            self.btn_projection,
            self.btn_resize_hud,
            self.lbl_target,
            self.lbl_gesture,
            self._telem_strip,
        ):
            child.installEventFilter(self)

        self._action_buttons = [
            self.btn_size_s,
            self.btn_size_m,
            self.btn_size_l,
            self.btn_dock_side,
            self.btn_drawer,
            self.btn_minimize,
        ]
        self._refresh_camera_button_label()

    def paintEvent(self, _event: Any) -> None:
        """Draws chamfered translucent chassis tinted by active persona + gesture mode on CPU."""
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w, h = float(self.width()), float(self.height())
        is_ai, p_pri, p_sec, _ = _resolve_persona_accent()
        c_main, c_acc, _ = mode_palette(self._active_mode_cached)
        edge_col = p_pri if is_ai else c_main
        accent_col = p_sec if is_ai else p_pri

        cut = 9.0 if not self._minimized_to_edge else 7.0
        hull = QPainterPath()
        hull.moveTo(cut, 1.0)
        hull.lineTo(w - cut, 1.0)
        hull.lineTo(w - 1.0, cut)
        hull.lineTo(w - 1.0, h - cut)
        hull.lineTo(w - cut, h - 1.0)
        hull.lineTo(cut, h - 1.0)
        hull.lineTo(1.0, h - cut)
        hull.lineTo(1.0, cut)
        hull.closeSubpath()

        p.setBrush(QColor(6, 11, 20, 232))
        p.setPen(QPen(QColor(edge_col.red(), edge_col.green(), edge_col.blue(), 175), 1.4))
        p.drawPath(hull)

        p.setPen(QPen(accent_col, 1.8))
        p.drawLine(QPointF(cut + 4.0, 2.0), QPointF(min(w - cut - 4.0, cut + 54.0), 2.0))
        p.end()

    # ------------------------------------------------------------------
    # Persona, Camera Label & Settings Drawer Sync
    # ------------------------------------------------------------------

    def _apply_persona_chrome(self, force: bool = False) -> None:
        is_ai, p_pri, _p_sec, brand = _resolve_persona_accent()
        if not force and is_ai == self._last_persona_is_ai:
            return
        self._last_persona_is_ai = is_ai
        col_hex = p_pri.name()
        self.lbl_title.setStyleSheet(f"font-size: 9px; font-weight: 800; color: {col_hex};")
        self._lbl_edge_tag.setStyleSheet(f"font-size: 8px; font-weight: 800; color: {col_hex};")
        self._update_title_text()
        self.update()

    def _update_title_text(self) -> None:
        _is_ai, _p1, _p2, brand = _resolve_persona_accent()
        cam = self._last_cam_name_cached or "Laptop"
        short_cam = cam if len(cam) <= 14 else (cam[:12] + "..")
        self.lbl_title.setText(f"{brand} · CAM: {short_cam}")

    def _drawer_extra_height(self) -> int:
        if not self._drawer_open or self._minimized_to_edge:
            return 0
        self._drawer_widget.ensurePolished()
        sh = int(self._drawer_widget.sizeHint().height())
        return max(74, sh + 4)

    def _sync_preset_pills(self) -> None:
        active_key = ""
        for k, (pw, ph) in HUD_SIZE_PRESETS.items():
            if abs(self._hud_w - pw) <= 4 and abs(self._hud_h - ph) <= 4:
                active_key = k
                break
        for k, btn in (("S", self.btn_size_s), ("M", self.btn_size_m), ("L", self.btn_size_l)):
            if k == active_key:
                btn.setStyleSheet(
                    "QPushButton { background-color: rgba(255, 184, 48, 85); color: #ffffff; "
                    "border: 1px solid #ffb830; border-radius: 3px; font-size: 9px; font-weight: 800; padding: 1px 3px; }"
                )
            else:
                btn.setStyleSheet(
                    "QPushButton { background-color: rgba(12, 24, 42, 210); color: #bfefff; "
                    "border: 1px solid rgba(0, 225, 255, 95); border-radius: 3px; font-size: 9px; font-weight: 700; padding: 1px 3px; }"
                )

    def _sync_dock_button(self) -> None:
        if self._dock_side == "left":
            self.btn_dock_side.setText("▶")
            self.btn_restore_edge.setText("▶")
        else:
            self.btn_dock_side.setText("◀")
            self.btn_restore_edge.setText("◀")

    def set_drawer_open(self, opened: bool, *, pinned: Optional[bool] = None) -> bool:
        if pinned is not None:
            self._drawer_pinned = bool(pinned)
        target_open = bool(opened)
        if target_open == self._drawer_open:
            return self._drawer_open
        self._drawer_open = target_open
        self.setMaximumSize(self._base_max_w, self._base_max_h + (140 if self._drawer_open else 0))
        self._drawer_widget.setVisible(self._drawer_open)
        if not self._minimized_to_edge:
            self._apply_docked_geometry(self._hud_w, self._hud_h, persist=False, animate=False)
        return self._drawer_open

    def toggle_drawer(self) -> bool:
        """Toggles the collapsible HUD settings drawer cleanly."""
        next_open = not self._drawer_open
        return self.set_drawer_open(next_open, pinned=next_open)

    def _on_hover_close_timeout(self) -> None:
        if self._menu_active or self._drawer_pinned or not self._hover_open:
            return
        if self.underMouse() or self._drawer_widget.underMouse() or self.btn_drawer.underMouse():
            return
        self._hover_open = False
        self.set_drawer_open(False)

    # ------------------------------------------------------------------
    # Docked Geometry, Size Presets, Edge Minimize & Freeform Drag Resize
    # ------------------------------------------------------------------

    def _compute_docked_rect(self, width: int, height: int) -> QRect:
        sw, sh = win32_input.get_screen_size()
        sw = max(640, int(sw))
        sh = max(480, int(sh))
        if self._minimized_to_edge:
            tw, th = EDGE_TAB_W, EDGE_TAB_H
            x = DOCK_MARGIN_X // 2 if self._dock_side == "left" else max(4, sw - tw - 4)
            y = max(24, min(sh - th - 24, self._dock_y))
            return QRect(x, y, tw, th)

        extra_h = self._drawer_extra_height()
        total_w = width
        total_h = height + extra_h
        x = DOCK_MARGIN_X if self._dock_side == "left" else max(8, sw - total_w - DOCK_MARGIN_X)
        y = max(16, min(sh - total_h - 16, self._dock_y))
        return QRect(x, y, total_w, total_h)

    def _apply_docked_geometry(
        self,
        cam_w: int,
        cam_h: int,
        *,
        persist: bool = False,
        animate: bool = False,
    ) -> QRect:
        w, h = _clamp_hud_size(cam_w, cam_h)
        self._hud_w = w
        self._hud_h = h
        self._sync_preset_pills()

        target_rect = self._compute_docked_rect(w, h)
        if persist:
            save_gesture_hud_prefs(w, h, self._dock_side)

        if self._geom_anim is not None:
            try:
                self._geom_anim.stop()
            except Exception:
                pass
            self._geom_anim = None

        use_anim = bool(
            animate
            and self.isVisible()
            and os.environ.get("QT_QPA_PLATFORM", "").lower() != "offscreen"
        )
        if use_anim:
            start_rect = self.geometry()
            anim = QVariantAnimation(self)
            anim.setDuration(135)
            anim.setEasingCurve(QEasingCurve.Type.InOutCubic)
            anim.setStartValue(start_rect)
            anim.setEndValue(target_rect)
            anim.valueChanged.connect(lambda rect: self.setGeometry(rect))
            anim.start()
            self._geom_anim = anim
        else:
            self.setGeometry(target_rect)
        return target_rect

    def apply_size_preset(self, preset: str, *, animate: Optional[bool] = None, persist: bool = True) -> Tuple[int, int]:
        """Applies size preset `[S]` (256x144), `[M]` (380x214), or `[L]` (560x315) & persists to settings."""
        key = str(preset or "M").strip().upper()
        if key not in HUD_SIZE_PRESETS:
            key = "M"
        if self._minimized_to_edge:
            self.toggle_minimize_to_edge()
        tw, th = HUD_SIZE_PRESETS[key]
        should_anim = (os.environ.get("QT_QPA_PLATFORM", "").lower() != "offscreen") if animate is None else bool(animate)
        self._apply_docked_geometry(tw, th, persist=persist, animate=should_anim)
        self.status_note_signal.emit(f"HUD Preset [{key}] {tw}x{th}")
        return tw, th

    def toggle_dock_side(self, side: Optional[str] = None) -> str:
        """Switches docking edge between `'right'` and `'left'` cleanly without stealing focus."""
        if side is not None and str(side).lower() in ("left", "right"):
            self._dock_side = str(side).lower()
        else:
            self._dock_side = "left" if self._dock_side == "right" else "right"
        self._sync_dock_button()
        self._apply_docked_geometry(self._hud_w, self._hud_h, persist=True, animate=False)
        return self._dock_side

    def toggle_minimize_to_edge(self) -> bool:
        """Collapses HUD to slim vertical edge tab or expands back to saved size."""
        self._minimized_to_edge = not self._minimized_to_edge
        if self._minimized_to_edge:
            self.setMinimumSize(EDGE_TAB_W, EDGE_TAB_H)
            self._expanded_container.setVisible(False)
            self._edge_tab_widget.setVisible(True)
        else:
            self.setMinimumSize(self._base_min_w, self._base_min_h)
            self._edge_tab_widget.setVisible(False)
            self._expanded_container.setVisible(True)
        self._sync_dock_button()
        self._apply_docked_geometry(self._hud_w, self._hud_h, persist=False, animate=False)
        return self._minimized_to_edge

    # ------------------------------------------------------------------
    # 4-Way Dynamic Resizing: Drag Edges/Corners, Ctrl+Wheel, Gesture
    # ------------------------------------------------------------------

    @staticmethod
    def _hit_test_edge_in_rect(pos: QPoint, rect: QRect, border: int = RESIZE_BORDER_PX) -> str:
        x, y = int(pos.x()), int(pos.y())
        left = x <= rect.left() + border
        right = x >= rect.right() - border
        top = y <= rect.top() + border
        bottom = y >= rect.bottom() - border
        code = ""
        if top:
            code += "T"
        elif bottom:
            code += "B"
        if left:
            code += "L"
        elif right:
            code += "R"
        return code

    @staticmethod
    def _cursor_for_edge(edge: str) -> Qt.CursorShape:
        if edge in ("TL", "BR"):
            return Qt.CursorShape.SizeFDiagCursor
        if edge in ("TR", "BL"):
            return Qt.CursorShape.SizeBDiagCursor
        if edge in ("L", "R"):
            return Qt.CursorShape.SizeHorCursor
        if edge in ("T", "B"):
            return Qt.CursorShape.SizeVerCursor
        return Qt.CursorShape.ArrowCursor

    def eventFilter(self, watched: Any, event: QEvent) -> bool:
        et = event.type()
        drawer_zone = (
            self.btn_drawer,
            self._drawer_widget,
            self.btn_dial_mode,
            self.btn_camera,
            self.btn_projection,
            self.btn_resize_hud,
            self.lbl_target,
            self.lbl_gesture,
            self._telem_strip,
        )
        if watched in (
            self._expanded_container,
            self._header_bar,
            self._arc_badge,
            self.lbl_preview,
            self.lbl_title,
        ) + drawer_zone:
            if et == QEvent.Type.Enter and watched in drawer_zone:
                self._hover_close_timer.stop()
                if watched == self.btn_drawer and not self._drawer_open and not self._drawer_pinned:
                    self._hover_open = True
                    self.set_drawer_open(True)
            elif et == QEvent.Type.Leave and not self._drawer_pinned and self._hover_open:
                self._hover_close_timer.start()
            elif et == QEvent.Type.MouseButtonPress and not self._minimized_to_edge:
                local_pos = self.mapFromGlobal(event.globalPosition().toPoint())
                edge = self._hit_test_edge_in_rect(local_pos, self.rect())
                if edge:
                    self._begin_drag_resize(edge, event.globalPosition().toPoint())
                    return True
                if watched in (self._header_bar, self.lbl_title, self._arc_badge) and event.button() == Qt.MouseButton.LeftButton:
                    self._begin_drag_move(event.globalPosition().toPoint())
                    return True
            elif et == QEvent.Type.MouseMove:
                local_pos = self.mapFromGlobal(event.globalPosition().toPoint())
                if self._resizing_edge:
                    self._step_drag_resize(event.globalPosition().toPoint(), bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier))
                    return True
                if self._moving_window:
                    self._step_drag_move(event.globalPosition().toPoint())
                    return True
                edge = "" if self._minimized_to_edge else self._hit_test_edge_in_rect(local_pos, self.rect())
                self.setCursor(self._cursor_for_edge(edge))
            elif et == QEvent.Type.MouseButtonRelease:
                if self._resizing_edge or self._moving_window:
                    self._end_drag()
                    return True
        return super().eventFilter(watched, event)

    def _begin_drag_resize(self, edge: str, global_pt: QPoint) -> None:
        self._resizing_edge = edge
        self._moving_window = False
        self._drag_start_global = QPoint(global_pt)
        self._drag_start_geo = QRect(self.geometry())
        self.ensure_noactivate_exstyle()

    def _begin_drag_move(self, global_pt: QPoint) -> None:
        self._moving_window = True
        self._resizing_edge = ""
        self._move_offset = global_pt - self.frameGeometry().topLeft()
        self.ensure_noactivate_exstyle()

    def _step_drag_resize(self, global_pt: QPoint, lock_16_9: bool) -> None:
        dx = int(global_pt.x() - self._drag_start_global.x())
        dy = int(global_pt.y() - self._drag_start_global.y())
        g0 = self._drag_start_geo
        extra_h = self._drawer_extra_height()

        left, top, right, bottom = g0.left(), g0.top(), g0.right(), g0.bottom()
        if "L" in self._resizing_edge:
            left = g0.left() + dx
        if "R" in self._resizing_edge:
            right = g0.right() + dx
        if "T" in self._resizing_edge:
            top = g0.top() + dy
        if "B" in self._resizing_edge:
            bottom = g0.bottom() + dy

        raw_w = right - left + 1
        raw_h = (bottom - top + 1) - extra_h
        drive = "height" if self._resizing_edge in ("T", "B") else "width"
        new_w, new_h = _clamp_hud_size(raw_w, raw_h, lock_aspect=lock_16_9, drive_by=drive)

        total_h = new_h + extra_h
        if "L" in self._resizing_edge:
            new_left = right - new_w + 1
        else:
            new_left = left

        if "T" in self._resizing_edge:
            new_top = bottom - total_h + 1
        else:
            new_top = top

        self._hud_w = new_w
        self._hud_h = new_h
        self._dock_y = new_top
        self._sync_preset_pills()
        self.setGeometry(new_left, new_top, new_w, total_h)

    def _step_drag_move(self, global_pt: QPoint) -> None:
        sw, sh = win32_input.get_screen_size()
        nx = max(0, min(max(0, sw - self.width()), int(global_pt.x() - self._move_offset.x())))
        ny = max(0, min(max(0, sh - self.height()), int(global_pt.y() - self._move_offset.y())))
        self._dock_y = ny
        self._dock_side = "left" if (nx + self.width() * 0.5) < (sw * 0.5) else "right"
        self._sync_dock_button()
        self.move(nx, ny)

    def _end_drag(self) -> None:
        was_resizing = bool(self._resizing_edge)
        was_moving = bool(self._moving_window)
        self._resizing_edge = ""
        self._moving_window = False
        self.setCursor(Qt.CursorShape.ArrowCursor)
        if was_resizing or was_moving:
            save_gesture_hud_prefs(self._hud_w, self._hud_h, self._dock_side)

    def mousePressEvent(self, event: Any) -> None:
        if event.button() == Qt.MouseButton.LeftButton and not self._minimized_to_edge:
            edge = self._hit_test_edge_in_rect(event.position().toPoint(), self.rect())
            if edge:
                self._begin_drag_resize(edge, event.globalPosition().toPoint())
                event.accept()
                return
            if event.position().toPoint().y() <= HEADER_HEIGHT_PX + 6:
                self._begin_drag_move(event.globalPosition().toPoint())
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: Any) -> None:
        if self._resizing_edge:
            self._step_drag_resize(
                event.globalPosition().toPoint(),
                bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier),
            )
            event.accept()
            return
        if self._moving_window:
            self._step_drag_move(event.globalPosition().toPoint())
            event.accept()
            return
        edge = "" if self._minimized_to_edge else self._hit_test_edge_in_rect(event.position().toPoint(), self.rect())
        self.setCursor(self._cursor_for_edge(edge))
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: Any) -> None:
        if self._resizing_edge or self._moving_window:
            self._end_drag()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def wheelEvent(self, event: Any) -> None:
        """`Ctrl + MouseWheel` scales HUD width/height cleanly by +-8% per notch anchored to dock side."""
        if (event.modifiers() & Qt.KeyboardModifier.ControlModifier) and not self._minimized_to_edge:
            delta_y = float(event.angleDelta().y())
            if delta_y != 0.0:
                notches = delta_y / 120.0
                factor = (1.08 ** notches) if notches >= 0.0 else (0.92 ** (-notches))
                cand_w = int(round(self._hud_w * factor))
                cand_h = int(round(self._hud_h * factor))
                if delta_y > 0 and cand_w == self._hud_w and self._hud_w < int(getattr(settings, "GESTURE_HUD_MAX_WIDTH", 960)):
                    cand_w += 2
                    cand_h = int(round(cand_w / ASPECT_16_9))
                elif delta_y < 0 and cand_w == self._hud_w and self._hud_w > int(getattr(settings, "GESTURE_HUD_MIN_WIDTH", 200)):
                    cand_w -= 2
                    cand_h = int(round(cand_w / ASPECT_16_9))
                self._apply_docked_geometry(cand_w, cand_h, persist=True, animate=False)
                event.accept()
                return
        super().wheelEvent(event)

    # Hand Gesture Resizing API (thread-safe queue -> 60 FPS UI drain)
    def toggle_resize_hud_mode(self) -> bool:
        target = "auto" if self._resize_hud_mode else "resize_hud"
        self._select_dial_mode(target)
        return self._resize_hud_mode

    def queue_gesture_resize(self, *, dial_delta_deg: float = 0.0, spread_step: float = 0.0) -> None:
        """Queues gesture resize deltas safely from background tracker thread for 60 FPS UI application."""
        with self._gesture_resize_lock:
            self._pending_dial_deg += float(dial_delta_deg)
            self._pending_spread_step += float(spread_step)

    def apply_gesture_resize(self, *, dial_delta_deg: float = 0.0, spread_step: float = 0.0) -> Tuple[int, int]:
        """Applies `AIR_DIAL_ROTARY` / `BIMANUAL_SPREAD` resize delta strictly on the Qt UI thread."""
        if self._minimized_to_edge:
            return self._hud_w, self._hud_h
        delta_w = float(dial_delta_deg) * 2.4 + float(spread_step) * 56.0
        if abs(delta_w) < 0.5:
            return self._hud_w, self._hud_h
        new_w = int(round(self._hud_w + delta_w))
        clamped_w, clamped_h = _clamp_hud_size(new_w, int(round(new_w / ASPECT_16_9)), lock_aspect=True, drive_by="width")
        self._apply_docked_geometry(clamped_w, clamped_h, persist=True, animate=False)
        return clamped_w, clamped_h

    def _drain_gesture_resize(self) -> None:
        with self._gesture_resize_lock:
            d_deg = self._pending_dial_deg
            s_step = self._pending_spread_step
            self._pending_dial_deg = 0.0
            self._pending_spread_step = 0.0
        if abs(d_deg) >= 0.2 or abs(s_step) >= 0.05:
            self.apply_gesture_resize(dial_delta_deg=d_deg, spread_step=s_step)

    # ------------------------------------------------------------------
    # Win32 Focus-Safe & WDA_EXCLUDEFROMCAPTURE Hygiene
    # ------------------------------------------------------------------

    def ensure_noactivate_exstyle(self) -> None:
        """Enforces `WS_EX_NOACTIVATE | WS_EX_TOPMOST` + `WDA_EXCLUDEFROMCAPTURE` without stealing focus."""
        if sys.platform != "win32":
            return
        try:
            hwnd = int(self.winId())
            if not hwnd:
                return
            user32 = ctypes.windll.user32
            ex_style = int(user32.GetWindowLongW(hwnd, GWL_EXSTYLE))
            new_style = ex_style | WS_EX_NOACTIVATE | WS_EX_TOPMOST | WS_EX_TOOLWINDOW
            if new_style != ex_style:
                user32.SetWindowLongW(hwnd, GWL_EXSTYLE, new_style)
                user32.SetWindowPos(hwnd, HWND_TOPMOST, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE)
            if self._capture_excluded_hwnd != hwnd:
                if user32.SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE):
                    self._capture_excluded_hwnd = hwnd
        except Exception as exc:
            logger.debug("ensure_noactivate_exstyle note: %s", exc)

    def showEvent(self, event: Any) -> None:
        super().showEvent(event)
        self._apply_docked_geometry(self._hud_w, self._hud_h, persist=False, animate=False)
        self.ensure_noactivate_exstyle()
        if self._projection_enabled and os.environ.get("QT_QPA_PLATFORM", "").lower() != "offscreen":
            ov = self.get_holo_overlay()
            ov.show()
            ov.ensure_transparent_overlay_exstyle()
        if not self._poll_timer.isActive():
            self._poll_timer.start()

    def hideEvent(self, event: Any) -> None:
        if self._poll_timer.isActive():
            self._poll_timer.stop()
        if self._holo_overlay is not None:
            self._holo_overlay.hide()
        super().hideEvent(event)

    def show_hud(self) -> None:
        self.show()
        self._apply_docked_geometry(self._hud_w, self._hud_h, persist=False, animate=False)
        self.ensure_noactivate_exstyle()
        if self._projection_enabled and os.environ.get("QT_QPA_PLATFORM", "").lower() != "offscreen":
            ov = self.get_holo_overlay()
            ov.show()
            ov.ensure_transparent_overlay_exstyle()
        if not self._poll_timer.isActive():
            self._poll_timer.start()

    def set_preview_reader(self, reader: Optional[Callable[[], Tuple[int, Optional[np.ndarray]]]]) -> None:
        self._preview_reader = reader

    # ------------------------------------------------------------------
    # Holo Overlay, Foreground Context, Spatial Snap & Drawer Actions
    # ------------------------------------------------------------------

    def get_holo_overlay(self) -> UltronHoloProjectionOverlay:
        if self._holo_overlay is None:
            self._holo_overlay = UltronHoloProjectionOverlay()
        return self._holo_overlay

    def toggle_projection_overlay(self) -> bool:
        self._projection_enabled = not self._projection_enabled
        self.btn_projection.setText("Holo: ON" if self._projection_enabled else "Holo: OFF")
        if self._projection_enabled and self.isVisible() and os.environ.get("QT_QPA_PLATFORM", "").lower() != "offscreen":
            ov = self.get_holo_overlay()
            ov.show()
            ov.ensure_transparent_overlay_exstyle()
        elif self._holo_overlay is not None:
            self._holo_overlay.hide()
        return self._projection_enabled

    def update_foreground_context(self) -> None:
        """Tracks `last_external_hwnd` whenever a non-Ultron app has focus without altering camera layout."""
        fg = win32_input.get_foreground_info()
        hwnd = int(fg.get("hwnd") or 0)
        pid = int(fg.get("pid") or 0)
        exe = str(fg.get("exe") or "").strip()
        title = str(fg.get("title") or "").strip()

        self_hwnd = int(self.winId()) if self.isVisible() else 0
        ov_hwnd = int(self._holo_overlay.winId()) if (self._holo_overlay is not None and self._holo_overlay.isVisible()) else 0
        if hwnd and pid != os.getpid() and hwnd != self_hwnd and hwnd != ov_hwnd:
            self.last_external_hwnd = hwnd
            self.last_external_exe = exe
            self.last_external_title = title

        self._current_deck_mode = self._classify_deck_mode(self.last_external_exe, self.last_external_title)
        tgt_name = self.last_external_exe or self.last_external_title or "Desktop"
        self.lbl_target.setText(f"Target: {tgt_name[:30]} ({self.last_external_hwnd})")

    @staticmethod
    def _classify_deck_mode(exe: str, title: str) -> str:
        low = f"{exe} {title}".lower()
        if "blender" in low:
            return "blender"
        if any(k in low for k in ("msedge", "edge", "chrome", "firefox", "winword", "word", "excel", "powerpnt", "notepad", "code")):
            return "edge_office"
        return "launcher"

    def toggle_mode(self) -> None:
        """Cycles RESIZE_HUD mode cleanly for callers binding a single mode toggle."""
        self.toggle_resize_hud_mode()

    def get_card_rects_screen(self) -> List[Tuple[int, int, int, int]]:
        """Returns screen-space bounding boxes `(x1, y1, x2, y2)` of visible HUD buttons for magnetic snap."""
        if not self.isVisible():
            return []
        rects: List[Tuple[int, int, int, int]] = []
        candidates = list(self._action_buttons)
        if self._drawer_open:
            candidates.extend([self.btn_dial_mode, self.btn_camera, self.btn_projection, self.btn_resize_hud])
        for btn in candidates:
            if not btn.isVisible():
                continue
            tl = btn.mapToGlobal(btn.rect().topLeft())
            rects.append((int(tl.x()), int(tl.y()), int(tl.x() + btn.width()), int(tl.y() + btn.height())))
        return rects

    @staticmethod
    def compute_magnetic_snap(
        cursor_x: float,
        cursor_y: float,
        speed_px_s: float,
        card_rects: List[Tuple[int, int, int, int]],
        snap_radius: float = 35.0,
        max_speed: float = 280.0,
    ) -> Tuple[float, float, bool]:
        """Hull-Gated Magnetic Snap: snaps smoothly to nearest HUD pill center within 35px & <280 px/s."""
        if speed_px_s >= max_speed or not card_rects:
            return float(cursor_x), float(cursor_y), False

        best_dist = snap_radius + 1.0
        best_center: Optional[Tuple[float, float]] = None
        for x1, y1, x2, y2 in card_rects:
            clamped_x = max(x1, min(x2, cursor_x))
            clamped_y = max(y1, min(y2, cursor_y))
            edge_dist = math.hypot(cursor_x - clamped_x, cursor_y - clamped_y)
            if edge_dist <= snap_radius and edge_dist < best_dist:
                best_dist = edge_dist
                best_center = (0.5 * (x1 + x2), 0.5 * (y1 + y2))

        if best_center is not None:
            return best_center[0], best_center[1], True
        return float(cursor_x), float(cursor_y), False

    def snap_cursor_if_near(self, cursor_x: float, cursor_y: float, speed_px_s: float) -> Tuple[float, float]:
        nx, ny, _ = self.compute_magnetic_snap(cursor_x, cursor_y, speed_px_s, self.get_card_rects_screen())
        return nx, ny

    def dispatch_action(self, spec: Dict[str, Any]) -> None:
        target_hwnd = int(self.last_external_hwnd or 0)
        self._executor.submit(self._run_action_worker, spec, target_hwnd)

    def _run_action_worker(self, spec: Dict[str, Any], target_hwnd: int) -> None:
        _ensure_worker_com()
        kind = str(spec.get("kind", "")).lower()
        try:
            if kind == "launch_or_focus":
                q = str(spec.get("query", ""))
                cmd = str(spec.get("cmd", ""))
                hwnd = win32_input.find_window_by_title_or_exe(q)
                if hwnd:
                    win32_input.focus_window(hwnd)
                    self.status_note_signal.emit(f"Focused {q}")
                elif cmd:
                    subprocess.Popen([cmd], shell=False)
                    self.status_note_signal.emit(f"Launched {q}")
                return

            keys_list = [str(k).lower() for k in spec.get("keys", [])]
            is_global_os = ("win" in keys_list) or str(spec.get("key", "")).lower().startswith(("volume_", "media_"))
            if target_hwnd and not is_global_os:
                win32_input.focus_window(target_hwnd)

            if kind == "hotkey":
                win32_input.send_hotkey([str(k) for k in spec.get("keys", [])])
            elif kind == "key":
                win32_input.press_key(str(spec.get("key", "")))
        except Exception as exc:
            logger.debug("HUD worker action error (%s): %s", kind, exc)

    @Slot(str)
    def _on_status_note(self, text: str) -> None:
        self.lbl_target.setText(text[:48])

    def set_spatial_selection_box(self, bbox: Optional[Tuple[int, int, int, int]], mode: str = "") -> None:
        self._spatial_bbox = bbox
        self._spatial_mode = mode
        if self._holo_overlay is not None:
            key = "lasso_bbox" if "LASSO" in mode.upper() or "CIRCLE" in mode.upper() else "lframe_bbox"
            self._holo_overlay.update_telemetry({key: bbox})
        if bbox and len(bbox) == 4:
            w = max(0, int(bbox[2]) - int(bbox[0]))
            h = max(0, int(bbox[3]) - int(bbox[1]))
            self.status_note_signal.emit(f"{mode or 'BOX'} ({w}x{h}) @ ({bbox[0]},{bbox[1]})")

    def _select_dial_mode(self, mode: str) -> None:
        try:
            from vision_gesture.gesture_controller import gesture_controller_manager

            chosen = gesture_controller_manager.set_dial_mode(mode)
            self._resize_hud_mode = chosen == "resize_hud"
            self.btn_dial_mode.setText(f"Dial: {chosen.replace('_', ' ').title()} ▾")
            self.btn_resize_hud.setText("Resize: ON" if self._resize_hud_mode else "Resize: OFF")
            self.status_note_signal.emit(f"Air-Dial -> {chosen.upper()}")
        except Exception as exc:
            logger.debug("Dial mode switch note: %s", exc)

    def _open_dial_menu(self) -> None:
        from vision_gesture.gesture_controller import gesture_controller_manager

        menu = QMenu(self)
        menu.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        menu.setStyleSheet(
            "QMenu { background-color: #081220; color: #e2f6ff; border: 1px solid #00f0ff; font-size: 11px; }"
            "QMenu::item { padding: 5px 14px; }"
            "QMenu::item:selected { background-color: rgba(0, 195, 235, 110); }"
        )
        cur = getattr(gesture_controller_manager, "dial_mode", "auto")
        for key, label in (
            ("auto", "Auto (App Smart)"),
            ("volume", "Master Volume (+/-)"),
            ("scroll", "Smooth Scroll"),
            ("tab_scrub", "Browser Tab Scrub"),
            ("media", "Media Track Skip"),
            ("blender_3d", "Blender 3D Modifier"),
            ("resize_hud", "Resize HUD (Dial/Spread)"),
        ):
            mark = "✓ " if cur == key else ""
            act = menu.addAction(f"{mark}{label}")
            act.triggered.connect(lambda _c=False, m=key: self._select_dial_mode(m))
        pos = self.btn_dial_mode.mapToGlobal(self.btn_dial_mode.rect().bottomLeft())
        self._menu_active = True
        menu.aboutToHide.connect(lambda: setattr(self, "_menu_active", False))
        menu.popup(pos)

    def _refresh_camera_button_label(self) -> None:
        try:
            from vision_gesture.gesture_controller import gesture_controller_manager

            info = gesture_controller_manager.get_camera_selection()
            name = str(info.get("name") or "Laptop")
            self._last_cam_name_cached = name
            short = name if len(name) <= 18 else (name[:16] + "..")
            prefix = "📱" if info.get("is_virtual_or_phone") else "💻"
            self.btn_camera.setText(f"{prefix} {short} ▾")
        except Exception:
            self._last_cam_name_cached = "Laptop"
            self.btn_camera.setText("💻 Laptop ▾")
        self._update_title_text()

    def _select_hud_camera(self, selector: str) -> None:
        try:
            from vision_gesture.gesture_controller import gesture_controller_manager

            info = gesture_controller_manager.set_camera(selector, restart_if_running=True)
            self._refresh_camera_button_label()
            self.status_note_signal.emit(f"Camera -> [{info.get('index', 0)}] {info.get('name', selector)}")
        except Exception as exc:
            logger.debug("HUD camera switch error: %s", exc)

    def _open_camera_menu(self) -> None:
        from vision.camera_registry import AUTO_LAPTOP_SELECTOR, enumerate_camera_devices, load_camera_preference

        menu = QMenu(self)
        menu.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        menu.setStyleSheet(
            "QMenu { background-color: #081220; color: #e2f6ff; border: 1px solid #00f0ff; font-size: 11px; }"
            "QMenu::item { padding: 5px 14px; }"
            "QMenu::item:selected { background-color: rgba(0, 195, 235, 110); }"
        )
        cur_sel = load_camera_preference()
        auto_act = menu.addAction(
            f"{'✓ ' if cur_sel == AUTO_LAPTOP_SELECTOR else ''}💻 Laptop Cam Only (Auto)"
        )
        auto_act.triggered.connect(lambda: self._select_hud_camera(AUTO_LAPTOP_SELECTOR))
        menu.addSeparator()

        for dev in enumerate_camera_devices(force_refresh=True):
            icon = "📱" if dev.is_virtual_or_phone else ("🔌" if dev.kind == "usb_external" else "💻")
            mark = "✓ " if cur_sel == f"idx:{dev.index}" else ""
            act = menu.addAction(f"{mark}{icon} {dev.label()}")
            sel = f"idx:{dev.index}"
            act.triggered.connect(lambda _checked=False, s=sel: self._select_hud_camera(s))

        menu.addSeparator()
        ref_act = menu.addAction("🔄 Refresh Camera List")
        ref_act.triggered.connect(lambda: enumerate_camera_devices(force_refresh=True))
        pos = self.btn_camera.mapToGlobal(self.btn_camera.rect().bottomLeft())
        self._menu_active = True
        menu.aboutToHide.connect(lambda: setattr(self, "_menu_active", False))
        menu.popup(pos)

    # ------------------------------------------------------------------
    # 60 FPS Main-Thread Tick Loop
    # ------------------------------------------------------------------

    def _on_poll_tick(self) -> None:
        self.ensure_noactivate_exstyle()
        self.update_foreground_context()
        self._apply_persona_chrome(force=False)
        self._drain_gesture_resize()

        gs = state_store.snapshot().gesture
        self._arc_phase = (self._arc_phase + 6.0) % 360.0
        self._active_mode_cached = gs.active_gesture or "IDLE"
        is_ai, p_pri, _p_sec, _ = _resolve_persona_accent()
        self._arc_badge.set_state(self._arc_phase, self._active_mode_cached, is_ai=is_ai)

        self.lbl_gesture.setText(f"{gs.active_gesture} | {int(round(gs.fps))} FPS")
        if getattr(gs, "blender_raycast_target", ""):
            self.lbl_target.setText(f"3D Lock: {gs.blender_raycast_target[:36]}")
        if gs.camera_name and gs.camera_name != self._last_cam_name_cached:
            self._last_cam_name_cached = gs.camera_name
            self._refresh_camera_button_label()

        # Sync live 60 FPS hand telemetry into viewport, drawer telemetry, and projection overlay
        try:
            from vision_gesture.gesture_controller import gesture_controller_manager

            telem = gesture_controller_manager.get_hud_telemetry()
            telem.setdefault("active_gesture", gs.active_gesture)
            telem.setdefault("pinch_ratio", gs.pinch_ratio)
            telem.setdefault("dial_deg", gs.dial_deg)
            telem.setdefault("dial_mode", getattr(gs, "dial_mode", "auto"))
            telem.setdefault("radial_sector", getattr(gs, "radial_sector", -1))
            telem.setdefault("fps", gs.fps)
            self.lbl_preview.set_telemetry(telem, self._arc_phase, is_ai=is_ai, persona_col=p_pri)
            self._telem_strip.set_telemetry(telem)
            if self._holo_overlay is not None:
                self._holo_overlay.update_telemetry(telem)
        except Exception:
            pass

        if self._preview_reader is not None and not self._minimized_to_edge:
            try:
                seq, frame = self._preview_reader()
                if frame is not None and seq != self._last_preview_seq:
                    self._last_preview_seq = seq
                    self.lbl_preview.ingest_frame(frame)
            except Exception:
                pass

    def closeEvent(self, event: Any) -> None:
        if self._poll_timer.isActive():
            self._poll_timer.stop()
        if self._hover_close_timer.isActive():
            self._hover_close_timer.stop()
        if self._geom_anim is not None:
            try:
                self._geom_anim.stop()
            except Exception:
                pass
            self._geom_anim = None
        if self._holo_overlay is not None:
            try:
                self._holo_overlay.close()
            except Exception:
                pass
            self._holo_overlay = None
        try:
            self._executor.shutdown(wait=False)
        except Exception:
            pass
        super().closeEvent(event)


UltronGestureHUD = JarvisGestureHUD
