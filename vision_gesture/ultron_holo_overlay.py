"""
Project Ultron STARK-MARK-X - Movie-Grade Iron Man Holographic Spatial Projection Overlay
Zero-VRAM (QT_OPENGL=software), focus-safe (WS_EX_NOACTIVATE), and OS click-through
(WS_EX_TRANSPARENT | WA_TransparentForMouseEvents | WDA_EXCLUDEFROMCAPTURE) holographic HUD layer.

Projects directly over desktop applications without stealing focus or blocking input:
- Counter-rotating concentric Arc-Reactor cursor reticles + comet motion trail
- Dynamic 8-sector Stark Radial Command Wheel around locked hand origin
- 360-deg Air-Dial rotary vernier gauge + Pinch aperture pressure arc
- Bimanual tension bridge, L-Frame/Lasso optical scan reticles, & 21-point 3D skeleton radar
"""

from __future__ import annotations

import ctypes
import logging
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

from PySide6.QtCore import QPointF, QRect, QRectF, Qt, QTimer
from PySide6.QtGui import (
    QColor,
    QConicalGradient,
    QFont,
    QImage,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QRadialGradient,
)
from PySide6.QtWidgets import QApplication, QWidget

logger = logging.getLogger("Ultron.StarkHoloOverlay")

GWL_EXSTYLE = -20
WS_EX_TRANSPARENT = 0x00000020
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_TOPMOST = 0x00000008
WS_EX_NOACTIVATE = 0x08000000
HWND_TOPMOST = -1
SWP_NOMOVE = 0x0002
SWP_NOSIZE = 0x0001
SWP_NOACTIVATE = 0x0010
WDA_EXCLUDEFROMCAPTURE = 0x00000011

HAND_BONE_LINKS: Tuple[Tuple[int, int], ...] = (
    # Thumb
    (0, 1), (1, 2), (2, 3), (3, 4),
    # Index
    (0, 5), (5, 6), (6, 7), (7, 8),
    # Middle
    (0, 9), (9, 10), (10, 11), (11, 12),
    # Ring
    (0, 13), (13, 14), (14, 15), (15, 16),
    # Pinky
    (0, 17), (17, 18), (18, 19), (19, 20),
    # Palm metacarpal truss
    (5, 9), (9, 13), (13, 17),
)

HAND_FINGERTIPS = frozenset({4, 8, 12, 16, 20})

STARK_RADIAL_LABELS: Tuple[str, ...] = (
    "TASK VIEW",
    "SNAP RIGHT",
    "PLAY/PAUSE",
    "VOL DIAL",
    "SHOW DESK",
    "CAPTURE",
    "SNAP LEFT",
    "ULTRON AI",
)

# Palette mapping: (primary QColor tuple RGB, secondary accent RGB, short HUD badge)
STARK_MODE_PALETTES: Dict[str, Tuple[Tuple[int, int, int], Tuple[int, int, int], str]] = {
    "IDLE": ((0, 224, 255), (255, 188, 56), "STANDBY"),
    "HOVER": ((0, 232, 255), (255, 196, 64), "TRACKING"),
    "PINCH_CLICK": ((255, 86, 86), (255, 208, 72), "PINCH LOCK"),
    "DRAGGING": ((255, 118, 56), (255, 222, 89), "GRAB DRAG"),
    "RIGHT_CLICK": ((255, 92, 168), (0, 232, 255), "CTX CLICK"),
    "SCROLLING": ((0, 240, 208), (110, 210, 255), "KINETIC SCROLL"),
    "AIR_DIAL_ROTARY": ((156, 120, 255), (0, 240, 255), "ROTARY DIAL"),
    "STARK_RADIAL_MENU": ((255, 196, 48), (0, 240, 255), "RADIAL MATRIX"),
    "WINDOW_GRAB": ((255, 168, 42), (0, 230, 255), "WIN SNAP GRAB"),
    "PALM_HALO_FREEZE": ((0, 255, 168), (160, 255, 230), "HALO ANCHOR"),
    "PALM_CLUTCH_PAUSE": ((125, 165, 215), (255, 196, 64), "CLUTCH PAUSE"),
    "AIR_GLYPH_RUNE": ((0, 255, 215), (255, 215, 75), "SPATIAL RUNE"),
    "RING_PINCH_ACTION": ((255, 145, 72), (0, 235, 255), "RING CHORD"),
    "PINKY_PINCH_VOICE": ((255, 85, 195), (0, 240, 255), "VOICE SUMMON"),
    "BIMANUAL_STEERING_6DOF": ((120, 210, 255), (255, 196, 64), "6-DOF STEER"),
    "BIMANUAL_L_FRAME": ((82, 255, 150), (0, 236, 255), "L-FRAME CROP"),
    "AIR_LASSO_CIRCLE": ((90, 255, 175), (255, 208, 64), "LASSO SCAN"),
    "THREE_FINGER_SWIPE": ((0, 230, 255), (255, 180, 50), "DESK SWIPE"),
    "FLICK_DISMISS_UP_DOWN": ((255, 200, 60), (0, 230, 255), "FLICK CMD"),
    "BIMANUAL_CLAP_MERGE": ((255, 180, 50), (255, 110, 80), "BIMANUAL MERGE"),
    "BIMANUAL_SPREAD": ((0, 240, 255), (255, 200, 60), "WORKSPACES"),
    "THUMB_COMMAND": ((90, 255, 175), (255, 210, 75), "THUMB CMD"),
    "ORBIT_3D": ((184, 126, 255), (0, 235, 255), "3D ORBIT"),
    "PAN_3D": ((158, 136, 255), (94, 252, 232), "3D PAN"),
    "ZOOM_3D": ((110, 196, 255), (255, 200, 70), "OPTICAL ZOOM"),
    "SCULPT_MODAL_ACTIVE": ((255, 110, 195), (255, 205, 80), "3D SCULPT"),
    "KILL_SWITCH": ((255, 42, 76), (255, 180, 180), "KILL SWITCH"),
}


def mode_palette(mode: str) -> Tuple[QColor, QColor, str]:
    rgb1, rgb2, tag = STARK_MODE_PALETTES.get(mode, STARK_MODE_PALETTES["HOVER"])
    return QColor(*rgb1), QColor(*rgb2), tag


def draw_stark_hand_skeleton(
    painter: QPainter,
    pts: Any,
    rect: QRectF,
    *,
    is_right: bool = True,
    roi_map: bool = False,
    primary: Optional[QColor] = None,
    accent: Optional[QColor] = None,
) -> None:
    """Renders full 21-point Stark holographic wireframe skeleton inside `rect`."""
    if pts is None or len(pts) < 21:
        return
    c_main = primary or (QColor(0, 232, 255) if is_right else QColor(80, 255, 182))
    c_acc = accent or QColor(255, 196, 58)

    def _map_pt(lm: Tuple[float, float, float]) -> QPointF:
        nx, ny = float(lm[0]), float(lm[1])
        if roi_map:
            nx = max(0.02, min(0.98, (nx - 0.15) / 0.70))
            ny = max(0.02, min(0.98, (ny - 0.15) / 0.70))
        else:
            nx = max(0.02, min(0.98, nx))
            ny = max(0.02, min(0.98, ny))
        return QPointF(rect.left() + nx * rect.width(), rect.top() + ny * rect.height())

    mapped = [_map_pt(p) for p in pts[:21]]

    # Outer cyan aura bones + crisp bright core bones
    glow_col = QColor(c_main)
    glow_col.setAlpha(68)
    painter.setPen(QPen(glow_col, 4.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
    for a, b in HAND_BONE_LINKS:
        painter.drawLine(mapped[a], mapped[b])

    core_col = QColor(c_main)
    core_col.setAlpha(235)
    painter.setPen(QPen(core_col, 1.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
    for a, b in HAND_BONE_LINKS:
        painter.drawLine(mapped[a], mapped[b])

    # Thumb <-> Index optical force bridge line
    bridge_col = QColor(c_acc)
    bridge_col.setAlpha(185)
    painter.setPen(QPen(bridge_col, 1.2, Qt.PenStyle.DashLine))
    painter.drawLine(mapped[4], mapped[8])

    # Knuckle cursor diamond ((L5 + L9)/2)
    knuckle = QPointF(0.5 * (mapped[5].x() + mapped[9].x()), 0.5 * (mapped[5].y() + mapped[9].y()))
    painter.setPen(QPen(c_acc, 1.4))
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.drawEllipse(knuckle, 6.0, 6.0)

    # Joint nodes + emphasized fingertip energy emitters
    painter.setPen(Qt.PenStyle.NoPen)
    for idx, pt in enumerate(mapped):
        if idx in HAND_FINGERTIPS:
            tip_glow = QColor(c_acc)
            tip_glow.setAlpha(85)
            painter.setBrush(tip_glow)
            painter.drawEllipse(pt, 5.2, 5.2)
            painter.setBrush(c_acc)
            painter.drawEllipse(pt, 2.4, 2.4)
        else:
            painter.setBrush(core_col)
            painter.drawEllipse(pt, 1.8, 1.8)


class UltronHoloProjectionOverlay(QWidget):
    """Full-screen WS_EX_TRANSPARENT | WS_EX_NOACTIVATE Iron Man holographic spatial canvas."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("ULTRON // SPATIAL MATRIX PROJECTION")
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        self._phase_deg: float = 0.0
        self._pulse_phase: float = 0.0
        self._telemetry: Dict[str, Any] = {
            "hands": [],
            "handedness": [],
            "active_gesture": "IDLE",
            "cursor_xy": (960.0, 540.0),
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
        }
        self._show_corner_radar: bool = True

        # Pre-allocated typography (zero per-frame QFont allocation overhead)
        self._font_title = QFont("Consolas", 9, QFont.Weight.Bold)
        self._font_badge = QFont("Consolas", 8, QFont.Weight.Bold)
        self._font_wheel = QFont("Consolas", 9, QFont.Weight.Bold)
        self._font_micro = QFont("Consolas", 7, QFont.Weight.Bold)

        self._anim_timer = QTimer(self)
        self._anim_timer.setInterval(16)  # Locked ~60 FPS CPU render
        self._anim_timer.timeout.connect(self.tick_animation)

        self._sync_screen_geometry()

    def _sync_screen_geometry(self) -> None:
        app = QApplication.instance()
        scr = app.primaryScreen() if app is not None else None
        if scr is not None:
            self.setGeometry(scr.geometry())
        else:
            self.setGeometry(0, 0, 1920, 1080)

    def ensure_transparent_overlay_exstyle(self) -> None:
        """Applies WS_EX_TRANSPARENT | WS_EX_NOACTIVATE | WS_EX_TOPMOST + capture exclusion."""
        if sys.platform != "win32":
            return
        try:
            hwnd = int(self.winId())
            if not hwnd:
                return
            user32 = ctypes.windll.user32
            ex_style = int(user32.GetWindowLongW(hwnd, GWL_EXSTYLE))
            target = ex_style | WS_EX_NOACTIVATE | WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_TRANSPARENT
            if target != ex_style:
                user32.SetWindowLongW(hwnd, GWL_EXSTYLE, target)
            user32.SetWindowPos(hwnd, HWND_TOPMOST, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE)
            try:
                user32.SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE)
            except Exception:
                pass
        except Exception as exc:
            logger.debug("HoloOverlay exstyle note: %s", exc)

    def showEvent(self, event: Any) -> None:
        self._sync_screen_geometry()
        super().showEvent(event)
        self.ensure_transparent_overlay_exstyle()
        if not self._anim_timer.isActive():
            self._anim_timer.start()

    def hideEvent(self, event: Any) -> None:
        if self._anim_timer.isActive():
            self._anim_timer.stop()
        super().hideEvent(event)

    def closeEvent(self, event: Any) -> None:
        if self._anim_timer.isActive():
            self._anim_timer.stop()
        super().closeEvent(event)

    def update_telemetry(self, telem: Dict[str, Any]) -> None:
        if telem:
            self._telemetry.update(telem)

    def tick_animation(self) -> None:
        self._phase_deg = (self._phase_deg + 2.8) % 360.0
        self._pulse_phase = (self._pulse_phase + 0.14) % (2.0 * math.pi)
        if self.isVisible():
            self.update()

    def _map_to_local(self, sx: float, sy: float) -> QPointF:
        g = self.geometry()
        return QPointF(float(sx) - g.left(), float(sy) - g.top())

    def paintEvent(self, _event: Any) -> None:
        painter = QPainter(self)
        self.render_onto_painter(painter)
        painter.end()

    def render_onto_painter(self, painter: QPainter) -> None:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        t = self._telemetry
        mode = str(t.get("active_gesture") or "IDLE")
        hands = t.get("hands") or []
        handedness = t.get("handedness") or []
        c_main, c_acc, mode_tag = mode_palette(mode)

        # 1. Top-Center Slim ULTRON Holographic Telemetry Header
        self._draw_top_pill(painter, mode_tag, c_main, c_acc, t)

        # 2. Spatial crop overlays (L-Frame or Air-Lasso)
        if t.get("lframe_bbox"):
            self._draw_scan_box(painter, t["lframe_bbox"], "STARK OPTICAL L-FRAME", c_main, c_acc)
        if t.get("lasso_bbox"):
            self._draw_scan_box(painter, t["lasso_bbox"], "ULTRON AI LASSO SCAN", c_acc, c_main)

        has_hand = bool(hands) or (mode not in ("IDLE", ""))
        cx, cy = t.get("cursor_xy") or (0.0, 0.0)
        cursor_pt = self._map_to_local(cx, cy)

        # 3. Comet Cursor Velocity Trail
        trail = t.get("cursor_trail") or []
        if has_hand and len(trail) >= 2:
            self._draw_cursor_trail(painter, trail, c_main, c_acc)

        # 4. Bimanual Energy Tether when two hands present
        if len(hands) >= 2:
            self._draw_bimanual_bridge(painter, hands, c_main, c_acc, mode_tag)

        # 5. Interactive 8-Wedge Stark Radial Command Wheel
        if t.get("radial_active") and t.get("radial_center_xy"):
            rc = self._map_to_local(*t["radial_center_xy"])
            self._draw_radial_wheel(painter, rc, int(t.get("radial_sector", -1)), cursor_pt, c_main, c_acc)

        # 6. Rotary Vernier Bezel for AIR_DIAL_ROTARY
        if mode == "AIR_DIAL_ROTARY" and has_hand:
            self._draw_air_dial_ring(painter, cursor_pt, float(t.get("dial_deg", 0.0)), str(t.get("dial_mode", "auto")), c_main, c_acc)

        # 7. Counter-Rotating Iron Man Cursor Reticle
        if has_hand and (cx > 0 or cy > 0):
            self._draw_arc_cursor_reticle(
                painter,
                cursor_pt,
                mode,
                mode_tag,
                float(t.get("pinch_ratio", 1.0)),
                bool(t.get("halo_frozen", False)),
                str(t.get("direction") or ""),
                c_main,
                c_acc,
            )

        # 8. Corner 21-Point Holographic Hand Radar (bottom-right ghost diagnostic)
        if self._show_corner_radar and hands:
            self._draw_corner_radar(painter, hands, handedness, c_main, c_acc, mode_tag)

    def _draw_top_pill(self, painter: QPainter, tag: str, c_main: QColor, c_acc: QColor, t: Dict[str, Any]) -> None:
        w = self.width()
        pw, ph = 380.0, 28.0
        px = 0.5 * (w - pw)
        py = 10.0

        # Chamfered octagonal pill path
        cut = 9.0
        path = QPainterPath()
        path.moveTo(px + cut, py)
        path.lineTo(px + pw - cut, py)
        path.lineTo(px + pw, py + cut)
        path.lineTo(px + pw, py + ph - cut)
        path.lineTo(px + pw - cut, py + ph)
        path.lineTo(px + cut, py + ph)
        path.lineTo(px, py + ph - cut)
        path.lineTo(px, py + cut)
        path.closeSubpath()

        painter.setBrush(QColor(6, 12, 22, 188))
        border_c = QColor(c_main)
        border_c.setAlpha(185)
        painter.setPen(QPen(border_c, 1.2))
        painter.drawPath(path)

        # Mini spinning arc reactor dot on left
        hub = QPointF(px + 18.0, py + 0.5 * ph)
        painter.setPen(QPen(c_main, 1.6))
        painter.drawArc(QRectF(hub.x() - 7, hub.y() - 7, 14, 14), int(-self._phase_deg * 16), 230 * 16)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(c_acc)
        painter.drawEllipse(hub, 2.5, 2.5)

        fps = int(round(float(t.get("fps") or 0.0)))
        action = str(t.get("last_action_label") or "").strip()
        dial_mode = str(t.get("dial_mode") or "auto").upper()
        depth_cm = float(t.get("depth_cm") or 0.0)
        app_ctx = str(t.get("app_context") or "").upper()

        painter.setFont(self._font_title)
        painter.setPen(QColor(225, 248, 255))
        left_txt = "ULTRON // SPATIAL MATRIX"
        painter.drawText(QRectF(px + 32, py, 195, ph), Qt.AlignmentFlag.AlignVCenter, left_txt)

        painter.setFont(self._font_badge)
        right_col = c_acc if action else c_main
        painter.setPen(right_col)
        if action:
            status_txt = action
        elif depth_cm > 0.0:
            ctx_bit = app_ctx if app_ctx and app_ctx != "DESKTOP" else dial_mode
            status_txt = f"{tag} | {ctx_bit} | {int(round(depth_cm))}cm | {fps}FPS"
        else:
            status_txt = f"{tag} | {dial_mode} | {fps}FPS"
        painter.drawText(QRectF(px + 205, py, pw - 216, ph), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight, status_txt[:28])

    def _draw_cursor_trail(self, painter: QPainter, trail: List[Tuple[float, float]], c_main: QColor, c_acc: QColor) -> None:
        pts = [self._map_to_local(x, y) for (x, y) in trail[-12:]]
        n = len(pts)
        for i in range(1, n):
            frac = i / float(max(1, n - 1))
            col = QColor(c_acc if i > n - 3 else c_main)
            col.setAlpha(int(165 * frac * frac))
            painter.setPen(QPen(col, 1.0 + 2.4 * frac, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            painter.drawLine(pts[i - 1], pts[i])

    def _draw_arc_cursor_reticle(
        self,
        painter: QPainter,
        pt: QPointF,
        mode: str,
        tag: str,
        pinch_ratio: float,
        halo_frozen: bool,
        direction: str,
        c_main: QColor,
        c_acc: QColor,
    ) -> None:
        pulse = 1.0 + 0.06 * math.sin(self._pulse_phase * 2.0)
        pinch_tight = max(0.0, min(1.0, 1.0 - (pinch_ratio - 0.24) / 0.55))

        # Outer segmented rotating Stark bezel
        r_out = (38.0 - 8.0 * pinch_tight) * pulse
        outer_pen = QPen(c_main, 1.8)
        painter.setPen(outer_pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        outer_rect = QRectF(pt.x() - r_out, pt.y() - r_out, r_out * 2, r_out * 2)
        for seg_off in (0, 90, 180, 270):
            start_ang = int((self._phase_deg + seg_off + 10) * 16)
            painter.drawArc(outer_rect, start_ang, 62 * 16)

        # Counter-rotating inner dashed ring
        r_mid = 23.0 - 4.0 * pinch_tight
        mid_c = QColor(c_acc if (pinch_tight > 0.65 or halo_frozen) else c_main)
        mid_c.setAlpha(210)
        pen_dash = QPen(mid_c, 1.4, Qt.PenStyle.DashLine)
        painter.setPen(pen_dash)
        mid_rect = QRectF(pt.x() - r_mid, pt.y() - r_mid, r_mid * 2, r_mid * 2)
        painter.drawArc(mid_rect, int(-self._phase_deg * 1.5 * 16), 310 * 16)

        # Pinch pressure sweep arc
        if pinch_tight > 0.08:
            p_rect = QRectF(pt.x() - 15.0, pt.y() - 15.0, 30.0, 30.0)
            painter.setPen(QPen(c_acc, 2.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            painter.drawArc(p_rect, 90 * 16, int(-360.0 * pinch_tight * 16))

        # Crisp cardinal Stark tick marks
        tick_c = QColor(c_main)
        tick_c.setAlpha(200)
        painter.setPen(QPen(tick_c, 1.2))
        for ang_deg in (0, 90, 180, 270):
            rad = math.radians(ang_deg)
            p1 = QPointF(pt.x() + (r_out + 2) * math.cos(rad), pt.y() + (r_out + 2) * math.sin(rad))
            p2 = QPointF(pt.x() + (r_out + 9) * math.cos(rad), pt.y() + (r_out + 9) * math.sin(rad))
            painter.drawLine(p1, p2)

        # Center emitter dot
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(c_acc if pinch_tight > 0.6 else c_main)
        painter.drawEllipse(pt, 3.0, 3.0)

        # Angled Stark telemetry callout leader line
        elbow = QPointF(pt.x() + 34.0, pt.y() - 28.0)
        tail = QPointF(elbow.x() + 98.0, elbow.y())
        line_c = QColor(c_main)
        line_c.setAlpha(185)
        painter.setPen(QPen(line_c, 1.1))
        painter.drawLine(QPointF(pt.x() + 18.0, pt.y() - 14.0), elbow)
        painter.drawLine(elbow, tail)

        painter.setFont(self._font_micro)
        lbl = f"{tag}" + (f" [{direction.upper()}]" if direction else "")
        painter.setPen(c_acc if mode != "HOVER" else c_main)
        painter.drawText(QRectF(elbow.x() + 4, elbow.y() - 14, 130, 13), Qt.AlignmentFlag.AlignLeft, lbl)

    def _draw_radial_wheel(
        self,
        painter: QPainter,
        center: QPointF,
        selected_sector: int,
        cursor_pt: QPointF,
        c_main: QColor,
        c_acc: QColor,
    ) -> None:
        r_in = 70.0
        r_out = 186.0

        # Dark translucent backdrop halo ring
        bg_ring = QColor(4, 10, 20, 165)
        painter.setPen(QPen(QColor(c_main.red(), c_main.green(), c_main.blue(), 130), 1.5))
        painter.setBrush(bg_ring)
        painter.drawEllipse(center, r_out + 4, r_out + 4)

        # Draw 8 chamfered wedges clockwise starting from Top (angle +90 in Qt screen coords where 0 is 3 o'clock and CCW+)
        for idx, label in enumerate(STARK_RADIAL_LABELS):
            # Sector i centered at clockwise angle from top: theta_clk = idx * 45 deg
            # In standard math (0 right, CCW+): center_qt = 90 - idx * 45
            qt_center = 90.0 - idx * 45.0
            span = 40.0
            start_deg = qt_center - span * 0.5
            is_sel = idx == selected_sector

            # Build annular sector path cleanly
            p = QPainterPath()
            outer_rect = QRectF(center.x() - r_out, center.y() - r_out, r_out * 2, r_out * 2)
            inner_rect = QRectF(center.x() - r_in, center.y() - r_in, r_in * 2, r_in * 2)
            p.arcMoveTo(outer_rect, start_deg)
            p.arcTo(outer_rect, start_deg, span)
            p.arcTo(inner_rect, start_deg + span, -span)
            p.closeSubpath()

            if is_sel:
                fill = QColor(c_acc.red(), c_acc.green(), c_acc.blue(), 145)
                edge = QPen(QColor(255, 240, 175), 2.2)
            else:
                fill = QColor(12, 26, 44, 190)
                edge = QPen(QColor(c_main.red(), c_main.green(), c_main.blue(), 135), 1.1)
            painter.setBrush(fill)
            painter.setPen(edge)
            painter.drawPath(p)

            # Label positioned along sector bisector
            math_rad = math.radians(-qt_center)
            rm = 0.5 * (r_in + r_out)
            lx = center.x() + rm * math.cos(math_rad)
            ly = center.y() + rm * math.sin(math_rad)
            painter.setFont(self._font_wheel)
            painter.setPen(QColor(255, 255, 255) if is_sel else QColor(195, 240, 255))
            painter.drawText(QRectF(lx - 48, ly - 10, 96, 20), Qt.AlignmentFlag.AlignCenter, label)

        # Center Arc Hub + Pointer Beam to hand cursor
        painter.setBrush(QColor(6, 14, 24, 225))
        painter.setPen(QPen(c_acc, 2.0))
        painter.drawEllipse(center, r_in - 6, r_in - 6)
        painter.setPen(QPen(c_acc, 1.8, Qt.PenStyle.DashLine))
        painter.drawLine(center, cursor_pt)
        painter.setFont(self._font_badge)
        painter.setPen(c_acc)
        hub_txt = STARK_RADIAL_LABELS[selected_sector] if 0 <= selected_sector < len(STARK_RADIAL_LABELS) else "STARK WHEEL"
        painter.drawText(QRectF(center.x() - 56, center.y() - 10, 112, 20), Qt.AlignmentFlag.AlignCenter, hub_txt)

    def _draw_air_dial_ring(
        self, painter: QPainter, center: QPointF, dial_deg: float, dial_mode: str, c_main: QColor, c_acc: QColor
    ) -> None:
        r = 94.0
        painter.setPen(QPen(QColor(c_main.red(), c_main.green(), c_main.blue(), 155), 1.6))
        painter.setBrush(QColor(6, 12, 22, 130))
        painter.drawEllipse(center, r, r)

        # 24 calibrated bezel tick marks every 15 deg
        for d in range(0, 360, 15):
            rad = math.radians(d)
            r0 = r - (10.0 if d % 45 == 0 else 5.0)
            painter.setPen(QPen(c_acc if d % 90 == 0 else c_main, 1.6 if d % 45 == 0 else 1.0))
            painter.drawLine(
                QPointF(center.x() + r0 * math.cos(rad), center.y() + r0 * math.sin(rad)),
                QPointF(center.x() + r * math.cos(rad), center.y() + r * math.sin(rad)),
            )

        # Illuminated angle sweep + rotating indicator needle
        rect = QRectF(center.x() - (r - 14), center.y() - (r - 14), (r - 14) * 2, (r - 14) * 2)
        painter.setPen(QPen(c_acc, 4.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        norm_deg = ((dial_deg % 360.0) + 360.0) % 360.0
        painter.drawArc(rect, 90 * 16, int(-norm_deg * 16))

        n_rad = math.radians(dial_deg - 90.0)
        painter.setPen(QPen(QColor(255, 240, 180), 2.2))
        painter.drawLine(center, QPointF(center.x() + (r - 12) * math.cos(n_rad), center.y() + (r - 12) * math.sin(n_rad)))

        painter.setFont(self._font_badge)
        painter.setPen(QColor(255, 255, 255))
        painter.drawText(
            QRectF(center.x() - 60, center.y() + r - 34, 120, 20),
            Qt.AlignmentFlag.AlignCenter,
            f"DIAL {dial_deg:+.0f}° [{dial_mode.upper()}]",
        )

    def _draw_bimanual_bridge(
        self, painter: QPainter, hands: List[List[Tuple[float, float, float]]], c_main: QColor, c_acc: QColor, tag: str
    ) -> None:
        if len(hands) < 2 or len(hands[0]) < 10 or len(hands[1]) < 10:
            return
        w, h = float(self.width()), float(self.height())

        def _knuckle(pts: List[Tuple[float, float, float]]) -> QPointF:
            ax = 0.5 * (pts[5][0] + pts[9][0])
            ay = 0.5 * (pts[5][1] + pts[9][1])
            nx = max(0.0, min(1.0, (ax - 0.15) / 0.70))
            ny = max(0.0, min(1.0, (ay - 0.15) / 0.70))
            return QPointF(nx * w, ny * h)

        p1 = _knuckle(hands[0])
        p2 = _knuckle(hands[1])
        dist_px = int(round(math.hypot(p2.x() - p1.x(), p2.y() - p1.y())))

        painter.setPen(QPen(c_acc, 2.0, Qt.PenStyle.DashLine))
        painter.drawLine(p1, p2)
        painter.setBrush(c_acc)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(p1, 5.0, 5.0)
        painter.drawEllipse(p2, 5.0, 5.0)

        mid = QPointF(0.5 * (p1.x() + p2.x()), 0.5 * (p1.y() + p2.y()))
        painter.setBrush(QColor(8, 16, 28, 210))
        painter.setPen(QPen(c_main, 1.2))
        box = QRectF(mid.x() - 64, mid.y() - 12, 128, 24)
        painter.drawRoundedRect(box, 4, 4)
        painter.setFont(self._font_micro)
        painter.setPen(c_acc)
        painter.drawText(box, Qt.AlignmentFlag.AlignCenter, f"{tag} // {dist_px}PX")

    def _draw_scan_box(
        self, painter: QPainter, bbox: Tuple[int, int, int, int], label: str, c_main: QColor, c_acc: QColor
    ) -> None:
        if len(bbox) != 4:
            return
        tl = self._map_to_local(bbox[0], bbox[1])
        br = self._map_to_local(bbox[2], bbox[3])
        x1, y1 = min(tl.x(), br.x()), min(tl.y(), br.y())
        x2, y2 = max(tl.x(), br.x()), max(tl.y(), br.y())
        rw, rh = max(10.0, x2 - x1), max(10.0, y2 - y1)
        rect = QRectF(x1, y1, rw, rh)

        painter.setBrush(QColor(c_main.red(), c_main.green(), c_main.blue(), 22))
        painter.setPen(QPen(c_main, 1.2, Qt.PenStyle.DashLine))
        painter.drawRect(rect)

        # Glowing corner L-brackets
        bl = min(24.0, rw * 0.25, rh * 0.25)
        painter.setPen(QPen(c_acc, 2.5))
        for cx, cy, sx, sy in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)):
            painter.drawLine(QPointF(cx, cy), QPointF(cx + sx * bl, cy))
            painter.drawLine(QPointF(cx, cy), QPointF(cx, cy + sy * bl))

        # Horizontal animated scan beam inside box
        scan_y = y1 + (0.5 + 0.5 * math.sin(self._pulse_phase)) * rh
        painter.setPen(QPen(c_acc, 1.6))
        painter.drawLine(QPointF(x1 + 2, scan_y), QPointF(x2 - 2, scan_y))

        painter.setFont(self._font_micro)
        painter.setPen(c_acc)
        painter.drawText(QRectF(x1, max(4.0, y1 - 16), 240, 14), Qt.AlignmentFlag.AlignLeft, f"{label} ({int(rw)}x{int(rh)})")

    def _draw_corner_radar(
        self,
        painter: QPainter,
        hands: List[List[Tuple[float, float, float]]],
        handedness: List[int],
        c_main: QColor,
        c_acc: QColor,
        tag: str,
    ) -> None:
        rw, rh = 224.0, 126.0
        rx = self.width() - rw - 24.0
        ry = self.height() - rh - 52.0
        box = QRectF(rx, ry, rw, rh)

        painter.setBrush(QColor(5, 11, 20, 185))
        painter.setPen(QPen(QColor(c_main.red(), c_main.green(), c_main.blue(), 150), 1.2))
        painter.drawRect(box)

        # Subtle holographic grid lines inside radar
        grid_c = QColor(c_main)
        grid_c.setAlpha(35)
        painter.setPen(QPen(grid_c, 1.0))
        for gx in range(1, 4):
            x_g = rx + rw * (gx / 4.0)
            painter.drawLine(QPointF(x_g, ry), QPointF(x_g, ry + rh))
        for gy in range(1, 3):
            y_g = ry + rh * (gy / 3.0)
            painter.drawLine(QPointF(rx, y_g), QPointF(rx + rw, y_g))

        for i, pts in enumerate(hands[:2]):
            is_right = (handedness[i] == 1) if i < len(handedness) else (i == 0)
            draw_stark_hand_skeleton(painter, pts, box, is_right=is_right, roi_map=False, primary=c_main if is_right else c_acc, accent=c_acc)

        painter.setFont(self._font_micro)
        painter.setPen(c_main)
        painter.drawText(QRectF(rx + 6, ry + 4, rw - 12, 14), Qt.AlignmentFlag.AlignLeft, f"ULTRON // 21-LM MATRIX [{tag}]")

    def render_benchmark(self, iterations: int = 30) -> float:
        """Measures average CPU software-raster paint latency in ms under QT_OPENGL=software."""
        w, h = max(640, min(1920, self.width() or 1280)), max(360, min(1080, self.height() or 720))
        img = QImage(w, h, QImage.Format.Format_ARGB32_Premultiplied)
        t0 = time.perf_counter_ns()
        for _ in range(max(1, iterations)):
            img.fill(0)
            p = QPainter(img)
            self.render_onto_painter(p)
            p.end()
            self._phase_deg = (self._phase_deg + 2.8) % 360.0
        return ((time.perf_counter_ns() - t0) / 1_000_000.0) / float(max(1, iterations))
