"""
Project Ultron STARK-MARK-X - Non-Activating Iron Man Holographic Gesture HUD & OS Console
Features:
- Branded ULTRON // SPATIAL MATRIX (Iron Man / Tony Stark holographic telemetry UI)
- Focus-Safe `WS_EX_NOACTIVATE | WS_EX_TOPMOST` overlay (never steals focus from active OS apps)
- `last_external_hwnd` tracker & restorer (`AttachThreadInput` + `SetForegroundWindow` before OS input)
- Dual coordinated layers:
  1. Compact Mark-X Spatial Console (`UltronGestureHUD` / `JarvisGestureHUD`): custom-painted Arc Reactor,
     380x168 augmented 21-point hand skeleton PiP viewport, real-time pinch/dial/velocity telemetry bar,
     Dial Mode picker, Quick OS Strip (Vol/Media/TaskView/Snap), Camera Device Picker, & Context Action Matrix.
  2. Full-screen transparent click-through `UltronHoloProjectionOverlay` (60 FPS CPU, 0 MB VRAM):
     counter-rotating Arc reticle, interactive 8-wedge Stark Radial Wheel, & spatial L-frame/lasso scan.
- Hull-Gated Magnetic Snap (`35px` radius active only when cursor speed `< 280 px/s`)
"""

from __future__ import annotations

import ctypes
import logging
import math
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from PySide6.QtCore import QPointF, QRect, QRectF, Qt, QTimer, Signal, Slot
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from automation.win32_input import win32_input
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
HWND_TOPMOST = -1
SWP_NOSIZE = 0x0001
SWP_NOMOVE = 0x0002
SWP_NOACTIVATE = 0x0010

_COINIT_TLS = threading.local()


def _ensure_worker_com() -> None:
    if sys.platform != "win32" or getattr(_COINIT_TLS, "done", False):
        return
    try:
        ctypes.windll.ole32.CoInitializeEx(None, 0)
    except Exception:
        pass
    _COINIT_TLS.done = True


class _StarkArcHeaderBadge(QWidget):
    """Compact rotating dual-ring mini Arc Reactor core rendered strictly on CPU."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setFixedSize(26, 26)
        self._phase: float = 0.0
        self._mode: str = "IDLE"

    def set_state(self, phase: float, mode: str) -> None:
        self._phase = phase
        self._mode = mode
        self.update()

    def paintEvent(self, _event: Any) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        c_main, c_acc, _ = mode_palette(self._mode)
        c = QPointF(13.0, 13.0)

        p.setBrush(QColor(6, 14, 26, 210))
        p.setPen(QPen(c_main, 1.5))
        p.drawEllipse(c, 11.0, 11.0)

        r_in = QRectF(4.0, 4.0, 18.0, 18.0)
        p.setPen(QPen(c_acc, 1.8))
        p.drawArc(r_in, int(self._phase * 16), 210 * 16)

        p.setPen(QPen(c_main, 1.2))
        p.drawArc(QRectF(6.5, 6.5, 13.0, 13.0), int(-self._phase * 1.6 * 16), 170 * 16)

        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(c_acc if self._mode != "IDLE" else c_main)
        p.drawEllipse(c, 3.0, 3.0)
        p.end()


class _StarkCameraHoloViewport(QLabel):
    """Camera PiP display augmented with live 21-point Stark wireframe, reticles, & scanlines."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__("ULTRON VISION // STANDBY", parent)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setFixedSize(392, 176)
        self._telemetry: Dict[str, Any] = {}
        self._phase: float = 0.0
        self._font_hud = QFont("Consolas", 7, QFont.Weight.Bold)

    def set_telemetry(self, telem: Dict[str, Any], phase: float) -> None:
        self._telemetry = telem
        self._phase = phase
        self.update()

    def paintEvent(self, event: Any) -> None:
        super().paintEvent(event)
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w, h = float(self.width()), float(self.height())
        t = self._telemetry
        mode = str(t.get("active_gesture") or "IDLE")
        c_main, c_acc, tag = mode_palette(mode)

        # Stark corner optical brackets
        p.setPen(QPen(c_main, 1.8))
        b = 14.0
        for x0, y0, sx, sy in ((4, 4, 1, 1), (w - 4, 4, -1, 1), (4, h - 4, 1, -1), (w - 4, h - 4, -1, -1)):
            p.drawLine(QPointF(x0, y0), QPointF(x0 + sx * b, y0))
            p.drawLine(QPointF(x0, y0), QPointF(x0, y0 + sy * b))

        # Subtle HUD center reticle + active ROI box (0.15..0.85 normalized tracking frame)
        roi = QRectF(w * 0.15, h * 0.15, w * 0.70, h * 0.70)
        roi_col = QColor(c_main)
        roi_col.setAlpha(48)
        p.setPen(QPen(roi_col, 1.0, Qt.PenStyle.DashLine))
        p.drawRect(roi)

        # Overlay live dual-hand 21-point Stark holographic skeletons if telemetry present
        hands = t.get("hands") or []
        handedness = t.get("handedness") or []
        vp_rect = QRectF(2.0, 2.0, w - 4.0, h - 4.0)
        for idx, pts in enumerate(hands[:2]):
            is_right = (handedness[idx] == 1) if idx < len(handedness) else (idx == 0)
            draw_stark_hand_skeleton(
                p,
                pts,
                vp_rect,
                is_right=is_right,
                roi_map=False,
                primary=c_main if is_right else QColor(80, 255, 182),
                accent=c_acc,
            )

        # Pinch Force vertical LED gauge along right edge
        pinch_ratio = float(t.get("pinch_ratio", 1.0))
        force = max(0.0, min(1.0, 1.0 - (pinch_ratio - 0.24) / 0.55))
        bar_h = h - 32.0
        bx = w - 12.0
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(15, 25, 40, 180))
        p.drawRect(QRectF(bx, 16.0, 5.0, bar_h))
        if force > 0.02:
            fill_h = bar_h * force
            p.setBrush(c_acc if force > 0.6 else c_main)
            p.drawRect(QRectF(bx, 16.0 + (bar_h - fill_h), 5.0, fill_h))

        # Crisp top-left & bottom-left Stark status callout
        p.setFont(self._font_hud)
        p.setPen(QColor(215, 248, 255))
        p.drawText(QRectF(10, 6, 220, 14), Qt.AlignmentFlag.AlignLeft, f"MATRIX // {tag}")

        action_lbl = str(t.get("last_action_label") or "").strip()
        if action_lbl:
            p.setPen(c_acc)
            p.drawText(QRectF(10, h - 18, 260, 14), Qt.AlignmentFlag.AlignLeft, f">> EXEC: {action_lbl}")
        p.end()


class _StarkTelemetryStrip(QWidget):
    """Real-time Stark telemetry readouts: Pinch %, Dial deg, Speed px/s, Radial Sector."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setFixedHeight(32)
        self._telemetry: Dict[str, Any] = {}
        self._font_lbl = QFont("Consolas", 8, QFont.Weight.Bold)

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

        p.setBrush(QColor(8, 16, 28, 215))
        p.setPen(QPen(QColor(c_main.red(), c_main.green(), c_main.blue(), 110), 1.0))
        p.drawRoundedRect(QRectF(0.5, 0.5, w - 1.0, h - 1.0), 4.0, 4.0)

        pinch_ratio = float(t.get("pinch_ratio", 1.0))
        pinch_pct = int(round(max(0.0, min(1.0, 1.0 - (pinch_ratio - 0.24) / 0.55)) * 100.0))
        dial_deg = float(t.get("dial_deg", 0.0))
        speed = int(round(float(t.get("speed_px_s", 0.0))))
        r_sec = int(t.get("radial_sector", -1))
        rad_lbl = STARK_RADIAL_LABELS[r_sec] if 0 <= r_sec < len(STARK_RADIAL_LABELS) else "READY"

        cols = [
            ("PINCH", f"{pinch_pct}%", c_acc if pinch_pct >= 70 else c_main),
            ("DIAL", f"{dial_deg:+.0f}°", c_main),
            ("VEL", f"{speed}px/s", c_main),
            ("WHEEL", rad_lbl[:9], c_acc if r_sec >= 0 else QColor(150, 210, 230)),
        ]
        cw = w / len(cols)
        p.setFont(self._font_lbl)
        for i, (k, v, col) in enumerate(cols):
            x0 = i * cw
            if i > 0:
                p.setPen(QPen(QColor(c_main.red(), c_main.green(), c_main.blue(), 55), 1.0))
                p.drawLine(QPointF(x0, 5.0), QPointF(x0, h - 5.0))
            p.setPen(QColor(135, 185, 210))
            p.drawText(QRectF(x0 + 4, 2, cw - 8, 12), Qt.AlignmentFlag.AlignCenter, k)
            p.setPen(col)
            p.drawText(QRectF(x0 + 4, 15, cw - 8, 14), Qt.AlignmentFlag.AlignCenter, v)
        p.end()


class JarvisGestureHUD(QWidget):
    """Floating WS_EX_NOACTIVATE Iron Man / Tony Stark spatial HUD branded ULTRON."""

    status_note_signal = Signal(str)

    LAUNCHER_APPS: List[Tuple[str, str, str]] = [
        ("Blender 3D", "blender", "blender.exe"),
        ("Edge Browser", "msedge", "msedge.exe"),
        ("Explorer", "explorer", "explorer.exe"),
        ("Word / Docs", "winword", "winword.exe"),
        ("Notepad", "notepad", "notepad.exe"),
        ("VS Code", "code", "code.exe"),
    ]

    BLENDER_DECK: List[Tuple[str, Dict[str, Any]]] = [
        ("Obj/Edit", {"kind": "key", "key": "tab"}),
        ("Grab", {"kind": "key", "key": "g"}),
        ("Scale", {"kind": "key", "key": "s"}),
        ("Extrude", {"kind": "key", "key": "e"}),
        ("Front", {"kind": "blender_pie", "dir": "front"}),
        ("Top", {"kind": "blender_pie", "dir": "top"}),
        ("Frame", {"kind": "blender_pie", "dir": "frame_selected"}),
        ("Undo", {"kind": "hotkey", "keys": ["ctrl", "z"]}),
    ]

    EDGE_OFFICE_DECK: List[Tuple[str, Dict[str, Any]]] = [
        ("New Tab", {"kind": "hotkey", "keys": ["ctrl", "t"]}),
        ("Prev Tab", {"kind": "hotkey", "keys": ["ctrl", "shift", "tab"]}),
        ("Next Tab", {"kind": "hotkey", "keys": ["ctrl", "tab"]}),
        ("Close", {"kind": "hotkey", "keys": ["ctrl", "w"]}),
        ("Copy", {"kind": "hotkey", "keys": ["ctrl", "c"]}),
        ("Paste", {"kind": "hotkey", "keys": ["ctrl", "v"]}),
        ("Save", {"kind": "hotkey", "keys": ["ctrl", "s"]}),
        ("Undo", {"kind": "hotkey", "keys": ["ctrl", "z"]}),
    ]

    QUICK_OS_ACTIONS: Tuple[Tuple[str, Dict[str, Any]], ...] = (
        ("Vol -", {"kind": "key", "key": "volume_down"}),
        ("Mute", {"kind": "key", "key": "volume_mute"}),
        ("Vol +", {"kind": "key", "key": "volume_up"}),
        ("Play/Pause", {"kind": "key", "key": "media_play_pause"}),
        ("TaskView", {"kind": "hotkey", "keys": ["win", "tab"]}),
        ("Snap ◀", {"kind": "hotkey", "keys": ["win", "left"]}),
        ("Snap ▶", {"kind": "hotkey", "keys": ["win", "right"]}),
        ("Desk", {"kind": "hotkey", "keys": ["win", "d"]}),
    )

    def __init__(
        self,
        preview_reader: Optional[Callable[[], Tuple[int, Optional[np.ndarray]]]] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._preview_reader = preview_reader
        self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="UltronHUDWorker")
        self._action_buttons: List[QPushButton] = []
        self._current_deck_mode: str = "launcher"
        self._manual_launcher_pinned: bool = False
        self._last_preview_seq: int = 0
        self._arc_phase: float = 0.0
        self._active_mode_cached: str = "IDLE"
        self._last_cam_name_cached: str = ""
        self._spatial_bbox: Optional[Tuple[int, int, int, int]] = None
        self._spatial_mode: str = ""
        self._projection_enabled: bool = True
        self._holo_overlay: Optional[UltronHoloProjectionOverlay] = None

        self.last_external_hwnd: int = 0
        self.last_external_exe: str = ""
        self.last_external_title: str = ""

        self.setWindowTitle("ULTRON // MARK-X SPATIAL CONSOLE")
        self.setWindowFlags(
            Qt.WindowType.Tool
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setFixedWidth(416)

        self._build_ui()
        self.status_note_signal.connect(self._on_status_note)

        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(33)  # ~30 Hz HUD refresh (0 MB VRAM, <1ms CPU paint)
        self._poll_timer.timeout.connect(self._on_poll_tick)

        self._rebuild_deck_buttons("launcher")

    def paintEvent(self, _event: Any) -> None:
        """Draws custom Stark-grade chamfered holographic chassis around ULTRON Console."""
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w, h = float(self.width()), float(self.height())
        c_main, c_acc, _ = mode_palette(self._active_mode_cached)

        cut = 14.0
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

        p.setBrush(QColor(6, 12, 22, 236))
        p.setPen(QPen(QColor(c_main.red(), c_main.green(), c_main.blue(), 175), 1.6))
        p.drawPath(hull)

        # Inner accent gold top/bottom energy edge strips
        p.setPen(QPen(c_acc, 2.0))
        p.drawLine(QPointF(cut + 6.0, 2.5), QPointF(cut + 76.0, 2.5))
        p.drawLine(QPointF(w - cut - 76.0, h - 2.5), QPointF(w - cut - 6.0, h - 2.5))
        p.end()

    def _build_ui(self) -> None:
        self.setStyleSheet(
            "QLabel { color: #e2f6ff; font-family: 'Consolas', 'Segoe UI'; }"
            "QPushButton { background-color: rgba(12, 28, 48, 220); color: #cff6ff; "
            "border: 1px solid rgba(0, 225, 255, 115); border-radius: 4px; padding: 5px 7px; "
            "font-family: 'Consolas', 'Segoe UI'; font-size: 10px; font-weight: 700; }"
            "QPushButton:hover { background-color: rgba(0, 175, 220, 110); border-color: #ffb830; color: #ffffff; }"
        )
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 11)
        root.setSpacing(6)

        # Header row: Arc Core + ULTRON branding + Mode Badge + Mode Switch
        hdr = QHBoxLayout()
        hdr.setSpacing(6)
        self._arc_badge = _StarkArcHeaderBadge(self)
        self.lbl_title = QLabel("ULTRON // SPATIAL MATRIX")
        self.lbl_title.setStyleSheet("font-size: 11px; font-weight: 800; color: #00f0ff; letter-spacing: 0.9px;")
        self.lbl_gesture = QLabel("IDLE | 0 FPS")
        self.lbl_gesture.setStyleSheet(
            "font-size: 10px; font-weight: 800; color: #ffd166; "
            "background: rgba(255, 184, 48, 28); border: 1px solid rgba(255, 184, 48, 120); "
            "border-radius: 4px; padding: 2px 6px;"
        )
        self.btn_mode = QPushButton("Mode: Auto")
        self.btn_mode.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_mode.setFixedHeight(22)
        self.btn_mode.clicked.connect(self.toggle_mode)

        hdr.addWidget(self._arc_badge)
        hdr.addWidget(self.lbl_title)
        hdr.addStretch(1)
        hdr.addWidget(self.lbl_gesture)
        hdr.addWidget(self.btn_mode)
        root.addLayout(hdr)

        # Target Window + Camera Selector + Dial Mode + Projection Overlay row
        tgt_row = QHBoxLayout()
        tgt_row.setSpacing(5)
        self.lbl_target = QLabel("Target: Desktop (Focus-Safe)")
        self.lbl_target.setStyleSheet("font-size: 10px; color: #8ecae6;")
        self.btn_camera = QPushButton("💻 Laptop ▾")
        self.btn_camera.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_camera.setFixedHeight(22)
        self.btn_camera.setToolTip("Choose which camera device Hand Gestures should use")
        self.btn_camera.clicked.connect(self._open_camera_menu)
        tgt_row.addWidget(self.lbl_target, stretch=1)
        tgt_row.addWidget(self.btn_camera)
        root.addLayout(tgt_row)
        self._refresh_camera_button_label()

        # Augmented Camera PiP + 21-Point Stark Skeleton Overlay
        self.lbl_preview = _StarkCameraHoloViewport(self)
        self.lbl_preview.setStyleSheet(
            "background-color: #040810; border: 1px solid rgba(0, 224, 255, 95); border-radius: 4px; color: #4f7b94; font-size: 11px;"
        )
        root.addWidget(self.lbl_preview)

        # Live Pinch / Dial / Velocity / Radial Wheel Telemetry Bar
        self._telem_strip = _StarkTelemetryStrip(self)
        root.addWidget(self._telem_strip)

        # Stark Calibration & Overlay Controls row
        ctrl_row = QHBoxLayout()
        ctrl_row.setSpacing(5)
        self.btn_dial_mode = QPushButton("Dial: Auto ▾")
        self.btn_dial_mode.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_dial_mode.setFixedHeight(22)
        self.btn_dial_mode.clicked.connect(self._open_dial_menu)

        self.btn_projection = QPushButton("Holo Projection: ON")
        self.btn_projection.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_projection.setFixedHeight(22)
        self.btn_projection.clicked.connect(self.toggle_projection_overlay)

        self.lbl_gestures_hint = QLabel("🤟Wheel | ✊Snap | 👍Play | 🤏Click")
        self.lbl_gestures_hint.setStyleSheet("font-size: 9px; color: #7db4d0;")

        ctrl_row.addWidget(self.btn_dial_mode)
        ctrl_row.addWidget(self.btn_projection)
        ctrl_row.addWidget(self.lbl_gestures_hint, stretch=1)
        root.addLayout(ctrl_row)

        # Quick Whole-PC Tony Stark OS Control Strip (2 compact rows of 4)
        os_frame = QFrame(self)
        os_lay = QVBoxLayout(os_frame)
        os_lay.setContentsMargins(0, 1, 0, 1)
        os_lay.setSpacing(4)
        for row_idx in range(0, len(self.QUICK_OS_ACTIONS), 4):
            r = QHBoxLayout()
            r.setSpacing(4)
            for label, spec in self.QUICK_OS_ACTIONS[row_idx : row_idx + 4]:
                btn = QPushButton(label, os_frame)
                btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
                btn.setFixedHeight(22)
                btn.setStyleSheet(
                    "QPushButton { background-color: rgba(18, 36, 58, 210); color: #ffd97d; "
                    "border: 1px solid rgba(255, 184, 48, 95); border-radius: 4px; font-size: 9px; font-weight: 700; }"
                    "QPushButton:hover { background-color: rgba(255, 184, 48, 85); color: #ffffff; }"
                )
                btn.clicked.connect(lambda _chk=False, s=dict(spec): self.dispatch_action(s))
                r.addWidget(btn)
            os_lay.addLayout(r)
        root.addWidget(os_frame)

        # Dynamic Context Command Matrix (Blender / Browser / Office / Launcher)
        self._deck_frame = QFrame(self)
        self._deck_layout = QVBoxLayout(self._deck_frame)
        self._deck_layout.setContentsMargins(0, 2, 0, 0)
        self._deck_layout.setSpacing(4)
        root.addWidget(self._deck_frame)

    def get_holo_overlay(self) -> UltronHoloProjectionOverlay:
        """Lazily instantiates the full-screen transparent Stark projection canvas."""
        if self._holo_overlay is None:
            self._holo_overlay = UltronHoloProjectionOverlay()
        return self._holo_overlay

    def toggle_projection_overlay(self) -> bool:
        self._projection_enabled = not self._projection_enabled
        self.btn_projection.setText("Holo Projection: ON" if self._projection_enabled else "Holo Projection: OFF")
        if self._projection_enabled and self.isVisible() and os.environ.get("QT_QPA_PLATFORM", "").lower() != "offscreen":
            ov = self.get_holo_overlay()
            ov.show()
            ov.ensure_transparent_overlay_exstyle()
        elif self._holo_overlay is not None:
            self._holo_overlay.hide()
        return self._projection_enabled

    def ensure_noactivate_exstyle(self) -> None:
        """Applies `WS_EX_NOACTIVATE | WS_EX_TOPMOST` Win32 extended styles so HUD clicks never steal focus."""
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
        except Exception as exc:
            logger.debug("ensure_noactivate_exstyle note: %s", exc)

    def showEvent(self, event: Any) -> None:
        super().showEvent(event)
        self.ensure_noactivate_exstyle()
        self._position_top_right()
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

    def _position_top_right(self) -> None:
        sw, _sh = win32_input.get_screen_size()
        self.move(max(16, sw - self.width() - 24), 44)

    def show_hud(self) -> None:
        self.show()
        self.ensure_noactivate_exstyle()
        if self._projection_enabled and os.environ.get("QT_QPA_PLATFORM", "").lower() != "offscreen":
            ov = self.get_holo_overlay()
            ov.show()
            ov.ensure_transparent_overlay_exstyle()
        if not self._poll_timer.isActive():
            self._poll_timer.start()

    def set_preview_reader(self, reader: Optional[Callable[[], Tuple[int, Optional[np.ndarray]]]]) -> None:
        self._preview_reader = reader

    def update_foreground_context(self) -> None:
        """Records `last_external_hwnd` whenever a non-Ultron app is foregrounded and updates deck."""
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

        target_mode = self._classify_deck_mode(self.last_external_exe, self.last_external_title)
        if not self._manual_launcher_pinned and target_mode != self._current_deck_mode:
            self._rebuild_deck_buttons(target_mode)
        tgt_name = self.last_external_exe or self.last_external_title or "Desktop"
        self.lbl_target.setText(f"Target: {tgt_name[:34]} (HWND={self.last_external_hwnd})")

    @staticmethod
    def _classify_deck_mode(exe: str, title: str) -> str:
        low = f"{exe} {title}".lower()
        if "blender" in low:
            return "blender"
        if any(k in low for k in ("msedge", "edge", "chrome", "firefox", "winword", "word", "excel", "powerpnt", "notepad", "code")):
            return "edge_office"
        return "launcher"

    def toggle_mode(self) -> None:
        """Toggles between Launcher Mode and Auto Context Matrix."""
        self._manual_launcher_pinned = not self._manual_launcher_pinned
        if self._manual_launcher_pinned:
            self.btn_mode.setText("Mode: Launcher")
            self._rebuild_deck_buttons("launcher")
        else:
            self.btn_mode.setText("Mode: Auto")
            mode = self._classify_deck_mode(self.last_external_exe, self.last_external_title)
            self._rebuild_deck_buttons(mode)

    def _clear_deck_buttons(self) -> None:
        self._action_buttons.clear()
        while self._deck_layout.count():
            item = self._deck_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
            elif item.layout() is not None:
                sub = item.layout()
                while sub.count():
                    si = sub.takeAt(0)
                    if si.widget():
                        si.widget().deleteLater()

    def _rebuild_deck_buttons(self, mode: str) -> None:
        self._current_deck_mode = mode
        self._clear_deck_buttons()

        if mode == "blender":
            items = self.BLENDER_DECK
        elif mode == "edge_office":
            items = self.EDGE_OFFICE_DECK
        else:
            items = [
                (lbl, {"kind": "launch_or_focus", "query": q, "cmd": cmd})
                for lbl, q, cmd in self.LAUNCHER_APPS
            ]

        row: Optional[QHBoxLayout] = None
        for idx, (label, spec) in enumerate(items):
            if idx % 2 == 0:
                row = QHBoxLayout()
                row.setSpacing(6)
                self._deck_layout.addLayout(row)
            btn = QPushButton(label, self._deck_frame)
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            btn.clicked.connect(lambda _chk=False, s=dict(spec): self.dispatch_action(s))
            if row is not None:
                row.addWidget(btn)
            self._action_buttons.append(btn)

    def get_card_rects_screen(self) -> List[Tuple[int, int, int, int]]:
        """Returns screen-space bounding boxes `(x1, y1, x2, y2)` of visible HUD action buttons."""
        if not self.isVisible():
            return []
        rects: List[Tuple[int, int, int, int]] = []
        for btn in self._action_buttons:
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
        """Hull-Gated Magnetic Snap: snaps smoothly to nearest HUD card center within 35px & <280 px/s."""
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
        """Executes HUD card action off Qt UI thread via `ThreadPoolExecutor(max_workers=2)`."""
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

            # Focus-safe external actuation: always restore last_external_hwnd BEFORE non-system keys
            keys_list = [str(k).lower() for k in spec.get("keys", [])]
            is_global_os = ("win" in keys_list) or str(spec.get("key", "")).lower().startswith(("volume_", "media_"))
            if target_hwnd and not is_global_os:
                win32_input.focus_window(target_hwnd)

            if kind == "hotkey":
                win32_input.send_hotkey([str(k) for k in spec.get("keys", [])])
            elif kind == "key":
                win32_input.press_key(str(spec.get("key", "")))
            elif kind == "blender_pie":
                rect = win32_input.get_window_rect(target_hwnd) if target_hwnd else (0, 0, 1920, 1080)
                vcx = rect[0] + int((rect[2] - rect[0]) * 0.44)
                vcy = rect[1] + int((rect[3] - rect[1]) * 0.48)
                win32_input.blender_pie_view(vcx, vcy, str(spec.get("dir", "front")))
        except Exception as exc:
            logger.debug("HUD worker action error (%s): %s", kind, exc)

    @Slot(str)
    def _on_status_note(self, text: str) -> None:
        self.lbl_target.setText(text[:48])

    def set_spatial_selection_box(self, bbox: Optional[Tuple[int, int, int, int]], mode: str = "") -> None:
        """Projects active Bimanual L-Frame or Air-Lasso crop bbox onto HUD & Stark Overlay."""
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
            self.btn_dial_mode.setText(f"Dial: {chosen.replace('_', ' ').title()} ▾")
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
        ):
            mark = "✓ " if cur == key else ""
            act = menu.addAction(f"{mark}{label}")
            act.triggered.connect(lambda _c=False, m=key: self._select_dial_mode(m))
        pos = self.btn_dial_mode.mapToGlobal(self.btn_dial_mode.rect().bottomLeft())
        menu.popup(pos)

    def _refresh_camera_button_label(self) -> None:
        try:
            from vision_gesture.gesture_controller import gesture_controller_manager

            info = gesture_controller_manager.get_camera_selection()
            name = str(info.get("name") or "Laptop")
            short = name if len(name) <= 18 else (name[:16] + "..")
            prefix = "📱" if info.get("is_virtual_or_phone") else "💻"
            self.btn_camera.setText(f"{prefix} {short} ▾")
        except Exception:
            self.btn_camera.setText("💻 Laptop ▾")

    def _select_hud_camera(self, selector: str) -> None:
        try:
            from vision_gesture.gesture_controller import gesture_controller_manager

            info = gesture_controller_manager.set_camera(selector, restart_if_running=True)
            self._refresh_camera_button_label()
            self.status_note_signal.emit(f"Camera -> [{info.get('index', 0)}] {info.get('name', selector)}")
        except Exception as exc:
            logger.debug("HUD camera switch error: %s", exc)

    def _open_camera_menu(self) -> None:
        """Opens a non-activating popup menu listing laptop, USB, and phone/virtual cameras."""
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
        menu.popup(pos)

    def _on_poll_tick(self) -> None:
        self.ensure_noactivate_exstyle()
        self.update_foreground_context()

        gs = state_store.snapshot().gesture
        self._arc_phase = (self._arc_phase + 8.0) % 360.0
        self._active_mode_cached = gs.active_gesture or "IDLE"
        self._arc_badge.set_state(self._arc_phase, self._active_mode_cached)

        self.lbl_gesture.setText(f"{gs.active_gesture} | {int(round(gs.fps))} FPS")
        if getattr(gs, "blender_raycast_target", ""):
            self.lbl_target.setText(f"3D Lock: {gs.blender_raycast_target[:36]}")
        if gs.camera_name and gs.camera_name != self._last_cam_name_cached and hasattr(self, "btn_camera"):
            self._last_cam_name_cached = gs.camera_name
            self._refresh_camera_button_label()

        # Pull 60 FPS gesture controller telemetry into Stark Viewport, Telemetry Strip & Projection Overlay
        try:
            from vision_gesture.gesture_controller import gesture_controller_manager

            telem = gesture_controller_manager.get_hud_telemetry()
            telem.setdefault("active_gesture", gs.active_gesture)
            telem.setdefault("pinch_ratio", gs.pinch_ratio)
            telem.setdefault("dial_deg", gs.dial_deg)
            telem.setdefault("dial_mode", getattr(gs, "dial_mode", "auto"))
            telem.setdefault("radial_sector", getattr(gs, "radial_sector", -1))
            telem.setdefault("fps", gs.fps)
            self.lbl_preview.set_telemetry(telem, self._arc_phase)
            self._telem_strip.set_telemetry(telem)
            if self._holo_overlay is not None:
                self._holo_overlay.update_telemetry(telem)
        except Exception:
            pass

        if self._preview_reader is not None:
            try:
                seq, frame = self._preview_reader()
                if frame is not None and seq != self._last_preview_seq:
                    self._last_preview_seq = seq
                    rgb = frame[:, :, ::-1].copy()
                    h, w, _ = rgb.shape
                    qimg = QImage(rgb.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()
                    pix = QPixmap.fromImage(qimg).scaled(
                        self.lbl_preview.width(),
                        self.lbl_preview.height(),
                        Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                        Qt.TransformationMode.FastTransformation,
                    )
                    self.lbl_preview.setPixmap(pix)
                    del rgb, frame
            except Exception:
                pass

    def closeEvent(self, event: Any) -> None:
        if self._poll_timer.isActive():
            self._poll_timer.stop()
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
