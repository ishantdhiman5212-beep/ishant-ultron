"""
Project Ultron OMEGA-SPEC v5.0 - Win32 Click-Through Set-of-Marks Target Overlay
Uses `WS_EX_TRANSPARENT | WS_EX_LAYERED` + `WDA_EXCLUDEFROMCAPTURE` so numbered
target reticles `[1]..[N]` float cleanly over the desktop without blocking mouse
clicks or polluting `mss` screen captures.
"""

from __future__ import annotations

import logging
import sys
from typing import Any, Dict, List

from PySide6.QtCore import QRect, Qt, QTimer
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import QApplication, QWidget

from config.persona import persona
from control.win32_kernel import win32_kernel
from core.event_bus import event_bus

logger = logging.getLogger("Ultron.SoMOverlay")


class SoMTargetOverlay(QWidget):
    """Fullscreen transparent click-through Set-of-Marks reticle overlay."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowFlags(
            Qt.FramelessWindowHint
            | Qt.WindowStaysOnTopHint
            | Qt.Tool
            | Qt.WindowDoesNotAcceptFocus
        )
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WA_ShowWithoutActivating, True)

        screen = QApplication.primaryScreen()
        geo = screen.geometry() if screen else QRect(0, 0, 1920, 1080)
        self.setGeometry(geo)

        self._marks: List[Dict[str, Any]] = []
        self._auto_hide_timer = QTimer(self)
        self._auto_hide_timer.setSingleShot(True)
        self._auto_hide_timer.timeout.connect(self.clear_marks)

        event_bus.subscribe("ui/som_marks", self._on_som_marks)

    def showEvent(self, event: Any) -> None:
        super().showEvent(event)
        if sys.platform == "win32":
            hwnd = int(self.winId())
            win32_kernel.exclude_window_from_capture(hwnd)
            win32_kernel.make_window_click_through(hwnd)

    def _on_som_marks(self, ev: Any) -> None:
        payload = ev.payload if hasattr(ev, "payload") else ev
        if isinstance(payload, dict):
            self.set_marks(payload.get("marks", []))

    def set_marks(self, marks: List[Dict[str, Any]], ttl_ms: int = 4000) -> None:
        self._marks = list(marks or [])
        if self._marks:
            self._auto_hide_timer.start(ttl_ms)
        self.update()

    def clear_marks(self) -> None:
        self._marks.clear()
        self.update()

    def paintEvent(self, event: Any) -> None:
        _ = event
        if not self._marks:
            return
        is_ai = persona.is_anime_mode()
        ring_color = QColor(255, 110, 190, 220) if is_ai else QColor(0, 230, 255, 220)
        pill_bg = QColor(90, 15, 65, 225) if is_ai else QColor(12, 30, 55, 225)

        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.setFont(QFont("Consolas", 9, QFont.Bold))

        for m in self._marks:
            x, y, w, h = m.get("rect", (0, 0, 0, 0))
            mid = m.get("id", 0)
            p.setPen(QPen(ring_color, 1.8))
            p.setBrush(Qt.NoBrush)
            p.drawRoundedRect(x, y, w, h, 4, 4)

            badge = f"[{mid}]"
            bx = max(0, x)
            by = max(18, y)
            p.setBrush(QBrush(pill_bg))
            p.setPen(QPen(ring_color, 1.0))
            p.drawRoundedRect(bx, by - 18, 34, 18, 4, 4)
            p.setPen(QColor(255, 255, 255))
            p.drawText(bx + 4, by - 4, badge)
        p.end()
