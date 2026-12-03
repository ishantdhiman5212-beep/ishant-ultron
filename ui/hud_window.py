"""
Project Ultron OMEGA-SPEC v5.0 - 60 FPS Cyberpunk Tactical HUD (`PySide6`)
Displays live LocalAgreement-2 streaming words, Kahn's DAG execution nodes,
Hydra Brain badge (`GROQ` / `GEMINI 2.5` / `QWEN 3B`), RTX 3050 NVML VRAM bar,
and dynamically transforms between Ultron (Gold/Cyan) and Ai Hoshino (Neon Pink/Sakura).
"""

from __future__ import annotations

import logging
import sys
from typing import Any, Dict, List

from PySide6.QtCore import QRect, Qt, QTimer
from PySide6.QtGui import QBrush, QColor, QFont, QLinearGradient, QPainter, QPen
from PySide6.QtWidgets import QApplication, QWidget

from config.persona import persona
from control.win32_kernel import win32_kernel
from core.state_store import state_store

logger = logging.getLogger("Ultron.HUDWindow")


class CyberpunkTacticalHUD(QWidget):
    """60 FPS frameless click-through Tactical HUD for both Ultron & Ai Hoshino."""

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
        self.w, self.h = 460, 235
        self.setGeometry(geo.width() - self.w - 22, 24, self.w, self.h)

        self._pulse = 0.0
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(16)  # 60 FPS

    def showEvent(self, event: Any) -> None:
        super().showEvent(event)
        if sys.platform == "win32":
            hwnd = int(self.winId())
            win32_kernel.exclude_window_from_capture(hwnd)
            win32_kernel.make_window_click_through(hwnd)

    def _tick(self) -> None:
        self._pulse = (self._pulse + 0.06) % 6.28318
        self.update()

    def paintEvent(self, event: Any) -> None:
        _ = event
        snap = state_store.snapshot()
        is_ai = persona.is_anime_mode()

        accent = QColor(255, 105, 180) if is_ai else QColor(255, 190, 50)
        secondary = QColor(120, 235, 255) if is_ai else QColor(50, 200, 255)
        bg = QColor(18, 12, 28, 215) if is_ai else QColor(10, 16, 28, 215)

        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)

        # Panel shell
        p.setBrush(QBrush(bg))
        p.setPen(QPen(accent, 1.6))
        p.drawRoundedRect(2, 2, self.width() - 4, self.height() - 4, 14, 14)

        # Header + Active Brain Badge
        p.setFont(QFont("Consolas", 10, QFont.Bold))
        p.setPen(accent)
        title = "AI HOSHINO // ASTRAL MATRIX" if is_ai else "ULTRON OMEGA v5.0 // SOVEREIGN"
        p.drawText(14, 24, title)

        brain_badge = f"{snap.brain.active_provider.upper()} | {snap.brain.active_key_slot}"
        p.setPen(secondary)
        p.setFont(QFont("Consolas", 8, QFont.Bold))
        p.drawText(self.width() - 185, 24, brain_badge)

        # Live streaming partial words
        p.setPen(QColor(235, 240, 250))
        p.setFont(QFont("Segoe UI", 9))
        live_words = snap.audio.partial_transcript or snap.audio.final_transcript or "Listening in full-duplex WASAPI..."
        p.drawText(QRect(14, 34, self.width() - 28, 38), Qt.TextWordWrap, f"MIC: {live_words[:120]}")

        # DAG Node checklist (top 3 nodes)
        y_dag = 82
        p.setFont(QFont("Consolas", 8))
        nodes: List[Dict[str, Any]] = snap.brain.last_dag_nodes[:3]
        if not nodes:
            p.setPen(QColor(150, 170, 190))
            p.drawText(14, y_dag + 12, "DAG: Standby (Reflex <5ms Ready)")
        else:
            for node in nodes:
                st = str(node.get("status", "PENDING"))
                col = QColor(80, 240, 140) if st == "DONE" else (QColor(255, 90, 90) if st == "FAILED" else secondary)
                p.setPen(col)
                p.drawText(14, y_dag + 12, f"[{node.get('step_id')}] {node.get('tool')} -> {st}")
                y_dag += 18

        # RTX 3050 NVML VRAM Bar
        bar_y = self.height() - 44
        p.setPen(QColor(190, 205, 225))
        p.setFont(QFont("Consolas", 8))
        p.drawText(
            14,
            bar_y - 6,
            f"RTX 3050 VRAM: {snap.brain.vram_used_mb:.0f} / {snap.brain.vram_total_mb:.0f} MB ({snap.brain.vram_pressure})",
        )
        bar_w = self.width() - 28
        p.setBrush(QBrush(QColor(35, 42, 60)))
        p.setPen(Qt.NoPen)
        p.drawRoundedRect(14, bar_y, bar_w, 10, 5, 5)

        ratio = max(0.0, min(1.0, snap.brain.vram_used_mb / max(1.0, snap.brain.vram_total_mb)))
        grad = QLinearGradient(14, bar_y, 14 + bar_w, bar_y)
        grad.setColorAt(0.0, secondary)
        grad.setColorAt(1.0, QColor(255, 80, 100) if ratio > 0.8 else accent)
        p.setBrush(QBrush(grad))
        p.drawRoundedRect(14, bar_y, int(bar_w * ratio), 10, 5, 5)

        # Live Vision + STT / Gesture footer
        scene = state_store.live_screen_scene
        lv_on = bool(snap.desktop.live_vision_enabled)
        lv_app = (getattr(scene, "foreground_exe", "") or snap.desktop.foreground_exe or "Desktop").replace(".exe", "")[:14]
        lv_nodes = snap.desktop.last_som_count
        lv_text = f"👁️ LIVE VISION: ON [Seeing: {lv_app} | {lv_nodes} UI nodes]" if lv_on else "👁️ LIVE VISION: OFF"
        p.setPen(secondary if lv_on else QColor(140, 155, 175))
        p.drawText(14, self.height() - 23, lv_text)

        p.setPen(QColor(160, 180, 205))
        p.drawText(
            14,
            self.height() - 10,
            f"STT: {snap.audio.stt_device.upper()} ({snap.audio.stt_model}) | GESTURE: {snap.gesture.active_gesture}",
        )
        p.end()
