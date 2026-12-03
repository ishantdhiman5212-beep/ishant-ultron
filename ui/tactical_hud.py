"""
Project Ultron v4.0 - Brahma Echo Holographic Tactical HUD
Inspired by Brahma Echo & Sagar Builds Holographic Orb:
- Concentric gyro reticle rings with radial audio frequency bars
- Dynamic Arc Reactor core pulsating with neural agent state colors
- Real-time live Operator & Ultron dialogue transcript feed
- Hardware telemetry sentries strictly enforcing <5GB RAM, <1.6GB VRAM, and <20GB SSD
- Win32 click-through transparency and WDA_EXCLUDEFROMCAPTURE self-occlusion shielding
"""

import sys
import math
import logging
from typing import Optional, Dict, Any, Tuple

from PySide6.QtCore import Qt, QTimer, QRect, QPoint, QPropertyAnimation, QEasingCurve, Slot
from PySide6.QtGui import (
    QPainter, QColor, QPen, QBrush, QFont, QRadialGradient,
    QLinearGradient, QPolygon
)
from PySide6.QtWidgets import QWidget, QApplication

from core.event_bus import event_bus
from core.state_machine import state_machine, AgentState
from core.hardware_governor import hardware_governor
from core.storage_janitor import storage_janitor
from control.win32_kernel import win32_kernel

logger = logging.getLogger("Ultron.TacticalHUD")


class TacticalHUD(QWidget):
    """Futuristic Brahma Echo holographic command deck with radial visualizer."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowFlags(
            Qt.FramelessWindowHint |
            Qt.WindowStaysOnTopHint |
            Qt.Tool |
            Qt.WindowDoesNotAcceptFocus
        )
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WA_ShowWithoutActivating, True)

        # Telemetry State
        self.current_state_name = "STANDBY"
        self.vram_used_mb = 0.0
        self.vram_total_mb = 4096.0
        self.ram_mb = 0.0
        self.ssd_gb = 0.0

        # Dialogue Transcript State
        self.operator_text = "Awaiting voice directive..."
        self.ultron_text = "Ultron v4.0 online. Neural matrices synchronized, sir."

        # Animation & Visual Effects
        self.pulse_phase = 0.0
        self.ring_rot_1 = 0.0
        self.ring_rot_2 = 0.0
        self.waveform_phase = 0.0
        self.is_minimized = False
        self.anim: Optional[QPropertyAnimation] = None

        # Screen Dimensions & Geometries
        screen = QApplication.primaryScreen().geometry()
        self.screen_w = screen.width()
        self.screen_h = screen.height()

        self.max_w, self.max_h = 560, 270
        self.min_w, self.min_h = 240, 68

        self.max_geometry = QRect(self.screen_w - self.max_w - 24, 30, self.max_w, self.max_h)
        self.min_geometry = QRect(self.screen_w - self.min_w - 24, self.screen_h - self.min_h - 45, self.min_w, self.min_h)
        self.setGeometry(self.max_geometry)

        # Connect Dialogue EventBus listener
        event_bus.subscribe("ui/dialogue_update", self._on_dialogue_update)

        # 30 FPS Render Loop
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._animation_tick)
        self.timer.start(33)

    def _on_dialogue_update(self, event_or_payload: Any) -> None:
        """Updates real-time speech dialogue text on the HUD."""
        payload = event_or_payload.payload if hasattr(event_or_payload, "payload") else event_or_payload
        if isinstance(payload, dict):
            if "user" in payload and payload["user"]:
                self.operator_text = str(payload["user"])[:90]
            if "ultron" in payload and payload["ultron"]:
                self.ultron_text = str(payload["ultron"])[:160]

    def showEvent(self, event) -> None:
        """Applies Win32 click-through and screen capture exclusion affinity."""
        super().showEvent(event)
        hwnd = int(self.winId())
        win32_kernel.exclude_window_from_capture(hwnd)
        win32_kernel.make_window_click_through(hwnd)
        logger.info("Tactical HUD displayed (Capture Excluded & Click-Through).")

    def animate_to_minimized(self) -> None:
        """Smoothly docks and shrinks HUD into the bottom-right corner."""
        if self.is_minimized:
            return
        logger.info("Minimizing Tactical HUD to corner matrix...")
        self.is_minimized = True
        self._run_geometry_animation(self.min_geometry)

    def animate_to_maximized(self) -> None:
        """Smoothly expands HUD into full Brahma Echo holographic command deck."""
        if not self.is_minimized:
            return
        logger.info("Maximizing Tactical HUD to full command deck...")
        self.is_minimized = False
        self._run_geometry_animation(self.max_geometry)

    def _run_geometry_animation(self, target_rect: QRect) -> None:
        """Executes smooth cubic easing transition between window coordinates."""
        if self.anim and self.anim.state() == QPropertyAnimation.Running:
            self.anim.stop()

        self.anim = QPropertyAnimation(self, b"geometry")
        self.anim.setDuration(350)
        self.anim.setEasingCurve(QEasingCurve.OutCubic)
        self.anim.setStartValue(self.geometry())
        self.anim.setEndValue(target_rect)
        self.anim.start()

    def _animation_tick(self) -> None:
        """Updates telemetry and triggers high-performance UI repaint."""
        self.pulse_phase += 0.08
        self.ring_rot_1 += 1.2
        self.ring_rot_2 -= 0.8
        self.waveform_phase += 0.18

        # Telemetry updates
        self.current_state_name = state_machine.current_state.name
        self.ram_mb = hardware_governor.get_process_ram_mb()
        vram_stats = hardware_governor.get_rtx3050_vram_mb()
        self.vram_used_mb = vram_stats["used_mb"]
        self.vram_total_mb = vram_stats["total_mb"]
        self.ssd_gb = storage_janitor.get_storage_telemetry()["total_gb"]

        self.update()

    def paintEvent(self, event) -> None:
        """Draws Brahma Echo holographic tactical HUD."""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setRenderHint(QPainter.TextAntialiasing)

        w = self.width()
        h = self.height()

        # Dynamic Cyber State Palettes
        state_palettes = {
            "STANDBY": (QColor(0, 225, 255), QColor(0, 90, 150)),       # Cyan Tech
            "LISTENING": (QColor(0, 255, 140), QColor(0, 130, 70)),     # Cyber Emerald
            "THINKING": (QColor(255, 190, 0), QColor(160, 110, 0)),     # Electric Amber
            "ACTING": (QColor(255, 25, 65), QColor(160, 15, 35)),       # Ultron Laser Crimson
            "WAITING_CONFIRMATION": (QColor(255, 100, 0), QColor(140, 50, 0)),
            "EMERGENCY_HALT": (QColor(255, 0, 0), QColor(100, 0, 0)),
            "SLEEP": (QColor(110, 120, 140), QColor(45, 50, 60))
        }
        primary, glow = state_palettes.get(
            self.current_state_name, (QColor(0, 225, 255), QColor(0, 90, 150))
        )

        if self.is_minimized:
            self._render_minimized_dock(painter, w, h, primary, glow)
        else:
            self._render_brahma_deck(painter, w, h, primary, glow)

        painter.end()

    def _render_minimized_dock(
        self, painter: QPainter, w: int, h: int, primary: QColor, glow: QColor
    ) -> None:
        """Renders ultra-compact Brahma Echo corner capsule."""
        # Cyber Glass Capsule
        bg_brush = QBrush(QColor(8, 12, 18, 235))
        border_pen = QPen(primary, 1.5)
        painter.setBrush(bg_brush)
        painter.setPen(border_pen)
        painter.drawRoundedRect(2, 2, w - 4, h - 4, 12, 12)

        # Pulsing Reactor Core
        cx, cy = 30, h // 2
        pulse_val = 0.5 + 0.5 * math.sin(self.pulse_phase)
        core_r = 10 + int(pulse_val * 4)

        # Rotating outer ring
        painter.setPen(QPen(QColor(primary.red(), primary.green(), primary.blue(), 140), 1.2, Qt.DashLine))
        painter.setBrush(Qt.NoBrush)
        painter.drawEllipse(QPoint(cx, cy), 18, 18)

        # Glowing Core
        core_grad = QRadialGradient(cx, cy, core_r)
        core_grad.setColorAt(0.0, QColor(255, 255, 255, int(210 + pulse_val * 45)))
        core_grad.setColorAt(0.6, primary)
        core_grad.setColorAt(1.0, QColor(0, 0, 0, 0))
        painter.setPen(Qt.NoPen)
        painter.setBrush(QBrush(core_grad))
        painter.drawEllipse(QPoint(cx, cy), core_r, core_r)

        # Text labels
        painter.setFont(QFont("Segoe UI", 9, QFont.Bold))
        painter.setPen(QColor(245, 250, 255))
        painter.drawText(60, 26, "ULTRON v4.0")

        painter.setFont(QFont("Segoe UI", 8, QFont.Bold))
        painter.setPen(primary)
        painter.drawText(60, 44, f"● {self.current_state_name}")

        # VRAM metric safe indicator
        painter.setFont(QFont("Consolas", 8))
        painter.setPen(QColor(140, 160, 180))
        painter.drawText(w - 76, 36, f"{self.vram_used_mb:.0f}M VRAM")

    def _render_brahma_deck(
        self, painter: QPainter, w: int, h: int, primary: QColor, glow: QColor
    ) -> None:
        """Renders full Brahma Echo holographic command deck."""
        # 1. Holographic Dark Glass Background
        bg_grad = QLinearGradient(0, 0, w, h)
        bg_grad.setColorAt(0.0, QColor(6, 9, 15, 240))
        bg_grad.setColorAt(1.0, QColor(12, 16, 26, 245))
        painter.setBrush(QBrush(bg_grad))
        painter.setPen(QPen(primary, 1.5))
        painter.drawRoundedRect(3, 3, w - 6, h - 6, 14, 14)

        # 2. Futuristic Corner Tech Brackets
        c_len = 20
        c_pen = QPen(primary, 2.5)
        painter.setPen(c_pen)
        # Top-Left
        painter.drawLine(3, 3 + c_len, 3, 3)
        painter.drawLine(3, 3, 3 + c_len, 3)
        # Top-Right
        painter.drawLine(w - 3 - c_len, 3, w - 3, 3)
        painter.drawLine(w - 3, 3, w - 3, 3 + c_len)
        # Bottom-Left
        painter.drawLine(3, h - 3 - c_len, 3, h - 3)
        painter.drawLine(3, h - 3, 3 + c_len, h - 3)
        # Bottom-Right
        painter.drawLine(w - 3 - c_len, h - 3, w - 3, h - 3)
        painter.drawLine(w - 3, h - 3, w - 3, h - 3 - c_len)

        # 3. Brahma Echo Holographic Audio Orb (Left Section)
        cx, cy = 88, 105
        pulse_val = 0.5 + 0.5 * math.sin(self.pulse_phase)

        # Concentric Outer Gyro Ring with Degree Ticks
        painter.setPen(QPen(QColor(primary.red(), primary.green(), primary.blue(), 75), 1.0))
        painter.setBrush(Qt.NoBrush)
        painter.drawEllipse(QPoint(cx, cy), 65, 65)

        for deg in range(0, 360, 30):
            rad = math.radians(deg + self.ring_rot_1)
            x1 = cx + int(60 * math.cos(rad))
            y1 = cy + int(60 * math.sin(rad))
            x2 = cx + int(66 * math.cos(rad))
            y2 = cy + int(66 * math.sin(rad))
            painter.drawLine(x1, y1, x2, y2)

        # Middle Segmented Rotating Ring
        rot_pen = QPen(primary, 2.0)
        painter.setPen(rot_pen)
        arc1 = int(self.ring_rot_1) % 360
        arc2 = int(self.ring_rot_2) % 360
        painter.drawArc(cx - 52, cy - 52, 104, 104, arc1 * 16, 70 * 16)
        painter.drawArc(cx - 52, cy - 52, 104, 104, (arc1 + 180) * 16, 70 * 16)
        painter.drawArc(cx - 40, cy - 40, 80, 80, arc2 * 16, 90 * 16)
        painter.drawArc(cx - 40, cy - 40, 80, 80, (arc2 + 180) * 16, 90 * 16)

        # Radial Holographic Audio Wavebars (36 rays pulsating around orb)
        for i in range(36):
            angle_rad = math.radians(i * 10)
            wave_amp = 0.5 + 0.5 * math.sin(self.waveform_phase + i * 0.5)
            bar_len = int(8 + wave_amp * 16)
            r_start = 34
            r_end = r_start + bar_len

            bx1 = cx + int(r_start * math.cos(angle_rad))
            by1 = cy + int(r_start * math.sin(angle_rad))
            bx2 = cx + int(r_end * math.cos(angle_rad))
            by2 = cy + int(r_end * math.sin(angle_rad))

            ray_col = QColor(
                primary.red(), primary.green(), primary.blue(),
                int(80 + 175 * wave_amp)
            )
            painter.setPen(QPen(ray_col, 1.5))
            painter.drawLine(bx1, by1, bx2, by2)

        # Glowing Arc Reactor Core (Brahma Eye)
        core_grad = QRadialGradient(cx, cy, 30)
        core_grad.setColorAt(0.0, QColor(255, 255, 255, int(220 + pulse_val * 35)))
        core_grad.setColorAt(0.4, QColor(primary.red(), primary.green(), primary.blue(), int(160 + pulse_val * 70)))
        core_grad.setColorAt(1.0, QColor(0, 0, 0, 0))
        painter.setPen(Qt.NoPen)
        painter.setBrush(QBrush(core_grad))
        core_radius = int(24 + pulse_val * 5)
        painter.drawEllipse(QPoint(cx, cy), core_radius, core_radius)

        # 4. Header & State Badge
        painter.setFont(QFont("Segoe UI", 12, QFont.Bold))
        painter.setPen(QColor(255, 255, 255))
        painter.drawText(175, 28, "PROJECT ULTRON v4.0")

        painter.setFont(QFont("Segoe UI", 8))
        painter.setPen(QColor(130, 150, 180))
        painter.drawText(175, 43, "BRAHMA ECHO OMNI-AGENT // ASUS TUF A15")

        # Status Pill Banner
        pill_rect = QRect(w - 146, 14, 134, 24)
        painter.setPen(QPen(primary, 1.2))
        pill_color = QColor(primary.red(), primary.green(), primary.blue(), 35)
        painter.setBrush(QBrush(pill_color))
        painter.drawRoundedRect(pill_rect, 6, 6)

        painter.setFont(QFont("Segoe UI", 8, QFont.Bold))
        painter.setPen(primary)
        painter.drawText(pill_rect, Qt.AlignCenter, f"● {self.current_state_name}")

        # 5. Live Dialogue Transcript Feed
        dialogue_x = 175
        dialogue_y = 56
        dialogue_w = w - dialogue_x - 12

        # Operator bubble
        painter.setFont(QFont("Segoe UI", 8, QFont.Bold))
        painter.setPen(QColor(0, 240, 255))
        painter.drawText(dialogue_x, dialogue_y + 12, "OPERATOR:")

        painter.setFont(QFont("Segoe UI", 8))
        painter.setPen(QColor(215, 225, 240))
        painter.drawText(dialogue_x + 65, dialogue_y + 12, self.operator_text)

        # Ultron response bubble
        painter.setFont(QFont("Segoe UI", 8, QFont.Bold))
        painter.setPen(QColor(0, 255, 140))
        painter.drawText(dialogue_x, dialogue_y + 30, "ULTRON:")

        painter.setFont(QFont("Segoe UI", 8))
        painter.setPen(QColor(240, 245, 255))
        painter.drawText(dialogue_x + 55, dialogue_y + 30, self.ultron_text)

        # Divider line
        painter.setPen(QPen(QColor(40, 55, 80), 1))
        painter.drawLine(dialogue_x, dialogue_y + 40, w - 16, dialogue_y + 40)

        # 6. Hardware Sentries (<5GB RAM, <1.6GB VRAM, <20GB SSD)
        sent_y = dialogue_y + 56
        painter.setFont(QFont("Consolas", 8, QFont.Bold))

        # Model RAM Ceiling (<5.0 GB)
        painter.setPen(QColor(140, 160, 185))
        painter.drawText(dialogue_x, sent_y, "MODEL RAM:")
        painter.setPen(QColor(0, 255, 140))
        painter.drawText(dialogue_x + 80, sent_y, f"{self.ram_mb:.0f} MB [< 5.0 GB CAP]")

        # RTX 3050 VRAM (<1.6 GB)
        sent_y += 20
        painter.setPen(QColor(140, 160, 185))
        painter.drawText(dialogue_x, sent_y, "RTX 3050 VRAM:")

        # Mini VRAM Bar
        bar_w = 120
        bar_h = 7
        bar_x = dialogue_x + 105
        bar_y = sent_y - 8
        painter.setPen(QPen(QColor(40, 50, 70), 1))
        painter.setBrush(QBrush(QColor(15, 20, 30)))
        painter.drawRoundedRect(bar_x, bar_y, bar_w, bar_h, 2, 2)

        vram_pct = min(1.0, max(0.0, self.vram_used_mb / 1600.0))
        fill_w = int(bar_w * vram_pct)
        if fill_w > 0:
            fill_grad = QLinearGradient(bar_x, bar_y, bar_x + bar_w, bar_y)
            fill_grad.setColorAt(0.0, QColor(0, 220, 255))
            fill_grad.setColorAt(1.0, primary)
            painter.setPen(Qt.NoPen)
            painter.setBrush(QBrush(fill_grad))
            painter.drawRoundedRect(bar_x, bar_y, fill_w, bar_h, 2, 2)

        painter.setFont(QFont("Consolas", 8))
        painter.setPen(QColor(220, 235, 250))
        painter.drawText(bar_x + bar_w + 6, sent_y, f"{self.vram_used_mb:.0f}M [<1.6G]")

        # SSD Cache (<20.0 GB) + Live Vision Indicator
        sent_y += 20
        painter.setFont(QFont("Consolas", 8, QFont.Bold))
        painter.setPen(QColor(140, 160, 185))
        painter.drawText(dialogue_x, sent_y, "NVMe SSD:")
        painter.setPen(QColor(255, 190, 0))
        painter.drawText(dialogue_x + 80, sent_y, f"{self.ssd_gb:.2f} / 20.0 GB [AUTO-VAC]")

        sent_y += 18
        try:
            from core.state_store import state_store

            ws = state_store.snapshot()
            scene = state_store.live_screen_scene
            lv_on = bool(ws.desktop.live_vision_enabled)
            lv_app = (getattr(scene, "foreground_exe", "") or ws.desktop.foreground_exe or "Desktop").replace(".exe", "")[:14]
            lv_nodes = ws.desktop.last_som_count
            lv_txt = f"LIVE VISION: ON [{lv_app} | {lv_nodes} UI nodes]" if lv_on else "LIVE VISION: OFF"
            painter.setPen(QColor(0, 230, 255) if lv_on else QColor(140, 155, 175))
            painter.drawText(dialogue_x, sent_y, lv_txt)
        except Exception:
            pass

        # 7. Bottom Frequency Waveform Visualizer
        wave_y = h - 18
        num_bars = 42
        spacing = (w - 24) / num_bars

        for i in range(num_bars):
            sine_val = math.sin(self.waveform_phase + (i * 0.35))
            bar_height = max(3, int((0.5 + 0.5 * sine_val) * 12))
            bx = int(12 + i * spacing)
            by = wave_y - bar_height

            bar_color = QColor(
                int(primary.red() * 0.7 + 0.3 * 0),
                int(primary.green() * 0.7 + 0.3 * 240),
                int(primary.blue() * 0.7 + 0.3 * 255),
                int(90 + 165 * (bar_height / 12))
            )
            painter.setPen(Qt.NoPen)
            painter.setBrush(QBrush(bar_color))
            painter.drawRoundedRect(bx, by, int(spacing * 0.65), bar_height, 2, 2)


def start_hud_app() -> Optional[QApplication]:
    """Helper to initialize and show HUD."""
    app = QApplication.instance()
    if not app:
        app = QApplication(sys.argv)
    hud = TacticalHUD()
    hud.show()
    return app
