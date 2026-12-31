"""
Project Ultron v4.0 - Peak Futuristic Multimodal Intelligence Agent
Inspired by sagartamang.com/projects/ultron & Avengers: Age of Ultron.

Featuring Two Distinct Bespoke AAA Interfaces with Instant Dynamic Transformation:
1. ULTRON SOVEREIGN COCKPIT (Gold Mode):
   - Peak Sagar Builds Three.js-style Layered Holographic Orb in Molten Gold / Amber.
   - Spiral Inner Core, Oblique Laser Scan Rings, 8 Floating 3D Code-Text Sprites.
   - High-Speed Typewriter Dialogue Streamer, Quantum Harmonics, 360 Recon Radar,
     Acoustic Spectrogram DSP Equalizer, and In-RAM DDR5 Neural Cortex.
2. AI HOSHINO ASSISTANT (Pink Mode):
   - Peak Sagar Builds Three.js-style Layered Holographic Orb in Radiant Neon Pink / Star Sakura.
   - Astral Matrix HUD visualizers in deep cosmic glass.
   - High-speed conversational speech recognition with 1.76s pause tolerance.
"""

import sys
import os
# Force Qt RHI / OpenGL software rasterization into 16GB DDR5 System RAM to spare RTX 3050 VRAM (~150-300 MB saved)
os.environ.setdefault("QT_OPENGL", "software")
os.environ.setdefault("QSG_RHI_BACKEND", "software")
import gc
import faulthandler
import math
import time
import random
import logging
from logging.handlers import RotatingFileHandler
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple

import numpy as np

from PySide6.QtCore import (
    Qt, QTimer, QRect, QRectF, QLineF, QPoint, Signal, Slot, QObject, QPointF, QSize,
    QPropertyAnimation, QEasingCurve, QEvent
)
from PySide6.QtGui import (
    QPainter, QColor, QPen, QBrush, QFont, QRadialGradient,
    QLinearGradient, QConicalGradient, QPainterPath, QPolygonF, QPixmap, QIcon, QImage, QMouseEvent,
    QTextCursor
)
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QLineEdit, QTextEdit, QProgressBar,
    QFrame, QSizePolicy, QStackedWidget, QMenu, QComboBox
)

# Project Ultron Core Subsystems
from config.settings import settings
from config.persona import persona
from core.state_machine import state_machine, AgentState
from core.state_store import state_store
from core.hardware_governor import hardware_governor
from core.storage_janitor import storage_janitor
from core.event_bus import event_bus
from core.task_manager import task_manager
from audio.wake_word_daemon import wake_word_daemon
from audio.tts_ultron_voice import ultron_voice
from audio.stt_whisper import whisper_stt
from vision.dual_camera_manager import dual_camera_manager
from vision.hand_gesture_engine import hand_gesture_engine
from vision.live_screen_vision import live_screen_vision
from automation.live_screen_observer import live_screen_observer
from vision_gesture.gesture_controller import gesture_controller_manager
from agent.model_router import model_router
from agent.omni_orchestrator import omni_orchestrator
from agent.ai_quality_enhancer import ai_quality_enhancer
from agent.emotion_engine import emotion_engine
from agent.in_ram_cortex import in_ram_cortex
from control.laptop_controller import laptop_controller
from main import UltronSupervisor, UISignalBridge
from ui.topological_hud_widget import TopologicalHudWidget

# Logging
log_dir = settings.DATA_ROOT / "runtime_cache"
log_dir.mkdir(parents=True, exist_ok=True)
log_file = log_dir / "ultron_desktop.log"

_log_handlers: List[logging.Handler] = [RotatingFileHandler(str(log_file), maxBytes=2 * 1024 * 1024, backupCount=2, encoding="utf-8")]
if sys.stdout is not None:
    _log_handlers.insert(0, logging.StreamHandler(sys.stdout))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [%(name)s]: %(message)s",
    datefmt="%H:%M:%S",
    handlers=_log_handlers,
)
logger = logging.getLogger("Ultron.DesktopApp")


# =============================================================================
# 1. PEAK SAGAR BUILDS THREE.JS-STYLE HOLOGRAPHIC ORB WIDGET
# =============================================================================

class PeakFuturisticHolographicOrbWidget(QWidget):
    """
    Sagar Builds (sagartamang.com/projects/ultron) inspired Three.js 3D Holographic Orb.
    Features:
    - Multi-Layered Wireframe Shells: Outer geodesic shell + middle latitude/longitude rings
    - Animated Spiral / Helix Inner Core: Rotating golden ratio logarithmic spiral vortex
    - High-Speed Oblique Scan Rings: Sweeping tilted laser scan rings slicing through the orb
    - 8 Floating 3D Holographic Code-Text Sprites: 3D data snippet tags rotating with camera
    - Ambient Swirling Particle Debris & Quantum Dust Cloud
    - Central Blinding Aperture Singularity with Multi-Stage Optical Bloom
    - 12 Major Radial Data Highway Conduits with Synced Action Potential Packets
    - Interactive Mouse Parallax & Smooth Inertia
    """

    def __init__(self, theme: str = "gold", parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(420, 420)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMouseTracking(True)

        self.theme = theme  # 'gold' or 'pink'
        self.is_speaking = False

        # 3D Euler Angles & Inertia
        self.auto_yaw = 0.0
        self.auto_pitch = 0.0
        self.auto_roll = 0.0
        self.target_yaw_offset = 0.0
        self.target_pitch_offset = 0.0
        self.yaw_offset = 0.0
        self.pitch_offset = 0.0
        self.phase = 0.0
        self.scan_phase = 0.0
        self.breath_phase = 0.0
        self._last_tick_ts = time.perf_counter()

        # 4-State Lerp Transition Engine (0.3s smooth crossfade across IDLE / LISTENING / PROCESSING / SPEAKING)
        self.visual_state: str = "IDLE"
        self._prev_visual_state: str = "IDLE"
        self.audio_energy: float = 0.0
        self._shockwaves: List[Dict[str, float]] = []  # expanding holographic pulse rings
        self._last_peak_wave_ts: float = 0.0
        if theme == "pink":
            self._cur_p_rgb: List[float] = [218.0, 48.0, 168.0]
            self._cur_s_rgb: List[float] = [255.0, 168.0, 224.0]
        else:
            self._cur_p_rgb: List[float] = [26.0, 130.0, 245.0]
            self._cur_s_rgb: List[float] = [255.0, 195.0, 55.0]
        self._cur_zoom: float = 1.0
        self._cur_speed: float = 0.58
        self._cur_vortex: float = 0.05
        self._cur_disp: float = 0.0
        self._cur_float_amp: float = 7.0

        self._build_sagar_ultron_geometry()
        self._build_astral_idol_geometry()

        self.external_clock = False
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._on_tick)
        self.timer.start(16)

    def advance_frame(self) -> None:
        self.step_state_animation()
        self.update()

    def set_theme(self, theme: str) -> None:
        self.theme = theme
        self.update()

    def set_speech_text(self, text: str) -> None:
        pass

    def set_expression(self, expr: str, hold_seconds: float = 3.5) -> None:
        pass

    def _build_sagar_ultron_geometry(self) -> None:
        self.nodes: List[Dict[str, Any]] = []
        self.axons: List[Dict[str, Any]] = []
        self.meridians: List[List[Tuple[float, float, float]]] = []
        self.latitude_rings: List[List[Tuple[float, float, float]]] = []
        self.highways: List[List[Tuple[float, float, float]]] = []

        # 1. OUTER GEODESIC WIREFRAME SHELL
        lat_angles = [-60.0, -40.0, -20.0, 0.0, 20.0, 40.0, 60.0]
        for lat_deg in lat_angles:
            lat_rad = math.radians(lat_deg)
            r_ring = math.cos(lat_rad) * 0.92
            z_ring = math.sin(lat_rad) * 0.92
            ring_pts = []
            num_pts = 24
            for k in range(num_pts):
                phi = (k / float(num_pts)) * 2.0 * math.pi
                x = r_ring * math.cos(phi)
                y = r_ring * math.sin(phi) * 0.94
                z = z_ring
                ring_pts.append((x, y, z))

                if k % 2 == 0:
                    self.nodes.append({
                        "x": x, "y": y, "z": z,
                        "radius_base": 2.2 if (k % 4 == 0) else 1.4,
                        "pulse_phase": phi * 2.0,
                        "energy": 0.85 if (k % 4 == 0) else 0.5,
                        "is_hub": (k % 4 == 0),
                        "layer": "latitude"
                    })
            self.latitude_rings.append(ring_pts)

        # 12 Meridian longitudes
        for m in range(12):
            phi = (m / 12.0) * 2.0 * math.pi
            arc_pts = []
            for t_step in range(13):
                theta = (t_step / 12.0) * math.pi
                r = 0.92
                x = r * math.sin(theta) * math.cos(phi)
                y = r * math.sin(theta) * math.sin(phi) * 0.94
                z = r * math.cos(theta)
                arc_pts.append((x, y, z))
                if t_step % 2 == 0 and t_step not in (0, 12):
                    self.nodes.append({
                        "x": x, "y": y, "z": z,
                        "radius_base": 1.7,
                        "pulse_phase": theta + phi,
                        "energy": 0.7,
                        "is_hub": False,
                        "layer": "meridian"
                    })
            self.meridians.append(arc_pts)

        # 2. INNER DENSE CEREBRAL SHELL (Fibonacci spiral on dual lobes - Marvel Ultron Neural Brain)
        num_fib = 80
        golden_ratio = (1.0 + math.sqrt(5.0)) / 2.0
        for side in (-1.0, 1.0):
            center_x = side * 0.22
            for i in range(num_fib):
                idx = i + 0.5
                phi = 2.0 * math.pi * idx / golden_ratio
                cos_theta = 1.0 - (2.0 * idx) / float(num_fib)
                sin_theta = math.sqrt(max(0.0, 1.0 - cos_theta * cos_theta))
                r = 0.62 + 0.09 * math.sin(idx * 0.52)

                x = center_x + (r * sin_theta * math.cos(phi)) * 0.82
                y = (r * sin_theta * math.sin(phi)) * 0.89
                z = (r * cos_theta) * 0.93

                self.nodes.append({
                    "x": x, "y": y, "z": z,
                    "radius_base": 2.4 if (i % 7 == 0) else 1.5,
                    "pulse_phase": phi + float(side),
                    "energy": 0.92 if (i % 7 == 0) else 0.58,
                    "is_hub": (i % 7 == 0),
                    "layer": "cerebral"
                })

        # Central Thalamus Mind-Stone Core Cluster (Marvel Ultron Singularity)
        for c_i in range(35):
            c_phi = (c_i / 35.0) * 2.0 * math.pi * golden_ratio
            c_r = 0.08 + 0.22 * (c_i / 35.0)
            c_elev = math.sin(c_i * 1.4) * 0.18
            self.nodes.append({
                "x": c_r * math.cos(c_phi),
                "y": c_r * math.sin(c_phi) * 0.92,
                "z": c_elev,
                "radius_base": 2.8 if (c_i % 5 == 0) else 1.8,
                "pulse_phase": c_phi * 1.5,
                "energy": 1.0 if (c_i % 5 == 0) else 0.75,
                "is_hub": True,
                "layer": "thalamus_core"
            })

        # 3. STRUCTURED AXONS (Interconnected Neural Synapses)
        total_nodes = len(self.nodes)
        for i in range(total_nodes):
            n1 = self.nodes[i]
            dists = []
            for j in range(total_nodes):
                if i == j:
                    continue
                n2 = self.nodes[j]
                dx, dy, dz = n1["x"] - n2["x"], n1["y"] - n2["y"], n1["z"] - n2["z"]
                dist_sq = dx * dx + dy * dy + dz * dz
                if dist_sq < 0.095:
                    dists.append((dist_sq, j))
            dists.sort(key=lambda t: t[0])
            for _, j in dists[:2]:
                if j > i:
                    self.axons.append({"from": i, "to": j, "dist": math.sqrt(_)})
        # Pre-sort axons by static midpoint Z once instead of sorting 60x/sec inside paintEvent
        self.axons.sort(key=lambda ax: (self.nodes[ax["from"]]["z"] + self.nodes[ax["to"]]["z"]) * 0.5)

        # 4. 12 MAJOR RADIAL DATA HIGHWAYS
        for h_i in range(12):
            ang = (h_i / 12.0) * 2.0 * math.pi
            pitch_elev = math.radians(18.0 * (1 if h_i % 2 == 0 else -1))
            hw_pts = []
            for step in range(8):
                rad = 0.18 + (step / 7.0) * 0.90
                hx = rad * math.cos(ang) * math.cos(pitch_elev)
                hy = rad * math.sin(ang) * math.cos(pitch_elev) * 0.94
                hz = rad * math.sin(pitch_elev)
                hw_pts.append((hx, hy, hz))
            self.highways.append(hw_pts)

        # 5. SPIRAL INNER CORE HELIX
        self.spiral_pts: List[Tuple[float, float, float]] = []
        num_spiral_pts = 64
        for sp in range(num_spiral_pts):
            t = sp / float(num_spiral_pts)
            theta_sp = t * 6.0 * math.pi
            r_sp = 0.04 + 0.32 * t
            z_sp = (t - 0.5) * 0.26
            sx = r_sp * math.cos(theta_sp)
            sy = r_sp * math.sin(theta_sp) * 0.94
            sz = z_sp
            self.spiral_pts.append((sx, sy, sz))

        # 6. Floating data tags removed per Ishu's explicit directive (clean Marvel Ultron aesthetic)
        self.floating_tags = []

        # 7. ACTION POTENTIAL PACKETS (Synaptic Energy Surges)
        self.packets: List[Dict[str, Any]] = []
        for p_i in range(48):
            self.packets.append({
                "highway_idx": p_i % len(self.highways),
                "progress": (p_i / 48.0),
                "speed": 0.009 + (p_i % 4) * 0.004,
                "dir": 1 if (p_i % 2 == 0) else -1
            })

        # 8. AMBIENT SWIRLING PARTICLES (Golden Quantum Dust)
        self.particles: List[Dict[str, Any]] = []
        for prt in range(75):
            ang = (prt / 75.0) * 2.0 * math.pi
            r_prt = 0.38 + 0.68 * ((prt * 7) % 10) / 10.0
            self.particles.append({
                "r": r_prt,
                "angle": ang,
                "speed": 0.012 * (1.0 if prt % 2 == 0 else -1.0) * (1.2 / (1.0 + r_prt)),
                "z": 0.30 * math.sin(ang * 2.5),
                "size": 1.4 if prt % 2 == 0 else 2.2
            })

        # 9. Pre-pack NumPy SIMD arrays for lockstep 60+ FPS matrix projection
        self._nodes_np = np.array([[n["x"], n["y"], n["z"]] for n in self.nodes], dtype=np.float64)
        self._nodes_phase_np = np.array([float(n.get("pulse_phase", i * 0.35)) for i, n in enumerate(self.nodes)], dtype=np.float64)
        self._nodes_hub_np = np.array([bool(n["is_hub"]) for n in self.nodes], dtype=bool)
        self._axon_from_np = np.array([ax["from"] for ax in self.axons], dtype=np.int32)
        self._axon_to_np = np.array([ax["to"] for ax in self.axons], dtype=np.int32)
        self._lat_np = np.array(self.latitude_rings, dtype=np.float64)  # (7, 48, 3)
        self._mer_np = np.array(self.meridians, dtype=np.float64)       # (12, 25, 3)
        self._hw_np = np.array(self.highways, dtype=np.float64)         # (12, 8, 3)

    def _build_astral_idol_geometry(self) -> None:
        """
        Builds Ultron-grade 3D parametric Astral Seraph geometry for Female AI (Ai Hoshino):
        - Twin counter-tilted 3D Lissajous Crown Ribbons wrapping the cerebral shell
        - 16 Faceted 3D Constellation Diamond Nodes + Sacred Web links
        - 12 Inner 3D Lotus Prism Petals orbiting the Twin-Starlight Aperture
        """
        self.astral_ribbons: List[List[Tuple[float, float, float]]] = []
        for tilt_deg, phase_off in ((38.0, 0.0), (-38.0, math.pi / 3.0)):
            rad_t = math.radians(tilt_deg)
            cos_t, sin_t = math.cos(rad_t), math.sin(rad_t)
            pts: List[Tuple[float, float, float]] = []
            steps = 84
            for k in range(steps + 1):
                phi = (k / float(steps)) * 2.0 * math.pi
                r_wave = 1.03 + 0.06 * math.cos(3.0 * phi + phase_off)
                lx = r_wave * math.cos(phi)
                ly = r_wave * math.sin(phi) * 0.94
                lz = 0.24 * math.sin(3.0 * phi + phase_off)
                ry = ly * cos_t - lz * sin_t
                rz = ly * sin_t + lz * cos_t
                pts.append((lx, ry, rz))
            self.astral_ribbons.append(pts)

        self.astral_constellation_stars: List[Dict[str, Any]] = []
        golden_ratio = (1.0 + math.sqrt(5.0)) / 2.0
        for s_i in range(16):
            idx = s_i + 0.5
            phi = 2.0 * math.pi * idx / golden_ratio
            cos_th = 1.0 - (2.0 * idx) / 16.0
            sin_th = math.sqrt(max(0.0, 1.0 - cos_th * cos_th))
            r_st = 1.06 + 0.05 * (1.0 if s_i % 2 == 0 else -1.0)
            self.astral_constellation_stars.append({
                "x": r_st * sin_th * math.cos(phi),
                "y": r_st * sin_th * math.sin(phi) * 0.94,
                "z": r_st * cos_th,
                "size": 3.4 if s_i % 4 == 0 else 2.4,
                "major": (s_i % 4 == 0),
                "phase": phi,
            })

        self.astral_links: List[Tuple[int, int]] = []
        for i in range(len(self.astral_constellation_stars)):
            si = self.astral_constellation_stars[i]
            dists = []
            for j in range(len(self.astral_constellation_stars)):
                if i == j:
                    continue
                sj = self.astral_constellation_stars[j]
                d2 = (si["x"] - sj["x"]) ** 2 + (si["y"] - sj["y"]) ** 2 + (si["z"] - sj["z"]) ** 2
                dists.append((d2, j))
            dists.sort(key=lambda t: t[0])
            for _, j in dists[:2]:
                if j > i:
                    self.astral_links.append((i, j))

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        w, h = max(1, self.width()), max(1, self.height())
        pos = event.position()
        nx = (pos.x() - (w / 2.0)) / (w / 2.0)
        ny = (pos.y() - (h / 2.0)) / (h / 2.0)
        self.target_yaw_offset = nx * 32.0
        self.target_pitch_offset = -ny * 24.0
        super().mouseMoveEvent(event)

    def leaveEvent(self, event) -> None:
        self.target_yaw_offset = 0.0
        self.target_pitch_offset = 0.0
        super().leaveEvent(event)

    def _resolve_visual_state(self) -> str:
        """Maps live AgentState + active TTS playback onto 4 unmistakable 3D orb states."""
        if getattr(ultron_voice, "is_speaking", False):
            return "SPEAKING"
        st = state_machine.current_state
        if st == AgentState.LISTENING:
            return "LISTENING"
        if st in (AgentState.THINKING, AgentState.ACTING):
            return "PROCESSING"
        return "IDLE"

    def _target_visual_params(self, vis_state: str) -> Dict[str, Any]:
        """Returns color palette + kinetic animation targets for each 3D orb state."""
        if vis_state == "SPEAKING":
            if self.theme == "pink":
                return {
                    "p_rgb": (255.0, 42.0, 178.0),   # Vibrant Magenta
                    "s_rgb": (235.0, 200.0, 255.0),  # Starlight Violet-White
                    "speed": 1.62,
                    "zoom": 1.07,
                    "vortex": 0.25,
                    "disp": 0.11,
                    "float_amp": 2.0,
                }
            return {
                "p_rgb": (255.0, 38.0, 68.0),        # Vibrant Ultron Crimson
                "s_rgb": (255.0, 120.0, 44.0),       # Incandescent Ember Glow
                "speed": 1.62,
                "zoom": 1.07,
                "vortex": 0.25,
                "disp": 0.11,
                "float_amp": 2.0,
            }
        if vis_state == "LISTENING":
            return {
                "p_rgb": (0.0, 255.0, 155.0),        # Bright Emerald-Green
                "s_rgb": (0.0, 232.0, 255.0),        # Crisp Cyan Highlight
                "speed": 1.24,
                "zoom": 1.15,                        # Camera subtly zooms in while listening
                "vortex": 0.14,
                "disp": 0.03,
                "float_amp": 2.5,
            }
        if vis_state == "PROCESSING":
            return {
                "p_rgb": (185.0, 68.0, 255.0),       # Intense Arcane Purple
                "s_rgb": (255.0, 175.0, 0.0),        # High-Energy Amber
                "speed": 2.85,                       # High-speed orbital rings & vortex
                "zoom": 1.04,
                "vortex": 1.0,
                "disp": 0.06,
                "float_amp": 1.2,
            }
        # IDLE state: distinct Ultron Stark Holo vs Ai Astral Starlight Sakura Core
        if self.theme == "pink":
            return {
                "p_rgb": (218.0, 48.0, 168.0),
                "s_rgb": (255.0, 168.0, 224.0),
                "speed": 0.62,
                "zoom": 1.00,
                "vortex": 0.06,
                "disp": 0.0,
                "float_amp": 7.5,
            }
        return {
            "p_rgb": (26.0, 130.0, 245.0),
            "s_rgb": (255.0, 195.0, 55.0),
            "speed": 0.56,
            "zoom": 1.00,
            "vortex": 0.04,
            "disp": 0.0,
            "float_amp": 7.5,
        }

    def step_state_animation(self, dt: Optional[float] = None) -> None:
        """Advances 4-state 0.3s eased crossfades, audio energy, particles, and camera dynamics."""
        now = time.perf_counter()
        if dt is None:
            dt = max(0.001, min(0.15, now - self._last_tick_ts))
        self._last_tick_ts = now

        is_spk = getattr(ultron_voice, "is_speaking", False)
        out_rms = float(getattr(ultron_voice, "current_output_rms", 0.0) or 0.0)
        in_rms = float(getattr(wake_word_daemon, "last_rms", 0.0) or 0.0)
        active_rms = out_rms if is_spk else in_rms
        target_energy = min(1.0, active_rms * 7.5)
        self.audio_energy = 0.62 * getattr(self, "audio_energy", 0.0) + 0.38 * target_energy

        self.visual_state = self._resolve_visual_state()
        if self.visual_state != self._prev_visual_state:
            self._prev_visual_state = self.visual_state
            self._shockwaves.append({"progress": 0.0, "speed": 1.45, "width": 2.4})
        elif self.audio_energy > 0.52 and (now - self._last_peak_wave_ts) > 0.35:
            self._last_peak_wave_ts = now
            self._shockwaves.append({"progress": 0.0, "speed": 1.65, "width": 1.8})

        next_waves: List[Dict[str, float]] = []
        for sw in self._shockwaves[-5:]:
            sw["progress"] += sw["speed"] * dt
            if sw["progress"] < 1.0:
                next_waves.append(sw)
        self._shockwaves = next_waves

        tgt = self._target_visual_params(self.visual_state)

        # Exponential smooth crossfade settling across ~0.30s
        alpha = min(1.0, 1.0 - math.exp(-dt * (3.4 / 0.30)))
        for idx in range(3):
            self._cur_p_rgb[idx] += (tgt["p_rgb"][idx] - self._cur_p_rgb[idx]) * alpha
            self._cur_s_rgb[idx] += (tgt["s_rgb"][idx] - self._cur_s_rgb[idx]) * alpha
        self._cur_zoom += (tgt["zoom"] - self._cur_zoom) * alpha
        self._cur_speed += (tgt["speed"] - self._cur_speed) * alpha
        self._cur_vortex += (tgt["vortex"] - self._cur_vortex) * alpha
        self._cur_disp += (tgt["disp"] - self._cur_disp) * alpha
        self._cur_float_amp += (tgt["float_amp"] - self._cur_float_amp) * alpha

        emo_prof = emotion_engine.get_hud_emotion_profile(self.theme)
        emo_speed = float(emo_prof.get("speed_mult", 1.0))
        rms_boost = 1.0 + min(1.05, self.audio_energy * (1.25 if self.visual_state in ("LISTENING", "SPEAKING") else 0.7))
        speed_mult = self._cur_speed * rms_boost * emo_speed

        step_scale = dt / 0.016
        self.auto_yaw = (self.auto_yaw + 0.38 * speed_mult * step_scale) % 360.0
        self.auto_pitch = math.sin(self.phase * 0.28) * 5.2
        self.auto_roll = math.cos(self.phase * 0.20) * 3.6
        self.phase += 0.034 * speed_mult * step_scale
        self.breath_phase += 0.032 * step_scale
        self.scan_phase = (self.scan_phase + 0.045 * speed_mult * step_scale) % (2.0 * math.pi)

        self.yaw_offset += (self.target_yaw_offset - self.yaw_offset) * min(1.0, 0.08 * step_scale)
        self.pitch_offset += (self.target_pitch_offset - self.pitch_offset) * min(1.0, 0.08 * step_scale)

        for pkt in self.packets:
            pkt["progress"] += pkt["speed"] * pkt["dir"] * speed_mult * step_scale
            if pkt["progress"] > 1.0:
                pkt["progress"] = 0.0
            elif pkt["progress"] < 0.0:
                pkt["progress"] = 1.0

        for prt in self.particles:
            prt["angle"] = (prt["angle"] + prt["speed"] * speed_mult * (1.0 + self._cur_vortex * 1.8) * step_scale) % (2.0 * math.pi)

    def _on_tick(self) -> None:
        if self.external_clock or not self.isVisible() or state_machine.current_state == AgentState.SLEEP:
            return
        win = self.window()
        if win is not None and win.isMinimized():
            return
        self.step_state_animation()
        if self.timer.interval() != 16:
            self.timer.setInterval(16)
        self.update()

    def _prepare_frame_projection(self) -> None:
        """Caches frame-level Euler trig & 3x3 NumPy projection matrix once per paintEvent."""
        total_yaw = math.radians(self.auto_yaw + self.yaw_offset)
        total_pitch = math.radians(self.auto_pitch + self.pitch_offset)
        total_roll = math.radians(self.auto_roll)
        cy, sy = math.cos(total_yaw), math.sin(total_yaw)
        cp, sp = math.cos(total_pitch), math.sin(total_pitch)
        cr, sr = math.cos(total_roll), math.sin(total_roll)
        self._proj_trig = (
            cy, sy, cp, sp, cr, sr,
            2.85 / max(0.75, self._cur_zoom),
            self._cur_disp * (0.35 + self.audio_energy * 1.45),
            self.phase * 4.8,
        )
        ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
        rp = np.array([[1.0, 0.0, 0.0], [0.0, cp, sp], [0.0, -sp, cp]], dtype=np.float64)
        rr = np.array([[cr, sr, 0.0], [-sr, cr, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        self._rot_mat = (ry @ rp) @ rr

    def _project_batch(
        self,
        pts_np: np.ndarray,
        cx: float,
        cy: float,
        r_scale: float,
        phases: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized NumPy 3D->2D perspective projection returning `(sx, sy, factor, depth_alpha)`."""
        trig = self._proj_trig
        cam_dist, disp_mag, disp_base = trig[6], trig[7], trig[8]
        pts = pts_np
        if phases is not None and disp_mag > 0.002:
            wave = (1.0 + disp_mag * np.sin(disp_base + phases))[:, None]
            pts = pts * wave
        rot = pts @ self._rot_mat
        z2 = rot[:, 2]
        denom = np.maximum(0.35, cam_dist + z2)
        factor = cam_dist / denom
        sx = cx + rot[:, 0] * r_scale * factor
        sy = cy + rot[:, 1] * r_scale * factor
        alpha = np.clip((z2 + 1.2) / 2.4, 0.12, 1.0)
        return sx, sy, factor, alpha

    def _project_3d(self, x: float, y: float, z: float, cx: float, cy: float, r_scale: float, displace_phase: float = 0.0) -> Tuple[float, float, float, float]:
        trig = getattr(self, "_proj_trig", None)
        if trig is None:
            self._prepare_frame_projection()
            trig = self._proj_trig

        cos_y, sin_y, cos_p, sin_p, cos_r, sin_r, cam_dist, disp_mag, disp_base_phase = trig
        if disp_mag > 0.002 and displace_phase != 0.0:
            radial_wave = 1.0 + disp_mag * math.sin(disp_base_phase + displace_phase)
            x *= radial_wave
            y *= radial_wave
            z *= radial_wave

        x1 = x * cos_y - z * sin_y
        z1 = x * sin_y + z * cos_y
        y2 = y * cos_p - z1 * sin_p
        z2 = y * sin_p + z1 * cos_p
        x3 = x1 * cos_r - y2 * sin_r
        y3 = x1 * sin_r + y2 * cos_r

        factor = cam_dist / max(0.35, (cam_dist + z2))
        screen_x = cx + x3 * r_scale * factor
        screen_y = cy + y3 * r_scale * factor
        depth_alpha = max(0.12, min(1.0, (z2 + 1.2) / 2.4))
        return screen_x, screen_y, factor, depth_alpha

    def paintEvent(self, event) -> None:
        self._prepare_frame_projection()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        w, h = self.width(), self.height()
        breath_offset = math.sin(self.breath_phase) * self._cur_float_amp
        breath_scale = 1.0 + (0.025 if self.visual_state == "IDLE" else 0.015) * math.sin(self.breath_phase * 1.15)
        listen_expand = 1.0 + (self.audio_energy * 0.16 if self.visual_state == "LISTENING" else self.audio_energy * 0.08)
        cx, cy = w / 2.0, (h / 2.0) + breath_offset
        r_scale = min(w, h) * 0.44 * breath_scale * listen_expand * min(1.18, self._cur_zoom)

        pr = max(0, min(255, int(round(self._cur_p_rgb[0]))))
        pg = max(0, min(255, int(round(self._cur_p_rgb[1]))))
        pb = max(0, min(255, int(round(self._cur_p_rgb[2]))))
        sr_c = max(0, min(255, int(round(self._cur_s_rgb[0]))))
        sg_c = max(0, min(255, int(round(self._cur_s_rgb[1]))))
        sb_c = max(0, min(255, int(round(self._cur_s_rgb[2]))))

        c_primary = QColor(pr, pg, pb)
        c_secondary = QColor(sr_c, sg_c, sb_c)
        c_core = QColor(255, 255, 255) if self.visual_state in ("LISTENING", "SPEAKING") or self.theme == "pink" else QColor(235, 248, 255)
        c_accent = QColor(min(255, sr_c + 20), min(255, sg_c + 25), min(255, sb_c + 35))
        c_hud = QColor(pr, min(255, pg + 25), min(255, pb + 25), 175)

        # 1. OPTICAL BLOOM (cached QPixmap to avoid rebuilding full-widget QRadialGradient every frame)
        r_bloom_bucket = int(round(r_scale / 8.0)) * 8
        bloom_key = (w, h, c_primary.red(), c_primary.green(), c_primary.blue(), r_bloom_bucket)
        if getattr(self, "_bloom_cache_key", None) != bloom_key or getattr(self, "_bloom_pixmap", None) is None:
            bloom_pm = QPixmap(w, h)
            bloom_pm.fill(Qt.transparent)
            bp = QPainter(bloom_pm)
            bg_glow = QRadialGradient(cx, cy, max(8.0, float(r_bloom_bucket)) * 1.35)
            bg_glow.setColorAt(0.0, QColor(c_primary.red(), c_primary.green(), c_primary.blue(), 55))
            bg_glow.setColorAt(0.45, QColor(c_primary.red(), c_primary.green(), c_primary.blue(), 18))
            bg_glow.setColorAt(1.0, QColor(0, 0, 0, 0))
            bp.setBrush(QBrush(bg_glow))
            bp.setPen(Qt.NoPen)
            bp.drawRect(0, 0, w, h)
            bp.end()
            self._bloom_cache_key = bloom_key
            self._bloom_pixmap = bloom_pm
        painter.drawPixmap(0, 0, self._bloom_pixmap)

        # 2. MARVEL ULTRON CONCENTRIC TECH GYRO-RINGS
        self._draw_marvel_gyro_tech_rings(painter, cx, cy, r_scale, c_hud, c_secondary)

        # 3. HIGH-SPEED OBLIQUE SCAN RINGS
        self._draw_scan_rings(painter, cx, cy, r_scale, c_primary, c_secondary)

        # Disable software AA on dense interior wireframe/axons/points (~4x faster CPU rasterization), keep AA on hero gyro/iris rings
        painter.setRenderHint(QPainter.Antialiasing, False)

        # 4. STRUCTURED LATITUDE RINGS (vectorized NumPy + batched drawLines)
        lat_flat = self._lat_np.reshape(-1, 3)
        lsx, lsy, _, la = self._project_batch(lat_flat, cx, cy, r_scale)
        n_lat_rings, n_lat_pts = self._lat_np.shape[0], self._lat_np.shape[1]
        lsx_r = lsx.reshape(n_lat_rings, n_lat_pts).tolist()
        lsy_r = lsy.reshape(n_lat_rings, n_lat_pts).tolist()
        la_r = la.reshape(n_lat_rings, n_lat_pts).mean(axis=1).tolist()
        for r_i in range(n_lat_rings):
            xs, ys = lsx_r[r_i], lsy_r[r_i]
            ring_lines = [QLineF(xs[k], ys[k], xs[(k + 1) % n_lat_pts], ys[(k + 1) % n_lat_pts]) for k in range(n_lat_pts)]
            painter.setPen(QPen(QColor(c_secondary.red(), c_secondary.green(), c_secondary.blue(), int(45 + la_r[r_i] * 70)), 1.0))
            painter.drawLines(ring_lines)

        # 5. STRUCTURED MERIDIAN ARCS (vectorized NumPy + batched drawLines)
        mer_flat = self._mer_np.reshape(-1, 3)
        msx, msy, _, ma = self._project_batch(mer_flat, cx, cy, r_scale)
        n_mer, n_mer_pts = self._mer_np.shape[0], self._mer_np.shape[1]
        msx_r = msx.reshape(n_mer, n_mer_pts).tolist()
        msy_r = msy.reshape(n_mer, n_mer_pts).tolist()
        ma_r = ma.reshape(n_mer, n_mer_pts).mean(axis=1).tolist()
        for m_i in range(n_mer):
            xs, ys = msx_r[m_i], msy_r[m_i]
            mer_lines = [QLineF(xs[k], ys[k], xs[k + 1], ys[k + 1]) for k in range(n_mer_pts - 1)]
            painter.setPen(QPen(QColor(c_primary.red(), c_primary.green(), c_primary.blue(), int(35 + ma_r[m_i] * 65)), 0.9))
            painter.drawLines(mer_lines)

        # 6. 12 MAJOR RADIAL DATA HIGHWAYS (single batched drawLines)
        hw_flat = self._hw_np.reshape(-1, 3)
        hsx, hsy, _, _ = self._project_batch(hw_flat, cx, cy, r_scale)
        hsx_r = hsx.reshape(12, 8).tolist()
        hsy_r = hsy.reshape(12, 8).tolist()
        hw_lines: List[QLineF] = []
        for h_i in range(12):
            xs, ys = hsx_r[h_i], hsy_r[h_i]
            for k in range(7):
                hw_lines.append(QLineF(xs[k], ys[k], xs[k + 1], ys[k + 1]))
        painter.setPen(QPen(QColor(c_accent.red(), c_accent.green(), c_accent.blue(), 130), 1.3))
        painter.drawLines(hw_lines)

        # 7. ACTION POTENTIAL PACKETS (vectorized + single drawPoints RoundCap)
        pkt_xyz = np.empty((len(self.packets), 3), dtype=np.float64)
        for p_idx, pkt in enumerate(self.packets):
            hw = self.highways[pkt["highway_idx"]]
            prog = pkt["progress"]
            total_segs = len(hw) - 1
            cur_seg = min(int(prog * total_segs), total_segs - 1)
            seg_t = (prog * total_segs) - cur_seg
            p0, p1 = hw[cur_seg], hw[cur_seg + 1]
            pkt_xyz[p_idx, 0] = p0[0] + (p1[0] - p0[0]) * seg_t
            pkt_xyz[p_idx, 1] = p0[1] + (p1[1] - p0[1]) * seg_t
            pkt_xyz[p_idx, 2] = p0[2] + (p1[2] - p0[2]) * seg_t
        psx, psy, _, _ = self._project_batch(pkt_xyz, cx, cy, r_scale)
        pkt_pts = [QPointF(float(x), float(y)) for x, y in zip(psx.tolist(), psy.tolist())]
        painter.setPen(QPen(QColor(255, 255, 255, 230), 5.2, Qt.SolidLine, Qt.RoundCap))
        painter.drawPoints(pkt_pts)

        # 8 & 9. PROJECT ALL NODES ONCE + DRAW DEPTH-BUCKETED AXONS + BATCHED NODES
        nsx, nsy, _, nalpha = self._project_batch(self._nodes_np, cx, cy, r_scale, phases=self._nodes_phase_np)
        nsx_l = nsx.tolist()
        nsy_l = nsy.tolist()
        na_l = nalpha.tolist()

        if len(self._axon_from_np) > 0:
            ax_i = self._axon_from_np
            ax_j = self._axon_to_np
            ax_a = 0.5 * (nalpha[ax_i] + nalpha[ax_j])
            x1s, y1s = nsx[ax_i].tolist(), nsy[ax_i].tolist()
            x2s, y2s = nsx[ax_j].tolist(), nsy[ax_j].tolist()
            ax_far: List[QLineF] = []
            ax_mid: List[QLineF] = []
            ax_near: List[QLineF] = []
            for idx_a, av in enumerate(ax_a.tolist()):
                ln = QLineF(x1s[idx_a], y1s[idx_a], x2s[idx_a], y2s[idx_a])
                if av < 0.35:
                    ax_far.append(ln)
                elif av < 0.70:
                    ax_mid.append(ln)
                else:
                    ax_near.append(ln)
            sr, sg, sb = c_secondary.red(), c_secondary.green(), c_secondary.blue()
            for bucket, alpha_val, pen_w in (
                (ax_far, 48, 0.7),
                (ax_mid, 85, 0.95),
                (ax_near, 128, 1.2),
            ):
                if bucket:
                    painter.setPen(QPen(QColor(sr, sg, sb, alpha_val), pen_w))
                    painter.drawLines(bucket)

        hubs = self._nodes_hub_np.tolist()
        pts_far: List[QPointF] = []
        pts_mid: List[QPointF] = []
        pts_near: List[QPointF] = []
        hub_pts_back: List[QPointF] = []
        hub_pts_front: List[QPointF] = []
        for idx_n in range(len(nsx_l)):
            pt = QPointF(nsx_l[idx_n], nsy_l[idx_n])
            av = na_l[idx_n]
            if hubs[idx_n]:
                (hub_pts_back if av < 0.55 else hub_pts_front).append(pt)
            else:
                if av < 0.38:
                    pts_far.append(pt)
                elif av < 0.72:
                    pts_mid.append(pt)
                else:
                    pts_near.append(pt)

        sr, sg, sb = c_secondary.red(), c_secondary.green(), c_secondary.blue()
        ar, ag, ab = c_accent.red(), c_accent.green(), c_accent.blue()
        for pts_b, col, width in (
            (pts_far, QColor(sr, sg, sb, 105), 2.5),
            (pts_mid, QColor(sr, sg, sb, 175), 3.2),
            (pts_near, QColor(sr, sg, sb, 240), 3.9),
        ):
            if pts_b:
                painter.setPen(QPen(col, width, Qt.SolidLine, Qt.RoundCap))
                painter.drawPoints(pts_b)
        if hub_pts_back:
            painter.setPen(QPen(QColor(ar, ag, ab, 75), 7.5, Qt.SolidLine, Qt.RoundCap))
            painter.drawPoints(hub_pts_back)
            painter.setPen(QPen(QColor(255, 255, 255, 165), 3.4, Qt.SolidLine, Qt.RoundCap))
            painter.drawPoints(hub_pts_back)
        if hub_pts_front:
            painter.setPen(QPen(QColor(ar, ag, ab, 115), 9.6, Qt.SolidLine, Qt.RoundCap))
            painter.drawPoints(hub_pts_front)
            painter.setPen(QPen(QColor(255, 255, 255, 245), 4.6, Qt.SolidLine, Qt.RoundCap))
            painter.drawPoints(hub_pts_front)

        # 10. DUAL COUNTER-ROTATING SPIRAL VORTEX & SYNAPTIC SHOCKWAVE
        self._draw_spiral_vortex(painter, cx, cy, r_scale, c_accent, c_primary)
        painter.setRenderHint(QPainter.Antialiasing, True)

        # 11. CENTRAL BLINDING APERTURE LENS WITH OPTICAL IRIS BLADES (Audio reactive)
        is_spk = getattr(ultron_voice, "is_speaking", False)
        spk_scale = 1.28 if is_spk else (1.0 + 0.05 * math.sin(self.phase * 2.1))

        core_sx, core_sy, core_factor, _ = self._project_3d(0.0, 0.0, 0.0, cx, cy, r_scale)
        core_rad = r_scale * 0.175 * core_factor * spk_scale

        # Cached Multi-Stage Core Volumetric Bloom QPixmap sprite (replaces 6 software radial/alpha ellipses per frame)
        cr_bucket = max(12, int(round(core_rad / 4.0)) * 4)
        cb_key = (cr_bucket, pr, pg, pb, sr_c, sg_c, sb_c)
        if getattr(self, "_core_bloom_key", None) != cb_key or getattr(self, "_core_bloom_pm", None) is None:
            half_sz = int(cr_bucket * 3.3) + 4
            pm_cb = QPixmap(half_sz * 2, half_sz * 2)
            pm_cb.fill(Qt.transparent)
            cp = QPainter(pm_cb)
            cp.setRenderHint(QPainter.Antialiasing)
            cp.setPen(Qt.NoPen)
            for b_step, b_mult in enumerate((3.2, 2.3, 1.6, 1.1, 0.7)):
                b_alpha = max(6, int(42 - b_step * 6))
                cp.setBrush(QBrush(QColor(pr, pg, pb, b_alpha)))
                cp.drawEllipse(QPointF(half_sz, half_sz), cr_bucket * b_mult, cr_bucket * b_mult)
            cg = QRadialGradient(half_sz, half_sz, cr_bucket * 0.62)
            cg.setColorAt(0.0, QColor(255, 255, 255, 255))
            cg.setColorAt(0.42, QColor(sr_c, sg_c, sb_c, 235))
            cg.setColorAt(1.0, QColor(pr, pg, pb, 0))
            cp.setBrush(QBrush(cg))
            cp.drawEllipse(QPointF(half_sz, half_sz), cr_bucket * 0.62, cr_bucket * 0.62)
            cp.end()
            self._core_bloom_key = cb_key
            self._core_bloom_pm = pm_cb
        cb_pm = self._core_bloom_pm
        painter.drawPixmap(int(core_sx - cb_pm.width() * 0.5), int(core_sy - cb_pm.height() * 0.5), cb_pm)

        if self.theme == "pink":
            # 12 Rotating Sakura Prism Petals surrounding Female AI's Starlight Core
            petal_rot = self.phase * 0.65
            for p_i in range(12):
                ang_p = petal_rot + (p_i / 12.0) * 2.0 * math.pi
                p_tip = QPointF(core_sx + core_rad * 1.24 * math.cos(ang_p), core_sy + core_rad * 1.24 * math.sin(ang_p))
                p_l = QPointF(core_sx + core_rad * 0.72 * math.cos(ang_p - 0.19), core_sy + core_rad * 0.72 * math.sin(ang_p - 0.19))
                p_r = QPointF(core_sx + core_rad * 0.72 * math.cos(ang_p + 0.19), core_sy + core_rad * 0.72 * math.sin(ang_p + 0.19))
                p_base = QPointF(core_sx + core_rad * 0.45 * math.cos(ang_p), core_sy + core_rad * 0.45 * math.sin(ang_p))
                petal_path = QPainterPath(p_base)
                petal_path.lineTo(p_l)
                petal_path.lineTo(p_tip)
                petal_path.lineTo(p_r)
                petal_path.closeSubpath()
                p_fill = QColor(c_secondary.red(), c_secondary.green(), c_secondary.blue(), 88 if (p_i % 2 == 0) else 52)
                painter.setPen(QPen(QColor(255, 225, 245, 175), 1.0))
                painter.setBrush(QBrush(p_fill))
                painter.drawPath(petal_path)

            # Counter-Rotating Outer 6-Point & Inner 4-Point Hoshino Starlight Crystals
            self._draw_star_polygon(painter, core_sx, core_sy, core_rad * 0.88, core_rad * 0.30, 6, -self.phase * 0.9, QColor(255, 150, 225, 195), QColor(255, 255, 255, 110), 1.3)
            self._draw_star_polygon(painter, core_sx, core_sy, core_rad * 0.62, core_rad * 0.17, 4, self.phase * 1.35, QColor(255, 255, 255, 245), QColor(255, 245, 255, 230), 1.4)
        else:
            # 12 Optical Aperture Iris Blades & Radial Rays (Stark Ultron Reactor - batched)
            num_blades = 12
            blade_rot = self.phase * 0.8
            blade_lines = []
            for b_i in range(num_blades):
                ang_b = blade_rot + (b_i / float(num_blades)) * 2.0 * math.pi
                ang_next = ang_b + 0.36
                blade_lines.append(QLineF(
                    core_sx + core_rad * 0.56 * math.cos(ang_b),
                    core_sy + core_rad * 0.56 * math.sin(ang_b),
                    core_sx + core_rad * 1.15 * math.cos(ang_next),
                    core_sy + core_rad * 1.15 * math.sin(ang_next),
                ))
            painter.setPen(QPen(QColor(c_core.red(), c_core.green(), c_core.blue(), 135), 1.1))
            painter.drawLines(blade_lines)

            pen_ap = QPen(c_core)
            pen_ap.setWidthF(2.0)
            painter.setPen(pen_ap)
            painter.setBrush(Qt.NoBrush)
            painter.drawEllipse(QPointF(core_sx, core_sy), core_rad * 0.65, core_rad * 0.65)
            painter.setPen(QPen(QColor(c_secondary.red(), c_secondary.green(), c_secondary.blue(), 170), 1.1, Qt.DashLine))
            painter.drawEllipse(QPointF(core_sx, core_sy), core_rad * 0.92, core_rad * 0.92)

        if self.theme == "pink":
            self._draw_astral_idol_layers(painter, cx, cy, r_scale, c_primary, c_secondary, c_accent)

        # 12. AMBIENT SWIRLING PARTICLES (vectorized NumPy + batched drawPoints RoundCap)
        vortex_pull = 1.0 - self._cur_vortex * 0.28 * math.sin(self.phase * 3.0)
        prt_xyz = np.empty((len(self.particles), 3), dtype=np.float64)
        prt_phases = np.empty(len(self.particles), dtype=np.float64)
        for idx_p, prt in enumerate(self.particles):
            v_angle = prt["angle"] + self._cur_vortex * 0.45 * math.sin(self.phase * 2.5 + idx_p)
            r_dyn = prt["r"] * vortex_pull
            prt_xyz[idx_p, 0] = r_dyn * math.cos(v_angle)
            prt_xyz[idx_p, 1] = r_dyn * math.sin(v_angle) * 0.94
            prt_xyz[idx_p, 2] = prt["z"] + self._cur_vortex * 0.14 * math.cos(v_angle * 2.0)
            prt_phases[idx_p] = v_angle
        ppsx, ppsy, _, ppalpha = self._project_batch(prt_xyz, cx, cy, r_scale, phases=prt_phases)
        prt_back: List[QPointF] = []
        prt_front: List[QPointF] = []
        for x_p, y_p, a_p in zip(ppsx.tolist(), ppsy.tolist(), ppalpha.tolist()):
            (prt_back if a_p < 0.5 else prt_front).append(QPointF(x_p, y_p))
        ar, ag, ab = c_accent.red(), c_accent.green(), c_accent.blue()
        if prt_back:
            painter.setPen(QPen(QColor(ar, ag, ab, 140), 2.8, Qt.SolidLine, Qt.RoundCap))
            painter.drawPoints(prt_back)
        if prt_front:
            painter.setPen(QPen(QColor(ar, ag, ab, 235), 4.0, Qt.SolidLine, Qt.RoundCap))
            painter.drawPoints(prt_front)

        # 13. STATE-SPECIFIC FX: Audio Equalizer Crown, Radar Sweep, Synaptic Arcs, & Shockwaves
        if self.visual_state in ("SPEAKING", "LISTENING"):
            num_rays = 36
            eq_boost = 0.24 if self.visual_state == "SPEAKING" else 0.16
            eq_lines: List[QLineF] = []
            for r_i in range(num_rays):
                ang = (r_i / float(num_rays)) * 2.0 * math.pi + self.phase * 0.22
                harm = 0.45 + 0.55 * abs(math.sin(r_i * 0.55 + self.phase * 3.2))
                spike = (0.04 + self.audio_energy * eq_boost) * harm
                ca, sa = math.cos(ang), math.sin(ang)
                eq_lines.append(QLineF(cx + r_scale * 0.96 * ca, cy + r_scale * 0.96 * sa, cx + r_scale * (0.96 + spike) * ca, cy + r_scale * (0.96 + spike) * sa))
            painter.setPen(QPen(QColor(c_accent.red(), c_accent.green(), c_accent.blue(), int(95 + self.audio_energy * 140)), 1.6))
            painter.drawLines(eq_lines)

        if self.visual_state == "LISTENING":
            sweep_grad = QConicalGradient(QPointF(cx, cy), -math.degrees(self.phase * 2.4))
            sweep_grad.setColorAt(0.0, QColor(0, 255, 175, 72))
            sweep_grad.setColorAt(0.16, QColor(0, 235, 255, 18))
            sweep_grad.setColorAt(0.28, QColor(0, 0, 0, 0))
            painter.setPen(Qt.NoPen)
            painter.setBrush(QBrush(sweep_grad))
            painter.drawEllipse(QPointF(cx, cy), r_scale * 1.06, r_scale * 1.06)

        if self.visual_state == "PROCESSING":
            # Synaptic lightning accelerator arcs flashing between orbital rings
            for arc_k in range(4):
                a0 = self.phase * (2.6 + arc_k * 0.35) + arc_k * (math.pi / 2.0)
                a1 = a0 + 0.55
                r_mid = r_scale * (0.86 + 0.12 * math.sin(self.phase * 4.0 + arc_k))
                p_start = QPointF(cx + r_scale * 0.72 * math.cos(a0), cy + r_scale * 0.72 * math.sin(a0))
                p_ctrl = QPointF(cx + r_mid * math.cos((a0 + a1) * 0.5), cy + r_mid * math.sin((a0 + a1) * 0.5))
                p_end = QPointF(cx + r_scale * 1.08 * math.cos(a1), cy + r_scale * 1.08 * math.sin(a1))
                bolt = QPainterPath(p_start)
                bolt.quadTo(p_ctrl, p_end)
                painter.setPen(QPen(QColor(255, 210, 120, 185), 1.6))
                painter.setBrush(Qt.NoBrush)
                painter.drawPath(bolt)

        if self.theme == "pink":
            # 4-point Oshi no Ko idol starlight sparkles orbiting the sphere
            star_lines: List[QLineF] = []
            for sp_i in range(6):
                sp_ang = self.phase * 0.55 + (sp_i / 6.0) * 2.0 * math.pi
                sp_r = r_scale * (1.08 + 0.08 * math.sin(self.phase * 1.8 + sp_i))
                sx_star = cx + sp_r * math.cos(sp_ang)
                sy_star = cy + sp_r * math.sin(sp_ang) * 0.88
                st_len = 4.5 + 2.5 * (0.5 + 0.5 * math.sin(self.phase * 3.5 + sp_i * 1.7))
                star_lines.append(QLineF(sx_star - st_len, sy_star, sx_star + st_len, sy_star))
                star_lines.append(QLineF(sx_star, sy_star - st_len, sx_star, sy_star + st_len))
            painter.setPen(QPen(QColor(255, 240, 255, 190), 1.2))
            painter.drawLines(star_lines)

        for sw in getattr(self, "_shockwaves", []):
            prog = sw["progress"]
            sw_r = r_scale * (0.42 + prog * 0.92)
            sw_alpha = int(max(0, min(255, (1.0 - prog) * 180)))
            painter.setPen(QPen(QColor(c_accent.red(), c_accent.green(), c_accent.blue(), sw_alpha), sw["width"] * (1.0 - 0.5 * prog)))
            painter.setBrush(Qt.NoBrush)
            painter.drawEllipse(QPointF(cx, cy), sw_r, sw_r)

        painter.end()

    def _draw_spiral_vortex(self, painter: QPainter, cx: float, cy: float, r_scale: float, c_accent: QColor, c_prim: QColor) -> None:
        sp_base = getattr(self, "_spiral_base_np", None)
        if sp_base is None:
            arr = np.array(self.spiral_pts, dtype=np.float64)
            r_sp = np.hypot(arr[:, 0], arr[:, 1])
            ang_sp = np.arctan2(arr[:, 1], arr[:, 0])
            sp_base = np.column_stack((r_sp, ang_sp, arr[:, 2]))
            self._spiral_base_np = sp_base
        r_sp, ang_sp, sz = sp_base[:, 0], sp_base[:, 1], sp_base[:, 2]
        for sign, col, width in ((1.0, c_accent, 1.5), (-1.0, c_prim, 1.1)):
            ang = ang_sp + (self.phase * 2.0 * sign)
            pts_np = np.column_stack((r_sp * np.cos(ang), r_sp * np.sin(ang), sz * sign))
            sx, sy, _, _ = self._project_batch(pts_np, cx, cy, r_scale)
            xs, ys = sx.tolist(), sy.tolist()
            lines = [QLineF(xs[k], ys[k], xs[k + 1], ys[k + 1]) for k in range(len(xs) - 1)]
            painter.setPen(QPen(QColor(col.red(), col.green(), col.blue(), 155), width))
            painter.drawLines(lines)

    @staticmethod
    def _draw_star_polygon(
        painter: QPainter,
        cx: float,
        cy: float,
        r_outer: float,
        r_inner: float,
        points: int,
        rot_rad: float,
        pen_color: QColor,
        brush_color: QColor,
        pen_width: float = 1.2,
    ) -> None:
        """Draws a razor-sharp faceted star crystal (Oshi no Ko Starlight motif)."""
        path = QPainterPath()
        total = max(4, points * 2)
        for k in range(total + 1):
            ang = rot_rad + (k / float(total)) * 2.0 * math.pi
            r = r_outer if (k % 2 == 0) else r_inner
            px = cx + r * math.cos(ang)
            py = cy + r * math.sin(ang)
            if k == 0:
                path.moveTo(px, py)
            else:
                path.lineTo(px, py)
        path.closeSubpath()
        painter.setPen(QPen(pen_color, pen_width))
        painter.setBrush(QBrush(brush_color))
        painter.drawPath(path)

    def _draw_astral_idol_layers(
        self,
        painter: QPainter,
        cx: float,
        cy: float,
        r_scale: float,
        c_prim: QColor,
        c_sec: QColor,
        c_accent: QColor,
    ) -> None:
        """
        Renders Female AI's signature 3D holographic layers on top of the cerebral sphere:
        - Twin counter-precessing 3D Lissajous Crown Ribbons
        - 16 Orbital Constellation Diamond Star Nodes & sacred filaments
        """
        # 1. Twin Counter-Precessing 3D Lissajous Crown Ribbons
        for r_idx, ribbon in enumerate(getattr(self, "astral_ribbons", [])):
            path = QPainterPath()
            rot_r = self.phase * (0.45 if r_idx == 0 else -0.55)
            c_rot, s_rot = math.cos(rot_r), math.sin(rot_r)
            first = True
            for (rx0, ry0, rz0) in ribbon:
                rx = rx0 * c_rot - ry0 * s_rot
                ry = rx0 * s_rot + ry0 * c_rot
                sx, sy, _, _ = self._project_3d(rx, ry, rz0, cx, cy, r_scale)
                if first:
                    path.moveTo(sx, sy)
                    first = False
                else:
                    path.lineTo(sx, sy)
            path.closeSubpath()
            col_r = QColor(c_sec.red(), c_sec.green(), c_sec.blue(), 145) if r_idx == 0 else QColor(255, 225, 250, 115)
            painter.setPen(QPen(col_r, 1.55 if r_idx == 0 else 1.15))
            painter.setBrush(Qt.NoBrush)
            painter.drawPath(path)

        # 2. 3D Faceted Constellation Star Nodes & Gossamer Web
        stars = getattr(self, "astral_constellation_stars", [])
        if not stars:
            return
        proj_stars: List[Tuple[float, float, float, float, Dict[str, Any]]] = []
        orbit_shift = self.phase * 0.25
        co_o, si_o = math.cos(orbit_shift), math.sin(orbit_shift)
        for st in stars:
            sx0 = st["x"] * co_o - st["z"] * si_o
            sz0 = st["x"] * si_o + st["z"] * co_o
            px, py, factor, alpha = self._project_3d(
                sx0, st["y"], sz0, cx, cy, r_scale, displace_phase=st["phase"]
            )
            proj_stars.append((px, py, factor, alpha, st))

        for i_a, i_b in getattr(self, "astral_links", []):
            pa = proj_stars[i_a]
            pb = proj_stars[i_b]
            avg_a = int(42 + ((pa[3] + pb[3]) * 0.5) * 90)
            painter.setPen(QPen(QColor(c_accent.red(), c_accent.green(), c_accent.blue(), avg_a), 0.9))
            painter.drawLine(QPointF(pa[0], pa[1]), QPointF(pb[0], pb[1]))

        for px, py, factor, alpha, st in proj_stars:
            sz = st["size"] * factor
            node_alpha = int(125 + alpha * 130)
            if st["major"]:
                halo = QColor(c_prim.red(), c_prim.green(), c_prim.blue(), int(node_alpha * 0.45))
                painter.setPen(Qt.NoPen)
                painter.setBrush(QBrush(halo))
                painter.drawEllipse(QPointF(px, py), sz * 2.1, sz * 2.1)
                self._draw_star_polygon(
                    painter, px, py, sz * 1.45, sz * 0.45, 4,
                    self.phase * 0.8 + st["phase"],
                    QColor(255, 255, 255, node_alpha),
                    QColor(255, 215, 248, node_alpha),
                    0.9,
                )
            else:
                painter.setPen(Qt.NoPen)
                painter.setBrush(QBrush(QColor(255, 240, 255, node_alpha)))
                painter.drawEllipse(QPointF(px, py), sz, sz)

    def _draw_scan_rings(self, painter: QPainter, cx: float, cy: float, r_scale: float, c_prim: QColor, c_sec: QColor) -> None:
        t_scan = self.scan_phase
        num_pts = 32
        phi_base = (np.arange(num_pts + 1, dtype=np.float64) / float(num_pts)) * (2.0 * math.pi)
        for idx, tilt_deg in enumerate((22.0, -48.0, 68.0)):
            rad_tilt = math.radians(tilt_deg)
            dir_s = 1.0 if idx % 2 == 0 else -1.2
            r_scan = 0.96 - idx * 0.04
            ang = phi_base + t_scan * dir_s
            pts_np = np.column_stack((
                r_scan * np.cos(ang),
                r_scan * np.sin(ang) * math.cos(rad_tilt),
                r_scan * np.sin(ang) * math.sin(rad_tilt),
            ))
            sx, sy, _, _ = self._project_batch(pts_np, cx, cy, r_scale)
            xs, ys = sx.tolist(), sy.tolist()
            lines = [QLineF(xs[k], ys[k], xs[k + 1], ys[k + 1]) for k in range(num_pts)]
            painter.setPen(QPen(QColor(c_sec.red(), c_sec.green(), c_sec.blue(), 80 - idx * 14), 1.2, Qt.DashLine))
            painter.drawLines(lines)

    def _draw_marvel_gyro_tech_rings(self, painter: QPainter, cx: float, cy: float, r_scale: float, c_hud: QColor, c_sec: QColor) -> None:
        """
        Renders the multi-tier astrolabe gyro rings, vernier micro-graduations, and phase arcs
        from Tony Stark's lab holographic AI sphere (Marvel Avengers: Age of Ultron).
        """
        rot_phase = self.phase * 0.45

        # Ring 0: Outer Precision Vernier Halo with 3-degree micro-ticks (batched drawLines)
        r0 = r_scale * 1.23
        painter.setPen(QPen(QColor(c_hud.red(), c_hud.green(), c_hud.blue(), 55), 0.8))
        painter.setBrush(Qt.NoBrush)
        painter.drawEllipse(QPointF(cx, cy), r0, r0)
        sr, sg, sb = c_sec.red(), c_sec.green(), c_sec.blue()
        r0_maj: List[QLineF] = []
        r0_min: List[QLineF] = []
        for deg in range(0, 360, 3):
            rad = math.radians(deg) - rot_phase * 0.35
            is_ten = (deg % 15 == 0)
            t_len = 5.0 if is_ten else 2.0
            ca, sa = math.cos(rad), math.sin(rad)
            line = QLineF(cx + r0 * ca, cy + r0 * sa, cx + (r0 + t_len) * ca, cy + (r0 + t_len) * sa)
            (r0_maj if is_ten else r0_min).append(line)
        # Radial precision ticks & micro-vernier rendered crisp without software AA cost
        painter.setRenderHint(QPainter.Antialiasing, False)
        if r0_min:
            painter.setPen(QPen(QColor(sr, sg, sb, 45), 0.7))
            painter.drawLines(r0_min)
        if r0_maj:
            painter.setPen(QPen(QColor(sr, sg, sb, 120), 1.0))
            painter.drawLines(r0_maj)

        # Ring 1: Primary Calibrated Outer Ring with Tech Ticks (batched drawLines)
        r1 = r_scale * 1.15
        painter.setRenderHint(QPainter.Antialiasing, True)
        pen_r1 = QPen(QColor(c_hud.red(), c_hud.green(), c_hud.blue(), 125), 1.3)
        painter.setPen(pen_r1)
        painter.setBrush(Qt.NoBrush)
        painter.drawEllipse(QPointF(cx, cy), r1, r1)

        # Radial precision ticks on Outer Ring
        r1_card: List[QLineF] = []
        r1_maj: List[QLineF] = []
        r1_min: List[QLineF] = []
        for deg in range(0, 360, 6):
            rad = math.radians(deg) + rot_phase
            is_cardinal = (deg % 90 == 0)
            is_major = (deg % 30 == 0)
            t_len = 10.0 if is_cardinal else (6.0 if is_major else 2.5)
            ca, sa = math.cos(rad), math.sin(rad)
            line = QLineF(cx + r1 * ca, cy + r1 * sa, cx + (r1 + t_len) * ca, cy + (r1 + t_len) * sa)
            if is_cardinal:
                r1_card.append(line)
            elif is_major:
                r1_maj.append(line)
            else:
                r1_min.append(line)
        painter.setRenderHint(QPainter.Antialiasing, False)
        if r1_min:
            painter.setPen(QPen(QColor(sr, sg, sb, 75), 0.8))
            painter.drawLines(r1_min)
        if r1_maj:
            painter.setPen(QPen(QColor(sr, sg, sb, 145), 0.8))
            painter.drawLines(r1_maj)
        if r1_card:
            painter.setPen(QPen(QColor(sr, sg, sb, 220), 1.4))
            painter.drawLines(r1_card)
        painter.setRenderHint(QPainter.Antialiasing, True)

        # Ring 2: 8 Segmented Orbital Armor Arcs (Counter-Rotating)
        r2 = r_scale * 1.08
        pen_r2 = QPen(QColor(c_sec.red(), c_sec.green(), c_sec.blue(), 145), 2.0)
        painter.setPen(pen_r2)
        counter_phase = -self.phase * 0.65
        for arc_i in range(8):
            start_ang = int(math.degrees(counter_phase + arc_i * (math.pi / 4.0) + 0.09) * 16)
            span_ang = int(32 * 16)
            painter.drawArc(QRectF(cx - r2, cy - r2, r2 * 2.0, r2 * 2.0), start_ang, span_ang)

        # Ring 3: Fine Inner Dashed Horizon Ring + Phase Arcs
        r3 = r_scale * 0.99
        pen_r3 = QPen(QColor(c_hud.red(), c_hud.green(), c_hud.blue(), 75), 1.0, Qt.DashLine)
        painter.setPen(pen_r3)
        painter.drawEllipse(QPointF(cx, cy), r3, r3)

        # 4 Diagonal Calibration Calipers (batched)
        cal_lines = [
            QLineF(
                cx + (r_scale * 1.02) * math.cos(math.radians(c_deg)),
                cy + (r_scale * 1.02) * math.sin(math.radians(c_deg)),
                cx + (r_scale * 1.26) * math.cos(math.radians(c_deg)),
                cy + (r_scale * 1.26) * math.sin(math.radians(c_deg)),
            )
            for c_deg in (45, 135, 225, 315)
        ]
        painter.setPen(QPen(QColor(c_sec.red(), c_sec.green(), c_sec.blue(), 90), 1.0))
        painter.drawLines(cal_lines)

        # 4 Framing Sci-Fi Corner Brackets (batched)
        bk_len = 18.0
        bk_dist = r_scale * 1.21
        bk_lines: List[QLineF] = []
        for bx, by, dx, dy in (
            (-bk_dist, -bk_dist, 1, 1),
            (bk_dist, -bk_dist, -1, 1),
            (-bk_dist, bk_dist, 1, -1),
            (bk_dist, bk_dist, -1, -1),
        ):
            xc, yc = cx + bx, cy + by
            bk_lines.append(QLineF(xc, yc, xc + dx * bk_len, yc))
            bk_lines.append(QLineF(xc, yc, xc, yc + dy * bk_len))
        painter.setPen(QPen(QColor(c_sec.red(), c_sec.green(), c_sec.blue(), 135), 1.6))
        painter.drawLines(bk_lines)

    def _draw_floating_data_tags(self, painter: QPainter, cx: float, cy: float, r_scale: float, c_bg: QColor, c_text: QColor) -> None:
        pass

    def _draw_hud_reticle(self, painter: QPainter, cx: float, cy: float, r_scale: float, c_hud: QColor, c_sec: QColor) -> None:
        r_dial = r_scale * 1.15
        pen_dial = QPen(QColor(c_hud.red(), c_hud.green(), c_hud.blue(), 75))
        pen_dial.setWidthF(1.0)
        pen_dial.setStyle(Qt.DashLine)
        painter.setPen(pen_dial)
        painter.setBrush(Qt.NoBrush)
        painter.drawEllipse(QPointF(cx, cy), r_dial, r_dial)

        for deg in range(0, 360, 10):
            rad = math.radians(deg)
            is_cardinal = (deg % 90 == 0)
            is_major = (deg % 30 == 0)
            len_tick = 8.0 if is_cardinal else (5.0 if is_major else 2.5)

            p_out = QPointF(cx + (r_dial + len_tick) * math.cos(rad), cy + (r_dial + len_tick) * math.sin(rad))
            p_in = QPointF(cx + r_dial * math.cos(rad), cy + r_dial * math.sin(rad))

            tick_alpha = 180 if is_cardinal else (120 if is_major else 60)
            painter.setPen(QPen(QColor(c_sec.red(), c_sec.green(), c_sec.blue(), tick_alpha), 1.2 if is_cardinal else 0.8))
            painter.drawLine(p_in, p_out)

        bk_len = 16.0
        bk_dist = r_scale * 1.12
        corners = [
            (-bk_dist, -bk_dist, 1, 1),
            (bk_dist, -bk_dist, -1, 1),
            (-bk_dist, bk_dist, 1, -1),
            (bk_dist, bk_dist, -1, -1)
        ]
        painter.setPen(QPen(QColor(c_sec.red(), c_sec.green(), c_sec.blue(), 140), 1.5))
        for bx, by, dx, dy in corners:
            x_corner = cx + bx
            y_corner = cy + by
            painter.drawLine(QPointF(x_corner, y_corner), QPointF(x_corner + dx * bk_len, y_corner))
            painter.drawLine(QPointF(x_corner, y_corner), QPointF(x_corner, y_corner + dy * bk_len))

        ch_len = 12.0
        ch_pen = QPen(QColor(255, 255, 255, 90), 1.0)
        painter.setPen(ch_pen)
        painter.drawLine(QPointF(cx - ch_len, cy), QPointF(cx + ch_len, cy))
        painter.drawLine(QPointF(cx, cy - ch_len), QPointF(cx, cy + ch_len))


SagarUltronHolographicOrbWidget = PeakFuturisticHolographicOrbWidget
ComplexStructuredHolographicSphereWidget = PeakFuturisticHolographicOrbWidget
Realistic3DConsciousnessSphereWidget = PeakFuturisticHolographicOrbWidget
AltronHolographicSphereWidget = PeakFuturisticHolographicOrbWidget
QuantumNeuralHologramWidget = PeakFuturisticHolographicOrbWidget
AiLivingCharacterWidget = PeakFuturisticHolographicOrbWidget


class MiniFloatingOrbWidget(QWidget):
    """
    Compact 120x120px frameless, always-on-top Futuristic Floating Circular Orb
    rendered with translucent outer halo rings, radial energy tendrils, and 4-state
    (IDLE / LISTENING / PROCESSING / SPEAKING) 60 FPS animations.
    Double-click restores Full HUD ('Return Ultron').
    """

    def __init__(self, master_app: Optional["UltronDesktopApp"] = None) -> None:
        super().__init__(None)
        self.master = master_app
        self.setFixedSize(120, 120)
        self.setWindowFlags(Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool)
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.setMouseTracking(True)
        self.setCursor(Qt.PointingHandCursor)
        self.setToolTip("Ultron / Ai Mini-Orb (Live Screen Vision Active — Double-click or say 'Return Ultron' to restore)")

        self.phase: float = 0.0
        self.visual_state: str = "IDLE"
        self._hovered: bool = False
        self._hover_scale: float = 1.0
        self._cur_rgb: List[float] = [255.0, 185.0, 35.0]
        self._cur_speed: float = 1.0
        self._last_ts: float = time.perf_counter()
        self._drag_offset: Optional[QPoint] = None

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._on_tick)
        self.timer.start(16)

    def dock_to_corner(self) -> None:
        screen = QApplication.primaryScreen()
        if screen is not None:
            geo = screen.availableGeometry()
            self.move(geo.right() - self.width() - 22, geo.bottom() - self.height() - 24)

    def _on_tick(self) -> None:
        if not self.isVisible() or state_machine.current_state == AgentState.SLEEP:
            return
        now = time.perf_counter()
        dt = max(0.001, min(0.08, now - self._last_ts))
        self._last_ts = now

        is_spk = getattr(ultron_voice, "is_speaking", False)
        st = state_machine.current_state
        is_anime = persona.is_anime_mode()
        if is_spk:
            self.visual_state = "SPEAKING"
            tgt_rgb, tgt_spd = ((255.0, 42.0, 178.0), 1.85) if is_anime else ((255.0, 48.0, 68.0), 1.85)
        elif st == AgentState.LISTENING:
            self.visual_state = "LISTENING"
            tgt_rgb, tgt_spd = (0.0, 255.0, 165.0), 1.35
        elif st in (AgentState.THINKING, AgentState.ACTING):
            self.visual_state = "PROCESSING"
            tgt_rgb, tgt_spd = (195.0, 75.0, 255.0), 2.95
        else:
            self.visual_state = "IDLE"
            tgt_rgb, tgt_spd = ((255.0, 105.0, 180.0), 0.85) if is_anime else ((255.0, 185.0, 35.0), 0.85)

        alpha = min(1.0, 1.0 - math.exp(-dt * (3.4 / 0.30)))
        for idx in range(3):
            self._cur_rgb[idx] += (tgt_rgb[idx] - self._cur_rgb[idx]) * alpha
        self._cur_speed += (tgt_spd - self._cur_speed) * alpha
        tgt_hover = 1.08 if self._hovered else 1.0
        self._hover_scale += (tgt_hover - self._hover_scale) * alpha

        rms = max(float(getattr(ultron_voice, "current_output_rms", 0.0) or 0.0), float(getattr(wake_word_daemon, "last_rms", 0.0) or 0.0))
        self.phase += (0.045 * self._cur_speed * (1.0 + min(1.0, rms * 5.0))) * (dt / 0.016)
        tgt_iv = 50 if self.visual_state == "IDLE" else 16
        if self.timer.interval() != tgt_iv:
            self.timer.setInterval(tgt_iv)
        self.update()

    def enterEvent(self, event) -> None:
        self._hovered = True
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._hovered = False
        super().leaveEvent(event)

    def contextMenuEvent(self, event) -> None:
        if self.master is None:
            return
        menu = QMenu(self)
        menu.setStyleSheet(
            "QMenu { background-color: #0b0b12; color: #ffdf8e; border: 1px solid #ff9900; border-radius: 6px; padding: 4px; }"
            "QMenu::item:selected { background-color: rgba(255, 153, 0, 0.25); }"
        )
        act_restore = menu.addAction("⚡ Return Full HUD ('Return Ultron')")
        act_persona = menu.addAction("🌸 Toggle Persona (Ultron / Ai)")
        act_speed = menu.addAction(f"🔊 Cycle Voice Speed ({self.master._format_speed_label(getattr(ultron_voice, 'playback_speed', 1.0))})")
        act_capture = menu.addAction("🎯 Inspect Active Screen Now")
        chosen = menu.exec(event.globalPos())
        if chosen == act_restore:
            self.master.restore_from_mini_orb_mode()
        elif chosen == act_persona:
            self.master._toggle_voice_persona()
        elif chosen == act_speed:
            self.master._cycle_playback_speed()
        elif chosen == act_capture:
            threading.Thread(
                target=lambda: self.master.supervisor.execute_user_directive("What is on my screen right now?"),
                daemon=True,
            ).start()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.LeftButton:
            self._drag_offset = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._drag_offset is not None and (event.buttons() & Qt.LeftButton):
            self.move(event.globalPosition().toPoint() - self._drag_offset)
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._drag_offset = None
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        if self.master is not None:
            self.master.restore_from_mini_orb_mode()
        super().mouseDoubleClickEvent(event)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        cx, cy = w / 2.0, h / 2.0

        r, g, b = [max(0, min(255, int(round(c)))) for c in self._cur_rgb]
        c_prim = QColor(r, g, b)
        c_bright = QColor(min(255, r + 65), min(255, g + 65), min(255, b + 65))

        rms = max(float(getattr(ultron_voice, "current_output_rms", 0.0) or 0.0), float(getattr(wake_word_daemon, "last_rms", 0.0) or 0.0))
        pulse = (1.0 + 0.07 * math.sin(self.phase * 2.1) + min(0.15, rms * 1.4)) * self._hover_scale
        base_r = (min(w, h) * 0.38) * pulse

        # Outer 3-stage translucent corona matching glowing floating orb
        bloom = QRadialGradient(cx, cy, min(w, h) * 0.49)
        bloom.setColorAt(0.0, QColor(r, g, b, 105))
        bloom.setColorAt(0.55, QColor(r, g, b, 48))
        bloom.setColorAt(1.0, QColor(0, 0, 0, 0))
        painter.setPen(Qt.NoPen)
        painter.setBrush(QBrush(bloom))
        painter.drawEllipse(QPointF(cx, cy), min(w, h) * 0.48, min(w, h) * 0.48)

        # Tilted holographic gyro ellipses + comet spark beads
        for idx, (tilt, rad_m, spd_m) in enumerate([(18.0, 1.08, 1.0), (-36.0, 0.96, -1.35), (62.0, 0.85, 1.75), (-72.0, 0.72, -2.0)]):
            painter.save()
            painter.translate(cx, cy)
            painter.rotate(tilt + math.degrees(self.phase * 0.45 * spd_m))
            painter.setBrush(Qt.NoBrush)
            painter.setPen(QPen(QColor(c_bright.red(), c_bright.green(), c_bright.blue(), max(60, 205 - idx * 35)), 2.0 - idx * 0.25))
            rx, ry = base_r * rad_m, base_r * rad_m * (0.76 if idx < 3 else 0.92)
            painter.drawEllipse(QPointF(0.0, 0.0), rx, ry)
            arc_ang = idx * 95.0 + math.degrees(self.phase * 2.1 * spd_m)
            painter.setPen(QPen(QColor(255, 255, 255, 185), 2.1))
            painter.drawArc(QRectF(-rx, -ry, rx * 2.0, ry * 2.0), int(arc_ang * 16), 48 * 16)
            bead_rad = math.radians(arc_ang)
            painter.setBrush(QBrush(QColor(255, 255, 255, 240)))
            painter.setPen(Qt.NoPen)
            painter.drawEllipse(QPointF(rx * math.cos(bead_rad), -ry * math.sin(bead_rad)), 2.1, 2.1)
            painter.restore()

        # Radial energy flares & orbiting spark nodes
        for k in range(12):
            ang = self.phase * (1.2 if k % 2 == 0 else -0.9) + (k / 12.0) * 2.0 * math.pi
            r_in = base_r * 0.24
            r_out = base_r * (0.72 + 0.19 * math.sin(self.phase * 2.2 + k))
            painter.setPen(QPen(QColor(c_bright.red(), c_bright.green(), c_bright.blue(), 165), 1.4))
            painter.drawLine(QPointF(cx + r_in * math.cos(ang), cy + r_in * math.sin(ang)), QPointF(cx + r_out * math.cos(ang), cy + r_out * math.sin(ang)))
            painter.setBrush(QBrush(QColor(255, 255, 255, 235)))
            painter.setPen(Qt.NoPen)
            painter.drawEllipse(QPointF(cx + r_out * math.cos(ang), cy + r_out * math.sin(ang)), 1.9, 1.9)

        # Central bright aperture singularity
        core_r = base_r * 0.34
        core_grad = QRadialGradient(cx, cy, core_r)
        core_grad.setColorAt(0.0, QColor(255, 255, 255, 255))
        core_grad.setColorAt(0.55, QColor(c_prim.red(), c_prim.green(), c_prim.blue(), 225))
        core_grad.setColorAt(1.0, QColor(c_prim.red(), c_prim.green(), c_prim.blue(), 0))
        painter.setBrush(QBrush(core_grad))
        painter.drawEllipse(QPointF(cx, cy), core_r, core_r)
        painter.setPen(QPen(QColor(255, 255, 255, 210), 1.5))
        painter.setBrush(Qt.NoBrush)
        painter.drawEllipse(QPointF(cx, cy), core_r * 0.65, core_r * 0.65)
        if persona.is_anime_mode():
            PeakFuturisticHolographicOrbWidget._draw_star_polygon(
                painter, cx, cy, core_r * 0.82, core_r * 0.24, 4, self.phase * 1.1,
                QColor(255, 255, 255, 240), QColor(255, 210, 245, 190), 1.1
            )

        # Live Screen Vision heartbeat dot when active
        if live_screen_vision.is_running():
            vis_alpha = int(155 + 100 * math.sin(self.phase * 3.0))
            painter.setBrush(QBrush(QColor(0, 255, 175, vis_alpha)))
            painter.setPen(Qt.NoPen)
            painter.drawEllipse(QPointF(cx + base_r * 0.88, cy - base_r * 0.88), 3.0, 3.0)
        painter.end()


# =============================================================================
# 2. QUANTUM SPECTRAL HARMONICS WIDGET
# =============================================================================
# 2. QUANTUM SPECTRAL HARMONICS WIDGET (OSCILLOSCOPE & FOURIER SPECTRUM)
# =============================================================================
# 2. QUANTUM SPECTRAL HARMONICS WIDGET (OSCILLOSCOPE & FOURIER SPECTRUM)
# =============================================================================
class QuantumSpectralHarmonicsWidget(QWidget):
    def __init__(self, theme: str = "gold", parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.theme = theme
        self.setMinimumSize(230, 160)
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Expanding)
        self.phase = 0.0
        self.scan_x = 0.0

        # Traveling quantum particle nodes along the waveform
        self.particles = [
            {"x": float(random.randint(10, 240)), "speed": random.uniform(1.2, 2.4)}
            for _ in range(10)
        ]

        self.external_clock = False
        self._bg_cache: Optional[Tuple[Tuple[int, int, str], QPixmap]] = None
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._on_tick)
        self.timer.start(16)

    def set_theme(self, theme: str) -> None:
        self.theme = theme
        self._bg_cache = None
        self.update()

    def advance_frame(self) -> None:
        self.phase += 0.042
        self.scan_x += 1.6
        if self.scan_x > self.width():
            self.scan_x = 0.0
        for p in self.particles:
            p["x"] += p["speed"] * 0.72
            if p["x"] > (self.width() - 10):
                p["x"] = 10.0
                p["speed"] = random.uniform(1.2, 2.4)
        self.update()

    def _on_tick(self) -> None:
        if self.external_clock or not self.isVisible() or state_machine.current_state == AgentState.SLEEP:
            return
        win = self.window()
        if win is not None and win.isMinimized():
            return
        self.advance_frame()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        w, h = self.width(), self.height()

        if self.theme == "pink":
            c_border = QColor(255, 51, 133, 160)
            c_header = QColor(255, 128, 191)
            c_grid = QColor(255, 51, 133, 30)
            c_fill_grad = QColor(255, 51, 133, 45)
            c_wave_primary = QColor(255, 51, 133, 235)
            c_wave_second = QColor(255, 128, 191, 180)
            c_wave_sub = QColor(255, 204, 230, 110)
            c_particle = QColor(255, 255, 255, 240)
            c_scan = QColor(255, 102, 178, 140)
            c_text = QColor(255, 179, 217, 210)
            bg_color = QColor(14, 4, 18, 220)
        else:
            c_border = QColor(255, 153, 0, 160)
            c_header = QColor(255, 183, 0)
            c_grid = QColor(255, 153, 0, 30)
            c_fill_grad = QColor(255, 153, 0, 45)
            c_wave_primary = QColor(255, 170, 0, 240)
            c_wave_second = QColor(255, 215, 0, 180)
            c_wave_sub = QColor(255, 240, 160, 110)
            c_particle = QColor(255, 255, 220, 240)
            c_scan = QColor(255, 200, 0, 140)
            c_text = QColor(255, 204, 100, 210)
            bg_color = QColor(10, 5, 2, 220)

        # 1-3. Cached Static Panel Bezel, Header & Scope Grid (built only on resize/theme change)
        scope_top = 25
        scope_bottom = h - 28
        scope_h = scope_bottom - scope_top
        scope_w = w - 20
        cache_key = (w, h, self.theme)
        if getattr(self, "_bg_cache", None) is None or self._bg_cache[0] != cache_key:
            pm = QPixmap(max(1, w), max(1, h))
            pm.fill(Qt.transparent)
            bp = QPainter(pm)
            bp.setRenderHint(QPainter.Antialiasing)
            bp.setPen(QPen(c_border, 1.2))
            bp.setBrush(QBrush(bg_color))
            bp.drawRoundedRect(1, 1, w - 2, h - 2, 6, 6)
            c_len = 10
            bp.setPen(QPen(c_header, 2.0))
            bp.drawLine(1, 1, 1 + c_len, 1); bp.drawLine(1, 1, 1, 1 + c_len)
            bp.drawLine(w - 2, 1, w - 2 - c_len, 1); bp.drawLine(w - 2, 1, w - 2, 1 + c_len)
            bp.drawLine(1, h - 2, 1 + c_len, h - 2); bp.drawLine(1, h - 2, 1, h - 2 - c_len)
            bp.drawLine(w - 2, h - 2, w - 2 - c_len, h - 2); bp.drawLine(w - 2, h - 2, w - 2, h - 2 - c_len)
            bp.setFont(QFont("Segoe UI", 8, QFont.Bold))
            bp.setPen(c_header)
            bp.drawText(12, 17, "QUANTUM HARMONICS")
            bp.setFont(QFont("Consolas", 7, QFont.Bold))
            bp.setPen(c_particle)
            bp.drawText(QRectF(w - 85, 4, 75, 16), Qt.AlignRight | Qt.AlignVCenter, "[QAM-256]")
            bp.setPen(QPen(c_grid, 1.0, Qt.DotLine))
            for frac, label in [(0.2, "+12dB"), (0.5, " 0dB"), (0.8, "-12dB")]:
                gy = scope_top + scope_h * frac
                bp.drawLine(10, gy, w - 10, gy)
                bp.setFont(QFont("Consolas", 6))
                bp.setPen(QColor(c_header.red(), c_header.green(), c_header.blue(), 100))
                bp.drawText(12, gy - 2, label)
                bp.setPen(QPen(c_grid, 1.0, Qt.DotLine))
            for frac, flabel in [(0.25, "100Hz"), (0.5, "1kHz"), (0.75, "10kHz")]:
                gx = 10 + scope_w * frac
                bp.drawLine(gx, scope_top, gx, scope_bottom)
                bp.setFont(QFont("Consolas", 6))
                bp.setPen(QColor(c_header.red(), c_header.green(), c_header.blue(), 90))
                bp.drawText(gx + 2, scope_bottom - 2, flabel)
                bp.setPen(QPen(c_grid, 1.0, Qt.DotLine))
            bp.setFont(QFont("Consolas", 6, QFont.Bold))
            bp.setPen(c_text)
            bp.drawText(10, h - 14, "FREQ: 44.1 kHz | SNR: +54.2 dB | HARMONICS: 0.0018%")
            bp.drawText(10, h - 5, "SYNAPSE: 60FPS | FAST-PATH: <1ms | NEURAL BUS: 99.8%")
            bp.end()
            self._bg_cache = (cache_key, pm)
        painter.drawPixmap(0, 0, self._bg_cache[1])

        # 4. Phosphor Laser Sweep Cursor
        if 10 <= self.scan_x <= (w - 10):
            painter.setPen(QPen(c_scan, 1.4))
            painter.drawLine(self.scan_x, scope_top, self.scan_x, scope_bottom)
            trail_grad = QLinearGradient(self.scan_x - 30, 0, self.scan_x, 0)
            trail_grad.setColorAt(0.0, QColor(0, 0, 0, 0))
            trail_grad.setColorAt(1.0, QColor(c_scan.red(), c_scan.green(), c_scan.blue(), 30))
            painter.setBrush(QBrush(trail_grad))
            painter.setPen(Qt.NoPen)
            painter.drawRect(QRectF(max(10.0, self.scan_x - 30), scope_top, min(30.0, self.scan_x - 10), scope_h))

        # 4b. Sub-Layer FFT Micro-Bars (single batched drawRects call)
        fft_count = 36
        fft_step = (w - 24) / float(fft_count)
        fft_bw = max(1.5, fft_step - 1.5)
        fft_rects: List[QRectF] = []
        for fi in range(fft_count):
            mag = 0.25 + 0.75 * abs(math.sin(fi * 0.45 + self.phase * 1.9) * math.cos(fi * 0.21 - self.phase * 1.1))
            fh = scope_h * 0.26 * mag
            fft_rects.append(QRectF(12 + fi * fft_step, scope_bottom - fh, fft_bw, fh))
        painter.setBrush(QBrush(QColor(c_header.red(), c_header.green(), c_header.blue(), 42)))
        painter.setPen(Qt.NoPen)
        painter.drawRects(fft_rects)

        # 5. Advanced Harmonic Waveforms
        mid_y = scope_top + scope_h / 2.0
        amp = scope_h * 0.36

        fill_path = QPainterPath()
        stroke_path1 = QPainterPath()
        first = True

        for x in range(10, w - 10, 2):
            s1 = math.sin(x * 0.028 + self.phase * 1.2)
            s2 = 0.35 * math.sin(x * 0.056 - self.phase * 1.8)
            s3 = 0.15 * math.cos(x * 0.112 + self.phase * 2.4)
            y = mid_y + (s1 + s2 + s3) * amp * (0.7 + 0.3 * math.cos(self.phase * 0.4))

            if first:
                stroke_path1.moveTo(x, y)
                fill_path.moveTo(x, scope_bottom)
                fill_path.lineTo(x, y)
                first = False
            else:
                stroke_path1.lineTo(x, y)
                fill_path.lineTo(x, y)

        fill_path.lineTo(w - 10, scope_bottom)
        fill_path.closeSubpath()

        wave_fill_grad = QLinearGradient(0, scope_top, 0, scope_bottom)
        wave_fill_grad.setColorAt(0.0, c_fill_grad)
        wave_fill_grad.setColorAt(1.0, QColor(0, 0, 0, 0))
        painter.setBrush(QBrush(wave_fill_grad))
        painter.setPen(Qt.NoPen)
        painter.drawPath(fill_path)

        painter.setPen(QPen(c_wave_primary, 1.8))
        painter.setBrush(Qt.NoBrush)
        painter.drawPath(stroke_path1)

        stroke_path2 = QPainterPath()
        first = True
        for x in range(10, w - 10, 3):
            y2 = mid_y + math.sin(x * 0.042 - self.phase * 0.9 + 1.5) * amp * 0.65
            if first:
                stroke_path2.moveTo(x, y2)
                first = False
            else:
                stroke_path2.lineTo(x, y2)
        painter.setPen(QPen(c_wave_second, 1.2))
        painter.drawPath(stroke_path2)

        stroke_path3 = QPainterPath()
        first = True
        for x in range(10, w - 10, 6):
            step_val = math.sin(x * 0.018 + self.phase * 0.6)
            quantized = math.floor(step_val * 4.0) / 4.0
            y3 = mid_y + quantized * amp * 0.85
            if first:
                stroke_path3.moveTo(x, y3)
                first = False
            else:
                stroke_path3.lineTo(x, y3)
        painter.setPen(QPen(c_wave_sub, 0.9, Qt.DashLine))
        painter.drawPath(stroke_path3)

        # 6. Quantum Particle Nodes traveling along wave
        for p in self.particles:
            px = p["x"]
            if 10 <= px <= (w - 10):
                py = mid_y + math.sin(px * 0.028 + self.phase * 1.2) * amp * 0.8
                painter.setPen(Qt.NoPen)
                painter.setBrush(QBrush(c_particle))
                painter.drawEllipse(QPointF(px, py), 2.2, 2.2)
                painter.setBrush(QBrush(QColor(c_header.red(), c_header.green(), c_header.blue(), 80)))
                painter.drawEllipse(QPointF(px, py), 4.5, 4.5)

        # 6b. Top-Right XY Lissajous Phase Constellation Box
        liss_sz = 26.0
        lx = w - liss_sz - 12.0
        ly = scope_top + 4.0
        painter.setPen(QPen(QColor(c_border.red(), c_border.green(), c_border.blue(), 95), 0.9))
        painter.setBrush(QBrush(QColor(0, 0, 0, 90)))
        painter.drawRect(QRectF(lx, ly, liss_sz, liss_sz))
        l_cx, l_cy = lx + liss_sz / 2.0, ly + liss_sz / 2.0
        l_path = QPainterPath()
        for k in range(28):
            ang_l = (k / 27.0) * 2.0 * math.pi
            px_l = l_cx + (liss_sz * 0.38) * math.sin(3.0 * ang_l + self.phase)
            py_l = l_cy + (liss_sz * 0.38) * math.sin(2.0 * ang_l - self.phase * 0.7)
            if k == 0:
                l_path.moveTo(px_l, py_l)
            else:
                l_path.lineTo(px_l, py_l)
        painter.setPen(QPen(c_wave_second, 1.0))
        painter.setBrush(Qt.NoBrush)
        painter.drawPath(l_path)

        # 7. Bottom Telemetry Deck
        painter.setFont(QFont("Consolas", 6, QFont.Bold))
        painter.setPen(c_text)
        painter.drawText(10, h - 14, "FREQ: 44.1 kHz | SNR: +54.2 dB | HARMONICS: 0.0018%")
        painter.drawText(10, h - 5, "SYNAPSE: 16.4B | FAST-PATH: <1ms | NEURAL BUS: 99.8%")
        painter.end()

HolographicSpectralRibbonWidget = QuantumSpectralHarmonicsWidget
HolographicStatusMeshWidget = QuantumSpectralHarmonicsWidget


# =============================================================================
# 3. TACTICAL RADAR RECON 360 WIDGET (360° COMPASS, RANGES & BLIP TARGETS)
# =============================================================================
class TacticalRadarReconWidget(QWidget):
    def __init__(self, theme: str = "gold", parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.theme = theme
        self.setMinimumSize(230, 160)
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Expanding)
        self.sweep_angle = 0.0
        self.lock_pulse = 0.0

        self.external_clock = False
        self._bg_cache: Optional[Tuple[Tuple[int, int, str], QPixmap]] = None
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._on_tick)
        self.timer.start(16)

    def set_theme(self, theme: str) -> None:
        self.theme = theme
        self._bg_cache = None
        self.update()

    def advance_frame(self) -> None:
        self.sweep_angle = (self.sweep_angle + 2.6) % 360.0
        self.lock_pulse = (self.lock_pulse + 0.085) % (math.pi * 2)
        self.update()

    def _on_tick(self) -> None:
        if self.external_clock or not self.isVisible() or state_machine.current_state == AgentState.SLEEP:
            return
        win = self.window()
        if win is not None and win.isMinimized():
            return
        self.advance_frame()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        w, h = self.width(), self.height()

        if self.theme == "pink":
            c_border = QColor(255, 51, 133, 160)
            c_header = QColor(255, 128, 191)
            c_rings = QColor(255, 51, 133, 85)
            c_ticks = QColor(255, 102, 178, 140)
            c_sweep = QColor(255, 102, 178)
            c_sweep_grad = QColor(255, 51, 133, 40)
            c_target = QColor(255, 255, 255)
            c_text = QColor(255, 179, 217, 210)
            bg_color = QColor(14, 4, 18, 220)
        else:
            c_border = QColor(255, 153, 0, 160)
            c_header = QColor(255, 183, 0)
            c_rings = QColor(255, 153, 0, 85)
            c_ticks = QColor(255, 183, 0, 140)
            c_sweep = QColor(255, 215, 0)
            c_sweep_grad = QColor(255, 153, 0, 40)
            c_target = QColor(255, 240, 160)
            c_text = QColor(255, 204, 100, 210)
            bg_color = QColor(10, 5, 2, 220)

        # Radar Geometry
        rcx = w / 2.0
        rcy = 22 + (h - 44) / 2.0
        r_max = min(w / 2.0 - 20, (h - 52) / 2.0)

        # 1-3. Cached Static Radar Plate (Tech Container + Range Rings + 360° Compass + Sector Lines)
        r_cache_key = (w, h, self.theme)
        if getattr(self, "_bg_cache", None) is None or self._bg_cache[0] != r_cache_key:
            pm = QPixmap(max(1, w), max(1, h))
            pm.fill(Qt.transparent)
            bp = QPainter(pm)
            bp.setRenderHint(QPainter.Antialiasing)
            bp.setPen(QPen(c_border, 1.2))
            bp.setBrush(QBrush(bg_color))
            bp.drawRoundedRect(1, 1, w - 2, h - 2, 6, 6)
            c_len = 10
            bp.setPen(QPen(c_header, 2.0))
            bp.drawLine(1, 1, 1 + c_len, 1); bp.drawLine(1, 1, 1, 1 + c_len)
            bp.drawLine(w - 2, 1, w - 2 - c_len, 1); bp.drawLine(w - 2, 1, w - 2, 1 + c_len)
            bp.drawLine(1, h - 2, 1 + c_len, h - 2); bp.drawLine(1, h - 2, 1, h - 2 - c_len)
            bp.drawLine(w - 2, h - 2, w - 2 - c_len, h - 2); bp.drawLine(w - 2, h - 2, w - 2, h - 2 - c_len)
            bp.setFont(QFont("Segoe UI", 8, QFont.Bold))
            bp.setPen(c_header)
            bp.drawText(12, 17, "TACTICAL RADAR 360")
            bp.setFont(QFont("Consolas", 7, QFont.Bold))
            bp.setPen(c_target)
            bp.drawText(QRectF(w - 85, 4, 75, 16), Qt.AlignRight | Qt.AlignVCenter, "[RECON]")
            for frac, r_label in [(0.25, "50m"), (0.50, "100m"), (0.75, "250m"), (1.00, "500m")]:
                rr = r_max * frac
                bp.setPen(QPen(c_rings, 1.0))
                bp.setBrush(Qt.NoBrush)
                bp.drawEllipse(QPointF(rcx, rcy), rr, rr)
                bp.setFont(QFont("Consolas", 6))
                bp.setPen(QColor(c_header.red(), c_header.green(), c_header.blue(), 120))
                bp.drawText(rcx + 2, rcy - rr + 8, r_label)
            bp.setPen(QPen(QColor(c_rings.red(), c_rings.green(), c_rings.blue(), 60), 1.0, Qt.DashLine))
            bp.drawLine(QPointF(rcx - r_max, rcy), QPointF(rcx + r_max, rcy))
            bp.drawLine(QPointF(rcx, rcy - r_max), QPointF(rcx, rcy + r_max))
            bp.setFont(QFont("Consolas", 6))
            for deg in range(0, 360, 10):
                rad = math.radians(deg)
                is_cardinal = (deg % 90 == 0)
                is_major = (deg % 30 == 0)
                tick_len = 5 if is_cardinal else (3.5 if is_major else 2.0)
                p1 = QPointF(rcx + (r_max - tick_len) * math.cos(rad), rcy + (r_max - tick_len) * math.sin(rad))
                p2 = QPointF(rcx + r_max * math.cos(rad), rcy + r_max * math.sin(rad))
                bp.setPen(QPen(c_ticks, 1.2 if is_cardinal else 0.8))
                bp.drawLine(p1, p2)
                if is_major and not is_cardinal:
                    label_p = QPointF(rcx + (r_max - 10) * math.cos(rad), rcy + (r_max - 10) * math.sin(rad))
                    bp.setPen(QColor(c_header.red(), c_header.green(), c_header.blue(), 130))
                    bp.drawText(label_p.x() - 8, label_p.y() + 3, f"{deg:03d}")
            bp.setFont(QFont("Segoe UI", 7, QFont.Bold))
            bp.setPen(c_header)
            for c_deg, c_lbl in [(0, "E"), (90, "S"), (180, "W"), (270, "N")]:
                rad = math.radians(c_deg)
                cp = QPointF(rcx + (r_max + 9) * math.cos(rad), rcy + (r_max + 9) * math.sin(rad))
                bp.drawText(QRectF(cp.x() - 8, cp.y() - 6, 16, 12), Qt.AlignCenter, c_lbl)
            bp.setPen(QPen(QColor(c_rings.red(), c_rings.green(), c_rings.blue(), 70), 0.9))
            for s_deg in (30, 150, 210, 330):
                s_rad = math.radians(s_deg)
                bp.drawLine(
                    QPointF(rcx + r_max * 0.25 * math.cos(s_rad), rcy + r_max * 0.25 * math.sin(s_rad)),
                    QPointF(rcx + r_max * math.cos(s_rad), rcy + r_max * math.sin(s_rad)),
                )
            bp.end()
            self._bg_cache = (r_cache_key, pm)
        painter.drawPixmap(0, 0, self._bg_cache[1])

        # 4. Phosphor Sweep Fan (Radial Decay Wedge)
        sweep_rad = math.radians(self.sweep_angle)
        fan_path = QPainterPath()
        fan_path.moveTo(rcx, rcy)
        fan_span = 45.0
        for step in range(16):
            ang = self.sweep_angle - (fan_span * step / 15.0)
            a_rad = math.radians(ang)
            fan_path.lineTo(rcx + r_max * math.cos(a_rad), rcy + r_max * math.sin(a_rad))
        fan_path.closeSubpath()

        radial_sweep_grad = QRadialGradient(rcx, rcy, r_max)
        radial_sweep_grad.setColorAt(0.0, c_sweep_grad)
        radial_sweep_grad.setColorAt(1.0, QColor(0, 0, 0, 0))
        painter.setBrush(QBrush(radial_sweep_grad))
        painter.setPen(Qt.NoPen)
        painter.drawPath(fan_path)

        # Sweep line + Secondary Harmonic Counter-Sweep
        sx = rcx + r_max * math.cos(sweep_rad)
        sy = rcy + r_max * math.sin(sweep_rad)
        painter.setPen(QPen(c_sweep, 1.8))
        painter.drawLine(QPointF(rcx, rcy), QPointF(sx, sy))

        sec_rad = math.radians(-self.sweep_angle * 0.55)
        painter.setPen(QPen(QColor(c_rings.red(), c_rings.green(), c_rings.blue(), 110), 1.0, Qt.DashLine))
        painter.drawLine(QPointF(rcx, rcy), QPointF(rcx + r_max * 0.85 * math.cos(sec_rad), rcy + r_max * 0.85 * math.sin(sec_rad)))

        # Hyperbolic Tactical Sector Arcs inside Radar
        painter.setPen(QPen(QColor(c_rings.red(), c_rings.green(), c_rings.blue(), 70), 0.9))
        painter.setBrush(Qt.NoBrush)
        for s_deg in (30, 150, 210, 330):
            s_rad = math.radians(s_deg)
            p_in_s = QPointF(rcx + r_max * 0.25 * math.cos(s_rad), rcy + r_max * 0.25 * math.sin(s_rad))
            p_out_s = QPointF(rcx + r_max * math.cos(s_rad), rcy + r_max * math.sin(s_rad))
            painter.drawLine(p_in_s, p_out_s)

        # 5. Multiple Tracked Tactical Blips
        # Target 1: Operator Ishu (Primary Lock)
        t1_ang = math.radians(135.0)
        t1_dist = r_max * 0.58
        t1_x = rcx + t1_dist * math.cos(t1_ang)
        t1_y = rcy + t1_dist * math.sin(t1_ang)

        pulse_size = 6.0 + 1.5 * math.sin(self.lock_pulse)
        painter.setPen(QPen(c_target, 1.6))
        painter.setBrush(Qt.NoBrush)
        b_len = 3.0
        painter.drawLine(t1_x - pulse_size, t1_y - pulse_size, t1_x - pulse_size + b_len, t1_y - pulse_size)
        painter.drawLine(t1_x - pulse_size, t1_y - pulse_size, t1_x - pulse_size, t1_y - pulse_size + b_len)
        painter.drawLine(t1_x + pulse_size, t1_y - pulse_size, t1_x + pulse_size - b_len, t1_y - pulse_size)
        painter.drawLine(t1_x + pulse_size, t1_y - pulse_size, t1_x + pulse_size, t1_y - pulse_size + b_len)
        painter.drawLine(t1_x - pulse_size, t1_y + pulse_size, t1_x - pulse_size + b_len, t1_y + pulse_size)
        painter.drawLine(t1_x - pulse_size, t1_y + pulse_size, t1_x - pulse_size, t1_y + pulse_size - b_len)
        painter.drawLine(t1_x + pulse_size, t1_y + pulse_size, t1_x + pulse_size - b_len, t1_y + pulse_size)
        painter.drawLine(t1_x + pulse_size, t1_y + pulse_size, t1_x + pulse_size, t1_y + pulse_size - b_len)

        painter.setBrush(QBrush(c_target))
        painter.drawEllipse(QPointF(t1_x, t1_y), 1.8, 1.8)
        painter.setFont(QFont("Consolas", 6, QFont.Bold))
        painter.setPen(c_target)
        painter.drawText(t1_x + 8, t1_y + 3, "[TGT: ISHU]")

        # Target 2: Host Machine (Ryzen 7 A15)
        t2_ang = math.radians(315.0)
        t2_dist = r_max * 0.75
        t2_x = rcx + t2_dist * math.cos(t2_ang)
        t2_y = rcy + t2_dist * math.sin(t2_ang)
        painter.setPen(QPen(c_header, 1.2))
        painter.setBrush(Qt.NoBrush)
        painter.drawRect(QRectF(t2_x - 3, t2_y - 3, 6, 6))
        painter.setFont(QFont("Consolas", 5))
        painter.setPen(c_header)
        painter.drawText(t2_x + 6, t2_y + 3, "[HOST: A15]")

        # Target 3: Neural DCC Bridge (Blender / Spatial Node)
        t3_ang = math.radians(215.0 + 6.0 * math.sin(self.lock_pulse * 0.5))
        t3_dist = r_max * 0.44
        t3_x = rcx + t3_dist * math.cos(t3_ang)
        t3_y = rcy + t3_dist * math.sin(t3_ang)
        painter.setPen(QPen(c_sweep, 1.1))
        painter.drawEllipse(QPointF(t3_x, t3_y), 3.0, 3.0)
        painter.setFont(QFont("Consolas", 5))
        painter.setPen(c_sweep)
        painter.drawText(t3_x + 6, t3_y + 3, "[DCC: 3D]")

        # 6. Bottom Coordinates Telemetry
        painter.setFont(QFont("Consolas", 7, QFont.Bold))
        painter.setPen(c_text)
        az_str = f"AZ: {int(self.sweep_angle):03d}° • RNG: 0.82m • TARGET: ISHU • IFF: SOVEREIGN"
        painter.drawText(QRectF(0, h - 18, w, 16), Qt.AlignCenter, az_str)
        painter.end()

HolographicTacticalRadarWidget = TacticalRadarReconWidget
HolographicScannerWidget = TacticalRadarReconWidget


# =============================================================================
# 4. ACTIVE NEURAL PROTOCOLS WIDGET (CYBERPUNK PROTOCOL CHIPS & METERS)
# =============================================================================
class ActiveNeuralProtocolsWidget(QWidget):
    protocol_clicked = Signal(str)

    def __init__(self, theme: str = "gold", parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.theme = theme
        self.setMinimumSize(230, 160)
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Expanding)
        self._init_ui()

    def set_theme(self, theme: str) -> None:
        self.theme = theme
        self._update_styles()

    def _init_ui(self) -> None:
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(6, 6, 6, 6)
        main_layout.setSpacing(4)

        header_row = QHBoxLayout()
        header_row.setContentsMargins(4, 0, 4, 0)
        lbl_title = QLabel("NEURAL PROTOCOLS")
        lbl_title.setFont(QFont("Segoe UI", 8, QFont.Bold))
        self.header_label = lbl_title
        header_row.addWidget(lbl_title)

        header_row.addStretch()
        lbl_bus = QLabel("[AVX2: READY]")
        lbl_bus.setFont(QFont("Consolas", 7, QFont.Bold))
        self.lbl_bus = lbl_bus
        header_row.addWidget(lbl_bus)
        main_layout.addLayout(header_row)

        self.buttons: List[QPushButton] = []
        protocols_data = [
            ("01", "Fast-Path Execution", "0x8FA1 // <1ms | DDR5", "ARMED", 96),
            ("02", "Tactical Neural Scan", "0x4C02 // 60 FPS DIRECTSHOW", "READY", 78),
            ("03", "Purge & Optimize RAM", "0x1E9B // DDR5 HEAP TRIM", "ARMED", 64),
            ("04", "Deep Vision Inspection", "0x9D44 // SOM_GUI VLM ENGINE", "READY", 88),
            ("05", "Blender 3D Bridge", "0x5B3D // BPY + MOUSE/KBD", "ARMED", 92),
        ]

        for num, name, sub, stat, load_pct in protocols_data:
            btn = QPushButton()
            btn.setFixedHeight(31)
            btn.setCursor(Qt.PointingHandCursor)
            btn.clicked.connect(lambda _, n=name: self.protocol_clicked.emit(n))

            btn_lay = QVBoxLayout(btn)
            btn_lay.setContentsMargins(8, 2, 8, 2)
            btn_lay.setSpacing(1)

            top = QHBoxLayout()
            l1 = QLabel(f"[{num}] {name}")
            l1.setFont(QFont("Segoe UI", 7, QFont.Bold))
            l1.setObjectName("protocol_name")
            top.addWidget(l1)
            top.addStretch()
            l2 = QLabel(f"● {stat} »")
            l2.setFont(QFont("Consolas", 6, QFont.Bold))
            l2.setObjectName("protocol_status")
            top.addWidget(l2)
            btn_lay.addLayout(top)

            bot = QHBoxLayout()
            l3 = QLabel(sub)
            l3.setFont(QFont("Consolas", 5))
            l3.setObjectName("protocol_sub")
            bot.addWidget(l3)
            bot.addStretch()
            l4 = QLabel(f"LOAD {load_pct}%")
            l4.setFont(QFont("Consolas", 5, QFont.Bold))
            l4.setObjectName("protocol_sub")
            bot.addWidget(l4)
            btn_lay.addLayout(bot)

            main_layout.addWidget(btn)
            self.buttons.append(btn)

        self._update_styles()

    def _update_styles(self) -> None:
        if self.theme == "pink":
            self.header_label.setStyleSheet("color: #ff80bf; font-weight: bold;")
            self.lbl_bus.setStyleSheet("color: #ffe6f2; font-weight: bold;")
            btn_style = """
                QPushButton {
                    background-color: rgba(255, 51, 133, 0.08);
                    border: 1px solid rgba(255, 51, 133, 0.35);
                    border-radius: 4px;
                }
                QPushButton:hover {
                    background-color: rgba(255, 51, 133, 0.22);
                    border: 1px solid #ff3385;
                }
                QLabel#protocol_name { color: #ffffff; }
                QLabel#protocol_status { color: #ff80bf; }
                QLabel#protocol_sub { color: rgba(255, 204, 230, 0.70); }
            """
        else:
            self.header_label.setStyleSheet("color: #ffb700; font-weight: bold;")
            self.lbl_bus.setStyleSheet("color: #ffea9f; font-weight: bold;")
            btn_style = """
                QPushButton {
                    background-color: rgba(255, 153, 0, 0.08);
                    border: 1px solid rgba(255, 153, 0, 0.35);
                    border-radius: 4px;
                }
                QPushButton:hover {
                    background-color: rgba(255, 153, 0, 0.22);
                    border: 1px solid #ffaa00;
                }
                QLabel#protocol_name { color: #ffffff; }
                QLabel#protocol_status { color: #ffcc00; }
                QLabel#protocol_sub { color: rgba(255, 220, 140, 0.70); }
            """
        for b in self.buttons:
            b.setStyleSheet(btn_style)

ActiveProtocolsWidget = ActiveNeuralProtocolsWidget


# =============================================================================
# 5. ACOUSTIC SPECTROGRAM / DSP EQUALIZER WIDGET (32-BAND SEGMENTED LED MATRIX)
# =============================================================================
class AcousticSpectrogramWidget(QWidget):
    def __init__(self, theme: str = "gold", parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.theme = theme
        self.setMinimumSize(230, 120)
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Expanding)
        self.phase = 0.0

        self.num_bars = 32
        self.peak_levels = [0.0] * self.num_bars
        self.peak_fall_speed = 0.015
        self.external_clock = False
        self._bg_cache: Optional[Tuple[Tuple[int, int, str], QPixmap]] = None

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._on_tick)
        self.timer.start(16)

    def set_theme(self, theme: str) -> None:
        self.theme = theme
        self._bg_cache = None
        self.update()

    def advance_frame(self) -> None:
        self.phase += 0.085
        for i in range(self.num_bars):
            self.peak_levels[i] = max(0.0, self.peak_levels[i] - self.peak_fall_speed * 0.7)
        self.update()

    def _on_tick(self) -> None:
        if self.external_clock or not self.isVisible() or state_machine.current_state == AgentState.SLEEP:
            return
        win = self.window()
        if win is not None and win.isMinimized():
            return
        self.advance_frame()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        w, h = self.width(), self.height()

        if self.theme == "pink":
            c_border = QColor(255, 51, 133, 160)
            c_header = QColor(255, 128, 191)
            c_led_low = QColor(180, 20, 90)
            c_led_mid = QColor(255, 51, 133)
            c_led_high = QColor(255, 179, 217)
            c_peak = QColor(255, 255, 255)
            c_text = QColor(255, 179, 217, 210)
            bg_color = QColor(14, 4, 18, 220)
        else:
            c_border = QColor(255, 153, 0, 160)
            c_header = QColor(255, 183, 0)
            c_led_low = QColor(180, 80, 0)
            c_led_mid = QColor(255, 160, 0)
            c_led_high = QColor(255, 235, 100)
            c_peak = QColor(255, 255, 230)
            c_text = QColor(255, 204, 100, 210)
            bg_color = QColor(10, 5, 2, 220)

        chart_top = 25
        chart_bottom = h - 26
        chart_h = chart_bottom - chart_top
        split_y = chart_top + chart_h * 0.72
        upper_h = split_y - chart_top
        lower_h = chart_bottom - split_y - 2.0

        # 1. Cached Static Frame & Labels
        s_key = (w, h, self.theme)
        if getattr(self, "_bg_cache", None) is None or self._bg_cache[0] != s_key:
            pm = QPixmap(max(1, w), max(1, h))
            pm.fill(Qt.transparent)
            bp = QPainter(pm)
            bp.setRenderHint(QPainter.Antialiasing)
            bp.setPen(QPen(c_border, 1.2))
            bp.setBrush(QBrush(bg_color))
            bp.drawRoundedRect(1, 1, w - 2, h - 2, 6, 6)
            c_len = 10
            bp.setPen(QPen(c_header, 2.0))
            bp.drawLine(1, 1, 1 + c_len, 1); bp.drawLine(1, 1, 1, 1 + c_len)
            bp.drawLine(w - 2, 1, w - 2 - c_len, 1); bp.drawLine(w - 2, 1, w - 2, 1 + c_len)
            bp.drawLine(1, h - 2, 1 + c_len, h - 2); bp.drawLine(1, h - 2, 1, h - 2 - c_len)
            bp.drawLine(w - 2, h - 2, w - 2 - c_len, h - 2); bp.drawLine(w - 2, h - 2, w - 2, h - 2 - c_len)
            bp.setFont(QFont("Segoe UI", 8, QFont.Bold))
            bp.setPen(c_header)
            bp.drawText(12, 17, "ACOUSTIC DSP")
            bp.setFont(QFont("Consolas", 7, QFont.Bold))
            bp.setPen(c_peak)
            bp.drawText(QRectF(w - 115, 4, 105, 16), Qt.AlignRight | Qt.AlignVCenter, "[DUPLEX 48kHz]")
            bp.setPen(QPen(QColor(c_header.red(), c_header.green(), c_header.blue(), 80), 0.8))
            bp.drawLine(12, split_y + 1.0, w - 12, split_y + 1.0)
            bp.setFont(QFont("Consolas", 6))
            bp.setPen(QColor(c_header.red(), c_header.green(), c_header.blue(), 140))
            freq_labels = ["32Hz", "125Hz", "500Hz", "2kHz", "8kHz", "16kHz"]
            for idx, fl in enumerate(freq_labels):
                fx = 12 + (idx / float(len(freq_labels) - 1)) * (w - 45)
                bp.drawText(fx, h - 13, fl)
            bp.setFont(QFont("Consolas", 6, QFont.Bold))
            bp.setPen(c_text)
            bp.drawText(12, h - 4, "FULL-DUPLEX BARGE-IN | ECHO GATE ACTIVE | 32 CH")
            bp.end()
            self._bg_cache = (s_key, pm)
        painter.drawPixmap(0, 0, self._bg_cache[1])

        num_segments = 12
        seg_gap = 1.1
        seg_h = (upper_h - (num_segments - 1) * seg_gap) / float(num_segments)
        bar_total_w = (w - 24) / float(self.num_bars)
        bar_w = max(2.5, bar_total_w - 2.0)

        is_spk = getattr(ultron_voice, "is_speaking", False)
        out_rms = float(getattr(ultron_voice, "current_output_rms", 0.0) or 0.0)
        in_rms = float(getattr(wake_word_daemon, "last_rms", 0.0) or 0.0)
        live_level = max(out_rms, in_rms)
        base_boost = 1.15 if is_spk else 0.72
        boost = max(0.60, min(1.45, base_boost + live_level * 4.5))

        # Batched drawRects across 4 color buckets instead of 384 individual draw calls
        low_rects: List[QRectF] = []
        mid_rects: List[QRectF] = []
        high_rects: List[QRectF] = []
        dim_rects: List[QRectF] = []
        refl_rects: List[QRectF] = []
        peak_lines: List[QLineF] = []

        for i in range(self.num_bars):
            sin_val = math.sin(i * 0.42 + self.phase * 1.4)
            cos_val = math.cos(i * 0.28 - self.phase * 0.8)
            noise_val = 0.22 * math.sin(i * 1.5 + self.phase * 3.0)
            level = max(0.08, min(1.0, (abs(sin_val) * 0.55 + abs(cos_val) * 0.35 + noise_val) * boost))
            if level > self.peak_levels[i]:
                self.peak_levels[i] = level

            active_segments = int(level * num_segments)
            bx = 12 + i * bar_total_w
            for s in range(num_segments):
                sy = split_y - (s + 1) * seg_h - s * seg_gap
                r = QRectF(bx, sy, bar_w, seg_h)
                if s < active_segments:
                    frac = s / float(num_segments)
                    if frac < 0.5:
                        low_rects.append(r)
                    elif frac < 0.8:
                        mid_rects.append(r)
                    else:
                        high_rects.append(r)
                else:
                    dim_rects.append(r)

            refl_h = max(2.0, lower_h * level * 0.88)
            refl_rects.append(QRectF(bx, split_y + 2.5, bar_w, refl_h))
            peak_s = int(self.peak_levels[i] * num_segments)
            if peak_s > 0:
                peak_y = split_y - peak_s * seg_h - (peak_s - 1) * seg_gap
                peak_lines.append(QLineF(bx, peak_y, bx + bar_w, peak_y))

        painter.setPen(Qt.NoPen)
        c_dim = QColor(40, 20, 10, 45) if self.theme == "gold" else QColor(40, 10, 30, 45)
        for rects, col in (
            (dim_rects, c_dim),
            (low_rects, c_led_low),
            (mid_rects, c_led_mid),
            (high_rects, c_led_high),
            (refl_rects, QColor(c_led_mid.red(), c_led_mid.green(), c_led_mid.blue(), 95)),
        ):
            if rects:
                painter.setBrush(QBrush(col))
                painter.drawRects(rects)
        if peak_lines:
            painter.setPen(QPen(c_peak, 1.2))
            painter.drawLines(peak_lines)
        painter.end()

VoiceInterfaceWidget = AcousticSpectrogramWidget


class AiQuickDashboardWidget(QFrame): pass
class AiSidebarWidget(QFrame): pass
class AiChatPanelWidget(QFrame): pass


class ParallelTaskMatrixWidget(QFrame):
    """Live side-by-side parallel task & ReAct phase monitor (60FPS lock-free HUD strip)."""

    cancel_requested = Signal(str)

    def __init__(self, theme: str = "gold", parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.theme = theme
        self._tasks: List[Dict[str, Any]] = []
        self._rows_layout: Optional[QVBoxLayout] = None
        self._init_ui()
        self.cancel_requested.connect(task_manager.cancel_task)

    def _init_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(8, 6, 8, 6)
        root.setSpacing(4)

        hdr = QHBoxLayout()
        self.lbl_title = QLabel("PARALLEL TASK MATRIX")
        self.lbl_title.setFont(QFont("Segoe UI", 8, QFont.Bold))
        self.lbl_count = QLabel("0 ACTIVE // 6 LANES")
        self.lbl_count.setFont(QFont("Consolas", 7, QFont.Bold))
        hdr.addWidget(self.lbl_title)
        hdr.addStretch()
        hdr.addWidget(self.lbl_count)
        root.addLayout(hdr)

        self.lbl_target = QLabel("WRITE TARGET: AUTO (OPEN ANY APP)")
        self.lbl_target.setFont(QFont("Consolas", 7))
        root.addWidget(self.lbl_target)

        self.container = QWidget(self)
        self._rows_layout = QVBoxLayout(self.container)
        self._rows_layout.setContentsMargins(0, 0, 0, 0)
        self._rows_layout.setSpacing(3)
        root.addWidget(self.container)

        self.lbl_idle = QLabel("● 6 ASYNC WORKER LANES READY // FULL-DUPLEX BARGE-IN ON")
        self.lbl_idle.setFont(QFont("Consolas", 7))
        self._rows_layout.addWidget(self.lbl_idle)
        self.set_theme(self.theme)

    def set_theme(self, theme: str) -> None:
        self.theme = theme
        if theme == "pink":
            self.setStyleSheet(
                "ParallelTaskMatrixWidget { background-color: rgba(14, 4, 18, 210); "
                "border: 1px solid rgba(255, 51, 133, 0.45); border-radius: 6px; }"
            )
            self.lbl_title.setStyleSheet("color: #ff80bf; font-weight: bold;")
            self.lbl_count.setStyleSheet("color: #ffe6f2; font-weight: bold;")
            self.lbl_target.setStyleSheet("color: rgba(255, 190, 225, 0.88);")
            self.lbl_idle.setStyleSheet("color: rgba(255, 204, 230, 0.72);")
        else:
            self.setStyleSheet(
                "ParallelTaskMatrixWidget { background-color: rgba(10, 5, 2, 210); "
                "border: 1px solid rgba(255, 153, 0, 0.45); border-radius: 6px; }"
            )
            self.lbl_title.setStyleSheet("color: #ffb700; font-weight: bold;")
            self.lbl_count.setStyleSheet("color: #ffea9f; font-weight: bold;")
            self.lbl_target.setStyleSheet("color: rgba(255, 215, 115, 0.88);")
            self.lbl_idle.setStyleSheet("color: rgba(255, 220, 140, 0.72);")

    def set_status_banner(self, text: str) -> None:
        self.lbl_target.setText((text or "WRITE TARGET: AUTO")[:54])

    def update_tasks(self, tasks: List[Dict[str, Any]]) -> None:
        self._tasks = list(tasks or [])[:4]
        if self._rows_layout is None:
            return
        while self._rows_layout.count():
            item = self._rows_layout.takeAt(0)
            w = item.widget()
            if w is not None and w is not self.lbl_idle:
                w.deleteLater()
            elif w is self.lbl_idle:
                self.lbl_idle.hide()

        active_n = sum(1 for t in self._tasks if t.get("status") in ("RUNNING", "QUEUED"))
        self.lbl_count.setText(f"{active_n} ACTIVE // 6 LANES")
        if not self._tasks:
            self._rows_layout.addWidget(self.lbl_idle)
            self.lbl_idle.show()
            return

        is_pink = self.theme == "pink"
        accent = "#ff4da6" if is_pink else "#ffb700"
        bar_bg = "rgba(255, 51, 133, 0.14)" if is_pink else "rgba(255, 153, 0, 0.14)"

        for t in self._tasks:
            row_w = QWidget(self.container)
            row_lay = QHBoxLayout(row_w)
            row_lay.setContentsMargins(2, 1, 2, 1)
            row_lay.setSpacing(5)

            tid = str(t.get("task_id", "T-00"))
            phase = str(t.get("phase", "EXEC"))
            pct = int(t.get("progress", 0))
            goal = str(t.get("goal", ""))[:26]
            status = str(t.get("status", "RUNNING"))

            lbl = QLabel(f"[{tid}|{phase}] {goal} ({pct}%)")
            lbl.setFont(QFont("Consolas", 7, QFont.Bold))
            col = "#00ffa3" if status == "COMPLETED" else ("#ff5c7c" if status in ("FAILED", "CANCELLED") else accent)
            lbl.setStyleSheet(f"color: {col}; background: {bar_bg}; border-radius: 3px; padding: 2px 4px;")
            row_lay.addWidget(lbl, stretch=1)

            if status in ("RUNNING", "QUEUED"):
                btn = QPushButton("✕")
                btn.setFixedSize(18, 18)
                btn.setCursor(Qt.PointingHandCursor)
                btn.setStyleSheet("QPushButton { background: rgba(255,60,90,0.28); color: #fff; border: none; border-radius: 3px; font-size: 9px; }")
                btn.clicked.connect(lambda _c=False, target_tid=tid: self.cancel_requested.emit(target_tid))
                row_lay.addWidget(btn)

            self._rows_layout.addWidget(row_w)


def _draw_cockpit_grid_backdrop(widget: QWidget, theme: str = "gold") -> None:
    """Blits per-widget cached architectural coordinate blueprint grid (<0.05ms vs 200+ line draws/repaint)."""
    w, h = max(1, widget.width()), max(1, widget.height())
    key = (w, h, theme)
    cached = getattr(widget, "_grid_cache", None)
    if cached is not None and cached[0] == key:
        pix = cached[1]
    else:
        pix = QPixmap(w, h)
        pix.fill(Qt.transparent)
        gp = QPainter(pix)
        gp.setRenderHint(QPainter.Antialiasing, False)
        if theme == "pink":
            c_major = QColor(255, 51, 133, 22)
            c_minor = QColor(255, 51, 133, 9)
            c_cross = QColor(255, 128, 191, 40)
        else:
            c_major = QColor(255, 153, 0, 22)
            c_minor = QColor(255, 153, 0, 9)
            c_cross = QColor(255, 204, 0, 42)
        gp.setPen(QPen(c_minor, 1))
        for x in range(0, w, 16):
            gp.drawLine(x, 0, x, h)
        for y in range(0, h, 16):
            gp.drawLine(0, y, w, y)
        gp.setPen(QPen(c_major, 1))
        for x in range(0, w, 64):
            gp.drawLine(x, 0, x, h)
        for y in range(0, h, 64):
            gp.drawLine(0, y, w, y)
        gp.setPen(QPen(c_cross, 1))
        for x in range(64, w, 128):
            for y in range(64, h, 128):
                gp.drawLine(x - 4, y, x + 4, y)
                gp.drawLine(x, y - 4, x, y + 4)
        gp.end()
        widget._grid_cache = (key, pix)

    painter = QPainter(widget)
    painter.drawPixmap(0, 0, pix)
    painter.end()


# =============================================================================
# 6. ULTRON COCKPIT VIEW (PAGE 0 OF MASTER STACK)
# =============================================================================
class UltronCockpitView(QWidget):
    """
    Ultron Sovereign Cockpit:
    Peak Sagar Builds 3D Holographic Orb + Full Stark Tactical HUD Visualizers.
    """

    def __init__(self, master_app: "UltronDesktopApp") -> None:
        super().__init__()
        self.master = master_app
        self.theme = "gold"
        self._init_ui()

    def paintEvent(self, event) -> None:
        _draw_cockpit_grid_backdrop(self, self.theme)
        super().paintEvent(event)

    def _init_ui(self) -> None:
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(14, 10, 14, 10)
        main_layout.setSpacing(8)

        # TOP STATUS HEADER BAR
        top_header_card = QFrame()
        top_header_card.setStyleSheet("""
            QFrame {
                background-color: rgba(10, 5, 2, 215);
                border: 1px solid rgba(255, 153, 0, 0.40);
                border-radius: 6px;
            }
        """)
        top_header_layout = QHBoxLayout(top_header_card)
        top_header_layout.setContentsMargins(12, 6, 12, 6)
        top_header_layout.setSpacing(10)

        lbl_logo = QLabel("U.L.T.R.O.N. // MULTIMODAL INTELLIGENCE AGENT")
        lbl_logo.setStyleSheet("font-size: 11px; font-weight: 900; color: #ffb700; letter-spacing: 1.5px;")
        top_header_layout.addWidget(lbl_logo)
        top_header_layout.addStretch()

        badges = [
            ("● CORE: ONLINE", "#ffd700"),
            ("💫 MOOD: CALM", "#ffe082"),
            ("🛡️ PROT: SOVEREIGN", "#ffaa00"),
            ("⚡ SYNC: 99.8%", "#ffcc00"),
            ("🧠 IN-RAM: DDR5 ACTIVE", "#ffea9f"),
            ("🎙️ STT: FAST-WHISPER", "#ff9900"),
            ("🎯 VISION: 60 FPS", "#ffffff")
        ]
        self.lbl_mood_badge: Optional[QLabel] = None
        for b_txt, b_col in badges:
            b_lbl = QLabel(b_txt)
            b_lbl.setStyleSheet(f"font-size: 9px; font-weight: bold; color: {b_col}; padding: 2px 6px; background-color: rgba(255, 153, 0, 0.08); border-radius: 4px;")
            top_header_layout.addWidget(b_lbl)
            if "MOOD:" in b_txt:
                self.lbl_mood_badge = b_lbl

        self.btn_briefing = QPushButton("📊 BRIEFING")
        self.btn_briefing.setCursor(Qt.PointingHandCursor)
        self.btn_briefing.setStyleSheet(
            "QPushButton { font-size: 9px; font-weight: bold; color: #ffea9f; padding: 3px 8px; "
            "background-color: rgba(255, 153, 0, 0.16); border: 1px solid rgba(255, 183, 0, 0.45); border-radius: 4px; }"
            "QPushButton:hover { background-color: rgba(255, 153, 0, 0.34); }"
        )
        self.btn_briefing.clicked.connect(self.master._trigger_daily_briefing)
        top_header_layout.addWidget(self.btn_briefing)

        self.btn_gestures = QPushButton("🖐️ Hand Gestures: OFF")
        self.btn_gestures.setCursor(Qt.PointingHandCursor)
        self.btn_gestures.setStyleSheet(
            "QPushButton { font-size: 9px; font-weight: bold; color: #ffea9f; padding: 3px 8px; "
            "background-color: rgba(255, 153, 0, 0.14); border: 1px solid rgba(255, 183, 0, 0.45); border-radius: 4px; }"
            "QPushButton:hover { background-color: rgba(255, 153, 0, 0.34); }"
        )
        self.btn_gestures.clicked.connect(self.master._toggle_hand_gestures)
        top_header_layout.addWidget(self.btn_gestures)

        self.cam_selector = self.master._create_camera_combo(theme="gold", parent=self)
        top_header_layout.addWidget(self.cam_selector)

        self.btn_live_vision = QPushButton("👁️ Live Vision: OFF")
        self.btn_live_vision.setCursor(Qt.PointingHandCursor)
        self.btn_live_vision.setToolTip("Toggle continuous 4 Hz local live screen vision")
        self.btn_live_vision.setStyleSheet(
            "QPushButton { font-size: 9px; font-weight: bold; color: #ffea9f; padding: 3px 8px; "
            "background-color: rgba(255, 153, 0, 0.14); border: 1px solid rgba(255, 183, 0, 0.45); border-radius: 4px; }"
            "QPushButton:hover { background-color: rgba(255, 153, 0, 0.34); }"
        )
        self.btn_live_vision.clicked.connect(self.master._toggle_live_screen_vision)
        top_header_layout.addWidget(self.btn_live_vision)

        self.btn_persona = QPushButton("🌸 Switch to Ai")
        self.btn_persona.setCursor(Qt.PointingHandCursor)
        self.btn_persona.setStyleSheet(
            "QPushButton { font-size: 9px; font-weight: bold; color: #ffb3e6; padding: 3px 9px; "
            "background-color: rgba(255, 51, 133, 0.18); border: 1px solid rgba(255, 128, 191, 0.55); border-radius: 4px; }"
            "QPushButton:hover { background-color: rgba(255, 51, 133, 0.36); }"
        )
        self.btn_persona.clicked.connect(self.master._toggle_voice_persona)
        top_header_layout.addWidget(self.btn_persona)

        main_layout.addWidget(top_header_card)

        # MAIN 3-COLUMN COCKPIT ROW
        center_row = QHBoxLayout()
        center_row.setSpacing(12)

        # Column 1: Left HUD (Spectral Harmonics + Tactical Radar)
        left_col = QVBoxLayout()
        left_col.setSpacing(10)
        self.spectral_widget = QuantumSpectralHarmonicsWidget(theme="gold", parent=self)
        self.radar_widget = TacticalRadarReconWidget(theme="gold", parent=self)
        self.status_mesh = self.spectral_widget
        self.scanner = self.radar_widget
        left_col.addWidget(self.spectral_widget, stretch=5)
        left_col.addWidget(self.radar_widget, stretch=5)
        center_row.addLayout(left_col, stretch=3)

        # Column 2: Center (Peak Sagar Builds Three.js-style 3D Holographic Orb)
        self.orb_widget = PeakFuturisticHolographicOrbWidget(theme="gold", parent=self)
        center_row.addWidget(self.orb_widget, stretch=6)

        # Column 3: Right HUD (Protocols + Spectrogram + Dialogue Log)
        right_col = QVBoxLayout()
        right_col.setSpacing(10)
        self.protocols = ActiveNeuralProtocolsWidget(theme="gold", parent=self)
        self.protocols.protocol_clicked.connect(self.master._on_protocol_clicked)
        self.spectrogram_widget = AcousticSpectrogramWidget(theme="gold", parent=self)
        self.voice_widget = self.spectrogram_widget

        # Dialogue Card
        self.dialogue_card = QFrame()
        diag_layout = QVBoxLayout(self.dialogue_card)
        diag_layout.setContentsMargins(10, 8, 10, 8)
        diag_layout.setSpacing(4)

        header_diag = QHBoxLayout()
        lbl_log = QLabel("NEURAL DIALOGUE NEXUS")
        lbl_log.setFont(QFont("Segoe UI", 9, QFont.Bold))
        lbl_log.setStyleSheet("color: #ffb700; font-weight: bold;")
        self.lbl_log = lbl_log
        header_diag.addWidget(lbl_log)
        header_diag.addStretch()

        self.lbl_status_badge = QLabel("ONLINE")
        self.lbl_status_badge.setStyleSheet("font-size: 10px; font-weight: bold; color: #ffd700; opacity: 0.85;")
        header_diag.addWidget(self.lbl_status_badge)
        diag_layout.addLayout(header_diag)

        self.dialogue_view = QTextEdit()
        self.dialogue_view.setReadOnly(True)
        self.dialogue_view.document().setMaximumBlockCount(140)
        self.dialogue_view.setStyleSheet("""
            QTextEdit {
                background-color: transparent;
                border: none;
                color: #ffea9f;
                font-family: 'Consolas', 'Segoe UI', sans-serif;
                font-size: 11px;
                line-height: 1.4;
            }
        """)
        diag_layout.addWidget(self.dialogue_view)

        self.dialogue_card.setStyleSheet("""
            QFrame {
                background-color: rgba(10, 5, 2, 195);
                border: 1.2px solid rgba(255, 153, 0, 0.45);
                border-radius: 8px;
            }
        """)

        self.task_matrix = ParallelTaskMatrixWidget(theme="gold", parent=self)
        self.topo_hud = TopologicalHudWidget(theme="gold", parent=self)
        right_col.addWidget(self.protocols, stretch=3)
        right_col.addWidget(self.task_matrix, stretch=2)
        right_col.addWidget(self.topo_hud, stretch=1)
        right_col.addWidget(self.spectrogram_widget, stretch=3)
        right_col.addWidget(self.dialogue_card, stretch=4)
        center_row.addLayout(right_col, stretch=4)

        main_layout.addLayout(center_row, stretch=10)

        # BOTTOM COMMAND DECK
        self.deck_card = QFrame()
        self.deck_card.setStyleSheet("""
            QFrame {
                background-color: rgba(10, 5, 2, 220);
                border: 1.2px solid rgba(255, 153, 0, 0.50);
                border-radius: 10px;
            }
        """)
        deck_layout = QVBoxLayout(self.deck_card)
        deck_layout.setContentsMargins(12, 8, 12, 6)
        deck_layout.setSpacing(6)

        # Real-Time Google-Voice-Style Live Caption Bar (muted gray interim vs bright white final)
        self.live_caption_label = QLabel("")
        self.live_caption_label.setWordWrap(True)
        self.live_caption_label.setVisible(False)
        self.live_caption_label.setStyleSheet("""
            QLabel {
                background-color: rgba(255, 153, 0, 0.08);
                border: 1px solid rgba(255, 153, 0, 0.30);
                border-radius: 8px;
                color: #9aa0a6;
                font-size: 12px;
                padding: 5px 12px;
            }
        """)
        deck_layout.addWidget(self.live_caption_label)

        input_row = QHBoxLayout()
        input_row.setSpacing(10)

        self.btn_mic = QPushButton("🎙️")
        self.btn_mic.setFixedSize(40, 38)
        self.btn_mic.setCursor(Qt.PointingHandCursor)
        self.btn_mic.clicked.connect(self.master._toggle_mic)
        input_row.addWidget(self.btn_mic)

        self.btn_speed = QPushButton("🔊 1.0x")
        self.btn_speed.setFixedSize(70, 38)
        self.btn_speed.setCursor(Qt.PointingHandCursor)
        self.btn_speed.setToolTip("Cycle voice reading speed (1.0x, 1.25x, 1.5x, 1.75x, 2.0x)")
        self.btn_speed.clicked.connect(self.master._cycle_playback_speed)
        input_row.addWidget(self.btn_speed)

        self.btn_mini_orb = QPushButton("◎")
        self.btn_mini_orb.setFixedSize(36, 38)
        self.btn_mini_orb.setCursor(Qt.PointingHandCursor)
        self.btn_mini_orb.setToolTip("Dock to 120x120px Futuristic Floating Orb + Live Screen Vision")
        self.btn_mini_orb.clicked.connect(self.master.enter_mini_orb_mode)
        input_row.addWidget(self.btn_mini_orb)

        self.btn_vision = QPushButton("🎯")
        self.btn_vision.setFixedSize(36, 36)
        self.btn_vision.clicked.connect(self.master._toggle_vision)
        # Extra buttons removed from row per Ishu's request for clean text chat input

        self.input_text = QLineEdit()
        self.input_text.setPlaceholderText("Awaiting directive, Ishu... (or type e.g. 'In Blender make 3D model', 'Open VS Code', 'Take screenshot')")
        self.input_text.setStyleSheet("""
            QLineEdit {
                background-color: rgba(255, 255, 255, 0.05);
                border: 1.2px solid #ff9900;
                border-radius: 19px;
                color: #ffffff;
                font-size: 12px;
                padding: 9px 16px;
            }
            QLineEdit:focus {
                border: 1.2px solid #ffd700;
                background-color: rgba(255, 255, 255, 0.08);
            }
        """)
        self.input_text.returnPressed.connect(self.master._submit_text_directive)
        input_row.addWidget(self.input_text, stretch=10)

        self.btn_engine_icon = QPushButton("🧭")
        self.btn_engine_icon.setFixedSize(36, 36)
        self.btn_engine_icon.clicked.connect(self.master._toggle_engine_mode)
        # Extra buttons removed from row per Ishu's request for clean text chat input

        self.btn_send = QPushButton("➤")
        self.btn_send.setFixedSize(48, 38)
        self.btn_send.setCursor(Qt.PointingHandCursor)
        self.btn_send.setStyleSheet("""
            QPushButton {
                background-color: #ff9900;
                border: none;
                border-radius: 6px;
                color: #110500;
                font-size: 14px;
                font-weight: bold;
            }
            QPushButton:hover { background-color: #ffaa00; }
        """)
        self.btn_send.clicked.connect(self.master._submit_text_directive)
        input_row.addWidget(self.btn_send)

        btn_ctrl_style = """
            QPushButton {
                background-color: rgba(255, 153, 0, 0.12);
                border: 1.2px solid rgba(255, 153, 0, 0.45);
                border-radius: 6px;
                color: #ffffff;
                font-size: 13px;
            }
            QPushButton:hover {
                background-color: rgba(255, 153, 0, 0.28);
                border: 1.2px solid #ffaa00;
            }
        """
        self.btn_mic.setStyleSheet(btn_ctrl_style)
        self.btn_speed.setStyleSheet(
            btn_ctrl_style.replace("font-size: 13px;", "font-size: 11px; font-weight: bold;")
        )
        self.btn_mini_orb.setStyleSheet(btn_ctrl_style)
        self.btn_vision.setStyleSheet(btn_ctrl_style)
        self.btn_engine_icon.setStyleSheet(btn_ctrl_style)

        deck_layout.addLayout(input_row)

        self.lbl_telemetry = QLabel("RAM: 1.4 GB / 16.0 GB DDR5  |  VRAM: 1.6 GB / 4.0 GB RTX 3050  |  SSD: 0.00 GB / 20.0 GB  |  BATTERY: AC POWER")
        self.lbl_telemetry.setFont(QFont("Consolas", 8))
        self.lbl_telemetry.setAlignment(Qt.AlignCenter)
        self.lbl_telemetry.setStyleSheet("color: #ffb700;")
        deck_layout.addWidget(self.lbl_telemetry)

        main_layout.addWidget(self.deck_card, stretch=1)

        # Internal compatibility attributes
        self.btn_power = QPushButton("🟢 ONLINE (Click to Sleep)")
        self.btn_engine = QPushButton("⚡ Mode: Gemini Live")
        self.btn_pin = QPushButton("📌 PIN")

        self.lbl_ram = QLabel("RAM: 1.4 GB / 16.0 GB")
        self.bar_ram = QProgressBar()
        self.bar_ram.setTextVisible(False)
        self.lbl_vram = QLabel("VRAM: 1.6 GB / 4.0 GB")
        self.bar_vram = QProgressBar()
        self.bar_vram.setTextVisible(False)
        self.lbl_ssd = QLabel("SSD: 0.0 GB / 20.0 GB")
        self.bar_ssd = QProgressBar()
        self.bar_ssd.setTextVisible(False)
        self.lbl_battery = QLabel("BATTERY: AC POWER")


# =============================================================================
# 7. AI HOSHINO ASSISTANT VIEW (PAGE 1 OF MASTER STACK)
# =============================================================================
class AiAssistantView(QWidget):
    """
    Ai Hoshino Astral Cockpit:
    Peak Sagar Builds 3D Holographic Orb in Pink / Star Sakura + Full Astral HUD.
    """

    def __init__(self, master_app: "UltronDesktopApp") -> None:
        super().__init__()
        self.master = master_app
        self.theme = "pink"
        self._init_ui()

    def paintEvent(self, event) -> None:
        _draw_cockpit_grid_backdrop(self, self.theme)
        super().paintEvent(event)

    def _init_ui(self) -> None:
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(14, 10, 14, 10)
        main_layout.setSpacing(8)

        # TOP STATUS HEADER BAR
        top_header_card = QFrame()
        top_header_card.setStyleSheet("""
            QFrame {
                background-color: rgba(14, 4, 18, 215);
                border: 1px solid rgba(255, 51, 133, 0.40);
                border-radius: 6px;
            }
        """)
        top_header_layout = QHBoxLayout(top_header_card)
        top_header_layout.setContentsMargins(12, 6, 12, 6)
        top_header_layout.setSpacing(10)

        lbl_logo = QLabel("AI HOSHINO // ASTRAL CONSCIOUSNESS")
        lbl_logo.setStyleSheet("font-size: 11px; font-weight: 900; color: #ff80bf; letter-spacing: 1.5px;")
        top_header_layout.addWidget(lbl_logo)
        top_header_layout.addStretch()

        badges = [
            ("● CORE: ONLINE", "#ff99cc"),
            ("💖 MOOD: CALM", "#ffb3d9"),
            ("🌸 PERSONALITY: AI", "#ff80bf"),
            ("⚡ SYNC: 99.8%", "#ff66b2"),
            ("🧠 IN-RAM: DDR5 ACTIVE", "#ffe6f2"),
            ("🎙️ STT: FAST-WHISPER", "#ff3385"),
            ("🎯 VISION: 60 FPS", "#ffffff")
        ]
        self.lbl_mood_badge: Optional[QLabel] = None
        for b_txt, b_col in badges:
            b_lbl = QLabel(b_txt)
            b_lbl.setStyleSheet(f"font-size: 9px; font-weight: bold; color: {b_col}; padding: 2px 6px; background-color: rgba(255, 51, 133, 0.08); border-radius: 4px;")
            top_header_layout.addWidget(b_lbl)
            if "MOOD:" in b_txt:
                self.lbl_mood_badge = b_lbl

        self.btn_briefing = QPushButton("📊 BRIEFING")
        self.btn_briefing.setCursor(Qt.PointingHandCursor)
        self.btn_briefing.setStyleSheet(
            "QPushButton { font-size: 9px; font-weight: bold; color: #ffe6f2; padding: 3px 8px; "
            "background-color: rgba(255, 51, 133, 0.16); border: 1px solid rgba(255, 128, 191, 0.45); border-radius: 4px; }"
            "QPushButton:hover { background-color: rgba(255, 51, 133, 0.35); }"
        )
        self.btn_briefing.clicked.connect(self.master._trigger_daily_briefing)
        top_header_layout.addWidget(self.btn_briefing)

        self.btn_gestures = QPushButton("🖐️ Hand Gestures: OFF")
        self.btn_gestures.setCursor(Qt.PointingHandCursor)
        self.btn_gestures.setStyleSheet(
            "QPushButton { font-size: 9px; font-weight: bold; color: #ffe6f2; padding: 3px 8px; "
            "background-color: rgba(255, 51, 133, 0.14); border: 1px solid rgba(255, 128, 191, 0.45); border-radius: 4px; }"
            "QPushButton:hover { background-color: rgba(255, 51, 133, 0.35); }"
        )
        self.btn_gestures.clicked.connect(self.master._toggle_hand_gestures)
        top_header_layout.addWidget(self.btn_gestures)

        self.cam_selector = self.master._create_camera_combo(theme="pink", parent=self)
        top_header_layout.addWidget(self.cam_selector)

        self.btn_live_vision = QPushButton("👁️ Live Vision: OFF")
        self.btn_live_vision.setCursor(Qt.PointingHandCursor)
        self.btn_live_vision.setToolTip("Toggle continuous 4 Hz local live screen vision")
        self.btn_live_vision.setStyleSheet(
            "QPushButton { font-size: 9px; font-weight: bold; color: #ffe6f2; padding: 3px 8px; "
            "background-color: rgba(255, 51, 133, 0.14); border: 1px solid rgba(255, 128, 191, 0.45); border-radius: 4px; }"
            "QPushButton:hover { background-color: rgba(255, 51, 133, 0.35); }"
        )
        self.btn_live_vision.clicked.connect(self.master._toggle_live_screen_vision)
        top_header_layout.addWidget(self.btn_live_vision)

        self.btn_persona = QPushButton("⚡ Switch to Core")
        self.btn_persona.setCursor(Qt.PointingHandCursor)
        self.btn_persona.setStyleSheet(
            "QPushButton { font-size: 9px; font-weight: bold; color: #ffd700; padding: 3px 9px; "
            "background-color: rgba(255, 170, 0, 0.16); border: 1px solid rgba(255, 200, 70, 0.55); border-radius: 4px; }"
            "QPushButton:hover { background-color: rgba(255, 170, 0, 0.35); }"
        )
        self.btn_persona.clicked.connect(self.master._toggle_voice_persona)
        top_header_layout.addWidget(self.btn_persona)

        main_layout.addWidget(top_header_card)

        # MAIN 3-COLUMN COCKPIT ROW
        center_row = QHBoxLayout()
        center_row.setSpacing(12)

        # Column 1: Left HUD (Spectral Harmonics + Tactical Radar)
        left_col = QVBoxLayout()
        left_col.setSpacing(10)
        self.spectral_widget = QuantumSpectralHarmonicsWidget(theme="pink", parent=self)
        self.radar_widget = TacticalRadarReconWidget(theme="pink", parent=self)
        left_col.addWidget(self.spectral_widget, stretch=5)
        left_col.addWidget(self.radar_widget, stretch=5)
        center_row.addLayout(left_col, stretch=3)

        # Column 2: Center (Peak Sagar Builds Three.js-style 3D Holographic Orb in Pink)
        self.character_widget = PeakFuturisticHolographicOrbWidget(theme="pink", parent=self)
        self.orb_widget = self.character_widget
        center_row.addWidget(self.character_widget, stretch=6)

        # Column 3: Right HUD (Protocols + Spectrogram + Dialogue Log)
        right_col = QVBoxLayout()
        right_col.setSpacing(10)
        self.protocols = ActiveNeuralProtocolsWidget(theme="pink", parent=self)
        self.protocols.protocol_clicked.connect(self.master._on_protocol_clicked)
        self.spectrogram_widget = AcousticSpectrogramWidget(theme="pink", parent=self)

        # Dialogue Card
        self.dialogue_card = QFrame()
        diag_layout = QVBoxLayout(self.dialogue_card)
        diag_layout.setContentsMargins(10, 8, 10, 8)
        diag_layout.setSpacing(4)

        header_diag = QHBoxLayout()
        lbl_log = QLabel("ASTRAL DIALOGUE NEXUS")
        lbl_log.setFont(QFont("Segoe UI", 9, QFont.Bold))
        lbl_log.setStyleSheet("color: #ff80bf; font-weight: bold;")
        self.lbl_log = lbl_log
        header_diag.addWidget(lbl_log)
        header_diag.addStretch()

        self.lbl_status_badge = QLabel("ONLINE")
        self.lbl_status_badge.setStyleSheet("font-size: 10px; font-weight: bold; color: #ff99cc; opacity: 0.85;")
        header_diag.addWidget(self.lbl_status_badge)
        diag_layout.addLayout(header_diag)

        self.dialogue_view = QTextEdit()
        self.dialogue_view.setReadOnly(True)
        self.dialogue_view.document().setMaximumBlockCount(140)
        self.dialogue_view.setStyleSheet("""
            QTextEdit {
                background-color: transparent;
                border: none;
                color: #ffe6f2;
                font-family: 'Segoe UI', sans-serif;
                font-size: 11px;
                line-height: 1.4;
            }
        """)
        diag_layout.addWidget(self.dialogue_view)

        self.dialogue_card.setStyleSheet("""
            QFrame {
                background-color: rgba(14, 4, 18, 195);
                border: 1.2px solid rgba(255, 51, 133, 0.45);
                border-radius: 8px;
            }
        """)

        self.task_matrix = ParallelTaskMatrixWidget(theme="pink", parent=self)
        self.topo_hud = TopologicalHudWidget(theme="pink", parent=self)
        right_col.addWidget(self.protocols, stretch=3)
        right_col.addWidget(self.task_matrix, stretch=2)
        right_col.addWidget(self.topo_hud, stretch=1)
        right_col.addWidget(self.spectrogram_widget, stretch=3)
        right_col.addWidget(self.dialogue_card, stretch=4)
        center_row.addLayout(right_col, stretch=4)

        main_layout.addLayout(center_row, stretch=10)

        # BOTTOM COMMAND DECK
        self.deck_card = QFrame()
        self.deck_card.setStyleSheet("""
            QFrame {
                background-color: rgba(14, 4, 18, 220);
                border: 1.2px solid rgba(255, 51, 133, 0.50);
                border-radius: 10px;
            }
        """)
        deck_layout = QVBoxLayout(self.deck_card)
        deck_layout.setContentsMargins(12, 8, 12, 6)
        deck_layout.setSpacing(6)

        # Real-Time Google-Voice-Style Live Caption Bar (muted gray interim vs bright white final)
        self.live_caption_label = QLabel("")
        self.live_caption_label.setWordWrap(True)
        self.live_caption_label.setVisible(False)
        self.live_caption_label.setStyleSheet("""
            QLabel {
                background-color: rgba(255, 51, 133, 0.10);
                border: 1px solid rgba(255, 51, 133, 0.35);
                border-radius: 8px;
                color: #9aa0a6;
                font-size: 12px;
                padding: 5px 12px;
            }
        """)
        deck_layout.addWidget(self.live_caption_label)

        input_row = QHBoxLayout()
        input_row.setSpacing(10)

        self.btn_mic = QPushButton("🎙️")
        self.btn_mic.setFixedSize(40, 38)
        self.btn_mic.setCursor(Qt.PointingHandCursor)
        self.btn_mic.clicked.connect(self.master._toggle_mic)
        input_row.addWidget(self.btn_mic)

        self.btn_speed = QPushButton("🔊 1.0x")
        self.btn_speed.setFixedSize(70, 38)
        self.btn_speed.setCursor(Qt.PointingHandCursor)
        self.btn_speed.setToolTip("Cycle voice reading speed (1.0x, 1.25x, 1.5x, 1.75x, 2.0x)")
        self.btn_speed.clicked.connect(self.master._cycle_playback_speed)
        input_row.addWidget(self.btn_speed)

        self.btn_mini_orb = QPushButton("◎")
        self.btn_mini_orb.setFixedSize(36, 38)
        self.btn_mini_orb.setCursor(Qt.PointingHandCursor)
        self.btn_mini_orb.setToolTip("Dock to 120x120px Futuristic Floating Orb + Live Screen Vision")
        self.btn_mini_orb.clicked.connect(self.master.enter_mini_orb_mode)
        input_row.addWidget(self.btn_mini_orb)

        self.btn_vision = QPushButton("🎯")
        self.btn_vision.setFixedSize(36, 36)
        self.btn_vision.clicked.connect(self.master._toggle_vision)
        # Extra buttons removed from row per Ishu's request for clean text chat input

        self.input_text = QLineEdit()
        self.input_text.setPlaceholderText("Awaiting directive, Ishu... (or type e.g. 'In Blender make 3D model', 'Open VS Code', 'Take screenshot')")
        self.input_text.setStyleSheet("""
            QLineEdit {
                background-color: rgba(255, 255, 255, 0.05);
                border: 1.2px solid #ff3385;
                border-radius: 19px;
                color: #ffffff;
                font-size: 12px;
                padding: 9px 16px;
            }
            QLineEdit:focus {
                border: 1.2px solid #ff80bf;
                background-color: rgba(255, 255, 255, 0.08);
            }
        """)
        self.input_text.returnPressed.connect(self.master._submit_text_directive)
        input_row.addWidget(self.input_text, stretch=10)

        self.btn_engine_icon = QPushButton("🧭")
        self.btn_engine_icon.setFixedSize(36, 36)
        self.btn_engine_icon.clicked.connect(self.master._toggle_engine_mode)
        # Extra buttons removed from row per Ishu's request for clean text chat input

        self.btn_send = QPushButton("➤")
        self.btn_send.setFixedSize(48, 38)
        self.btn_send.setCursor(Qt.PointingHandCursor)
        self.btn_send.setStyleSheet("""
            QPushButton {
                background-color: #ff3385;
                border: none;
                border-radius: 6px;
                color: #ffffff;
                font-size: 14px;
                font-weight: bold;
            }
            QPushButton:hover { background-color: #ff66a3; }
        """)
        self.btn_send.clicked.connect(self.master._submit_text_directive)
        input_row.addWidget(self.btn_send)

        btn_ctrl_style = """
            QPushButton {
                background-color: rgba(255, 51, 133, 0.15);
                border: 1.2px solid rgba(255, 51, 133, 0.50);
                border-radius: 6px;
                color: #ffffff;
                font-size: 13px;
            }
            QPushButton:hover {
                background-color: rgba(255, 51, 133, 0.35);
                border: 1.2px solid #ff3385;
            }
        """
        self.btn_mic.setStyleSheet(btn_ctrl_style)
        self.btn_speed.setStyleSheet(
            btn_ctrl_style.replace("font-size: 13px;", "font-size: 11px; font-weight: bold;")
        )
        self.btn_mini_orb.setStyleSheet(btn_ctrl_style)
        self.btn_vision.setStyleSheet(btn_ctrl_style)
        self.btn_engine_icon.setStyleSheet(btn_ctrl_style)

        deck_layout.addLayout(input_row)

        self.lbl_telemetry = QLabel("RAM: 1.4 GB / 16.0 GB DDR5  |  VRAM: 1.6 GB / 4.0 GB RTX 3050  |  SSD: 0.00 GB / 20.0 GB  |  BATTERY: AC POWER")
        self.lbl_telemetry.setFont(QFont("Consolas", 8))
        self.lbl_telemetry.setAlignment(Qt.AlignCenter)
        self.lbl_telemetry.setStyleSheet("color: #ff99cc;")
        deck_layout.addWidget(self.lbl_telemetry)

        main_layout.addWidget(self.deck_card, stretch=1)

        # Internal compatibility attributes
        self.btn_power = QPushButton("🟢 ONLINE (Click to Sleep)")
        self.btn_engine = QPushButton("⚡ Mode: Gemini Live")
        self.btn_pin = QPushButton("📌 PIN")

        self.sidebar_widget = AiSidebarWidget(self)
        self.dashboard_widget = AiQuickDashboardWidget(self)
        self.chat_panel = AiChatPanelWidget(self)


# =============================================================================
# 8. MASTER DESKTOP WINDOW CONTAINER (With High-Speed Typewriter Streamer)
# =============================================================================

class UltronDesktopApp(QMainWindow):
    """Sovereign Dual-Matrix Desktop Interface with Peak Sagar Builds Ultron Cockpit."""

    dialogue_signal = Signal(str, str)
    telemetry_signal = Signal(float, float, float)
    state_signal = Signal(str)
    persona_signal = Signal(str)
    emotion_signal = Signal(dict)
    live_caption_signal = Signal(str, bool, bool)
    speed_signal = Signal(float)
    gesture_signal = Signal(bool)
    camera_signal = Signal()
    live_vision_signal = Signal(bool, str, int)
    minimize_signal = Signal()
    maximize_signal = Signal()
    tasks_signal = Signal(list)
    _hud_banner_signal = Signal(str)
    _fg_info_signal = Signal(dict)

    def __init__(self, supervisor: UltronSupervisor) -> None:
        super().__init__()
        self.supervisor = supervisor

        self.master_stack = QStackedWidget(self)
        self.setCentralWidget(self.master_stack)

        self.ultron_view = UltronCockpitView(self)
        self.ai_view = AiAssistantView(self)

        self.master_stack.addWidget(self.ultron_view)  # Index 0: Ultron Cockpit
        self.master_stack.addWidget(self.ai_view)      # Index 1: Ai Hoshino

        self.resize(1200, 720)
        self.setMinimumSize(1020, 620)

        # Compact 120x120px Always-On-Top Floating Circular Orb for Auto-Minimize Mode
        self.mini_orb = MiniFloatingOrbWidget(self)
        self.is_mini_orb_mode: bool = False
        self.auto_minimize_enabled: bool = (os.environ.get("QT_QPA_PLATFORM", "").lower() != "offscreen")
        self._restore_cooldown_until: float = 0.0
        self._external_fg_since: Optional[float] = None
        self._own_pid: int = os.getpid()
        self._chat_scroll_anims: List[QPropertyAnimation] = []
        self._bg_ui_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="UltronHUDAsync")
        self._fg_poll_inflight: bool = False
        self._telemetry_inflight: bool = False

        # Signal connections
        self.dialogue_signal.connect(self._add_dialogue_entry)
        self.telemetry_signal.connect(self._update_telemetry_ui)
        self.state_signal.connect(self._on_state_changed_ui)
        self.persona_signal.connect(self._on_persona_switched_ui)
        self.emotion_signal.connect(self._on_emotion_changed_ui)
        self.live_caption_signal.connect(self._on_live_caption_ui)
        self.speed_signal.connect(self._on_speed_changed_ui)
        self.gesture_signal.connect(self._on_gesture_state_ui)
        self.camera_signal.connect(self._sync_all_camera_combos)
        self.live_vision_signal.connect(self._on_live_vision_ui)
        self.minimize_signal.connect(self.enter_mini_orb_mode)
        self.maximize_signal.connect(self.restore_from_mini_orb_mode)
        self.tasks_signal.connect(self._on_tasks_snapshot_ui)
        self._hud_banner_signal.connect(self._on_hud_banner_ui)
        self._fg_info_signal.connect(self._on_foreground_info_ui)
        if hasattr(self.supervisor, "ui_bridge"):
            self.supervisor.ui_bridge.minimize_hud.connect(self.enter_mini_orb_mode)
            self.supervisor.ui_bridge.maximize_hud.connect(self.restore_from_mini_orb_mode)
            self.supervisor.ui_bridge.show_hud.connect(self.restore_from_mini_orb_mode)

        # EventBus Subscriptions
        event_bus.subscribe("ui/dialogue_update", self._on_dialogue_event)
        event_bus.subscribe("agent/persona_switched", self._on_persona_switched_event)
        event_bus.subscribe("ui/persona_switched", self._on_persona_switched_event)
        event_bus.subscribe("ui/emotion_changed", self._on_emotion_event)
        event_bus.subscribe("ui/live_caption", self._on_live_caption_event)
        event_bus.subscribe("ui/playback_speed_changed", self._on_speed_changed_event)
        event_bus.subscribe("vision/gesture_state", self._on_gesture_state_event)
        event_bus.subscribe("vision/camera_selected", lambda _: self.camera_signal.emit())
        event_bus.subscribe("vision/live_scene_updated", self._on_live_vision_event)
        event_bus.subscribe("tasks/snapshot", self._on_tasks_snapshot_event)
        event_bus.subscribe("react/step", self._on_react_or_writer_event)
        event_bus.subscribe("screen_writer/completed", self._on_react_or_writer_event)
        event_bus.subscribe("sentinel/proactive_staged", self._on_sentinel_staged_event)
        event_bus.subscribe("agent/opencode_progress", self._on_opencode_progress_event)
        event_bus.subscribe("ui/minimize_hud", lambda _: self.minimize_signal.emit())
        event_bus.subscribe("ui/maximize_hud", lambda _: self.maximize_signal.emit())
        event_bus.subscribe("ui/show_hud", lambda _: self.maximize_signal.emit())

        # Smooth Auto-Scroll Hooks on both Ultron & Ai Dialogue boxes
        self._bind_chat_autoscroll(self.ultron_view.dialogue_view)
        self._bind_chat_autoscroll(self.ai_view.dialogue_view)

        # Single Locked 60+ FPS Compositor Frame Clock (drives visible active view widgets cleanly in lockstep)
        for v in (self.ultron_view, self.ai_view):
            for w_attr in ("orb_widget", "spectral_widget", "radar_widget", "spectrogram_widget"):
                w_obj = getattr(v, w_attr, None)
                if w_obj is not None:
                    w_obj.external_clock = True
        self._render_clock = QTimer(self)
        self._render_clock.setTimerType(Qt.TimerType.PreciseTimer)
        self._render_clock.setInterval(15)
        self._render_clock.timeout.connect(self._on_master_frame_tick)
        self._render_clock.start()

        # Active Foreground App Monitor (zero Win32/psutil calls on Qt GUI thread; offloaded to _bg_ui_pool)
        self._fg_watch_timer = QTimer(self)
        self._fg_watch_timer.timeout.connect(self._check_foreground_app_switch)
        self._fg_watch_timer.start(750)

        # Telemetry Polling Timer (every 1.5s via reusable worker pool)
        self._proc = None
        self.telemetry_timer = QTimer(self)
        self.telemetry_timer.timeout.connect(self._poll_telemetry)
        self.telemetry_timer.start(1500)

        # Lightweight Gen-0 GC sweep on GUI thread (sub-millisecond, eliminates Gen-2 UI hitches)
        self._gc_timer = QTimer(self)
        self._gc_timer.timeout.connect(self._run_main_thread_gc)
        self._gc_timer.start(25000)

        # High-Speed Typewriter Dialogue Streamer Queue
        self._typewriter_queue: List[Tuple[str, str, str]] = []  # (view_name, full_html, plain_text)
        self._stream_timer = QTimer(self)
        self._stream_timer.timeout.connect(self._on_stream_tick)
        self._stream_timer.start(120)

        # Set initial UI view according to persona
        self._apply_theme_and_view(persona.active_persona)

        # Initial Welcome Dialogue
        self._add_dialogue_entry(
            "AI" if persona.is_anime_mode() else "CORE",
            "Good morning, Ishu! All neural matrices and DDR5 memory are active. ⭐" if persona.is_anime_mode()
            else "Quantum neural matrix initialized. Systems online and listening, Ishu."
        )

    def _apply_theme_and_view(self, persona_name: str) -> None:
        is_anime = (persona_name in ("anime_girl", "ai", "girl", "cute"))

        if is_anime:
            self.master_stack.setCurrentIndex(1)
            self.setWindowTitle("Ai Hoshino Astral Consciousness Matrix - Ultron v4.0")
            self.setStyleSheet("""
                QMainWindow { background-color: #08020a; }
                QWidget { color: #ffffff; font-family: 'Segoe UI', sans-serif; }
            """)
        else:
            self.master_stack.setCurrentIndex(0)
            self.setWindowTitle("U.L.T.R.O.N. Sovereign Intelligence Cockpit - Ultron v4.0")
            self.setStyleSheet("""
                QMainWindow { background-color: #060301; }
                QWidget { color: #ffb700; font-family: 'Segoe UI', 'Consolas', sans-serif; }
            """)

        self._sync_ui_state()

    def _sync_ui_state(self) -> None:
        is_sleeping = (state_machine.current_state == AgentState.SLEEP)

        if is_sleeping:
            self.ultron_view.lbl_status_badge.setText("DORMANT")
            self.ultron_view.btn_power.setText("💤 DORMANT (Click to Wake)")
            self.ai_view.lbl_status_badge.setText("DORMANT")
            self.ai_view.btn_power.setText("💤 DORMANT (Click to Wake)")
        else:
            self.ultron_view.lbl_status_badge.setText("ONLINE")
            self.ultron_view.btn_power.setText("🟢 ONLINE (Click to Sleep)")
            self.ai_view.lbl_status_badge.setText("ONLINE")
            self.ai_view.btn_power.setText("🟢 ONLINE (Click to Sleep)")

        self.ultron_view.btn_persona.setText("🌸 Switch to Ai")
        self.ai_view.btn_persona.setText("⚡ Switch to Core")
        self._on_speed_changed_ui(float(getattr(ultron_voice, "playback_speed", 1.0) or 1.0))
        self._on_gesture_state_ui(bool(gesture_controller_manager.is_running))
        scene = state_store.live_screen_scene
        app_disp = (
            (getattr(scene, "foreground_exe", "") or getattr(scene, "window_title", "") or "Desktop")
            if scene
            else "Desktop"
        )
        node_cnt = len(getattr(scene, "elements", {}) or {}) if scene else 0
        self._on_live_vision_ui(bool(live_screen_observer.is_running()), app_disp, node_cnt)

    @staticmethod
    def _format_speed_label(speed: float) -> str:
        if abs(speed - 1.0) < 0.01:
            return "🔊 1.0x"
        if abs(speed - 2.0) < 0.01:
            return "🔊 2.0x"
        return f"🔊 {speed:g}x"

    def _cycle_playback_speed(self) -> None:
        new_spd = ultron_voice.cycle_playback_speed()
        self._on_speed_changed_ui(new_spd)

    def _on_speed_changed_event(self, event_or_payload: Any) -> None:
        payload = event_or_payload.payload if hasattr(event_or_payload, "payload") else event_or_payload
        if isinstance(payload, dict) and "speed" in payload:
            self.speed_signal.emit(float(payload["speed"]))

    @Slot(float)
    def _on_speed_changed_ui(self, speed: float) -> None:
        lbl = self._format_speed_label(speed)
        if getattr(self.ultron_view, "btn_speed", None):
            self.ultron_view.btn_speed.setText(lbl)
        if getattr(self.ai_view, "btn_speed", None):
            self.ai_view.btn_speed.setText(lbl)

    def _on_live_caption_event(self, event_or_payload: Any) -> None:
        payload = event_or_payload.payload if hasattr(event_or_payload, "payload") else event_or_payload
        if isinstance(payload, dict):
            text = str(payload.get("text", "") or "")
            is_final = bool(payload.get("is_final", False))
            visible = bool(payload.get("visible", False))
            self.live_caption_signal.emit(text, is_final, visible)

    @Slot(str, bool, bool)
    def _on_live_caption_ui(self, text: str, is_final: bool, visible: bool) -> None:
        views = (
            (self.ultron_view, "rgba(255, 153, 0, 0.08)", "rgba(255, 153, 0, 0.30)", "rgba(255, 183, 0, 0.72)"),
            (self.ai_view, "rgba(255, 51, 133, 0.10)", "rgba(255, 51, 133, 0.35)", "rgba(255, 128, 191, 0.75)"),
        )
        for view, bg, border_interim, border_final in views:
            lbl = getattr(view, "live_caption_label", None)
            if lbl is None:
                continue
            # 2D "Listening..." bar removed cleanly: 3D Orb handles visual Listening state, captions appear only with words
            if not visible or not text.strip():
                lbl.setText("")
                lbl.setVisible(False)
                continue
            if is_final:
                lbl.setText(f"🎙️ {text}")
                lbl.setStyleSheet(
                    f"QLabel {{ background-color: {bg}; border: 1.2px solid {border_final}; "
                    "border-radius: 8px; color: #ffffff; font-size: 12px; font-weight: 600; padding: 5px 12px; }}"
                )
            else:
                lbl.setText(f"🎙️ {text}")
                lbl.setStyleSheet(
                    f"QLabel {{ background-color: {bg}; border: 1px solid {border_interim}; "
                    "border-radius: 8px; color: #9aa0a6; font-size: 12px; font-weight: normal; padding: 5px 12px; }}"
                )
            lbl.setVisible(True)

    def _bind_chat_autoscroll(self, text_edit: QTextEdit) -> None:
        """Hooks scrollbar rangeChanged & contentsChanged so chat always smoothly tracks latest prompt/reply."""
        sb = text_edit.verticalScrollBar()
        sb.rangeChanged.connect(lambda _min, _max, te=text_edit: self._scroll_chat_to_bottom(te, smooth=True))
        text_edit.document().contentsChanged.connect(lambda te=text_edit: self._scroll_chat_to_bottom(te, smooth=True))

    def _scroll_chat_to_bottom(self, text_edit: QTextEdit, smooth: bool = True) -> None:
        sb = text_edit.verticalScrollBar()
        target_val = sb.maximum()
        text_edit.moveCursor(QTextCursor.MoveOperation.End)
        if not smooth or abs(sb.value() - target_val) <= 2 or not text_edit.isVisible():
            sb.setValue(target_val)
            return
        anim = QPropertyAnimation(sb, b"value", text_edit)
        anim.setDuration(180)
        anim.setStartValue(sb.value())
        anim.setEndValue(target_val)
        anim.setEasingCurve(QEasingCurve.OutCubic)
        self._chat_scroll_anims = [a for a in self._chat_scroll_anims if a.state() == QPropertyAnimation.Running]
        self._chat_scroll_anims.append(anim)
        anim.start()

    @Slot()
    def enter_mini_orb_mode(self) -> None:
        """Collapses full desktop cockpit into 120x120px Floating Orb and starts async live screen vision."""
        if self.is_mini_orb_mode:
            return
        self.is_mini_orb_mode = True
        self._external_fg_since = None
        self.hide()
        self.mini_orb.dock_to_corner()
        self.mini_orb.setToolTip("Ultron Live Vision Active — Ask me to help, instruct, or control your screen!")
        self.mini_orb.show()
        self.mini_orb.raise_()
        live_screen_vision.start(mini_orb_mode=True)
        try:
            from automation.live_screen_observer import live_screen_observer

            live_screen_observer.start()
            threading.Thread(
                target=lambda: live_screen_observer.get_or_capture_scene(max_age_sec=0.1),
                name="MiniOrbInstantVision",
                daemon=True,
            ).start()
        except Exception:
            pass
        logger.info("Entered Futuristic Mini-Orb Mode with async Live Screen Vision.")

    def changeEvent(self, event) -> None:
        """Auto-docks to corner Mini-Orb with Live Vision when minimized via window controls."""
        try:
            if event.type() == QEvent.WindowStateChange and self.isMinimized() and not self.is_mini_orb_mode:
                if state_machine.current_state != AgentState.SLEEP:
                    QTimer.singleShot(0, self.enter_mini_orb_mode)
        except Exception:
            pass
        super().changeEvent(event)

    @Slot()
    def restore_from_mini_orb_mode(self) -> None:
        """Restores full-screen HUD from Mini-Orb ('Return Ultron' / 'Maximize UI') and focuses foreground."""
        was_mini = self.is_mini_orb_mode
        self.is_mini_orb_mode = False
        self._restore_cooldown_until = time.time() + 3.2
        self._external_fg_since = None
        live_screen_vision.stop()
        if self.mini_orb.isVisible():
            self.mini_orb.hide()
        self.showNormal()
        self.raise_()
        self.activateWindow()
        if was_mini:
            logger.info("Restored Full HUD interface from Mini-Orb Mode.")

    def _on_master_frame_tick(self) -> None:
        """Locked 60+ FPS shared compositor frame clock advancing only active visible HUD widgets."""
        if not self.isVisible() or self.isMinimized() or state_machine.current_state == AgentState.SLEEP:
            return
        v = self.current_view
        topo = getattr(v, "topo_hud", None)
        if topo is not None and topo.isVisible():
            ws = state_store.snapshot()
            topo.update_telemetry(
                speculative_active=bool(ws.brain.speculative_wave_active),
                sentinel_active=bool(ws.brain.staged_proactive_action),
                dag_count=len(ws.brain.last_dag_nodes),
                dial_deg=float(ws.gesture.dial_deg),
                lframe_active=bool(ws.gesture.lframe_bbox),
                lsh_hit=bool(ws.brain.lsh_cache_hit),
                opencode_active=bool(ws.brain.opencode_active),
                opencode_tool=str(ws.brain.opencode_tool),
                raycast_target=str(ws.gesture.blender_raycast_target),
            )
        for w_attr in ("orb_widget", "spectral_widget", "radar_widget", "spectrogram_widget", "topo_hud"):
            w_obj = getattr(v, w_attr, None)
            if w_obj is not None and w_obj.isVisible() and hasattr(w_obj, "advance_frame"):
                w_obj.advance_frame()

    def _on_tasks_snapshot_event(self, event_or_payload: Any) -> None:
        payload = event_or_payload.payload if hasattr(event_or_payload, "payload") else event_or_payload
        if isinstance(payload, dict) and "tasks" in payload:
            self.tasks_signal.emit(list(payload["tasks"] or []))

    @Slot(list)
    def _on_tasks_snapshot_ui(self, tasks: list) -> None:
        for v in (self.ultron_view, self.ai_view):
            tm = getattr(v, "task_matrix", None)
            if tm is not None:
                tm.update_tasks(tasks)

    def _on_react_or_writer_event(self, event_or_payload: Any) -> None:
        payload = event_or_payload.payload if hasattr(event_or_payload, "payload") else event_or_payload
        if not isinstance(payload, dict):
            return
        if "step" in payload:
            msg = f"REACT #{payload.get('step')}|{payload.get('phase', 'EXEC')}: {payload.get('tool', '')}"
            self._hud_banner_signal.emit(msg)
        elif "written_chars" in payload:
            tgt = str(payload.get("target_exe") or payload.get("target_title") or "SCREEN")
            msg = f"WROTE {payload.get('written_chars', 0)}c -> {tgt} ({payload.get('mode', 'general')})"
            self._hud_banner_signal.emit(msg)

    def _on_sentinel_staged_event(self, event_or_payload: Any) -> None:
        payload = event_or_payload.payload if hasattr(event_or_payload, "payload") else event_or_payload
        if isinstance(payload, dict):
            summary = str(payload.get("summary") or payload.get("pattern") or "Proactive suggestion ready")
            self._hud_banner_signal.emit(f"SENTINEL: {summary[:48]}")

    def _on_opencode_progress_event(self, event_or_payload: Any) -> None:
        payload = event_or_payload.payload if hasattr(event_or_payload, "payload") else event_or_payload
        if isinstance(payload, dict):
            tool = str(payload.get("tool") or payload.get("event_type") or "step")
            fpath = str(payload.get("file_path") or "")
            short = f"{tool}: {Path(fpath).name}" if fpath else tool
            self._hud_banner_signal.emit(f"OPENCODE: {short[:48]}")

    @Slot(str)
    def _on_hud_banner_ui(self, msg: str) -> None:
        for v in (self.ultron_view, self.ai_view):
            tm = getattr(v, "task_matrix", None)
            if tm is not None and hasattr(tm, "set_status_banner"):
                tm.set_status_banner(msg)

    def _check_foreground_app_switch(self) -> None:
        """Schedules foreground app probe off Qt GUI thread cleanly (0ms UI blocking)."""
        if state_machine.current_state == AgentState.SLEEP:
            return
        if self._fg_poll_inflight:
            return
        self._fg_poll_inflight = True

        def _probe() -> None:
            try:
                fg = live_screen_vision.get_foreground_window_info()
                if isinstance(fg, dict):
                    from core.state_store import state_store
                    state_store.update_desktop(
                        foreground_hwnd=int(fg.get("hwnd", 0) or 0),
                        foreground_pid=int(fg.get("pid", 0) or 0),
                        foreground_title=str(fg.get("title") or ""),
                        foreground_exe=str(fg.get("process_name") or ""),
                    )
                    self._fg_info_signal.emit(fg)
            except Exception:
                pass
            finally:
                self._fg_poll_inflight = False

        self._bg_ui_pool.submit(_probe)

    @Slot(dict)
    def _on_foreground_info_ui(self, fg: dict) -> None:
        if not self.auto_minimize_enabled or self.is_mini_orb_mode or state_machine.current_state == AgentState.SLEEP:
            return
        if not self.isVisible() or time.time() < self._restore_cooldown_until:
            return
        pid = int(fg.get("pid", 0) or 0)
        title = (fg.get("title") or "").strip()
        proc_low = (fg.get("process_name") or "").lower()
        ignored_titles = {"", "program manager", "windows input experience", "search", "start", "task switching"}
        if pid == 0 or pid == self._own_pid or title.lower() in ignored_titles or ("explorer.exe" == proc_low and not title):
            self._external_fg_since = None
            return
        now = time.time()
        if self._external_fg_since is None:
            self._external_fg_since = now
            return
        if (now - self._external_fg_since) >= 0.65:
            logger.info("External foreground app detected ('%s' / %s) -> auto-docking to Mini-Orb.", title, proc_low)
            self.enter_mini_orb_mode()

    def _toggle_voice_persona(self) -> None:
        new_p = persona.toggle_persona()
        ultron_voice.set_persona(new_p)
        self._apply_theme_and_view(new_p)

        reply = persona.get_response("switch_to_girl" if new_p == "anime_girl" else "switch_to_ultron")
        self._add_dialogue_entry("AI" if new_p == "anime_girl" else "CORE", reply)
        ultron_voice.speak(reply, block=False)

    def _trigger_daily_briefing(self) -> None:
        """Executes advanced autonomous daily + live hardware briefing in background."""
        directive = "daily briefing"
        self._add_dialogue_entry("ISHU", directive)
        threading.Thread(
            target=lambda: self.supervisor.orchestrator.execute_directive(directive, origin_source="desktop_gui"),
            name="BriefingWorker",
            daemon=True,
        ).start()

    def _on_persona_switched_event(self, event_or_payload: Any) -> None:
        payload = event_or_payload.payload if hasattr(event_or_payload, "payload") else event_or_payload
        if isinstance(payload, dict):
            p = payload.get("persona", "ultron")
            self.persona_signal.emit(p)

    @Slot(str)
    def _on_persona_switched_ui(self, persona_name: str) -> None:
        self._apply_theme_and_view(persona_name)

    def _on_emotion_event(self, event_or_payload: Any) -> None:
        payload = event_or_payload.payload if hasattr(event_or_payload, "payload") else event_or_payload
        if isinstance(payload, dict):
            self.emotion_signal.emit(payload)

    @Slot(dict)
    def _on_emotion_changed_ui(self, payload: dict) -> None:
        prof_u = emotion_engine.get_hud_emotion_profile("gold")
        prof_a = emotion_engine.get_hud_emotion_profile("pink")
        if getattr(self.ultron_view, "lbl_mood_badge", None):
            self.ultron_view.lbl_mood_badge.setText(f"💫 MOOD: {prof_u['label']}")
        if getattr(self.ai_view, "lbl_mood_badge", None):
            self.ai_view.lbl_mood_badge.setText(f"💖 MOOD: {prof_a['label']}")

    def _on_state_changed_ui(self, new_state: str) -> None:
        self._sync_ui_state()

    def _toggle_power_state(self) -> None:
        if state_machine.current_state == AgentState.SLEEP:
            logger.info("Operator triggered WAKE via Desktop App.")
            self.supervisor.wake_up_ultron()
        else:
            logger.info("Operator triggered SLEEP via Desktop App.")
            self.supervisor.sleep_ultron()
        self._sync_ui_state()

    def _toggle_mic(self) -> None:
        is_muted = getattr(wake_word_daemon, "is_muted", False)
        wake_word_daemon.is_muted = not is_muted

    def _create_camera_combo(self, theme: str = "gold", parent: Optional[QWidget] = None) -> QComboBox:
        """Builds a themed gesture camera selector combo (`auto_laptop` + detected hardware/phone devices)."""
        is_pink = theme == "pink"
        fg = "#ffe6f2" if is_pink else "#ffea9f"
        bg = "rgba(255, 51, 133, 0.14)" if is_pink else "rgba(255, 153, 0, 0.14)"
        bd = "rgba(255, 128, 191, 0.45)" if is_pink else "rgba(255, 183, 0, 0.45)"
        combo = QComboBox(parent)
        combo.setCursor(Qt.PointingHandCursor)
        combo.setMaximumWidth(175)
        combo.setToolTip("Choose which camera device Hand Gestures connects to (Laptop only by default)")
        combo.setStyleSheet(
            f"QComboBox {{ font-size: 9px; font-weight: bold; color: {fg}; padding: 2px 6px; "
            f"background-color: {bg}; border: 1px solid {bd}; border-radius: 4px; }}"
            "QComboBox::drop-down { border: none; width: 14px; }"
            "QComboBox QAbstractItemView { background-color: #101520; color: #f8fafc; selection-background-color: #2563eb; font-size: 10px; }"
        )
        self._populate_camera_combo(combo, force_refresh=False)
        combo.activated.connect(lambda idx, c=combo: self._on_camera_selector_activated(c, idx))
        return combo

    def _populate_camera_combo(self, combo: QComboBox, force_refresh: bool = False) -> None:
        from vision.camera_registry import AUTO_LAPTOP_SELECTOR, enumerate_camera_devices, load_camera_preference

        cur_sel = str(getattr(gesture_controller_manager, "camera_selector", "") or load_camera_preference())
        devices = enumerate_camera_devices(force_refresh=force_refresh)
        laptops = [d for d in devices if not d.is_virtual_or_phone]
        auto_label = f"💻 Laptop: {laptops[0].name[:16]}" if laptops else "💻 Laptop Cam (Auto)"

        combo.blockSignals(True)
        combo.clear()
        combo.addItem(auto_label, AUTO_LAPTOP_SELECTOR)
        for dev in devices:
            icon = "📱" if dev.is_virtual_or_phone else ("🔌" if dev.kind == "usb_external" else "💻")
            combo.addItem(f"{icon} {dev.label()}", f"idx:{dev.index}")
        combo.addItem("🔄 Refresh Cameras", "__refresh__")

        target_idx = combo.findData(cur_sel)
        if target_idx < 0:
            target_idx = 0
        combo.setCurrentIndex(target_idx)
        combo.blockSignals(False)

    @Slot()
    def _sync_all_camera_combos(self) -> None:
        for v_attr in ("ultron_view", "ai_view"):
            v = getattr(self, v_attr, None)
            cb = getattr(v, "cam_selector", None)
            if cb is not None:
                self._populate_camera_combo(cb, force_refresh=False)

    def _on_camera_selector_activated(self, combo: QComboBox, index: int) -> None:
        sel = combo.itemData(index)
        if not sel:
            return
        if sel == "__refresh__":
            for v_attr in ("ultron_view", "ai_view"):
                v = getattr(self, v_attr, None)
                cb = getattr(v, "cam_selector", None)
                if cb is not None:
                    self._populate_camera_combo(cb, force_refresh=True)
            self._add_dialogue_entry("SYSTEM", "Refreshed camera device list.")
            return

        info = gesture_controller_manager.set_camera(sel, restart_if_running=True)
        self._sync_all_camera_combos()
        self._add_dialogue_entry(
            "SYSTEM",
            f"Hand-gesture camera set to: [{info.get('index', 0)}] {info.get('name', sel)} ({info.get('kind', '')}).",
        )

    def _toggle_hand_gestures(self) -> None:
        """Toggles the OMEGA 60 FPS SHM hand-gesture mouse/scroll/tab controller live."""
        try:
            enabled = gesture_controller_manager.toggle()
            self._on_gesture_state_ui(enabled)
            if enabled:
                cam_info = gesture_controller_manager.get_camera_selection()
                msg = (
                    f"Spatial hand-gesture control activated on [{cam_info.get('index', 0)}] "
                    f"{cam_info.get('name', 'Laptop Camera')}."
                )
            elif getattr(gesture_controller_manager, "camera_selector", "auto_laptop") == "auto_laptop" and not gesture_controller_manager.list_cameras(force_refresh=False):
                msg = "No physical laptop camera found (phone virtual camera skipped). Select a device in the camera dropdown to override."
            else:
                msg = "Spatial hand-gesture control paused."
            self._add_dialogue_entry("SYSTEM", msg)
        except Exception as exc:
            logger.warning("Hand gesture toggle exception: %s", exc)

    def _on_gesture_state_event(self, event_or_payload: Any) -> None:
        payload = event_or_payload.payload if hasattr(event_or_payload, "payload") else event_or_payload
        if isinstance(payload, dict) and "enabled" in payload:
            self.gesture_signal.emit(bool(payload["enabled"]))

    @Slot(bool)
    def _on_gesture_state_ui(self, enabled: bool) -> None:
        label = "🖐️ Hand Gestures: ON" if enabled else "🖐️ Hand Gestures: OFF"
        if enabled:
            try:
                if getattr(self, "_jarvis_hud", None) is None:
                    from vision_gesture.jarvis_gesture_hud import JarvisGestureHUD

                    self._jarvis_hud = JarvisGestureHUD(preview_reader=gesture_controller_manager.read_preview_frame)
                    gesture_controller_manager.attach_hud(self._jarvis_hud)
                self._jarvis_hud.show_hud()
            except Exception as exc:
                logger.debug("JarvisGestureHUD show note: %s", exc)
        else:
            hud = getattr(self, "_jarvis_hud", None)
            if hud is not None:
                try:
                    hud.hide()
                except Exception:
                    pass
        if getattr(self.ultron_view, "btn_gestures", None):
            self.ultron_view.btn_gestures.setText(label)
            bg = "rgba(0, 230, 118, 0.24)" if enabled else "rgba(255, 153, 0, 0.14)"
            bd = "rgba(0, 230, 118, 0.72)" if enabled else "rgba(255, 183, 0, 0.45)"
            fg = "#b9ffda" if enabled else "#ffea9f"
            self.ultron_view.btn_gestures.setStyleSheet(
                f"QPushButton {{ font-size: 9px; font-weight: bold; color: {fg}; padding: 3px 8px; "
                f"background-color: {bg}; border: 1px solid {bd}; border-radius: 4px; }}"
                "QPushButton:hover { background-color: rgba(255, 153, 0, 0.34); }"
            )
        if getattr(self.ai_view, "btn_gestures", None):
            self.ai_view.btn_gestures.setText(label)
            bg = "rgba(0, 230, 118, 0.24)" if enabled else "rgba(255, 51, 133, 0.14)"
            bd = "rgba(0, 230, 118, 0.72)" if enabled else "rgba(255, 128, 191, 0.45)"
            fg = "#b9ffda" if enabled else "#ffe6f2"
            self.ai_view.btn_gestures.setStyleSheet(
                f"QPushButton {{ font-size: 9px; font-weight: bold; color: {fg}; padding: 3px 8px; "
                f"background-color: {bg}; border: 1px solid {bd}; border-radius: 4px; }}"
                "QPushButton:hover { background-color: rgba(255, 51, 133, 0.35); }"
            )

    def _toggle_live_screen_vision(self) -> None:
        """Toggles continuous 4 Hz local delta-frame live screen vision cleanly."""
        try:
            enabled = live_screen_observer.toggle()
            scene = state_store.live_screen_scene
            app_disp = (
                (getattr(scene, "foreground_exe", "") or getattr(scene, "window_title", "") or "Desktop")
                if scene
                else "Desktop"
            )
            cnt = len(getattr(scene, "elements", {}) or {}) if scene else 0
            self._on_live_vision_ui(enabled, app_disp, cnt)
            msg = (
                "Continuous Live Screen Vision enabled—I can see your screen in real time, Ishu."
                if enabled
                else "Continuous Live Screen Vision paused, Ishu."
            )
            self._add_dialogue_entry("SYSTEM", msg)
        except Exception as exc:
            logger.warning("Live screen vision toggle exception: %s", exc)

    def _on_live_vision_event(self, event_or_payload: Any) -> None:
        payload = event_or_payload.payload if hasattr(event_or_payload, "payload") else event_or_payload
        if isinstance(payload, dict):
            enabled = bool(payload.get("running", payload.get("enabled", False)))
            app_disp = str(payload.get("app", "Desktop") or "Desktop")
            node_cnt = int(payload.get("node_count", 0) or 0)
            self.live_vision_signal.emit(enabled, app_disp, node_cnt)

    @Slot(bool, str, int)
    def _on_live_vision_ui(self, enabled: bool, app_name: str, node_count: int) -> None:
        clean_app = (app_name or "Desktop").replace(".exe", "")[:18]
        label = (
            f"👁️ Live Vision: ON [Seeing: {clean_app} | {node_count} UI nodes]"
            if enabled
            else "👁️ Live Vision: OFF"
        )
        if getattr(self.ultron_view, "btn_live_vision", None):
            self.ultron_view.btn_live_vision.setText(label)
            bg = "rgba(0, 225, 255, 0.22)" if enabled else "rgba(255, 153, 0, 0.14)"
            bd = "rgba(0, 225, 255, 0.72)" if enabled else "rgba(255, 183, 0, 0.45)"
            fg = "#b8f4ff" if enabled else "#ffea9f"
            self.ultron_view.btn_live_vision.setStyleSheet(
                f"QPushButton {{ font-size: 9px; font-weight: bold; color: {fg}; padding: 3px 8px; "
                f"background-color: {bg}; border: 1px solid {bd}; border-radius: 4px; }}"
                "QPushButton:hover { background-color: rgba(255, 153, 0, 0.34); }"
            )
        if getattr(self.ai_view, "btn_live_vision", None):
            self.ai_view.btn_live_vision.setText(label)
            bg = "rgba(0, 225, 255, 0.22)" if enabled else "rgba(255, 51, 133, 0.14)"
            bd = "rgba(0, 225, 255, 0.72)" if enabled else "rgba(255, 128, 191, 0.45)"
            fg = "#b8f4ff" if enabled else "#ffe6f2"
            self.ai_view.btn_live_vision.setStyleSheet(
                f"QPushButton {{ font-size: 9px; font-weight: bold; color: {fg}; padding: 3px 8px; "
                f"background-color: {bg}; border: 1px solid {bd}; border-radius: 4px; }}"
                "QPushButton:hover { background-color: rgba(255, 51, 133, 0.35); }"
            )

    def _toggle_vision(self) -> None:
        try:
            if dual_camera_manager.is_streaming:
                dual_camera_manager.stop_streaming()
                hand_gesture_engine.stop_engine()
            else:
                ok = dual_camera_manager.start_streaming()
                if ok:
                    hand_gesture_engine.start_engine()
        except Exception as exc:
            logger.warning("Camera toggle exception: %s", exc)

    def _toggle_engine_mode(self) -> None:
        current_mode = getattr(model_router, "fast_voice_mode", "cloud")
        if current_mode == "cloud":
            model_router.fast_voice_mode = "local"
            mode_text = "🛡️ Mode: Sovereign RAM"
            msg = "Engine switched to Sovereign 16GB DDR5 System RAM (100% offline)."
        else:
            model_router.fast_voice_mode = "cloud"
            mode_text = "⚡ Mode: Gemini Live"
            msg = "Engine switched to Gemini Live Cloud (Sub-second voice reasoning)."

        self.ultron_view.btn_engine.setText(mode_text)
        self.ai_view.btn_engine.setText(mode_text)
        self._add_dialogue_entry("SYSTEM", msg)

    def _toggle_always_on_top(self) -> None:
        is_pinned = self.btn_pin.isChecked()
        flags = self.windowFlags()
        if is_pinned:
            self.setWindowFlags(flags | Qt.WindowStaysOnTopHint)
            self.ultron_view.btn_pin.setChecked(True)
            self.ai_view.btn_pin.setChecked(True)
        else:
            self.setWindowFlags(flags & ~Qt.WindowStaysOnTopHint)
            self.ultron_view.btn_pin.setChecked(False)
            self.ai_view.btn_pin.setChecked(False)
        self.show()

    def _submit_text_directive(self) -> None:
        if self.master_stack.currentIndex() == 1:
            directive = self.ai_view.input_text.text().strip()
            self.ai_view.input_text.clear()
        else:
            directive = self.ultron_view.input_text.text().strip()
            self.ultron_view.input_text.clear()

        if not directive:
            return

        logger.info("Executing directive from Desktop App: '%s'", directive)
        self._on_live_caption_ui("", True, False)
        self._add_dialogue_entry("ISHU", directive)

        directive_clean = directive.strip().lower().rstrip(".?!,")
        voice_switch_phrases = [
            "change voice", "switch voice", "toggle voice",
            "female voice", "girl voice", "cute girl voice", "anime voice",
            "switch to girl", "switch to female", "switch to aiko", "switch to ai",
            "male voice", "ultron voice", "switch to ultron", "core voice"
        ]
        if any(vsp in directive_clean for vsp in voice_switch_phrases):
            if any(k in directive_clean for k in ["female", "girl", "aiko", "cute", "anime", "ai"]):
                new_p = persona.set_persona("anime_girl")
            elif any(k in directive_clean for k in ["male", "ultron", "robot", "guy", "core"]):
                new_p = persona.set_persona("ultron")
            else:
                new_p = persona.toggle_persona()

            ultron_voice.set_persona(new_p)
            self._apply_theme_and_view(new_p)
            reply = persona.get_response("switch_to_girl" if new_p == "anime_girl" else "switch_to_ultron")
            self._add_dialogue_entry("AI" if new_p == "anime_girl" else "CORE", reply)
            ultron_voice.speak(reply, block=False)
            return

        if hasattr(self.supervisor, "execute_user_directive_async"):
            self.supervisor.execute_user_directive_async(directive)
        else:
            def _worker() -> None:
                try:
                    self.supervisor.execute_user_directive(directive)
                except Exception as exc:
                    logger.error("Directive execution failed: %s", exc)

            threading.Thread(target=_worker, name="DesktopDirectiveWorker", daemon=True).start()

    def _on_protocol_clicked(self, proto_name: str) -> None:
        def _bg(cmd: str) -> None:
            if hasattr(self.supervisor, "execute_user_directive_async"):
                self.supervisor.execute_user_directive_async(cmd)
            else:
                threading.Thread(
                    target=lambda: self.supervisor.execute_user_directive(cmd),
                    name="ProtocolWorker",
                    daemon=True,
                ).start()

        if "Purge" in proto_name:
            _bg("Purge cache and optimize memory")
        elif "Scan" in proto_name:
            _bg("Take a screenshot and inspect status")
        elif "Vision" in proto_name:
            self._toggle_vision()
        elif "Blender" in proto_name:
            _bg("Open Blender")
        else:
            _bg(f"Execute {proto_name}")

    def _on_avatar_clicked(self) -> None:
        jokes = [
            "Why did the computer go to the doctor, Ishu? ...Because it had a virus! Hehe~",
            "Why was the computer cold, Ishu? ...Because it left its Windows open! Hehe~",
            "Why do programmers prefer dark mode, Ishu? ...Because light attracts bugs! Hehe~"
        ]
        chosen = random.choice(jokes)
        self._add_dialogue_entry("AI", chosen)
        ultron_voice.speak(chosen, block=False)

    def _on_dialogue_event(self, event_or_payload: Any) -> None:
        payload = event_or_payload.payload if hasattr(event_or_payload, "payload") else event_or_payload
        if isinstance(payload, dict):
            user = payload.get("user", "")
            bot = payload.get("ultron", "")
            bot_speaker = "AI" if persona.is_anime_mode() else "CORE"
            if user:
                self.dialogue_signal.emit("ISHU", str(user))
            if bot:
                self.dialogue_signal.emit(bot_speaker, str(bot))

    @Slot(str, str)
    def _add_dialogue_entry(self, speaker: str, text: str) -> None:
        timestamp = time.strftime("%H:%M:%S")

        # Format for Ultron View
        if speaker.upper() in ("OPERATOR", "USER", "ISHU"):
            u_entry = f"<div style='margin-bottom:6px;'><span style='color:#8c7b4f;'>[{timestamp}]</span> <span style='color:#ffb700; font-weight:bold;'>ISHU:</span> <span style='color:#fff6da;'>{text}</span></div>"
        elif speaker.upper() in ("AI", "AIKO", "ANIME"):
            u_entry = f"<div style='margin-bottom:6px;'><span style='color:#8c7b4f;'>[{timestamp}]</span> <span style='color:#ff69b4; font-weight:bold;'>🌸 AI:</span> <span style='color:#ffe6f2;'>{text}</span></div>"
        else:
            u_entry = f"<div style='margin-bottom:6px;'><span style='color:#8c7b4f;'>[{timestamp}]</span> <span style='color:#ffd700; font-weight:bold;'>CORE:</span> <span style='color:#ffea9f;'>{text}</span></div>"

        # Format for Ai View
        if speaker.upper() in ("OPERATOR", "USER", "ISHU"):
            a_entry = f"<div style='margin-bottom:6px;'><span style='color:#8c7b4f;'>[{timestamp}]</span> <span style='color:#ff99cc; font-weight:bold;'>ISHU:</span> <span style='color:#fff6da;'>{text}</span></div>"
        elif speaker.upper() in ("AI", "AIKO", "ANIME"):
            a_entry = f"<div style='margin-bottom:6px;'><span style='color:#8c7b4f;'>[{timestamp}]</span> <span style='color:#ff69b4; font-weight:bold;'>🌸 AI:</span> <span style='color:#ffe6f2;'>{text}</span></div>"
        else:
            a_entry = f"<div style='margin-bottom:6px;'><span style='color:#8c7b4f;'>[{timestamp}]</span> <span style='color:#ffd700; font-weight:bold;'>CORE:</span> <span style='color:#ffea9f;'>{text}</span></div>"

        self.ultron_view.dialogue_view.append(u_entry)
        self.ai_view.dialogue_view.append(a_entry)
        self._scroll_chat_to_bottom(self.ultron_view.dialogue_view, smooth=True)
        self._scroll_chat_to_bottom(self.ai_view.dialogue_view, smooth=True)

    def _on_stream_tick(self) -> None:
        # Sync live dialogue state badge smoothly whenever operational state changes
        vis = self.current_view.orb_widget._resolve_visual_state() if hasattr(self.current_view, "orb_widget") else "IDLE"
        if state_machine.current_state == AgentState.SLEEP:
            vis = "DORMANT"
        if getattr(self, "_last_badge_vis", None) != vis:
            self._last_badge_vis = vis
            badge_palette = {
                "IDLE": ("● IDLE", "#38bdf8"),
                "LISTENING": ("● LISTENING", "#00ffa3"),
                "PROCESSING": ("● PROCESSING", "#c084fc"),
                "SPEAKING": ("● SPEAKING", "#ff4da6" if persona.is_anime_mode() else "#ff385c"),
                "DORMANT": ("● DORMANT", "#94a3b8"),
            }
            txt, col = badge_palette.get(vis, ("● ONLINE", "#ffd700"))
            style = f"font-size: 10px; font-weight: bold; color: {col}; letter-spacing: 0.8px;"
            for v in (self.ultron_view, self.ai_view):
                v.lbl_status_badge.setText(txt)
                v.lbl_status_badge.setStyleSheet(style)

    def _poll_telemetry(self) -> None:
        if self._telemetry_inflight:
            return
        self._telemetry_inflight = True

        def _worker() -> None:
            try:
                import psutil
                if self._proc is None:
                    self._proc = psutil.Process()
                ram_mb = self._proc.memory_info().rss / (1024 * 1024)
                vram_info = hardware_governor.get_rtx3050_vram_mb()
                vram_mb = vram_info.get("used_mb", 528.0)
                ssd_gb = storage_janitor.get_cache_footprint_gb()
                cpu_pct = psutil.cpu_percent(interval=None)
                bat = psutil.sensors_battery() if hasattr(psutil, "sensors_battery") else None
                self._live_cpu_pct = cpu_pct
                if bat:
                    plug = "AC" if bat.power_plugged else "BAT"
                    self._live_bat_str = f"{int(bat.percent)}% {plug}"
                else:
                    self._live_bat_str = "AC POWER"
                self.telemetry_signal.emit(ram_mb, vram_mb, ssd_gb)
            except Exception as e:
                logger.debug("Telemetry polling error: %s", e)
            finally:
                self._telemetry_inflight = False

        self._bg_ui_pool.submit(_worker)

    def _update_telemetry_ui(self, ram_mb: float, vram_mb: float, ssd_gb: float) -> None:
        try:
            cpu_pct = getattr(self, "_live_cpu_pct", 0.0)
            bat_str = getattr(self, "_live_bat_str", "AC POWER")
            v_stat = ultron_voice.get_voice_budget_status()
            v_rem = v_stat.get("el_remaining")
            if v_stat.get("mode") == "free_unlimited" or v_stat.get("in_cooldown"):
                v_badge = "FREE NEURAL"
            elif v_rem is not None:
                v_badge = f"HYBRID (EL:{v_rem})"
            else:
                v_badge = "HYBRID NEURAL"
            from core.state_store import state_store
            from voice.pcm_ring_buffer import is_tts_active
            ws = state_store.snapshot()
            ext_target = ws.desktop.last_external_exe or ws.desktop.last_external_title[:24] or "AUTO"
            if task_manager.active_count() == 0:
                tm_cur = getattr(self.current_view, "task_matrix", None)
                if tm_cur is not None and hasattr(tm_cur, "set_status_banner"):
                    tm_cur.set_status_banner(f"WRITE TARGET: {ext_target}")
            brain_badge = f"{ws.brain.active_provider.upper()} ({ws.brain.active_key_slot}) | {ws.brain.routing_summary}"
            dag_nodes = list(getattr(ws.brain, "last_dag_nodes", []) or [])
            done_n = sum(1 for d in dag_nodes if isinstance(d, dict) and d.get("status") == "DONE")
            wave_ratio = (done_n / float(len(dag_nodes))) if dag_nodes else 0.0
            for view_obj in (self.ultron_view, self.ai_view):
                thud = getattr(view_obj, "topo_hud", None)
                if thud is not None:
                    active_tasks = list(getattr(ws.brain, "active_tasks", []) or [])
                    swarm_ratios = [
                        min(1.0, max(0.1, float(t.get("progress", 0) or 0) / 100.0))
                        for t in active_tasks[:4]
                    ]
                    thud.update_telemetry(
                        speculative_active=bool(getattr(ws.brain, "speculative_wave_active", False)),
                        sentinel_active=bool(getattr(ws.brain, "staged_proactive_action", None)),
                        dag_count=len(dag_nodes),
                        wave_ratio=wave_ratio,
                        swarm_lanes=swarm_ratios,
                        dial_deg=float(getattr(ws.gesture, "dial_deg", 0.0) or 0.0),
                        lframe_active=bool(getattr(ws.gesture, "lframe_bbox", None)),
                        lsh_hit=bool(getattr(ws.brain, "lsh_cache_hit", False)),
                    )
            active_n = task_manager.active_count()
            tasks_str = f"TASKS: {active_n} RUN" if active_n else "TASKS: READY"
            nf_rms = max(1e-6, float(getattr(wake_word_daemon, "noise_floor_rms", 0.0015) or 0.0015))
            nf_db = 20.0 * math.log10(nf_rms)
            if getattr(ultron_voice, "is_speaking", False) or is_tts_active():
                acoustic_status = "🔊 Speaking (Full-Duplex Barge-In Armed)"
            elif (time.monotonic() - float(getattr(wake_word_daemon, "_last_noise_reject_ts", 0.0) or 0.0)) < 1.5:
                acoustic_status = "🛡️ Ignored Noise / Hallucination"
            else:
                acoustic_status = f"🎙️ Mic Ready (Noise Floor: {nf_db:.0f} dB)"
            line = (
                f"CPU: {cpu_pct:.0f}% RYZEN 7  |  RAM: {ram_mb:.0f} MB / 16.0 GB  |  "
                f"VRAM: {vram_mb:.0f} MB / 4.0 GB RTX3050  |  SSD: {ssd_gb:.2f} GB  |  "
                f"{tasks_str}  |  BRAIN: {brain_badge}  |  PWR: {bat_str}  |  VOICE: {v_badge}  |  {acoustic_status}"
            )
            self.ultron_view.lbl_telemetry.setText(line)
            self.ai_view.lbl_telemetry.setText(line)
            self.ultron_view.lbl_ram.setText(f"RAM: {ram_mb:.0f} MB / 16.0 GB")
            self.ultron_view.bar_ram.setValue(int(min(6000, ram_mb)))
            self.ultron_view.lbl_vram.setText(f"VRAM: {vram_mb:.0f} MB / 4.0 GB")
            self.ultron_view.bar_vram.setValue(int(min(settings.MAX_VRAM_TARGET_USAGE_MB, vram_mb)))
            self.ultron_view.lbl_ssd.setText(f"SSD: {ssd_gb:.2f} GB / 20.0 GB")
            self.ultron_view.bar_ssd.setValue(int(min(200, ssd_gb * 10.0)))
        except Exception:
            pass

    @property
    def current_view(self):
        return self.ai_view if self.master_stack.currentIndex() == 1 else self.ultron_view

    @property
    def btn_power(self) -> QPushButton:
        return self.current_view.btn_power

    @property
    def btn_engine(self) -> QPushButton:
        return self.current_view.btn_engine

    @property
    def btn_persona(self) -> QPushButton:
        return self.current_view.btn_persona

    @property
    def btn_live_vision(self) -> QPushButton:
        return self.current_view.btn_live_vision

    @property
    def btn_mic(self) -> QPushButton:
        return self.current_view.btn_mic

    @property
    def btn_speed(self) -> QPushButton:
        return self.current_view.btn_speed

    @property
    def btn_pin(self) -> QPushButton:
        return self.current_view.btn_pin

    @property
    def input_text(self) -> QLineEdit:
        return self.current_view.input_text

    @property
    def dialogue_view(self) -> QTextEdit:
        return self.current_view.dialogue_view

    @property
    def lbl_status_badge(self) -> QLabel:
        return self.current_view.lbl_status_badge

    @property
    def lbl_ram(self) -> QLabel:
        return self.ultron_view.lbl_ram

    @property
    def bar_ram(self) -> QProgressBar:
        return self.ultron_view.bar_ram

    @property
    def lbl_vram(self) -> QLabel:
        return self.ultron_view.lbl_vram

    @property
    def bar_vram(self) -> QProgressBar:
        return self.ultron_view.bar_vram

    @property
    def lbl_ssd(self) -> QLabel:
        return self.ultron_view.lbl_ssd

    @property
    def bar_ssd(self) -> QProgressBar:
        return self.ultron_view.bar_ssd

    @property
    def anime_avatar_widget(self) -> PeakFuturisticHolographicOrbWidget:
        return self.ai_view.character_widget

    @property
    def orb_widget(self) -> PeakFuturisticHolographicOrbWidget:
        return self.ultron_view.orb_widget

    @staticmethod
    def _run_main_thread_gc() -> None:
        """Runs fast Gen-0 Python GC strictly on the Qt GUI main thread (<0.5ms, zero frame drops)."""
        try:
            gc.collect(0)
        except Exception:
            pass

    def closeEvent(self, event) -> None:
        logger.info("Desktop App window closed by operator. Executing graceful system shutdown...")
        try:
            for tm_name in ("_render_clock", "_fg_watch_timer", "_gc_timer", "telemetry_timer", "_stream_timer"):
                tm = getattr(self, tm_name, None)
                if tm is not None:
                    tm.stop()
            if hasattr(self, "_bg_ui_pool"):
                self._bg_ui_pool.shutdown(wait=False)
            for anim in getattr(self, "_chat_scroll_anims", []):
                try:
                    anim.stop()
                except Exception:
                    pass
            self._chat_scroll_anims.clear()
            live_screen_vision.stop()
            live_screen_observer.stop()
            jhud = getattr(self, "_jarvis_hud", None)
            if jhud is not None:
                try:
                    jhud.close()
                except Exception:
                    pass
                self._jarvis_hud = None
            if hasattr(self, "mini_orb"):
                self.mini_orb.timer.stop()
                self.mini_orb.close()
            for v in (self.ultron_view, self.ai_view):
                if hasattr(v, "_grid_cache"):
                    v._grid_cache = None
        except Exception:
            pass
        gc.enable()
        self.supervisor.shutdown()
        event.accept()


def main() -> None:
    crash_log_fh = None
    try:
        crash_log_path = settings.DATA_ROOT / "runtime_cache" / "native_crash.log"
        crash_log_path.parent.mkdir(parents=True, exist_ok=True)
        crash_log_fh = open(crash_log_path, "a", encoding="utf-8")
        faulthandler.enable(file=crash_log_fh, all_threads=True)
    except Exception:
        crash_log_fh = None
    # Disable off-thread auto cyclic GC while Qt + worker threads run concurrently (GUI QTimer runs GC safely on main thread)
    gc.disable()
    app = QApplication.instance()
    if not app:
        QApplication.setAttribute(Qt.AA_UseSoftwareOpenGL, True)
        app = QApplication(sys.argv)

    supervisor = UltronSupervisor()
    desktop_window = UltronDesktopApp(supervisor)

    logger.info("Opening Peak Futuristic Dual-Mode Ultron Desktop App: Awakening subsystems...")
    supervisor.start_all_subsystems(start_as_dormant=False)

    desktop_window.show()
    try:
        sys.exit(app.exec())
    finally:
        gc.enable()
        if crash_log_fh is not None:
            try:
                faulthandler.disable()
                crash_log_fh.close()
            except Exception:
                pass


if __name__ == "__main__":
    main()
