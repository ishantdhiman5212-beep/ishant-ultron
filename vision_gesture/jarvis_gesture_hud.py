"""
Project Ultron OMEGA-SPEC v5.0 - Non-Activating JARVIS Gesture HUD & Context Bar
Features:
- Focus-Safe `WS_EX_NOACTIVATE | WS_EX_TOPMOST` overlay (never steals focus from Blender/Edge/Office)
- `last_external_hwnd` tracker & restorer (`AttachThreadInput` + `SetForegroundWindow` before OS input)
- Dual Modes: Launcher Mode (Blender/Edge/Word/Notepad) & Context Bar Mode (Blender/Edge/Office)
- Zero-VRAM Software-Scaled 320x180 SHM Camera PiP Preview + Live Gesture Pill
- Hull-Gated Magnetic Snap (`35px` radius active only when cursor speed `< 280 px/s`)
- `ThreadPoolExecutor(max_workers=2)` with per-thread `ole32.CoInitializeEx(None, 0)`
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
from PySide6.QtCore import QRect, Qt, QTimer, Signal, Slot
from PySide6.QtGui import QImage, QPixmap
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

logger = logging.getLogger("Ultron.JarvisGestureHUD")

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


class JarvisGestureHUD(QWidget):
    """Floating WS_EX_NOACTIVATE spatial HUD showing live camera PiP, gesture state, and context actions."""

    status_note_signal = Signal(str)

    LAUNCHER_APPS: List[Tuple[str, str, str]] = [
        ("Blender 3D", "blender", "blender.exe"),
        ("Edge Browser", "msedge", "msedge.exe"),
        ("Word", "winword", "winword.exe"),
        ("Notepad", "notepad", "notepad.exe"),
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

    def __init__(
        self,
        preview_reader: Optional[Callable[[], Tuple[int, Optional[np.ndarray]]]] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._preview_reader = preview_reader
        self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="JarvisHUDWorker")
        self._action_buttons: List[QPushButton] = []
        self._current_deck_mode: str = "launcher"
        self._manual_launcher_pinned: bool = False
        self._last_preview_seq: int = 0

        self.last_external_hwnd: int = 0
        self.last_external_exe: str = ""
        self.last_external_title: str = ""

        self.setWindowTitle("ULTRON Spatial HUD")
        self.setWindowFlags(
            Qt.WindowType.Tool
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setFixedWidth(360)

        self._build_ui()
        self.status_note_signal.connect(self._on_status_note)

        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(45)  # ~22 Hz lightweight HUD & PiP refresh (0 MB VRAM)
        self._poll_timer.timeout.connect(self._on_poll_tick)

        self._rebuild_deck_buttons("launcher")

    def _build_ui(self) -> None:
        self.setStyleSheet(
            "JarvisGestureHUD { background-color: rgba(12, 16, 24, 232); "
            "border: 1px solid rgba(0, 230, 180, 140); border-radius: 10px; }"
            "QLabel { color: #e6f7ff; font-family: 'Segoe UI'; }"
            "QPushButton { background-color: rgba(24, 34, 52, 220); color: #d8f8ff; "
            "border: 1px solid rgba(0, 210, 175, 110); border-radius: 6px; padding: 6px 8px; "
            "font-size: 11px; font-weight: 600; }"
            "QPushButton:hover { background-color: rgba(0, 180, 150, 120); border-color: #66ffe3; }"
        )
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 8, 10, 10)
        root.setSpacing(6)

        # Header row
        hdr = QHBoxLayout()
        hdr.setSpacing(6)
        self.lbl_title = QLabel("JARVIS SPATIAL HUD")
        self.lbl_title.setStyleSheet("font-size: 11px; font-weight: 700; color: #5efce8; letter-spacing: 0.8px;")
        self.lbl_gesture = QLabel("IDLE | 0 FPS")
        self.lbl_gesture.setStyleSheet(
            "font-size: 10px; font-weight: 700; color: #ffea8a; "
            "background: rgba(255,195,40,35); border: 1px solid rgba(255,195,40,95); "
            "border-radius: 4px; padding: 2px 6px;"
        )
        self.btn_mode = QPushButton("Mode: Auto")
        self.btn_mode.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_mode.setFixedHeight(22)
        self.btn_mode.clicked.connect(self.toggle_mode)
        hdr.addWidget(self.lbl_title)
        hdr.addStretch(1)
        hdr.addWidget(self.lbl_gesture)
        hdr.addWidget(self.btn_mode)
        root.addLayout(hdr)

        # Active external target + Camera selector row (focus-safe QMenu)
        tgt_row = QHBoxLayout()
        tgt_row.setSpacing(6)
        self.lbl_target = QLabel("Target: Desktop (Focus-Safe)")
        self.lbl_target.setStyleSheet("font-size: 10px; color: #9fc4d8;")
        self.btn_camera = QPushButton("📷 Cam: Laptop ▾")
        self.btn_camera.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_camera.setFixedHeight(22)
        self.btn_camera.setToolTip("Choose which camera device Hand Gestures should use")
        self.btn_camera.clicked.connect(self._open_camera_menu)
        tgt_row.addWidget(self.lbl_target, stretch=1)
        tgt_row.addWidget(self.btn_camera)
        root.addLayout(tgt_row)
        self._refresh_camera_button_label()

        # 320x180 Camera PiP Feed (Zero-VRAM QImage software scaling)
        self.lbl_preview = QLabel("Waiting for Camera SHM...")
        self.lbl_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_preview.setFixedSize(338, 152)
        self.lbl_preview.setStyleSheet(
            "background-color: #070a10; border: 1px solid rgba(94, 252, 232, 70); border-radius: 6px; color: #5d7b8c; font-size: 11px;"
        )
        root.addWidget(self.lbl_preview)

        # Dynamic Action Deck Container
        self._deck_frame = QFrame(self)
        self._deck_layout = QVBoxLayout(self._deck_frame)
        self._deck_layout.setContentsMargins(0, 2, 0, 0)
        self._deck_layout.setSpacing(5)
        root.addWidget(self._deck_frame)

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
        if not self._poll_timer.isActive():
            self._poll_timer.start()

    def hideEvent(self, event: Any) -> None:
        if self._poll_timer.isActive():
            self._poll_timer.stop()
        super().hideEvent(event)

    def _position_top_right(self) -> None:
        sw, _sh = win32_input.get_screen_size()
        self.move(max(16, sw - self.width() - 24), 48)

    def show_hud(self) -> None:
        self.show()
        self.ensure_noactivate_exstyle()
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
        if hwnd and pid != os.getpid() and hwnd != self_hwnd:
            self.last_external_hwnd = hwnd
            self.last_external_exe = exe
            self.last_external_title = title

        target_mode = self._classify_deck_mode(self.last_external_exe, self.last_external_title)
        if not self._manual_launcher_pinned and target_mode != self._current_deck_mode:
            self._rebuild_deck_buttons(target_mode)
        tgt_name = self.last_external_exe or self.last_external_title or "Desktop"
        self.lbl_target.setText(f"Target: {tgt_name[:38]} (HWND={self.last_external_hwnd})")

    @staticmethod
    def _classify_deck_mode(exe: str, title: str) -> str:
        low = f"{exe} {title}".lower()
        if "blender" in low:
            return "blender"
        if any(k in low for k in ("msedge", "edge", "chrome", "firefox", "winword", "word", "excel", "powerpnt", "notepad", "code")):
            return "edge_office"
        return "launcher"

    def toggle_mode(self) -> None:
        """Toggles between Launcher Mode and Context Bar Mode."""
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
        """
        Hull-Gated Magnetic Snap: snaps smoothly to nearest HUD card center only when cursor
        is within `35px` of card hull AND velocity `< 280 px/s`; returns raw coords above speed threshold.
        """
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

            # Focus-safe external actuation: always restore last_external_hwnd BEFORE input
            if target_hwnd:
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
        """SERAPHIM-APEX v30.0: Projects active Bimanual L-Frame or Air-Lasso crop bbox onto HUD."""
        self._spatial_bbox = bbox
        self._spatial_mode = mode
        if bbox and len(bbox) == 4:
            w = max(0, int(bbox[2]) - int(bbox[0]))
            h = max(0, int(bbox[3]) - int(bbox[1]))
            self.status_note_signal.emit(f"{mode or 'BOX'} ({w}x{h}) @ ({bbox[0]},{bbox[1]})")

    def _refresh_camera_button_label(self) -> None:
        try:
            from vision_gesture.gesture_controller import gesture_controller_manager

            info = gesture_controller_manager.get_camera_selection()
            name = str(info.get("name") or "Laptop")
            short = name if len(name) <= 18 else (name[:16] + "..")
            prefix = "📱" if info.get("is_virtual_or_phone") else "💻"
            self.btn_camera.setText(f"{prefix} {short} ▾")
        except Exception:
            self.btn_camera.setText("📷 Cam: Laptop ▾")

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
            "QMenu { background-color: #0e1624; color: #e6f7ff; border: 1px solid #5efce8; font-size: 11px; }"
            "QMenu::item { padding: 5px 14px; }"
            "QMenu::item:selected { background-color: rgba(0, 210, 175, 110); }"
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
        self.lbl_gesture.setText(f"{gs.active_gesture} | {int(round(gs.fps))} FPS")
        if getattr(gs, "blender_raycast_target", ""):
            self.lbl_target.setText(f"3D Lock: {gs.blender_raycast_target[:36]}")
        if gs.camera_name and hasattr(self, "btn_camera"):
            short = gs.camera_name if len(gs.camera_name) <= 18 else (gs.camera_name[:16] + "..")
            self.btn_camera.setText(f"📷 {short} ▾")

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
                        Qt.AspectRatioMode.KeepAspectRatio,
                        Qt.TransformationMode.FastTransformation,
                    )
                    self.lbl_preview.setPixmap(pix)
                    del rgb, frame
            except Exception:
                pass

    def closeEvent(self, event: Any) -> None:
        if self._poll_timer.isActive():
            self._poll_timer.stop()
        try:
            self._executor.shutdown(wait=False)
        except Exception:
            pass
        super().closeEvent(event)
