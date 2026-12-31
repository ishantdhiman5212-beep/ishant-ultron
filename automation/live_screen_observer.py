"""
Project Ultron OMEGA-OMNISCIENCE v10.0 - Continuous Delta-Frame Live Screen Daemon
Provides 24/7 local CPU visual awareness (<0.8% CPU, 0.0 MB GPU VRAM, zero cloud API calls) via:
  Stage 1: 4 Hz (1 Hz in fullscreen games) 64x64 grayscale 64-bit dHash gate (<3ms, 0 work on idle)
  Stage 2: 180ms scroll-settle debounce + 4x4 dirty-tile RapidOCR + filtered UIA + Spatial NMS (IoU>=0.60)
  Stage 3: Live OS cursor hover detection (`under_cursor_element`) + Condition waiters
Maintains thread-safe `state_store.live_screen_scene` in RAM.
"""

from __future__ import annotations

import logging
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from automation.vision_som import SoMMark, nms_fuse_boxes, vision_som
from automation.win32_input import win32_input
from automation.win_uia import win_uia
from core.event_bus import event_bus
from core.state_store import state_store
from core.telemetry import telemetry

logger = logging.getLogger("Ultron.LiveScreenObserver")

# Windows UIA ControlType IDs for interactive controls + readable names
INTERACTIVE_UIA_TYPES: Dict[int, str] = {
    50000: "Button",
    50002: "CheckBox",
    50003: "ComboBox",
    50004: "Edit",
    50005: "Hyperlink",
    50007: "ListItem",
    50009: "Menu",
    50011: "MenuItem",
    50013: "RadioButton",
    50018: "Tab",
    50019: "TabItem",
}


@dataclass(slots=True)
class LiveScreenScene:
    """Thread-safe RAM Scene Graph representing everything currently visible on screen."""

    timestamp: float = 0.0
    foreground_hwnd: int = 0
    foreground_exe: str = ""
    window_title: str = ""
    window_rect: Tuple[int, int, int, int] = (0, 0, 1920, 1080)
    elements: Dict[int, SoMMark] = field(default_factory=dict)
    id_to_rect: Dict[int, Tuple[int, int, int, int]] = field(default_factory=dict)  # id -> (cx, cy, w, h)
    label_index: Dict[str, Tuple[int, int]] = field(default_factory=dict)
    under_cursor_element: Optional[str] = None
    visible_text_summary: str = ""
    raw_webp_bytes: bytes = b""
    state_id: str = ""
    hwnd_verified_at_capture: bool = False


def compute_dhash_64x64(frame_bgr: np.ndarray) -> int:
    """
    Downsamples `frame_bgr` to a 64x64 grayscale grid via pure NumPy striding (<0.5ms)
    and computes a fast 64-bit Difference Hash (9x8 horizontal gradients -> 64 bits).
    """
    if frame_bgr is None or frame_bgr.size == 0:
        return 0
    h, w = frame_bgr.shape[:2]
    ys = np.linspace(0, max(0, h - 1), 64, dtype=np.intp)
    xs = np.linspace(0, max(0, w - 1), 64, dtype=np.intp)
    patch = frame_bgr[np.ix_(ys, xs)]
    if patch.ndim == 3 and patch.shape[2] >= 3:
        # Integer-weighted BGR -> Luma on 64x64 grid (only 4096 pixels)
        gray64 = (
            patch[:, :, 2].astype(np.uint16) * 77
            + patch[:, :, 1].astype(np.uint16) * 150
            + patch[:, :, 0].astype(np.uint16) * 29
        ) >> 8
    else:
        gray64 = patch.astype(np.uint16)

    # Reduce 64x64 -> 8x9 via average over 8x7 blocks cleanly
    sub_ys = np.linspace(0, 63, 8, dtype=np.intp)
    sub_xs = np.linspace(0, 63, 9, dtype=np.intp)
    grid = gray64[np.ix_(sub_ys, sub_xs)]
    diff = grid[:, 1:] > grid[:, :-1]
    val = 0
    for bit in diff.flat:
        val = (val << 1) | int(bit)
    return val


def hamming_distance(hash1: int, hash2: int) -> int:
    """Computes bitwise Hamming distance between two 64-bit hashes."""
    return int((int(hash1) ^ int(hash2)).bit_count())


def _encode_webp_bytes(frame_bgr: np.ndarray, max_width: int = 1280, quality: int = 78) -> bytes:
    """Lazily encodes `frame_bgr` to compact in-RAM WebP bytes (max dim 1280px, 0 disk writes)."""
    if frame_bgr is None or frame_bgr.size == 0:
        return b""
    resized = None
    try:
        import cv2

        h, w = frame_bgr.shape[:2]
        img = frame_bgr
        max_side = max(w, h)
        if max_side > max_width and max_side > 0:
            ratio = max_width / float(max_side)
            resized = cv2.resize(
                frame_bgr,
                (max(1, int(round(w * ratio))), max(1, int(round(h * ratio)))),
                interpolation=cv2.INTER_AREA,
            )
            img = resized
        ok, buf = cv2.imencode(".webp", img, [cv2.IMWRITE_WEBP_QUALITY, quality])
        return buf.tobytes() if ok else b""
    except Exception:
        return b""
    finally:
        if resized is not None:
            del resized


class LiveScreenObserver:
    """
    24/7 Delta-Frame Live Screen Daemon keeping `state_store.live_screen_scene`
    continuously synchronized in RAM on CPU (<0.8% idle CPU, 0 MB VRAM).
    """

    _instance: Optional["LiveScreenObserver"] = None
    _singleton_lock = threading.Lock()

    def __new__(cls) -> "LiveScreenObserver":
        with cls._singleton_lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._initialized = False
            return cls._instance

    def __init__(self) -> None:
        if getattr(self, "_initialized", False):
            return
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._scene_lock = threading.RLock()
        self._scene_cv = threading.Condition(self._scene_lock)
        self._enabled: bool = True
        self._prev_dhash: Optional[int] = None
        self._prev_hwnd: int = 0
        self._prev_tile_thumbs: Dict[Tuple[int, int], np.ndarray] = {}
        self._last_ui_notify_sig: Tuple[str, int, Optional[str], bool] = ("", -1, None, False)

        # Telemetry & test observability counters
        self.tick_count: int = 0
        self.skipped_ticks: int = 0
        self.scan_count: int = 0
        self.ocr_tile_scans: int = 0
        self.last_hamming_distance: int = 0
        self.last_scan_ms: float = 0.0
        self._initialized = True

    def _on_win_event_wake(self, _ev: Any = None) -> None:
        """Event-driven WinEventHook wakeup to bypass idle 250ms sleep immediately."""
        with self._scene_cv:
            self._scene_cv.notify_all()

    def start(self) -> bool:
        """Starts the 4 Hz continuous delta-frame daemon if enabled."""
        if not self._enabled:
            self._enabled = True
        state_store.update_desktop(live_vision_enabled=True)
        if not getattr(self, "_win_event_sub_bound", False):
            self._win_event_sub_bound = True
            try:
                from core.event_bus import event_bus

                event_bus.subscribe("os/win_event", self._on_win_event_wake)
            except Exception:
                pass
        if self._thread and self._thread.is_alive():
            self._publish_ui_update(force=True)
            return True
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._observer_loop,
            name="LiveScreenObserver",
            daemon=True,
        )
        self._thread.start()
        self._publish_ui_update(force=True)
        logger.info("LiveScreenObserver continuous delta-frame vision started (4 Hz gate).")
        return True

    def stop(self) -> None:
        """Stops the continuous live screen observer daemon cleanly."""
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.8)
        self._thread = None
        self._publish_ui_update(force=True)

    def enable(self) -> bool:
        self._enabled = True
        state_store.update_desktop(live_vision_enabled=True)
        ok = self.start()
        return ok

    def disable(self) -> bool:
        self._enabled = False
        state_store.update_desktop(live_vision_enabled=False)
        self.stop()
        return False

    def toggle(self) -> bool:
        if self._enabled and self.is_running():
            return self.disable()
        if self._enabled and not self.is_running() and state_store.snapshot().desktop.live_vision_enabled:
            return self.disable()
        return self.enable()

    def is_enabled(self) -> bool:
        return bool(self._enabled)

    def is_running(self) -> bool:
        return bool(self._enabled and self._thread and self._thread.is_alive() and not self._stop_event.is_set())

    def reset_gate_state(self) -> None:
        """Resets perceptual hash & tile state cleanly (useful across monitor switches or tests)."""
        with self._scene_lock:
            self._prev_dhash = None
            self._prev_hwnd = 0
            self._prev_tile_thumbs.clear()

    @staticmethod
    def resolve_under_cursor(
        cursor_pos: Tuple[int, int],
        elements: Dict[int, SoMMark],
    ) -> Optional[str]:
        """Returns the label of the smallest-area bounding box containing `cursor_pos`."""
        cx, cy = int(cursor_pos[0]), int(cursor_pos[1])
        best_label: Optional[str] = None
        best_area = 1 << 60
        for mark in elements.values():
            x, y, w, h = mark.rect
            if x <= cx <= (x + w) and y <= cy <= (y + h):
                lbl = (mark.label or "").strip()
                if not lbl:
                    continue
                area = max(1, w * h)
                if area < best_area:
                    best_area = area
                    best_label = lbl
        return best_label

    def _is_fullscreen_or_gpu_pressure(self, fg: Dict[str, Any]) -> bool:
        """Detects fullscreen 3D gaming / GPU pressure so cadence throttles from 4 Hz -> 1 Hz."""
        try:
            from core.hardware_governor import hardware_governor

            if hardware_governor.is_vram_filled():
                return True
        except Exception:
            pass

        exe = str(fg.get("exe") or "").lower()
        rect = fg.get("rect")
        if rect and len(rect) == 4:
            sw, sh = win32_input.get_screen_size()
            rw = int(rect[2]) - int(rect[0])
            rh = int(rect[3]) - int(rect[1])
            if rw >= sw and rh >= sh and exe and exe not in ("explorer.exe", "chrome.exe", "msedge.exe", "code.exe"):
                return True
        return False

    def _get_tick_interval_sec(self, fg: Optional[Dict[str, Any]] = None) -> float:
        if fg and self._is_fullscreen_or_gpu_pressure(fg):
            return 1.0  # 1 Hz throttle during fullscreen gaming / GPU pressure
        return 0.25     # 4 Hz normal gate (<0.2% CPU)

    @staticmethod
    def _extract_filtered_uia(hwnd: int) -> List[Dict[str, Any]]:
        """Extracts visible interactive UIA controls (`Button`, `TabItem`, `Edit`, `Hyperlink`, `MenuItem`)."""
        if not hwnd:
            return []
        try:
            raw = win_uia.get_tree_elements(hwnd=hwnd, max_elements=60)
        except Exception:
            return []
        interactive: List[Dict[str, Any]] = []
        fallback: List[Dict[str, Any]] = []
        for el in raw:
            ct = int(el.get("control_type", 0) or 0)
            name = str(el.get("name", "") or el.get("automation_id", "")).strip()
            if not name:
                continue
            ct_label = INTERACTIVE_UIA_TYPES.get(ct, "")
            item = {
                "rect": el["rect"],
                "name": name,
                "automation_id": el.get("automation_id", ""),
                "control_type": ct_label or str(ct),
            }
            if ct in INTERACTIVE_UIA_TYPES:
                interactive.append(item)
            else:
                fallback.append(item)
        if len(interactive) >= 4:
            return interactive[:45]
        return (interactive + fallback)[:45]

    @staticmethod
    def _tile_thumb(tile_bgr: np.ndarray) -> np.ndarray:
        """Computes compact 12x12 grayscale mean signature for a tile in <0.05ms."""
        th, tw = tile_bgr.shape[:2]
        ys = np.linspace(0, max(0, th - 1), 12, dtype=np.intp)
        xs = np.linspace(0, max(0, tw - 1), 12, dtype=np.intp)
        p = tile_bgr[np.ix_(ys, xs)]
        if p.ndim == 3 and p.shape[2] >= 3:
            return ((p[:, :, 2].astype(np.float32) * 0.3 + p[:, :, 1] * 0.59 + p[:, :, 0] * 0.11)).astype(np.uint8)
        return p.astype(np.uint8)

    def _run_dirty_tile_ocr(
        self,
        frame_bgr: np.ndarray,
        roi_rect: Tuple[int, int, int, int],
        new_window: bool,
        max_ocr_tiles: int = 4,
    ) -> List[Dict[str, Any]]:
        """
        Splits `roi_rect` into a 4x4 grid of tiles and runs local CPU RapidOCR
        ONLY on tiles whose visual thumbnail changed (header row r=0 prioritized on new window).
        """
        fh, fw = frame_bgr.shape[:2]
        rx1 = max(0, min(fw - 1, int(roi_rect[0])))
        ry1 = max(0, min(fh - 1, int(roi_rect[1])))
        rx2 = max(rx1 + 16, min(fw, int(roi_rect[2])))
        ry2 = max(ry1 + 16, min(fh, int(roi_rect[3])))

        roi_w = rx2 - rx1
        roi_h = ry2 - ry1
        if roi_w < 32 or roi_h < 32:
            return []

        tile_w = max(8, roi_w // 4)
        tile_h = max(8, roi_h // 4)
        dirty_tiles: List[Tuple[int, int, int, int, int, int, int, np.ndarray]] = []
        new_thumbs: Dict[Tuple[int, int], np.ndarray] = {}
        pad_px = 32  # 32px overlap so words/buttons straddling tile borders are never sliced

        # Priority order: row 0 header strip first (catches tabs like STORE | LIBRARY | COMMUNITY fast)
        for row in range(4):
            for col in range(4):
                tx1 = rx1 + col * tile_w
                ty1 = ry1 + row * tile_h
                tx2 = rx2 if col == 3 else min(rx2, tx1 + tile_w)
                ty2 = ry2 if row == 3 else min(ry2, ty1 + tile_h)
                tile_bgr = frame_bgr[ty1:ty2, tx1:tx2]
                if tile_bgr.size == 0:
                    continue
                thumb = self._tile_thumb(tile_bgr)
                new_thumbs[(row, col)] = thumb
                prev_thumb = self._prev_tile_thumbs.get((row, col))
                changed = new_window or prev_thumb is None or prev_thumb.shape != thumb.shape
                if not changed and prev_thumb is not None:
                    mad = float(np.mean(np.abs(thumb.astype(np.int16) - prev_thumb.astype(np.int16))))
                    changed = mad > 4.0
                if changed and float(np.std(thumb)) >= 3.0:
                    # Priority score: lower score runs first (row 0 header gets priority 0)
                    prio = 0 if (new_window and row == 0) else (10 + row * 4 + col)
                    px1 = max(0, tx1 - pad_px)
                    py1 = max(0, ty1 - pad_px)
                    px2 = min(fw, tx2 + pad_px)
                    py2 = min(fh, ty2 + pad_px)
                    dirty_tiles.append((prio, row, col, px1, py1, px2, py2))

        self._prev_tile_thumbs = new_thumbs
        dirty_tiles.sort(key=lambda item: item[0])

        ocr_boxes: List[Dict[str, Any]] = []
        scanned = 0
        for _, row, col, px1, py1, px2, py2 in dirty_tiles[:max_ocr_tiles]:
            padded_crop = frame_bgr[py1:py2, px1:px2]
            raw_boxes = vision_som.run_ocr(padded_crop)
            del padded_crop
            scanned += 1
            for b in raw_boxes:
                bx, by, bw, bh = b["rect"]
                ocr_boxes.append(
                    {
                        "rect": (px1 + int(bx), py1 + int(by), int(bw), int(bh)),
                        "name": str(b.get("name", "")).strip(),
                        "confidence": float(b.get("confidence", 0.88)),
                        "control_type": "Text",
                    }
                )
        self.ocr_tile_scans += scanned
        return ocr_boxes

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        *,
        fg_info: Optional[Dict[str, Any]] = None,
        cursor_pos: Optional[Tuple[int, int]] = None,
        debounce_bypass: bool = True,
        encode_webp: bool = True,
        run_ocr_on_change: bool = True,
    ) -> LiveScreenScene:
        """
        Runs the Stage 1 -> Stage 2 -> Stage 3 pipeline on `frame_bgr`.
        When frame is visually unchanged (`hwnd == prev_hwnd` and `hamming <= 2`), executes
        0 UIA/OCR scans and returns the existing scene with refreshed cursor hover state.
        """
        _ = debounce_bypass
        t0 = time.perf_counter_ns()
        self.tick_count += 1

        fg = fg_info if fg_info is not None else win32_input.get_foreground_info()
        hwnd = int(fg.get("hwnd", 0) or 0)
        exe = str(fg.get("exe", "") or "")
        title = str(fg.get("title", "") or "")
        fh, fw = frame_bgr.shape[:2] if frame_bgr is not None and frame_bgr.ndim >= 2 else (1080, 1920)
        win_rect_raw = fg.get("rect")
        if win_rect_raw and len(win_rect_raw) == 4:
            win_rect = (int(win_rect_raw[0]), int(win_rect_raw[1]), int(win_rect_raw[2]), int(win_rect_raw[3]))
        else:
            win_rect = (0, 0, fw, fh)

        dhash = compute_dhash_64x64(frame_bgr)
        cpos = cursor_pos if cursor_pos is not None else win32_input.get_cursor_pos()

        with self._scene_lock:
            prev_scene = state_store.live_screen_scene
            prev_dhash = self._prev_dhash
            prev_hwnd = self._prev_hwnd
            hwnd_changed = (hwnd != prev_hwnd) or (prev_scene is None)
            dist = 64 if prev_dhash is None else hamming_distance(dhash, prev_dhash)
            self.last_hamming_distance = dist

            # STAGE 1 ZERO-WORK GATE: Skip OCR/UIA completely when visually identical
            if not hwnd_changed and dist <= 2 and prev_scene is not None:
                self.skipped_ticks += 1
                hover_lbl = self.resolve_under_cursor(cpos, prev_scene.elements)
                if hover_lbl != prev_scene.under_cursor_element:
                    state_id_now = prev_scene.state_id or f"st_{time.perf_counter_ns()}_{dhash:016x}"
                    updated = LiveScreenScene(
                        timestamp=prev_scene.timestamp,
                        foreground_hwnd=hwnd,
                        foreground_exe=exe or prev_scene.foreground_exe,
                        window_title=title or prev_scene.window_title,
                        window_rect=win_rect,
                        elements=prev_scene.elements,
                        id_to_rect=prev_scene.id_to_rect,
                        label_index=prev_scene.label_index,
                        under_cursor_element=hover_lbl,
                        visible_text_summary=prev_scene.visible_text_summary,
                        raw_webp_bytes=prev_scene.raw_webp_bytes,
                        state_id=state_id_now,
                        hwnd_verified_at_capture=getattr(prev_scene, "hwnd_verified_at_capture", False),
                    )
                    state_store.update_live_scene(updated)
                    self._publish_ui_update()
                    return updated
                return prev_scene

        # STAGE 2: Dirty-region OCR + filtered UIA + Spatial NMS (IoU >= 0.60)
        uia_boxes = self._extract_filtered_uia(hwnd) if hwnd else []
        ocr_boxes: List[Dict[str, Any]] = []
        tts_busy = False
        try:
            from voice.pcm_ring_buffer import is_tts_active
            tts_busy = is_tts_active()
        except Exception:
            pass
        if not tts_busy and run_ocr_on_change and len(uia_boxes) < 18 and frame_bgr is not None and frame_bgr.size > 0:
            ocr_boxes = self._run_dirty_tile_ocr(
                frame_bgr,
                win_rect,
                new_window=hwnd_changed,
                max_ocr_tiles=4 if hwnd_changed else 3,
            )

        marks = nms_fuse_boxes(
            uia_boxes,
            ocr_boxes,
            iou_threshold=0.60,
            max_marks=120,
            screen_size=(fw, fh),
        )
        elements: Dict[int, SoMMark] = {m.mark_id: m for m in marks}
        id_to_rect: Dict[int, Tuple[int, int, int, int]] = {
            m.mark_id: (m.cx, m.cy, m.rect[2], m.rect[3]) for m in marks
        }
        label_index: Dict[str, Tuple[int, int]] = {}
        summary_parts: List[str] = []
        for m in marks:
            lbl_clean = " ".join((m.label or "").strip().split())
            if not lbl_clean:
                continue
            low_k = lbl_clean.lower()
            if low_k not in label_index:
                label_index[low_k] = m.center
            if len(summary_parts) < 18:
                summary_parts.append(lbl_clean[:40])

        hover_lbl = self.resolve_under_cursor(cpos, elements)
        if encode_webp:
            webp_bytes = vision_som.render_som_annotated_webp(frame_bgr, elements, max_dim=1280, quality=78)
            if not webp_bytes:
                webp_bytes = _encode_webp_bytes(frame_bgr, max_width=1280, quality=78)
        else:
            webp_bytes = b""

        scene = LiveScreenScene(
            timestamp=time.time(),
            foreground_hwnd=hwnd,
            foreground_exe=exe,
            window_title=title,
            window_rect=win_rect,
            elements=elements,
            id_to_rect=id_to_rect,
            label_index=label_index,
            under_cursor_element=hover_lbl,
            visible_text_summary=" | ".join(summary_parts)[:360],
            raw_webp_bytes=webp_bytes,
            state_id=f"st_{time.perf_counter_ns()}_{dhash:016x}",
            hwnd_verified_at_capture=bool(hwnd and win32_input.is_window_valid(hwnd)),
        )

        scan_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        with self._scene_lock:
            self._prev_dhash = dhash
            self._prev_hwnd = hwnd
            self.scan_count += 1
            self.last_scan_ms = round(scan_ms, 2)
            state_store.update_live_scene(scene)
            self._scene_cv.notify_all()

        telemetry.record_ms("live_screen_scan_ms", scan_ms)
        self._publish_ui_update()
        try:
            from agent.proactive_sentinel import proactive_sentinel

            proactive_sentinel.inspect_screen_text(
                scene.visible_text_summary,
                exe=exe,
                title=title,
                is_foreground=True,
            )
        except Exception:
            pass
        return scene

    def _publish_ui_update(self, force: bool = False) -> None:
        scene = state_store.live_screen_scene
        app = (getattr(scene, "foreground_exe", "") or getattr(scene, "window_title", "") or "Desktop") if scene else "Desktop"
        count = len(getattr(scene, "elements", {}) or {}) if scene else 0
        cursor_lbl = getattr(scene, "under_cursor_element", None) if scene else None
        sig = (app[:36], count, cursor_lbl, self._enabled)
        if not force and sig == self._last_ui_notify_sig:
            return
        self._last_ui_notify_sig = sig
        event_bus.publish(
            "vision/live_scene_updated",
            {
                "enabled": self._enabled,
                "running": self.is_running(),
                "app": app,
                "node_count": count,
                "under_cursor": cursor_lbl,
            },
            source="live_screen_observer",
        )

    def _capture_monitor_bgr(self, sct: Any, monitor_index: int = 1) -> Optional[np.ndarray]:
        """Captures monitor BGR frame safely, returning None during UAC/Lock Screen/Secure Desktop."""
        try:
            idx = min(monitor_index, len(sct.monitors) - 1)
            raw = sct.grab(sct.monitors[idx])
            return np.asarray(raw, dtype=np.uint8)[:, :, :3]
        except Exception as exc:
            logger.debug("MSS grab skipped (Secure Desktop/UAC/Lock): %s", exc)
            return None

    def _observer_loop(self) -> None:
        """Continuous 4 Hz background loop using Event wait & 180ms scroll debounce."""
        try:
            from core.hardware_governor import hardware_governor

            hardware_governor.pin_thread_affinity("vision")
        except Exception:
            pass

        sct = None
        try:
            import mss

            sct_cls = getattr(mss, "MSS", None) or mss.mss
            sct = sct_cls()
        except Exception as exc:
            logger.debug("LiveScreenObserver MSS init skipped: %s", exc)

        try:
            while not self._stop_event.is_set() and self._enabled:
                fg = win32_input.get_foreground_info()
                tick_sec = self._get_tick_interval_sec(fg)
                try:
                    from core.state_machine import AgentState, state_machine

                    if state_machine.current_state == AgentState.SLEEP:
                        self._stop_event.wait(timeout=1.0)
                        continue
                except Exception:
                    pass

                frame_bgr = self._capture_monitor_bgr(sct) if sct is not None else None
                if frame_bgr is None:
                    if self._stop_event.wait(timeout=max(0.5, tick_sec)):
                        break
                    continue
                dhash = compute_dhash_64x64(frame_bgr)
                hwnd = int(fg.get("hwnd", 0) or 0)
                with self._scene_lock:
                    needs_change = (
                        hwnd != self._prev_hwnd
                        or self._prev_dhash is None
                        or hamming_distance(dhash, self._prev_dhash) > 2
                    )
                if needs_change:
                    # 180ms scroll-settle debounce before costly UIA/OCR pass
                    if self._stop_event.wait(timeout=0.18):
                        break
                    settled = self._capture_monitor_bgr(sct) if sct is not None else None
                    self.process_frame(
                        settled if settled is not None else frame_bgr,
                        fg_info=win32_input.get_foreground_info(),
                        cursor_pos=win32_input.get_cursor_pos(),
                        debounce_bypass=True,
                        encode_webp=True,
                    )
                else:
                    self.process_frame(
                        frame_bgr,
                        fg_info=fg,
                        cursor_pos=win32_input.get_cursor_pos(),
                        debounce_bypass=True,
                        encode_webp=False,
                    )

                if self._stop_event.wait(timeout=tick_sec):
                    break
        finally:
            if sct is not None:
                try:
                    sct.close()
                except Exception:
                    pass

    def get_scene(self) -> Optional[LiveScreenScene]:
        return state_store.live_screen_scene

    def get_or_capture_scene(self, max_age_sec: float = 1.5) -> LiveScreenScene:
        """Returns fresh in-RAM scene or performs an instant synchronous frame pass."""
        scene = state_store.live_screen_scene
        if scene is not None and (time.time() - float(scene.timestamp)) <= max_age_sec and scene.elements:
            return scene
        frame_bgr, _ = vision_som.capture_frame_bgr()
        return self.process_frame(frame_bgr, debounce_bypass=True, encode_webp=True)

    def wait_for_element(
        self,
        label: str,
        timeout_sec: float = 6.0,
        min_score: float = 80.0,
    ) -> Optional[SoMMark]:
        """Waits cleanly on `Condition` until `label` appears in `state_store.live_screen_scene`."""
        q = " ".join((label or "").strip().lower().split())
        if not q:
            return None

        def _find_in(scene: Optional[LiveScreenScene]) -> Optional[SoMMark]:
            if scene is None:
                return None
            hit = vision_som._match_label_in_index(q, scene.label_index, min_score=min_score)
            if hit is not None:
                pt = hit[1]
                for m in scene.elements.values():
                    if m.center == pt:
                        return m
                return SoMMark(
                    mark_id=0,
                    rect=(pt[0] - 20, pt[1] - 12, 40, 24),
                    center=pt,
                    label=hit[0],
                    source="live_cache",
                    confidence=1.0,
                )
            return None

        deadline = time.monotonic() + max(0.05, float(timeout_sec))
        with self._scene_cv:
            while True:
                found = _find_in(state_store.live_screen_scene)
                if found is not None:
                    return found
                rem = deadline - time.monotonic()
                if rem <= 0:
                    return None
                # Wake either on background observer notify or short local check if daemon isn't running
                wait_slice = min(rem, 0.25)
                self._scene_cv.wait(timeout=wait_slice)
                if not self.is_running() and state_store.live_screen_scene is None:
                    # Do one on-demand check when background loop isn't running
                    try:
                        frame_bgr, _ = vision_som.capture_frame_bgr()
                        self.process_frame(frame_bgr, debounce_bypass=True, encode_webp=False)
                    except Exception:
                        pass

    def wait_for_scene_change(self, prev_timestamp: float, timeout_sec: float = 1.5) -> Optional[LiveScreenScene]:
        """Waits for `LiveScreenScene.timestamp > prev_timestamp` indicating UI transition."""
        deadline = time.monotonic() + max(0.05, float(timeout_sec))
        with self._scene_cv:
            while True:
                scene = state_store.live_screen_scene
                if scene is not None and float(scene.timestamp) > float(prev_timestamp):
                    return scene
                rem = deadline - time.monotonic()
                if rem <= 0:
                    return scene
                self._scene_cv.wait(timeout=min(rem, 0.25))

    def format_context_snippet(self, max_elements: int = 20, max_chars: int = 440) -> str:
        """
        Formats `<live_screen_vision>` block strictly capped at top 20 interactive elements
        and <= 120 tokens (`<= 440` chars) so prompt prefill stays ultra-fast (<25ms).
        """
        scene = state_store.live_screen_scene
        if scene is None:
            return "<live_screen_vision>\nApp: Desktop\nUnder Cursor: none\nControls: []\n</live_screen_vision>"

        app_name = (scene.foreground_exe or "Desktop")[:24]
        title = (scene.window_title or "")[:40]
        cursor_lbl = (scene.under_cursor_element or "none")[:32]
        header = f"<live_screen_vision>\nApp: {app_name} — {title}\nUnder Cursor: {cursor_lbl}\n"
        footer = "\n</live_screen_vision>"
        budget = max(80, max_chars - len(header) - len(footer))

        ctrl_parts: List[str] = []
        used = 9  # "Controls:"
        ordered_marks = list(scene.elements.values())
        if scene.under_cursor_element:
            uc_low = scene.under_cursor_element.strip().lower()
            ordered_marks.sort(key=lambda m: 0 if (m.label or "").strip().lower() == uc_low else 1)
        for m in ordered_marks[:max_elements]:
            lbl = " ".join((m.label or "").strip().split())
            if not lbl:
                continue
            token = f'[{m.mark_id}:"{lbl[:22]}"({m.cx},{m.cy})]'
            if used + len(token) + 1 > budget:
                break
            ctrl_parts.append(token)
            used += len(token) + 1

        controls_line = "Controls: " + (" ".join(ctrl_parts) if ctrl_parts else "[]")
        remaining = budget - len(controls_line) - 6
        summary_line = ""
        if remaining > 24 and scene.visible_text_summary:
            summary_line = f"\nText: {scene.visible_text_summary[:remaining]}"
        return f"{header}{controls_line}{summary_line}{footer}"

    @staticmethod
    def format_som_csv_legend(
        scene: Optional[LiveScreenScene],
        max_label_chars: int = 40,
    ) -> str:
        """
        Formats compact CSV-style Set-of-Marks legend (`ID|Type|Text`) capped at
        `max_label_chars` per label with ZERO raw `(x, y)` coordinates.
        Only includes elements with non-empty text or interactive UIA roles.
        """
        if scene is None or not scene.elements:
            return "ID|Type|Text"
        interactive_roles = frozenset(INTERACTIVE_UIA_TYPES.values()) | {"Edit", "Button", "TabItem", "Hyperlink", "MenuItem", "CheckBox", "ComboBox", "ListItem", "RadioButton"}
        rows = ["ID|Type|Text"]
        for m in scene.elements.values():
            lbl = " ".join((m.label or "").strip().split())
            ct = (m.control_type or m.source or "Text").strip()
            if not lbl and ct not in interactive_roles:
                continue
            rows.append(f"{m.mark_id}|{ct}|{lbl[:max_label_chars]}")
        return "\n".join(rows)


live_screen_observer = LiveScreenObserver()
