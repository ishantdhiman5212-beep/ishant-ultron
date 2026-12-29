"""
Project Ultron OMEGA-SPEC v5.0 - Sub-12ms `mss` Capture + NMS/IoU-Fused UIA + RapidOCR Set-of-Marks
Runs UIA tree extraction and CPU RapidOCR ONNX concurrently in a 4-worker thread pool,
deduplicates overlapping boxes via IoU Non-Maximum Suppression, assigns deterministic `[ID]`
badges, and emits live overlay targets to the SoM overlay HUD.
"""

from __future__ import annotations

import logging
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import mss
import numpy as np

from automation.win32_input import win32_input
from automation.win_uia import win_uia
from core.event_bus import event_bus
from core.state_store import state_store
from core.telemetry import telemetry

logger = logging.getLogger("Ultron.VisionSoM")


@dataclass(frozen=True, slots=True)
class SoMMark:
    """Single numbered Set-of-Marks `[ID]` screen target."""

    mark_id: int
    rect: Tuple[int, int, int, int]  # (x, y, w, h)
    center: Tuple[int, int]
    label: str
    source: str  # "uia", "ocr", "fused"
    confidence: float
    control_type: str = ""

    @property
    def id(self) -> int:
        return self.mark_id

    @property
    def cx(self) -> int:
        return self.center[0]

    @property
    def cy(self) -> int:
        return self.center[1]

    @property
    def bbox(self) -> Tuple[int, int, int, int]:
        return self.rect


_UIA_TYPE_NAMES: Dict[int, str] = {
    50000: "Button",
    50002: "CheckBox",
    50003: "ComboBox",
    50004: "Edit",
    50005: "Hyperlink",
    50006: "Image",
    50007: "ListItem",
    50009: "Menu",
    50011: "MenuItem",
    50013: "RadioButton",
    50018: "Tab",
    50019: "TabItem",
    50020: "Text",
}


def compute_iou(box_a: Tuple[int, int, int, int], box_b: Tuple[int, int, int, int]) -> float:
    """Computes Intersection-over-Union between two `(x, y, w, h)` bounding boxes."""
    ax1, ay1, aw, ah = box_a
    bx1, by1, bw, bh = box_b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    union = (aw * ah) + (bw * bh) - inter
    return float(inter) / float(max(1, union))


def nms_fuse_boxes(
    uia_boxes: List[Dict[str, Any]],
    ocr_boxes: List[Dict[str, Any]],
    iou_threshold: float = 0.45,
    max_marks: int = 120,
    screen_size: Optional[Tuple[int, int]] = None,
) -> List[SoMMark]:
    """
    Fuses Windows UIA elements and RapidOCR text boxes via greedy IoU NMS.
    Filters out tiny noisy boxes (`w < 8 or h < 8`) and giant root containers
    (`w > screen_w * 0.85 and h > screen_h * 0.85`). Prefers UIA metadata on overlap.
    """
    if screen_size is not None:
        sw, sh = max(1, int(screen_size[0])), max(1, int(screen_size[1]))
    else:
        sw, sh = win32_input.get_screen_size()
    max_root_w = float(sw) * 0.85
    max_root_h = float(sh) * 0.85

    candidates: List[Dict[str, Any]] = []
    for item in uia_boxes:
        x, y, w, h = item["rect"]
        if w < 8 or h < 8:
            continue
        if w > max_root_w and h > max_root_h:
            continue
        raw_ct = item.get("control_type", "")
        ct_name = _UIA_TYPE_NAMES.get(int(raw_ct), str(raw_ct)) if str(raw_ct).isdigit() else str(raw_ct or "")
        candidates.append(
            {
                "rect": (int(x), int(y), int(w), int(h)),
                "label": str(item.get("name", "") or item.get("automation_id", "")),
                "source": "uia",
                "score": 1.0,
                "control_type": ct_name,
            }
        )
    for item in ocr_boxes:
        x, y, w, h = item["rect"]
        if w < 8 or h < 8:
            continue
        if w > max_root_w and h > max_root_h:
            continue
        candidates.append(
            {
                "rect": (int(x), int(y), int(w), int(h)),
                "label": str(item.get("name", "")),
                "source": "ocr",
                "score": float(item.get("confidence", 0.85)) * 0.9,
                "control_type": str(item.get("control_type", "Text")),
            }
        )

    candidates.sort(key=lambda c: c["score"], reverse=True)
    kept: List[Dict[str, Any]] = []

    for cand in candidates:
        merged = False
        for existing in kept:
            if compute_iou(cand["rect"], existing["rect"]) >= iou_threshold:
                if not existing["label"] and cand["label"]:
                    existing["label"] = cand["label"]
                if not existing.get("control_type") and cand.get("control_type"):
                    existing["control_type"] = cand["control_type"]
                if existing["source"] != cand["source"]:
                    existing["source"] = "fused"
                merged = True
                break
        if not merged:
            kept.append(cand)
        if len(kept) >= max_marks:
            break

    marks: List[SoMMark] = []
    for idx, k in enumerate(kept, start=1):
        x, y, w, h = k["rect"]
        marks.append(
            SoMMark(
                mark_id=idx,
                rect=(x, y, w, h),
                center=(x + w // 2, y + h // 2),
                label=sanitize_control_label(k["label"]),
                source=k["source"],
                confidence=round(float(k["score"]), 3),
                control_type=str(k.get("control_type", "")),
            )
        )
    return marks


_SENSITIVE_LABEL_RE = re.compile(
    r"(?:\b(?:sk-|gh[pousr]_|xox[baprs]-|bearer\b|otp\b|password|passcode|secret|token|api[ _-]?key|verification code)\b|[\x00-\x1f\x7f])",
    re.IGNORECASE,
)
_NUMBER_WORDS: Dict[str, int] = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
for _t_val, _t_word in ((20, "twenty"), (30, "thirty"), (40, "forty")):
    _NUMBER_WORDS[_t_word] = _t_val
    for _o_val in range(1, 10):
        _o_word = next(k for k, v in _NUMBER_WORDS.items() if v == _o_val)
        _NUMBER_WORDS[f"{_t_word} {_o_word}"] = _t_val + _o_val


def sanitize_control_label(name: str, max_len: int = 96) -> str:
    """Strips control chars and rejects token/password/OTP strings from exposed UIA/OCR names."""
    raw = " ".join(str(name or "").split())
    if not raw or len(raw) > max_len or _SENSITIVE_LABEL_RE.search(raw):
        return ""
    return raw


def compute_non_obscuring_badge_positions(
    marks: List[SoMMark],
    screen_size: Optional[Tuple[int, int]] = None,
    limit: int = 48,
) -> Dict[int, Tuple[int, int]]:
    """
    Places `[1]..[N]` badges cleanly *beside* controls (OpenSky `numbers.js` layout):
    Tries Left, Right, Bottom, Top anchor points outside all sibling rectangles and spaced >=32px
    from placed badges; falls back to top-left corner when tightly packed.
    """
    sw, sh = screen_size if screen_size is not None else win32_input.get_screen_size()
    half = 14
    ordered = sorted(marks, key=lambda m: (m.rect[1], m.rect[0]))[:limit]
    rects = [(m.rect[0], m.rect[1], m.rect[0] + m.rect[2], m.rect[1] + m.rect[3]) for m in ordered]
    placed_pts: List[Tuple[int, int]] = []
    positions: Dict[int, Tuple[int, int]] = {}

    def _crowded(px: int, py: int) -> bool:
        return any(abs(ex - px) < 33 and abs(ey - py) < 32 for ex, ey in placed_pts)

    def _free(px: float, py: float) -> bool:
        ix, iy = int(round(px)), int(round(py))
        if ix < half + 2 or iy < half + 2 or ix > sw - half - 2 or iy > sh - half - 2:
            return False
        if _crowded(ix, iy):
            return False
        return not any((ix + half > rx1 and ix - half < rx2 and iy + half > ry1 and iy - half < ry2) for rx1, ry1, rx2, ry2 in rects)

    for m, (x1, y1, x2, y2) in zip(ordered, rects):
        mid_y = 0.5 * (y1 + y2)
        mid_x = 0.5 * (x1 + x2)
        cands = (
            (x1 - half - 5, mid_y),
            (x2 + half + 5, mid_y),
            (mid_x, y2 + half + 3),
            (mid_x, y1 - half - 3),
        )
        chosen = next(((int(round(px)), int(round(py))) for px, py in cands if _free(px, py)), None)
        if chosen is None:
            fb_x = max(half + 2, min(sw - half - 2, x1))
            fb_y = max(half + 2, min(sh - half - 2, y1))
            if _crowded(fb_x, fb_y):
                continue
            chosen = (fb_x, fb_y)
        placed_pts.append(chosen)
        positions[m.mark_id] = chosen
    return positions


def parse_number_command(text: str, numbers_active: bool = False) -> Optional[Dict[str, Any]]:
    """
    Zero-API parser for OpenSky-style screen number commands:
    - 'show numbers' / 'show the numbers' / 'number screen' / 'label screen' -> action='show'
    - 'hide numbers' / 'hide the numbers' / 'clear numbers' -> action='hide'
    - 'click 14' / 'click number fourteen' / 'double click 5' / 'right click 3' -> action='click', num=N
    """
    low = " ".join((text or "").strip().lower().rstrip(".!?,").split())
    if not low:
        return None
    if re.fullmatch(r"(?:show|display)\s+(?:the\s+)?(?:numbers|labels)|(?:number|label)\s+(?:the\s+)?screen", low):
        return {"action": "show"}
    if re.fullmatch(r"(?:hide|clear|close|remove)\s+(?:the\s+)?(?:numbers|labels)", low):
        return {"action": "hide"}
    m = re.fullmatch(r"(?:(double|right)\s+)?click\s+(?:number\s+|label\s+|#)?([a-z0-9 -]{1,24})", low)
    if m:
        mod = (m.group(1) or "").strip()
        raw_val = m.group(2).replace("-", " ").strip()
        num = int(raw_val) if re.fullmatch(r"[1-9]\d?", raw_val) else _NUMBER_WORDS.get(raw_val, 0)
        if 1 <= num <= 48:
            return {"action": "click", "num": num, "double": mod == "double", "button": "right" if mod == "right" else "left"}
        if numbers_active or re.match(r"^(?:number\b|\d)", low):
            return {"action": "invalid", "raw": raw_val}
    if numbers_active and re.fullmatch(r"[1-9]\d?", low):
        n = int(low)
        if 1 <= n <= 48:
            return {"action": "click", "num": n, "double": False, "button": "left"}
    return None


class VisionSoMEngine:
    """High-speed screen capture, OCR + UIA NMS fusion, and Set-of-Marks actuation."""

    OCR_IDLE_EVICT_SEC: float = 180.0
    OCR_IDLE_EVICT_GAME_SEC: float = 30.0
    NUMBERS_TTL_SEC: float = 20.0

    def __init__(self) -> None:
        self._pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="UltronSoM")
        self._ocr_engine: Any = None
        self._ocr_lock = threading.Lock()
        self._ocr_attempted = False
        self._last_ocr_use_ts: float = 0.0
        self._last_marks: Dict[int, SoMMark] = {}
        self._numbers_hwnd: int = 0
        self._numbers_expires_at: float = 0.0

    @property
    def numbers_active(self) -> bool:
        return bool(self._last_marks) and (time.monotonic() < self._numbers_expires_at)

    def evict_idle_ocr(self, idle_sec: Optional[float] = None) -> bool:
        """Evicts RapidOCR from System RAM after inactivity (180s desktop, 30s fullscreen game)."""
        if idle_sec is None:
            game_active = False
            try:
                from core.hardware_governor import hardware_governor

                game_active = hardware_governor.is_fullscreen_game_active()
            except Exception:
                pass
            timeout = self.OCR_IDLE_EVICT_GAME_SEC if game_active else self.OCR_IDLE_EVICT_SEC
        else:
            timeout = float(idle_sec)
        with self._ocr_lock:
            if self._ocr_engine is None:
                return False
            if (time.monotonic() - self._last_ocr_use_ts) >= timeout:
                import gc

                self._ocr_engine = None
                self._ocr_attempted = False
                gc.collect()
                logger.info("Evicted idle RapidOCR engine from System RAM after %.0fs inactivity.", timeout)
                return True
        return False

    @staticmethod
    def render_som_annotated_webp(
        frame_bgr: np.ndarray,
        elements: Dict[int, SoMMark] | List[SoMMark],
        max_dim: int = 1280,
        quality: int = 78,
    ) -> bytes:
        """
        Draws 1px bounding boxes and dark/yellow `[ID]` badges (`cv2.FONT_HERSHEY_SIMPLEX`, 0.45)
        onto a temporary copy of `frame_bgr`, resizes to `<= max_dim`, encodes WebP, and
        immediately `del`s temporary frame buffers for minimal RAM usage.
        """
        if frame_bgr is None or frame_bgr.size == 0:
            return b""
        annotated = None
        resized = None
        try:
            import cv2

            annotated = frame_bgr.copy()
            fh, fw = annotated.shape[:2]
            marks_iter = elements.values() if isinstance(elements, dict) else elements
            for m in marks_iter:
                x, y, w, h = m.rect
                if w < 8 or h < 8:
                    continue
                x2 = min(fw - 1, x + w)
                y2 = min(fh - 1, y + h)
                cv2.rectangle(annotated, (max(0, x), max(0, y)), (x2, y2), (0, 215, 255), 1)

                badge = f"[{m.mark_id}]"
                (tw, th), _ = cv2.getTextSize(badge, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
                bx = max(0, min(fw - tw - 6, x))
                by_top = max(0, y - th - 5) if y >= (th + 6) else min(fh - th - 5, y)
                cv2.rectangle(annotated, (bx, by_top), (bx + tw + 4, by_top + th + 4), (18, 18, 24), -1)
                cv2.putText(
                    annotated,
                    badge,
                    (bx + 2, by_top + th + 1),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (0, 255, 255),
                    1,
                    cv2.LINE_AA,
                )

            scale_src = annotated
            max_side = max(fw, fh)
            if max_side > max_dim and max_side > 0:
                ratio = max_dim / float(max_side)
                resized = cv2.resize(
                    annotated,
                    (max(1, int(round(fw * ratio))), max(1, int(round(fh * ratio)))),
                    interpolation=cv2.INTER_AREA,
                )
                scale_src = resized
            ok, buf = cv2.imencode(".webp", scale_src, [cv2.IMWRITE_WEBP_QUALITY, int(quality)])
            return buf.tobytes() if ok else b""
        except Exception as exc:
            logger.debug("SoM annotation encode note: %s", exc)
            return b""
        finally:
            if resized is not None:
                del resized
            if annotated is not None:
                del annotated

    def _get_ocr(self) -> Any:
        now = time.monotonic()
        with self._ocr_lock:
            if self._ocr_engine is not None:
                self._last_ocr_use_ts = now
                return self._ocr_engine
            if self._ocr_attempted:
                return None
            self._ocr_attempted = True
            try:
                from rapidocr_onnxruntime import RapidOCR

                self._ocr_engine = RapidOCR()
                self._last_ocr_use_ts = now
                logger.info("RapidOCR ONNX runtime initialized in System RAM (0 MB VRAM).")
                return self._ocr_engine
            except Exception as exc:
                logger.warning("RapidOCR unavailable (%s); UIA-only SoM active.", exc)
                return None

    def capture_frame_bgr(self, monitor_index: int = 1) -> Tuple[np.ndarray, float]:
        """Captures desktop frame via `mss.MSS()` in <12ms and returns `(BGR_array, elapsed_ms)`."""
        t0 = time.perf_counter_ns()
        try:
            with mss.MSS() as sct:
                idx = min(monitor_index, len(sct.monitors) - 1)
                raw = sct.grab(sct.monitors[idx])
                arr = np.asarray(raw, dtype=np.uint8)[:, :, :3].copy()
        except Exception:
            arr = np.zeros((1080, 1920, 3), dtype=np.uint8)
        elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        telemetry.record_ms("mss_capture_ms", elapsed_ms)
        return arr, elapsed_ms

    def run_ocr(self, img_bgr: np.ndarray) -> List[Dict[str, Any]]:
        """Runs CPU RapidOCR on `img_bgr` and converts quads into `(x, y, w, h)` dicts."""
        ocr = self._get_ocr()
        if ocr is None:
            return []
        try:
            result, _ = ocr(img_bgr)
            boxes: List[Dict[str, Any]] = []
            for item in result or []:
                quad, text, conf = item[0], item[1], item[2]
                xs = [int(p[0]) for p in quad]
                ys = [int(p[1]) for p in quad]
                x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
                boxes.append(
                    {
                        "rect": (x1, y1, max(1, x2 - x1), max(1, y2 - y1)),
                        "name": str(text),
                        "confidence": float(conf),
                    }
                )
            return boxes
        except Exception as exc:
            logger.debug("RapidOCR note: %s", exc)
            return []

    def ground_screen(self, monitor_index: int = 1, emit_overlay: bool = True) -> List[SoMMark]:
        """Captures screen and fuses UIA + RapidOCR boxes into numbered Set-of-Marks `[ID]`s."""
        img_bgr, _ = self.capture_frame_bgr(monitor_index=monitor_index)
        fg = win32_input.get_foreground_info()
        uia_fut = self._pool.submit(win_uia.get_tree_elements, fg.get("hwnd") or None, 60)
        ocr_fut = self._pool.submit(self.run_ocr, img_bgr)
        uia_boxes = uia_fut.result()
        ocr_boxes = ocr_fut.result()

        marks = nms_fuse_boxes(uia_boxes, ocr_boxes, iou_threshold=0.45, max_marks=60)
        self._last_marks = {m.mark_id: m for m in marks}
        state_store.update_desktop(last_som_count=len(marks))
        if emit_overlay:
            badge_pos = compute_non_obscuring_badge_positions(marks)
            event_bus.publish(
                "ui/som_marks",
                {
                    "marks": [
                        {
                            "id": m.mark_id,
                            "rect": m.rect,
                            "label": m.label,
                            "source": m.source,
                            "badge_pos": badge_pos.get(m.mark_id),
                        }
                        for m in marks
                    ]
                },
                source="vision_som",
            )
        return marks

    def show_numbers(self, monitor_index: int = 1) -> Dict[str, Any]:
        """Captures UIA + OCR targets, places non-obscuring badges `[1..48]`, and shows HUD overlay for 20s."""
        fg = win32_input.get_foreground_info()
        hwnd = int(fg.get("hwnd") or 0)
        marks = self.ground_screen(monitor_index=monitor_index, emit_overlay=False)
        if not marks:
            self.hide_numbers()
            return {"success": False, "count": 0, "message": "No interactive controls found on the active screen."}

        badge_pos = compute_non_obscuring_badge_positions(marks, limit=48)
        visible_marks = [m for m in marks if m.mark_id in badge_pos]
        self._last_marks = {m.mark_id: m for m in visible_marks}
        self._numbers_hwnd = hwnd
        self._numbers_expires_at = time.monotonic() + self.NUMBERS_TTL_SEC

        event_bus.publish(
            "ui/som_marks",
            {
                "ttl_ms": int(self.NUMBERS_TTL_SEC * 1000),
                "marks": [
                    {
                        "id": m.mark_id,
                        "rect": m.rect,
                        "label": m.label,
                        "source": m.source,
                        "badge_pos": badge_pos[m.mark_id],
                    }
                    for m in visible_marks
                ],
            },
            source="vision_som",
        )
        return {
            "success": True,
            "count": len(visible_marks),
            "hwnd": hwnd,
            "message": f"Numbered {len(visible_marks)} controls. Say 'click <number>' or 'hide numbers'.",
        }

    def hide_numbers(self) -> Dict[str, Any]:
        """Clears active numbered overlay badges immediately."""
        self._numbers_expires_at = 0.0
        self._numbers_hwnd = 0
        event_bus.publish("ui/som_marks", {"marks": [], "ttl_ms": 500}, source="vision_som")
        return {"success": True, "message": "Numbers hidden."}

    def click_numbered_control(
        self,
        num: int,
        *,
        button: str = "left",
        double: bool = False,
    ) -> Dict[str, Any]:
        """Clicks numbered badge `[num]` if active, unexpired, and still in the same foreground window."""
        if not self.numbers_active:
            self.hide_numbers()
            return {"success": False, "message": "No active number map (expired). Say 'show numbers' first."}
        mark = self._last_marks.get(int(num))
        if mark is None:
            self.hide_numbers()
            return {"success": False, "message": f"No control numbered {num}. Say 'show numbers' to refresh."}
        if self._numbers_hwnd:
            from automation.input_stability_guard import input_stability_guard

            settled = input_stability_guard.await_settled_foreground(expected_hwnd=self._numbers_hwnd, timeout_ms=140)
            if settled and settled != self._numbers_hwnd:
                self.hide_numbers()
                return {"success": False, "message": "Window changed before clicking. Numbers cleared."}
        cx, cy = mark.center
        ok = win32_input.borrow_pointer_and_click(
            cx,
            cy,
            button=button,
            double=double,
            expected_hwnd=self._numbers_hwnd or None,
        )
        self.hide_numbers()
        return {
            "success": ok,
            "target": mark.label or f"#{num}",
            "coords": (cx, cy),
            "message": f"Clicked #{num} ({mark.label or 'control'}) at ({cx}, {cy})." if ok else f"Paused click on #{num}.",
        }

    def click_mark(self, mark_id: int) -> Dict[str, Any]:
        """Clicks the center of numbered Set-of-Marks `[mark_id]` via pointer-borrowing Win32 `SendInput`."""
        mark = self._last_marks.get(mark_id)
        if mark is None:
            scene = state_store.live_screen_scene
            if scene is not None and mark_id in getattr(scene, "elements", {}):
                mark = scene.elements[mark_id]
        if mark is None:
            self.ground_screen(emit_overlay=False)
            mark = self._last_marks.get(mark_id)
        if mark is None:
            return {"success": False, "message": f"SoM mark [{mark_id}] not found"}
        cx, cy = mark.center
        ok = win32_input.borrow_pointer_and_click(cx, cy, duration_ms=90)
        return {"success": ok, "message": f"Clicked SoM [{mark_id}] '{mark.label}' at ({cx}, {cy})"}

    def highlight_target(self, target_label: str, ttl_ms: int = 5000) -> Dict[str, Any]:
        """Highlights a named UI control visually via SoM overlay without clicking it (`point to` / `highlight`)."""
        q = (target_label or "").strip()
        if not q:
            return {"success": False, "message": "Missing target name to highlight."}
        marks = self.ground_screen(emit_overlay=False)
        idx_map = {m.label.strip().lower(): m for m in marks if m.label.strip()}
        matched = self._match_label_in_index(q, {k: m.center for k, m in idx_map.items()}, min_score=74.0)
        if matched is None:
            return {"success": False, "message": f"Could not locate '{q}' visually on the active screen."}
        lbl, _pt = matched
        m = idx_map[lbl]
        badge_pos = compute_non_obscuring_badge_positions([m])
        event_bus.publish(
            "ui/som_marks",
            {
                "ttl_ms": int(ttl_ms),
                "marks": [
                    {
                        "id": 0,
                        "tag": m.label[:28] or q[:28],
                        "rect": m.rect,
                        "label": m.label,
                        "source": m.source,
                        "badge_pos": badge_pos.get(m.mark_id),
                    }
                ],
            },
            source="vision_som",
        )
        return {
            "success": True,
            "target": m.label,
            "rect": m.rect,
            "coords": m.center,
            "message": f"Highlighted '{m.label}' at {m.center}, Ishu.",
        }

    @staticmethod
    def copy_screenshot_to_clipboard(
        region: Optional[Tuple[int, int, int, int]] = None,
        frame_bgr: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Captures full primary display or `(x, y, w, h)` region directly onto Windows Clipboard (`CF_DIB`)."""
        import struct

        try:
            if frame_bgr is not None and frame_bgr.size > 0:
                img = frame_bgr[:, :, :3]
                if region and len(region) == 4 and region[2] > 0 and region[3] > 0:
                    rx, ry, rw, rh = max(0, int(region[0])), max(0, int(region[1])), int(region[2]), int(region[3])
                    img = img[ry : ry + rh, rx : rx + rw]
            else:
                sct_cls = getattr(mss, "MSS", None) or mss.mss
                with sct_cls() as sct:
                    if region and len(region) == 4 and region[2] > 0 and region[3] > 0:
                        box = {"left": int(region[0]), "top": int(region[1]), "width": int(region[2]), "height": int(region[3])}
                    else:
                        box = sct.monitors[1]
                    shot = sct.grab(box)
                    img = np.frombuffer(shot.bgra, dtype=np.uint8).reshape((shot.height, shot.width, 4))[:, :, :3]

            h, w = int(img.shape[0]), int(img.shape[1])
            if w <= 0 or h <= 0:
                return {"success": False, "error": "EMPTY_REGION", "message": "Empty screenshot region."}

            bgr = np.ascontiguousarray(np.flipud(img))
            row_bytes = ((w * 3 + 3) // 4) * 4
            if row_bytes != w * 3:
                padded = np.zeros((h, row_bytes), dtype=np.uint8)
                padded[:, : w * 3] = bgr.reshape((h, w * 3))
                pixel_bytes = padded.tobytes()
            else:
                pixel_bytes = bgr.tobytes()
            header = struct.pack("<IiiHHIIiiII", 40, w, h, 1, 24, 0, len(pixel_bytes), 0, 0, 0, 0)
            ok = win32_input.set_clipboard_dib(header + pixel_bytes)
            return {
                "success": ok,
                "width": w,
                "height": h,
                "message": f"Copied {w}x{h} screenshot to clipboard, Ishu." if ok else "Failed copying screenshot to clipboard.",
            }
        except Exception as exc:
            return {"success": False, "error": "CAPTURE_UNAVAILABLE", "message": f"Screen capture unavailable ({exc})."}

    @staticmethod
    def _match_label_in_index(
        target_label: str,
        label_index: Dict[str, Tuple[int, int]],
        min_score: float = 82.0,
    ) -> Optional[Tuple[str, Tuple[int, int]]]:
        """Sub-millisecond RapidFuzz lookup against a `label_index` dict (`WRatio >= 82`)."""
        q = " ".join((target_label or "").strip().lower().split())
        if not q or not label_index:
            return None
        if q in label_index:
            return (q, label_index[q])
        from rapidfuzz import fuzz, process

        choices = list(label_index.keys())
        hit = process.extractOne(q, choices, scorer=fuzz.WRatio, score_cutoff=min_score)
        if hit:
            matched = hit[0]
            return (matched, label_index[matched])
        # Word-level substring fallback for labels with noisy suffix OCR
        for k, pt in label_index.items():
            if q == k or f" {q} " in f" {k} ":
                return (k, pt)
        return None

    def resolve_live_target(
        self,
        target_label: str,
        min_score: float = 82.0,
    ) -> Optional[Tuple[str, Tuple[int, int], str]]:
        """
        Resolves `target_label` in <0.1ms from `state_store.live_screen_scene` in RAM.
        Also resolves cursor-hover references (`"this"`, `"under_cursor"`, `"pointing at"`).
        Returns `(matched_label, (cx, cy), source)` or None.
        """
        t0 = time.perf_counter_ns()
        q = " ".join((target_label or "").strip().lower().split())
        scene = state_store.live_screen_scene
        if not q or scene is None:
            return None

        hover_cues = (
            "this", "it", "under_cursor", "under cursor", "under my cursor",
            "under my mouse", "pointing at", "what my mouse is pointing at",
            "what i am pointing at",
        )
        if q in hover_cues or "pointing at" in q or "under my mouse" in q or "under cursor" in q:
            hover_lbl = (getattr(scene, "under_cursor_element", None) or "").strip()
            if hover_lbl:
                hit = self._match_label_in_index(hover_lbl, getattr(scene, "label_index", {}), min_score=75.0)
                if hit:
                    telemetry.record_ms("live_target_lookup_ms", (time.perf_counter_ns() - t0) / 1_000_000.0)
                    return (hover_lbl, hit[1], "under_cursor")
            cur_x, cur_y = win32_input.get_cursor_pos()
            if cur_x > 0 or cur_y > 0:
                telemetry.record_ms("live_target_lookup_ms", (time.perf_counter_ns() - t0) / 1_000_000.0)
                return (hover_lbl or "cursor", (cur_x, cur_y), "cursor_pos")

        matched = self._match_label_in_index(q, getattr(scene, "label_index", {}), min_score=min_score)
        if matched is not None:
            telemetry.record_ms("live_target_lookup_ms", (time.perf_counter_ns() - t0) / 1_000_000.0)
            return (matched[0], matched[1], "live_scene_cache")
        return None

    def _heal_drifted_target(
        self,
        exe_name: str,
        target_label: str,
        cached_x: int,
        cached_y: int,
        win_rect: Tuple[int, int, int, int],
    ) -> Tuple[int, int, str]:
        """
        Detects coordinate drift on spatial-cache hits via fast UIA point verification;
        if drifted or mismatched, triggers localized SoM re-grounding and heals cache.
        """
        try:
            from rapidfuzz import fuzz
            from automation.win_uia import win_uia
            from automation.ui_spatial_cache import ui_spatial_cache

            pt_el = win_uia.element_from_point(int(cached_x), int(cached_y))
            pt_name = str((pt_el or {}).get("name") or "").strip().lower()
            q = " ".join((target_label or "").strip().lower().split())
            if pt_el and pt_name and q and fuzz.WRatio(q, pt_name) < 62.0:
                marks = self.ground_screen(emit_overlay=False)
                lbl_map = {m.label.strip().lower(): m.center for m in marks if m.label.strip()}
                matched = self._match_label_in_index(q, lbl_map, min_score=78.0)
                if matched is not None:
                    healed_lbl, (nx, ny) = matched
                    ui_spatial_cache.record(exe_name or "desktop", healed_lbl, nx, ny, win_rect)
                    return int(nx), int(ny), "spatial_cache_healed"
        except Exception:
            pass
        return int(cached_x), int(cached_y), "spatial_cache"

    @staticmethod
    def _record_sentinel_click(target_label: str, ok: bool, hwnd: int = 0) -> None:
        try:
            from agent.proactive_sentinel import proactive_sentinel

            if not hwnd and state_store.live_screen_scene is not None:
                hwnd = int(getattr(state_store.live_screen_scene, "foreground_hwnd", 0) or 0)
            proactive_sentinel.record_ui_click_attempt(target_label, hwnd, success=bool(ok))
        except Exception:
            pass

    def click_live_target(
        self,
        target_label: str,
        fallback_on_demand: bool = True,
        button: str = "left",
        double: bool = False,
        x: Optional[int] = None,
        y: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Zero-wait pre-indexed clicker (<0.1ms lookup from `state_store.live_screen_scene`),
        recording relative coordinates into `ui_spatial_cache` and actuating via
        `win32_input.ballistic_move_and_click`. Includes coordinate-drift SoM self-healing.
        """
        t0 = time.perf_counter_ns()
        scene = state_store.live_screen_scene
        fg_exe = (getattr(scene, "foreground_exe", "") if scene else "") or ""
        win_rect = (getattr(scene, "window_rect", (0, 0, 1920, 1080)) if scene else (0, 0, 1920, 1080))

        resolved = self.resolve_live_target(target_label)
        lookup_ms = (time.perf_counter_ns() - t0) / 1_000_000.0

        if resolved is not None:
            matched_lbl, (cx, cy), src = resolved
            from automation.visual_preflight import PreflightErrorCode, visual_preflight

            pf = visual_preflight.verify_pointer_target(scene, cx, cy)
            if not pf.accepted and pf.status in (
                PreflightErrorCode.VISUAL_TARGET_STALE,
                PreflightErrorCode.VISUAL_OCCLUDED,
                PreflightErrorCode.WINDOW_MOVED,
                PreflightErrorCode.WINDOW_MINIMIZED,
            ):
                logger.warning("Visual preflight rejected stale live click (%s): %s", pf.status, pf.message)
                resolved = None
            else:
                try:
                    from automation.ui_spatial_cache import ui_spatial_cache

                    ui_spatial_cache.record(fg_exe or "desktop", matched_lbl, cx, cy, win_rect)
                except Exception:
                    pass
                ok = win32_input.ballistic_move_and_click(cx, cy, duration_ms=90, button=button, double=double)
                self._record_sentinel_click(target_label, ok)
                return {
                    "success": ok,
                    "source": src,
                    "state_id": getattr(scene, "state_id", ""),
                    "lookup_ms": round(lookup_ms, 4),
                    "target": matched_lbl,
                    "coords": (cx, cy),
                    "message": f"Clicked '{matched_lbl}' at ({cx}, {cy})",
                }

        # Explicit coordinates shortcut if supplied by AI Brain from <live_screen_vision>
        if x is not None and y is not None and (int(x) > 0 or int(y) > 0):
            cx, cy = int(x), int(y)
            ok = win32_input.ballistic_move_and_click(cx, cy, duration_ms=90, button=button, double=double)
            self._record_sentinel_click(target_label, ok)
            return {
                "success": ok,
                "source": "explicit_coords",
                "lookup_ms": round((time.perf_counter_ns() - t0) / 1_000_000.0, 4),
                "target": target_label,
                "coords": (cx, cy),
                "message": f"Clicked '{target_label}' at ({cx}, {cy})",
            }

        # Window-relative Spatial Cache lookup + Coordinate-Drift SoM Self-Healing
        try:
            from automation.ui_spatial_cache import ui_spatial_cache

            fg = win32_input.get_foreground_info()
            fg_exe_now = str(fg.get("exe") or fg_exe or "desktop")
            rect_now = tuple(fg.get("rect") or win_rect)
            cached_pt = ui_spatial_cache.resolve(fg_exe_now, target_label, rect_now, min_score=84.0, verify_uia=False)  # type: ignore[arg-type]
            if cached_pt is not None:
                cx, cy, matched_lbl = cached_pt
                cx, cy, src_tag = self._heal_drifted_target(fg_exe_now, target_label, cx, cy, rect_now)  # type: ignore[arg-type]
                ok = win32_input.ballistic_move_and_click(cx, cy, duration_ms=90, button=button, double=double)
                self._record_sentinel_click(target_label, ok)
                return {
                    "success": ok,
                    "source": src_tag,
                    "lookup_ms": round((time.perf_counter_ns() - t0) / 1_000_000.0, 4),
                    "target": matched_lbl,
                    "coords": (cx, cy),
                    "message": f"Clicked cached '{matched_lbl}' at ({cx}, {cy})",
                }
        except Exception:
            pass

        if not fallback_on_demand:
            self._record_sentinel_click(target_label, False)
            return {"success": False, "message": f"Live target '{target_label}' not found in scene cache."}

        # Fallback: on-demand UIA+OCR grounding
        marks = self.ground_screen(emit_overlay=False)
        lbl_map = {m.label.strip().lower(): m.center for m in marks if m.label.strip()}
        matched = self._match_label_in_index(target_label, lbl_map, min_score=78.0)
        if matched is None:
            self._record_sentinel_click(target_label, False)
            return {"success": False, "message": f"Screen target '{target_label}' not visible."}

        matched_lbl, (cx, cy) = matched
        try:
            from automation.ui_spatial_cache import ui_spatial_cache

            fg = win32_input.get_foreground_info()
            ui_spatial_cache.record(
                str(fg.get("exe") or "desktop"),
                matched_lbl,
                cx,
                cy,
                tuple(fg.get("rect") or (0, 0, 1920, 1080)),  # type: ignore[arg-type]
            )
        except Exception:
            pass
        ok = win32_input.ballistic_move_and_click(cx, cy, duration_ms=90, button=button, double=double)
        self._record_sentinel_click(target_label, ok)
        return {
            "success": ok,
            "source": "on_demand_ground",
            "lookup_ms": round((time.perf_counter_ns() - t0) / 1_000_000.0, 4),
            "target": matched_lbl,
            "coords": (cx, cy),
            "message": f"Clicked '{matched_lbl}' at ({cx}, {cy})",
        }

    def click_and_write_live_target(
        self,
        target_label: str,
        text: str,
        clear_first: bool = True,
        submit_key: str = "enter",
        x: Optional[int] = None,
        y: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Resolves input field in `LiveScreenScene`, clicks, clears old text, and types `text`."""
        t0 = time.perf_counter_ns()
        resolved = self.resolve_live_target(target_label, min_score=78.0)
        if resolved is None and (target_label or "").strip().lower() in ("input", "search", "search box", "field", "email"):
            scene = state_store.live_screen_scene
            if scene is not None:
                for mark in getattr(scene, "elements", {}).values():
                    if str(getattr(mark, "control_type", "")).lower() == "edit":
                        resolved = (mark.label or "Edit", mark.center, "live_edit_control")
                        break

        if resolved is not None:
            matched_lbl, (cx, cy), src = resolved
        elif x is not None and y is not None and (int(x) > 0 or int(y) > 0):
            matched_lbl, cx, cy, src = target_label, int(x), int(y), "explicit_coords"
        else:
            marks = self.ground_screen(emit_overlay=False)
            lbl_map = {m.label.strip().lower(): m.center for m in marks if m.label.strip()}
            hit = self._match_label_in_index(target_label, lbl_map, min_score=75.0)
            if hit is None:
                return {"success": False, "message": f"Input field '{target_label}' not found on screen."}
            matched_lbl, (cx, cy) = hit
            src = "on_demand_ground"

        ok = win32_input.click_clear_and_write(cx, cy, text, clear_first=clear_first, submit_key=submit_key)
        return {
            "success": ok,
            "source": src,
            "lookup_ms": round((time.perf_counter_ns() - t0) / 1_000_000.0, 4),
            "target": matched_lbl,
            "coords": (cx, cy),
            "message": f"Typed '{text}' into '{matched_lbl}' at ({cx}, {cy})",
        }

    def wait_and_click_target(
        self,
        target_label: str,
        timeout_sec: float = 6.0,
        text: str = "",
        clear_first: bool = True,
        submit_key: str = "enter",
    ) -> Dict[str, Any]:
        """Polls `LiveScreenObserver.wait_for_element` until `target_label` appears, caches spatial pos, and acts."""
        from automation.live_screen_observer import live_screen_observer

        mark = live_screen_observer.wait_for_element(target_label, timeout_sec=timeout_sec)
        if mark is None:
            if text:
                return self.click_and_write_live_target(target_label, text, clear_first=clear_first, submit_key=submit_key)
            return self.click_live_target(target_label, fallback_on_demand=True)

        cx, cy = mark.center
        scene = state_store.live_screen_scene
        try:
            from automation.ui_spatial_cache import ui_spatial_cache

            ui_spatial_cache.record(
                (getattr(scene, "foreground_exe", "") if scene else "") or "desktop",
                mark.label or target_label,
                cx,
                cy,
                tuple(getattr(scene, "window_rect", (0, 0, 1920, 1080)) if scene else (0, 0, 1920, 1080)),  # type: ignore[arg-type]
            )
        except Exception:
            pass

        if text:
            ok = win32_input.click_clear_and_write(cx, cy, text, clear_first=clear_first, submit_key=submit_key)
            return {"success": ok, "source": "live_wait", "target": mark.label, "coords": (cx, cy), "message": f"Wrote '{text}' in '{mark.label}'"}
        ok = win32_input.ballistic_move_and_click(cx, cy, duration_ms=90)
        return {"success": ok, "source": "live_wait", "target": mark.label, "coords": (cx, cy), "message": f"Clicked '{mark.label}' at ({cx}, {cy})"}

    @staticmethod
    def map_zoom_point_to_screen(crop_x: float, crop_y: float, mapping: Dict[str, Any]) -> Tuple[int, int]:
        """Maps zoomed-crop pixel coordinates back to original desktop screen coordinates."""
        ox = float(mapping.get("origin_x", 0.0) or 0.0)
        oy = float(mapping.get("origin_y", 0.0) or 0.0)
        sx = float(mapping.get("scale_x", 1.0) or 1.0)
        sy = float(mapping.get("scale_y", 1.0) or 1.0)
        return (int(round(ox + float(crop_x) * sx)), int(round(oy + float(crop_y) * sy)))

    def zoom_screenshot(
        self,
        x: int,
        y: int,
        width: int,
        height: int,
        *,
        output_width: int = 1024,
        state_id: Optional[str] = None,
        frame_bgr: Optional[np.ndarray] = None,
        source_size: Optional[Tuple[int, int]] = None,
        is_zoom_crop: bool = False,
    ) -> Dict[str, Any]:
        """
        NOCA-inspired non-mutating pixel zoom crop over retained in-RAM screenshot.
        Returns base64 PNG crop + affine inverse mapping back to original screen pixels.
        """
        if is_zoom_crop:
            return {"success": False, "error": "RECURSIVE_ZOOM_FORBIDDEN", "message": "Crop the original screenshot, not an existing zoom crop."}
        if int(width) <= 0 or int(height) <= 0 or int(x) < 0 or int(y) < 0:
            return {"success": False, "error": "INVALID_CROP_BOUNDS", "message": "Zoom region coordinates must be positive."}

        import base64
        from io import BytesIO
        from PIL import Image

        scene = state_store.live_screen_scene
        if state_id and scene is not None and getattr(scene, "state_id", "") and scene.state_id != state_id:
            return {
                "success": False,
                "error": "VISUAL_TARGET_STALE",
                "message": f"State '{state_id}' no longer active (current='{scene.state_id}').",
            }

        pil_img: Optional[Image.Image] = None
        if frame_bgr is not None and getattr(frame_bgr, "size", 0) > 0:
            rgb = frame_bgr[:, :, ::-1] if frame_bgr.ndim == 3 and frame_bgr.shape[2] >= 3 else frame_bgr
            pil_img = Image.fromarray(rgb)
            logical_w, logical_h = pil_img.size
        elif scene is not None and getattr(scene, "raw_webp_bytes", b""):
            try:
                pil_img = Image.open(BytesIO(scene.raw_webp_bytes)).convert("RGB")
                sw, sh = win32_input.get_screen_size()
                logical_w, logical_h = source_size or (max(pil_img.width, sw), max(pil_img.height, sh))
            except Exception:
                pil_img = None
                logical_w, logical_h = win32_input.get_screen_size()
        else:
            logical_w, logical_h = win32_input.get_screen_size()

        if pil_img is None:
            try:
                captured, _ = self.capture_frame_bgr()
                rgb = captured[:, :, ::-1] if captured.ndim == 3 and captured.shape[2] >= 3 else captured
                pil_img = Image.fromarray(rgb)
                logical_w, logical_h = source_size or pil_img.size
            except Exception as exc:
                return {"success": False, "error": "CAPTURE_UNAVAILABLE", "message": f"Unable to capture zoom source: {exc}"}

        if x + width > logical_w or y + height > logical_h:
            return {
                "success": False,
                "error": "OUT_OF_BOUNDS",
                "message": f"Crop ({x},{y},{width}x{height}) exceeds {logical_w}x{logical_h} screen bounds.",
            }

        out_w = max(64, min(2048, int(output_width)))
        out_h = max(1, int(round(float(height) * out_w / float(width))))
        if out_h > 2048:
            return {"success": False, "error": "OUTPUT_TOO_TALL", "message": "Zoom output height exceeds 2048px limit."}

        # Map logical screen coords into retained image coords (handles 1280px downscaled WebPs accurately)
        rx = pil_img.width / float(max(1, logical_w))
        ry = pil_img.height / float(max(1, logical_h))
        px1 = max(0, min(pil_img.width - 1, int(round(x * rx))))
        py1 = max(0, min(pil_img.height - 1, int(round(y * ry))))
        px2 = max(px1 + 1, min(pil_img.width, int(round((x + width) * rx))))
        py2 = max(py1 + 1, min(pil_img.height, int(round((y + height) * ry))))

        crop = pil_img.crop((px1, py1, px2, py2)).resize((out_w, out_h), Image.Resampling.LANCZOS)
        buf = BytesIO()
        crop.save(buf, format="PNG")
        png_bytes = buf.getvalue()

        mapping = {
            "origin_x": int(x),
            "origin_y": int(y),
            "scale_x": float(width) / float(out_w),
            "scale_y": float(height) / float(out_h),
            "crop_width": int(width),
            "crop_height": int(height),
            "out_w": int(out_w),
            "out_h": int(out_h),
        }
        return {
            "success": True,
            "state_id": getattr(scene, "state_id", "") if scene else "",
            "is_zoom_crop": True,
            "image_bytes": png_bytes,
            "image_base64": base64.b64encode(png_bytes).decode("ascii"),
            "coordinate_mapping": mapping,
            "message": f"Zoomed {width}x{height} region at ({x},{y}) into {out_w}x{out_h} PNG crop.",
        }

    def read_and_summarize(self, prompt: str = "Summarize the screen") -> Dict[str, Any]:
        """Reads visible screen text from fresh `LiveScreenScene` (or RapidOCR) and summarizes via Hydra Arbitrator."""
        scene = state_store.live_screen_scene
        if (
            scene is not None
            and (time.time() - float(getattr(scene, "timestamp", 0.0))) <= 3.0
            and (getattr(scene, "visible_text_summary", "") or getattr(scene, "elements", None))
        ):
            extracted = scene.visible_text_summary or " | ".join(
                m.label for m in list(scene.elements.values())[:25] if m.label
            )
            cap_ms = 0.05
        else:
            img_bgr, cap_ms = self.capture_frame_bgr()
            ocr_boxes = self.run_ocr(img_bgr)
            extracted = " | ".join(b["name"] for b in ocr_boxes[:40] if b.get("name"))
        if not extracted:
            return {"success": True, "message": "I looked at your screen, Ishu, and it appears clean or blank.", "capture_ms": cap_ms}
        from brain.model_arbitrator import model_arbitrator

        resp = model_arbitrator.generate(
            f"User asked: {prompt}\nVisible screen text: {extracted[:2000]}\nSummarize concisely for Ishu.",
            refine_persona=True,
        )
        return {"success": True, "message": resp.text, "capture_ms": cap_ms}


vision_som = VisionSoMEngine()
