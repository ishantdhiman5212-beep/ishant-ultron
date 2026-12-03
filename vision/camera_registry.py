"""
Project Ultron SERAPHIM-APEX - Camera Device Discovery & Laptop-First Selection Registry
Enumerates Windows camera devices with friendly names & MSMF indices (1:1 with Qt/Windows order),
classifies physical laptop/USB webcams vs. phone/software virtual cameras, and persists user selection
so Hand Gestures never silently hijack a phone virtual camera when only Laptop Camera is requested.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from core.config import settings

logger = logging.getLogger("Ultron.CameraRegistry")

AUTO_LAPTOP_SELECTOR = "auto_laptop"

_VIRTUAL_NAME_RE = re.compile(
    r"(virtual\s*camera|windows\s*virtual\s*camera|motorola|ready\s*for|smart\s*connect|"
    r"droidcam|iriun|epoccam|reincubate|camo\b|ivcam|obs\s*virtual|obs-camera|"
    r"snap\s*camera|manycam|nvidia\s*broadcast|xsplit|splitcam|phone\s*link|link\s*to\s*windows)",
    re.I,
)
_VIRTUAL_ID_RE = re.compile(r"(swd#vcamdevapi|vcamdevapi|\\vcam|root#image|root#camera)", re.I)
_LAPTOP_NAME_RE = re.compile(r"(integrated|internal|built[-\s]?in|laptop|usb2\.0.*uvc|uvc\s*webcam|easycamera|asus|hp\s*hd|hd\s*webcam)", re.I)

_CACHE_LOCK = threading.Lock()
_CACHED_DEVICES: List["CameraDeviceInfo"] = []


@dataclass(frozen=True)
class CameraDeviceInfo:
    index: int
    name: str
    device_id: str = ""
    kind: str = "laptop"  # "laptop" | "usb_external" | "phone_virtual"
    is_virtual_or_phone: bool = False
    is_default: bool = False
    backend: str = "msmf"

    def label(self) -> str:
        tag = "Phone/Virtual" if self.is_virtual_or_phone else ("USB" if self.kind == "usb_external" else "Laptop")
        return f"[{self.index}] {self.name} ({tag})"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "index": self.index,
            "name": self.name,
            "device_id": self.device_id,
            "kind": self.kind,
            "is_virtual_or_phone": self.is_virtual_or_phone,
            "is_default": self.is_default,
            "backend": self.backend,
            "label": self.label(),
        }


def classify_camera_device(
    name: str,
    device_id: str = "",
    *,
    index: int = 0,
    is_default: bool = False,
) -> Tuple[str, bool]:
    """Classifies whether a video device is a phone/virtual stream or physical laptop/USB camera."""
    nm = (name or "").strip()
    did = (device_id or "").strip().lower()
    if _VIRTUAL_ID_RE.search(did) or _VIRTUAL_NAME_RE.search(nm):
        return "phone_virtual", True
    if _LAPTOP_NAME_RE.search(nm) or (is_default and "usb" in did):
        return "laptop", False
    if index == 0 and not _VIRTUAL_ID_RE.search(did):
        return "laptop", False
    return "usb_external", False


def _probe_qt_cameras() -> List[CameraDeviceInfo]:
    """Enumerates Windows Media Foundation cameras cleanly without locking video streams."""
    from PySide6.QtMultimedia import QMediaDevices

    raw = list(QMediaDevices.videoInputs())
    default_id = bytes(QMediaDevices.defaultVideoInput().id()).decode("utf-8", "ignore") if raw else ""
    devices: List[CameraDeviceInfo] = []
    for idx, dev in enumerate(raw):
        name = str(dev.description() or f"Camera {idx}").strip()
        did = bytes(dev.id()).decode("utf-8", "ignore")
        is_def = bool(did and did == default_id)
        kind, is_virt = classify_camera_device(name, did, index=idx, is_default=is_def)
        devices.append(
            CameraDeviceInfo(
                index=idx,
                name=name,
                device_id=did,
                kind=kind,
                is_virtual_or_phone=is_virt,
                is_default=is_def,
                backend="msmf",
            )
        )
    return devices


def _probe_opencv_fallback() -> List[CameraDeviceInfo]:
    """Fallback MSMF index scan used only if QtMultimedia is unavailable."""
    os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")
    import cv2

    devices: List[CameraDeviceInfo] = []
    for idx in range(4):
        cap = cv2.VideoCapture(idx, cv2.CAP_MSMF)
        try:
            if cap.isOpened():
                name = f"Camera {idx}"
                kind, is_virt = classify_camera_device(name, "", index=idx, is_default=(idx == 0))
                devices.append(
                    CameraDeviceInfo(
                        index=idx,
                        name=name,
                        kind=kind,
                        is_virtual_or_phone=is_virt,
                        is_default=(idx == 0),
                        backend="msmf",
                    )
                )
            elif idx >= 1 and devices:
                break
        finally:
            cap.release()
    return devices


def enumerate_camera_devices(force_refresh: bool = False) -> List[CameraDeviceInfo]:
    """Returns discovered Windows camera devices ordered 1:1 with OpenCV MSMF capture indices."""
    with _CACHE_LOCK:
        if _CACHED_DEVICES and not force_refresh:
            return list(_CACHED_DEVICES)

    devices: List[CameraDeviceInfo] = []
    try:
        devices = _probe_qt_cameras()
    except Exception as exc:
        logger.debug("QtMultimedia camera probe fallback to OpenCV: %s", exc)
        try:
            devices = _probe_opencv_fallback()
        except Exception as cv_exc:
            logger.debug("OpenCV fallback camera probe note: %s", cv_exc)

    with _CACHE_LOCK:
        _CACHED_DEVICES[:] = list(devices)
    return list(devices)


def _prefs_file() -> Path:
    return Path(settings.DATA_ROOT) / "runtime_cache" / "camera_prefs.json"


def load_camera_preference() -> str:
    """Loads persisted gesture camera selector (`auto_laptop` by default)."""
    p = _prefs_file()
    try:
        if p.exists():
            data = json.loads(p.read_text(encoding="utf-8"))
            sel = str(data.get("selector") or "").strip()
            if sel:
                return sel
    except Exception as exc:
        logger.debug("load_camera_preference note: %s", exc)
    return AUTO_LAPTOP_SELECTOR


def save_camera_preference(selector: str, device_name: str = "") -> str:
    """Persists user camera preference atomically under runtime_cache."""
    clean = str(selector or AUTO_LAPTOP_SELECTOR).strip() or AUTO_LAPTOP_SELECTOR
    p = _prefs_file()
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(
            json.dumps({"selector": clean, "device_name": str(device_name or "")}, indent=2),
            encoding="utf-8",
        )
        os.replace(tmp, p)
    except Exception as exc:
        logger.debug("save_camera_preference note: %s", exc)
    return clean


def resolve_camera_selection(
    selector: Optional[Any] = None,
    devices: Optional[List[CameraDeviceInfo]] = None,
    *,
    allow_virtual_fallback: bool = False,
) -> Tuple[Optional[CameraDeviceInfo], List[CameraDeviceInfo]]:
    """
    Resolves selector (`auto_laptop`, `idx:<n>`, int index, `device_id`, or name) to a concrete camera.
    Under `auto_laptop`, phone/virtual cameras are strictly excluded unless `allow_virtual_fallback=True`.
    """
    devs = list(devices) if devices is not None else enumerate_camera_devices(force_refresh=False)
    sel_raw = load_camera_preference() if selector is None else selector
    sel_str = str(sel_raw).strip()

    if not sel_str or sel_str.lower() in (AUTO_LAPTOP_SELECTOR, "laptop", "auto"):
        laptops = [d for d in devs if d.kind == "laptop" and not d.is_virtual_or_phone]
        if laptops:
            return laptops[0], devs
        physical = [d for d in devs if not d.is_virtual_or_phone]
        if physical:
            return physical[0], devs
        if allow_virtual_fallback and devs:
            return devs[0], devs
        return None, devs

    # Explicit selector by index (`"idx:1"`, `"1"`, or int `1`)
    idx_match: Optional[int] = None
    if isinstance(sel_raw, int):
        idx_match = int(sel_raw)
    elif sel_str.startswith("idx:") and sel_str[4:].lstrip("-").isdigit():
        idx_match = int(sel_str[4:])
    elif sel_str.isdigit():
        idx_match = int(sel_str)

    if idx_match is not None:
        for d in devs:
            if d.index == idx_match:
                return d, devs
        return CameraDeviceInfo(index=idx_match, name=f"Camera {idx_match}", kind="usb_external"), devs

    # Explicit selector by device_id or exact/substring name
    low = sel_str.lower()
    for d in devs:
        if d.device_id and d.device_id.lower() == low:
            return d, devs
    for d in devs:
        if d.name.lower() == low:
            return d, devs
    for d in devs:
        if low in d.name.lower():
            return d, devs

    # Chosen non-laptop device disappeared: fall back cleanly to physical laptop camera, NOT phone virtual cam
    return resolve_camera_selection(AUTO_LAPTOP_SELECTOR, devs, allow_virtual_fallback=allow_virtual_fallback)


def open_camera_capture(
    camera_index: int,
    target_fps: int = 60,
    width: int = 640,
    height: int = 360,
) -> Any:
    """
    Opens the exact OS camera index via MSMF (with HW transforms disabled for <0.8s startup),
    ensuring 1:1 device-index parity with Windows Settings and `QMediaDevices.videoInputs()`.
    """
    os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")
    import cv2

    cap = cv2.VideoCapture(int(camera_index), cv2.CAP_MSMF)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(int(camera_index), cv2.CAP_ANY)
    if not cap.isOpened():
        try:
            cap.release()
        except Exception:
            pass
        return None

    try:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    except Exception:
        pass
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))
    cap.set(cv2.CAP_PROP_FPS, float(target_fps))
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    for _ in range(3):
        cap.grab()
    return cap
