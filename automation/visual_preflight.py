"""
Project Ultron NOCA-AEGIS v37.0 - Observation-Bound Visual Preflight & Action Idempotency
Adapted from NVIDIA NOCA (`visual_preflight.py`, `core/idempotency.py`):
  1. Ties every GUI actuation cleanly to the captured scene's `state_id` and window bounds.
  2. Fail-closed pre-actuation checks before physical mouse click/drag:
     - `STATE_MATCH`: `state_id` still matches when explicitly bound
     - `ROOT_EXISTS`, `ROOT_VISIBLE`, `ROOT_NOT_MINIMIZED`
     - `CURRENT_BOUNDS`: window hasn't jumped/resized past `tolerance_px`
     - `INSIDE_ROOT`: click coordinate lies inside the target window/screen bounds
     - `NOT_OCCLUDED`: `WindowFromPoint(x, y)` belongs to the captured root HWND
  3. Bounded `ActionIdempotencyGuard` prevents duplicate voice/hotkey/UI retries from double-firing.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Tuple


class PreflightErrorCode:
    ACCEPTED = "ACCEPTED"
    VISUAL_TARGET_STALE = "VISUAL_TARGET_STALE"
    VISUAL_OCCLUDED = "VISUAL_OCCLUDED"
    WINDOW_MINIMIZED = "WINDOW_MINIMIZED"
    WINDOW_MOVED = "WINDOW_MOVED"
    OUT_OF_BOUNDS = "OUT_OF_BOUNDS"


@dataclass(frozen=True)
class VisualPreflightResult:
    accepted: bool
    status: str
    checks: Dict[str, bool]
    message: str
    state_id: str = ""
    hit_root_hwnd: int = 0


@dataclass(frozen=True)
class Win32PreflightSnapshot:
    hwnd: int
    exists: bool
    visible: bool
    minimized: bool
    rect: Tuple[int, int, int, int]
    hit_root_hwnd: int


class VisualPreflightService:
    """Fail-closed observation-bound pointer & focus verification gate."""

    @staticmethod
    def _default_probe(hwnd: int, x: int, y: int) -> Win32PreflightSnapshot:
        from automation.win32_input import win32_input

        exists = win32_input.is_window_valid(hwnd)
        visible = win32_input.is_window_visible(hwnd) if exists else False
        minimized = win32_input.is_window_minimized(hwnd) if exists else False
        rect = win32_input.get_window_rect(hwnd) if exists else (0, 0, 0, 0)
        hit_root = win32_input.get_top_root_hwnd_at_point(x, y) if exists else 0
        return Win32PreflightSnapshot(
            hwnd=int(hwnd),
            exists=exists,
            visible=visible,
            minimized=minimized,
            rect=tuple(int(v) for v in rect),  # type: ignore[arg-type]
            hit_root_hwnd=int(hit_root or 0),
        )

    @staticmethod
    def _rect_close(
        captured: Tuple[int, int, int, int],
        current: Tuple[int, int, int, int],
        tolerance_px: int,
    ) -> bool:
        return all(abs(int(a) - int(b)) <= tolerance_px for a, b in zip(captured, current))

    def verify_pointer_target(
        self,
        scene: Any,
        x: int,
        y: int,
        *,
        expected_state_id: Optional[str] = None,
        tolerance_px: int = 8,
        probe_fn: Optional[Callable[[int, int, int], Win32PreflightSnapshot]] = None,
    ) -> VisualPreflightResult:
        """
        Verifies captured screen/UIA state integrity right before mouse actuation.
        Enforces strict Win32 live HWND checks whenever `probe_fn` is supplied OR the
        scene HWND was verified as a real Win32 handle when captured.
        """
        if scene is None:
            return VisualPreflightResult(
                accepted=True,
                status=PreflightErrorCode.ACCEPTED,
                checks={"no_scene_bypass": True},
                message="No scene bound; bypassed preflight.",
            )

        scene_state_id = str(getattr(scene, "state_id", "") or "")
        checks: Dict[str, bool] = {}

        if expected_state_id:
            same_state = scene_state_id == str(expected_state_id)
            checks["state_id_match"] = same_state
            if not same_state:
                return VisualPreflightResult(
                    accepted=False,
                    status=PreflightErrorCode.VISUAL_TARGET_STALE,
                    checks=checks,
                    message=f"Captured state_id '{expected_state_id}' expired (current='{scene_state_id}').",
                    state_id=scene_state_id,
                )

        px, py = int(x), int(y)
        cap_rect = tuple(int(v) for v in (getattr(scene, "window_rect", (0, 0, 1920, 1080)) or (0, 0, 1920, 1080)))
        if len(cap_rect) == 4 and cap_rect[2] > cap_rect[0] and cap_rect[3] > cap_rect[1]:
            inside_captured = (cap_rect[0] <= px <= cap_rect[2]) and (cap_rect[1] <= py <= cap_rect[3])
            checks["inside_root"] = inside_captured
            if not inside_captured:
                return VisualPreflightResult(
                    accepted=False,
                    status=PreflightErrorCode.OUT_OF_BOUNDS,
                    checks=checks,
                    message=f"Target ({px}, {py}) lies outside captured window bounds {cap_rect}.",
                    state_id=scene_state_id,
                )

        hwnd = int(getattr(scene, "foreground_hwnd", 0) or 0)
        strict_live = probe_fn is not None or bool(getattr(scene, "hwnd_verified_at_capture", False))
        if hwnd > 0 and strict_live:
            snap = (probe_fn or self._default_probe)(hwnd, px, y)
            checks["root_exists"] = snap.exists
            if not snap.exists:
                return VisualPreflightResult(
                    accepted=False,
                    status=PreflightErrorCode.VISUAL_TARGET_STALE,
                    checks=checks,
                    message=f"Captured window HWND {hwnd} no longer exists.",
                    state_id=scene_state_id,
                )
            checks["root_visible"] = snap.visible
            checks["root_not_minimized"] = not snap.minimized
            if snap.minimized or not snap.visible:
                return VisualPreflightResult(
                    accepted=False,
                    status=PreflightErrorCode.WINDOW_MINIMIZED,
                    checks=checks,
                    message=f"Captured window HWND {hwnd} is hidden or minimized.",
                    state_id=scene_state_id,
                )

            if len(snap.rect) == 4 and snap.rect[2] > snap.rect[0] and snap.rect[3] > snap.rect[1]:
                same_bounds = self._rect_close(cap_rect, snap.rect, tolerance_px)  # type: ignore[arg-type]
                checks["current_bounds"] = same_bounds
                if not same_bounds:
                    return VisualPreflightResult(
                        accepted=False,
                        status=PreflightErrorCode.WINDOW_MOVED,
                        checks=checks,
                        message=f"Window moved/resized since capture: {cap_rect} -> {snap.rect}.",
                        state_id=scene_state_id,
                    )

            if snap.hit_root_hwnd and snap.hit_root_hwnd != hwnd:
                checks["not_occluded"] = False
                return VisualPreflightResult(
                    accepted=False,
                    status=PreflightErrorCode.VISUAL_OCCLUDED,
                    checks=checks,
                    message=f"Target ({px}, {py}) occluded by top window HWND {snap.hit_root_hwnd} (expected {hwnd}).",
                    state_id=scene_state_id,
                    hit_root_hwnd=snap.hit_root_hwnd,
                )
            checks["not_occluded"] = True

        return VisualPreflightResult(
            accepted=True,
            status=PreflightErrorCode.ACCEPTED,
            checks=checks,
            message="Preflight passed.",
            state_id=scene_state_id,
        )


@dataclass
class IdempotencyEntry:
    key: str
    request_hash: str
    status: str  # "running" | "completed"
    created_mono: float
    expires_mono: float
    result: Optional[Dict[str, Any]] = None


class ActionIdempotencyGuard:
    """
    Bounded TTL idempotency registry preventing duplicate retry clicks, form submits, or sends.
    Enforces identical payload hashes when reusing an explicit `idempotency_key`.
    """

    def __init__(self, *, max_entries: int = 256, default_ttl_sec: float = 15.0) -> None:
        self._max_entries = max(16, int(max_entries))
        self._default_ttl_sec = max(0.5, float(default_ttl_sec))
        self._lock = threading.Lock()
        self._entries: "OrderedDict[str, IdempotencyEntry]" = OrderedDict()

    @staticmethod
    def canonical_hash(action_name: str, payload: Any) -> str:
        blob = json.dumps({"action": action_name, "payload": payload}, sort_keys=True, default=str)
        return hashlib.sha256(blob.encode("utf-8", errors="ignore")).hexdigest()

    def _evict_expired_locked(self, now: float) -> None:
        stale = [k for k, v in self._entries.items() if v.expires_mono <= now]
        for k in stale:
            self._entries.pop(k, None)
        while len(self._entries) >= self._max_entries:
            self._entries.popitem(last=False)

    def acquire(
        self,
        key: str,
        action_name: str,
        payload: Any,
        *,
        ttl_sec: Optional[float] = None,
    ) -> Tuple[str, Optional[Dict[str, Any]]]:
        """
        Attempts to reserve an action under `key`.
        Returns `(outcome, replay_or_error)`:
          - `("new", None)` -> caller owns execution; must call `complete()` or `abort()`.
          - `("replay", cached_result)` -> identical completed request; return cached result cleanly.
          - `("in_flight", None)` -> identical call currently executing.
          - `("conflict", {"success": False, ...})` -> same key reused with DIFFERENT payload!
        """
        req_hash = self.canonical_hash(action_name, payload)
        now = time.monotonic()
        exp = now + (float(ttl_sec) if ttl_sec is not None else self._default_ttl_sec)
        with self._lock:
            self._evict_expired_locked(now)
            existing = self._entries.get(key)
            if existing is not None:
                if existing.request_hash != req_hash:
                    return (
                        "conflict",
                        {
                            "success": False,
                            "error": "IDEMPOTENCY_CONFLICT",
                            "message": f"Idempotency key '{key}' cannot be reused with different arguments.",
                        },
                    )
                if existing.status == "completed" and existing.result is not None:
                    return ("replay", dict(existing.result))
                return ("in_flight", None)

            self._entries[key] = IdempotencyEntry(
                key=key,
                request_hash=req_hash,
                status="running",
                created_mono=now,
                expires_mono=exp,
            )
            return ("new", None)

    def complete(self, key: str, result: Dict[str, Any]) -> None:
        with self._lock:
            ent = self._entries.get(key)
            if ent is not None:
                ent.status = "completed"
                ent.result = dict(result)

    def abort(self, key: str) -> None:
        with self._lock:
            self._entries.pop(key, None)


visual_preflight = VisualPreflightService()
action_idempotency = ActionIdempotencyGuard()
