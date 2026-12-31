"""
Project Ultron OMEGA-SPEC v5.0 - Thread-Safe Reactive WorldState Store
Maintains live synchronized snapshots of AudioState, DesktopState, GestureState,
BrainState, and PersonaState for both Ultron and Ai Hoshino.
"""

from __future__ import annotations

import copy
import os
import threading
import time
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Callable, Dict, List, Optional, Tuple

_OWN_PID = os.getpid()
_IGNORED_EXTERNAL_TITLES = frozenset(
    {
        "",
        "program manager",
        "windows input experience",
        "search",
        "start",
        "task switching",
        "cortana",
        "windows shell experience host",
        "notification center",
    }
)


@dataclass
class AudioState:
    is_listening: bool = False
    is_speaking: bool = False
    vad_active: bool = False
    vad_prob: float = 0.0
    noise_floor_rms: float = 0.0015
    partial_transcript: str = ""
    final_transcript: str = ""
    stt_device: str = "cuda"
    stt_model: str = "small.en"
    barge_in_count: int = 0
    last_barge_in_ms: float = 0.0


@dataclass
class DesktopState:
    foreground_hwnd: int = 0
    foreground_pid: int = 0
    foreground_title: str = ""
    foreground_exe: str = ""
    last_external_hwnd: int = 0
    last_external_exe: str = ""
    last_external_title: str = ""
    active_browser_url: str = ""
    active_browser_title: str = ""
    last_som_count: int = 0
    last_action_ms: float = 0.0
    live_vision_enabled: bool = False
    under_cursor_element: Optional[str] = None


@dataclass
class GestureState:
    enabled: bool = False
    hand_detected: bool = False
    active_gesture: str = "IDLE"
    cursor_x: float = 0.0
    cursor_y: float = 0.0
    pinch_ratio: float = 1.0
    fps: float = 0.0
    dial_deg: float = 0.0
    lframe_bbox: Optional[Tuple[int, int, int, int]] = None
    halo_frozen: bool = False
    camera_selector: str = "auto_laptop"
    camera_index: int = 0
    camera_name: str = ""
    blender_raycast_target: str = ""
    dial_mode: str = "auto"
    radial_sector: int = -1
    depth_cm: float = 0.0
    clutch_active: bool = False
    app_context: str = "desktop"
    last_glyph: str = ""


@dataclass
class BrainState:
    active_provider: str = "groq"
    active_model: str = "llama-3.3-70b-versatile"
    active_key_slot: str = "groq_1"
    offline_mode: bool = False
    vram_used_mb: float = 0.0
    vram_free_mb: float = 4096.0
    vram_total_mb: float = 4096.0
    vram_pressure: str = "NORMAL"
    active_persona: str = "ultron"
    active_emotion: str = "calm"
    last_dag_nodes: List[Dict[str, Any]] = field(default_factory=list)
    active_tasks: List[Dict[str, Any]] = field(default_factory=list)
    routing_summary: str = "REFLEX+HYBRID"
    staged_proactive_action: Optional[Dict[str, Any]] = None
    prewarmed_context_ts: float = 0.0
    prewarmed_uia_summary: str = ""
    speculative_wave_active: bool = False
    swarm_blackboard: Dict[str, Any] = field(default_factory=dict)
    lsh_cache_hit: bool = False
    opencode_active: bool = False
    opencode_tool: str = ""
    opencode_session_id: str = ""
    pending_opencode_request: Optional[Dict[str, Any]] = None


@dataclass
class WorldState:
    audio: AudioState = field(default_factory=AudioState)
    desktop: DesktopState = field(default_factory=DesktopState)
    gesture: GestureState = field(default_factory=GestureState)
    brain: BrainState = field(default_factory=BrainState)
    updated_at: float = field(default_factory=time.time)


class StateStore:
    """Thread-safe reactive state store supporting atomic updates and observers."""

    _instance: Optional["StateStore"] = None
    _lock = threading.Lock()

    def __new__(cls) -> "StateStore":
        with cls._lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._initialized = False
            return cls._instance

    def __init__(self) -> None:
        if getattr(self, "_initialized", False):
            return
        self._state = WorldState()
        self._live_screen_scene: Optional[Any] = None
        self._rw_lock = threading.RLock()
        self._observers: List[Callable[[WorldState], None]] = []
        self._initialized = True

    @property
    def live_screen_scene(self) -> Optional[Any]:
        """Thread-safe snapshot reference to the latest immutable/slot LiveScreenScene."""
        with self._rw_lock:
            return self._live_screen_scene

    @live_screen_scene.setter
    def live_screen_scene(self, scene: Optional[Any]) -> None:
        self.update_live_scene(scene)

    def get_live_scene(self) -> Optional[Any]:
        with self._rw_lock:
            return self._live_screen_scene

    def _maybe_track_external_locked(self) -> None:
        """Records the most recent non-Ultron desktop window for cross-window Screen Writing."""
        d = self._state.desktop
        hwnd = int(d.foreground_hwnd or 0)
        if hwnd <= 0:
            return
        pid = int(d.foreground_pid or 0)
        if pid and pid == _OWN_PID:
            return
        title = (d.foreground_title or "").strip()
        exe = (d.foreground_exe or "").strip()
        title_low = title.lower()
        exe_low = exe.lower()
        if (
            "ultron" in title_low
            or "ultron" in exe_low
            or title_low in _IGNORED_EXTERNAL_TITLES
            or (exe_low == "explorer.exe" and not title)
        ):
            return
        d.last_external_hwnd = hwnd
        if exe:
            d.last_external_exe = exe
        if title:
            d.last_external_title = title

    def update_live_scene(self, scene: Optional[Any], notify: bool = False) -> None:
        """Atomically swaps the live screen scene graph without copying raw image buffers."""
        with self._rw_lock:
            self._live_screen_scene = scene
            if scene is not None:
                self._state.desktop.foreground_hwnd = int(getattr(scene, "foreground_hwnd", 0) or 0)
                self._state.desktop.foreground_exe = str(getattr(scene, "foreground_exe", "") or "")
                self._state.desktop.foreground_title = str(getattr(scene, "window_title", "") or "")
                pid_val = getattr(scene, "foreground_pid", None)
                if pid_val is not None:
                    self._state.desktop.foreground_pid = int(pid_val or 0)
                elems = getattr(scene, "elements", None)
                self._state.desktop.last_som_count = len(elems) if elems is not None else 0
                self._state.desktop.under_cursor_element = getattr(scene, "under_cursor_element", None)
                self._maybe_track_external_locked()
            if notify:
                snap, obs = self._collect_notify()
            else:
                self._state.updated_at = time.time()
                snap, obs = None, []
        self._dispatch_observers(snap, obs)

    def subscribe(self, callback: Callable[[WorldState], None]) -> None:
        with self._rw_lock:
            if callback not in self._observers:
                self._observers.append(callback)

    def unsubscribe(self, callback: Callable[[WorldState], None]) -> None:
        with self._rw_lock:
            if callback in self._observers:
                self._observers.remove(callback)

    def _fast_copy_locked(self) -> WorldState:
        """Creates a lock-light shallow WorldState snapshot without expensive recursive deepcopy."""
        b = self._state.brain
        return WorldState(
            audio=replace(self._state.audio),
            desktop=replace(self._state.desktop),
            gesture=replace(self._state.gesture),
            brain=replace(
                b,
                last_dag_nodes=list(b.last_dag_nodes),
                active_tasks=[dict(t) for t in b.active_tasks],
                staged_proactive_action=dict(b.staged_proactive_action) if isinstance(b.staged_proactive_action, dict) else None,
                pending_opencode_request=dict(b.pending_opencode_request) if isinstance(b.pending_opencode_request, dict) else None,
                swarm_blackboard=dict(b.swarm_blackboard),
            ),
            updated_at=self._state.updated_at,
        )

    def _collect_notify(self) -> Tuple[Optional[WorldState], List[Callable[[WorldState], None]]]:
        self._state.updated_at = time.time()
        if not self._observers:
            return None, []
        return self._fast_copy_locked(), list(self._observers)

    @staticmethod
    def _dispatch_observers(snapshot: Optional[WorldState], observers: List[Callable[[WorldState], None]]) -> None:
        if snapshot is None or not observers:
            return
        for obs in observers:
            try:
                obs(snapshot)
            except Exception:
                pass

    def update_audio(self, **kwargs: Any) -> None:
        with self._rw_lock:
            for k, v in kwargs.items():
                if hasattr(self._state.audio, k):
                    setattr(self._state.audio, k, v)
            snap, obs = self._collect_notify()
        self._dispatch_observers(snap, obs)

    def update_desktop(self, **kwargs: Any) -> None:
        with self._rw_lock:
            for k, v in kwargs.items():
                if hasattr(self._state.desktop, k):
                    setattr(self._state.desktop, k, v)
            if any(k in kwargs for k in ("foreground_hwnd", "foreground_exe", "foreground_title", "foreground_pid")):
                self._maybe_track_external_locked()
            snap, obs = self._collect_notify()
        self._dispatch_observers(snap, obs)

    def get_last_external_target(self) -> Dict[str, Any]:
        """Returns the last active non-Ultron target window metadata."""
        with self._rw_lock:
            d = self._state.desktop
            return {
                "hwnd": int(d.last_external_hwnd or 0),
                "exe": str(d.last_external_exe or ""),
                "title": str(d.last_external_title or ""),
            }

    def update_gesture(self, **kwargs: Any) -> None:
        with self._rw_lock:
            for k, v in kwargs.items():
                if hasattr(self._state.gesture, k):
                    setattr(self._state.gesture, k, v)
            snap, obs = self._collect_notify()
        self._dispatch_observers(snap, obs)

    def update_brain(self, **kwargs: Any) -> None:
        with self._rw_lock:
            for k, v in kwargs.items():
                if hasattr(self._state.brain, k):
                    setattr(self._state.brain, k, v)
            if kwargs.get("staged_proactive_action") is not None and "pending_opencode_request" not in kwargs:
                self._state.brain.pending_opencode_request = None
            if kwargs.get("pending_opencode_request") is not None and "staged_proactive_action" not in kwargs:
                self._state.brain.staged_proactive_action = None
            snap, obs = self._collect_notify()
        self._dispatch_observers(snap, obs)

    def snapshot(self) -> WorldState:
        with self._rw_lock:
            return self._fast_copy_locked()

    def as_dict(self) -> Dict[str, Any]:
        with self._rw_lock:
            return asdict(self._state)


state_store = StateStore()
