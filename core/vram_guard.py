"""
Project Ultron OMEGA-HYBRID-MEMORY v14.0 - Active NVML RTX 3050 4GB VRAM Watchdog Daemon
Polls `pynvml` (`nvmlDeviceGetMemoryInfo`) every 2.0s and enforces:
- Stage 1 (`free_mb < 450`): `gc.collect()`, `torch.cuda.empty_cache()` (if loaded),
  and async POST to Ollama `keep_alive: 0` to evict idle local LLM weights.
- Stage 2 (`free_mb < VRAM_V14_HOTSWAP_THRESHOLD_MB` default 1200 MB): Dynamically migrates
  `faster-whisper` from `cuda (int8_float16)` to `cpu (int8, cpu_threads=6)` and
  emits `EVENT_VRAM_PRESSURE_HIGH` on the EventBus, plus aggressive CUDA cache flush.
"""

from __future__ import annotations

import gc
import json
import logging
import sys
import threading
import time
import urllib.request
from dataclasses import dataclass
from typing import Callable, Optional

from core.config import settings
from core.event_bus import EventPriority, event_bus
from core.state_store import state_store

logger = logging.getLogger("Ultron.VRAMGuard")

EVENT_VRAM_PRESSURE_HIGH = "EVENT_VRAM_PRESSURE_HIGH"


@dataclass(frozen=True)
class VRAMSnapshot:
    """Point-in-time GPU telemetry snapshot in MB."""

    total_mb: float
    used_mb: float
    free_mb: float
    gpu_utilization_pct: float
    stage: str = "NORMAL"


class VRAMGuard:
    """Active NVML daemon protecting the 4,096 MB RTX 3050 VRAM ceiling."""

    # v14.0: Stage-2 hot-swap threshold raised from 250 MB to 1200 MB free
    VRAM_V14_HOTSWAP_THRESHOLD_MB: float = 1200.0

    _instance: Optional["VRAMGuard"] = None
    _lock = threading.Lock()

    def __new__(cls) -> "VRAMGuard":
        with cls._lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._initialized = False
            return cls._instance

    def __init__(self) -> None:
        if getattr(self, "_initialized", False):
            return
        self._nvml_handle: Optional[object] = None
        self._nvml_ready = False
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._stage2_callbacks: list[Callable[[VRAMSnapshot], None]] = []
        self._cb_lock = threading.Lock()
        self._last_stage1_evict_ts: float = 0.0
        self._last_stage2_trigger_ts: float = 0.0
        self._latest = VRAMSnapshot(
            total_mb=float(settings.VRAM_MAX_TOTAL_MB),
            used_mb=0.0,
            free_mb=float(settings.VRAM_MAX_TOTAL_MB),
            gpu_utilization_pct=0.0,
            stage="NORMAL",
        )
        self._init_nvml()
        self._initialized = True

    def _init_nvml(self) -> None:
        try:
            import pynvml

            pynvml.nvmlInit()
            self._nvml_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            self._nvml_ready = True
            logger.info("NVML VRAMGuard bound to GPU 0 (%s).", pynvml.nvmlDeviceGetName(self._nvml_handle))
        except Exception as exc:
            logger.warning("NVML initialization unavailable (%s); fallback telemetry enabled.", exc)
            self._nvml_ready = False

    def register_stage2_callback(self, callback: Callable[[VRAMSnapshot], None]) -> None:
        """Registers STT/engine callback invoked when free VRAM drops below 250 MB."""
        with self._cb_lock:
            if callback not in self._stage2_callbacks:
                self._stage2_callbacks.append(callback)

    def sample_vram(self) -> VRAMSnapshot:
        """Queries live RTX 3050 memory & utilization via NVML (<0.3ms)."""
        if self._nvml_ready and self._nvml_handle is not None:
            try:
                import pynvml

                mem = pynvml.nvmlDeviceGetMemoryInfo(self._nvml_handle)
                try:
                    util = pynvml.nvmlDeviceGetUtilizationRates(self._nvml_handle)
                    gpu_pct = float(util.gpu)
                except Exception:
                    gpu_pct = 0.0
                total_mb = float(mem.total) / (1024.0 * 1024.0)
                used_mb = float(mem.used) / (1024.0 * 1024.0)
                free_mb = float(mem.free) / (1024.0 * 1024.0)
                stage = self._classify_stage(free_mb)
                self._latest = VRAMSnapshot(
                    total_mb=round(total_mb, 1),
                    used_mb=round(used_mb, 1),
                    free_mb=round(free_mb, 1),
                    gpu_utilization_pct=round(gpu_pct, 1),
                    stage=stage,
                )
                return self._latest
            except Exception as exc:
                logger.debug("NVML poll error: %s", exc)
        return self._latest

    @staticmethod
    def _classify_stage(free_mb: float) -> str:
        # v14.0: Stage-2 uses the higher 1200 MB threshold for proactive Whisper hot-swap
        if free_mb < VRAMGuard.VRAM_V14_HOTSWAP_THRESHOLD_MB:
            return "STAGE2_EMERGENCY"
        if free_mb < float(settings.VRAM_STAGE1_FREE_MB):
            return "STAGE1_PRESSURE"
        return "NORMAL"

    def evaluate_snapshot(self, snap: VRAMSnapshot) -> str:
        """Evaluates a VRAM snapshot and triggers Stage 1 / Stage 2 protections if breached."""
        self._latest = snap
        state_store.update_brain(
            vram_used_mb=snap.used_mb,
            vram_free_mb=snap.free_mb,
            vram_total_mb=snap.total_mb,
            vram_pressure=snap.stage,
        )
        now = time.monotonic()

        if snap.free_mb < float(settings.VRAM_STAGE1_FREE_MB) and (now - self._last_stage1_evict_ts) >= 4.0:
            self._last_stage1_evict_ts = now
            self.trigger_stage1_eviction()

        # v14.0: Use the higher 1200 MB threshold for proactive Whisper CUDA -> CPU migration
        if snap.free_mb < self.VRAM_V14_HOTSWAP_THRESHOLD_MB and (now - self._last_stage2_trigger_ts) >= 8.0:
            self._last_stage2_trigger_ts = now
            self.trigger_stage2_fallback(snap)

        return snap.stage

    def trigger_stage1_eviction(self) -> None:
        """Stage 1 (<450 MB free): Python GC, CUDA cache clear, and async Ollama weight eviction."""
        logger.warning("VRAM Stage 1 (<%d MB free): triggering GC & async Ollama keep_alive=0 eviction.", settings.VRAM_STAGE1_FREE_MB)
        gc.collect()
        if "torch" in sys.modules:
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
        threading.Thread(target=self._evict_ollama_sync, name="OllamaEvict", daemon=True).start()

    @staticmethod
    def _evict_ollama_sync() -> None:
        targets = [
            "qwen2.5:3b",
            settings.OLLAMA_OFFLINE_MODEL,
            settings.MODEL_TIER1_VISION,
            settings.MODEL_TIER2_CODER,
        ]
        seen = []
        for t in targets:
            if t and t not in seen:
                seen.append(t)
        for model_name in seen:
            try:
                req = urllib.request.Request(
                    f"{settings.OLLAMA_HOST}/api/generate",
                    data=json.dumps({"model": model_name, "keep_alive": 0}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=1.5) as resp:
                    _ = resp.read()
            except Exception:
                pass

    def trigger_stage2_fallback(self, snap: VRAMSnapshot) -> None:
        """Stage 2 (<1200 MB free): dynamically moves Whisper CUDA -> CPU INT8, flushes CUDA cache & emits HUD event."""
        logger.critical(
            "VRAM Stage 2 EMERGENCY (free=%.1f MB < %.0f MB): hot-swapping STT to CPU INT8!",
            snap.free_mb,
            self.VRAM_V14_HOTSWAP_THRESHOLD_MB,
        )
        with self._cb_lock:
            callbacks = list(self._stage2_callbacks)
        for cb in callbacks:
            try:
                cb(snap)
            except Exception as exc:
                logger.error("VRAM Stage 2 callback error: %s", exc)

        gc.collect()
        if "torch" in sys.modules:
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

        event_bus.publish(
            topic=EVENT_VRAM_PRESSURE_HIGH,
            payload={
                "used_mb": snap.used_mb,
                "free_mb": snap.free_mb,
                "total_mb": snap.total_mb,
                "gpu_utilization_pct": snap.gpu_utilization_pct,
                "action": "whisper_migrated_to_cpu_int8",
            },
            priority=EventPriority.EMERGENCY,
            source="vram_guard",
        )

    def start(self) -> None:
        """Starts the 2.0-second NVML watchdog daemon thread."""
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._poll_loop, name="NVMLVRAMGuard", daemon=True)
        self._thread.start()
        logger.info("VRAMGuard daemon started (poll=%.1fs).", settings.VRAM_POLL_INTERVAL_SEC)

    def stop(self) -> None:
        """Stops the NVML watchdog cleanly."""
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=2.5)

    def _poll_loop(self) -> None:
        while not self._stop_event.is_set():
            snap = self.sample_vram()
            self.evaluate_snapshot(snap)
            self._stop_event.wait(timeout=float(settings.VRAM_POLL_INTERVAL_SEC))


vram_guard = VRAMGuard()
