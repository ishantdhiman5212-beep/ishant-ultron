"""
Project Ultron OMEGA-SPEC v5.0 - Nanosecond Stage Latency Profiler
Tracks deterministic P50 / P95 / P99 stage latencies across VAD, STT, Phonetics,
Brain Arbitration, Win32 Input, and Screen SoM using `time.perf_counter_ns()`.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import defaultdict, deque
from contextlib import contextmanager
from typing import Deque, Dict, Iterator, Optional

import numpy as np

logger = logging.getLogger("Ultron.Telemetry")


class StageTelemetry:
    """Thread-safe nanosecond profiler with rolling P50/P95/P99 histograms."""

    _instance: Optional["StageTelemetry"] = None
    _lock = threading.Lock()

    def __new__(cls) -> "StageTelemetry":
        with cls._lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._initialized = False
            return cls._instance

    def __init__(self, window_size: int = 256) -> None:
        if getattr(self, "_initialized", False):
            return
        self._window_size = max(16, int(window_size))
        self._samples_ns: Dict[str, Deque[int]] = defaultdict(lambda: deque(maxlen=self._window_size))
        self._counts: Dict[str, int] = defaultdict(int)
        self._data_lock = threading.Lock()
        self._initialized = True

    def record_ns(self, stage: str, elapsed_ns: int) -> None:
        """Records a nanosecond timing measurement for a pipeline stage."""
        val = max(0, int(elapsed_ns))
        with self._data_lock:
            self._samples_ns[stage].append(val)
            self._counts[stage] += 1

    def record_ms(self, stage: str, elapsed_ms: float) -> None:
        """Records a millisecond timing measurement."""
        self.record_ns(stage, int(max(0.0, elapsed_ms) * 1_000_000.0))

    @contextmanager
    def measure(self, stage: str) -> Iterator[None]:
        """Context manager measuring execution latency of a block in nanoseconds."""
        t0 = time.perf_counter_ns()
        try:
            yield
        finally:
            self.record_ns(stage, time.perf_counter_ns() - t0)

    def get_stage_metrics(self, stage: str) -> Dict[str, float]:
        """Returns count, last_ms, p50_ms, p95_ms, p99_ms for a specific stage."""
        with self._data_lock:
            buf = list(self._samples_ns.get(stage, ()))
            total = int(self._counts.get(stage, 0))
        if not buf:
            return {"count": 0.0, "last_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0}
        arr_ms = np.asarray(buf, dtype=np.float64) / 1_000_000.0
        return {
            "count": float(total),
            "last_ms": round(float(arr_ms[-1]), 3),
            "p50_ms": round(float(np.percentile(arr_ms, 50)), 3),
            "p95_ms": round(float(np.percentile(arr_ms, 95)), 3),
            "p99_ms": round(float(np.percentile(arr_ms, 99)), 3),
        }

    def get_summary(self) -> Dict[str, Dict[str, float]]:
        """Returns rolling percentile summary across all instrumented stages."""
        with self._data_lock:
            stages = list(self._samples_ns.keys())
        return {stage: self.get_stage_metrics(stage) for stage in sorted(stages)}

    def reset(self) -> None:
        """Clears all collected telemetry samples."""
        with self._data_lock:
            self._samples_ns.clear()
            self._counts.clear()


telemetry = StageTelemetry()
