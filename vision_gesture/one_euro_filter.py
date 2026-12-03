"""
Project Ultron OMEGA-SPEC v5.0 - Vectorized 3D One-Euro Filter + 120Hz Taylor Dead-Reckoning
Implements Casiez et al. (CHI 2012) speed-adaptive low-pass filtering vectorized over `(x, y, z)`
with confidence weighting (`min_cutoff=0.85`, `beta=0.045`) and exponential-decay velocity coasting.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np


class VectorOneEuroFilter:
    """Vectorized 3D `(x, y, z)` 1€ Filter minimizing jitter with confidence gating and Taylor dead-reckoning."""

    def __init__(
        self,
        freq: float = 60.0,
        min_cutoff: float = 0.85,
        beta: float = 0.045,
        d_cutoff: float = 1.0,
        dims: int = 3,
    ) -> None:
        self.freq = float(freq)
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self.dims = int(dims)

        self._x_prev: Optional[np.ndarray] = None
        self._dx_prev: Optional[np.ndarray] = None
        self._t_prev: Optional[float] = None

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = None
        self._t_prev = None

    @staticmethod
    def _alpha(cutoff: np.ndarray | float, dt: float) -> np.ndarray | float:
        tau = 1.0 / (2.0 * math.pi * np.maximum(cutoff, 1e-6))
        return 1.0 / (1.0 + tau / max(dt, 1e-6))

    def filter(
        self,
        point: np.ndarray | list[float] | tuple[float, ...],
        timestamp: Optional[float] = None,
        confidence: float = 1.0,
    ) -> np.ndarray:
        """Filters a `(x, y, z)` vector with confidence-weighted bandwidth and returns smoothed `np.ndarray(float64)`."""
        x = np.asarray(point, dtype=np.float64).ravel()
        conf = max(0.05, min(1.0, float(confidence)))

        if self._x_prev is None:
            self._x_prev = x.copy()
            self._dx_prev = np.zeros_like(x)
            self._t_prev = timestamp
            return x.copy()

        if timestamp is not None and self._t_prev is not None:
            dt = max(1e-4, float(timestamp - self._t_prev))
        else:
            dt = 1.0 / max(1.0, self.freq)
        self._t_prev = timestamp

        dx = (x - self._x_prev) / dt
        alpha_d = self._alpha(self.d_cutoff * conf, dt)
        edx = alpha_d * dx + (1.0 - alpha_d) * self._dx_prev
        self._dx_prev = edx

        cutoff = (self.min_cutoff + self.beta * np.abs(edx)) * conf
        alpha = self._alpha(cutoff, dt)
        x_hat = alpha * x + (1.0 - alpha) * self._x_prev
        self._x_prev = x_hat
        return x_hat.copy()

    def predict(self, dt_ahead: float, decay_hz: float = 40.0) -> Optional[np.ndarray]:
        """120Hz Taylor dead-reckoning predictor: `p + v * dt * exp(-decay_hz * dt)`."""
        if self._x_prev is None or self._dx_prev is None:
            return None
        dt = max(0.0, float(dt_ahead))
        damp = math.exp(-float(decay_hz) * dt)
        return (self._x_prev + (self._dx_prev * dt * damp)).copy()
