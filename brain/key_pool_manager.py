"""
Project Ultron OMEGA-SPEC v5.0 - Hydra Dual-Key Pool Manager
Manages 2x Groq API keys and 2x Google Gemini API keys with:
- Token-bucket rate limiting per key slot
- Latency EMA tracking (prefers fastest healthy key)
- 60-second HTTP-429 circuit breaker quarantine with instant failover
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from core.config import settings

logger = logging.getLogger("Ultron.KeyPoolManager")


@dataclass
class KeySlot:
    """State of a single API key inside a provider pool with Contextual Bandit + TTFT tracking."""

    provider: str
    slot_id: str
    api_key: str
    capacity: float = 30.0
    tokens: float = 30.0
    refill_per_sec: float = 0.5
    last_refill_ts: float = field(default_factory=time.monotonic)
    last_used_ts: float = 0.0
    ema_latency_ms: float = 350.0
    ema_ttft_ms: float = 180.0
    quarantine_until: float = 0.0
    success_count: int = 0
    error_429_count: int = 0
    consecutive_429: int = 0
    consecutive_errors: int = 0
    bandit_ttft_ms: Dict[str, float] = field(default_factory=dict)

    def refill(self, now: Optional[float] = None) -> None:
        t = time.monotonic() if now is None else now
        dt = max(0.0, t - self.last_refill_ts)
        if dt > 0.0:
            self.tokens = min(self.capacity, self.tokens + dt * self.refill_per_sec)
            self.last_refill_ts = t

    def is_healthy(self, now: Optional[float] = None) -> bool:
        t = time.monotonic() if now is None else now
        self.refill(t)
        return t >= self.quarantine_until and self.tokens >= 1.0

    def remaining_quarantine_sec(self, now: Optional[float] = None) -> float:
        t = time.monotonic() if now is None else now
        return max(0.0, self.quarantine_until - t)

    def selection_score(self, now: float, rr_bonus: float = 0.0, task_profile: str = "DEFAULT") -> float:
        """
        Contextual Bandit + Multi-factor key score (lower = better):
        - Normalized EMA latency (`ema_latency_ms / 100.0`) + profile-specific `ema_ttft_ms`
        - Token headroom bonus (`-2.0 * (tokens / capacity)`)
        - Consecutive error & 429 penalty
        - Anti-starvation freshness bonus if unused for >30s
        """
        prof = (task_profile or "DEFAULT").upper()
        prof_ttft = float(self.bandit_ttft_ms.get(prof, self.ema_ttft_ms))
        latency_term = (self.ema_latency_ms / 100.0) + (prof_ttft / 180.0)
        token_ratio = self.tokens / max(1.0, self.capacity)
        token_bonus = -2.0 * token_ratio
        penalty = (self.consecutive_errors * 12.0) + (self.consecutive_429 * 6.0) + (self.error_429_count * 0.5)
        idle_sec = max(0.0, now - self.last_used_ts) if self.last_used_ts > 0.0 else 35.0
        freshness_bonus = -1.2 if idle_sec >= 30.0 else 0.0
        return latency_term + token_bonus + penalty + freshness_bonus + rr_bonus


class KeyPoolManager:
    """Thread-safe dual-key rotator, token-bucket governor, and 60s 429 circuit breaker."""

    _instance: Optional["KeyPoolManager"] = None
    _lock = threading.Lock()

    def __new__(cls) -> "KeyPoolManager":
        with cls._lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._initialized = False
            return cls._instance

    def __init__(self) -> None:
        if getattr(self, "_initialized", False):
            return
        self._pool_lock = threading.RLock()
        self._pools: Dict[str, List[KeySlot]] = {"groq": [], "google": []}
        self._rr_cursor: Dict[str, int] = {"groq": 0, "google": 0}
        self.reload_from_settings()
        self._initialized = True

    def reload_from_settings(self) -> None:
        """Reloads Groq and Google dual-key pools from `core.config.settings`."""
        with self._pool_lock:
            groq_keys = settings.get_groq_keys()
            google_keys = settings.get_google_keys()
            self._pools["groq"] = [
                KeySlot(provider="groq", slot_id=f"groq_{i + 1}", api_key=k, capacity=30.0, tokens=30.0, refill_per_sec=0.5)
                for i, k in enumerate(groq_keys)
            ]
            self._pools["google"] = [
                KeySlot(provider="google", slot_id=f"google_{i + 1}", api_key=k, capacity=30.0, tokens=30.0, refill_per_sec=0.5)
                for i, k in enumerate(google_keys)
            ]
            self._rr_cursor = {"groq": 0, "google": 0}

    def configure_keys(self, groq_keys: Optional[List[str]] = None, google_keys: Optional[List[str]] = None) -> None:
        """Explicitly configures key pools (useful for runtime updates and deterministic tests)."""
        with self._pool_lock:
            if groq_keys is not None:
                self._pools["groq"] = [
                    KeySlot(provider="groq", slot_id=f"groq_{i + 1}", api_key=k, capacity=30.0, tokens=30.0, refill_per_sec=0.5)
                    for i, k in enumerate(groq_keys)
                    if k
                ]
                self._rr_cursor["groq"] = 0
            if google_keys is not None:
                self._pools["google"] = [
                    KeySlot(provider="google", slot_id=f"google_{i + 1}", api_key=k, capacity=30.0, tokens=30.0, refill_per_sec=0.5)
                    for i, k in enumerate(google_keys)
                    if k
                ]
                self._rr_cursor["google"] = 0

    def acquire_key(self, provider: str, task_profile: str = "DEFAULT") -> Optional[KeySlot]:
        """
        Acquires the best available healthy key slot using round-robin rotation
        weighted by contextual bandit latency EMA, consuming 1 token from its bucket.
        Returns None if all keys for `provider` are quarantined or exhausted.
        """
        with self._pool_lock:
            slots = self._pools.get(provider, [])
            if not slots:
                return None
            now = time.monotonic()
            healthy = [s for s in slots if s.is_healthy(now)]
            if not healthy:
                return None

            n = len(slots)
            start = self._rr_cursor.get(provider, 0) % n
            ordered: List[KeySlot] = [slots[(start + i) % n] for i in range(n) if slots[(start + i) % n].is_healthy(now)]
            chosen = min(
                ordered,
                key=lambda s: s.selection_score(now, rr_bonus=(-0.35 if s == ordered[0] else 0.0), task_profile=task_profile),
            )
            chosen.tokens = max(0.0, chosen.tokens - 1.0)
            chosen.last_used_ts = now
            self._rr_cursor[provider] = (slots.index(chosen) + 1) % n
            return chosen

    def acquire_top_pair(self, provider: str, task_profile: str = "DEFAULT") -> List[KeySlot]:
        """Returns up to top-2 healthy ranked slots for speculative SSE hedging."""
        with self._pool_lock:
            slots = self._pools.get(provider, [])
            if not slots:
                return []
            now = time.monotonic()
            healthy = [s for s in slots if s.is_healthy(now)]
            if not healthy:
                return []
            ranked = sorted(
                healthy,
                key=lambda s: s.selection_score(now, task_profile=task_profile),
            )[:2]
            for s in ranked:
                s.tokens = max(0.0, s.tokens - 1.0)
                s.last_used_ts = now
            return ranked

    def record_ttft(self, provider: str, slot_id: str, ttft_ms: float, *, task_profile: str = "DEFAULT") -> None:
        """Records Time-To-First-Token EMA globally and per contextual task profile."""
        val = max(5.0, float(ttft_ms))
        prof = (task_profile or "DEFAULT").upper()
        with self._pool_lock:
            for slot in self._pools.get(provider, []):
                if slot.slot_id == slot_id:
                    slot.ema_ttft_ms = round(0.7 * slot.ema_ttft_ms + 0.3 * val, 2)
                    prev_p = float(slot.bandit_ttft_ms.get(prof, slot.ema_ttft_ms))
                    slot.bandit_ttft_ms[prof] = round(0.65 * prev_p + 0.35 * val, 2)
                    break

    def record_success(self, provider: str, slot_id: str, latency_ms: float, *, task_profile: str = "DEFAULT") -> None:
        """Updates EMA latency, resets error streaks, and increments success counter."""
        with self._pool_lock:
            for slot in self._pools.get(provider, []):
                if slot.slot_id == slot_id:
                    slot.ema_latency_ms = round(0.7 * slot.ema_latency_ms + 0.3 * max(1.0, latency_ms), 2)
                    slot.success_count += 1
                    slot.consecutive_429 = 0
                    slot.consecutive_errors = 0
                    break

    def record_rate_limit(self, provider: str, slot_id: str, cooldown_sec: float = 60.0) -> None:
        """Trips exponential-backoff HTTP-429 circuit breaker on the specified key slot."""
        with self._pool_lock:
            now = time.monotonic()
            for slot in self._pools.get(provider, []):
                if slot.slot_id == slot_id:
                    slot.consecutive_429 += 1
                    eff_cooldown = min(300.0, float(cooldown_sec) * (2 ** min(3, slot.consecutive_429 - 1)))
                    slot.quarantine_until = now + eff_cooldown
                    slot.error_429_count += 1
                    logger.warning(
                        "Circuit breaker tripped for %s (%s): quarantined for %.0fs (429 count=%d).",
                        provider,
                        slot_id,
                        eff_cooldown,
                        slot.error_429_count,
                    )
                    break

    def record_error(self, provider: str, slot_id: str, auth_error: bool = False) -> None:
        """Records non-429 API error; quarantines invalid auth keys (300s) or repeated failures (15s)."""
        with self._pool_lock:
            now = time.monotonic()
            for slot in self._pools.get(provider, []):
                if slot.slot_id == slot_id:
                    slot.consecutive_errors += 1
                    if auth_error:
                        slot.quarantine_until = now + 300.0
                    elif slot.consecutive_errors >= 2:
                        slot.quarantine_until = now + 15.0
                    break

    def has_healthy_key(self, provider: str) -> bool:
        with self._pool_lock:
            now = time.monotonic()
            return any(s.is_healthy(now) for s in self._pools.get(provider, []))

    def get_pool_status(self) -> Dict[str, List[Dict[str, object]]]:
        """Returns diagnostic status of every key slot across Groq & Google pools."""
        with self._pool_lock:
            now = time.monotonic()
            out: Dict[str, List[Dict[str, object]]] = {}
            for prov, slots in self._pools.items():
                out[prov] = [
                    {
                        "slot_id": s.slot_id,
                        "healthy": s.is_healthy(now),
                        "tokens": round(s.tokens, 2),
                        "ema_latency_ms": s.ema_latency_ms,
                        "quarantine_remaining_sec": round(s.remaining_quarantine_sec(now), 1),
                        "success_count": s.success_count,
                        "error_429_count": s.error_429_count,
                    }
                    for s in slots
                ]
            return out


key_pool_manager = KeyPoolManager()
