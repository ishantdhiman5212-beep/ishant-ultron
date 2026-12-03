"""
Project Ultron OMEGA-HYBRID-MEMORY v14.0 - Hot System-RAM TTS Confirmation Cache
Bounded 25 MB OrderedDict LRU cache of pre-synthesized float32 PCM arrays for short
spoken confirmations (<= 6 words), keyed by `(normalized_text, persona_mode)`.
Delivers <0.5 ms lookup latency in 16GB DDR5 System RAM with 0 MB GPU VRAM.
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from typing import Optional, Tuple

import numpy as np


class RAMTTSCache:
    """Thread-safe bounded LRU cache (<= 25 MB) for short float32 PCM voice confirmations."""

    MAX_WORDS: int = 6
    DEFAULT_MAX_BYTES: int = 25 * 1024 * 1024  # 25 MB

    __slots__ = ("max_bytes", "_lock", "_lru", "_total_bytes", "hits", "misses")

    def __init__(self, max_bytes: int = DEFAULT_MAX_BYTES) -> None:
        self.max_bytes = max(1024, int(max_bytes))
        self._lock = threading.Lock()
        self._lru: OrderedDict[Tuple[str, str], Tuple[int, np.ndarray, int]] = OrderedDict()
        self._total_bytes: int = 0
        self.hits: int = 0
        self.misses: int = 0

    @staticmethod
    def _normalize_text(text: str) -> str:
        return " ".join((text or "").strip().lower().split())

    @classmethod
    def is_eligible(cls, text: str) -> bool:
        """Only short confirmations (<= 6 words) are kept hot in the 25 MB RAM TTS cache."""
        norm = cls._normalize_text(text)
        if not norm:
            return False
        return len(norm.split()) <= cls.MAX_WORDS

    def get(self, text: str, persona_mode: str = "ultron") -> Optional[Tuple[int, np.ndarray]]:
        """Looks up `(sample_rate, pcm_float32)` in <0.5 ms; returns None on miss."""
        norm = self._normalize_text(text)
        if not norm or len(norm.split()) > self.MAX_WORDS:
            return None
        key = (norm, (persona_mode or "ultron").strip().lower())
        with self._lock:
            item = self._lru.get(key)
            if item is None:
                self.misses += 1
                return None
            self._lru.move_to_end(key, last=True)
            self.hits += 1
            return (item[0], item[1])

    def put(
        self,
        text: str,
        persona_mode: str,
        sample_rate: int,
        pcm: np.ndarray,
    ) -> bool:
        """Stores a short confirmation PCM buffer, evicting oldest entries above 25 MB."""
        if pcm is None or len(pcm) == 0 or not self.is_eligible(text):
            return False
        arr = np.asarray(pcm, dtype=np.float32)
        nbytes = int(arr.nbytes)
        if nbytes > self.max_bytes:
            return False

        norm = self._normalize_text(text)
        key = (norm, (persona_mode or "ultron").strip().lower())

        with self._lock:
            existing = self._lru.pop(key, None)
            if existing is not None:
                self._total_bytes -= existing[2]

            while self._lru and (self._total_bytes + nbytes) > self.max_bytes:
                _, evicted = self._lru.popitem(last=False)
                self._total_bytes -= evicted[2]

            self._lru[key] = (int(sample_rate), arr, nbytes)
            self._total_bytes += nbytes
        return True

    @property
    def total_bytes(self) -> int:
        with self._lock:
            return self._total_bytes

    def size(self) -> int:
        with self._lock:
            return len(self._lru)

    def clear(self) -> None:
        with self._lock:
            self._lru.clear()
            self._total_bytes = 0
            self.hits = 0
            self.misses = 0


ram_tts_cache = RAMTTSCache()
