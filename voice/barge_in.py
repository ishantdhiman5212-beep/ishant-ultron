"""
Project Ultron OMEGA-SPEC v5.0 - <15ms Hardware Barge-In & Cancellation Engine
Provides atomic epoch-based `CancellationToken`, acoustic echo-tail guard, and
instantaneous WASAPI output buffer flush (<15ms) across both Ultron and Ai Hoshino.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Callable, List, Optional

from core.event_bus import EventPriority, event_bus
from core.state_store import state_store
from core.telemetry import telemetry
from voice.audio_io import audio_io

logger = logging.getLogger("Ultron.BargeIn")


class CancellationToken:
    """Epoch-pinned cancellation token checked by streaming TTS & LLM generators."""

    def __init__(self, controller: "BargeInController", epoch: int) -> None:
        self._controller = controller
        self.epoch = epoch

    @property
    def is_cancelled(self) -> bool:
        return self.epoch != self._controller.current_epoch


class BargeInController:
    """Coordinates instant (<15ms) hardware buffer flush & pipeline cancellation."""

    _instance: Optional["BargeInController"] = None
    _lock = threading.Lock()

    def __new__(cls) -> "BargeInController":
        with cls._lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._initialized = False
            return cls._instance

    def __init__(self) -> None:
        if getattr(self, "_initialized", False):
            return
        self._epoch_lock = threading.Lock()
        self._epoch: int = 1
        self._barge_in_count: int = 0
        self._echo_guard_sec: float = 0.20
        self._hooks: List[Callable[[int], None]] = []
        self._initialized = True

    @property
    def current_epoch(self) -> int:
        with self._epoch_lock:
            return self._epoch

    def new_token(self) -> CancellationToken:
        """Creates a CancellationToken bound to the active turn epoch."""
        return CancellationToken(self, self.current_epoch)

    def register_abort_hook(self, fn: Callable[[int], None]) -> None:
        """Registers external abort hooks (e.g., Legacy TTS stop, Orchestrator interrupt)."""
        if fn not in self._hooks:
            self._hooks.append(fn)

    def is_in_echo_guard(self) -> bool:
        """True during 500ms post-TTS reverb lockout window to prevent speaker tail re-triggering."""
        from voice.pcm_ring_buffer import pcm_ring_buffer

        if audio_io.is_playing or pcm_ring_buffer.is_playing:
            return False
        if time.monotonic() < pcm_ring_buffer.mic_reverb_lockout_until:
            return True
        elapsed = time.monotonic() - audio_io.last_tts_end_ts
        return 0.0 <= elapsed < self._echo_guard_sec

    def trigger_barge_in(self, reason: str = "user_voice_interrupt") -> float:
        """
        Executes full <15ms barge-in:
        1. Increments atomic speech/action epoch (cancels active tokens immediately)
        2. Flushes hardware WASAPI playback stream
        3. Fires registered LLM/TTS hooks
        4. Publishes EMERGENCY `voice/barge_in` event
        Returns total wall-clock flush latency in milliseconds.
        """
        t0 = time.perf_counter_ns()
        with self._epoch_lock:
            self._epoch += 1
            new_epoch = self._epoch
            self._barge_in_count += 1
            count = self._barge_in_count

        audio_io.flush_output_stream()
        try:
            from voice.pcm_ring_buffer import pcm_ring_player
            pcm_ring_player.ring.clear()
        except Exception:
            pass

        for hook in list(self._hooks):
            try:
                hook(new_epoch)
            except Exception as exc:
                logger.debug("Barge-in hook error: %s", exc)

        elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        telemetry.record_ms("barge_in_ms", elapsed_ms)
        state_store.update_audio(
            is_speaking=False,
            barge_in_count=count,
            last_barge_in_ms=round(elapsed_ms, 3),
        )
        event_bus.publish(
            topic="voice/barge_in",
            payload={"epoch": new_epoch, "latency_ms": round(elapsed_ms, 3), "reason": reason},
            priority=EventPriority.EMERGENCY,
            source="barge_in",
        )
        logger.info("Barge-in executed in %.2f ms (epoch=%d, reason=%s).", elapsed_ms, new_epoch, reason)
        return elapsed_ms


barge_in_controller = BargeInController()
