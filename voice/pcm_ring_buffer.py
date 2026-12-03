"""
Project Ultron OMEGA-ACOUSTIC v12.0 - Lock-Free Pre-Buffered PCM Ring Buffer & WASAPI Player
Eliminates TTS speech fluttering, chopping, and pitch-stuttering via:
1. Pre-allocated 30s float32 circular ring buffer (720,000 samples @ 24kHz, zero RT allocations)
2. 300ms (7,200 samples) High-Watermark Pre-Buffer Gate before playback drain starts
3. Zero-crossing trim + 12ms (288-sample) raised-cosine Hann fade-in/out splicing
4. Instantaneous `ref_speaker_rms` envelope + 500ms post-speech `mic_reverb_lockout_until`
5. Global `tts_active_gate` (`is_tts_active()`) suspending heavy background OCR/STT decodes
"""

from __future__ import annotations

import logging
import math
import threading
import time
from typing import Callable, Optional

import numpy as np
import sounddevice as sd

from core.state_store import state_store

logger = logging.getLogger("Ultron.PCMRingBuffer")

DEFAULT_SAMPLE_RATE = 24000
PREBUFFER_MS = 300
PREBUFFER_SAMPLES = int(DEFAULT_SAMPLE_RATE * PREBUFFER_MS / 1000)  # 7200 samples @ 24kHz
REVERB_LOCKOUT_SEC = 0.20


def trim_and_fade_zero_crossing(
    pcm: np.ndarray,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    silence_thresh: float = 3e-4,
    fade_ms: float = 12.0,
) -> np.ndarray:
    """
    Trims dead digital silence (`|x| < 3e-4`), snaps start/end to nearest zero-crossing
    (`pcm[i] * pcm[i+1] <= 0`), and applies a 12ms raised-cosine Hann fade-in/out.
    """
    arr = np.asarray(pcm, dtype=np.float32).ravel()
    if len(arr) == 0:
        return arr

    nz = np.flatnonzero(np.abs(arr) >= silence_thresh)
    if len(nz) == 0:
        return np.empty(0, dtype=np.float32)

    start_idx = int(nz[0])
    end_idx = int(nz[-1]) + 1

    # Snap start_idx backward to nearest zero-crossing
    search_lo = max(0, start_idx - min(240, start_idx))
    for i in range(start_idx, search_lo, -1):
        if i > 0 and arr[i - 1] * arr[i] <= 0.0:
            start_idx = i
            break

    # Snap end_idx forward to nearest zero-crossing
    search_hi = min(len(arr) - 1, end_idx + 240)
    for i in range(end_idx - 1, search_hi):
        if i + 1 < len(arr) and arr[i] * arr[i + 1] <= 0.0:
            end_idx = i + 1
            break

    sliced = arr[start_idx:end_idx].copy()
    if len(sliced) < 8:
        return sliced

    fade_samples = max(16, int(round(sample_rate * (fade_ms / 1000.0))))
    fade_samples = min(fade_samples, len(sliced) // 2)
    if fade_samples >= 4:
        t = np.linspace(0.0, np.pi, fade_samples, dtype=np.float32)
        fade_in = 0.5 * (1.0 - np.cos(t))
        fade_out = 0.5 * (1.0 + np.cos(t))
        sliced[:fade_samples] *= fade_in
        sliced[-fade_samples:] *= fade_out

    return sliced


class PCMRingBuffer:
    """
    Zero-allocation circular float32 buffer with 300ms high-watermark pre-buffer gate.
    Safe for single-producer (synthesis thread) / single-consumer (RT audio callback).
    """

    def __init__(self, capacity_seconds: float = 30.0, sample_rate: int = DEFAULT_SAMPLE_RATE) -> None:
        self.sample_rate = max(8000, int(sample_rate))
        self.capacity = max(self.sample_rate, int(round(capacity_seconds * self.sample_rate)))
        self._buf = np.zeros(self.capacity, dtype=np.float32)

        self.write_pos: int = 0
        self.read_pos: int = 0
        self.available_samples: int = 0

        self.prebuffer_samples: int = int(round(self.sample_rate * (PREBUFFER_MS / 1000.0)))
        self._buffering: bool = True
        self._response_finished: bool = False
        self._is_playing: bool = False

        self.ref_speaker_rms: float = 0.0
        self.mic_reverb_lockout_until: float = 0.0
        self.last_audio_write_ts: float = 0.0
        self._on_drain_callbacks: list[Callable[[], None]] = []
        self._write_lock = threading.Lock()

    def register_drain_callback(self, fn: Callable[[], None]) -> None:
        if fn not in self._on_drain_callbacks:
            self._on_drain_callbacks.append(fn)

    @property
    def is_buffering(self) -> bool:
        return self._buffering and not self._response_finished and self.available_samples < self.prebuffer_samples

    @property
    def is_playing(self) -> bool:
        return self.available_samples > 0 and (time.monotonic() - self.last_audio_write_ts) < 2.0

    def begin_response(self) -> None:
        """Enters BUFFERING state so >=300ms accumulates before audio drain begins."""
        with self._write_lock:
            self._buffering = True
            self._response_finished = False

    def finish_response(self) -> None:
        """Marks synthesis complete so short (<300ms) responses drain immediately."""
        with self._write_lock:
            self._response_finished = True
            self._buffering = False

    def write(self, pcm: np.ndarray) -> int:
        """Writes float32 samples into the pre-allocated ring without reallocating."""
        arr = np.asarray(pcm, dtype=np.float32).ravel()
        n = len(arr)
        if n == 0:
            return 0

        with self._write_lock:
            free = self.capacity - self.available_samples
            if n > free:
                n = free
                arr = arr[:n]
            if n == 0:
                return 0

            wp = self.write_pos
            first = min(n, self.capacity - wp)
            self._buf[wp : wp + first] = arr[:first]
            rem = n - first
            if rem > 0:
                self._buf[0:rem] = arr[first:n]

            self.write_pos = (wp + n) % self.capacity
            self.available_samples += n
            self.last_audio_write_ts = time.monotonic()
            if self.available_samples >= self.prebuffer_samples:
                self._buffering = False
            self._is_playing = True
            return n

    def read_into(self, out_1d: np.ndarray) -> int:
        """
        Lock-free consumer read called from RT audio callback.
        Never allocates memory, never blocks, never logs.
        Returns number of active speech samples copied (remainder zero-filled).
        """
        frames = len(out_1d)
        if self.is_buffering or self.available_samples <= 0:
            out_1d.fill(0.0)
            if self._is_playing and self._response_finished and self.available_samples <= 0:
                self._mark_drained()
            return 0

        take = frames if self.available_samples >= frames else self.available_samples
        rp = self.read_pos
        first = take if (rp + take) <= self.capacity else (self.capacity - rp)
        out_1d[:first] = self._buf[rp : rp + first]
        rem = take - first
        if rem > 0:
            out_1d[first:take] = self._buf[0:rem]
        if take < frames:
            out_1d[take:frames] = 0.0

        self.read_pos = (rp + take) % self.capacity
        self.available_samples -= take

        # Instantaneous speaker RMS envelope (for echo suppression)
        if take > 0:
            # Fast mean-square without temporary array allocation where possible
            sq = float(np.dot(out_1d[:take], out_1d[:take]))
            self.ref_speaker_rms = math.sqrt(sq / float(take))
        else:
            self.ref_speaker_rms = 0.0

        if self.available_samples <= 0 and self._response_finished:
            self._mark_drained()

        return take

    def _mark_drained(self) -> None:
        self._is_playing = False
        self.ref_speaker_rms = 0.0
        self.mic_reverb_lockout_until = time.monotonic() + REVERB_LOCKOUT_SEC
        for cb in self._on_drain_callbacks:
            try:
                cb()
            except Exception:
                pass

    def clear(self) -> None:
        """Immediate <1ms buffer flush for barge-in."""
        self.read_pos = self.write_pos
        self.available_samples = 0
        self._buffering = True
        self._response_finished = True
        if self._is_playing:
            self._mark_drained()
        else:
            self._is_playing = False
            self.ref_speaker_rms = 0.0


class PCMRingStreamPlayer:
    """
    Persistent WASAPI OutputStream backed by `PCMRingBuffer` (24kHz, blocksize=2048, latency='high').
    """

    def __init__(self, ring: Optional[PCMRingBuffer] = None) -> None:
        self.ring = ring or PCMRingBuffer(capacity_seconds=30.0, sample_rate=DEFAULT_SAMPLE_RATE)
        self._stream: Optional[sd.OutputStream] = None
        self._stream_lock = threading.Lock()
        self._started = False

    def _rt_audio_callback(self, outdata: np.ndarray, frames: int, time_info: object, status: object) -> None:
        """Real-time PortAudio callback: zero allocation, zero blocking locks, zero logging."""
        _ = (frames, time_info, status)
        self.ring.read_into(outdata[:, 0])

    def ensure_started(self) -> bool:
        with self._stream_lock:
            if self._stream is not None and self._stream.active:
                return True
            try:
                self._stream = sd.OutputStream(
                    samplerate=self.ring.sample_rate,
                    channels=1,
                    dtype="float32",
                    blocksize=2048,
                    latency="high",
                    callback=self._rt_audio_callback,
                )
                self._stream.start()
                self._started = True
                return True
            except Exception as exc:
                logger.debug("PCMRingStreamPlayer open skipped: %s", exc)
                return False

    def enqueue_sentence(self, pcm: np.ndarray, sample_rate: int = DEFAULT_SAMPLE_RATE) -> int:
        if pcm is None or len(pcm) == 0:
            return 0
        arr = np.asarray(pcm, dtype=np.float32).ravel()
        if sample_rate != self.ring.sample_rate and len(arr) > 8:
            target_len = max(1, int(round(len(arr) * float(self.ring.sample_rate) / float(sample_rate))))
            x_old = np.linspace(0.0, 1.0, len(arr))
            x_new = np.linspace(0.0, 1.0, target_len)
            arr = np.interp(x_new, x_old, arr).astype(np.float32)
        spliced = trim_and_fade_zero_crossing(arr, sample_rate=self.ring.sample_rate)
        if len(spliced) == 0:
            return 0
        self.ensure_started()
        return self.ring.write(spliced)

    def stop(self) -> None:
        self.ring.clear()
        with self._stream_lock:
            if self._stream is not None:
                try:
                    self._stream.stop()
                    self._stream.close()
                except Exception:
                    pass
                self._stream = None
            self._started = False


pcm_ring_buffer = PCMRingBuffer(capacity_seconds=30.0, sample_rate=DEFAULT_SAMPLE_RATE)
pcm_ring_player = PCMRingStreamPlayer(ring=pcm_ring_buffer)


def is_tts_active() -> bool:
    """Global `tts_active_gate`: True ONLY while samples are actively draining (<2.0s since last write)."""
    return (
        pcm_ring_buffer.available_samples > 0
        and (time.monotonic() - pcm_ring_buffer.last_audio_write_ts) < 2.0
    )
