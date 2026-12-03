"""
Project Ultron OMEGA-SPEC v5.0 - PortAudio WASAPI Full-Duplex Audio I/O
Provides:
- Non-blocking PortAudio WASAPI Input/Output callback streams (16kHz mono input, 24kHz/device output)
- 510ms+ lock-free shared-memory pre-roll ring buffer (`ShmAudioRingBuffer`)
- <15ms hardware output buffer abort/flush for instant vocal barge-in
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from collections import deque
from typing import Callable, Deque, Optional

import numpy as np
import sounddevice as sd

from core.config import settings
from core.shm_bridge import ShmAudioRingBuffer
from core.state_store import state_store
from core.telemetry import telemetry

logger = logging.getLogger("Ultron.AudioIO")


class AudioIOEngine:
    """Full-duplex WASAPI audio engine with lock-free 510ms pre-roll ring buffer."""

    _instance: Optional["AudioIOEngine"] = None
    _lock = threading.Lock()

    def __new__(cls) -> "AudioIOEngine":
        with cls._lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._initialized = False
            return cls._instance

    def __init__(self) -> None:
        if getattr(self, "_initialized", False):
            return

        self.input_sample_rate: int = settings.AUDIO_SAMPLE_RATE
        self.frame_samples: int = int(self.input_sample_rate * settings.SILERO_FRAME_MS / 1000)  # 480 samples @ 30ms
        self.preroll_ms: float = float(settings.PREROLL_MS)  # 510ms

        self._ring: Optional[ShmAudioRingBuffer] = None
        self._ensure_ring_buffer()

        self._input_stream: Optional[sd.InputStream] = None
        self._output_stream: Optional[sd.OutputStream] = None
        self._input_callback: Optional[Callable[[np.ndarray], None]] = None
        self._input_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=256)

        self._out_lock = threading.Lock()
        self._out_chunks: Deque[np.ndarray] = deque()
        self._out_head: int = 0
        self._out_sample_rate: int = 24000
        self._is_playing: bool = False
        self._output_epoch: int = 0
        self._last_tts_end_ts: float = 0.0
        self._current_output_rms: float = 0.0
        self._running: bool = False
        self._initialized = True

    def _ensure_ring_buffer(self) -> ShmAudioRingBuffer:
        if self._ring is None:
            self._ring = ShmAudioRingBuffer(
                sample_rate=self.input_sample_rate,
                capacity_seconds=4.0,
                create=True,
            )
        return self._ring

    @staticmethod
    def _find_wasapi_hostapi_index() -> Optional[int]:
        try:
            hostapis = sd.query_hostapis()
            for idx, api in enumerate(hostapis):
                if "wasapi" in str(api.get("name", "")).lower():
                    return idx
        except Exception:
            pass
        return None

    def _resolve_device_index(self, kind: str) -> Optional[int]:
        wasapi_idx = self._find_wasapi_hostapi_index()
        try:
            devices = sd.query_devices()
            if wasapi_idx is not None:
                api_info = sd.query_hostapis(wasapi_idx)
                default_key = "default_input_device" if kind == "input" else "default_output_device"
                dev_idx = api_info.get(default_key, -1)
                if isinstance(dev_idx, int) and dev_idx >= 0:
                    return dev_idx
                for idx, dev in enumerate(devices):
                    if dev.get("hostapi") == wasapi_idx:
                        chan_key = "max_input_channels" if kind == "input" else "max_output_channels"
                        if int(dev.get(chan_key, 0)) > 0:
                            return idx
        except Exception:
            pass
        return None

    def start_input(self, frame_callback: Optional[Callable[[np.ndarray], None]] = None) -> bool:
        """Starts the PortAudio WASAPI input callback stream."""
        self._input_callback = frame_callback
        if self._running and self._input_stream is not None:
            return True
        self._ensure_ring_buffer()
        dev_idx = self._resolve_device_index("input")
        try:
            self._input_stream = sd.InputStream(
                samplerate=self.input_sample_rate,
                blocksize=self.frame_samples,
                device=dev_idx,
                channels=1,
                dtype="float32",
                latency="low",
                callback=self._on_input_audio,
            )
            self._input_stream.start()
            self._running = True
            state_store.update_audio(is_listening=True)
            logger.info("WASAPI AudioIO InputStream started (sr=%d, block=%d, dev=%s).", self.input_sample_rate, self.frame_samples, dev_idx)
            return True
        except Exception as exc:
            logger.warning("InputStream open skipped (%s); running in push-frame mode.", exc)
            self._running = True
            return False

    def stop_input(self) -> None:
        """Stops the WASAPI input stream cleanly."""
        self._running = False
        if self._input_stream is not None:
            try:
                self._input_stream.stop()
                self._input_stream.close()
            except Exception:
                pass
            self._input_stream = None
        state_store.update_audio(is_listening=False)

    def _on_input_audio(self, indata: np.ndarray, frames: int, time_info: object, status: object) -> None:
        _ = (frames, time_info, status)
        chunk = np.asarray(indata[:, 0] if indata.ndim > 1 else indata, dtype=np.float32).copy()
        self.push_input_frame(chunk)

    def push_input_frame(self, chunk: np.ndarray) -> None:
        """
        Pushes a 16kHz float32 audio frame into the lock-free 510ms pre-roll ring buffer
        and invokes any registered consumer callback.
        """
        arr = np.asarray(chunk, dtype=np.float32).ravel()
        if len(arr) == 0:
            return
        ring = self._ensure_ring_buffer()
        ring.write(arr)
        try:
            self._input_queue.put_nowait(arr)
        except queue.Full:
            try:
                _ = self._input_queue.get_nowait()
                self._input_queue.put_nowait(arr)
            except Exception:
                pass
        if self._input_callback is not None:
            try:
                self._input_callback(arr)
            except Exception as exc:
                logger.debug("AudioIO frame callback error: %s", exc)

    def get_preroll_audio(self, ms: Optional[float] = None) -> np.ndarray:
        """Returns the exact pre-roll audio slice (default 510ms) from lock-free SHM."""
        ring = self._ensure_ring_buffer()
        target_ms = self.preroll_ms if ms is None else float(ms)
        return ring.read_last_ms(target_ms)

    def clear_preroll(self) -> None:
        """Clears the pre-roll ring buffer."""
        if self._ring is not None:
            self._ring.clear()

    # =========================================================================
    # OUTPUT STREAM & <15ms HARDWARE BARGE-IN FLUSH
    # =========================================================================
    def _ensure_output_stream(self, sample_rate: int = 24000) -> bool:
        with self._out_lock:
            if self._output_stream is not None and self._out_sample_rate == sample_rate:
                if not self._output_stream.active:
                    try:
                        self._output_stream.start()
                    except Exception:
                        pass
                return True
            if self._output_stream is not None:
                try:
                    self._output_stream.stop()
                    self._output_stream.close()
                except Exception:
                    pass
                self._output_stream = None

            dev_idx = self._resolve_device_index("output")
            try:
                self._out_sample_rate = int(sample_rate)
                self._output_stream = sd.OutputStream(
                    samplerate=self._out_sample_rate,
                    channels=1,
                    dtype="float32",
                    device=dev_idx,
                    blocksize=480,
                    latency="low",
                    callback=self._on_output_audio,
                )
                self._output_stream.start()
                return True
            except Exception as exc:
                logger.debug("WASAPI OutputStream open skipped: %s", exc)
                return False

    def _on_output_audio(self, outdata: np.ndarray, frames: int, time_info: object, status: object) -> None:
        _ = (time_info, status)
        buf = np.zeros(frames, dtype=np.float32)
        filled = 0
        with self._out_lock:
            while filled < frames and self._out_chunks:
                head_chunk = self._out_chunks[0]
                avail = len(head_chunk) - self._out_head
                need = frames - filled
                take = min(avail, need)
                buf[filled : filled + take] = head_chunk[self._out_head : self._out_head + take]
                filled += take
                self._out_head += take
                if self._out_head >= len(head_chunk):
                    self._out_chunks.popleft()
                    self._out_head = 0
            if not self._out_chunks and filled == 0:
                if self._is_playing:
                    self._is_playing = False
                    self._last_tts_end_ts = time.monotonic()
                self._current_output_rms = 0.0
            else:
                self._current_output_rms = float(np.sqrt(np.mean(buf * buf)))
        outdata[:, 0] = buf

    def enqueue_output_pcm(self, pcm: np.ndarray, sample_rate: int = 24000, epoch: Optional[int] = None) -> bool:
        """Queues float32 PCM audio for double-buffered non-blocking playback."""
        arr = np.asarray(pcm, dtype=np.float32).ravel()
        if len(arr) == 0:
            return False
        if epoch is not None and epoch != self._output_epoch:
            return False
        opened = self._ensure_output_stream(sample_rate=sample_rate)
        with self._out_lock:
            if epoch is not None and epoch != self._output_epoch:
                return False
            self._out_chunks.append(arr)
            self._is_playing = True
        state_store.update_audio(is_speaking=True)
        return opened

    def flush_output_stream(self) -> float:
        """
        Immediately aborts and flushes hardware WASAPI playback buffers (<15ms).
        Returns measured flush latency in milliseconds.
        """
        t0 = time.perf_counter_ns()
        with self._out_lock:
            self._output_epoch += 1
            self._out_chunks.clear()
            self._out_head = 0
            self._is_playing = False
            self._current_output_rms = 0.0
            self._last_tts_end_ts = time.monotonic()
            stream = self._output_stream

        if stream is not None:
            try:
                stream.abort(ignore_errors=True)
            except Exception:
                pass
            try:
                stream.start()
            except Exception:
                pass

        try:
            sd.stop()
        except Exception:
            pass

        elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        telemetry.record_ms("audio_flush_ms", elapsed_ms)
        state_store.update_audio(is_speaking=False, last_barge_in_ms=round(elapsed_ms, 3))
        return elapsed_ms

    @property
    def is_playing(self) -> bool:
        with self._out_lock:
            return self._is_playing or bool(self._out_chunks)

    @property
    def output_epoch(self) -> int:
        with self._out_lock:
            return self._output_epoch

    @property
    def last_tts_end_ts(self) -> float:
        return self._last_tts_end_ts

    @property
    def current_output_rms(self) -> float:
        return self._current_output_rms

    def shutdown(self) -> None:
        self.stop_input()
        self.flush_output_stream()
        if self._output_stream is not None:
            try:
                self._output_stream.close()
            except Exception:
                pass
            self._output_stream = None
        if self._ring is not None:
            self._ring.close(unlink=True)
            self._ring = None


audio_io = AudioIOEngine()
