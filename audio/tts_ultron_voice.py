"""
Project Ultron v4.0 - Free-First Full-Duplex Streaming Neural Voice (TTS) & Acoustic DSP Engine
Architecture built for daily personal assistant reliability with Zero Credit Shock:
0. Instant RAM + Persistent SSD WAV Cache (<3ms, 0 credits across reboots)
1. Smart ElevenLabs Free-Tier Governor (auto-conserves monthly 10k free credits for heartfelt
   emotional dialogue, tracks live balance, never burns credits in tests or routine alerts,
   and enters 30m instant-bypass cooldown on 401/402/429 quota limits)
2. Unlimited Online Neural Voice: Edge-TTS WebSocket -> PyAV incremental MP3-to-PCM streaming (~740ms)
3. Unlimited Offline Human Neural Voice: Kokoro-82M int8 ONNX in 16GB DDR5 RAM (0 VRAM, ~1.2s)
4. Pipelined VoiceStreamSession (prefetches Clause N+1 while Clause N speaks) + <5ms barge-in cutoff.
"""

import io
import os
import re
import sys
import math
import wave
import time
import queue
import hashlib
import asyncio
import concurrent.futures
import logging
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor, Future
from pathlib import Path
from typing import Optional, Dict, Any, Tuple
import numpy as np
import sounddevice as sd

_SCIPY_SIGNAL = None
_SCIPY_LOCK = threading.Lock()


def _get_scipy_signal():
    """Lazy-loads `scipy.signal` on first DSP/resample call (~60MB startup RAM saved)."""
    global _SCIPY_SIGNAL
    if _SCIPY_SIGNAL is None:
        with _SCIPY_LOCK:
            if _SCIPY_SIGNAL is None:
                from scipy import signal as _sig
                _SCIPY_SIGNAL = _sig
    return _SCIPY_SIGNAL

from config.settings import settings
from config.persona import persona
from core.hardware_governor import hardware_governor
from core.state_machine import state_machine
from core.event_bus import event_bus

logger = logging.getLogger("Ultron.UltronVoiceTTS")

PLAYBACK_SPEED_LEVELS: Tuple[float, ...] = (1.0, 1.25, 1.5, 1.75, 2.0)

_ROUTINE_ASSISTANT_PREFIXES = (
    "reminder", "timer set", "added to your", "nice work", "you have ",
    "all systems", "switched to", "interface ", "memory buffers", "catching ",
    "ultron v4.0 online", "authorization", "camera ", "hard kill-switch",
)


class _StreamingRingPlayer:
    """
    Hardware-native callback PCM ring player (resamples cleanly to device samplerate, e.g. 44100 Hz)
    with jitter pre-buffering, 8ms cosine onset/tail ramps, and <5ms barge-in cutoff.
    Eliminates Windows MME blocking buffer-underrun crackling completely.
    """

    def __init__(self, tts: "UltronVoiceTTS", src_sr: int, epoch: int, prebuffer_ms: int = 100) -> None:
        self._tts = tts
        self._src_sr = max(8000, int(src_sr))
        self._epoch = epoch
        self._dev_sr = tts._get_output_samplerate()
        self._lock = threading.Lock()
        self._chunks: deque = deque()
        self._head_pos: int = 0
        self._queued_samples: int = 0
        self._prebuffer_samples = int(self._dev_sr * (prebuffer_ms / 1000.0))
        self._started = False
        self._finished_feeding = False
        self._drained_event = threading.Event()
        self._stream: Optional[sd.OutputStream] = None
        self._need_fade_in = True
        self._has_audio_pushed = False
        self._prev_tail: Optional[float] = None
        self._phase: float = 0.0
        self._voice_started: bool = False
        self._silent_run_samples: int = 0
        self._dropped_silence_pending_fade: bool = False
        self._silence_rms_thresh: float = 0.0075
        self._max_pause_src_samples: int = int(self._src_sr * 0.055)
        self._player_speed: float = float(getattr(tts, "playback_speed", 1.0) or 1.0)
        self._tts._set_active_player(self)

    def _compact_streaming_chunk(self, pcm_src: np.ndarray) -> np.ndarray:
        """Trims dead leading silence and caps internal comma/punctuation gaps to <=55ms in real time."""
        arr = np.asarray(pcm_src, dtype=np.float32)
        if len(arr) == 0:
            return arr
        whole_rms = float(np.sqrt(np.mean(arr * arr)))
        if self._voice_started and self._silent_run_samples == 0 and whole_rms >= 0.015:
            return arr

        slice_len = max(1, self._src_sr // 100)  # 10ms slices
        lead_cap = max(1, self._src_sr // 200)  # max 5ms lead silence
        out_parts = []
        n = len(arr)
        for pos in range(0, n, slice_len):
            sl = arr[pos:min(n, pos + slice_len)]
            rms = float(np.sqrt(np.mean(sl * sl)))
            if rms >= self._silence_rms_thresh:
                if self._dropped_silence_pending_fade:
                    fade_n = min(len(sl), max(16, int(self._src_sr * 0.004)))
                    ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade_n, dtype=np.float32)))
                    sl = sl.copy()
                    sl[:fade_n] *= ramp
                    self._dropped_silence_pending_fade = False
                self._voice_started = True
                self._silent_run_samples = 0
                out_parts.append(sl)
            else:
                if not self._voice_started:
                    if self._silent_run_samples < lead_cap:
                        out_parts.append(sl)
                    else:
                        self._dropped_silence_pending_fade = True
                    self._silent_run_samples += len(sl)
                else:
                    if self._silent_run_samples < self._max_pause_src_samples:
                        out_parts.append(sl)
                    else:
                        self._dropped_silence_pending_fade = True
                    self._silent_run_samples += len(sl)

        if not out_parts:
            return np.empty(0, dtype=np.float32)
        return np.concatenate(out_parts) if len(out_parts) > 1 else out_parts[0]

    def set_live_speed(self, new_speed: float) -> None:
        """Immediately time-scales any buffered unplayed audio to the new speed with zero pitch distortion."""
        new_spd = max(0.5, min(2.5, float(new_speed)))
        with self._lock:
            old_spd = self._player_speed
            if abs(new_spd - old_spd) < 0.02:
                return
            self._player_speed = new_spd
            if not self._chunks:
                return
            # Flatten remaining unplayed PCM cleanly without dropping the tail of the current chunk
            head_buf = self._chunks[0][self._head_pos:]
            tail_bufs = list(self._chunks)[1:]
            remaining = np.concatenate([head_buf] + tail_bufs) if tail_bufs else head_buf.copy()
            if len(remaining) < int(self._dev_sr * 0.08):
                return
            rel_speed = new_spd / old_spd
            stretched = UltronVoiceTTS._time_stretch_wsola(remaining, self._dev_sr, rel_speed)
            if len(stretched) > 32:
                fade_n = min(len(stretched), max(32, int(self._dev_sr * 0.004)))
                ramp = np.linspace(0.0, 1.0, fade_n, dtype=np.float32)
                stretched[:fade_n] *= ramp
                self._chunks = deque([stretched])
                self._head_pos = 0
                self._queued_samples = len(stretched)
            else:
                self._chunks.clear()
                self._head_pos = 0
                self._queued_samples = 0

    def _callback(self, outdata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
        if self._tts._is_aborted_epoch(self._epoch):
            outdata.fill(0.0)
            self._tts.current_output_rms = 0.0
            self._drained_event.set()
            raise sd.CallbackStop()

        filled = 0
        with self._lock:
            while filled < frames and self._chunks:
                buf = self._chunks[0]
                avail = len(buf) - self._head_pos
                take = min(frames - filled, avail)
                outdata[filled:filled + take, 0] = buf[self._head_pos:self._head_pos + take]
                filled += take
                self._head_pos += take
                self._queued_samples -= take
                if self._head_pos >= len(buf):
                    self._chunks.popleft()
                    self._head_pos = 0
            done_now = (filled == 0 and self._finished_feeding)

        if filled < frames:
            outdata[filled:frames, 0] = 0.0

        if filled > 0:
            rms_val = float(np.sqrt(np.mean(outdata[:filled, 0] ** 2)))
            self._tts.current_output_rms = rms_val
            try:
                from voice.pcm_ring_buffer import pcm_ring_buffer
                pcm_ring_buffer.ref_speaker_rms = rms_val
            except Exception:
                pass
        else:
            self._tts.current_output_rms = 0.0
            try:
                from voice.pcm_ring_buffer import pcm_ring_buffer
                pcm_ring_buffer.ref_speaker_rms = 0.0
            except Exception:
                pass

        if done_now:
            self._drained_event.set()
            raise sd.CallbackStop()

    def _resample_continuous(self, pcm_src: np.ndarray, is_single_batch: bool = False) -> np.ndarray:
        if self._src_sr == self._dev_sr:
            return np.asarray(pcm_src, dtype=np.float32)
        if is_single_batch:
            return self._tts._resample_to_device(pcm_src, self._src_sr, self._dev_sr)

        # Sample-continuous linear interpolation across network chunks (zero seam clicks)
        arr = np.asarray(pcm_src, dtype=np.float32)
        if self._prev_tail is None:
            ext = arr
            start_idx = 0.0
        else:
            ext = np.concatenate(([self._prev_tail], arr))
            start_idx = 1.0 - self._phase
        step = float(self._src_sr) / float(self._dev_sr)
        end_limit = float(len(ext) - 1)
        if end_limit <= start_idx:
            self._prev_tail = float(arr[-1])
            return np.empty(0, dtype=np.float32)
        n_out = int(math.floor((end_limit - start_idx) / step)) + 1
        t_pos = start_idx + np.arange(n_out, dtype=np.float64) * step
        out = np.interp(t_pos, np.arange(len(ext), dtype=np.float64), ext).astype(np.float32)
        next_pos = start_idx + n_out * step
        self._phase = float(len(ext) - next_pos)
        self._prev_tail = float(arr[-1])
        return out

    def push(self, pcm_src: np.ndarray, is_single_batch: bool = False) -> None:
        if pcm_src is None or len(pcm_src) == 0 or self._tts._is_aborted_epoch(self._epoch):
            return
        compact_src = self._compact_streaming_chunk(pcm_src)
        if len(compact_src) == 0:
            return
        cur_speed = self._player_speed
        scaled_src = compact_src
        if abs(cur_speed - 1.0) >= 0.02:
            scaled_src = UltronVoiceTTS._time_stretch_wsola(compact_src, self._src_sr, cur_speed)
            if len(scaled_src) == 0:
                return
        pcm = self._resample_continuous(scaled_src, is_single_batch=is_single_batch)
        if len(pcm) == 0:
            return

        if self._need_fade_in:
            fade_n = min(len(pcm), max(32, int(self._dev_sr * 0.008)))
            ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade_n, dtype=np.float32)))
            pcm = pcm.copy()
            pcm[:fade_n] *= ramp
            self._need_fade_in = False

        start_now = False
        with self._lock:
            self._chunks.append(pcm)
            self._queued_samples += len(pcm)
            self._has_audio_pushed = True
            if not self._started and self._queued_samples >= self._prebuffer_samples:
                self._started = True
                start_now = True

        if start_now:
            self._ensure_stream_started()

    def push_silence_ms(self, ms: float) -> None:
        """Queues a brief natural silence spacer at device sample rate without closing/reopening the stream."""
        if ms <= 0.0 or self._tts._is_aborted_epoch(self._epoch):
            return
        spd = max(0.5, self._player_speed)
        n_samples = max(1, int(round(self._dev_sr * (ms / 1000.0) / spd)))
        silence = np.zeros(n_samples, dtype=np.float32)
        with self._lock:
            self._chunks.append(silence)
            self._queued_samples += n_samples

    def _ensure_stream_started(self) -> None:
        if self._stream is not None or self._tts._is_aborted_epoch(self._epoch):
            return
        self._stream = sd.OutputStream(
            samplerate=self._dev_sr,
            channels=1,
            dtype="float32",
            blocksize=1024,
            latency="low",
            callback=self._callback,
        )
        self._stream.start()

    def finish_and_wait(self) -> None:
        with self._lock:
            if self._chunks:
                last = self._chunks[-1].copy()
                fade_n = min(len(last), max(32, int(self._dev_sr * 0.008)))
                ramp = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fade_n, dtype=np.float32)))
                last[-fade_n:] *= ramp
                self._chunks[-1] = last
            self._finished_feeding = True
            has_audio = self._queued_samples > 0
            need_start = (not self._started) and has_audio
            if need_start:
                self._started = True

        if need_start:
            self._ensure_stream_started()

        if has_audio and self._stream is not None:
            while not self._drained_event.wait(timeout=0.02):
                if self._tts._is_aborted_epoch(self._epoch):
                    break

        self.close()

    def close(self) -> None:
        self._tts.current_output_rms = 0.0
        self._tts._clear_active_player(self)
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None


class VoiceStreamSession:
    """
    Parallel-prefetching continuous sentence-to-speech pipeline:
    Synthesizes multiple upcoming clauses concurrently while streaming all clauses
    through a single continuous _StreamingRingPlayer with zero inter-sentence stream reopen lag.
    """

    def __init__(self, tts_engine: "UltronVoiceTTS", epoch: int) -> None:
        self._tts = tts_engine
        self._epoch = epoch
        self._session_lock = threading.Lock()
        self._closed = False
        self._executor = ThreadPoolExecutor(max_workers=3, thread_name_prefix="TTSPrefetch")
        self._ordered_futures: queue.Queue[Optional[Tuple[str, Future]]] = queue.Queue()
        self._done_event = threading.Event()

        self._play_thread = threading.Thread(target=self._play_worker, name="TTSStreamPlayWorker", daemon=True)
        self._play_thread.start()

    def push(self, clause_text: str) -> None:
        cleaned = self._tts._clean_text_for_speech(clause_text)
        if not cleaned or self._tts._is_aborted_epoch(self._epoch):
            return
        with self._session_lock:
            if self._closed or self._tts._is_aborted_epoch(self._epoch):
                return
            fut = self._executor.submit(self._tts._synthesize_clause_pcm, cleaned, self._epoch)
            self._ordered_futures.put((cleaned, fut))

    def finish(self, block: bool = False) -> None:
        with self._session_lock:
            if not self._closed:
                self._closed = True
                self._ordered_futures.put(None)
        if block:
            self._done_event.wait(timeout=45.0)

    def _play_worker(self) -> None:
        hardware_governor.pin_thread_affinity("audio")
        from voice.pcm_ring_buffer import trim_and_fade_zero_crossing

        use_legacy_buffer_hook = "_play_pcm_buffer" in self._tts.__dict__
        player: Optional[_StreamingRingPlayer] = None

        with self._tts._playback_lock:
            if not self._tts._is_aborted_epoch(self._epoch):
                self._tts.is_speaking = True
            try:
                while not self._tts._is_aborted_epoch(self._epoch):
                    try:
                        item = self._ordered_futures.get(timeout=0.03)
                    except queue.Empty:
                        continue

                    if item is None:
                        break
                    if self._tts._is_aborted_epoch(self._epoch):
                        break

                    clause, fut = item
                    sr = 0
                    pcm: Optional[np.ndarray] = None
                    while not self._tts._is_aborted_epoch(self._epoch):
                        try:
                            sr, pcm = fut.result(timeout=0.03)
                            break
                        except concurrent.futures.TimeoutError:
                            continue
                        except Exception:
                            sr, pcm = 0, None
                            break

                    if self._tts._is_aborted_epoch(self._epoch):
                        break

                    if pcm is not None and len(pcm) > 0:
                        if use_legacy_buffer_hook:
                            self._tts._play_pcm_buffer(pcm, sr, self._epoch)
                            continue

                        spliced = trim_and_fade_zero_crossing(pcm, sample_rate=sr, fade_ms=6.0)
                        if len(spliced) == 0:
                            continue

                        if player is None:
                            player = _StreamingRingPlayer(
                                self._tts,
                                src_sr=sr,
                                epoch=self._epoch,
                                prebuffer_ms=70,
                            )
                        elif sr != player._src_sr:
                            spliced = self._tts._resample_to_device(spliced, sr, player._src_sr)

                        if player._has_audio_pushed:
                            player.push_silence_ms(24.0)

                        player.push(spliced, is_single_batch=True)
                    else:
                        if player is not None:
                            if not self._tts._is_aborted_epoch(self._epoch):
                                player.finish_and_wait()
                            else:
                                player.close()
                            player = None
                        if clause:
                            self._tts._speak_sapi_fallback(clause, self._epoch)

                if player is not None:
                    if not self._tts._is_aborted_epoch(self._epoch):
                        player.finish_and_wait()
                    else:
                        player.close()
                    player = None
            finally:
                if player is not None:
                    player.close()
                with self._session_lock:
                    self._closed = True
                self._tts.current_output_rms = 0.0
                if self._epoch == self._tts._speech_epoch:
                    self._tts.is_speaking = False
                    self._tts.last_speech_time = time.time()
                try:
                    from voice.pcm_ring_buffer import REVERB_LOCKOUT_SEC, pcm_ring_buffer
                    pcm_ring_buffer.ref_speaker_rms = 0.0
                    pcm_ring_buffer.mic_reverb_lockout_until = time.monotonic() + REVERB_LOCKOUT_SEC
                except Exception:
                    pass
                self._executor.shutdown(wait=False, cancel_futures=True)
                self._done_event.set()


class UltronVoiceTTS:
    """
    Free-First Full-Duplex Streaming Voice Engine:
    Persistent Cache + Smart ElevenLabs Free-Tier Credit Guard + Edge-TTS PyAV Stream + Kokoro-82M ONNX.
    """

    _instance: Optional["UltronVoiceTTS"] = None
    _lock = threading.Lock()

    def __new__(cls) -> "UltronVoiceTTS":
        with cls._lock:
            if cls._instance is None:
                cls._instance = super(UltronVoiceTTS, cls).__new__(cls)
                cls._instance._initialized = False
            return cls._instance

    def __init__(self) -> None:
        if getattr(self, "_initialized", False):
            return

        self.voice_model = persona.DSP_PROFILE.get("voice_model", "en-US-ChristopherNeural")
        self.rate_mod = persona.DSP_PROFILE.get("rate", "+2%")
        self.pitch_mod = persona.DSP_PROFILE.get("pitch", "-14Hz")
        self.playback_speed: float = 1.0

        self.is_speaking = False
        self.last_speech_time: float = 0.0
        self.current_output_rms: float = 0.0
        self.last_engine_used: str = "init"
        self._active_player_lock = threading.Lock()
        self._active_player: Optional[_StreamingRingPlayer] = None

        # Free-Tier Budget & Failover State
        self.tts_mode: str = getattr(settings, "TTS_MODE", "smart_hybrid")
        self._el_remaining_credits: Optional[int] = None
        self._el_character_limit: int = 10000
        self._el_exhausted_until: float = 0.0
        self._el_last_quota_check: float = 0.0

        # Offline Kokoro-82M ONNX lazy handle (DDR5 RAM only, 0 VRAM)
        self._kokoro_lock = threading.Lock()
        self._kokoro_infer_lock = threading.Lock()
        self._kokoro_engine: Any = None
        self._kokoro_load_attempted = False

        self._abort_playback_event = threading.Event()
        self._playback_lock = threading.Lock()
        self._epoch_lock = threading.Lock()
        self._el_lock = threading.Lock()
        self._cache_lock = threading.Lock()
        self._speech_epoch: int = 0

        # Lazy HTTP keep-alive session to eliminate TLS handshake lag without eager `requests` import
        self._http_session_obj: Any = None
        self._http_session_lock = threading.Lock()

        # Hybrid RAM + Persistent SSD WAV Cache (expanded DDR5 RAM capacity for <1ms hits)
        self._pcm_cache: Dict[Tuple[str, str, str], Tuple[int, np.ndarray]] = {}
        self._pcm_cache_max = 256
        self._disk_cache_dir: Path = settings.DATA_ROOT / "runtime_cache" / "tts_cache"
        self._disk_cache_dir.mkdir(parents=True, exist_ok=True)
        self._disk_cache_max_files = 300
        self._disk_cache_max_bytes = 48 * 1024 * 1024  # 48 MB cap

        self._initialized = True
        try:
            from voice.barge_in import barge_in_controller
            barge_in_controller.register_abort_hook(lambda _ep: self.stop_playback_instant())
        except Exception:
            pass
        logger.info(
            "UltronVoiceTTS initialized (Mode: %s | Persistent WAV Cache + Edge PyAV + Kokoro-82M + ElevenLabs Guard).",
            self.tts_mode,
        )

    def _set_active_player(self, player: _StreamingRingPlayer) -> None:
        with self._active_player_lock:
            self._active_player = player

    def _clear_active_player(self, player: _StreamingRingPlayer) -> None:
        with self._active_player_lock:
            if self._active_player is player:
                self._active_player = None

    def set_playback_speed(self, multiplier: float) -> float:
        """Sets TTS reading speed (1.0x–2.0x) and updates any live active playback immediately."""
        closest = min(PLAYBACK_SPEED_LEVELS, key=lambda s: abs(s - float(multiplier)))
        self.playback_speed = float(closest)
        with self._active_player_lock:
            player = self._active_player
        if player is not None:
            player.set_live_speed(self.playback_speed)
        event_bus.publish(
            topic="ui/playback_speed_changed",
            payload={"speed": self.playback_speed},
            source="ultron_voice",
        )
        logger.info("TTS playback speed set to %.2fx", self.playback_speed)
        return self.playback_speed

    def cycle_playback_speed(self) -> float:
        """Cycles playback speed across 1.0x -> 1.25x -> 1.5x -> 1.75x -> 2.0x -> 1.0x."""
        try:
            idx = min(
                range(len(PLAYBACK_SPEED_LEVELS)),
                key=lambda i: abs(PLAYBACK_SPEED_LEVELS[i] - float(self.playback_speed)),
            )
            nxt = PLAYBACK_SPEED_LEVELS[(idx + 1) % len(PLAYBACK_SPEED_LEVELS)]
        except Exception:
            nxt = 1.0
        return self.set_playback_speed(nxt)

    @staticmethod
    def _time_stretch_wsola(audio: np.ndarray, sample_rate: int, speed: float) -> np.ndarray:
        """
        Pure-NumPy pitch-preserving WSOLA time-scale modification (handles 0.5x–2.5x cleanly).
        Preserves voice timbre/pitch without chipmunk or metallic aliasing artifacts.
        """
        arr = np.asarray(audio, dtype=np.float32).reshape(-1)
        spd = float(speed)
        if len(arr) < 128 or abs(spd - 1.0) < 0.02:
            return arr

        win = max(256, int(round(sample_rate * 0.036)))
        if win % 2 == 1:
            win += 1
        if len(arr) <= win + 32:
            return arr

        syn_hop = win // 2
        ana_hop = max(16, int(round(syn_hop * spd)))
        tol = max(16, min(syn_hop // 2, int(round(sample_rate * 0.006))))

        # Periodic Hann window ensures unity overlap-add sum (w[:H] + w[H:] == 1.0)
        hann = 0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(win, dtype=np.float32) / float(win)))

        est_frames = max(1, int(math.ceil(max(1, len(arr) - win) / float(ana_hop))) + 2)
        out_len = est_frames * syn_hop + win + 16
        out = np.zeros(out_len, dtype=np.float32)
        norm = np.zeros(out_len, dtype=np.float32)

        # Copy initial window intact
        out[:win] += arr[:win] * hann
        norm[:win] += hann
        out_pos = syn_hop
        ana_pos = ana_hop

        while ana_pos + win <= len(arr) and out_pos + win <= out_len:
            ref = out[out_pos:out_pos + syn_hop]
            lo = max(0, ana_pos - tol)
            hi = min(len(arr) - win, ana_pos + tol)
            best_pos = ana_pos
            if hi > lo and len(ref) >= 32:
                # Vectorized similarity alignment of the overlap half-window
                cand_block = arr[lo:hi + syn_hop]
                if len(cand_block) >= len(ref):
                    scores = np.correlate(cand_block, ref, mode="valid")
                    if len(scores) > 0:
                        best_pos = lo + int(np.argmax(scores))

            seg = arr[best_pos:best_pos + win]
            out[out_pos:out_pos + win] += seg * hann
            norm[out_pos:out_pos + win] += hann
            out_pos += syn_hop
            ana_pos += ana_hop

        # Append short trailing residue so sentence endings never vanish
        valid_end = min(out_pos + syn_hop, out_len)
        res = out[:valid_end]
        wsum = norm[:valid_end]
        mask = wsum > 1e-4
        res[mask] /= wsum[mask]
        peak = float(np.max(np.abs(res))) if len(res) else 0.0
        if peak > 0.96:
            res = np.clip(res, -0.96, 0.96)
        return res.astype(np.float32)

    @staticmethod
    def _compact_pauses_pcm(
        pcm: np.ndarray,
        sr: int,
        max_internal_ms: float = 55.0,
        max_lead_ms: float = 5.0,
        max_trail_ms: float = 12.0,
    ) -> np.ndarray:
        """
        Tightens long comma/semicolon/ellipsis silent pauses inside synthesized speech cleanly:
        - Caps leading silence to <=5ms and trailing tail to <=12ms
        - Compresses internal silent gaps (>55ms) down to ~55ms with smooth 4ms cosine fades.
        """
        arr = np.asarray(pcm, dtype=np.float32).reshape(-1)
        if len(arr) < max(32, sr // 20) or sr <= 0:
            return arr

        hop = max(1, sr // 100)  # 10ms frames
        n_frames = len(arr) // hop
        if n_frames <= 4:
            return arr

        tail_rem = arr[n_frames * hop:]
        frames = arr[:n_frames * hop].reshape(n_frames, hop)
        frame_rms = np.sqrt(np.mean(frames * frames, axis=1))
        active = frame_rms >= 0.0075
        active_indices = np.flatnonzero(active)
        if len(active_indices) == 0:
            return arr[:min(len(arr), hop * 3)]

        lead_frames = max(0, int(round(max_lead_ms / 10.0)))
        trail_frames = max(1, int(round(max_trail_ms / 10.0)))
        max_sil_frames = max(2, int(round(max_internal_ms / 10.0)))

        start_f = max(0, int(active_indices[0]) - lead_frames)
        end_f = min(n_frames, int(active_indices[-1]) + 1 + trail_frames)

        out_segments = []
        sil_run_start: Optional[int] = None
        i = start_f
        fade_n = min(hop // 2, max(16, int(sr * 0.004)))

        while i < end_f:
            if active[i]:
                if sil_run_start is not None:
                    sil_len = i - sil_run_start
                    if sil_len > max_sil_frames:
                        head_k = max_sil_frames // 2
                        tail_k = max_sil_frames - head_k
                        seg_head = frames[sil_run_start:sil_run_start + head_k].reshape(-1).copy()
                        seg_tail = frames[i - tail_k:i].reshape(-1).copy()
                        if len(seg_head) >= fade_n:
                            seg_head[-fade_n:] *= 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fade_n, dtype=np.float32)))
                        if len(seg_tail) >= fade_n:
                            seg_tail[:fade_n] *= 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade_n, dtype=np.float32)))
                        out_segments.append(seg_head)
                        out_segments.append(seg_tail)
                    else:
                        out_segments.append(frames[sil_run_start:i].reshape(-1))
                    sil_run_start = None
                j = i + 1
                while j < end_f and active[j]:
                    j += 1
                out_segments.append(frames[i:j].reshape(-1))
                i = j
            else:
                if sil_run_start is None:
                    sil_run_start = i
                i += 1

        if sil_run_start is not None and sil_run_start < end_f:
            out_segments.append(frames[sil_run_start:min(end_f, sil_run_start + trail_frames)].reshape(-1))
        if end_f == n_frames and len(tail_rem) > 0:
            out_segments.append(tail_rem)

        compacted = np.concatenate(out_segments).astype(np.float32)
        if len(compacted) > fade_n:
            compacted[-fade_n:] *= 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fade_n, dtype=np.float32)))
        return compacted

    # =========================================================================
    # BUDGET / MODE GOVERNANCE & PREWARM
    # =========================================================================
    def set_tts_mode(self, mode: str) -> str:
        """Switches between 'free_unlimited', 'smart_hybrid', and 'elevenlabs_priority'."""
        m = mode.strip().lower()
        aliases = {
            "free": "free_unlimited",
            "free_unlimited": "free_unlimited",
            "offline": "free_unlimited",
            "save": "free_unlimited",
            "smart": "smart_hybrid",
            "smart_hybrid": "smart_hybrid",
            "hybrid": "smart_hybrid",
            "elevenlabs": "elevenlabs_priority",
            "elevenlabs_priority": "elevenlabs_priority",
            "premium": "elevenlabs_priority",
        }
        chosen = aliases.get(m, "smart_hybrid")
        self.tts_mode = chosen
        if chosen == "elevenlabs_priority":
            self._el_exhausted_until = 0.0
            self.refresh_elevenlabs_quota(force=True)
        logger.info("Voice TTS budget mode changed to: %s", self.tts_mode)
        return self.tts_mode

    def refresh_elevenlabs_quota(self, force: bool = False) -> Optional[int]:
        """Queries remaining ElevenLabs free characters without consuming any TTS credits."""
        api_key = getattr(settings, "ELEVENLABS_API_KEY", "")
        if not api_key:
            return None
        now = time.time()
        if not force and (now - self._el_last_quota_check) < 120.0:
            return self._el_remaining_credits

        self._el_last_quota_check = now
        try:
            resp = self._http_session.get(
                "https://api.elevenlabs.io/v1/user/subscription",
                headers={"xi-api-key": api_key},
                timeout=3.5,
            )
            if resp.status_code == 200:
                sub = resp.json()
                used = int(sub.get("character_count", 0))
                limit = int(sub.get("character_limit", 10000))
                remaining = max(0, limit - used)
                self._el_remaining_credits = remaining
                self._el_character_limit = limit
                if remaining <= 0:
                    self._el_exhausted_until = time.time() + 3600.0
                logger.info("ElevenLabs free-tier balance: %d / %d characters remaining.", remaining, limit)
                return remaining
            if resp.status_code in (401, 402, 429):
                self._el_exhausted_until = time.time() + 1800.0
        except Exception as exc:
            logger.debug("ElevenLabs quota check skipped: %s", exc)
        return self._el_remaining_credits

    def get_voice_budget_status(self) -> Dict[str, Any]:
        return {
            "mode": self.tts_mode,
            "el_remaining": self._el_remaining_credits,
            "el_limit": self._el_character_limit,
            "in_cooldown": time.time() < self._el_exhausted_until,
            "last_engine": self.last_engine_used,
            "kokoro_ready": self._kokoro_engine is not None,
        }

    def get_credit_summary_text(self) -> str:
        self.refresh_elevenlabs_quota(force=True)
        rem = self._el_remaining_credits
        lim = self._el_character_limit
        if rem is None:
            return f"Voice is running in {self.tts_mode.replace('_', ' ')} mode with unlimited local and Edge neural fallback, Ishu."
        if rem <= getattr(settings, "ELEVENLABS_RESERVE_FLOOR", 400):
            return (
                f"You have {rem} out of {lim} free ElevenLabs characters left this month, Ishu, "
                "so I'm automatically protecting them using our unlimited free neural voice."
            )
        return (
            f"You have {rem} out of {lim} ElevenLabs characters left this month, Ishu, "
            f"currently set to {self.tts_mode.replace('_', ' ')} mode."
        )

    @staticmethod
    def _is_test_runtime() -> bool:
        return (
            os.environ.get("ULTRON_DISABLE_PAID_TTS") == "1"
            or "unittest" in sys.modules
            or "pytest" in sys.modules
        )

    def _should_use_elevenlabs(self, text: str) -> bool:
        """Credit-aware gate deciding whether an utterance should spend ElevenLabs free credits."""
        if self.tts_mode == "free_unlimited":
            return False
        if self._is_test_runtime():
            return False
        api_key = getattr(settings, "ELEVENLABS_API_KEY", "")
        voice_id = self.get_current_dsp().get("elevenlabs_voice_id", "")
        if not api_key or not voice_id:
            return False
        if time.time() < self._el_exhausted_until:
            return False

        rem = self._el_remaining_credits
        floor = int(getattr(settings, "ELEVENLABS_RESERVE_FLOOR", 400))
        if rem is not None:
            needed = max(0, floor) if self.tts_mode == "smart_hybrid" else 0
            if rem <= needed or rem < len(text):
                return False

        if self.tts_mode == "elevenlabs_priority":
            return True

        # smart_hybrid conservation rules: protect free credits during daily assistant work
        max_chars = int(getattr(settings, "ELEVENLABS_MAX_CHARS_PER_TURN", 160))
        if len(text) > max_chars:
            return False

        t_low = text.lower().strip()
        if any(t_low.startswith(pref) for pref in _ROUTINE_ASSISTANT_PREFIXES):
            return False
        if any(k in t_low for k in ("cpu", "ram", "vram", "battery", "ip address", "reminder", "to-do", "timer")):
            return False

        from agent.emotion_engine import emotion_engine
        em = emotion_engine.current_emotion
        # Spend free credits primarily on heartfelt/expressive personal conversation
        return em in ("empathetic", "flustered", "affectionate", "happy", "excited", "playful", "proud", "curious", "calm")

    def _record_elevenlabs_response(self, status_code: int, body_text: str, chars_sent: int) -> None:
        with self._el_lock:
            if status_code == 200:
                if self._el_remaining_credits is not None:
                    self._el_remaining_credits = max(0, self._el_remaining_credits - chars_sent)
                return
            if status_code in (401, 402, 429) or "quota" in body_text.lower() or "limit" in body_text.lower():
                self._el_exhausted_until = time.time() + 1800.0
                if status_code in (401, 402):
                    self._el_remaining_credits = 0
                logger.warning(
                    "ElevenLabs quota/limit (%s) reached—auto-switched to unlimited free neural voice for 30m.",
                    status_code,
                )

    def prewarm(self) -> bool:
        """Warms Edge-TTS/PyAV imports, ElevenLabs quota, and loads Kokoro-82M ONNX in DDR5 RAM."""
        ok = False
        try:
            import av  # noqa: F401
            import edge_tts  # noqa: F401
        except Exception:
            pass
        if getattr(settings, "ELEVENLABS_API_KEY", "") and self.tts_mode != "free_unlimited" and not self._is_test_runtime():
            self.refresh_elevenlabs_quota(force=True)
            ok = True

        # Pre-load local unlimited offline Kokoro ONNX neural voice in DDR5 RAM
        if self._get_kokoro() is not None:
            ok = True
        return ok

    def _get_kokoro(self) -> Any:
        """Lazily initializes Kokoro-82M int8 ONNX neural TTS into DDR5 RAM with 0 VRAM."""
        if self._kokoro_engine is not None:
            return self._kokoro_engine
        with self._kokoro_lock:
            if self._kokoro_engine is not None:
                return self._kokoro_engine
            if self._kokoro_load_attempted:
                return None
            self._kokoro_load_attempted = True

            model_path = settings.DATA_ROOT / "models" / "kokoro" / "kokoro-v1.0.int8.onnx"
            voices_path = settings.DATA_ROOT / "models" / "kokoro" / "voices-v1.0.bin"
            if not (model_path.exists() and voices_path.exists()):
                return None

            try:
                t0 = time.perf_counter()
                import onnxruntime as rt
                import kokoro_onnx

                so = rt.SessionOptions()
                so.intra_op_num_threads = 4
                so.inter_op_num_threads = 1
                so.graph_optimization_level = rt.GraphOptimizationLevel.ORT_ENABLE_ALL
                sess = rt.InferenceSession(str(model_path), sess_options=so, providers=["CPUExecutionProvider"])
                engine = kokoro_onnx.Kokoro.from_session(sess, str(voices_path))
                # Tiny silent warmup JIT pass
                engine.create("hi", voice="af_heart", speed=1.05, lang="en-us")
                self._kokoro_engine = engine
                logger.info("Kokoro-82M Offline Neural TTS warmed in %.1f ms (DDR5 RAM).", (time.perf_counter() - t0) * 1000)
                return self._kokoro_engine
            except Exception as exc:
                logger.debug("Kokoro-82M initialization skipped: %s", exc)
                return None

    # =========================================================================
    # EPOCH, PERSONA, & ACOUSTIC DSP
    # =========================================================================
    def _is_aborted_epoch(self, epoch: int) -> bool:
        return (
            self._abort_playback_event.is_set()
            or state_machine.is_aborted()
            or (epoch != self._speech_epoch)
        )

    def get_current_dsp(self) -> Dict[str, Any]:
        """Fetches active acoustic parameters from persona profile."""
        return persona.get_active_dsp_profile()

    def set_persona(self, persona_name: str) -> None:
        """Switches active voice persona dynamically between Ultron and Ai."""
        persona.set_persona(persona_name)
        prof = self.get_current_dsp()
        self.voice_model = prof.get("voice_model", "en-US-ChristopherNeural")
        self.rate_mod = prof.get("rate", "+2%")
        self.pitch_mod = prof.get("pitch", "-14Hz")
        logger.info(
            "Voice persona switched to: %s (Voice: %s, Pitch: %s)",
            persona.get_active_name(),
            self.voice_model,
            self.pitch_mod,
        )

    def apply_dsp(self, audio_data: np.ndarray, sample_rate: int) -> np.ndarray:
        """
        Applies active acoustic DSP:
        - Ai mode: Pure crystal-clear unmodified neural clarity (only soft headroom protection).
        - Ultron mode: Sub-bass boost + metallic formant resonance (1850 Hz) + harmonic authority.
        """
        if audio_data is None or len(audio_data) == 0:
            return audio_data

        if persona.is_anime_mode():
            arr = np.asarray(audio_data, dtype=np.float32)
            max_val = float(np.max(np.abs(arr)))
            if max_val > 0.98:
                arr = np.clip(arr, -0.98, 0.98)
            return arr

        return self.apply_metallic_dsp(audio_data, sample_rate)

    @property
    def _http_session(self) -> Any:
        if self._http_session_obj is None:
            with self._http_session_lock:
                if self._http_session_obj is None:
                    import requests
                    sess = requests.Session()
                    sess.headers.update({"Connection": "keep-alive"})
                    self._http_session_obj = sess
        return self._http_session_obj

    @_http_session.setter
    def _http_session(self, val: Any) -> None:
        self._http_session_obj = val

    def _create_stream_dsp(self, sample_rate: int) -> Any:
        """
        Creates a stateful chunk-continuous DSP processor (zi preserved across 24ms MP3 frames),
        eliminating inter-frame clicking and matching full-buffer continuous DSP bit-for-bit.
        """
        if persona.is_anime_mode():
            def _clean_passthru(chunk: np.ndarray) -> np.ndarray:
                arr = np.asarray(chunk, dtype=np.float32)
                if float(np.max(np.abs(arr))) > 0.98:
                    arr = np.clip(arr, -0.98, 0.98)
                return arr
            return _clean_passthru

        sig = _get_scipy_signal()
        sos_sub = sig.butter(2, 120.0, btype="lowpass", fs=sample_rate, output="sos")
        b_res, a_res = sig.iirpeak(1850.0, 4.2, fs=sample_rate)
        drive = float(persona.DSP_PROFILE.get("distortion_drive", 1.08))
        state = {
            "zi_sub": sig.sosfilt_zi(sos_sub) * 0.0,
            "zi_res": sig.lfilter_zi(b_res, a_res) * 0.0,
        }

        def _stateful_metallic(chunk: np.ndarray) -> np.ndarray:
            arr = np.asarray(chunk, dtype=np.float32)
            sub_bass, state["zi_sub"] = sig.sosfilt(sos_sub, arr, zi=state["zi_sub"])
            metal_res, state["zi_res"] = sig.lfilter(b_res, a_res, arr, zi=state["zi_res"])
            combined = (arr * 0.84) + (sub_bass * 0.24) + (metal_res * 0.16)
            processed = np.tanh(combined * drive) / drive
            if float(np.max(np.abs(processed))) > 0.96:
                processed = np.clip(processed, -0.96, 0.96)
            return processed.astype(np.float32)

        return _stateful_metallic

    def apply_metallic_dsp(self, audio_data: np.ndarray, sample_rate: int) -> np.ndarray:
        """Applies clean headroom-safe Ultron acoustic DSP profile (120Hz sub-bass, 1850Hz resonance, subtle drive)."""
        if audio_data is None or len(audio_data) == 0:
            return audio_data

        try:
            sig = _get_scipy_signal()
            sos_sub = sig.butter(2, 120.0, btype="lowpass", fs=sample_rate, output="sos")
            sub_bass = sig.sosfilt(sos_sub, audio_data) * 0.24

            b_res, a_res = sig.iirpeak(1850.0, 4.2, fs=sample_rate)
            metal_res = sig.lfilter(b_res, a_res, audio_data) * 0.16

            combined = (audio_data * 0.84) + sub_bass + metal_res

            drive = float(persona.DSP_PROFILE.get("distortion_drive", 1.08))
            processed = np.tanh(combined * drive) / drive

            max_val = float(np.max(np.abs(processed)))
            if max_val > 0.95:
                processed = (processed / max_val) * 0.95

            return processed.astype(np.float32)
        except Exception as exc:
            logger.debug("DSP filter fallback: %s", exc)
            return audio_data

    def _get_output_samplerate(self) -> int:
        """Returns native sample rate of active Windows audio output device (e.g. 44100 Hz)."""
        try:
            dev_info = sd.query_devices(kind="output")
            if isinstance(dev_info, dict) and dev_info.get("default_samplerate"):
                return int(round(float(dev_info["default_samplerate"])))
        except Exception:
            pass
        return 44100

    @staticmethod
    def _resample_to_device(audio: np.ndarray, src_sr: int, target_sr: int) -> np.ndarray:
        """Linear-phase polyphase FIR resampling (e.g. 24000 -> 44100 Hz) preventing OS MME aliasing crackle."""
        arr = np.asarray(audio, dtype=np.float32)
        if len(arr) == 0 or src_sr == target_sr or src_sr <= 0 or target_sr <= 0:
            return arr
        g = math.gcd(int(target_sr), int(src_sr))
        up = int(target_sr) // g
        down = int(src_sr) // g
        if up <= 400 and down <= 400:
            return _get_scipy_signal().resample_poly(arr, up, down).astype(np.float32)
        n_out = max(1, int(round(len(arr) * float(target_sr) / float(src_sr))))
        x_old = np.linspace(0.0, 1.0, len(arr))
        x_new = np.linspace(0.0, 1.0, n_out)
        return np.interp(x_new, x_old, arr).astype(np.float32)

    def stop_playback_instant(self) -> None:
        """Sub-5ms barge-in: invalidates active stream epoch and silences audio buffer immediately."""
        with self._epoch_lock:
            self._speech_epoch += 1
        self._abort_playback_event.set()
        with self._active_player_lock:
            active_player = self._active_player
        if active_player is not None:
            active_player._drained_event.set()
        try:
            sd.stop()
        except Exception:
            pass
        self.current_output_rms = 0.0
        self.is_speaking = False
        self.last_speech_time = time.time()
        logger.debug("TTS playback interrupted instantly via full-duplex barge-in.")

    @staticmethod
    def _clean_text_for_speech(raw_text: str) -> str:
        """Strips markdown and tightens heavy pause punctuation (ellipses, semicolons, em-dashes) for crisp speech."""
        cleaned = re.sub(r"[*`#_~]+", "", raw_text)
        # Convert mid-sentence ellipses / em-dashes / semicolons into light comma breath (no dramatic 500ms stalls)
        cleaned = re.sub(r"(?:\.{2,}|…)\s*(?=[A-Za-z0-9\"'(])", ", ", cleaned)
        cleaned = re.sub(r"(?:\.{2,}|…)+$", ".", cleaned)
        cleaned = re.sub(r"\s*[—–]+\s*|\s+--\s+|;\s+", ", ", cleaned)
        cleaned = re.sub(r"(?:,\s*){2,}", ", ", cleaned)
        cleaned = re.sub(r",\s*([.!?])", r"\1", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        return cleaned

    def begin_stream_session(self) -> VoiceStreamSession:
        """Starts a new pipelined streaming voice session, interrupting any stale playback cleanly."""
        self.stop_playback_instant()
        self._abort_playback_event.clear()
        with self._epoch_lock:
            epoch = self._speech_epoch
        self.is_speaking = True
        return VoiceStreamSession(self, epoch)

    # =========================================================================
    # HYBRID RAM + PERSISTENT DISK WAV CACHE
    # =========================================================================
    def _cache_key(self, text: str) -> Tuple[str, str, str]:
        from agent.emotion_engine import emotion_engine
        prof = self.get_current_dsp()
        emo_voice = emotion_engine.get_voice_modulation(is_anime=persona.is_anime_mode())
        voice_tag = prof.get("voice_model", self.voice_model)
        rate_tag = emo_voice.get("rate", prof.get("rate", self.rate_mod))
        pitch_tag = emo_voice.get("pitch", prof.get("pitch", self.pitch_mod))
        vol_tag = emo_voice.get("volume", prof.get("volume", "+0%"))
        return (f"{persona.active_persona}:{voice_tag}:{rate_tag}:{pitch_tag}:{vol_tag}:v5", emotion_engine.current_emotion, text.strip())

    def _disk_cache_path(self, key: Tuple[str, str, str]) -> Path:
        raw_id = "|".join(key).encode("utf-8", errors="ignore")
        digest = hashlib.sha256(raw_id).hexdigest()[:24]
        return self._disk_cache_dir / f"{digest}.wav"

    def _cache_lookup(self, text: str) -> Optional[Tuple[int, np.ndarray]]:
        try:
            from voice.ram_tts_cache import ram_tts_cache

            hot_hit = ram_tts_cache.get(text, persona.active_persona)
            if hot_hit is not None:
                self.last_engine_used = "cache"
                return hot_hit
        except Exception:
            pass

        key = self._cache_key(text)
        with self._cache_lock:
            ram_hit = self._pcm_cache.get(key)
        if ram_hit is not None:
            self.last_engine_used = "cache"
            return ram_hit

        wav_path = self._disk_cache_path(key)
        if wav_path.exists():
            try:
                with wave.open(str(wav_path), "rb") as wf:
                    sr = wf.getframerate()
                    raw = wf.readframes(wf.getnframes())
                pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                if len(pcm) > 0:
                    self._ram_cache_put(key, sr, pcm)
                    self.last_engine_used = "cache"
                    return (sr, pcm)
            except Exception:
                pass
        return None

    def _ram_cache_put(self, key: Tuple[str, str, str], sr: int, pcm: np.ndarray) -> None:
        with self._cache_lock:
            if len(self._pcm_cache) >= self._pcm_cache_max:
                oldest = next(iter(self._pcm_cache))
                self._pcm_cache.pop(oldest, None)
            self._pcm_cache[key] = (sr, pcm)

    def _cache_store(self, text: str, sr: int, pcm: np.ndarray) -> None:
        if pcm is None or len(pcm) == 0 or len(text) > 180:
            return
        try:
            from voice.ram_tts_cache import ram_tts_cache

            ram_tts_cache.put(text, persona.active_persona, sr, pcm)
        except Exception:
            pass
        key = self._cache_key(text)
        self._ram_cache_put(key, sr, pcm)

        # Persist to SSD disk WAV cache so repeated greetings/phrases cost 0 credits forever
        wav_path = self._disk_cache_path(key)
        if wav_path.exists():
            return
        try:
            clipped = np.clip(pcm, -1.0, 1.0)
            i16 = (clipped * 32767.0).astype(np.int16)
            tmp_path = wav_path.with_suffix(f".tmp.{threading.get_ident()}")
            with wave.open(str(tmp_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(int(sr))
                wf.writeframes(i16.tobytes())
            tmp_path.replace(wav_path)
            self._enforce_disk_cache_quota()
        except Exception as exc:
            logger.debug("TTS disk cache write skipped: %s", exc)

    def _enforce_disk_cache_quota(self) -> None:
        try:
            files = [p for p in self._disk_cache_dir.glob("*.wav") if p.is_file()]
            if len(files) <= self._disk_cache_max_files:
                total_sz = sum(p.stat().st_size for p in files)
                if total_sz <= self._disk_cache_max_bytes:
                    return
            files.sort(key=lambda p: p.stat().st_mtime)
            total_sz = sum(p.stat().st_size for p in files)
            while files and (len(files) > self._disk_cache_max_files or total_sz > self._disk_cache_max_bytes):
                victim = files.pop(0)
                try:
                    total_sz -= victim.stat().st_size
                    victim.unlink()
                except Exception:
                    pass
        except Exception:
            pass

    # =========================================================================
    # TIER 1: ELEVENLABS DIRECT PCM STREAMING (WHEN AUTHORIZED BY BUDGET GUARD)
    # =========================================================================
    def _stream_elevenlabs_pcm_direct(self, text: str, voice_id: str, epoch: int) -> bool:
        api_key = getattr(settings, "ELEVENLABS_API_KEY", "")
        if not api_key or self._is_aborted_epoch(epoch) or not self._should_use_elevenlabs(text):
            return False

        from agent.emotion_engine import emotion_engine
        is_anime = persona.is_anime_mode()
        emo_voice = emotion_engine.get_voice_modulation(is_anime=is_anime)
        prof = self.get_current_dsp()
        model_id = prof.get("elevenlabs_model", "eleven_turbo_v2_5")

        url = f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}/stream?output_format=pcm_24000&optimize_streaming_latency=4"
        headers = {"xi-api-key": api_key, "Content-Type": "application/json"}
        payload = {
            "text": text,
            "model_id": model_id,
            "voice_settings": {
                "stability": emo_voice.get("stability", 0.45),
                "similarity_boost": emo_voice.get("similarity_boost", 0.85),
                "style": emo_voice.get("style", 0.35),
                "use_speaker_boost": True,
            },
        }

        sr = 24000
        collected_pcm = []
        leftover = b""
        player: Optional[_StreamingRingPlayer] = None

        try:
            with self._http_session.post(url, headers=headers, json=payload, stream=True, timeout=6.0) as resp:
                if resp.status_code != 200:
                    self._record_elevenlabs_response(resp.status_code, resp.text[:150], len(text))
                    return False

                self._record_elevenlabs_response(200, "", len(text))
                self.last_engine_used = "elevenlabs"
                stream_dsp = self._create_stream_dsp(sr)
                player = _StreamingRingPlayer(self, src_sr=sr, epoch=epoch, prebuffer_ms=90)

                for raw_chunk in resp.iter_content(chunk_size=4096):
                    if self._is_aborted_epoch(epoch):
                        break
                    if not raw_chunk:
                        continue

                    data_bytes = leftover + raw_chunk
                    usable_len = (len(data_bytes) // 2) * 2
                    leftover = data_bytes[usable_len:]
                    if usable_len == 0:
                        continue

                    samples = np.frombuffer(data_bytes[:usable_len], dtype=np.int16).astype(np.float32) / 32768.0
                    dsp_chunk = stream_dsp(samples)
                    collected_pcm.append(dsp_chunk)
                    player.push(dsp_chunk)

                if player:
                    player.finish_and_wait()
                    player = None

            self.current_output_rms = 0.0
            if collected_pcm and not self._is_aborted_epoch(epoch):
                compacted = self._compact_pauses_pcm(np.concatenate(collected_pcm), sr)
                self._cache_store(text, sr, compacted)
            return bool(collected_pcm)
        except Exception as exc:
            logger.warning("ElevenLabs PCM stream error: %s", exc)
            if player:
                player.close()
            return False

    # =========================================================================
    # TIER 2: FREE UNLIMITED EDGE-TTS INCREMENTAL PYAV STREAMING
    # =========================================================================
    @staticmethod
    def _run_coro_clean(coro: Any) -> Any:
        """Runs an async coroutine cleanly, draining asyncgens, pending tasks & aiohttp transports before loop.close()."""
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            return loop.run_until_complete(coro)
        finally:
            try:
                loop.run_until_complete(loop.shutdown_asyncgens())
                pending = [t for t in asyncio.all_tasks(loop) if not t.done()]
                for task in pending:
                    task.cancel()
                if pending:
                    loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
                loop.run_until_complete(asyncio.sleep(0.01))
                loop.run_until_complete(loop.shutdown_default_executor())
            except Exception:
                pass
            try:
                asyncio.set_event_loop(None)
                loop.close()
            except Exception:
                pass

    @staticmethod
    def _pyav_frame_to_float32_mono(frame: Any) -> np.ndarray:
        raw = frame.to_ndarray()
        if raw.dtype == np.int16:
            arr = raw.astype(np.float32) / 32768.0
        elif raw.dtype == np.int32:
            arr = raw.astype(np.float32) / 2147483648.0
        elif raw.dtype == np.uint8:
            arr = (raw.astype(np.float32) - 128.0) / 128.0
        else:
            arr = raw.astype(np.float32)

        channels = len(getattr(frame.layout, "channels", ())) or 1
        is_planar = bool(getattr(getattr(frame, "format", None), "is_planar", True))
        if arr.ndim > 1:
            if is_planar:
                arr = arr[0] if arr.shape[0] == 1 else np.mean(arr, axis=0)
            else:
                flat = arr.reshape(-1)
                arr = flat if channels <= 1 else np.mean(flat.reshape(-1, channels), axis=1)
        elif not is_planar and channels > 1:
            arr = np.mean(arr.reshape(-1, channels), axis=1)
        return np.asarray(arr, dtype=np.float32).reshape(-1)

    def _stream_edge_tts_pyav_direct(self, text: str, epoch: int) -> bool:
        """Streams Edge-TTS WebSocket MP3 chunks directly through PyAV into live PCM speaker output."""
        if self._is_aborted_epoch(epoch) or sys.is_finalizing():
            return False
        try:
            import av
            import edge_tts
            from agent.emotion_engine import emotion_engine

            prof = self.get_current_dsp()
            voice = prof.get("voice_model", self.voice_model)
            emo_voice = emotion_engine.get_voice_modulation(is_anime=persona.is_anime_mode())
            rate = emo_voice.get("rate", prof.get("rate", self.rate_mod))
            pitch = emo_voice.get("pitch", prof.get("pitch", self.pitch_mod))
            volume = emo_voice.get("volume", prof.get("volume", "+0%"))

            collected = []
            stream_sr = 24000
            out_stream_holder: Dict[str, Any] = {"player": None, "sr": 24000, "dsp": None}
            played_any = False

            async def _run_stream() -> None:
                nonlocal played_any, stream_sr
                communicate = edge_tts.Communicate(text=text, voice=voice, rate=rate, pitch=pitch, volume=volume)
                codec = av.CodecContext.create("mp3", "r")
                gen = communicate.stream()
                try:
                    async for ch in gen:
                        if self._is_aborted_epoch(epoch):
                            break
                        if ch.get("type") != "audio":
                            continue
                        chunk_pcm_parts = []
                        fsr = stream_sr
                        for pkt in codec.parse(ch["data"]):
                            for frame in codec.decode(pkt):
                                if self._is_aborted_epoch(epoch):
                                    return
                                mono = self._pyav_frame_to_float32_mono(frame)
                                if len(mono) == 0:
                                    continue
                                fsr = int(getattr(frame, "sample_rate", 24000) or 24000)
                                chunk_pcm_parts.append(mono)
                        if not chunk_pcm_parts:
                            continue
                        stream_sr = fsr
                        if out_stream_holder["player"] is None:
                            out_stream_holder["player"] = _StreamingRingPlayer(self, src_sr=fsr, epoch=epoch, prebuffer_ms=110)
                            out_stream_holder["sr"] = fsr
                            out_stream_holder["dsp"] = self._create_stream_dsp(fsr)
                            self.last_engine_used = "edge_tts"

                        block_mono = np.concatenate(chunk_pcm_parts)
                        dsp = out_stream_holder["dsp"](block_mono)
                        collected.append(dsp)
                        played_any = True
                        out_stream_holder["player"].push(dsp)

                    # Flush trailing MP3 packets cleanly
                    if not self._is_aborted_epoch(epoch):
                        tail_parts = []
                        for pkt in codec.parse(None):
                            for frame in codec.decode(pkt):
                                if self._is_aborted_epoch(epoch):
                                    break
                                mono = self._pyav_frame_to_float32_mono(frame)
                                if len(mono) > 0:
                                    tail_parts.append(mono)
                        if tail_parts and out_stream_holder["player"] is not None:
                            block_tail = np.concatenate(tail_parts)
                            dsp = out_stream_holder["dsp"](block_tail)
                            collected.append(dsp)
                            out_stream_holder["player"].push(dsp)
                finally:
                    try:
                        await gen.aclose()
                    except Exception:
                        pass

            try:
                self._run_coro_clean(_run_stream())
            finally:
                player_obj = out_stream_holder.get("player")
                if player_obj is not None:
                    if not self._is_aborted_epoch(epoch):
                        player_obj.finish_and_wait()
                    else:
                        player_obj.close()
                self.current_output_rms = 0.0

            if played_any and collected and not self._is_aborted_epoch(epoch):
                compacted = self._compact_pauses_pcm(np.concatenate(collected), stream_sr)
                self._cache_store(text, stream_sr, compacted)
            return played_any
        except Exception as exc:
            if not sys.is_finalizing() and "interpreter shutdown" not in str(exc).lower():
                logger.debug("EdgeTTS PyAV direct fallback: %s", exc)
            return False

    # =========================================================================
    # TIER 3: LOCAL OFFLINE KOKORO-82M NEURAL ENGINE (DDR5 RAM, 0 CREDITS)
    # =========================================================================
    def _synthesize_kokoro_pcm(self, text: str, epoch: int) -> Tuple[int, Optional[np.ndarray]]:
        """Synthesizes expressive human speech offline in DDR5 RAM using Kokoro-82M int8 ONNX."""
        if self._is_aborted_epoch(epoch):
            return 0, None
        engine = self._get_kokoro()
        if engine is None:
            return 0, None

        try:
            from agent.emotion_engine import emotion_engine

            is_anime = persona.is_anime_mode()
            prof = self.get_current_dsp()
            em = emotion_engine.current_emotion
            emo_voice = emotion_engine.get_voice_modulation(is_anime=is_anime)

            primary = prof.get("kokoro_voice", "af_heart" if is_anime else "am_onyx")
            blend = prof.get("kokoro_blend_voice", "af_nicole" if is_anime else "bm_george")
            if primary in engine.voices and blend in engine.voices:
                w_primary = 0.62 if is_anime else 0.65
                style_vec = w_primary * engine.get_voice_style(primary) + (1.0 - w_primary) * engine.get_voice_style(blend)
            else:
                style_vec = primary

            # Expressive emotional tempo shift (silky & unhurried in Ai mode, brisk authority for Ultron)
            if is_anime:
                speed_map = {
                    "excited": 1.09,
                    "playful": 1.01,
                    "happy": 1.04,
                    "flustered": 0.94,
                    "proud": 1.03,
                    "curious": 1.00,
                    "focused": 1.01,
                    "calm": 0.98,
                    "affectionate": 0.93,
                    "empathetic": 0.91,
                    "protective": 0.97,
                }
            else:
                speed_map = {
                    "excited": 1.12,
                    "playful": 1.08,
                    "happy": 1.06,
                    "flustered": 1.06,
                    "proud": 1.04,
                    "curious": 1.03,
                    "focused": 1.02,
                    "calm": 1.00,
                    "affectionate": 0.95,
                    "empathetic": 0.92,
                    "protective": 0.95,
                }
            speed = float(emo_voice.get("kokoro_speed", speed_map.get(em, 1.00 if is_anime else 1.02)))

            with self._kokoro_infer_lock:
                samples, sr = engine.create(text, voice=style_vec, speed=speed, lang="en-us")
            if self._is_aborted_epoch(epoch) or samples is None or len(samples) == 0:
                return 0, None
            dsp_pcm = self.apply_dsp(np.asarray(samples, dtype=np.float32), int(sr))
            dsp_pcm = self._compact_pauses_pcm(dsp_pcm, int(sr))
            self.last_engine_used = "kokoro"
            self._cache_store(text, int(sr), dsp_pcm)
            return int(sr), dsp_pcm
        except Exception as exc:
            logger.debug("Kokoro-82M synthesis error: %s", exc)
            return 0, None

    # =========================================================================
    # CLAUSE SYNTHESIS FOR PIPELINED STREAMING SESSION
    # =========================================================================
    def _synthesize_clause_pcm(self, text: str, epoch: int) -> Tuple[int, Optional[np.ndarray]]:
        """Synthesizes a spoken clause into float32 DSP-processed PCM across cache & free/credit tiers."""
        cached = self._cache_lookup(text)
        if cached is not None:
            return cached

        api_key = getattr(settings, "ELEVENLABS_API_KEY", "")
        prof = self.get_current_dsp()
        voice_id = prof.get("elevenlabs_voice_id", "")

        # 1. Credit-guarded ElevenLabs (~200-250ms warm)
        if api_key and voice_id and not self._is_aborted_epoch(epoch) and self._should_use_elevenlabs(text):
            from agent.emotion_engine import emotion_engine
            emo_voice = emotion_engine.get_voice_modulation(is_anime=persona.is_anime_mode())
            url = f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}/stream?output_format=pcm_24000&optimize_streaming_latency=4"
            payload = {
                "text": text,
                "model_id": prof.get("elevenlabs_model", "eleven_turbo_v2_5"),
                "voice_settings": {
                    "stability": emo_voice.get("stability", 0.45),
                    "similarity_boost": emo_voice.get("similarity_boost", 0.85),
                    "style": emo_voice.get("style", 0.35),
                    "use_speaker_boost": True,
                },
            }
            try:
                resp = self._http_session.post(
                    url,
                    headers={"xi-api-key": api_key, "Content-Type": "application/json"},
                    json=payload,
                    timeout=6.0,
                )
                if resp.status_code == 200 and resp.content and not self._is_aborted_epoch(epoch):
                    self._record_elevenlabs_response(200, "", len(text))
                    raw_bytes = resp.content
                    usable = (len(raw_bytes) // 2) * 2
                    samples = np.frombuffer(raw_bytes[:usable], dtype=np.int16).astype(np.float32) / 32768.0
                    dsp_pcm = self._compact_pauses_pcm(self.apply_dsp(samples, 24000), 24000)
                    self.last_engine_used = "elevenlabs"
                    self._cache_store(text, 24000, dsp_pcm)
                    return 24000, dsp_pcm
                else:
                    self._record_elevenlabs_response(resp.status_code, resp.text[:150], len(text))
            except Exception as exc:
                logger.warning("ElevenLabs prefetch fallback: %s", exc)

        # 2. Unlimited Free Online Neural Voice (Edge-TTS)
        if not self._is_aborted_epoch(epoch):
            try:
                raw_mp3 = self._run_coro_clean(self._generate_edge_tts_audio(text))
                if raw_mp3:
                    import soundfile as sf
                    data, sr = sf.read(io.BytesIO(raw_mp3), dtype="float32")
                    if len(data.shape) > 1:
                        data = np.mean(data, axis=1)
                    dsp_pcm = self._compact_pauses_pcm(self.apply_dsp(data, sr), sr)
                    self.last_engine_used = "edge_tts"
                    self._cache_store(text, sr, dsp_pcm)
                    return sr, dsp_pcm
            except Exception as exc:
                logger.debug("EdgeTTS synth loop failed: %s", exc)

        # 3. Unlimited Offline Neural Voice (Kokoro-82M ONNX in DDR5 RAM)
        if not self._is_aborted_epoch(epoch):
            sr_k, pcm_k = self._synthesize_kokoro_pcm(text, epoch)
            if pcm_k is not None and len(pcm_k) > 0:
                return sr_k, pcm_k

        return 0, None

    def _generate_elevenlabs_audio(self, text: str, voice_id: str) -> Optional[bytes]:
        """Legacy MP3 synthesis helper with credit guard preserved for backwards callers."""
        if not self._should_use_elevenlabs(text):
            return None
        try:
            from agent.emotion_engine import emotion_engine
            api_key = getattr(settings, "ELEVENLABS_API_KEY", "")
            if not api_key:
                return None
            emo_voice = emotion_engine.get_voice_modulation(is_anime=persona.is_anime_mode())
            url = f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}"
            payload = {
                "text": text,
                "model_id": "eleven_turbo_v2_5",
                "voice_settings": {
                    "stability": emo_voice.get("stability", 0.45),
                    "similarity_boost": emo_voice.get("similarity_boost", 0.85),
                    "style": emo_voice.get("style", 0.35),
                    "use_speaker_boost": True,
                },
            }
            resp = self._http_session.post(
                url,
                headers={"xi-api-key": api_key, "Content-Type": "application/json", "Accept": "audio/mpeg"},
                json=payload,
                timeout=5.0,
            )
            self._record_elevenlabs_response(resp.status_code, resp.text[:150], len(text))
            if resp.status_code == 200:
                return resp.content
        except Exception as exc:
            logger.warning("ElevenLabs synthesis error: %s. Falling back to Free Neural Voice.", exc)
        return None

    async def _generate_edge_tts_audio(self, text: str) -> Optional[bytes]:
        """Synthesizes raw MP3 bytes via edge-tts with live emotional prosody modulation."""
        try:
            import edge_tts
            from agent.emotion_engine import emotion_engine

            prof = self.get_current_dsp()
            voice = prof.get("voice_model", self.voice_model)
            emo_voice = emotion_engine.get_voice_modulation(is_anime=persona.is_anime_mode())
            rate = emo_voice.get("rate", prof.get("rate", self.rate_mod))
            pitch = emo_voice.get("pitch", prof.get("pitch", self.pitch_mod))
            volume = emo_voice.get("volume", prof.get("volume", "+0%"))
            communicate = edge_tts.Communicate(text=text, voice=voice, rate=rate, pitch=pitch, volume=volume)
            async def _collect() -> bytes:
                mp3_buffer = io.BytesIO()
                gen = communicate.stream()
                try:
                    async for chunk in gen:
                        if sys.is_finalizing():
                            break
                        if chunk["type"] == "audio":
                            mp3_buffer.write(chunk["data"])
                finally:
                    try:
                        await gen.aclose()
                    except Exception:
                        pass
                return mp3_buffer.getvalue()

            return await asyncio.wait_for(_collect(), timeout=8.0)
        except Exception as exc:
            if not sys.is_finalizing() and "interpreter shutdown" not in str(exc).lower():
                logger.error("EdgeTTS stream error: %s", exc)
            return None

    def _play_pcm_buffer(self, dsp_audio: np.ndarray, sr: int, epoch: int) -> None:
        """Plays buffered PCM audio cleanly at hardware-native samplerate via _StreamingRingPlayer."""
        if dsp_audio is None or len(dsp_audio) == 0 or self._is_aborted_epoch(epoch):
            return

        player: Optional[_StreamingRingPlayer] = None
        try:
            from voice.pcm_ring_buffer import trim_and_fade_zero_crossing

            compacted = self._compact_pauses_pcm(dsp_audio, sr)
            spliced = trim_and_fade_zero_crossing(compacted, sample_rate=sr, fade_ms=8.0)
            if len(spliced) == 0:
                return
            player = _StreamingRingPlayer(self, src_sr=sr, epoch=epoch, prebuffer_ms=80)
            player.push(spliced, is_single_batch=True)
            player.finish_and_wait()
        except Exception as exc:
            logger.error("Audio stream playback error: %s", exc)
            if player:
                player.close()

    def _speak_sapi_fallback(self, text: str, epoch: int) -> None:
        """Offline ultra-fast local Windows SAPI last-resort fallback."""
        if self._is_aborted_epoch(epoch) or sys.is_finalizing():
            return
        logger.info("Using instant local Windows SAPI speech fallback...")
        try:
            import win32com.client
            speaker = win32com.client.Dispatch("SAPI.SpVoice")
            speaker.Rate = 1
            speaker.Speak(text, 0)
            self.last_engine_used = "sapi"
        except Exception as sapi_err:
            logger.error("SAPI fallback failed: %s", sapi_err)

    def speak(self, text: str, block: bool = True) -> None:
        """
        Synthesizes and plays text cleanly across 5 zero-failure tiers:
        0. Persistent Disk/RAM WAV Cache (<3ms, 0 credits)
        1. ElevenLabs PCM stream (~210ms, ONLY when smart credit guard permits)
        2. Edge-TTS incremental PyAV direct PCM stream (~740ms, 0 credits, online)
        3. Kokoro-82M ONNX Neural Engine (0 credits, 100% offline DDR5 RAM)
        4. Local Windows SAPI offline safety net
        """
        if not text:
            return
        spoken_text = self._clean_text_for_speech(text)
        if not spoken_text:
            return

        self._abort_playback_event.clear()
        with self._epoch_lock:
            self._speech_epoch += 1
            epoch = self._speech_epoch

        def _worker() -> None:
            hardware_governor.pin_thread_affinity("audio")
            with self._playback_lock:
                self._abort_playback_event.clear()
                self.is_speaking = True
                logger.info("Ultron Vocalizing (%s): '%s'", self.tts_mode, spoken_text)

                try:
                    # 0. Instant RAM / SSD WAV cache check (<3ms, 0 credits)
                    cached = self._cache_lookup(spoken_text)
                    if cached is not None:
                        sr, pcm = cached
                        self._play_pcm_buffer(pcm, sr, epoch)
                        return

                    # 1. Credit-Guarded ElevenLabs PCM stream
                    prof = self.get_current_dsp()
                    voice_id = prof.get("elevenlabs_voice_id", "")
                    if voice_id and self._should_use_elevenlabs(spoken_text):
                        ok_el = self._stream_elevenlabs_pcm_direct(spoken_text, voice_id, epoch)
                        if ok_el or self._is_aborted_epoch(epoch):
                            return

                    # 2. Free Unlimited Edge-TTS Incremental PyAV direct stream (~740ms online)
                    if not self._is_aborted_epoch(epoch):
                        ok_edge = self._stream_edge_tts_pyav_direct(spoken_text, epoch)
                        if ok_edge or self._is_aborted_epoch(epoch):
                            return

                    # 3. Free Unlimited Offline Kokoro-82M ONNX Neural Engine
                    if not self._is_aborted_epoch(epoch):
                        sr_k, pcm_k = self._synthesize_kokoro_pcm(spoken_text, epoch)
                        if pcm_k is not None and len(pcm_k) > 0:
                            self._play_pcm_buffer(pcm_k, sr_k, epoch)
                            return

                    # 4. Last-resort Windows SAPI Offline Fallback
                    self._speak_sapi_fallback(spoken_text, epoch)
                finally:
                    self.current_output_rms = 0.0
                    self.is_speaking = False
                    self.last_speech_time = time.time()
                    try:
                        from voice.pcm_ring_buffer import REVERB_LOCKOUT_SEC, pcm_ring_buffer
                        pcm_ring_buffer.ref_speaker_rms = 0.0
                        pcm_ring_buffer.mic_reverb_lockout_until = time.monotonic() + REVERB_LOCKOUT_SEC
                    except Exception:
                        pass

        self.is_speaking = True
        if block:
            _worker()
        else:
            threading.Thread(target=_worker, name="TTSPlaybackThread", daemon=True).start()


ultron_voice = UltronVoiceTTS()
