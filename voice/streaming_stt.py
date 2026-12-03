"""
Project Ultron OMEGA-SPEC v5.0 - Streaming Faster-Whisper STT with LocalAgreement-2
Features:
- Automatic GPU (`cuda`, `int8_float16`, `small.en`, or `base.en` if free VRAM < 1600 MB)
  with dynamic Stage-2 VRAM hot-swap to `cpu` (`int8`, `cpu_threads=8`)
- LocalAgreement-2 partial word streamer emitting stable prefixes every ~120ms
- Phonetic & contextual phrase healing integrated on final & partial outputs
- Anti-hallucination filter (`no_speech_prob`, Whisper artifact phrases)
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any, Callable, List, Optional, Tuple

import numpy as np

from core.config import settings
from core.event_bus import EventPriority, event_bus
from core.state_store import state_store
from core.telemetry import telemetry
from core.vram_guard import VRAMSnapshot, vram_guard
from voice.hallucination_filter import (
    HALLUCINATION_EXACT_BLACKLIST,
    WHISPER_DECODER_PARAMS,
    check_voiced_audio_gate,
    filter_whisper_segments,
)
from voice.pcm_ring_buffer import is_tts_active
from voice.phonetic_corrector import phonetic_corrector

logger = logging.getLogger("Ultron.StreamingSTT")

HALLUCINATION_PHRASES = HALLUCINATION_EXACT_BLACKLIST


class LocalAgreementTracker:
    """
    Implements Streaming LocalAgreement-2:
    Commits the Longest Common Prefix (LCP) of words agreed upon across at least
    two consecutive partial transcription hypotheses, eliminating jittery word flicker.
    """

    def __init__(self) -> None:
        self._prev_words: List[str] = []
        self._committed_words: List[str] = []

    def reset(self) -> None:
        self._prev_words.clear()
        self._committed_words.clear()

    def update(self, hypothesis_text: str) -> Tuple[str, str]:
        """
        Updates tracker with latest raw hypothesis string.
        Returns `(committed_prefix, unstable_tail)`.
        """
        words = [w for w in (hypothesis_text or "").strip().split() if w]
        if not words:
            return " ".join(self._committed_words), ""

        if self._prev_words:
            lcp_len = 0
            limit = min(len(self._prev_words), len(words))
            while lcp_len < limit and self._prev_words[lcp_len].lower() == words[lcp_len].lower():
                lcp_len += 1
            if lcp_len > len(self._committed_words):
                self._committed_words = words[:lcp_len]

        self._prev_words = words
        committed = " ".join(self._committed_words)
        tail_start = min(len(self._committed_words), len(words))
        unstable = " ".join(words[tail_start:])
        return committed, unstable

    @property
    def committed_text(self) -> str:
        return " ".join(self._committed_words)


class StreamingWhisperSTT:
    """CUDA-accelerated Faster-Whisper engine with dynamic CPU failover and LocalAgreement-2."""

    _instance: Optional["StreamingWhisperSTT"] = None
    _lock = threading.Lock()

    def __new__(cls) -> "StreamingWhisperSTT":
        with cls._lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._initialized = False
            return cls._instance

    def __init__(self) -> None:
        if getattr(self, "_initialized", False):
            return

        self.model_size: str = "small.en"
        self.device: str = "cpu"
        self.compute_type: str = "int8"
        self.cpu_threads: int = 4
        self.num_workers: int = 1

        self._model: Any = None
        self._load_lock = threading.Lock()
        self._transcribe_lock = threading.Lock()
        self._warmed: bool = False
        self.agreement = LocalAgreementTracker()
        self._select_initial_hardware_profile()
        vram_guard.register_stage2_callback(self._on_vram_emergency)
        self._initialized = True

    def _select_initial_hardware_profile(self) -> None:
        """Selects CUDA int8_float16 vs CPU int8 via HardwareGovernor Elastic Burst-VRAM policy."""
        from core.hardware_governor import hardware_governor

        profile = hardware_governor.select_optimal_device("stt_whisper")
        want_cuda = profile.get("device") == "cuda"
        cuda_ok = False
        if want_cuda:
            try:
                import ctranslate2

                cuda_ok = "int8_float16" in ctranslate2.get_supported_compute_types("cuda")
            except Exception:
                cuda_ok = False

        if want_cuda and cuda_ok:
            snap = vram_guard.sample_vram()
            self.device = "cuda"
            self.compute_type = str(profile.get("compute_type", "int8_float16"))
            self.cpu_threads = int(profile.get("cpu_threads", 4))
            self.model_size = "small.en" if snap.free_mb >= float(settings.WHISPER_VRAM_MIN_FREE_MB) else "base.en"
        else:
            self.device = "cpu"
            self.compute_type = "int8"
            self.cpu_threads = int(profile.get("cpu_threads", 6))
            self.model_size = "small.en"

        state_store.update_audio(stt_device=self.device, stt_model=self.model_size)

    def _on_vram_emergency(self, snap: VRAMSnapshot) -> None:
        """Stage-2 VRAM Watchdog callback: migrates Whisper CUDA -> CPU INT8 immediately."""
        if self.device == "cpu":
            return
        logger.warning(
            "Stage-2 VRAM emergency (free=%.1f MB): migrating Faster-Whisper from CUDA to CPU INT8.",
            snap.free_mb,
        )
        self.migrate_to_cpu()

    def migrate_to_cpu(self) -> bool:
        """Dynamically hot-swaps Whisper model onto CPU INT8 (0 MB VRAM) and flushes CUDA cache."""
        import gc
        import sys

        with self._load_lock:
            self.device = "cpu"
            self.compute_type = "int8"
            self.cpu_threads = 6
            self._model = None
            self._warmed = False
        gc.collect()
        if "torch" in sys.modules:
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
        state_store.update_audio(stt_device="cpu", stt_model=self.model_size)
        return True

    def _ensure_model_loaded(self) -> Any:
        if self._model is not None:
            return self._model

        with self._load_lock:
            if self._model is not None:
                return self._model
            try:
                from faster_whisper import WhisperModel

                download_root = str(settings.DATA_ROOT / "models" / "whisper")
                try:
                    self._model = WhisperModel(
                        self.model_size,
                        device=self.device,
                        compute_type=self.compute_type,
                        cpu_threads=self.cpu_threads,
                        num_workers=self.num_workers,
                        download_root=download_root,
                    )
                except Exception as cuda_exc:
                    if self.device != "cpu":
                        logger.warning("CUDA Whisper load failed (%s); falling back to CPU INT8.", cuda_exc)
                        self.device = "cpu"
                        self.compute_type = "int8"
                        self.cpu_threads = 8
                        self._model = WhisperModel(
                            self.model_size,
                            device="cpu",
                            compute_type="int8",
                            cpu_threads=8,
                            download_root=download_root,
                        )
                    else:
                        raise
                state_store.update_audio(stt_device=self.device, stt_model=self.model_size)
                logger.info("StreamingWhisperSTT loaded '%s' on %s (%s).", self.model_size, self.device, self.compute_type)
            except Exception as exc:
                logger.error("Failed loading Faster-Whisper: %s", exc)
                self._model = "FALLBACK"
        return self._model

    def prewarm(self) -> bool:
        if self._warmed:
            return True
        model = self._ensure_model_loaded()
        if model == "FALLBACK":
            return False
        try:
            dummy = (np.sin(2.0 * np.pi * 220.0 * np.linspace(0, 0.4, 6400)) * 0.02).astype(np.float32)
            segs, _ = model.transcribe(dummy, beam_size=1, best_of=1, language="en", vad_filter=False)
            list(segs)
            self._warmed = True
            return True
        except Exception:
            return False

    @staticmethod
    def _prepare_audio(audio_data: np.ndarray, sample_rate: int = 16000) -> Optional[np.ndarray]:
        if audio_data is None or len(audio_data) == 0:
            return None
        if audio_data.dtype != np.float32:
            if np.issubdtype(audio_data.dtype, np.integer):
                audio_float = audio_data.astype(np.float32) / float(np.iinfo(audio_data.dtype).max)
            else:
                audio_float = audio_data.astype(np.float32)
        else:
            audio_float = audio_data

        if sample_rate != 16000 and len(audio_float) > 16:
            target_len = int(len(audio_float) * 16000.0 / float(sample_rate))
            x_old = np.linspace(0.0, 1.0, len(audio_float))
            x_new = np.linspace(0.0, 1.0, target_len)
            audio_float = np.interp(x_new, x_old, audio_float).astype(np.float32)

        rms = float(np.sqrt(np.mean(audio_float ** 2)))
        peak = float(np.max(np.abs(audio_float)))
        if rms < 0.0008 or peak < 0.002:
            return None

        if 0.002 <= peak < 0.10:
            gain = min(8.0, 0.40 / peak)
            audio_float = np.clip(audio_float * gain, -0.95, 0.95)
        return audio_float

    def transcribe_partial(
        self,
        audio_window: np.ndarray,
        sample_rate: int = 16000,
    ) -> Tuple[str, str]:
        """
        Runs fast beam=1 inference on an active speech window and updates LocalAgreement-2.
        Pauses automatically while TTS is speaking (`is_tts_active()`).
        Returns `(committed_text, full_hypothesis)`.
        """
        if is_tts_active():
            return self.agreement.committed_text, ""
        raw = self.transcribe(audio_window, sample_rate=sample_rate, fast_interim=True, heal_phonetics=True)
        committed, _ = self.agreement.update(raw)
        if committed or raw:
            display = committed or raw
            state_store.update_audio(partial_transcript=display)
            event_bus.publish(
                topic="ui/live_caption",
                payload={"text": display, "committed": committed, "hypothesis": raw, "is_final": False, "visible": True},
                priority=EventPriority.HIGH,
                source="streaming_stt",
            )
        return committed, raw

    def transcribe(
        self,
        audio_data: np.ndarray,
        sample_rate: int = 16000,
        fast_interim: bool = False,
        heal_phonetics: bool = True,
    ) -> str:
        """Transcribes 1D audio with 6-Layer Anti-Hallucination Firewall & phonetic repair."""
        audio_float = self._prepare_audio(audio_data, sample_rate=sample_rate)
        if audio_float is None:
            return ""
        if not fast_interim and len(audio_float) < int(16000 * 0.20):
            return ""

        model = self._ensure_model_loaded()
        if model == "FALLBACK":
            return ""

        t0 = time.perf_counter_ns()
        if fast_interim:
            if not self._transcribe_lock.acquire(blocking=False):
                return ""
            lock_acquired = True
        else:
            self._transcribe_lock.acquire()
            lock_acquired = True

        try:
            segments, _ = model.transcribe(
                audio_float,
                language="en",
                initial_prompt="Ultron, Ai Hoshino, Ishu, Chrome, YouTube, Blender, Notepad, VS Code, volume.",
                **WHISPER_DECODER_PARAMS,
            )
            transcript = filter_whisper_segments(segments)
        except Exception as exc:
            logger.error("Whisper transcription error: %s", exc)
            return ""
        finally:
            if lock_acquired:
                self._transcribe_lock.release()

        if not transcript:
            return ""

        if heal_phonetics and transcript:
            transcript = phonetic_corrector.heal(transcript)

        elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        telemetry.record_ms("stt_interim_ms" if fast_interim else "stt_final_ms", elapsed_ms)

        if not fast_interim and transcript:
            state_store.update_audio(final_transcript=transcript, partial_transcript="")
        return transcript

    def stream_utterance(
        self,
        chunk_iterator: Any,
        on_partial: Optional[Callable[[str], None]] = None,
        sample_rate: int = 16000,
    ) -> str:
        """
        Consumes streaming audio chunks, emits LocalAgreement-2 partials every 120ms,
        and returns the final phonetically-healed transcript.
        """
        self.agreement.reset()
        collected: List[np.ndarray] = []
        last_decode_ts = time.perf_counter()
        interval_sec = float(settings.STT_PARTIAL_INTERVAL_MS) / 1000.0

        for chunk in chunk_iterator:
            arr = np.asarray(chunk, dtype=np.float32).ravel()
            if len(arr):
                collected.append(arr)
            now = time.perf_counter()
            if (now - last_decode_ts) >= interval_sec and collected:
                last_decode_ts = now
                window = np.concatenate(collected)
                committed, hyp = self.transcribe_partial(window, sample_rate=sample_rate)
                if on_partial and (committed or hyp):
                    on_partial(committed or hyp)

        if not collected:
            return ""
        full_audio = np.concatenate(collected)
        return self.transcribe(full_audio, sample_rate=sample_rate, fast_interim=False, heal_phonetics=True)


streaming_stt = StreamingWhisperSTT()
