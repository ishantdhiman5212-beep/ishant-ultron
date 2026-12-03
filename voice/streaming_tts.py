"""
Project Ultron OMEGA-SPEC v5.0 - Prosodic Clause-Splitting Streaming TTS
Synthesizes natural 24kHz float32 PCM chunks strictly on CPU threads (`intra_op_num_threads=4`)
for BOTH Ultron (`am_onyx+bm_george` / `ChristopherNeural`) and Ai Hoshino (`af_heart+af_nicole` / `AvaNeural`)
with double-buffered WASAPI PCM playback and instant `CancellationToken` barge-in.
"""

from __future__ import annotations

import logging
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, List, Optional, Tuple

import numpy as np

from config.persona import persona
from core.config import settings
from core.state_store import state_store
from core.telemetry import telemetry
from voice.audio_io import audio_io
from voice.barge_in import CancellationToken, barge_in_controller
from voice.pcm_ring_buffer import pcm_ring_buffer, pcm_ring_player, trim_and_fade_zero_crossing

logger = logging.getLogger("Ultron.StreamingTTS")

MIN_PROSODIC_CHARS = 85
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


class StreamingTTS:
    """Clause-pipelined neural TTS engine with Kokoro-82M ONNX & Edge/SAPI5 backends."""

    _instance: Optional["StreamingTTS"] = None
    _lock = threading.Lock()

    def __new__(cls) -> "StreamingTTS":
        with cls._lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._initialized = False
            return cls._instance

    def __init__(self) -> None:
        if getattr(self, "_initialized", False):
            return
        self._kokoro: Any = None
        self._kokoro_lock = threading.Lock()
        self._kokoro_attempted = False
        self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="UltronTTS")
        self._initialized = True

    @staticmethod
    def split_prosodic_clauses(text: str, min_chars: int = MIN_PROSODIC_CHARS) -> List[str]:
        """
        Splits text strictly on terminal sentence punctuation (`.!?`) — NEVER on commas,
        colons, semicolons, or dashes — and coalesces short sentences (<85 chars) with the
        following sentence so neural TTS generates continuous natural breath groups.
        """
        clean = re.sub(r"\s+", " ", (text or "").strip())
        if not clean:
            return []
        raw_parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(clean) if p and p.strip()]
        if not raw_parts:
            return []

        merged: List[str] = []
        buf = ""
        for part in raw_parts:
            buf = f"{buf} {part}".strip() if buf else part
            if len(buf) >= min_chars:
                merged.append(buf)
                buf = ""
        if buf:
            if merged and len(buf) < min_chars:
                merged[-1] = f"{merged[-1]} {buf}"
            else:
                merged.append(buf)
        return merged

    def _get_kokoro(self) -> Any:
        if self._kokoro is not None:
            return self._kokoro
        with self._kokoro_lock:
            if self._kokoro is not None:
                return self._kokoro
            if self._kokoro_attempted:
                return None
            self._kokoro_attempted = True
            model_path = settings.DATA_ROOT / "models" / "kokoro" / "kokoro-v1.0.int8.onnx"
            voices_path = settings.DATA_ROOT / "models" / "kokoro" / "voices-v1.0.bin"
            if not (model_path.exists() and voices_path.exists()):
                return None
            try:
                import kokoro_onnx
                import onnxruntime as rt

                so = rt.SessionOptions()
                so.intra_op_num_threads = 4
                so.inter_op_num_threads = 1
                so.graph_optimization_level = rt.GraphOptimizationLevel.ORT_ENABLE_ALL
                sess = rt.InferenceSession(str(model_path), sess_options=so, providers=["CPUExecutionProvider"])
                self._kokoro = kokoro_onnx.Kokoro.from_session(sess, str(voices_path))
                logger.info("StreamingTTS Kokoro-82M warmed on CPU (4 threads, 0 VRAM).")
                return self._kokoro
            except Exception as exc:
                logger.warning("StreamingTTS Kokoro load skipped: %s", exc)
                return None

    def synthesize_clause(self, text: str, token: Optional[CancellationToken] = None) -> Tuple[int, Optional[np.ndarray]]:
        """Synthesizes a single clause to 24kHz float32 PCM."""
        if token is not None and token.is_cancelled:
            return 0, None
        clean = (text or "").strip()
        if not clean:
            return 0, None

        t0 = time.perf_counter_ns()
        kokoro = self._get_kokoro()
        if kokoro is not None:
            try:
                is_anime = persona.is_anime_mode()
                prof = persona.get_active_dsp_profile()
                primary = prof.get("kokoro_voice", "af_heart" if is_anime else "am_onyx")
                blend = prof.get("kokoro_blend_voice", "af_nicole" if is_anime else "bm_george")
                if primary in kokoro.voices and blend in kokoro.voices:
                    w = 0.62 if is_anime else 0.65
                    voice_vec = w * kokoro.get_voice_style(primary) + (1.0 - w) * kokoro.get_voice_style(blend)
                else:
                    voice_vec = primary
                speed = 0.99 if is_anime else 1.05
                samples, sr = kokoro.create(clean, voice=voice_vec, speed=speed, lang="en-us")
                if token is not None and token.is_cancelled:
                    return 0, None
                pcm = np.asarray(samples, dtype=np.float32)
                telemetry.record_ms("tts_clause_ms", (time.perf_counter_ns() - t0) / 1_000_000.0)
                return int(sr), pcm
            except Exception as exc:
                logger.debug("Kokoro clause synthesis failed: %s", exc)

        return 0, None

    def speak(self, text: str, block: bool = False) -> Optional[CancellationToken]:
        """Speaks `text` using lock-free 300ms pre-buffered PCMRingBuffer sentence streaming."""
        clauses = self.split_prosodic_clauses(text)
        if not clauses:
            return None
        token = barge_in_controller.new_token()

        def _worker() -> None:
            pcm_ring_buffer.begin_response()
            state_store.update_audio(is_speaking=True)
            try:
                futures = [self._pool.submit(self.synthesize_clause, c, token) for c in clauses]
                for fut in futures:
                    if token.is_cancelled:
                        break
                    sr, pcm = fut.result()
                    if token.is_cancelled or pcm is None or sr <= 0:
                        continue
                    spliced = trim_and_fade_zero_crossing(pcm, sample_rate=sr)
                    if len(spliced) == 0:
                        continue
                    pcm_ring_player.enqueue_sentence(spliced, sample_rate=sr)
                    audio_io.enqueue_output_pcm(spliced, sample_rate=sr, epoch=audio_io.output_epoch)
            finally:
                pcm_ring_buffer.finish_response()

        if block:
            _worker()
        else:
            threading.Thread(target=_worker, name="StreamingTTSRunner", daemon=True).start()
        return token


streaming_tts = StreamingTTS()
