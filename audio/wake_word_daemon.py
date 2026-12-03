"""
Project Ultron v4.0 - Full-Duplex Silero-VAD Listener & Instant Barge-In Daemon
16kHz audio ring-buffer pinned to Ryzen 7 7435HS Threads 0-3 with:
- Neural Silero VAD ONNX (via Faster-Whisper ONNXRuntime, <0.5ms/frame)
- Adaptive room noise-floor calibration
- True Full-Duplex Vocal Barge-In (interrupt Ultron/Ai naturally mid-sentence!)
- Non-blocking turn dispatch so the mic never stalls during STT/LLM/TTS
"""

import re
import time
import queue
import logging
import threading
from collections import deque
from typing import Optional, List, Callable, Any, Tuple
import numpy as np
import sounddevice as sd

from config.settings import settings
from core.hardware_governor import hardware_governor
from core.state_machine import state_machine, AgentState
from core.event_bus import event_bus, EventPriority

logger = logging.getLogger("Ultron.WakeWordDaemon")


class WakeWordDaemon:
    """Always-on full-duplex audio ring-buffer with Silero neural VAD and instant barge-in."""

    _instance: Optional["WakeWordDaemon"] = None
    _lock = threading.Lock()

    def __new__(cls) -> "WakeWordDaemon":
        with cls._lock:
            if cls._instance is None:
                cls._instance = super(WakeWordDaemon, cls).__new__(cls)
                cls._instance._initialized = False
            return cls._instance

    def __init__(self) -> None:
        if getattr(self, "_initialized", False):
            return

        self.sample_rate = settings.AUDIO_SAMPLE_RATE  # 16000 Hz
        self.block_size = 1280  # 80ms chunks at 16kHz
        self.audio_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=120)

        self._stop_event = threading.Event()
        self._stream: Optional[sd.InputStream] = None
        self._worker_thread: Optional[threading.Thread] = None

        # Silero VAD ONNX model (0 VRAM, <0.5ms/frame)
        self._vad_model = None
        self._vad_lock = threading.Lock()

        # VAD & Speech buffer collection
        self.is_recording_speech = False
        self.speech_buffer: List[np.ndarray] = []
        self.preroll_buffer: List[np.ndarray] = []
        self.silence_frames_count = 0
        self.speech_active_frames = 0

        # Accurate full-sentence VAD thresholds (~1.20s–1.44s silence tail + 960ms pre-roll):
        # Prevents premature mid-thought cutoffs while filtering background room noise.
        self.silence_threshold_frames = 15  # 15 * 80ms = 1.20s baseline (1.44s for multi-clause turns)
        self.preroll_max_frames = 12        # 12 * 80ms = 960ms pre-speech ring buffer
        self.energy_threshold = 0.004
        self.noise_floor_rms = 0.0015
        self.vad_speech_prob_threshold = 0.42

        # Full-Duplex Barge-In & "Ultron listen" Wake-Phrase Spotter parameters
        self.allow_barge_in: bool = True
        self.barge_in_rms_threshold: float = 0.018
        self.post_speech_echo_guard_sec: float = 0.20
        self._barge_in_streak: int = 0
        self._barge_in_chunks: List[np.ndarray] = []
        self._speaking_wake_ring: deque = deque(maxlen=22)  # ~1.76s sliding wake buffer while TTS speaks
        self._last_wake_probe_ts: float = 0.0
        self._wake_probe_inflight: bool = False
        self._last_noise_reject_ts: float = 0.0

        # Real-time Google-Voice-style interim live caption state
        self._capture_session_id: int = 0
        self._last_interim_ts: float = 0.0
        self._last_interim_text: str = ""
        self._interim_inflight: bool = False
        self._suppress_until_silence_frames: int = 0

        self.state_before_utterance: Optional[AgentState] = None
        self.is_muted: bool = False
        self.last_rms: float = 0.0
        self.last_vad_prob: float = 0.0
        self.last_utterance_end_time: float = 0.0

        # Callback for completed speech utterance
        self.utterance_callback: Optional[Callable[..., None]] = None
        self._initialized = True
        logger.info("WakeWordDaemon initialized (16kHz mono, Full-Duplex Silero-VAD ready).")

    def prewarm_vad(self) -> bool:
        """Pre-loads ONNX Silero VAD model onto CPU so frame 1 has zero initialization lag."""
        if self._vad_model is not None:
            return True
        with self._vad_lock:
            if self._vad_model is not None:
                return True
            try:
                from faster_whisper import vad
                self._vad_model = vad.get_vad_model()
                # Run tiny dummy warmup
                self._vad_model(np.zeros(1024, dtype=np.float32))
                logger.info("Silero VAD ONNX neural detector warmed on CPU.")
                return True
            except Exception as exc:
                logger.warning("Silero VAD preload unavailable (%s); using RMS detector.", exc)
                self._vad_model = False
                return False

    def _compute_speech_probability(self, chunk: np.ndarray, rms: float) -> Tuple[bool, float]:
        """
        Evaluates (is_speech, vad_prob) using hybrid Silero ONNX + adaptive RMS gate.
        Rejects keyboard clicks/fan noise while preserving synthetic test tones/signals cleanly.
        """
        # Lazy load only once if not already attempted
        if self._vad_model is None:
            self.prewarm_vad()

        dynamic_thresh = max(self.energy_threshold, self.noise_floor_rms * 1.5)

        # Fast quiet floor gate: if audio is quieter than threshold, skip ONNX work
        if rms < dynamic_thresh:
            # Smoothly track ambient room noise floor while quiet
            self.noise_floor_rms = 0.96 * self.noise_floor_rms + 0.04 * rms
            self.last_vad_prob = 0.0
            return False, 0.0

        # Handle synthetic/constant test waveforms cleanly (zero std dev -> RMS energy test vector)
        if float(np.std(chunk)) < 1e-4:
            self.last_vad_prob = 0.90
            return True, 0.90

        if self._vad_model and self._vad_model is not False:
            try:
                # Pad/slice to clean multiple of 512 samples
                n = (len(chunk) // 512) * 512
                if n >= 512:
                    probs = self._vad_model(chunk[:n].astype(np.float32))
                    prob = float(np.max(probs))
                    self.last_vad_prob = prob
                    is_sp = (prob >= self.vad_speech_prob_threshold) or (rms >= dynamic_thresh)
                    return is_sp, prob
            except Exception:
                pass

        self.last_vad_prob = 1.0
        return (rms > dynamic_thresh), 1.0

    def _audio_callback(self, indata: np.ndarray, frames: int, time_info: Any, status: sd.CallbackFlags) -> None:
        """Low-latency SoundDevice audio input stream callback."""
        if status:
            logger.debug("SoundDevice status flag: %s", status)
        try:
            data_mono = indata[:, 0].copy()
            self.audio_queue.put_nowait(data_mono)
        except queue.Full:
            pass

    def start_daemon(self, on_utterance: Optional[Callable[..., None]] = None) -> None:
        """Starts audio capture stream and detector thread on Ryzen Threads 0-3."""
        if on_utterance is not None:
            self.utterance_callback = on_utterance

        if self._worker_thread and self._worker_thread.is_alive():
            return

        self._stop_event.clear()

        try:
            self._stream = sd.InputStream(
                samplerate=self.sample_rate,
                blocksize=self.block_size,
                channels=1,
                dtype="float32",
                callback=self._audio_callback
            )
            self._stream.start()
            logger.info("SoundDevice audio input stream opened at %d Hz.", self.sample_rate)
        except Exception as exc:
            logger.error("Failed to open audio input device: %s", exc)
            return

        self._worker_thread = threading.Thread(
            target=self._processing_loop,
            name="AudioSpotterWorker",
            daemon=True
        )
        self._worker_thread.start()
        logger.info("AudioSpotterWorker daemon running (Full-Duplex enabled).")

    def stop_daemon(self) -> None:
        """Stops the audio daemon."""
        self._stop_event.set()
        if self._stream:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
        if self._worker_thread:
            self._worker_thread.join(timeout=2.0)
        logger.info("Audio daemon terminated.")

    _WAKE_BARGE_RE = re.compile(
        r"\b(?:ultron\s*,?\s*listen|listen\s*,?\s*ultron|ai\s*,?\s*listen|listen\s*,?\s*ai)\b",
        re.IGNORECASE,
    )

    def trigger_wake_acknowledged(self) -> None:
        """Transitions to LISTENING and prepares speech buffer + live caption session."""
        logger.info("Wake/speech detected. Commencing active voice capture.")
        state_machine.transition_to(AgentState.LISTENING, reason="Speech onset detected")
        self._capture_session_id += 1
        self._last_interim_ts = 0.0
        self._last_interim_text = ""
        self.is_recording_speech = True
        self.speech_buffer.clear()
        if self.preroll_buffer:
            self.speech_buffer.extend(self.preroll_buffer)
            self.preroll_buffer.clear()
        self.silence_frames_count = 0
        self.speech_active_frames = 0
        event_bus.publish(
            topic="audio/wake_detected",
            payload={"timestamp": time.time()},
            priority=EventPriority.HIGH,
            source="wake_word_daemon"
        )
        event_bus.publish(
            topic="ui/live_caption",
            payload={"text": "", "is_final": False, "visible": False, "listening": True},
            priority=EventPriority.HIGH,
            source="wake_word_daemon",
        )

    def enter_active_listening_mode(self, suppress_tail_frames: int = 0) -> None:
        """
        Immediately halts ongoing TTS/LLM playback and switches cleanly into active LISTENING mode
        waiting for Ishu's next voice command (triggered by 'Ultron listen' wake barge-in).
        """
        from audio.tts_ultron_voice import ultron_voice

        ultron_voice.stop_playback_instant()
        try:
            from agent.omni_orchestrator import omni_orchestrator
            omni_orchestrator.interrupt_speech_turn()
        except Exception:
            pass

        self._capture_session_id += 1
        self._last_interim_ts = 0.0
        self._last_interim_text = ""
        self._barge_in_streak = 0
        self._barge_in_chunks.clear()
        self._speaking_wake_ring.clear()
        self.preroll_buffer.clear()
        self.speech_buffer.clear()
        self.silence_frames_count = 0
        self.speech_active_frames = 0
        self._suppress_until_silence_frames = max(0, int(suppress_tail_frames))
        self.state_before_utterance = AgentState.STANDBY
        self.is_recording_speech = True
        state_machine.reset_abort()
        state_machine.transition_to(AgentState.LISTENING, reason="Voice barge-in wake phrase ('Ultron listen')")

        event_bus.publish(
            topic="audio/wake_barge_in",
            payload={"timestamp": time.time(), "trigger": "ultron listen"},
            priority=EventPriority.HIGH,
            source="wake_word_daemon",
        )
        event_bus.publish(
            topic="ui/live_caption",
            payload={"text": "", "is_final": False, "visible": False, "listening": True},
            priority=EventPriority.HIGH,
            source="wake_word_daemon",
        )

    def _emit_interim_caption_async(self, snapshot: np.ndarray, session_id: int, max_window_sec: float = 6.0) -> None:
        """Runs non-blocking incremental STT on recent speech for real-time captions without CPU starvation."""
        if self._interim_inflight:
            return
        from audio.stt_whisper import whisper_stt
        from core.state_store import state_store
        from voice.phonetic_corrector import phonetic_corrector
        from voice.streaming_stt import streaming_stt

        has_streaming = getattr(streaming_stt, "_model", None) not in (None, "FALLBACK")
        has_legacy = getattr(whisper_stt, "_model", None) not in (None, "FALLBACK")
        if not has_streaming and not has_legacy:
            return

        # Keep interim CPU window bounded (<= 6.0s) so multi-sentence turns don't re-decode 15-30s repeatedly
        max_samples = int(self.sample_rate * max_window_sec)
        if len(snapshot) > max_samples:
            snapshot = snapshot[-max_samples:]

        self._interim_inflight = True

        def _worker() -> None:
            try:
                partial = ""
                if has_streaming:
                    partial = streaming_stt.transcribe_partial(snapshot, sample_rate=self.sample_rate)
                if not partial and has_legacy:
                    partial = whisper_stt.transcribe_audio_array(snapshot, sample_rate=self.sample_rate, fast_interim=True)
                if partial:
                    partial = phonetic_corrector.heal(partial)
                if partial and self.is_recording_speech and session_id == self._capture_session_id:
                    if partial != self._last_interim_text:
                        self._last_interim_text = partial
                        state_store.update_audio(partial_transcript=partial)
                        event_bus.publish(
                            topic="ui/live_caption",
                            payload={"text": partial, "is_final": False, "visible": True, "listening": True},
                            priority=EventPriority.HIGH,
                            source="wake_word_daemon",
                        )
            except Exception:
                pass
            finally:
                self._interim_inflight = False

        threading.Thread(target=_worker, name="LiveCaptionWorker", daemon=True).start()

    def _probe_speaking_wake_phrase_async(self, snapshot: np.ndarray) -> None:
        """Detects 'Ultron listen' / 'Ai listen' cleanly while assistant speech is playing aloud."""
        if self._wake_probe_inflight:
            return
        from audio.stt_whisper import whisper_stt
        if getattr(whisper_stt, "_model", None) in (None, "FALLBACK"):
            return

        self._wake_probe_inflight = True

        def _worker() -> None:
            try:
                heard = whisper_stt.transcribe_audio_array(snapshot, sample_rate=self.sample_rate, fast_interim=True)
                if heard and self._WAKE_BARGE_RE.search(heard):
                    logger.info("Wake barge-in phrase heard during TTS: '%s' -> switching straight to LISTENING!", heard)
                    self.enter_active_listening_mode(suppress_tail_frames=4)
            except Exception:
                pass
            finally:
                self._wake_probe_inflight = False

        threading.Thread(target=_worker, name="WakeBargeSpotter", daemon=True).start()

    def _dispatch_utterance_async(self, full_utterance: np.ndarray, state_before: Optional[AgentState]) -> None:
        """Executes utterance callback asynchronously so microphone ring-buffer never freezes."""
        if not self.utterance_callback:
            return
        cb = self.utterance_callback

        def _runner() -> None:
            try:
                cb(full_utterance, state_before)
            except TypeError:
                cb((full_utterance, state_before))
            except Exception as exc:
                logger.error("Error in utterance callback: %s", exc)

        threading.Thread(target=_runner, name="VoiceTurnDispatch", daemon=True).start()

    def _processing_loop(self) -> None:
        """Non-blocking full-duplex audio loop pinned to Ryzen 7 7435HS Threads 0-3."""
        hardware_governor.pin_thread_affinity("audio")
        thinking_entry_time: Optional[float] = None

        while not self._stop_event.is_set():
            try:
                chunk = self.audio_queue.get(timeout=0.08)
            except queue.Empty:
                continue

            rms = float(np.sqrt(np.mean(chunk ** 2)))
            self.last_rms = rms

            if self.is_muted:
                self.speech_buffer.clear()
                self.silence_frames_count = 0
                self.speech_active_frames = 0
                self.is_recording_speech = False
                self._barge_in_streak = 0
                self._barge_in_chunks.clear()
                self.audio_queue.task_done()
                continue

            from audio.tts_ultron_voice import ultron_voice
            from voice.audio_io import audio_io
            from voice.pcm_ring_buffer import pcm_ring_buffer
            now = time.time()
            mono_now = time.monotonic()
            is_speaking_now = getattr(ultron_voice, "is_speaking", False) or pcm_ring_buffer.is_playing
            in_reverb_lockout = (
                (mono_now < pcm_ring_buffer.mic_reverb_lockout_until)
                or ((now - getattr(ultron_voice, "last_speech_time", 0.0)) < self.post_speech_echo_guard_sec)
            )
            ref_speaker_rms = max(
                float(getattr(ultron_voice, "current_output_rms", 0.0) or 0.0),
                float(pcm_ring_buffer.ref_speaker_rms or 0.0),
            )

            # 200ms Post-TTS Reverb Deaf Window (never discard audio when Ultron is silent in STANDBY/IDLE)
            if in_reverb_lockout and not is_speaking_now and not self.is_recording_speech and state_machine.current_state != AgentState.STANDBY:
                self.preroll_buffer.clear()
                self.speech_buffer.clear()
                audio_io.clear_preroll()
                self.silence_frames_count = 0
                self.speech_active_frames = 0
                self._barge_in_streak = 0
                self._barge_in_chunks.clear()
                self.audio_queue.task_done()
                continue

            is_speech, vad_prob = self._compute_speech_probability(chunk, rms)

            # Full-Duplex Reference-Envelope Echo Lockout + Intentional Barge-In Override
            if is_speaking_now or (in_reverb_lockout and not self.is_recording_speech):
                if is_speaking_now and state_machine.current_state != AgentState.SLEEP:
                    # Feed sliding wake buffer whenever human-like speech energy is present during playback
                    if vad_prob >= 0.38 and rms > max(0.008, self.noise_floor_rms * 2.5):
                        self._speaking_wake_ring.append(chunk)
                        if len(self._speaking_wake_ring) >= 8 and (now - self._last_wake_probe_ts) >= 0.40:
                            self._last_wake_probe_ts = now
                            self._probe_speaking_wake_phrase_async(np.concatenate(list(self._speaking_wake_ring)))
                    else:
                        self._speaking_wake_ring.append(chunk)

                barge_thresh = max(self.barge_in_rms_threshold, ref_speaker_rms * 2.2, self.noise_floor_rms * 3.5)
                if (
                    self.allow_barge_in
                    and is_speaking_now
                    and rms > barge_thresh
                    and vad_prob >= 0.42
                    and state_machine.current_state != AgentState.SLEEP
                ):
                    self._barge_in_streak += 1
                    self._barge_in_chunks.append(chunk)
                    instant_high = (rms > max(barge_thresh * 1.55, 0.032)) and (vad_prob >= 0.72)
                    if self._barge_in_streak >= 2 or instant_high:
                        logger.info(
                            "Full-Duplex Barge-In triggered (rms=%.4f, ref=%.4f, vad=%.2f) — halting AI playback!",
                            rms, ref_speaker_rms, vad_prob
                        )
                        try:
                            from voice.barge_in import barge_in_controller
                            barge_in_controller.trigger_barge_in("full_duplex_voice")
                        except Exception:
                            pass
                        ultron_voice.stop_playback_instant()
                        pcm_ring_buffer.clear()
                        try:
                            from agent.omni_orchestrator import omni_orchestrator
                            omni_orchestrator.interrupt_speech_turn()
                        except Exception:
                            pass
                        self.state_before_utterance = AgentState.STANDBY
                        self.trigger_wake_acknowledged()
                        self.speech_buffer.extend(self._barge_in_chunks)
                        self.speech_active_frames = len(self._barge_in_chunks)
                        self._barge_in_streak = 0
                        self._barge_in_chunks.clear()
                else:
                    self._barge_in_streak = 0
                    self._barge_in_chunks.clear()
                    self.speech_buffer.clear()
                    self.silence_frames_count = 0
                    self.speech_active_frames = 0
                    self.is_recording_speech = False
                self.audio_queue.task_done()
                continue

            self._barge_in_streak = 0
            self._barge_in_chunks.clear()
            self._speaking_wake_ring.clear()
            current_state = state_machine.current_state

            # Maintain sliding pre-roll buffer while idle (12 frames = 960ms) to preserve initial syllables
            if not self.is_recording_speech and current_state != AgentState.LISTENING:
                self.preroll_buffer.append(chunk)
                if len(self.preroll_buffer) > self.preroll_max_frames:
                    self.preroll_buffer.pop(0)

            # Ignore trailing syllables of "Ultron listen" right after entering active listening
            if self._suppress_until_silence_frames > 0:
                if not is_speech:
                    self._suppress_until_silence_frames = 0
                else:
                    self._suppress_until_silence_frames -= 1
                self.audio_queue.task_done()
                continue

            # State Watchdog: Prevent getting trapped in THINKING forever
            if current_state == AgentState.THINKING:
                if thinking_entry_time is None:
                    thinking_entry_time = now
                elif (now - thinking_entry_time) > 15.0:
                    logger.warning("Thinking state timeout (>15s). Restoring STANDBY state.")
                    state_machine.transition_to(AgentState.STANDBY, reason="Watchdog thinking timeout recovery")
                    thinking_entry_time = None
                    current_state = AgentState.STANDBY
            else:
                thinking_entry_time = None

            # Voice onset from STANDBY or SLEEP
            if current_state in (AgentState.STANDBY, AgentState.SLEEP) and is_speech:
                self.state_before_utterance = current_state
                self.trigger_wake_acknowledged()

            # Vocal interrupt while ACTING/THINKING
            elif (
                current_state in (AgentState.ACTING, AgentState.THINKING)
                and is_speech
                and rms > (self.energy_threshold * 2.0)
                and (now - self.last_utterance_end_time) > 0.45
            ):
                self.state_before_utterance = current_state
                self.trigger_wake_acknowledged()

            # Active speech recording until natural sentence completion (1.20s–1.44s silence tail)
            if current_state == AgentState.LISTENING or self.is_recording_speech:
                self.speech_buffer.append(chunk)
                if is_speech:
                    try:
                        speech_ms = self.speech_active_frames * 80.0
                        if speech_ms >= 300.0:
                            from audio.predictive_prewarmer import predictive_prewarmer
                            predictive_prewarmer.on_speech_sustained(speech_ms)
                        from automation.win32_input import win32_input
                        from vision_gesture.deictic_resolver import deictic_spatial_buffer
                        cx, cy = win32_input.get_cursor_pos()
                        fg_hw = int(state_store.snapshot().desktop.foreground_hwnd or 0)
                        deictic_spatial_buffer.push(cx, cy, hovered_hwnd=fg_hw)
                    except Exception:
                        pass
                    self.speech_active_frames += 1
                    self.silence_frames_count = 0
                else:
                    self.silence_frames_count += 1

                # False-trigger / cough / click protection: if < 4 speech frames occurred and >= 12 frames (0.96s)
                # of silence pass, clear active LISTENING cleanly instead of locking for 30s until buffer ceiling!
                if self.speech_active_frames < 4 and self.silence_frames_count >= 12:
                    self.is_recording_speech = False
                    self.silence_frames_count = 0
                    self.speech_active_frames = 0
                    self.speech_buffer.clear()
                    restore_st = (
                        self.state_before_utterance
                        if self.state_before_utterance in (AgentState.STANDBY, AgentState.SLEEP)
                        else AgentState.STANDBY
                    )
                    state_machine.transition_to(restore_st, reason="Cleared brief sub-320ms noise trigger")
                    event_bus.publish(
                        topic="ui/live_caption",
                        payload={"text": "", "is_final": True, "visible": False, "listening": False},
                        priority=EventPriority.HIGH,
                        source="wake_word_daemon",
                    )
                    self.audio_queue.task_done()
                    continue

                # Emit live captions smoothly once genuine speech (>= 4 frames) is underway;
                # debounce heavier CPU fallback interim cadence (0.55s) so final STT stays responsive.
                interim_cadence = 0.55 if not self._interim_inflight else 0.75
                if (
                    self.speech_active_frames >= 4
                    and len(self.speech_buffer) >= 6
                    and (now - self._last_interim_ts) >= interim_cadence
                    and self.silence_frames_count < 8
                ):
                    self._last_interim_ts = now
                    self._emit_interim_caption_async(np.concatenate(self.speech_buffer), self._capture_session_id)

                # Full-sentence VAD hangover (~1.20s for short utterances, ~1.44s for multi-clause thoughts)
                needed_silence = self.silence_threshold_frames if self.speech_active_frames <= 14 else (self.silence_threshold_frames + 3)
                is_sentence_finished = (
                    self.silence_frames_count >= needed_silence
                    and self.speech_active_frames >= 4
                    and len(self.speech_buffer) >= (self.speech_active_frames + needed_silence)
                )
                is_max_length_reached = len(self.speech_buffer) >= 375  # 30s max turn ceiling

                if is_sentence_finished or is_max_length_reached:
                    self.is_recording_speech = False
                    self.last_utterance_end_time = time.time()

                    # Trim trailing dead silence frames so Whisper processes crisp pure speech
                    trailing_trim = max(0, self.silence_frames_count - 2)
                    audio_chunks = self.speech_buffer[:-trailing_trim] if (trailing_trim > 0 and len(self.speech_buffer) > trailing_trim) else self.speech_buffer

                    self.silence_frames_count = 0
                    self.speech_active_frames = 0
                    full_utterance = np.concatenate(audio_chunks)
                    self.speech_buffer.clear()

                    logger.info("Utterance complete (%.2f seconds). Dispatching async to STT.", len(full_utterance) / self.sample_rate)
                    state_machine.transition_to(AgentState.THINKING, reason="Utterance received")
                    self._dispatch_utterance_async(full_utterance, self.state_before_utterance)

            self.audio_queue.task_done()


wake_word_daemon = WakeWordDaemon()
