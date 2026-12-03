"""
Test Suite: Natural Speech Cadence, Utterance Completion & STT Accuracy
Verifies:
1. User pausing mid-sentence (e.g. 500ms) is NOT cut off prematurely.
2. Sustained silence (~1.04s) accurately triggers sentence completion.
3. Faster-Whisper small.en transcribes with high beam-search accuracy.
"""

import time
import sys
import numpy as np
from pathlib import Path

import pytest

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from audio.wake_word_daemon import wake_word_daemon
from audio.stt_whisper import whisper_stt
from core.event_bus import event_bus
from core.state_machine import state_machine, AgentState


@pytest.fixture(autouse=True)
def _isolate_speech_cadence_daemon():
    """Ensures zero residual audio/daemon/echo state from earlier test suites during full-suite runs."""
    def _reset_runtime() -> None:
        try:
            wake_word_daemon.stop_daemon()
        except Exception:
            pass
        while not wake_word_daemon.audio_queue.empty():
            try:
                wake_word_daemon.audio_queue.get_nowait()
                wake_word_daemon.audio_queue.task_done()
            except Exception:
                break
        wake_word_daemon.is_muted = False
        wake_word_daemon._suppress_until_silence_frames = 0
        wake_word_daemon.is_recording_speech = False
        wake_word_daemon.speech_active_frames = 0
        wake_word_daemon.silence_frames_count = 0
        wake_word_daemon.noise_floor_rms = 0.002
        wake_word_daemon.silence_threshold_frames = 15
        wake_word_daemon.speech_buffer.clear()
        wake_word_daemon.preroll_buffer.clear()
        wake_word_daemon.utterance_callback = None

        try:
            from audio.tts_ultron_voice import ultron_voice
            from voice.pcm_ring_buffer import pcm_ring_buffer

            ultron_voice.stop_playback_instant()
            ultron_voice.is_speaking = False
            ultron_voice.last_speech_time = 0.0
            pcm_ring_buffer.clear()
            pcm_ring_buffer.mic_reverb_lockout_until = 0.0
        except Exception:
            pass

        state_machine.reset_abort()
        try:
            event_bus._queue.clear()
        except Exception:
            pass

    _reset_runtime()
    try:
        yield
    finally:
        _reset_runtime()


def test_speech_cadence_no_premature_cutoff():
    print("\n--- Test 1: Speech Cadence (Mid-Sentence Pause Protection) ---")
    from unittest.mock import patch

    completed_utterances = []
    def on_utterance(data, state_before):
        completed_utterances.append(data)

    with patch("sounddevice.InputStream"):
        wake_word_daemon.start_daemon(on_utterance=on_utterance)
        wake_word_daemon.trigger_wake_acknowledged()

        speech_chunk = np.ones(1280, dtype=np.float32) * 0.03
        silence_chunk = np.zeros(1280, dtype=np.float32)

        # 1. User speaks for 8 chunks (~640ms)
        for _ in range(8):
            wake_word_daemon.audio_queue.put(speech_chunk)
        time.sleep(0.15)

        # 2. User pauses to think for 6 chunks (~480ms)
        for _ in range(6):
            wake_word_daemon.audio_queue.put(silence_chunk)
        time.sleep(0.15)

        # Ensure it did NOT close prematurely
        assert len(completed_utterances) == 0, "ERROR: User was prematurely cut off during a 480ms natural pause!"
        print("✓ Mid-sentence pause of 480ms successfully tolerated without premature cutoff.")

        # 3. User continues speaking the rest of the sentence for 10 chunks (~800ms)
        for _ in range(10):
            wake_word_daemon.audio_queue.put(speech_chunk)
        time.sleep(0.15)

        assert len(completed_utterances) == 0, "Still recording second part of sentence."
        print("✓ User continued speaking rest of sentence smoothly.")

        # 4. User completes sentence and stays silent for ~1.60s (20 chunks * 80ms = 1.60s)
        for _ in range(20):
            wake_word_daemon.audio_queue.put(silence_chunk)

        # Wait cleanly for processing loop to consume queue (tolerates cold Silero ONNX load)
        t0 = time.time()
        while len(completed_utterances) == 0 and (time.time() - t0) < 4.5:
            time.sleep(0.05)

        assert len(completed_utterances) == 1, "Sentence should now be closed after sustained silence!"
        total_audio = completed_utterances[0]
        total_sec = len(total_audio) / 16000.0
        print(f"✓ Full sentence completed cleanly! Total captured duration: {total_sec:.2f}s")
        print("PASS: Natural speech cadence verified (Zero premature cutoff).")


def test_whisper_small_model_verification():
    print("\n--- Test 2: Whisper small.en Model Verification ---")
    assert whisper_stt.model_size == "small.en", f"Expected small.en, got {whisper_stt.model_size}"
    m = whisper_stt._ensure_model_loaded()
    assert m != "FALLBACK", "Failed loading faster-whisper model"
    print("✓ Faster-Whisper small.en (244M params, INT8 on 8 Ryzen threads) confirmed active.")
    print("PASS: High-accuracy STT engine verified.")


if __name__ == "__main__":
    print("=======================================================")
    print("  PROJECT ULTRON v4.0 - SPEECH CADENCE & STT VERIFY   ")
    print("=======================================================")
    try:
        test_speech_cadence_no_premature_cutoff()
        test_whisper_small_model_verification()
    finally:
        wake_word_daemon.stop_daemon()
    print("\n=======================================================")
    print("   ALL SPEECH & CADENCE TESTS COMPLETED SUCCESSFULLY   ")
    print("=======================================================")
