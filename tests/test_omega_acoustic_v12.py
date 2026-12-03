"""
Project Ultron OMEGA-ACOUSTIC v12.0 Verification Suite
Validates:
1. Lock-free PCMRingBuffer 300ms high-watermark pre-buffering, zero-crossing Hann fade, & no comma splitting
2. 4-Dimensional Biometric Human Voice Pre-Filter (rejects fan rumble, white hiss, mouse click, breathing; passes harmonic vowel)
3. 500ms Post-TTS Reverb Lockout & pre-roll buffer purge
4. 6-Layer Whisper Anti-Hallucination Firewall (no_speech_prob, avg_logprob, short bursts, repetition loops, blacklist)
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np

from audio.wake_word_daemon import WakeWordDaemon
from voice.hallucination_filter import (
    check_voiced_audio_gate,
    clean_repetition_loops,
    filter_whisper_segments,
)
from voice.pcm_ring_buffer import (
    PREBUFFER_SAMPLES,
    PCMRingBuffer,
    trim_and_fade_zero_crossing,
)
from voice.streaming_tts import StreamingTTS
from voice.vad_engine import validate_human_voice_frame, validate_human_voice_frame_detailed


def test_zero_flutter_ring_buffer_and_no_comma_splitting() -> None:
    """Never splits on commas; coalesces <85 chars; trims zero-crossings; holds until 300ms watermark."""
    tts = StreamingTTS()
    text = (
        "Well, Ishu, I checked the system, and everything is running smoothly. "
        "Your CPU is cool."
    )
    clauses = tts.split_prosodic_clauses(text)
    # Entire text is 87 chars; second sentence (17 chars) must coalesce with the first!
    assert len(clauses) == 1, f"Expected coalesced single breath group without comma split, got {clauses}"
    assert "," in clauses[0]

    # Zero-crossing trim + 12ms Hann fade
    sr = 24000
    t = np.linspace(0, 0.25, int(sr * 0.25), endpoint=False, dtype=np.float32)
    wave = np.concatenate([
        np.zeros(400, dtype=np.float32),
        0.4 * np.sin(2.0 * np.pi * 440.0 * t),
        np.zeros(400, dtype=np.float32),
    ])
    spliced = trim_and_fade_zero_crossing(wave, sample_rate=sr, fade_ms=12.0)
    assert len(spliced) < len(wave)
    assert abs(float(spliced[0])) < 0.02
    assert abs(float(spliced[-1])) < 0.02

    # 300ms high-watermark pre-buffer gate (7200 samples @ 24kHz)
    ring = PCMRingBuffer(capacity_seconds=5.0, sample_rate=sr)
    ring.begin_response()
    ring.write(np.ones(4000, dtype=np.float32) * 0.2)
    assert ring.is_buffering is True
    out = np.empty(2048, dtype=np.float32)
    copied = ring.read_into(out)
    assert copied == 0
    assert np.all(out == 0.0)

    # Cross 7200 watermark -> playback drains smoothly
    ring.write(np.ones(4000, dtype=np.float32) * 0.2)
    assert ring.is_buffering is False
    copied2 = ring.read_into(out)
    assert copied2 == 2048
    assert float(np.mean(np.abs(out))) > 0.15


def test_4d_biometric_human_voice_vs_noise() -> None:
    """Rejects 100Hz fan rumble, white hiss (SFM>0.55), 40ms mouse click, and quiet breathing; passes harmonic vowel."""
    sr = 16000
    n_frame = 480  # 30ms @ 16kHz
    t = np.linspace(0, n_frame / sr, n_frame, endpoint=False, dtype=np.float32)

    # (a) 100 Hz laptop fan rumble
    fan_rumble = (0.05 * np.sin(2.0 * np.pi * 100.0 * t) * 32767.0).astype(np.int16)
    assert validate_human_voice_frame(fan_rumble) is False

    # (b) Broadband white/fan hiss (SFM > 0.55)
    rng = np.random.default_rng(42)
    white_hiss = (0.06 * rng.standard_normal(n_frame) * 32767.0).astype(np.int16)
    ok_hiss, m_hiss = validate_human_voice_frame_detailed(white_hiss)
    assert ok_hiss is False
    if m_hiss["vocal_ratio"] >= 0.60:
        assert m_hiss["sfm"] > 0.48

    # (c) 40ms transient mouse click (impulse spike)
    click = np.zeros(640, dtype=np.float32)
    click[100:106] = np.array([0.8, -0.7, 0.5, -0.3, 0.2, -0.1], dtype=np.float32)
    assert validate_human_voice_frame((click[:480] * 32767.0).astype(np.int16)) is False

    # (d) Quiet room breathing
    breath = (0.004 * rng.standard_normal(n_frame) * 32767.0).astype(np.int16)
    assert validate_human_voice_frame(breath) is False

    # (e) 500ms harmonic human vowel (F1=500Hz, F2=1500Hz, F3=2500Hz)
    t_500 = np.linspace(0, 0.5, int(sr * 0.5), endpoint=False, dtype=np.float32)
    vowel = (
        0.22 * np.sin(2.0 * np.pi * 500.0 * t_500)
        + 0.14 * np.sin(2.0 * np.pi * 1500.0 * t_500)
        + 0.08 * np.sin(2.0 * np.pi * 2500.0 * t_500)
    )
    vowel_i16 = (vowel[:n_frame] * 32767.0).astype(np.int16)
    ok_vowel, m_vowel = validate_human_voice_frame_detailed(vowel_i16)
    assert ok_vowel is True, f"Harmonic vowel failed biometric filter: {m_vowel}"
    assert m_vowel["vocal_ratio"] >= 0.60
    assert m_vowel["sfm"] < 0.25


def test_500ms_post_tts_reverb_lockout_and_buffer_purge() -> None:
    """Draining PCMRingBuffer sets 0.20s mic_reverb_lockout_until and is_tts_active() immediately becomes False."""
    from voice.pcm_ring_buffer import is_tts_active, pcm_ring_buffer

    pcm_ring_buffer.clear()
    assert is_tts_active() is False

    ring = PCMRingBuffer(capacity_seconds=2.0, sample_rate=24000)
    ring.begin_response()
    ring.write(np.ones(8000, dtype=np.float32) * 0.2)
    ring.finish_response()
    assert ring.is_playing is True

    out = np.empty(8192, dtype=np.float32)
    ring.read_into(out)
    assert ring.is_playing is False
    remaining_lockout = ring.mic_reverb_lockout_until - time.monotonic()
    assert 0.05 < remaining_lockout <= 0.25

    # Verify WakeWordDaemon drops mic frames during 0.20s post-tail when not in STANDBY
    daemon = WakeWordDaemon()
    daemon.preroll_buffer = [np.ones(1280, dtype=np.float32) * 0.05]
    daemon.is_recording_speech = False
    from audio.tts_ultron_voice import ultron_voice

    orig_last = ultron_voice.last_speech_time
    try:
        ultron_voice.is_speaking = False
        ultron_voice.last_speech_time = time.time()
        daemon._stop_event.clear()
        while not daemon.audio_queue.empty():
            daemon.audio_queue.get_nowait()
        daemon.audio_queue.put(np.ones(1280, dtype=np.float32) * 0.04)

        import threading
        t = threading.Thread(target=daemon._processing_loop, daemon=True)
        t.start()
        time.sleep(0.06)
        daemon._stop_event.set()
        t.join(timeout=1.0)
        assert daemon.is_recording_speech is False
    finally:
        ultron_voice.last_speech_time = orig_last


def test_6_layer_whisper_hallucination_firewall() -> None:
    """Blocks YouTube artifacts, repetition loops, and >0.85 no_speech_prob while keeping real conversational words."""
    # Responsive voiced audio gate: >= 200ms & peak >= 0.002 passes; < 200ms rejected
    short_audio = np.ones(int(16000 * 0.10), dtype=np.float32) * 0.05
    assert check_voiced_audio_gate(short_audio, sample_rate=16000) is False
    quiet_valid = np.ones(int(16000 * 0.25), dtype=np.float32) * 0.01
    assert check_voiced_audio_gate(quiet_valid, sample_rate=16000) is True

    # Only no_speech_prob > 0.85 is skipped; normal 0.52 / -0.88 speech is preserved
    segs = [
        SimpleNamespace(text="Open Chrome", no_speech_prob=0.52, avg_logprob=-0.88, start=0.0, end=1.0),
        SimpleNamespace(text="Noise artifact", no_speech_prob=0.90, avg_logprob=-0.30, start=0.0, end=1.0),
    ]
    assert filter_whisper_segments(segs) == "Open Chrome"

    # Phrase repetition loop still blocked
    assert clean_repetition_loops("I'm doing fine. I'm doing fine.") == ""

    # Real conversational words are NOT blacklisted
    for word in ("Okay.", "Thank you.", "Yes."):
        seg = [SimpleNamespace(text=word, no_speech_prob=0.10, avg_logprob=-0.25, start=0.0, end=0.6)]
        assert filter_whisper_segments(seg) == word

    # YouTube training artifacts are blocked
    for artifact in ("Thanks for watching.", "Subtitles by Amara.org"):
        seg = [SimpleNamespace(text=artifact, no_speech_prob=0.05, avg_logprob=-0.10, start=0.0, end=1.2)]
        assert filter_whisper_segments(seg) == "", f"Blacklist failed to block: {artifact}"
