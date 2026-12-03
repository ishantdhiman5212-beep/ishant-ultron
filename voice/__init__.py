"""
Project Ultron OMEGA-SPEC v5.0 - Real-Time Voice Pipeline
Unified full-duplex audio I/O, stateful Silero VAD v5 ONNX, LocalAgreement-2
Faster-Whisper STT, Double Metaphone + RapidFuzz phonetic repair, prosodic TTS,
and <15ms WASAPI barge-in cancellation.
"""

from __future__ import annotations

from voice.audio_io import AudioIOEngine, audio_io
from voice.barge_in import BargeInController, CancellationToken, barge_in_controller
from voice.phonetic_corrector import PhoneticCorrector, double_metaphone, phonetic_corrector
from voice.streaming_stt import LocalAgreementTracker, StreamingWhisperSTT, streaming_stt
from voice.streaming_tts import StreamingTTS, streaming_tts
from voice.vad_engine import SileroVADv5Engine, vad_engine

__all__ = [
    "AudioIOEngine",
    "audio_io",
    "BargeInController",
    "CancellationToken",
    "barge_in_controller",
    "PhoneticCorrector",
    "double_metaphone",
    "phonetic_corrector",
    "LocalAgreementTracker",
    "StreamingWhisperSTT",
    "streaming_stt",
    "StreamingTTS",
    "streaming_tts",
    "SileroVADv5Engine",
    "vad_engine",
]
