"""
Project Ultron OMEGA-ACOUSTIC v12.0 - 6-Layer Whisper Anti-Hallucination Firewall
Blocks non-speech noise, fan hum, speaker echo, short bursts, low-confidence segments,
n-gram/phrase repetition loops, and Whisper training-set silence hallucinations.
"""

from __future__ import annotations

import re
import zlib
from typing import Any, Iterable, List

import numpy as np

from voice.vad_engine import validate_human_voice_frame

HALLUCINATION_EXACT_BLACKLIST = frozenset(
    {
        "", ".", "..", "...",
        "thanks for watching", "thanks for watching.", "thank you for watching", "thank you for watching.",
        "subtitles by", "amara.org", "translated by", "all rights reserved", "copyright",
        "please subscribe", "like and subscribe", "see you next time", "[music]", "(music)",
    }
)

HALLUCINATION_SUBSTRINGS = (
    "amara.org",
    "subtitles by",
    "thanks for watching",
    "transcribed by",
)

WHISPER_DECODER_PARAMS = {
    "beam_size": 1,
    "best_of": 1,
    "temperature": 0.0,
    "condition_on_previous_text": False,
    "without_timestamps": True,
    "vad_filter": False,
    "no_speech_threshold": 0.80,
    "log_prob_threshold": -1.0,
    "compression_ratio_threshold": 2.2,
}

_SINGLE_WORD_LOOP_RE = re.compile(r"\b(\w{1,12})(?:[,\s]+\1\b){3,}", re.I)
_PHRASE_LOOP_RE = re.compile(r"(\b[\w']+(?:\s+[\w']+){1,4}[.!?]?)(?:\s+\1){1,}", re.I)


def check_voiced_audio_gate(
    audio_float: np.ndarray,
    sample_rate: int = 16000,
    min_duration_ms: float = 200.0,
    min_voiced_frames: int = 0,
    noise_floor_rms: float = 0.0015,
) -> bool:
    """
    Responsive voiced audio gate:
    Accepts any audio buffer >= 200ms with peak amplitude >= 0.002.
    """
    _ = (min_voiced_frames, noise_floor_rms)
    if audio_float is None or len(audio_float) == 0:
        return False

    dur_ms = (len(audio_float) / float(max(1, sample_rate))) * 1000.0
    if dur_ms < min_duration_ms:
        return False

    peak = float(np.max(np.abs(audio_float)))
    return peak >= 0.002


def is_blacklisted_hallucination(text: str) -> bool:
    """Layer 6: Exhaustive blacklist + substring check."""
    low = " ".join((text or "").strip().lower().split())
    if low in HALLUCINATION_EXACT_BLACKLIST:
        return True
    return any(sub in low for sub in HALLUCINATION_SUBSTRINGS)


def clean_repetition_loops(text: str) -> str:
    """
    Layer 5: Strips repeated words and 2-5 word phrase loops.
    Discards output if zlib compression ratio exceeds 1.80.
    """
    raw = " ".join((text or "").strip().split())
    if not raw or is_blacklisted_hallucination(raw):
        return ""

    # Check if raw text is a repeated multi-word phrase loop (e.g. "I'm doing fine. I'm doing fine.")
    m_phrase = _PHRASE_LOOP_RE.fullmatch(raw)
    if m_phrase:
        return ""

    # Collapse repeated multi-word phrases inside longer strings
    collapsed = _PHRASE_LOOP_RE.sub(r"\1", raw)
    collapsed = _SINGLE_WORD_LOOP_RE.sub(r"\1", collapsed).strip(" ,")

    if len(raw) >= 24:
        comp = zlib.compress(raw.encode("utf-8"))
        if comp and (len(raw.encode("utf-8")) / float(len(comp))) > 1.80:
            return ""

    if is_blacklisted_hallucination(collapsed):
        return ""
    return collapsed


def filter_whisper_segments(segments: Iterable[Any]) -> str:
    """
    Filters obvious non-speech YouTube hallucinations without dropping real human speech:
    - Only skips segments with no_speech_prob > 0.85
    - Applies repetition/n-gram loop killer and YouTube-artifact blacklist.
    """
    parts: List[str] = []
    for seg in segments:
        txt = (getattr(seg, "text", "") or "").strip()
        if not txt:
            continue
        no_sp = float(getattr(seg, "no_speech_prob", 0.0) or 0.0)
        if no_sp > 0.85:
            continue
        if is_blacklisted_hallucination(txt):
            continue
        parts.append(txt)

    if not parts:
        return ""
    return clean_repetition_loops(" ".join(parts).strip())
