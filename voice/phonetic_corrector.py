"""
Project Ultron OMEGA-SPEC v5.0 - Sub-Millisecond Phonetic & Contextual Phrase Healer
Combines Double Metaphone phonetic hashing + RapidFuzz similarity + domain lexicon
to heal ASR misrecognitions in <0.8ms (e.g., "crome" -> "chrome", "oshinoko" -> "oshi no ko").
"""

from __future__ import annotations

import logging
import re
import time
from typing import Dict, List, Optional, Tuple

from rapidfuzz import fuzz

from core.telemetry import telemetry

logger = logging.getLogger("Ultron.PhoneticCorrector")

_VOWELS = set("AEIOUY")


def double_metaphone(word: str) -> Tuple[str, str]:
    """
    Fast pure-Python Double Metaphone phonetic encoder (Philips 2000).
    Returns `(primary, secondary)` 4-char phonetic codes.
    """
    w = re.sub(r"[^A-Za-z]", "", word or "").upper()
    if not w:
        return ("", "")

    length = len(w)
    padded = w + "    "
    primary: List[str] = []
    secondary: List[str] = []
    idx = 0

    def at(pos: int, *choices: str) -> bool:
        if pos < 0 or pos >= length:
            return False
        for c in choices:
            if padded[pos : pos + len(c)] == c:
                return True
        return False

    # Initial silent clusters
    if at(0, "GN", "KN", "PN", "WR", "PS"):
        idx += 1

    while idx < length and (len(primary) < 4 or len(secondary) < 4):
        ch = padded[idx]
        if ch in _VOWELS:
            if idx == 0:
                primary.append("A")
                secondary.append("A")
            idx += 1
        elif ch == "B":
            primary.append("P")
            secondary.append("P")
            idx += 2 if padded[idx + 1] == "B" else 1
        elif ch == "C":
            if at(idx, "CHR", "CHL"):
                primary.append("K")
                secondary.append("K")
                idx += 2
            elif at(idx, "CH"):
                primary.append("X")
                secondary.append("K")
                idx += 2
            elif at(idx, "CI", "CE", "CY"):
                primary.append("S")
                secondary.append("S")
                idx += 1
            elif at(idx, "CK"):
                primary.append("K")
                secondary.append("K")
                idx += 2
            else:
                primary.append("K")
                secondary.append("K")
                idx += 2 if padded[idx + 1] == "C" else 1
        elif ch == "D":
            if at(idx, "DG"):
                if padded[idx + 2] in "EIY":
                    primary.append("J")
                    secondary.append("J")
                    idx += 3
                else:
                    primary.append("TK")
                    secondary.append("TK")
                    idx += 2
            else:
                primary.append("T")
                secondary.append("T")
                idx += 2 if padded[idx + 1] in ("D", "T") else 1
        elif ch == "F":
            primary.append("F")
            secondary.append("F")
            idx += 2 if padded[idx + 1] == "F" else 1
        elif ch == "G":
            if padded[idx + 1] == "H":
                if idx > 0 and padded[idx - 1] not in _VOWELS:
                    idx += 2
                else:
                    primary.append("K")
                    secondary.append("K")
                    idx += 2
            elif padded[idx + 1] == "N":
                primary.append("KN" if idx == 0 else "N")
                secondary.append("N")
                idx += 2
            elif padded[idx + 1] in "EIY":
                primary.append("J")
                secondary.append("K")
                idx += 1
            else:
                primary.append("K")
                secondary.append("K")
                idx += 2 if padded[idx + 1] == "G" else 1
        elif ch == "H":
            if (idx == 0 or padded[idx - 1] in _VOWELS) and padded[idx + 1] in _VOWELS:
                primary.append("H")
                secondary.append("H")
                idx += 2
            else:
                idx += 1
        elif ch == "J":
            primary.append("J")
            secondary.append("H")
            idx += 2 if padded[idx + 1] == "J" else 1
        elif ch == "K":
            primary.append("K")
            secondary.append("K")
            idx += 2 if padded[idx + 1] == "K" else 1
        elif ch == "L":
            primary.append("L")
            secondary.append("L")
            idx += 2 if padded[idx + 1] == "L" else 1
        elif ch == "M":
            primary.append("M")
            secondary.append("M")
            idx += 2 if padded[idx + 1] == "M" else 1
        elif ch == "N":
            primary.append("N")
            secondary.append("N")
            idx += 2 if padded[idx + 1] == "N" else 1
        elif ch == "P":
            if padded[idx + 1] == "H":
                primary.append("F")
                secondary.append("F")
                idx += 2
            else:
                primary.append("P")
                secondary.append("P")
                idx += 2 if padded[idx + 1] in ("P", "B") else 1
        elif ch == "Q":
            primary.append("K")
            secondary.append("K")
            idx += 2 if padded[idx + 1] == "Q" else 1
        elif ch == "R":
            primary.append("R")
            secondary.append("R")
            idx += 2 if padded[idx + 1] == "R" else 1
        elif ch == "S":
            if at(idx, "SH"):
                primary.append("X")
                secondary.append("X")
                idx += 2
            else:
                primary.append("S")
                secondary.append("S")
                idx += 2 if padded[idx + 1] in ("S", "Z") else 1
        elif ch == "T":
            if at(idx, "TH"):
                primary.append("0")
                secondary.append("T")
                idx += 2
            elif at(idx, "TION", "TIA", "TCH"):
                primary.append("X")
                secondary.append("X")
                idx += 3 if at(idx, "TCH") else 2
            else:
                primary.append("T")
                secondary.append("T")
                idx += 2 if padded[idx + 1] in ("T", "D") else 1
        elif ch == "V":
            primary.append("F")
            secondary.append("F")
            idx += 2 if padded[idx + 1] == "V" else 1
        elif ch == "W":
            if padded[idx + 1] in _VOWELS:
                primary.append("A")
                secondary.append("F")
            idx += 1
        elif ch == "X":
            primary.append("KS")
            secondary.append("KS")
            idx += 2 if padded[idx + 1] == "X" else 1
        elif ch == "Z":
            primary.append("S")
            secondary.append("S")
            idx += 2 if padded[idx + 1] == "Z" else 1
        else:
            idx += 1

    return ("".join(primary)[:4], "".join(secondary)[:4])


class PhoneticCorrector:
    """
    Sub-millisecond ASR transcript healer combining:
    1. Compiled multi-word contextual phrase normalization
    2. Pre-indexed Double Metaphone + RapidFuzz domain vocabulary correction
    """

    DEFAULT_VOCAB: Tuple[str, ...] = (
        "ultron",
        "ishu",
        "ishant",
        "chrome",
        "edge",
        "microsoft",
        "firefox",
        "brave",
        "youtube",
        "google",
        "wikipedia",
        "github",
        "spotify",
        "discord",
        "whatsapp",
        "notepad",
        "calculator",
        "explorer",
        "powershell",
        "terminal",
        "vscode",
        "pycharm",
        "blender",
        "obsidian",
        "steam",
        "screenshot",
        "clipboard",
        "brightness",
        "volume",
        "minimize",
        "maximize",
        "search",
        "scroll",
        "click",
        "hoshino",
        "oshinoko",
    )

    PHRASE_PATTERNS: Tuple[Tuple[re.Pattern[str], str], ...] = (
        (re.compile(r"\bmicrosoft\s*edge(?:\s+edge)?\b", re.I), "Microsoft Edge"),
        (re.compile(r"\b(?:you\s*tube|yew\s*tube|u\s*tube|utube|yutube|yotube|youtoob)\b", re.I), "youtube"),
        (re.compile(r"\b(?:serach|seach|sarch|saerch)\b", re.I), "search"),
        (re.compile(r"\b(?:all\s*tron|altron|ultra\s+on|ul\s+tron|olt\s*ron)\b", re.I), "ultron"),
        (re.compile(r"\b(?:(?:eye|ai)\s*h[oa]shino(?:ko)?|oshino\s*ko|oshi\s*no\s*ko)\b", re.I), "ai hoshino"),
        (re.compile(r"\b(?:note\s*pad)\b", re.I), "notepad"),
        (re.compile(r"\b(?:vs\s*code|v\s*s\s*code|visual\s*studio\s*code)\b", re.I), "vscode"),
        (re.compile(r"\b(?:termi\s*nal)\b", re.I), "terminal"),
        (re.compile(r"\b(?:power\s*shell)\b", re.I), "powershell"),
        (re.compile(r"\b(?:screen\s*shot)\b", re.I), "screenshot"),
        (re.compile(r"\b(?:bright\s*ness)\b", re.I), "brightness"),
        (re.compile(r"\b(?:what'?s\s*app|whats\s*app)\b", re.I), "whatsapp"),
        (re.compile(r"\b(?:git\s*hub|get\s*hub)\b", re.I), "github"),
        (re.compile(r"\b(?:pie\s*charm|pi\s*charm)\b", re.I), "pycharm"),
        (re.compile(r"\b(?:dis\s*cord|this\s*cord)\b", re.I), "discord"),
        (re.compile(r"\b(?:spot\s*if\s*i|spot\s*a\s*fly)\b", re.I), "spotify"),
        (re.compile(r"\b(?:goo\s*gle|goggle)\b", re.I), "google"),
        (re.compile(r"\b(?:crome|krome|croam|groam)\b", re.I), "chrome"),
        (re.compile(r"\b(?:blunder)\b", re.I), "blender"),
    )

    # Common English words that must NEVER be overwritten by phonetic collisions
    _STOPWORDS = frozenset(
        {
            "open", "close", "the", "a", "an", "and", "then", "to", "for", "in", "on", "at",
            "of", "is", "it", "my", "me", "up", "down", "play", "pause", "stop", "next",
            "new", "tab", "window", "save", "copy", "paste", "type", "write", "go", "switch",
            "change", "voice", "girl", "female", "male", "hey", "hi", "hello", "what", "who",
            "how", "why", "when", "where", "can", "you", "do", "make", "set", "turn", "mute",
            "please", "right", "left", "now", "all", "this", "that", "with", "from", "by",
            "on", "off", "file", "folder", "read", "look", "see", "show", "hide", "run",
            "start", "launch", "focus", "press", "enter", "find", "wait", "two", "one",
            "back", "home", "come", "get", "put", "take", "some", "more", "very", "good",
            "calculate", "compute", "evaluate", "solve", "explain", "describe", "compare",
            "analyze", "check", "listen", "watch", "enable", "disable", "activate",
            "deactivate", "hover", "point", "move", "select", "clear", "delete", "edit",
            "update", "explore", "painting", "setting", "brave", "bravery", "steam",
            "edge", "chrome", "terminal", "notepad", "settings",
        }
    )

    def __init__(self, extra_vocab: Optional[List[str]] = None) -> None:
        self._vocab: List[str] = list(self.DEFAULT_VOCAB)
        if extra_vocab:
            self.register_terms(extra_vocab)
        self._phoneme_index: Dict[str, List[str]] = {}
        self._rebuild_index()

    def register_terms(self, terms: List[str]) -> None:
        """Adds custom application names/aliases (e.g. from AppIndexer) to phonetic index."""
        added = False
        for term in terms:
            for part in re.split(r"[\s_\-]+", (term or "").lower()):
                clean = re.sub(r"[^a-z0-9]", "", part)
                if len(clean) >= 4 and clean not in self._vocab and clean != "microsoftedge":
                    self._vocab.append(clean)
                    added = True
        if added:
            self._rebuild_index()

    def _rebuild_index(self) -> None:
        idx: Dict[str, List[str]] = {}
        for word in self._vocab:
            p1, p2 = double_metaphone(word)
            if p1:
                idx.setdefault(p1, []).append(word)
            if p2 and p2 != p1:
                idx.setdefault(p2, []).append(word)
        self._phoneme_index = idx

    def heal(self, text: str) -> str:
        """
        Repairs phonetic & compound ASR errors in <0.8ms while preserving punctuation/casing intent.
        """
        if not text or not text.strip():
            return text
        t0 = time.perf_counter_ns()

        healed = text.strip()
        for pat, repl in self.PHRASE_PATTERNS:
            healed = pat.sub(
                lambda m, r=repl: m.group(0) if (m.group(0) == r or (r.islower() and m.group(0).lower() == r.lower())) else r,
                healed,
            )

        tokens = re.findall(r"[A-Za-z0-9_']+|\s+|[^\w\s]+", healed)
        out: List[str] = []
        for tok in tokens:
            if not tok.isalpha() or len(tok) < 4:
                out.append(tok)
                continue

            low = tok.lower()
            if low in self._STOPWORDS or low in self._vocab:
                out.append(tok)
                continue

            p1, p2 = double_metaphone(low)
            candidates: List[str] = []
            if p1 and p1 in self._phoneme_index:
                candidates.extend(self._phoneme_index[p1])
            if p2 and p2 in self._phoneme_index:
                for c in self._phoneme_index[p2]:
                    if c not in candidates:
                        candidates.append(c)

            if not candidates:
                out.append(tok)
                continue

            best_word = low
            best_score = 0.0
            for cand in candidates:
                score = fuzz.ratio(low, cand)
                if score > best_score:
                    best_score = score
                    best_word = cand

            if best_score >= 72.0:
                out.append(best_word)
            else:
                out.append(tok)

        result = "".join(out)
        elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        telemetry.record_ms("phonetic_heal_ms", elapsed_ms)
        return result


phonetic_corrector = PhoneticCorrector()
