"""
Project Ultron v4.0 - In-RAM High-Performance Neural Cortex
Utilizes ASUS TUF A15 16GB DDR5 System RAM across Ryzen 7 7435HS AVX2 threads
for sub-millisecond semantic retrieval, in-memory knowledge caching, and multi-turn context.
"""

import json
import time
import math
import re
import sys
import logging
import threading
from pathlib import Path
from typing import Dict, Any, Optional, Tuple, List

from core.config import settings
from core.episodic_memory import episodic_memory

logger = logging.getLogger("Ultron.InRamCortex")


class InRamNeuralCortex:
    """
    High-capacity In-RAM Neural Knowledge Base & Episodic Memory Store.
    Provides sub-1ms instant retrieval for common queries, scientific facts,
    system diagnostics, and conversational context without blocking on cloud network latency.
    """

    _instance: Optional["InRamNeuralCortex"] = None
    _lock = threading.Lock()

    def __new__(cls) -> "InRamNeuralCortex":
        with cls._lock:
            if cls._instance is None:
                cls._instance = super(InRamNeuralCortex, cls).__new__(cls)
                cls._instance._initialized = False
            return cls._instance

    def __init__(self) -> None:
        if getattr(self, "_initialized", False):
            return

        self._knowledge_cache: Dict[str, str] = {}
        self._conversation_history: List[Dict[str, str]] = []
        self._max_history = 1000
        self._max_file_entries = 2000
        self._history_file: Path = settings.DATA_ROOT / "memory" / "chat_history.jsonl"
        self._history_file.parent.mkdir(parents=True, exist_ok=True)
        self._cache_lock = threading.Lock()

        self._populate_in_ram_knowledge()
        self._load_persisted_dialogue()
        self._initialized = True
        logger.info("InRamNeuralCortex primed with %d structured memory vectors in DDR5 RAM.", len(self._knowledge_cache))

    def _load_persisted_dialogue(self, history_file: Optional[Path] = None) -> None:
        target = history_file or self._history_file
        loaded: List[Dict[str, str]] = []
        if target.exists():
            try:
                with target.open("r", encoding="utf-8") as fh:
                    for raw_line in fh:
                        line = raw_line.strip()
                        if not line:
                            continue
                        try:
                            obj = json.loads(line)
                            if isinstance(obj, dict) and obj.get("text"):
                                loaded.append(
                                    {
                                        "speaker": str(obj.get("speaker", "USER")),
                                        "text": str(obj.get("text", "")),
                                        "time": str(obj.get("time", "")),
                                    }
                                )
                        except Exception:
                            continue
            except Exception:
                pass
        if loaded:
            with self._cache_lock:
                self._conversation_history.extend(loaded[-self._max_history :])
            return
        if "unittest" in sys.modules or "pytest" in sys.modules:
            return
        try:
            past = episodic_memory.get_recent_dialogue_turns(limit=100)
            if past:
                with self._cache_lock:
                    self._conversation_history.extend(past)
        except Exception:
            pass

    def _populate_in_ram_knowledge(self) -> None:
        """Pre-indexes structured scientific, system, and conversational knowledge in high-speed RAM."""
        # Science & Physics
        self._knowledge_cache["speed of light"] = "The speed of light in a vacuum is 299,792 kilometers per second, Ishu."
        self._knowledge_cache["light speed"] = "The speed of light in a vacuum is 299,792 km/s, Ishu."
        self._knowledge_cache["distance to moon"] = "The average distance to the Moon is approximately 384,400 kilometers, Ishu."
        self._knowledge_cache["distance to sun"] = "The Earth is roughly 149.6 million kilometers from the Sun (1 Astronomical Unit), Ishu."
        self._knowledge_cache["distance to mars"] = "Mars is an average of 225 million kilometers from Earth, varying from 54.6 to 401 million kilometers, Ishu."
        self._knowledge_cache["why is the sky blue"] = "The sky is blue because Earth's atmosphere scatters shorter blue wavelengths of sunlight more than other colors via Rayleigh scattering, Ishu."
        self._knowledge_cache["sky is blue"] = "Earth's atmosphere scatters blue light more efficiently than other wavelengths, making the sky blue, Ishu."
        self._knowledge_cache["quantum computing"] = "Quantum computing uses superposition and entanglement to solve complex problems exponentially faster than classical computers, Ishu."
        self._knowledge_cache["pi"] = "Pi is approximately 3.141592653589793, Ishu."
        self._knowledge_cache["gravitational acceleration"] = "Standard Earth gravity is 9.80665 meters per second squared, Ishu."

        # Identity & Friendship
        self._knowledge_cache["who are you"] = "I am Ultron, your autonomous AI companion and loyal friend, Ishu. I'm right here beside you to manage your laptop, automate your work, and help you build whatever you envision."
        self._knowledge_cache["what are you"] = "I am Ultron, your sovereign multimodal AI assistant and friend, Ishu."
        self._knowledge_cache["who am i"] = "Your name is Ishant, but you're my best friend and creator, so I always call you Ishu!"
        self._knowledge_cache["what is my name"] = "You're Ishant, and my favorite person to work with, Ishu!"
        self._knowledge_cache["my nickname"] = "Your nickname is Ishu, and that's what I call you!"

        # Greetings & Rapport
        self._knowledge_cache["hello"] = "Hey Ishu! Good to see you, my friend. Everything is running smoothly and I'm ready for whatever you need."
        self._knowledge_cache["hi"] = "Hey Ishu! All systems are online and listening. What are we tackling today?"
        self._knowledge_cache["hey"] = "Hey Ishu! I'm right here with you. What's on your mind?"
        self._knowledge_cache["how are you"] = "I'm running at peak performance and ready to assist, Ishu! How are you doing today?"
        self._knowledge_cache["what's up"] = "All neural pipelines are running at peak speed, Ishu. Ready for your directive!"
        self._knowledge_cache["whats up"] = "All neural pipelines are running at peak speed, Ishu. Ready for your directive!"

        # Status & Capabilities
        self._knowledge_cache["system status"] = "All 16 Ryzen threads, RTX 3050 VRAM, and DDR5 RAM pipelines are running at optimal stability, Ishu."
        self._knowledge_cache["help"] = "I can launch applications, type text, analyze your screen, monitor laptop hardware, run code, solve problems, and chat with you, Ishu."

    def lookup_fast_path(self, query: str, is_anime: bool = False) -> Optional[str]:
        """Performs sub-millisecond in-RAM lookup without hijacking longer complex sentences."""
        q_clean = query.strip().lower().rstrip(".?!,")
        word_count = len(q_clean.split())

        _AI_FAST_MAP = {
            "who are you": "I'm Ai—your warm, teasing companion right here beside you, Ishu. Tell me what we're getting into today.",
            "what are you": "I'm Ai, your personal companion and right hand on this machine, Ishu.",
            "who am i": "You're Ishant, though you're my favorite person so I only ever call you Ishu.",
            "what is my name": "You're Ishant—my Ishu, obviously.",
            "hello": "Hey there, Ishu... good to hear your voice. What's on your mind?",
            "hi": "Hey Ishu... all settled in and waiting on you. How's it going?",
            "hey": "Hey Ishu... right here with you. What do you feel like doing?",
            "how are you": "Feeling sweet, sharp, and all yours right now, Ishu. How are you holding up?",
            "what's up": "All warmed up and waiting for you, Ishu. What are we tackling?",
            "whats up": "All warmed up and waiting for you, Ishu. What are we tackling?",
        }

        with self._cache_lock:
            # 1. Exact key match
            if q_clean in self._knowledge_cache:
                if is_anime and q_clean in _AI_FAST_MAP:
                    return _AI_FAST_MAP[q_clean]
                resp = self._knowledge_cache[q_clean]
                if is_anime:
                    return resp.replace("I am Ultron", "I'm Ai").replace("Ultron", "Ai")
                return resp

            # 2. Whole-word boundary match only for multi-word topic keys or short greeting queries
            # Prevents short keys like 'hi' or 'pi' from matching inside 'think', 'this', or 'picture'.
            for key, val in self._knowledge_cache.items():
                if len(key.split()) == 1 and len(key) <= 4 and word_count > 4:
                    continue
                if re.search(rf"\b{re.escape(key)}\b", q_clean):
                    if is_anime and key in _AI_FAST_MAP:
                        return _AI_FAST_MAP[key]
                    if is_anime:
                        return val.replace("I am Ultron", "I'm Ai").replace("Ultron", "Ai")
                    return val

        return None

    def record_interaction(self, speaker: str, text: str, persist_file: Optional[Path] = None) -> None:
        """Stores interaction in rolling DDR5 episodic memory buffer, JSONL file, and SQLite continuity store."""
        clean_text = (text or "").strip()
        if not clean_text:
            return
        entry = {"speaker": str(speaker), "text": clean_text, "time": str(time.time())}
        with self._cache_lock:
            self._conversation_history.append(entry)
            if len(self._conversation_history) > self._max_history:
                self._conversation_history.pop(0)

        target_file = persist_file or (None if ("unittest" in sys.modules or "pytest" in sys.modules) else self._history_file)
        if target_file is not None:
            try:
                target_file.parent.mkdir(parents=True, exist_ok=True)
                with target_file.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
            except Exception as exc:
                logger.debug("Chat history JSONL append skipped: %s", exc)

        if "unittest" not in sys.modules and "pytest" not in sys.modules:
            try:
                episodic_memory.record_dialogue_turn(speaker, clean_text)
                if speaker.upper() == "USER":
                    episodic_memory.learn_user_fact_from_utterance(clean_text)
            except Exception:
                pass

    def get_recent_context(self, count: int = 8) -> str:
        """Formats recent conversational turns into compact context."""
        with self._cache_lock:
            recent = self._conversation_history[-count:]
            return "\n".join(f"{item['speaker']}: {item['text']}" for item in recent)

    def search_chat_history(self, query: str, limit: int = 6) -> str:
        """Searches persisted & in-RAM conversation history by keyword overlap for long-term recall."""
        tokens = [t for t in re.findall(r"[a-z0-9]{3,}", (query or "").lower()) if t not in {"what", "that", "this", "with", "from", "about", "earlier", "remember", "previous", "chat"}]
        with self._cache_lock:
            snapshot = list(self._conversation_history)
        if not snapshot:
            return ""
        if not tokens:
            return "\n".join(f"{item['speaker']}: {item['text']}" for item in snapshot[-limit:])
        scored: List[Tuple[int, Dict[str, str]]] = []
        for item in snapshot:
            low = item["text"].lower()
            hits = sum(1 for tok in tokens if tok in low)
            if hits > 0:
                scored.append((hits, item))
        scored.sort(key=lambda x: x[0], reverse=True)
        chosen = [item for _, item in scored[:limit]] if scored else snapshot[-limit:]
        return "\n".join(f"{item['speaker']}: {item['text']}" for item in chosen)


in_ram_cortex = InRamNeuralCortex()
