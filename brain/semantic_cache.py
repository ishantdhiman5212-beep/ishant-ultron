"""
Project Ultron OMEGA-CORTEX v7.0 - Sub-1ms Semantic Intent Cache
Combines an in-memory `OrderedDict` LRU (`maxlen=512`) with persistent SQLite WAL
storage so repeatable `action_only` DAG plans resolve in <0.5 ms with zero network
calls and zero CPU/GPU overhead, while `chat_only` turns stay fresh and uncached.
"""

from __future__ import annotations

import json
import logging
import re
import sqlite3
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional

from core.config import settings
from core.telemetry import telemetry

logger = logging.getLogger("Ultron.SemanticCache")

_WS_RE = re.compile(r"\s+")
_TRAIL_PUNCT_RE = re.compile(r"[.?!,\s]+$")


def normalize_intent_signature(utterance: str) -> str:
    """
    Produces a deterministic canonical intent key from an utterance without
    discarding meaningful conversational words or question structure.
    """
    text = (utterance or "").strip().lower()
    if not text:
        return ""
    is_question = text.endswith("?")
    stripped = _TRAIL_PUNCT_RE.sub("", text)
    norm = _WS_RE.sub(" ", stripped).strip()
    if not norm:
        return ""
    return f"{norm}?" if is_question else norm


class CachedIntentEntry:
    """Memory-compact cached action DAG envelope using `__slots__`."""

    __slots__ = (
        "cache_key",
        "signature",
        "persona",
        "internal_reasoning",
        "spoken_response",
        "dag_nodes",
        "hits",
        "updated_at",
    )

    def __init__(
        self,
        cache_key: str,
        signature: str,
        persona: str,
        internal_reasoning: str,
        spoken_response: str,
        dag_nodes: List[Dict[str, Any]],
        hits: int = 1,
        updated_at: float = 0.0,
    ) -> None:
        self.cache_key = cache_key
        self.signature = signature
        self.persona = persona
        self.internal_reasoning = internal_reasoning
        self.spoken_response = spoken_response
        self.dag_nodes = dag_nodes
        self.hits = hits
        self.updated_at = updated_at or time.time()


class SemanticIntentCache:
    """
    Zero-latency OrderedDict LRU (maxlen=512) + SQLite WAL cache for repeatable OS/browser DAG plans.
    """

    __slots__ = (
        "db_path",
        "max_entries",
        "_lock",
        "_lru",
        "_vec_map",
        "_conn",
        "_initialized",
    )

    _instance: Optional["SemanticIntentCache"] = None
    _singleton_lock = threading.Lock()

    def __new__(cls, db_path: Optional[Path] = None, max_entries: int = 512) -> "SemanticIntentCache":
        if db_path is not None:
            inst = super().__new__(cls)
            inst._initialized = False
            return inst
        with cls._singleton_lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._initialized = False
            return cls._instance

    def __init__(self, db_path: Optional[Path] = None, max_entries: int = 512) -> None:
        if getattr(self, "_initialized", False):
            return
        self.db_path = db_path or (settings.DATA_ROOT / "memory" / "semantic_intent_cache.db")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.max_entries = max(16, int(max_entries))
        self._lock = threading.Lock()
        self._lru: OrderedDict[str, CachedIntentEntry] = OrderedDict()
        self._vec_map: Dict[str, Tuple[Any, int]] = {}
        self._conn = self._open_conn()
        self._init_schema()
        self._warm_load_lru()
        self._initialized = True

    def _open_conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=5.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA temp_store=MEMORY;")
        return conn

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS semantic_intent_cache (
                    cache_key TEXT PRIMARY KEY,
                    signature TEXT NOT NULL,
                    persona TEXT NOT NULL,
                    internal_reasoning TEXT NOT NULL,
                    spoken_response TEXT NOT NULL,
                    dag_nodes_json TEXT NOT NULL,
                    hits INTEGER DEFAULT 1,
                    updated_at REAL NOT NULL
                );
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_semantic_cache_updated ON semantic_intent_cache(updated_at DESC);"
            )
            self._conn.commit()

    def _warm_load_lru(self) -> None:
        with self._lock:
            rows = self._conn.execute(
                "SELECT cache_key, signature, persona, internal_reasoning, spoken_response, dag_nodes_json, hits, updated_at "
                "FROM semantic_intent_cache ORDER BY updated_at DESC LIMIT ?;",
                (self.max_entries,),
            ).fetchall()
            # Insert oldest->newest so newest sit at LRU MRU tail
            for row in reversed(rows):
                try:
                    nodes = json.loads(row["dag_nodes_json"])
                    if not isinstance(nodes, list) or not nodes:
                        continue
                    self._lru[row["cache_key"]] = CachedIntentEntry(
                        cache_key=row["cache_key"],
                        signature=row["signature"],
                        persona=row["persona"],
                        internal_reasoning=row["internal_reasoning"],
                        spoken_response=row["spoken_response"],
                        dag_nodes=nodes,
                        hits=int(row["hits"] or 1),
                        updated_at=float(row["updated_at"] or 0.0),
                    )
                    self._index_entry_lsh(row["cache_key"], row["signature"])
                except Exception:
                    continue

    @staticmethod
    def _slot_arity(sig: str) -> Tuple[int, int]:
        """Counts numeric literals and path/URL tokens to prevent false fuzzy hits across differing args."""
        nums = len(re.findall(r"\b\d+(?:\.\d+)?\b", sig or ""))
        paths = len(re.findall(r"(?:https?://|[a-z]:\\|/[\w.-]+)", sig or "", re.I))
        return nums, paths

    def _index_entry_lsh(self, cache_key: str, sig: str) -> None:
        try:
            from brain.aether_memory_graph import encode_lsh_vector

            vec64, _ = encode_lsh_vector(sig)
            self._vec_map[cache_key] = (vec64, sum(self._slot_arity(sig)))
        except Exception:
            pass

    @staticmethod
    def _make_key(signature: str, persona_mode: str) -> str:
        return f"{persona_mode}::{signature}"

    def lookup(self, utterance: str, persona_mode: str = "ultron") -> Optional[Dict[str, Any]]:
        """
        Looks up an utterance in the in-memory OrderedDict LRU in <0.5ms.
        Returns a dict payload ready for `OmegaBrainResponse` construction, or None on miss.
        """
        t0 = time.perf_counter_ns()
        sig = normalize_intent_signature(utterance)
        if not sig:
            return None
        key = self._make_key(sig, persona_mode)
        with self._lock:
            entry = self._lru.get(key)
            lsh_fuzzy_hit = False
            if entry is None:
                # SERAPHIM-APEX v30.0: Sub-0.3ms CPU LSH vector similarity lookup (threshold >= 0.88)
                try:
                    import numpy as np
                    from brain.aether_memory_graph import encode_lsh_vector

                    q_vec, _ = encode_lsh_vector(sig)
                    q_arity = sum(self._slot_arity(sig))
                    prefix = f"{persona_mode}::"
                    best_k: Optional[str] = None
                    best_sim = 0.88
                    for ck, ent in self._lru.items():
                        if not ck.startswith(prefix):
                            continue
                        v_pair = self._vec_map.get(ck)
                        if v_pair is None or v_pair[1] != q_arity:
                            continue
                        sim = float(np.dot(q_vec, v_pair[0]))
                        if sim >= best_sim:
                            best_sim = sim
                            best_k = ck
                    if best_k is not None:
                        entry = self._lru[best_k]
                        key = best_k
                        lsh_fuzzy_hit = True
                except Exception:
                    entry = None
            if entry is None:
                ms = (time.perf_counter_ns() - t0) / 1_000_000.0
                telemetry.record_ms("semantic_cache_miss_ms", ms)
                return None
            self._lru.move_to_end(key, last=True)
            entry.hits += 1
            entry.updated_at = time.time()
            payload = {
                "internal_reasoning": entry.internal_reasoning,
                "detected_emotion": "neutral",
                "interaction_mode": "action_only",
                "spoken_response": entry.spoken_response,
                "dag_nodes": [dict(n) for n in entry.dag_nodes],
                "cacheable_action": True,
                "memory_facts_to_save": [],
                "cache_hit": True,
                "lsh_fuzzy_hit": lsh_fuzzy_hit,
            }
        try:
            from core.state_store import state_store

            state_store.update_brain(lsh_cache_hit=lsh_fuzzy_hit)
        except Exception:
            pass
        ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        telemetry.record_ms("semantic_cache_hit_ms", ms)
        return payload

    def store(
        self,
        utterance: str,
        *,
        persona_mode: str,
        interaction_mode: str,
        cacheable_action: bool,
        internal_reasoning: str,
        spoken_response: str,
        dag_nodes: List[Dict[str, Any]],
    ) -> bool:
        """
        Persists repeatable `action_only` DAG plans into RAM LRU + SQLite WAL.
        Never caches `chat_only` or `chat_and_action` responses.
        """
        if str(interaction_mode).lower() != "action_only" or not cacheable_action or not dag_nodes:
            return False
        sig = normalize_intent_signature(utterance)
        if not sig:
            return False

        key = self._make_key(sig, persona_mode)
        now = time.time()
        clean_nodes = [dict(n) for n in dag_nodes]
        entry = CachedIntentEntry(
            cache_key=key,
            signature=sig,
            persona=persona_mode,
            internal_reasoning=internal_reasoning,
            spoken_response=spoken_response,
            dag_nodes=clean_nodes,
            hits=1,
            updated_at=now,
        )

        with self._lock:
            self._lru[key] = entry
            self._lru.move_to_end(key, last=True)
            self._index_entry_lsh(key, sig)
            evicted_keys: List[str] = []
            while len(self._lru) > self.max_entries:
                old_k, _ = self._lru.popitem(last=False)
                self._vec_map.pop(old_k, None)
                evicted_keys.append(old_k)

            self._conn.execute(
                """
                INSERT INTO semantic_intent_cache (
                    cache_key, signature, persona, internal_reasoning,
                    spoken_response, dag_nodes_json, hits, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, 1, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    internal_reasoning=excluded.internal_reasoning,
                    spoken_response=excluded.spoken_response,
                    dag_nodes_json=excluded.dag_nodes_json,
                    hits=semantic_intent_cache.hits + 1,
                    updated_at=excluded.updated_at;
                """,
                (
                    key,
                    sig,
                    persona_mode,
                    internal_reasoning,
                    spoken_response,
                    json.dumps(clean_nodes, ensure_ascii=False),
                    now,
                ),
            )
            for ek in evicted_keys:
                self._conn.execute("DELETE FROM semantic_intent_cache WHERE cache_key = ?;", (ek,))
            self._conn.commit()
        return True

    def clear(self) -> None:
        with self._lock:
            self._lru.clear()
            self._vec_map.clear()
            self._conn.execute("DELETE FROM semantic_intent_cache;")
            self._conn.commit()

    def size(self) -> int:
        with self._lock:
            return len(self._lru)

    def close(self) -> None:
        with self._lock:
            if getattr(self, "_conn", None) is not None:
                try:
                    self._conn.close()
                except Exception:
                    pass
                self._conn = None  # type: ignore[assignment]


semantic_cache = SemanticIntentCache()
