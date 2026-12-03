"""
Project Ultron SERAPHIM-APEX v30.0 - Zero-VRAM SimHash/LSH Vector + Temporal Knowledge Graph Memory
Computes deterministic 64-float32 Signed Random Projection (LSH) embeddings and 256-bit SimHash
signatures from character 3-grams + word unigrams/bigrams in <0.15ms strictly on CPU (0 MB VRAM).
Persists `(subject, predicate, object, weight, updated_at)` triples in SQLite WAL and retrieves
knowledge via Reciprocal Rank Fusion (BM25 + LSH Vector + Exponential-Decay Graph Salience).
"""

from __future__ import annotations

import logging
import math
import re
import sqlite3
import threading
import time
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from core.config import settings

logger = logging.getLogger("Ultron.AetherMemoryGraph")

_LSH_BUCKETS = 2048
_LSH_DIM = 64
_SIMHASH_BITS = 256

LSH_NODE_DTYPE = np.dtype(
    [
        ("doc_id", "<i8"),
        ("vec64", "<64f4"),
        ("simhash", "<4u8"),
        ("weight", "<f4"),
        ("updated_at", "<f8"),
    ]
)


def _build_projection_matrix(seed: int = 30) -> np.ndarray:
    """Builds a fixed orthogonalized random projection matrix in RAM (<1ms once on import)."""
    rng = np.random.default_rng(seed)
    mat = rng.standard_normal((_LSH_BUCKETS, _LSH_DIM), dtype=np.float32)
    # Column-wise QR orthogonalization keeps subspace projection balanced & distance-preserving
    q, _ = np.linalg.qr(mat, mode="reduced")
    return np.ascontiguousarray(q.astype(np.float32))


_PROJ_MAT: np.ndarray = _build_projection_matrix(seed=30)
_SIMHASH_PROJ: np.ndarray = _build_projection_matrix(seed=303)  # Orthogonal proj reused across bits below
_TOKEN_RE = re.compile(r"[a-z0-9_]+")


def encode_lsh_vector(text: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Encodes text into `(vec64: float32[64], simhash: uint64[4])` strictly on CPU in <0.15ms.
    Uses CRC32 deterministic feature hashing over word unigrams, bigrams, and char 3-grams.
    """
    clean = " ".join((text or "").lower().split())
    if not clean:
        return np.zeros(_LSH_DIM, dtype=np.float32), np.zeros(4, dtype=np.uint64)

    tf = np.zeros(_LSH_BUCKETS, dtype=np.float32)
    words = _TOKEN_RE.findall(clean)
    for w in words:
        tf[zlib.crc32(w.encode("utf-8")) % _LSH_BUCKETS] += 0.9
        if len(w) >= 4:
            tf[zlib.crc32(w[:5].encode("utf-8")) % _LSH_BUCKETS] += 1.6
    for i in range(len(words) - 1):
        bg = f"{words[i]}_{words[i + 1]}"
        tf[zlib.crc32(bg.encode("utf-8")) % _LSH_BUCKETS] += 0.35
    padded = f" {clean} "
    for i in range(len(padded) - 2):
        tri = padded[i : i + 3]
        tf[zlib.crc32(tri.encode("utf-8")) % _LSH_BUCKETS] += 1.25

    raw_vec = tf @ _PROJ_MAT
    norm = float(np.linalg.norm(raw_vec))
    vec64 = (raw_vec / norm).astype(np.float32) if norm > 1e-8 else np.zeros(_LSH_DIM, dtype=np.float32)

    # 256-bit SimHash packed into 4 x uint64 using 4 deterministic 64-bit rotated projections
    simhash = np.zeros(4, dtype=np.uint64)
    for block in range(4):
        shift = (block * 17) % _LSH_BUCKETS
        rolled_tf = np.roll(tf, shift)
        bits = (rolled_tf @ _SIMHASH_PROJ) >= 0.0
        packed = np.packbits(bits.astype(np.uint8))
        simhash[block] = int.from_bytes(packed.tobytes(), "little", signed=False)
    return vec64, simhash


def simhash_hamming(a: np.ndarray, b: np.ndarray) -> int:
    xor_arr = np.bitwise_xor(a, b)
    return int(sum(int(v).bit_count() for v in xor_arr))


class AetherMemoryGraph:
    """Zero-VRAM LSH Vector Store + Temporal SQLite Knowledge Graph with RRF retrieval."""

    _instance: Optional["AetherMemoryGraph"] = None
    _singleton_lock = threading.Lock()

    def __new__(cls, db_path: Optional[Path] = None) -> "AetherMemoryGraph":
        if db_path is not None:
            inst = super().__new__(cls)
            inst._initialized = False
            return inst
        with cls._singleton_lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._initialized = False
            return cls._instance

    def __init__(self, db_path: Optional[Path] = None) -> None:
        if getattr(self, "_initialized", False):
            return
        self.db_path = db_path or (settings.DATA_ROOT / "memory" / "aether_memory_graph.db")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = self._open_conn()
        self._init_schema()
        self._doc_texts: Dict[int, Tuple[str, str]] = {}
        self._nodes: np.ndarray = np.zeros(0, dtype=LSH_NODE_DTYPE)
        self._warm_load()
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
                CREATE TABLE IF NOT EXISTS kg_triples (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    subject TEXT NOT NULL,
                    predicate TEXT NOT NULL,
                    object TEXT NOT NULL,
                    weight REAL NOT NULL DEFAULT 1.0,
                    updated_at REAL NOT NULL,
                    UNIQUE(subject, predicate, object)
                );
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS doc_vectors (
                    doc_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    text TEXT NOT NULL,
                    source TEXT NOT NULL DEFAULT 'memory',
                    vec_blob BLOB NOT NULL,
                    simhash_blob BLOB NOT NULL,
                    weight REAL NOT NULL DEFAULT 1.0,
                    updated_at REAL NOT NULL
                );
                """
            )
            self._conn.execute("CREATE INDEX IF NOT EXISTS idx_kg_subj ON kg_triples(subject);")
            self._conn.execute("CREATE INDEX IF NOT EXISTS idx_kg_obj ON kg_triples(object);")
            self._conn.commit()

    def _warm_load(self) -> None:
        with self._lock:
            rows = self._conn.execute(
                "SELECT doc_id, text, source, vec_blob, simhash_blob, weight, updated_at "
                "FROM doc_vectors ORDER BY updated_at DESC LIMIT 2048;"
            ).fetchall()
            if not rows:
                self._nodes = np.zeros(0, dtype=LSH_NODE_DTYPE)
                return
            arr = np.zeros(len(rows), dtype=LSH_NODE_DTYPE)
            for idx, r in enumerate(rows):
                arr[idx]["doc_id"] = int(r["doc_id"])
                arr[idx]["vec64"] = np.frombuffer(r["vec_blob"], dtype=np.float32)[:_LSH_DIM]
                arr[idx]["simhash"] = np.frombuffer(r["simhash_blob"], dtype=np.uint64)[:4]
                arr[idx]["weight"] = float(r["weight"] or 1.0)
                arr[idx]["updated_at"] = float(r["updated_at"] or 0.0)
                self._doc_texts[int(r["doc_id"])] = (str(r["text"]), str(r["source"]))
            self._nodes = arr

    def upsert_triple(self, subject: str, predicate: str, obj: str, *, weight: float = 1.0) -> None:
        s = " ".join((subject or "").strip().split())[:80]
        p = " ".join((predicate or "").strip().split())[:48]
        o = " ".join((obj or "").strip().split())[:120]
        if not s or not p or not o:
            return
        now = time.time()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO kg_triples(subject, predicate, object, weight, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(subject, predicate, object) DO UPDATE SET
                    weight = MIN(10.0, kg_triples.weight + excluded.weight * 0.5),
                    updated_at = excluded.updated_at;
                """,
                (s.lower(), p.lower(), o, float(weight), now),
            )
            self._conn.commit()
        self.index_document(f"{s} {p} {o}", source="kg_triple", weight=weight)

    def index_document(self, text: str, *, source: str = "memory", weight: float = 1.0) -> int:
        clean = " ".join((text or "").strip().split())[:512]
        if not clean:
            return 0
        vec64, simhash = encode_lsh_vector(clean)
        now = time.time()
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO doc_vectors(text, source, vec_blob, simhash_blob, weight, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?);",
                (clean, source[:32], vec64.tobytes(), simhash.tobytes(), float(weight), now),
            )
            doc_id = int(cur.lastrowid)
            self._conn.commit()
            node = np.zeros(1, dtype=LSH_NODE_DTYPE)
            node[0]["doc_id"] = doc_id
            node[0]["vec64"] = vec64
            node[0]["simhash"] = simhash
            node[0]["weight"] = float(weight)
            node[0]["updated_at"] = now
            self._nodes = np.concatenate((node, self._nodes))[:2048]
            self._doc_texts[doc_id] = (clean, source[:32])
            return doc_id

    def get_triples_for_entities(self, query: str, limit: int = 4) -> List[Dict[str, Any]]:
        tokens = [t for t in _TOKEN_RE.findall((query or "").lower()) if len(t) >= 2]
        if not tokens:
            return []
        with self._lock:
            rows = self._conn.execute(
                "SELECT subject, predicate, object, weight, updated_at FROM kg_triples ORDER BY updated_at DESC LIMIT 200;"
            ).fetchall()
        now = time.time()
        scored: List[Tuple[float, Dict[str, Any]]] = []
        tok_set = set(tokens)
        for r in rows:
            s, p, o = str(r["subject"]), str(r["predicate"]), str(r["object"])
            blob_toks = set(_TOKEN_RE.findall(f"{s} {p} {o}".lower()))
            overlap = len(tok_set & blob_toks)
            if overlap == 0:
                continue
            dt = max(0.0, now - float(r["updated_at"] or now))
            salience = overlap * float(r["weight"] or 1.0) * math.exp(-1e-6 * dt)
            scored.append((salience, {"subject": s, "predicate": p, "object": o, "score": round(salience, 4)}))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [item for _, item in scored[:limit]]

    def query_rrf(
        self,
        query: str,
        *,
        top_k: int = 5,
        lambda_decay: float = 1e-6,
    ) -> List[Dict[str, Any]]:
        """
        Fuses lexical BM25-style token rank, CPU LSH cosine rank, and exponential-decay
        graph salience:
          RRF(d) = 0.40/(60 + r_bm25) + 0.40/(60 + r_vec) + 0.20 * GraphSalience * exp(-lambda * dt)
        """
        q_vec, _ = encode_lsh_vector(query)
        q_toks = set(_TOKEN_RE.findall((query or "").lower()))
        with self._lock:
            nodes = self._nodes.copy()
            doc_map = dict(self._doc_texts)
        if len(nodes) == 0:
            return []

        now = time.time()
        cos_scores = nodes["vec64"] @ q_vec  # Vectorized SIMD matrix-vector dot product
        vec_order = np.argsort(-cos_scores)
        r_vec = np.empty(len(nodes), dtype=np.int32)
        r_vec[vec_order] = np.arange(1, len(nodes) + 1)

        # Lexical BM25-like overlap rank across indexed documents
        lex_scores = np.zeros(len(nodes), dtype=np.float32)
        for i in range(len(nodes)):
            did = int(nodes[i]["doc_id"])
            txt = doc_map.get(did, ("", ""))[0].lower()
            dtoks = set(_TOKEN_RE.findall(txt))
            if q_toks and dtoks:
                inter = len(q_toks & dtoks)
                lex_scores[i] = float(inter) / math.sqrt(len(dtoks) + 1.0)
        bm25_order = np.argsort(-lex_scores)
        r_bm25 = np.empty(len(nodes), dtype=np.int32)
        r_bm25[bm25_order] = np.arange(1, len(nodes) + 1)

        dt_arr = np.maximum(0.0, now - nodes["updated_at"])
        salience = np.clip(nodes["weight"] / 5.0, 0.05, 1.0) * np.exp(-float(lambda_decay) * dt_arr)
        rrf_scores = (0.40 / (60.0 + r_bm25)) + (0.40 / (60.0 + r_vec)) + (0.20 * salience)

        top_idx = np.argsort(-rrf_scores)[: max(1, int(top_k))]
        results: List[Dict[str, Any]] = []
        for idx in top_idx:
            did = int(nodes[idx]["doc_id"])
            txt, src = doc_map.get(did, ("", "memory"))
            results.append(
                {
                    "doc_id": did,
                    "text": txt,
                    "source": src,
                    "rrf_score": round(float(rrf_scores[idx]), 5),
                    "vec_sim": round(float(cos_scores[idx]), 4),
                    "lex_score": round(float(lex_scores[idx]), 4),
                }
            )
        return results

    def format_knowledge_graph_block(self, query: str, *, max_chars: int = 170) -> str:
        """Builds compact <45-token <knowledge_graph> context block for OmegaCortex."""
        triples = self.get_triples_for_entities(query, limit=3)
        parts = [f"{t['subject']}-{t['predicate']}->{t['object']}" for t in triples]
        if not parts:
            rrf = self.query_rrf(query, top_k=2)
            parts = [r["text"][:52] for r in rrf if r["vec_sim"] >= 0.45]
        if not parts:
            return ""
        body = "; ".join(parts)[:max_chars]
        return f"<knowledge_graph>{body}</knowledge_graph>"

    def close(self) -> None:
        with self._lock:
            if getattr(self, "_conn", None) is not None:
                try:
                    self._conn.close()
                except Exception:
                    pass
                self._conn = None  # type: ignore[assignment]


aether_memory_graph = AetherMemoryGraph()
