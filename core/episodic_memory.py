"""
Project Ultron v4.0 - Episodic Memory & Vector Store
SQLite FTS5 full-text search combined with nomic-embed-text vector embeddings
for persistent recall of mastered dynamic skills, UI workflows, and user preferences.
"""

import re
import time
import json
import sqlite3
import logging
import threading
import urllib.request
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import numpy as np

from config.settings import settings

logger = logging.getLogger("Ultron.EpisodicMemory")


class EpisodicMemory:
    """Manages persistent skills, workflows, and semantic embeddings capped under 750 MB."""

    _instance: Optional["EpisodicMemory"] = None
    _lock = threading.Lock()

    def __new__(cls) -> "EpisodicMemory":
        with cls._lock:
            if cls._instance is None:
                cls._instance = super(EpisodicMemory, cls).__new__(cls)
                cls._instance._initialized = False
            return cls._instance

    def __init__(self) -> None:
        if getattr(self, "_initialized", False):
            return

        self.db_path = settings.DATA_ROOT / "memory" / "episodic_memory.db"
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._db_lock = threading.Lock()
        self._init_db()
        self._initialized = True
        logger.info("EpisodicMemory initialized at: %s", self.db_path)

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        """Initializes tables for skills and semantic embeddings."""
        with self._db_lock:
            conn = self._get_connection()
            try:
                cursor = conn.cursor()
                cursor.execute("PRAGMA journal_mode=WAL;")
                cursor.execute("PRAGMA synchronous=NORMAL;")

                # Mastered Skills Table
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS mastered_skills (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        skill_name TEXT UNIQUE NOT NULL,
                        intent_description TEXT NOT NULL,
                        python_code TEXT NOT NULL,
                        tags TEXT NOT NULL,
                        success_count INTEGER DEFAULT 1,
                        last_used_timestamp REAL NOT NULL
                    );
                """)

                # Skill Embeddings Table for Semantic Vector Recall
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS skill_embeddings (
                        skill_id INTEGER PRIMARY KEY,
                        embedding_json TEXT NOT NULL,
                        FOREIGN KEY(skill_id) REFERENCES mastered_skills(id) ON DELETE CASCADE
                    );
                """)

                # FTS5 Virtual Table for Sub-5ms Keyword Search
                cursor.execute("""
                    CREATE VIRTUAL TABLE IF NOT EXISTS skills_fts USING fts5(
                        skill_name,
                        intent_description,
                        tags,
                        content='mastered_skills',
                        content_rowid='id'
                    );
                """)

                # User Profile & Relational Memory Table (Remembers Ishant / Ishu permanently)
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS user_profile (
                        key TEXT PRIMARY KEY,
                        value TEXT NOT NULL,
                        updated_at REAL NOT NULL
                    );
                """)
                now_ts = time.time()
                cursor.execute("""
                    INSERT OR IGNORE INTO user_profile (key, value, updated_at) VALUES
                        ('name', 'Ishant', ?),
                        ('nickname', 'Ishu', ?),
                        ('relationship', 'Close friend and creator', ?),
                        ('personality_note', 'Talk like a loyal, trusted friend. Never recite laptop specs on boot/startup.', ?);
                """, (now_ts, now_ts, now_ts, now_ts))

                # Cross-session persistent conversational memory
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS dialogue_history (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        speaker TEXT NOT NULL,
                        message TEXT NOT NULL,
                        timestamp REAL NOT NULL
                    );
                """)
                conn.commit()
            finally:
                conn.close()

    def get_embedding(self, text: str) -> Optional[List[float]]:
        """Queries Ollama nomic-embed-text for vector embedding representation."""
        try:
            req_data = json.dumps({"model": settings.MODEL_EMBEDDING, "prompt": text}).encode("utf-8")
            req = urllib.request.Request(
                f"{settings.OLLAMA_HOST}/api/embeddings",
                data=req_data,
                headers={"Content-Type": "application/json"},
                method="POST"
            )
            with urllib.request.urlopen(req, timeout=3.0) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode("utf-8"))
                    return data.get("embedding")
        except Exception:
            pass
        return None

    def store_skill(
        self,
        skill_name: str,
        intent_description: str,
        python_code: str,
        tags: str = "dynamic,python"
    ) -> bool:
        """Saves a verified dynamic skill into SQLite and updates FTS index & vector store."""
        import time
        with self._db_lock:
            conn = self._get_connection()
            try:
                cursor = conn.cursor()
                cursor.execute("""
                    INSERT INTO mastered_skills (skill_name, intent_description, python_code, tags, last_used_timestamp)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(skill_name) DO UPDATE SET
                        python_code=excluded.python_code,
                        intent_description=excluded.intent_description,
                        success_count=success_count + 1,
                        last_used_timestamp=excluded.last_used_timestamp;
                """, (skill_name, intent_description, python_code, tags, time.time()))

                skill_id = cursor.lastrowid
                # Update FTS5
                cursor.execute("""
                    INSERT INTO skills_fts (rowid, skill_name, intent_description, tags)
                    VALUES (?, ?, ?, ?);
                """, (skill_id, skill_name, intent_description, tags))

                # Store Vector Embedding if available
                embedding = self.get_embedding(f"{skill_name} {intent_description} {tags}")
                if embedding:
                    cursor.execute("""
                        INSERT OR REPLACE INTO skill_embeddings (skill_id, embedding_json)
                        VALUES (?, ?);
                    """, (skill_id, json.dumps(embedding)))

                conn.commit()
                logger.info("Mastered skill '%s' permanently stored in episodic memory.", skill_name)
                return True
            except Exception as exc:
                logger.error("Failed to store skill in episodic memory: %s", exc)
                return False
            finally:
                conn.close()

    def search_skills(self, query: str, limit: int = 3) -> List[Dict[str, Any]]:
        """
        Sub-50ms hybrid skill recall:
        First checks FTS5 full-text index; if empty, uses cosine similarity on embeddings.
        """
        results: List[Dict[str, Any]] = []
        with self._db_lock:
            conn = self._get_connection()
            try:
                cursor = conn.cursor()
                # 1. Try FTS5 search
                clean_query = "".join(c for c in query if c.isalnum() or c.isspace()).strip()
                if clean_query:
                    cursor.execute("""
                        SELECT s.id, s.skill_name, s.intent_description, s.python_code, s.tags, s.success_count
                        FROM mastered_skills s
                        JOIN skills_fts f ON s.id = f.rowid
                        WHERE skills_fts MATCH ?
                        ORDER BY rank LIMIT ?;
                    """, (clean_query, limit))
                    for row in cursor.fetchall():
                        results.append({
                            "id": row["id"],
                            "skill_name": row["skill_name"],
                            "intent_description": row["intent_description"],
                            "python_code": row["python_code"],
                            "tags": row["tags"],
                            "success_count": row["success_count"],
                            "match_source": "fts5"
                        })

                # 2. Semantic vector cosine similarity fallback if FTS returned nothing and skills exist
                if not results:
                    cursor.execute("SELECT COUNT(*) as cnt FROM skill_embeddings;")
                    cnt_row = cursor.fetchone()
                    if cnt_row and cnt_row["cnt"] > 0:
                        query_emb = self.get_embedding(query)
                        if query_emb:
                            cursor.execute("SELECT skill_id, embedding_json FROM skill_embeddings;")
                            candidates = cursor.fetchall()
                            scored = []
                            q_vec = np.array(query_emb, dtype=np.float32)
                            q_norm = np.linalg.norm(q_vec) or 1.0

                            for cand in candidates:
                                c_vec = np.array(json.loads(cand["embedding_json"]), dtype=np.float32)
                                c_norm = np.linalg.norm(c_vec) or 1.0
                                sim = float(np.dot(q_vec, c_vec) / (q_norm * c_norm))
                                scored.append((sim, cand["skill_id"]))

                            scored.sort(key=lambda x: x[0], reverse=True)
                            for sim, s_id in scored[:limit]:
                                if sim > 0.65:
                                    cursor.execute("SELECT * FROM mastered_skills WHERE id = ?;", (s_id,))
                                    row = cursor.fetchone()
                                    if row:
                                        results.append({
                                            "id": row["id"],
                                            "skill_name": row["skill_name"],
                                            "intent_description": row["intent_description"],
                                            "python_code": row["python_code"],
                                            "tags": row["tags"],
                                            "success_count": row["success_count"],
                                            "similarity": round(sim, 3),
                                            "match_source": "vector"
                                        })
                return results
            finally:
                conn.close()

    def get_user_property(self, key: str, default: Optional[str] = None) -> Optional[str]:
        """Retrieves a persistent user profile attribute from memory."""
        with self._db_lock:
            conn = self._get_connection()
            try:
                cursor = conn.cursor()
                cursor.execute("SELECT value FROM user_profile WHERE key = ?;", (key,))
                row = cursor.fetchone()
                return row["value"] if row else default
            finally:
                conn.close()

    def set_user_property(self, key: str, value: str) -> bool:
        """Stores or updates a persistent user profile attribute in memory."""
        with self._db_lock:
            conn = self._get_connection()
            try:
                cursor = conn.cursor()
                cursor.execute("""
                    INSERT INTO user_profile (key, value, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(key) DO UPDATE SET
                        value=excluded.value,
                        updated_at=excluded.updated_at;
                """, (key, value, time.time()))
                conn.commit()
                return True
            except Exception as exc:
                logger.error("Failed to update user property '%s': %s", key, exc)
                return False
            finally:
                conn.close()

    def get_user_profile(self) -> Dict[str, str]:
        """Returns all stored user profile attributes as a key-value dictionary."""
        with self._db_lock:
            conn = self._get_connection()
            try:
                cursor = conn.cursor()
                cursor.execute("SELECT key, value FROM user_profile;")
                rows = cursor.fetchall()
                return {row["key"]: row["value"] for row in rows}
            finally:
                conn.close()

    def record_dialogue_turn(self, speaker: str, message: str, max_rows: int = 1500) -> None:
        """Persists a conversational turn so Ultron & Ai remember Ishu across sessions and Tier-2 deep recall."""
        msg = (message or "").strip()
        if not msg:
            return
        with self._db_lock:
            conn = self._get_connection()
            try:
                cursor = conn.cursor()
                cursor.execute(
                    "INSERT INTO dialogue_history (speaker, message, timestamp) VALUES (?, ?, ?);",
                    (speaker.strip()[:24], msg[:1200], time.time()),
                )
                cursor.execute(
                    "DELETE FROM dialogue_history WHERE id NOT IN (SELECT id FROM dialogue_history ORDER BY id DESC LIMIT ?);",
                    (int(max_rows),),
                )
                conn.commit()
            except Exception as exc:
                logger.debug("Dialogue persistence skipped: %s", exc)
            finally:
                conn.close()

    def get_recent_dialogue_turns(self, limit: int = 5) -> List[Dict[str, str]]:
        """Loads Tier-1 working memory (most recent 4-5 cross-session conversational turns in chronological order)."""
        with self._db_lock:
            conn = self._get_connection()
            try:
                rows = conn.execute(
                    "SELECT speaker, message, timestamp FROM dialogue_history ORDER BY id DESC LIMIT ?;",
                    (int(limit),),
                ).fetchall()
                return [
                    {"speaker": r["speaker"], "text": r["message"], "time": str(r["timestamp"])}
                    for r in reversed(rows)
                ]
            except Exception:
                return []
            finally:
                conn.close()

    def recall_dialogue_archive(
        self,
        query: str,
        time_hint: str = "all",
        limit: int = 6,
    ) -> List[Dict[str, str]]:
        """
        Tier-2 On-Demand Deep Memory Recall.
        Searches archived dialogue_history (older than the 5-turn working window, or across any time_hint:
        'all' | 'today' | 'yesterday' | 'last_week') plus stored user_profile facts matching the keywords.
        """
        from datetime import datetime, timedelta

        now = datetime.now()
        today_start = now.replace(hour=0, minute=0, second=0, microsecond=0)
        hint = (time_hint or "all").strip().lower()
        min_ts = 0.0
        max_ts = time.time() + 60.0
        if hint == "today":
            min_ts = today_start.timestamp()
        elif hint == "yesterday":
            min_ts = (today_start - timedelta(days=1)).timestamp()
            max_ts = today_start.timestamp()
        elif hint == "last_week":
            min_ts = (today_start - timedelta(days=7)).timestamp()

        stopwords = {
            "do", "you", "remember", "recall", "what", "when", "where", "who", "why", "how",
            "did", "i", "we", "me", "my", "the", "a", "an", "that", "this", "it", "is", "was",
            "were", "about", "earlier", "before", "yesterday", "today", "last", "week", "tell",
            "told", "asked", "said", "talked", "mentioned", "remind", "please", "to", "for", "of",
            "in", "on", "with", "and", "or",
        }
        tokens = [
            tok for tok in re.findall(r"[a-z0-9_+#.-]{2,}", (query or "").lower())
            if tok not in stopwords
        ]
        if not tokens:
            tokens = [tok for tok in re.findall(r"[a-z0-9_+#.-]{2,}", (query or "").lower())]

        matches: List[Tuple[float, Dict[str, str]]] = []
        with self._db_lock:
            conn = self._get_connection()
            try:
                rows = conn.execute(
                    "SELECT id, speaker, message, timestamp FROM dialogue_history "
                    "WHERE timestamp >= ? AND timestamp <= ? ORDER BY id DESC LIMIT 400;",
                    (min_ts, max_ts),
                ).fetchall()
                for row in rows:
                    msg_low = (row["message"] or "").lower()
                    if tokens:
                        hits = sum(1 for t in tokens if t in msg_low)
                        if hits == 0:
                            continue
                        score = float(hits) + (0.15 if row["speaker"].upper() == "USER" else 0.0)
                    else:
                        score = 0.5
                    ts_str = datetime.fromtimestamp(float(row["timestamp"])).strftime("%Y-%m-%d %H:%M")
                    matches.append((
                        score,
                        {
                            "speaker": row["speaker"],
                            "text": row["message"],
                            "time": str(row["timestamp"]),
                            "when": ts_str,
                        },
                    ))

                # Also check user_profile facts when recall asks about personal preferences/projects
                prof_rows = conn.execute("SELECT key, value, updated_at FROM user_profile;").fetchall()
                for prow in prof_rows:
                    combined = f"{prow['key']} {prow['value']}".lower()
                    if not tokens or any(t in combined for t in tokens):
                        ts_str = datetime.fromtimestamp(float(prow["updated_at"])).strftime("%Y-%m-%d %H:%M")
                        matches.append((
                            1.2,
                            {
                                "speaker": "PROFILE_MEMORY",
                                "text": f"{prow['key'].replace('_', ' ')}: {prow['value']}",
                                "time": str(prow["updated_at"]),
                                "when": ts_str,
                            },
                        ))

                # Broad temporal fallback: if no exact keyword hit in a scoped/open recall query, surface recent user turns in window
                if not matches and rows:
                    for row in rows[:max(1, int(limit))]:
                        ts_str = datetime.fromtimestamp(float(row["timestamp"])).strftime("%Y-%m-%d %H:%M")
                        score = 0.6 if str(row["speaker"]).upper() == "USER" else 0.4
                        matches.append((
                            score,
                            {
                                "speaker": row["speaker"],
                                "text": row["message"],
                                "time": str(row["timestamp"]),
                                "when": ts_str,
                            },
                        ))
            except Exception as exc:
                logger.debug("Deep memory archive search error: %s", exc)
            finally:
                conn.close()

        matches.sort(key=lambda item: (item[0], float(item[1]["time"])), reverse=True)
        return [item[1] for item in matches[:max(1, int(limit))]]

    def learn_user_fact_from_utterance(self, utterance: str) -> Optional[str]:
        """Extracts durable personal preferences/projects Ishu shares naturally and persists them in SQLite."""
        txt = (utterance or "").strip()
        if not txt or len(txt) > 220 or txt.endswith("?"):
            return None
        low = txt.lower().strip(".!,")

        patterns = [
            (r"\bmy favorite ([a-z][a-z0-9 _-]{1,24}) is ([^,.!;]{2,60})", lambda m: (f"favorite_{m.group(1).strip().replace(' ', '_')}", m.group(2).strip())),
            (r"\b(?:i am working on|i'm working on|my current project is) ([^,.!;]{3,70})", lambda m: ("current_project", m.group(1).strip())),
            (r"\b(?:i am learning|i'm learning) ([^,.!;]{2,60})", lambda m: ("currently_learning", m.group(1).strip())),
            (r"\bi prefer ([^,.!;]{3,70})", lambda m: ("user_preference", m.group(1).strip())),
            (r"\bremember (?:that )?i ([^,.!;]{4,80})", lambda m: ("remembered_note", m.group(1).strip())),
        ]
        for pat, builder in patterns:
            m = re.search(pat, low)
            if m:
                key, val = builder(m)
                if key and val:
                    self.set_user_property(key[:40], val[:120])
                    return f"{key}={val}"
        return None


episodic_memory = EpisodicMemory()
