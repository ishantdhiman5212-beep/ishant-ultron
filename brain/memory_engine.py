"""
Project Ultron OMEGA-SPEC v5.0 - SQLite WAL + FTS5 BM25 Episodic Memory Engine
Stores and retrieves custom app aliases, browser tab history, user habits, and
episodic interactions in <5ms using SQLite WAL + FTS5 BM25 ranking.
"""

from __future__ import annotations

import logging
import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from core.config import settings

logger = logging.getLogger("Ultron.MemoryEngine")


class MemoryEngine:
    """SQLite WAL + FTS5 BM25 memory store for aliases, tabs, habits, and episodes."""

    _instance: Optional["MemoryEngine"] = None
    _lock = threading.Lock()

    def __new__(cls, db_path: Optional[Path] = None) -> "MemoryEngine":
        if db_path is not None:
            inst = super().__new__(cls)
            inst._initialized = False
            return inst
        with cls._lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._initialized = False
            return cls._instance

    def __init__(self, db_path: Optional[Path] = None) -> None:
        if getattr(self, "_initialized", False):
            return
        self.db_path = db_path or (settings.DATA_ROOT / "memory" / "ultron_omega_memory.db")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._db_lock = threading.Lock()
        self._conn = self._connect()
        self._init_schema()
        self._initialized = True

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=5.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA temp_store=MEMORY;")
        return conn

    def _init_schema(self) -> None:
        with self._db_lock:
            cur = self._conn.cursor()
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS app_aliases (
                    alias TEXT PRIMARY KEY,
                    target_exe TEXT NOT NULL,
                    updated_at REAL NOT NULL
                );
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS tab_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    url TEXT NOT NULL,
                    visited_at REAL NOT NULL
                );
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS user_habits (
                    habit_key TEXT PRIMARY KEY,
                    habit_value TEXT NOT NULL,
                    frequency INTEGER DEFAULT 1,
                    updated_at REAL NOT NULL
                );
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS episodes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    persona TEXT NOT NULL,
                    user_text TEXT NOT NULL,
                    assistant_text TEXT NOT NULL,
                    tags TEXT DEFAULT '',
                    created_at REAL NOT NULL
                );
                """
            )
            cur.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS episodes_fts USING fts5(
                    user_text,
                    assistant_text,
                    tags,
                    content='episodes',
                    content_rowid='id'
                );
                """
            )
            self._conn.commit()

    def set_app_alias(self, alias: str, target_exe: str) -> None:
        with self._db_lock:
            self._conn.execute(
                "INSERT INTO app_aliases(alias, target_exe, updated_at) VALUES (?, ?, ?) "
                "ON CONFLICT(alias) DO UPDATE SET target_exe=excluded.target_exe, updated_at=excluded.updated_at;",
                (alias.strip().lower(), target_exe.strip(), time.time()),
            )
            self._conn.commit()

    def get_app_alias(self, alias: str) -> Optional[str]:
        with self._db_lock:
            row = self._conn.execute(
                "SELECT target_exe FROM app_aliases WHERE alias = ?",
                (alias.strip().lower(),),
            ).fetchone()
            return str(row["target_exe"]) if row else None

    def record_tab_visit(self, title: str, url: str) -> None:
        with self._db_lock:
            self._conn.execute(
                "INSERT INTO tab_history(title, url, visited_at) VALUES (?, ?, ?)",
                (title[:240], url[:1024], time.time()),
            )
            self._conn.execute(
                "DELETE FROM tab_history WHERE id NOT IN (SELECT id FROM tab_history ORDER BY visited_at DESC LIMIT 2000);"
            )
            self._conn.commit()

    def get_recent_tabs(self, limit: int = 10) -> List[Dict[str, Any]]:
        with self._db_lock:
            rows = self._conn.execute(
                "SELECT title, url, visited_at FROM tab_history ORDER BY visited_at DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
            return [dict(r) for r in rows]

    def record_habit(self, habit_key: str, habit_value: str) -> None:
        with self._db_lock:
            self._conn.execute(
                "INSERT INTO user_habits(habit_key, habit_value, frequency, updated_at) VALUES (?, ?, 1, ?) "
                "ON CONFLICT(habit_key) DO UPDATE SET "
                "habit_value=excluded.habit_value, frequency=user_habits.frequency + 1, updated_at=excluded.updated_at;",
                (habit_key.strip().lower(), habit_value, time.time()),
            )
            self._conn.commit()

    def record_episode(self, persona_name: str, user_text: str, assistant_text: str, tags: str = "") -> int:
        with self._db_lock:
            cur = self._conn.cursor()
            cur.execute(
                "INSERT INTO episodes(persona, user_text, assistant_text, tags, created_at) VALUES (?, ?, ?, ?, ?)",
                (persona_name, user_text, assistant_text, tags, time.time()),
            )
            row_id = int(cur.lastrowid)
            cur.execute(
                "INSERT INTO episodes_fts(rowid, user_text, assistant_text, tags) VALUES (?, ?, ?, ?)",
                (row_id, user_text, assistant_text, tags),
            )
            self._conn.commit()
        # Index outside SQLite lock to prevent nested cross-singleton lock contention
        try:
            from brain.aether_memory_graph import aether_memory_graph

            aether_memory_graph.index_document(f"{user_text} | {assistant_text[:160]}", source="episode")
        except Exception:
            pass
        return row_id

    _BM25_STOPWORDS = frozenset(
        {"a", "an", "and", "are", "as", "at", "be", "by", "did", "do", "for", "from", "how", "i", "in", "is", "it", "me", "my", "of", "on", "or", "that", "the", "this", "to", "was", "what", "when", "where", "who", "why", "with", "you"}
    )

    def search_episodes_bm25(self, query: str, limit: int = 5) -> List[Dict[str, Any]]:
        """Retrieves matching episodic memories ranked by SQLite FTS5 BM25 with stop-word filtering."""
        raw_tokens = re.findall(r"[a-zA-Z0-9_]+", query or "")
        if not raw_tokens:
            return []
        meaningful = [t for t in raw_tokens if len(t) >= 2 and t.lower() not in self._BM25_STOPWORDS]
        tokens = meaningful if meaningful else raw_tokens
        fts_query = " OR ".join(tokens[:8])
        with self._db_lock:
            try:
                rows = self._conn.execute(
                    """
                    SELECT e.id, e.persona, e.user_text, e.assistant_text, e.tags, e.created_at,
                           bm25(episodes_fts) AS rank
                    FROM episodes_fts
                    JOIN episodes e ON e.id = episodes_fts.rowid
                    WHERE episodes_fts MATCH ?
                    ORDER BY rank
                    LIMIT ?
                    """,
                    (fts_query, int(limit)),
                ).fetchall()
                return [dict(r) for r in rows]
            except Exception:
                return []

    def close(self) -> None:
        with self._db_lock:
            if getattr(self, "_conn", None) is not None:
                try:
                    self._conn.close()
                except Exception:
                    pass
                self._conn = None  # type: ignore[assignment]


memory_engine = MemoryEngine()
