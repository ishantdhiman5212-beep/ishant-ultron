"""
Project Ultron OMEGA-OMNISCIENCE v10.0 - Window-Relative UI Spatial Coordinate Cache
Stores verified window-relative `(rel_x, rel_y)` offsets per `(exe_name, label)` in an
in-memory OrderedDict LRU + SQLite WAL store so known controls across fixed chrome apps
(Steam, Chrome tabs/menus, Settings) can be prioritized or resolved in <0.2ms.
"""

from __future__ import annotations

import logging
import sqlite3
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from rapidfuzz import fuzz, process

from core.config import settings

logger = logging.getLogger("Ultron.UISpatialCache")


class SpatialEntry:
    """Compact `__slots__` entry for a cached 9-slice anchored UI coordinate."""

    __slots__ = (
        "exe_name",
        "label",
        "rel_x",
        "rel_y",
        "h_anchor",
        "h_val",
        "v_anchor",
        "v_val",
        "hits",
        "updated_at",
    )

    def __init__(
        self,
        exe_name: str,
        label: str,
        rel_x: float,
        rel_y: float,
        h_anchor: str = "center",
        h_val: Optional[float] = None,
        v_anchor: str = "center",
        v_val: Optional[float] = None,
        hits: int = 1,
        updated_at: float = 0.0,
    ) -> None:
        self.exe_name = exe_name
        self.label = label
        self.rel_x = rel_x
        self.rel_y = rel_y
        self.h_anchor = h_anchor
        self.h_val = rel_x if h_val is None else float(h_val)
        self.v_anchor = v_anchor
        self.v_val = rel_y if v_val is None else float(v_val)
        self.hits = hits
        self.updated_at = updated_at or time.time()


class UISpatialCache:
    """Thread-safe window-relative UI coordinate cache backed by LRU + SQLite WAL."""

    __slots__ = ("db_path", "max_entries", "_lock", "_lru", "_conn", "_initialized")

    _instance: Optional["UISpatialCache"] = None
    _singleton_lock = threading.Lock()

    def __new__(cls, db_path: Optional[Path] = None, max_entries: int = 512) -> "UISpatialCache":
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
        self.db_path = db_path or (settings.DATA_ROOT / "memory" / "ui_spatial_cache.db")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.max_entries = max(32, int(max_entries))
        self._lock = threading.Lock()
        self._lru: OrderedDict[Tuple[str, str], SpatialEntry] = OrderedDict()
        self._conn = self._open_conn()
        self._init_schema()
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
                CREATE TABLE IF NOT EXISTS ui_spatial_cache (
                    exe_name TEXT NOT NULL,
                    label TEXT NOT NULL,
                    rel_x REAL NOT NULL,
                    rel_y REAL NOT NULL,
                    h_anchor TEXT DEFAULT 'center',
                    h_val REAL DEFAULT 0.5,
                    v_anchor TEXT DEFAULT 'center',
                    v_val REAL DEFAULT 0.5,
                    hits INTEGER DEFAULT 1,
                    updated_at REAL NOT NULL,
                    PRIMARY KEY (exe_name, label)
                );
                """
            )
            # Migrate legacy DB schemas cleanly if needed
            cols = {r["name"] for r in self._conn.execute("PRAGMA table_info(ui_spatial_cache);").fetchall()}
            for col_name, col_def in (
                ("h_anchor", "TEXT DEFAULT 'center'"),
                ("h_val", "REAL DEFAULT 0.5"),
                ("v_anchor", "TEXT DEFAULT 'center'"),
                ("v_val", "REAL DEFAULT 0.5"),
            ):
                if col_name not in cols:
                    self._conn.execute(f"ALTER TABLE ui_spatial_cache ADD COLUMN {col_name} {col_def};")
            self._conn.commit()

    def _warm_load(self) -> None:
        with self._lock:
            rows = self._conn.execute(
                "SELECT exe_name, label, rel_x, rel_y, h_anchor, h_val, v_anchor, v_val, hits, updated_at "
                "FROM ui_spatial_cache ORDER BY updated_at DESC LIMIT ?;",
                (self.max_entries,),
            ).fetchall()
            for r in reversed(rows):
                key = (str(r["exe_name"]), str(r["label"]))
                rel_x = float(r["rel_x"])
                rel_y = float(r["rel_y"])
                h_anchor = str(r["h_anchor"] or "center")
                v_anchor = str(r["v_anchor"] or "center")
                h_val = float(r["h_val"]) if r["h_val"] is not None else rel_x
                v_val = float(r["v_val"]) if r["v_val"] is not None else rel_y
                self._lru[key] = SpatialEntry(
                    exe_name=key[0],
                    label=key[1],
                    rel_x=rel_x,
                    rel_y=rel_y,
                    h_anchor=h_anchor,
                    h_val=h_val,
                    v_anchor=v_anchor,
                    v_val=v_val,
                    hits=int(r["hits"] or 1),
                    updated_at=float(r["updated_at"] or 0.0),
                )

    @staticmethod
    def _normalize_rect(window_rect: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
        """Normalizes `(left, top, right, bottom)` into `(left, top, win_w, win_h)`."""
        l, t, r, b = [int(v) for v in window_rect]
        w = max(1, r - l)
        h = max(1, b - t)
        return l, t, w, h

    @staticmethod
    def _compute_9slice_anchor(
        abs_x: int,
        abs_y: int,
        left: int,
        top: int,
        win_w: int,
        win_h: int,
    ) -> Tuple[str, float, str, float, float, float]:
        """
        Classifies control into 9-slice anchors:
        - Horizontal: <33% -> left_px, >66% -> right_px, else center_ratio
        - Vertical:   <25% -> top_px,  >75% -> bottom_px, else center_ratio
        """
        dx = float(abs_x - left)
        dy = float(abs_y - top)
        rx = max(0.0, min(1.0, dx / float(max(1, win_w))))
        ry = max(0.0, min(1.0, dy / float(max(1, win_h))))

        if rx < 0.33:
            h_anchor, h_val = "left", max(0.0, dx)
        elif rx > 0.66:
            h_anchor, h_val = "right", max(0.0, float(win_w) - dx)
        else:
            h_anchor, h_val = "center", rx

        if ry < 0.25:
            v_anchor, v_val = "top", max(0.0, dy)
        elif ry > 0.75:
            v_anchor, v_val = "bottom", max(0.0, float(win_h) - dy)
        else:
            v_anchor, v_val = "center", ry

        return h_anchor, h_val, v_anchor, v_val, round(rx, 5), round(ry, 5)

    @staticmethod
    def _project_9slice_anchor(
        entry: SpatialEntry,
        left: int,
        top: int,
        win_w: int,
        win_h: int,
    ) -> Tuple[int, int]:
        if entry.h_anchor == "left":
            x = left + entry.h_val
        elif entry.h_anchor == "right":
            x = (left + win_w) - entry.h_val
        else:
            x = left + entry.h_val * float(win_w)

        if entry.v_anchor == "top":
            y = top + entry.v_val
        elif entry.v_anchor == "bottom":
            y = (top + win_h) - entry.v_val
        else:
            y = top + entry.v_val * float(win_h)

        cx = int(max(left, min(left + win_w, round(x))))
        cy = int(max(top, min(top + win_h, round(y))))
        return cx, cy

    def record(
        self,
        exe_name: str,
        label: str,
        abs_x: int,
        abs_y: int,
        window_rect: Tuple[int, int, int, int],
    ) -> Optional[Tuple[float, float]]:
        """Records 9-slice anchored UI coordinates for responsive resize resilience."""
        exe_k = (exe_name or "desktop").strip().lower()
        lbl_k = " ".join((label or "").strip().lower().split())
        if not lbl_k:
            return None
        left, top, win_w, win_h = self._normalize_rect(window_rect)
        h_anchor, h_val, v_anchor, v_val, rel_x, rel_y = self._compute_9slice_anchor(
            abs_x, abs_y, left, top, win_w, win_h
        )
        key = (exe_k, lbl_k)
        now = time.time()

        with self._lock:
            prev = self._lru.get(key)
            hits = (prev.hits + 1) if prev else 1
            self._lru[key] = SpatialEntry(
                exe_k,
                lbl_k,
                rel_x,
                rel_y,
                h_anchor=h_anchor,
                h_val=h_val,
                v_anchor=v_anchor,
                v_val=v_val,
                hits=hits,
                updated_at=now,
            )
            self._lru.move_to_end(key, last=True)
            while len(self._lru) > self.max_entries:
                self._lru.popitem(last=False)
            try:
                self._conn.execute(
                    """
                    INSERT INTO ui_spatial_cache(
                        exe_name, label, rel_x, rel_y, h_anchor, h_val, v_anchor, v_val, hits, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(exe_name, label) DO UPDATE SET
                        rel_x=excluded.rel_x,
                        rel_y=excluded.rel_y,
                        h_anchor=excluded.h_anchor,
                        h_val=excluded.h_val,
                        v_anchor=excluded.v_anchor,
                        v_val=excluded.v_val,
                        hits=ui_spatial_cache.hits + 1,
                        updated_at=excluded.updated_at;
                    """,
                    (exe_k, lbl_k, rel_x, rel_y, h_anchor, h_val, v_anchor, v_val, hits, now),
                )
                self._conn.commit()
            except Exception as exc:
                logger.debug("UISpatialCache WAL persist skipped: %s", exc)
        return (rel_x, rel_y)

    def invalidate(self, exe_name: str, label: str) -> bool:
        """Removes a stale cached coordinate from RAM LRU and SQLite WAL."""
        exe_k = (exe_name or "desktop").strip().lower()
        lbl_k = " ".join((label or "").strip().lower().split())
        if not lbl_k:
            return False
        with self._lock:
            removed = self._lru.pop((exe_k, lbl_k), None) is not None
            try:
                self._conn.execute(
                    "DELETE FROM ui_spatial_cache WHERE exe_name = ? AND label = ?;",
                    (exe_k, lbl_k),
                )
                self._conn.commit()
            except Exception:
                pass
            return removed

    def resolve(
        self,
        exe_name: str,
        label: str,
        window_rect: Tuple[int, int, int, int],
        min_score: float = 82.0,
        verify_uia: bool = False,
    ) -> Optional[Tuple[int, int, str]]:
        """
        Resolves cached `(abs_x, abs_y, matched_label)` via 9-slice anchor projection.
        When `verify_uia=True`, performs sub-ms `win_uia.element_from_point(x, y)` check
        and invalidates stale/disabled entries immediately.
        """
        exe_k = (exe_name or "desktop").strip().lower()
        lbl_k = " ".join((label or "").strip().lower().split())
        if not lbl_k:
            return None
        left, top, win_w, win_h = self._normalize_rect(window_rect)

        chosen_entry: Optional[SpatialEntry] = None
        with self._lock:
            exact = self._lru.get((exe_k, lbl_k))
            if exact is not None:
                self._lru.move_to_end((exe_k, lbl_k), last=True)
                chosen_entry = exact
            else:
                exe_labels: List[str] = [k[1] for k in self._lru.keys() if k[0] == exe_k]
                if not exe_labels:
                    return None
                match = process.extractOne(lbl_k, exe_labels, scorer=fuzz.WRatio, score_cutoff=min_score)
                if match:
                    chosen_entry = self._lru[(exe_k, match[0])]

        if chosen_entry is None:
            return None

        cx, cy = self._project_9slice_anchor(chosen_entry, left, top, win_w, win_h)
        if verify_uia:
            try:
                from automation.win_uia import win_uia

                el_info = win_uia.element_from_point(cx, cy)
                if el_info is not None:
                    if not el_info.get("enabled", True):
                        self.invalidate(exe_k, chosen_entry.label)
                        return None
                    el_name = (el_info.get("name") or "").strip().lower()
                    if el_name and fuzz.WRatio(chosen_entry.label, el_name) < 55.0:
                        self.invalidate(exe_k, chosen_entry.label)
                        return None
            except Exception:
                pass
        return (cx, cy, chosen_entry.label)

    def clear(self) -> None:
        with self._lock:
            self._lru.clear()
            try:
                self._conn.execute("DELETE FROM ui_spatial_cache;")
                self._conn.commit()
            except Exception:
                pass

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except Exception:
                pass


ui_spatial_cache = UISpatialCache()
