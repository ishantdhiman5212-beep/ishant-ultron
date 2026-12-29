"""
Project Ultron v4.0 - Cryptographic Audit Ledger
Tamper-evident SQLite security ledger using SHA-256 hash-chaining to log all actions.
"""

import time
import json
import sqlite3
import hashlib
import logging
import threading
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

from config.settings import settings

logger = logging.getLogger("Ultron.AuditLedger")

GENESIS_HASH = "0000000000000000000000000000000000000000000000000000000000000000"


class AuditLedger:
    """Tamper-evident SQLite audit ledger with sequential SHA-256 hash verification."""

    _instance: Optional["AuditLedger"] = None
    _lock = threading.Lock()

    def __new__(cls) -> "AuditLedger":
        with cls._lock:
            if cls._instance is None:
                cls._instance = super(AuditLedger, cls).__new__(cls)
                cls._instance._initialized = False
            return cls._instance

    def __init__(self) -> None:
        if getattr(self, "_initialized", False):
            return

        self.db_path = settings.DATA_ROOT / "security" / "ultron_audit.db"
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._db_lock = threading.Lock()
        self._init_db()
        self._initialized = True
        logger.info("Audit Ledger initialized at: %s", self.db_path)

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        """Initializes SQLite schema and WAL mode."""
        with self._db_lock:
            conn = self._get_connection()
            try:
                cursor = conn.cursor()
                cursor.execute("PRAGMA journal_mode=WAL;")
                cursor.execute("PRAGMA synchronous=NORMAL;")
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS audit_chain (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        timestamp REAL NOT NULL,
                        event_type TEXT NOT NULL,
                        action_name TEXT NOT NULL,
                        risk_tier INTEGER NOT NULL,
                        payload_json TEXT NOT NULL,
                        status TEXT NOT NULL,
                        prev_hash TEXT NOT NULL,
                        entry_hash TEXT NOT NULL
                    );
                """)
                cursor.execute("CREATE INDEX IF NOT EXISTS idx_audit_time ON audit_chain(timestamp);")
                cursor.execute("CREATE INDEX IF NOT EXISTS idx_audit_tier ON audit_chain(risk_tier);")
                conn.commit()
            finally:
                conn.close()

    def _get_latest_hash(self, cursor: sqlite3.Cursor) -> str:
        """Retrieves the entry_hash of the most recent log record."""
        cursor.execute("SELECT entry_hash FROM audit_chain ORDER BY id DESC LIMIT 1;")
        row = cursor.fetchone()
        if row and row["entry_hash"]:
            return str(row["entry_hash"])
        return GENESIS_HASH

    @staticmethod
    def compute_hash(
        prev_hash: str,
        timestamp: float,
        event_type: str,
        action_name: str,
        risk_tier: int,
        payload_json: str,
        status: str
    ) -> str:
        """Computes SHA-256 digest over sequential entry fields."""
        data_str = f"{prev_hash}|{timestamp:.6f}|{event_type}|{action_name}|{risk_tier}|{payload_json}|{status}"
        return hashlib.sha256(data_str.encode("utf-8")).hexdigest()

    def record_entry(
        self,
        event_type: str,
        action_name: str,
        risk_tier: int,
        payload: Dict[str, Any],
        status: str = "SUCCESS",
        timestamp: Optional[float] = None
    ) -> str:
        """
        Appends a new cryptographically chained audit entry to the database.
        Returns the computed entry_hash.
        """
        import time
        ts = timestamp if timestamp is not None else time.time()
        safe_payload: Any = payload
        try:
            from security.privacy_redactor import privacy_redactor

            safe_payload = privacy_redactor.redact_payload(payload)
        except Exception:
            safe_payload = payload
        payload_str = json.dumps(safe_payload, sort_keys=True, default=str)

        with self._db_lock:
            conn = self._get_connection()
            try:
                cursor = conn.cursor()
                prev_hash = self._get_latest_hash(cursor)
                entry_hash = self.compute_hash(
                    prev_hash=prev_hash,
                    timestamp=ts,
                    event_type=event_type,
                    action_name=action_name,
                    risk_tier=risk_tier,
                    payload_json=payload_str,
                    status=status
                )
                cursor.execute("""
                    INSERT INTO audit_chain (
                        timestamp, event_type, action_name, risk_tier, payload_json, status, prev_hash, entry_hash
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                """, (ts, event_type, action_name, risk_tier, payload_str, status, prev_hash, entry_hash))
                conn.commit()
                return entry_hash
            except Exception as exc:
                logger.error("Failed to write to cryptographic audit ledger: %s", exc)
                return ""
            finally:
                conn.close()

    def verify_chain_integrity(self) -> Tuple[bool, int, Optional[str]]:
        """
        Verifies cryptographic integrity of the entire audit chain.
        Returns (is_valid, record_count, error_message).
        """
        with self._db_lock:
            conn = self._get_connection()
            try:
                cursor = conn.cursor()
                cursor.execute("""
                    SELECT id, timestamp, event_type, action_name, risk_tier, payload_json, status, prev_hash, entry_hash
                    FROM audit_chain ORDER BY id ASC;
                """)
                rows = cursor.fetchall()

                expected_prev = GENESIS_HASH
                count = 0
                for row in rows:
                    count += 1
                    # 1. Check prev_hash linkage
                    if row["prev_hash"] != expected_prev:
                        err = f"Broken hash chain at record #{row['id']}: expected prev {expected_prev}, got {row['prev_hash']}"
                        logger.error(err)
                        return False, count, err

                    # 2. Recompute hash
                    recomputed = self.compute_hash(
                        prev_hash=row["prev_hash"],
                        timestamp=float(row["timestamp"]),
                        event_type=row["event_type"],
                        action_name=row["action_name"],
                        risk_tier=int(row["risk_tier"]),
                        payload_json=row["payload_json"],
                        status=row["status"]
                    )
                    if recomputed != row["entry_hash"]:
                        err = f"Tampered record #{row['id']}: recomputed {recomputed} != stored {row['entry_hash']}"
                        logger.error(err)
                        return False, count, err

                    expected_prev = row["entry_hash"]

                logger.info("Audit chain verified. %d records checked. Cryptographic integrity intact.", count)
                return True, count, None
            finally:
                conn.close()

    def get_recent_entries(self, limit: int = 20) -> List[Dict[str, Any]]:
        """Retrieves most recent audit entries."""
        with self._db_lock:
            conn = self._get_connection()
            try:
                cursor = conn.cursor()
                cursor.execute("""
                    SELECT id, timestamp, event_type, action_name, risk_tier, payload_json, status, entry_hash
                    FROM audit_chain ORDER BY id DESC LIMIT ?;
                """, (limit,))
                results = []
                for row in cursor.fetchall():
                    results.append({
                        "id": row["id"],
                        "timestamp": row["timestamp"],
                        "event_type": row["event_type"],
                        "action_name": row["action_name"],
                        "risk_tier": row["risk_tier"],
                        "payload": json.loads(row["payload_json"]),
                        "status": row["status"],
                        "entry_hash": row["entry_hash"]
                    })
                return results
            finally:
                conn.close()


audit_ledger = AuditLedger()
