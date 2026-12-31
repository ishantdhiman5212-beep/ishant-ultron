"""
Project Ultron v4.0 - Storage Janitor
Enforces strict 5.0 GB SSD storage quota with LRU auto-purging, SQLite incremental
vacuuming, and emergency cache clearing to maintain low-disk and low-RAM footprint.
"""

import os
import time
import shutil
import sqlite3
import logging
import threading
from pathlib import Path
from typing import Dict, Any, List, Optional

from config.settings import settings
from core.hardware_governor import hardware_governor

logger = logging.getLogger("Ultron.StorageJanitor")


class StorageJanitor:
    """Manages disk-backed rolling buffers and prevents disk overflow on SSD."""

    _instance: Optional["StorageJanitor"] = None
    _lock = threading.Lock()

    def __new__(cls) -> "StorageJanitor":
        with cls._lock:
            if cls._instance is None:
                cls._instance = super(StorageJanitor, cls).__new__(cls)
                cls._instance._initialized = False
            return cls._instance

    def __init__(self) -> None:
        if getattr(self, "_initialized", False):
            return

        self.data_root = settings.DATA_ROOT
        self.frames_dir = self.data_root / "runtime_cache" / "frames"
        self.sandbox_dir = self.data_root / "runtime_cache" / "sandbox"
        self.tts_cache_dir = self.data_root / "runtime_cache" / "tts_cache"
        self.memory_dir = self.data_root / "memory"
        self.security_dir = self.data_root / "security"

        # Ensure all directory structures exist
        for d in [self.frames_dir, self.sandbox_dir, self.tts_cache_dir, self.memory_dir, self.security_dir]:
            d.mkdir(parents=True, exist_ok=True)

        self._stop_event = threading.Event()
        self._janitor_thread: Optional[threading.Thread] = None
        self._cycle_count: int = 0
        self._initialized = True
        logger.info("Storage Janitor initialized with data root at: %s", self.data_root)

    def get_dir_size_bytes(self, path: Path) -> int:
        """Calculates total size of all files inside a directory tree in bytes."""
        total = 0
        if not path.exists():
            return 0
        for entry in path.rglob("*"):
            if entry.is_file():
                try:
                    total += entry.stat().st_size
                except (OSError, FileNotFoundError):
                    pass
        return total

    def get_storage_telemetry(self) -> Dict[str, Any]:
        """Returns comprehensive storage usage breakdown across all 4 capped buckets."""
        frames_bytes = self.get_dir_size_bytes(self.frames_dir)
        sandbox_bytes = self.get_dir_size_bytes(self.sandbox_dir)
        tts_bytes = self.get_dir_size_bytes(self.tts_cache_dir)
        memory_bytes = self.get_dir_size_bytes(self.memory_dir)
        security_bytes = self.get_dir_size_bytes(self.security_dir)
        total_bytes = frames_bytes + sandbox_bytes + tts_bytes + memory_bytes + security_bytes

        total_gb = total_bytes / (1024 ** 3)
        return {
            "total_bytes": total_bytes,
            "total_gb": round(total_gb, 3),
            "total_mb": round(total_bytes / (1024 ** 2), 2),
            "cap_gb": settings.STORAGE_CAP_GB,
            "frames_mb": round(frames_bytes / (1024 ** 2), 2),
            "sandbox_mb": round(sandbox_bytes / (1024 ** 2), 2),
            "tts_cache_mb": round(tts_bytes / (1024 ** 2), 2),
            "memory_mb": round(memory_bytes / (1024 ** 2), 2),
            "security_mb": round(security_bytes / (1024 ** 2), 2),
            "is_near_capacity": total_gb >= settings.STORAGE_HIGH_WATERMARK_GB
        }

    def get_cache_footprint_gb(self) -> float:
        """Returns total disk cache footprint in gigabytes."""
        return float(self.get_storage_telemetry().get("total_gb", 0.0))

    def purge_oldest_files(self, directory: Path, target_freed_bytes: int) -> int:
        """Deletes oldest files by modification time (st_mtime) to reclaim target bytes."""
        freed = 0
        if not directory.exists():
            return 0

        # Collect files sorted by mtime (oldest first)
        files: List[Path] = [p for p in directory.glob("*") if p.is_file()]
        files.sort(key=lambda p: p.stat().st_mtime if p.exists() else 0)

        for file_path in files:
            if freed >= target_freed_bytes:
                break
            try:
                size = file_path.stat().st_size
                file_path.unlink()
                freed += size
            except Exception as exc:
                logger.debug("Could not delete %s: %s", file_path, exc)
        return freed

    def cap_file_count(self, directory: Path, max_files: int) -> int:
        """LRU-prunes oldest files when total file count exceeds `max_files`."""
        if not directory.exists() or max_files < 1:
            return 0
        files: List[Path] = [p for p in directory.glob("*") if p.is_file()]
        if len(files) <= max_files:
            return 0
        files.sort(key=lambda p: p.stat().st_mtime if p.exists() else 0)
        excess = len(files) - max_files
        removed = 0
        for file_path in files[:excess]:
            try:
                file_path.unlink()
                removed += 1
            except Exception:
                pass
        return removed

    def checkpoint_wal_passive(self) -> int:
        """Runs fast non-blocking `PRAGMA wal_checkpoint(PASSIVE)` across data SQLite DBs."""
        checked = 0
        for db_file in self.data_root.rglob("*.db"):
            try:
                conn = sqlite3.connect(str(db_file), timeout=1.0)
                conn.execute("PRAGMA wal_checkpoint(PASSIVE);")
                conn.close()
                checked += 1
            except Exception:
                pass
        return checked

    def vacuum_sqlite_dbs(self) -> None:
        """Executes WAL checkpoint and incremental vacuum on all SQLite databases in data/."""
        for db_file in self.data_root.rglob("*.db"):
            try:
                conn = sqlite3.connect(str(db_file), timeout=2.0)
                cursor = conn.cursor()
                cursor.execute("PRAGMA wal_checkpoint(TRUNCATE);")
                cursor.execute("PRAGMA incremental_vacuum;")
                conn.commit()
                conn.close()
                logger.debug("Successfully vacuumed SQLite database: %s", db_file.name)
            except Exception as exc:
                logger.debug("Database vacuum skipped for %s: %s", db_file.name, exc)

    def enforce_quotas(self) -> Dict[str, Any]:
        """
        Checks total storage and individual bucket quotas.
        If usage >= 4.5 GB, purges LRU files down to 3.2 GB low watermark.
        """
        telemetry = self.get_storage_telemetry()
        total_gb = telemetry["total_gb"]
        bytes_freed = 0

        # Check high-watermark trigger
        if total_gb >= settings.STORAGE_HIGH_WATERMARK_GB:
            logger.warning(
                "High storage watermark reached (%.2f GB >= %.2f GB). Initiating auto-purge.",
                total_gb,
                settings.STORAGE_HIGH_WATERMARK_GB
            )
            target_bytes_to_free = int((total_gb - settings.STORAGE_LOW_WATERMARK_GB) * (1024 ** 3))

            # 1. Purge from frames directory first (most ephemeral)
            freed_frames = self.purge_oldest_files(self.frames_dir, target_bytes_to_free)
            bytes_freed += freed_frames

            # 2. If needed, purge ephemeral sandbox artifacts
            if bytes_freed < target_bytes_to_free:
                remaining = target_bytes_to_free - bytes_freed
                freed_sandbox = self.purge_oldest_files(self.sandbox_dir, remaining)
                bytes_freed += freed_sandbox

            # 3. Compact SQLite databases
            self.vacuum_sqlite_dbs()

            logger.info("Auto-purge complete. Reclaimed %.2f MB on SSD.", bytes_freed / (1024 ** 2))

        # Check bucket-specific thresholds
        frames_mb = telemetry["frames_mb"]
        if frames_mb > settings.BUCKET_FRAMES_MAX_MB * 0.9:
            excess = int((frames_mb - (settings.BUCKET_FRAMES_MAX_MB * 0.6)) * (1024 ** 2))
            bytes_freed += self.purge_oldest_files(self.frames_dir, excess)

        sandbox_mb = telemetry["sandbox_mb"]
        if sandbox_mb > settings.BUCKET_SANDBOX_MAX_MB * 0.9:
            excess = int((sandbox_mb - (settings.BUCKET_SANDBOX_MAX_MB * 0.6)) * (1024 ** 2))
            bytes_freed += self.purge_oldest_files(self.sandbox_dir, excess)

        tts_mb = telemetry.get("tts_cache_mb", 0.0)
        if tts_mb > 128.0:
            excess = int((tts_mb - 96.0) * (1024 ** 2))
            bytes_freed += self.purge_oldest_files(self.tts_cache_dir, excess)

        self.cap_file_count(self.frames_dir, max_files=240)
        self.cap_file_count(self.tts_cache_dir, max_files=400)
        self._cycle_count += 1
        if (self._cycle_count % 10) == 0:
            self.checkpoint_wal_passive()

        return self.get_storage_telemetry()

    def purge_cache_and_optimize(self) -> Dict[str, Any]:
        """
        Operator directive: 'Ultron, purge cache and optimize memory'.
        Immediately cleans frames & sandbox caches, vacuums DBs, trims working set RAM,
        unloads idle Ollama models, and returns exact savings.
        """
        ram_before = hardware_governor.get_process_ram_mb()
        storage_before = self.get_storage_telemetry()["total_mb"]

        # 1. Clear frames directory
        for item in self.frames_dir.glob("*"):
            try:
                if item.is_file():
                    item.unlink()
                elif item.is_dir():
                    shutil.rmtree(item)
            except Exception:
                pass

        # 2. Clear sandbox directory
        for item in self.sandbox_dir.glob("*"):
            try:
                if item.is_file():
                    item.unlink()
                elif item.is_dir():
                    shutil.rmtree(item)
            except Exception:
                pass

        # 3. Vacuum databases
        self.vacuum_sqlite_dbs()

        # 4. Unload Ollama models from VRAM/RAM
        hardware_governor.unload_idle_ollama_models()

        # 5. Trim Win32 memory working-set
        hardware_governor.trim_working_set_ram()

        ram_after = hardware_governor.get_process_ram_mb()
        storage_after = self.get_storage_telemetry()["total_mb"]

        ram_freed = max(0.0, ram_before - ram_after)
        storage_freed = max(0.0, storage_before - storage_after)

        logger.info(
            "Cache purged & optimized: Reclaimed %.1f MB SSD storage, %.1f MB process RAM.",
            storage_freed,
            ram_freed
        )
        return {
            "ram_freed_mb": round(ram_freed, 1),
            "storage_freed_mb": round(storage_freed, 1),
            "current_ram_mb": round(ram_after, 1),
            "current_storage_mb": round(storage_after, 1)
        }

    def start_background_janitor(self) -> None:
        """Starts background storage monitoring thread checking quotas every 30 seconds."""
        if self._janitor_thread and self._janitor_thread.is_alive():
            return
        self._stop_event.clear()
        self._janitor_thread = threading.Thread(
            target=self._janitor_loop,
            name="StorageJanitorDaemon",
            daemon=True
        )
        self._janitor_thread.start()
        logger.info("Storage Janitor Daemon started.")

    def stop_background_janitor(self) -> None:
        """Stops the storage janitor daemon."""
        self._stop_event.set()
        if self._janitor_thread:
            self._janitor_thread.join(timeout=2.0)
        logger.info("Storage Janitor Daemon stopped.")

    def _janitor_loop(self) -> None:
        """Periodic quota enforcement loop."""
        while not self._stop_event.is_set():
            try:
                self.enforce_quotas()
            except Exception as exc:
                logger.error("Error in storage janitor cycle: %s", exc)
            self._stop_event.wait(30.0)


storage_janitor = StorageJanitor()
