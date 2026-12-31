"""
Project Ultron v39.0 - Core Hygiene, Resource Safety & Local Intelligence Verification Suite:
Tests RotatingFileHandler bounded logs, StorageJanitor tts_cache & file-count caps + passive WAL
checkpointing, non-deprecated mss.MSS() GDI cleanup, MemoryEngine stop-word BM25 & non-nested locks,
ReflexRouter 0-API battery/VRAM/alert queries, and expanded ProactiveSentinel error patterns.
"""

from __future__ import annotations

import logging
import os
import sys
import warnings
from logging.handlers import RotatingFileHandler
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_OPENGL", "software")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.state_store import state_store


def test_rotating_log_handlers_configured_in_entrypoints() -> None:
    import desktop_app
    import main

    main_rot = [h for h in main._main_log_handlers if isinstance(h, RotatingFileHandler)]
    desk_rot = [h for h in desktop_app._log_handlers if isinstance(h, RotatingFileHandler)]
    assert len(main_rot) == 1 and main_rot[0].maxBytes == 2 * 1024 * 1024 and main_rot[0].backupCount == 2
    assert len(desk_rot) == 1 and desk_rot[0].maxBytes == 2 * 1024 * 1024 and desk_rot[0].backupCount == 2


def test_storage_janitor_caps_frames_tts_cache_and_runs_passive_wal(tmp_path) -> None:
    from core.storage_janitor import StorageJanitor

    j = StorageJanitor()
    old_root, old_frames, old_tts, old_cycle = j.data_root, j.frames_dir, j.tts_cache_dir, j._cycle_count
    try:
        j.data_root = tmp_path
        j.frames_dir = tmp_path / "runtime_cache" / "frames"
        j.tts_cache_dir = tmp_path / "runtime_cache" / "tts_cache"
        j.frames_dir.mkdir(parents=True, exist_ok=True)
        j.tts_cache_dir.mkdir(parents=True, exist_ok=True)

        # Create 6 stale files; verify cap_file_count keeps newest N
        for i in range(6):
            p = j.frames_dir / f"f_{i}.webp"
            p.write_bytes(b"123456")
            os.utime(p, (1000 + i, 1000 + i))
        removed = j.cap_file_count(j.frames_dir, max_files=2)
        assert removed == 4
        remaining = sorted(x.name for x in j.frames_dir.iterdir())
        assert remaining == ["f_4.webp", "f_5.webp"]

        telem = j.get_storage_telemetry()
        assert "tts_cache_mb" in telem

        # Cycle 9 -> 10 triggers checkpoint_wal_passive
        j._cycle_count = 9
        with patch.object(j, "checkpoint_wal_passive", return_value=1) as m_ckpt:
            j.enforce_quotas()
            m_ckpt.assert_called_once()
    finally:
        j.data_root = old_root
        j.frames_dir = old_frames
        j.tts_cache_dir = old_tts
        j._cycle_count = old_cycle


def test_live_screen_observer_uses_mss_MSS_without_deprecation_warnings() -> None:
    from automation.live_screen_observer import LiveScreenObserver

    obs = LiveScreenObserver()
    obs._enabled = True
    obs._stop_event.set()  # Exits immediately after MSS context setup & cleanup

    closed_flag = {"closed": False}

    class FakeMSS:
        monitors = [{"left": 0, "top": 0, "width": 1920, "height": 1080}]

        def close(self) -> None:
            closed_flag["closed"] = True

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        with patch("mss.MSS", return_value=FakeMSS()):
            obs._observer_loop()
    assert closed_flag["closed"] is True
    assert not any("mss.mss is deprecated" in str(w.message) for w in caught)


def test_memory_engine_stopword_filtering_and_reflex_system_health(tmp_path) -> None:
    from brain.memory_engine import MemoryEngine
    from brain.reflex_router import reflex_router

    db = tmp_path / "mem_v39.db"
    mem = MemoryEngine(db_path=db)
    try:
        mem.record_episode("ultron", "fix sounddevice audio buffer", "Adjusted WASAPI frame size.")
        mem.record_episode("ultron", "what is the weather how are you", "Sunny today.")
        # Query contains stopwords "how did i"; domain keywords ("sounddevice") must rank top hit
        hits = mem.search_episodes_bm25("how did i fix sounddevice")
        assert len(hits) >= 1
        assert "sounddevice" in hits[0]["user_text"]
    finally:
        mem._conn.close()

    with patch("core.hardware_governor.hardware_governor.get_rtx3050_vram_mb", return_value={"used_mb": 0.0, "free_mb": 4096.0}):
        health = reflex_router.route_local_fast("system health")
        assert health is not None and "VRAM at 0 megabytes" in health and "Ishu" in health

    bat = reflex_router.route_local_fast("battery level")
    assert bat is not None and "Ishu" in bat

    state_store.update_brain(staged_proactive_action=None)
    alert_none = reflex_router.route_local_fast("any alerts")
    assert alert_none is not None and "No pending alerts" in alert_none


def test_proactive_sentinel_catches_expanded_runtime_exceptions() -> None:
    from agent.proactive_sentinel import ProactiveSentinel

    sent = ProactiveSentinel(base_cooldown_sec=0.0)
    state_store.update_brain(staged_proactive_action=None)
    staged = sent.inspect_screen_text(
        'File "C:/proj/loader.py", line 42\nFileNotFoundError: config.yaml missing',
        exe="WindowsTerminal.exe",
        title="PowerShell",
        is_foreground=True,
    )
    assert staged is not None
    assert staged["metadata"]["exception"] == "FileNotFoundError"
    assert staged["metadata"]["line_no"] == 42
    state_store.update_brain(staged_proactive_action=None)
