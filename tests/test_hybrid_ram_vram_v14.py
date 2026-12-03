"""
Project Ultron OMEGA-HYBRID-MEMORY v14.0 Verification Suite
Validates RAM-First compute routing, Elastic Burst-VRAM Whisper arbitration,
hot RAM caches (<0.5ms), 25MB bounded RAM TTS cache, RapidOCR 45s auto-eviction,
and RAM-preferring Ollama failover.
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from automation.ui_spatial_cache import UISpatialCache
from automation.vision_som import VisionSoMEngine
from brain.model_arbitrator import HydraModelArbitrator
from brain.semantic_cache import SemanticIntentCache
from core.hardware_governor import hardware_governor
from core.vram_guard import VRAMSnapshot, vram_guard
from voice.ram_tts_cache import RAMTTSCache


def test_ram_first_routing_all_non_tensor_tasks() -> None:
    """All non-tensor tasks must strictly return CPU (0 MB VRAM)."""
    for task in ("vad", "tts", "ocr", "gesture", "screen_hash", "cache"):
        res = hardware_governor.select_optimal_device(task)
        assert res["device"] == "cpu", f"{task} should run on cpu, got {res}"
        assert res["vram_mb"] == 0.0, f"{task} must use 0 MB VRAM"


def test_elastic_burst_vram_cuda_selection() -> None:
    """stt_whisper selects CUDA int8_float16 (<=500 MB) when free_vram >= 1800 and no game."""
    snap = VRAMSnapshot(total_mb=4096.0, used_mb=1696.0, free_mb=2400.0, gpu_utilization_pct=5.0)
    with patch.object(vram_guard, "sample_vram", return_value=snap), patch.object(
        hardware_governor, "is_fullscreen_game_active", return_value=False
    ):
        res = hardware_governor.select_optimal_device("stt_whisper")
    assert res["device"] == "cuda"
    assert res["compute_type"] == "int8_float16"
    assert res["vram_mb"] <= 500.0


def test_elastic_burst_vram_cpu_fallback_low_vram() -> None:
    """stt_whisper falls back to CPU int8 when free_vram < 1800 MB."""
    snap = VRAMSnapshot(total_mb=4096.0, used_mb=3196.0, free_mb=900.0, gpu_utilization_pct=45.0)
    with patch.object(vram_guard, "sample_vram", return_value=snap), patch.object(
        hardware_governor, "is_fullscreen_game_active", return_value=False
    ):
        res = hardware_governor.select_optimal_device("stt_whisper")
    assert res["device"] == "cpu"
    assert res["compute_type"] == "int8"
    assert res["vram_mb"] == 0.0


def test_elastic_burst_vram_cpu_fallback_fullscreen_game() -> None:
    """stt_whisper falls back to CPU int8 when a fullscreen game is active even with high VRAM."""
    snap = VRAMSnapshot(total_mb=4096.0, used_mb=1200.0, free_mb=2896.0, gpu_utilization_pct=20.0)
    with patch.object(vram_guard, "sample_vram", return_value=snap), patch.object(
        hardware_governor, "is_fullscreen_game_active", return_value=True
    ):
        res = hardware_governor.select_optimal_device("stt_whisper")
    assert res["device"] == "cpu"
    assert res["compute_type"] == "int8"
    assert res["vram_mb"] == 0.0


def test_hot_ram_cache_hit_latency() -> None:
    """SemanticIntentCache, UISpatialCache, and RAMTTSCache all resolve hits in <0.5 ms."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        sc = SemanticIntentCache(db_path=tmp_dir / "sc.db")
        sc.store(
            "open chrome",
            persona_mode="ultron",
            interaction_mode="action_only",
            cacheable_action=True,
            internal_reasoning="launch chrome",
            spoken_response="Opening Chrome, Ishu.",
            dag_nodes=[{"step_id": 1, "tool_name": "app_launch_or_focus", "args": {"app": "chrome"}}],
        )

        uc = UISpatialCache(db_path=tmp_dir / "uc.db")
        uc.record("steam.exe", "LIBRARY", 240, 60, (0, 0, 1920, 1080))

        tc = RAMTTSCache()
        pcm = np.ones(1600, dtype=np.float32) * 0.1
        tc.put("Got it, Ishu.", "ultron", 24000, pcm)

        # Warm one lookup then measure
        sc.lookup("open chrome", "ultron")
        uc.resolve("steam.exe", "LIBRARY", (0, 0, 1920, 1080))
        tc.get("Got it, Ishu.", "ultron")

        t0 = time.perf_counter_ns()
        assert sc.lookup("open chrome", "ultron") is not None
        sc_ms = (time.perf_counter_ns() - t0) / 1_000_000.0

        t1 = time.perf_counter_ns()
        assert uc.resolve("steam.exe", "LIBRARY", (0, 0, 1920, 1080)) is not None
        uc_ms = (time.perf_counter_ns() - t1) / 1_000_000.0

        t2 = time.perf_counter_ns()
        assert tc.get("Got it, Ishu.", "ultron") is not None
        tc_ms = (time.perf_counter_ns() - t2) / 1_000_000.0

        sc.close()
        uc.close()

        assert sc_ms < 0.5, f"SemanticIntentCache hit too slow: {sc_ms:.3f}ms"
        assert uc_ms < 0.5, f"UISpatialCache hit too slow: {uc_ms:.3f}ms"
        assert tc_ms < 0.5, f"RAMTTSCache hit too slow: {tc_ms:.3f}ms"


def test_ram_tts_cache_bounded_25mb() -> None:
    """RAMTTSCache enforces <= 6 words eligibility and <= 25 MB total memory cap via LRU eviction."""
    cache = RAMTTSCache(max_bytes=25 * 1024 * 1024)
    # >6 words rejected
    long_pcm = np.zeros(1000, dtype=np.float32)
    assert cache.put("one two three four five six seven", "ultron", 24000, long_pcm) is False

    # 1.5M float32 = 6 MB each -> 5 entries = 30 MB -> oldest must evict so total <= 25 MB
    chunk = np.ones(1_500_000, dtype=np.float32)  # 6,000,000 bytes
    for idx in range(5):
        assert cache.put(f"confirm {idx}", "ultron", 24000, chunk) is True

    assert cache.total_bytes <= 25 * 1024 * 1024
    assert cache.get("confirm 0", "ultron") is None
    assert cache.get("confirm 4", "ultron") is not None


def test_rapidocr_lazy_load_and_45s_eviction() -> None:
    """VisionSoMEngine starts with _ocr_engine=None, lazy-loads on demand, and evicts after 45s idle."""
    engine = VisionSoMEngine()
    assert engine._ocr_engine is None

    fake_ocr_cls = MagicMock(return_value=MagicMock())
    fake_mod = SimpleNamespace(RapidOCR=fake_ocr_cls)
    with patch.dict(sys.modules, {"rapidocr_onnxruntime": fake_mod}):
        loaded = engine._get_ocr()
        assert loaded is not None
        assert engine._ocr_engine is loaded

    # Not yet 45s -> stays loaded
    assert engine.evict_idle_ocr(idle_sec=45.0) is False
    assert engine._ocr_engine is not None

    # Simulate 46s idle -> evicts cleanly and resets _ocr_attempted for future lazy reload
    engine._last_ocr_use_ts = time.monotonic() - 46.0
    assert engine.evict_idle_ocr(idle_sec=45.0) is True
    assert engine._ocr_engine is None
    assert engine._ocr_attempted is False


def test_ollama_failover_ram_preference() -> None:
    """Ollama offline failover sends use_mmap=True, num_ctx=2048, num_thread=8, num_gpu=0 when VRAM < 1600."""
    arb = HydraModelArbitrator()
    captured_payloads = []

    class _FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps({"response": "ok"}).encode("utf-8")

    def _fake_urlopen(req, timeout=25.0):
        captured_payloads.append(json.loads(req.data.decode("utf-8")))
        return _FakeResp()

    with patch("brain.model_arbitrator.ensure_ollama_running", return_value=True), patch.object(
        hardware_governor, "get_rtx3050_vram_mb", return_value={"used_mb": 2900.0, "total_mb": 4096.0, "free_mb": 1196.0}
    ), patch("urllib.request.urlopen", side_effect=_fake_urlopen):
        out = arb._call_ollama_offline("hello", "system")

    assert out == "ok"
    assert len(captured_payloads) == 1
    payload = captured_payloads[0]
    assert payload["keep_alive"] == "60s"
    opts = payload["options"]
    assert opts["use_mmap"] is True
    assert opts["num_ctx"] == 2048
    assert opts["num_thread"] == 8
    assert opts["num_gpu"] == 0
