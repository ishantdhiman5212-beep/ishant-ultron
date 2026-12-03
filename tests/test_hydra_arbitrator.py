"""
OMEGA-SPEC v5.0 Verification Suite 2:
Hydra 3-Brain Arbitrator (2x Groq + 2x Google Gemini 2.5 Flash + On-Demand Qwen 2.5 3B),
60s HTTP-429 circuit breaker failover, Zero-Idle-VRAM policy, & NVML Stage 1/2 VRAMGuard.
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brain.key_pool_manager import KeyPoolManager
from brain.model_arbitrator import HydraModelArbitrator
from config.persona import persona
from core.config import settings
from core.event_bus import event_bus
from core.vram_guard import EVENT_VRAM_PRESSURE_HIGH, VRAMGuard, VRAMSnapshot


def test_dual_keys_loaded_and_rotating() -> None:
    groq_keys = settings.get_groq_keys()
    google_keys = settings.get_google_keys()
    assert len(groq_keys) >= 2, "Expected 2 Groq keys configured"
    assert len(google_keys) >= 2, "Expected 2 Google Gemini keys configured"

    pool = KeyPoolManager()
    pool.configure_keys(groq_keys=["g1", "g2"], google_keys=["k1", "k2"])

    s1 = pool.acquire_key("groq")
    s2 = pool.acquire_key("groq")
    assert s1 is not None and s2 is not None
    assert s1.slot_id != s2.slot_id

    pool.record_rate_limit("groq", s1.slot_id, cooldown_sec=60.0)
    s3 = pool.acquire_key("groq")
    assert s3 is not None and s3.slot_id == s2.slot_id


def test_hydra_429_failover_to_gemini_and_qwen3b_offline() -> None:
    arb = HydraModelArbitrator()
    arb.key_pool.configure_keys(groq_keys=["g1", "g2"], google_keys=["k1", "k2"])

    calls = []

    def fake_groq(slot, prompt, sys_prompt, json_mode=False, max_tokens=512):
        calls.append(("groq", slot.slot_id))
        raise RuntimeError("HTTP 429 rate_limit exceeded")

    def fake_gemini(slot, prompt, sys_prompt, image_path=None, json_mode=False):
        calls.append(("google", slot.slot_id))
        if slot.slot_id == "google_1":
            raise RuntimeError("429 RESOURCE_EXHAUSTED")
        return "Gemini backup online, Ishu."

    with patch.object(arb, "_call_groq", side_effect=fake_groq), patch.object(
        arb, "_call_gemini", side_effect=fake_gemini
    ):
        persona.set_persona("anime_girl")
        resp = arb.generate("How are you doing?")
        assert resp.provider == "google"
        assert resp.key_slot == "google_2"
        assert "Ishu" in resp.text

    # Now trip google_2 as well -> must fall back to local Qwen 2.5 3B strictly on-demand
    arb.key_pool.record_rate_limit("google", "google_2", cooldown_sec=60.0)
    with patch.object(arb, "_call_ollama_offline", return_value="Offline Qwen active, Ishu.") as mock_ollama:
        persona.set_persona("ultron")
        resp_off = arb.generate("Status check")
        assert resp_off.provider == "ollama"
        assert resp_off.offline_fallback is True
        assert mock_ollama.called


def test_vram_guard_stage1_and_stage2_triggers() -> None:
    guard = VRAMGuard()
    events_seen = []
    stage2_calls = []

    event_bus.subscribe(EVENT_VRAM_PRESSURE_HIGH, lambda ev: events_seen.append(ev.payload))
    guard.register_stage2_callback(lambda snap: stage2_calls.append(snap.free_mb))

    with patch.object(guard, "trigger_stage1_eviction") as mock_s1:
        guard._last_stage1_evict_ts = 0.0
        guard._last_stage2_trigger_ts = 0.0
        snap_low = VRAMSnapshot(total_mb=4096.0, used_mb=3900.0, free_mb=196.0, gpu_utilization_pct=92.0, stage="STAGE2_EMERGENCY")
        stage = guard.evaluate_snapshot(snap_low)
        assert stage == "STAGE2_EMERGENCY"
        assert mock_s1.called
        assert len(stage2_calls) >= 1
        assert len(events_seen) >= 1
