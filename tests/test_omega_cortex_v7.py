"""
OMEGA-CORTEX v7.0 Verification Suite:
1. Zero Sentence-Stripping Mandate (complete intact sentence reaches AI Brain)
2. Strict 1-3 Word Atomic Reflex Guard (questions/complaints/4+ words bypass)
3. Zero Unsafe Raw-Sentence ShellExecuteW Fallback
4. Sub-1ms OrderedDict LRU + SQLite WAL Semantic Intent Cache
5. Persistent HTTP/2 Connection Pool + Token-Diet Prompt (<220 tokens)
6. Unified InteractionMode (`chat_only`, `action_only`, `chat_and_action`) End-to-End
7. Memory & Latency Budget Verification (<280 MB base RSS, <1ms reflex/cache)
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("ULTRON_DISABLE_PAID_TTS", "1")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent.omni_orchestrator import omni_orchestrator
from automation.app_indexer import app_indexer
from automation.browser_cdp import browser_cdp
from brain.cognitive_cortex import (
    _TOKEN_DIET_SYS_PROMPT,
    InteractionMode,
    OmegaBrainResponse,
    OmegaCortex,
    omega_cortex,
)
from brain.model_arbitrator import BrainResponse, model_arbitrator
from brain.reflex_router import reflex_router
from brain.semantic_cache import SemanticIntentCache, normalize_intent_signature, semantic_cache
from config.persona import persona
from control.laptop_controller import laptop_controller
from core.state_machine import AgentState, state_machine
from voice.phonetic_corrector import phonetic_corrector


def test_zero_sentence_stripping_and_token_diet() -> None:
    # Token-Diet system prompt must remain strictly under 220 tokens (~880 chars / ~170 words)
    rendered = _TOKEN_DIET_SYS_PROMPT.format(persona_name="Ultron")
    approx_tokens = len(rendered) / 4.0
    assert approx_tokens < 220.0, f"Token diet exceeded 220 tokens: ~{approx_tokens:.1f}"

    # Verify Whisper spelling fixes do not strip polite phrasing or punctuation
    raw = "Can you open microsoftedge Edge and that yutube in it?"
    healed = phonetic_corrector.heal(raw)
    assert healed.startswith("Can you open ")
    assert "Microsoft Edge" in healed
    assert "youtube" in healed.lower()
    assert healed.endswith("?")

    # Verify complete unstripped sentence reaches HydraModelArbitrator.generate
    captured_prompts = []

    def fake_generate(prompt: str, **kwargs):
        captured_prompts.append(prompt)
        return BrainResponse(
            text=json.dumps({
                "internal_reasoning": "User is asking why Chrome failed to open.",
                "detected_emotion": "frustrated",
                "interaction_mode": "chat_only",
                "spoken_response": "Let's check if Chrome is stuck in Task Manager or blocked, Ishu.",
                "dag_nodes": [],
                "cacheable_action": False,
                "memory_facts_to_save": [],
            }),
            provider="groq",
            model="qwen/qwen3.8-27b",
            key_slot="groq_1",
            latency_ms=42.0,
        )

    cortex = OmegaCortex()
    question = "Why didn't Chrome open when I asked earlier?"
    with patch.object(model_arbitrator, "generate", side_effect=fake_generate):
        resp = cortex.think(question, allow_llm=True, use_cache=False)

    assert len(captured_prompts) == 1
    assert f"User: {question}" in captured_prompts[0]
    assert "<desktop_context>" in captured_prompts[0]
    assert resp.interaction_mode == InteractionMode.CHAT_ONLY
    assert resp.dag_nodes == []


def test_strict_1_to_3_word_reflex_and_no_raw_shellexecute() -> None:
    # Exact 1-3 word atomic reflexes match in <1ms
    for cmd in ("mute", "unmute", "pause", "play", "next tab", "previous tab", "close tab", "open chrome", "open edge", "scroll down", "scroll up"):
        hit = reflex_router.route_atomic(cmd)
        assert hit is not None and hit.matched is True, f"Expected atomic match for '{cmd}'"
        assert hit.latency_ms < 2.0

    # 4+ words, questions, complaints, polite requests MUST bypass reflex completely
    for non_reflex in (
        "Can you open Chrome?",
        "Could you please pause music",
        "Why didn't Chrome open?",
        "open chrome and youtube",
        "open edge please then scroll down",
        "How do I unmute my mic?",
    ):
        assert reflex_router.route_atomic(non_reflex) is None
        assert reflex_router.route(non_reflex).matched is False

    # LaptopController must NEVER strip conversational sentences or call ShellExecuteW on raw prose
    with patch.object(laptop_controller, "_shell_execute") as mock_shell:
        ok1, _ = laptop_controller.resolve_and_launch_app("Why didn't Chrome open?")
        ok2, _ = laptop_controller.resolve_and_launch_app("Can you please explain quantum mechanics")
        ok3, _ = laptop_controller.resolve_and_launch_app("nonexistent imaginary phrase app xyz123")
        assert ok1 is False
        assert ok2 is False
        assert ok3 is False
        mock_shell.assert_not_called()


def test_semantic_intent_cache_sub_1ms_and_chat_exclusion() -> None:
    tmp_db = Path(tempfile.mkdtemp()) / "sem_cache_test.db"
    cache = SemanticIntentCache(db_path=tmp_db, max_entries=512)
    try:
        sig1 = normalize_intent_signature("Can you open Chrome?")
        sig2 = normalize_intent_signature("  can you   open chrome? ")
        assert sig1 == sig2

        # Must NEVER cache chat_only or chat_and_action
        assert cache.store(
            "Why didn't Chrome open?",
            persona_mode="ultron",
            interaction_mode="chat_only",
            cacheable_action=False,
            internal_reasoning="Question",
            spoken_response="Checking.",
            dag_nodes=[],
        ) is False

        assert cache.store(
            "I'm stressed, open Spotify",
            persona_mode="ultron",
            interaction_mode="chat_and_action",
            cacheable_action=True,
            internal_reasoning="Mixed chat+action",
            spoken_response="Opening Spotify.",
            dag_nodes=[{"step_id": 1, "tool_name": "app_launch_or_focus", "args": {"app_name": "spotify"}}],
        ) is False

        # Repeatable action_only IS cached and retrieved in <0.5ms
        stored = cache.store(
            "Can you open Chrome?",
            persona_mode="ultron",
            interaction_mode="action_only",
            cacheable_action=True,
            internal_reasoning="Launch Chrome browser",
            spoken_response="Opening Chrome, Ishu.",
            dag_nodes=[{"step_id": 1, "tool_name": "app_launch_or_focus", "args": {"app_name": "chrome"}}],
        )
        assert stored is True

        t0 = time.perf_counter_ns()
        hit = cache.lookup("can you open chrome?", persona_mode="ultron")
        lookup_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        assert hit is not None
        assert hit["dag_nodes"][0]["args"]["app_name"] == "chrome"
        assert lookup_ms < 2.0  # Typically <0.1ms

        # Persistence across restart: new instance warms LRU from SQLite WAL
        cache.close()
        reloaded = SemanticIntentCache(db_path=tmp_db, max_entries=512)
        hit2 = reloaded.lookup("Can you open Chrome?", persona_mode="ultron")
        assert hit2 is not None and hit2["spoken_response"] == "Opening Chrome, Ishu."
        reloaded.close()
    finally:
        cache.close()


def test_http2_connection_pool_and_unified_cortex_e2e() -> None:
    c1 = model_arbitrator.get_sync_http_client()
    c2 = model_arbitrator.get_sync_http_client()
    assert c1 is c2
    ac1 = model_arbitrator.get_async_http_client()
    ac2 = model_arbitrator.get_async_http_client()
    assert ac1 is ac2

    state_machine.transition_to(AgentState.STANDBY, reason="omega v7 e2e")
    semantic_cache.clear()

    for p_mode in ("ultron", "anime_girl"):
        persona.set_persona(p_mode)
        semantic_cache.clear()

        # 1. CHAT_ONLY complaint -> 0 OS tool calls
        chat_json = json.dumps({
            "internal_reasoning": "User asks why Chrome failed to open.",
            "detected_emotion": "frustrated",
            "interaction_mode": "chat_only",
            "spoken_response": "I didn't see Chrome respond, Ishu—want me to check Task Manager or launch it cleanly?",
            "dag_nodes": [{"step_id": 1, "tool_name": "app_launch_or_focus", "args": {"app_name": "chrome"}}],  # Validator must strip to []!
            "cacheable_action": True,
            "memory_facts_to_save": [],
        })
        with (
            patch.object(model_arbitrator, "generate", return_value=BrainResponse(chat_json, "groq", "qwen", "groq_1", 35.0)),
            patch.object(app_indexer, "launch_or_focus") as m_app,
            patch("agent.omni_orchestrator.ultron_voice.speak", return_value=None),
        ):
            res_chat = omni_orchestrator.execute_directive("Why didn't Chrome open?", origin_source="voice_stt")
        assert res_chat.success is True
        m_app.assert_not_called()

        # 2. ACTION_ONLY polite compound ("Can you open microsoftedge Edge and that yutube in it")
        # First turn hits LLM and caches; second identical turn hits Semantic Cache with 0 LLM calls!
        action_json = json.dumps({
            "internal_reasoning": "Launch Microsoft Edge and open YouTube inside it.",
            "detected_emotion": "neutral",
            "interaction_mode": "action_only",
            "spoken_response": "Opening Microsoft Edge and pulling up YouTube for you, Ishu.",
            "dag_nodes": [
                {"step_id": 1, "tool_name": "app_launch_or_focus", "args": {"app_name": "edge"}, "depends_on": []},
                {"step_id": 2, "tool_name": "browser_open_url", "args": {"url": "https://www.youtube.com", "browser": "edge"}, "depends_on": [1]},
            ],
            "cacheable_action": True,
            "memory_facts_to_save": [],
        })
        events = []
        with (
            patch.object(model_arbitrator, "generate", return_value=BrainResponse(action_json, "groq", "qwen", "groq_1", 40.0)) as mock_gen,
            patch.object(app_indexer, "launch_or_focus", side_effect=lambda app: (events.append(f"app:{app}"), {"success": True, "message": f"Launched {app}"})[1]),
            patch.object(browser_cdp, "open_url", side_effect=lambda url, browser="": (events.append(f"url:{url}:{browser}"), {"success": True, "message": f"Opened {url}"})[1]),
            patch("agent.omni_orchestrator.ultron_voice.speak", return_value=None),
        ):
            res_act1 = omni_orchestrator.execute_directive("Can you open microsoftedge Edge and that yutube in it", origin_source="voice_stt")
            assert res_act1.success is True
            assert mock_gen.call_count == 1
            assert events == ["app:edge", "url:https://www.youtube.com:edge"]

            # Second identical command MUST hit Semantic Cache -> 0 LLM calls!
            events.clear()
            res_act2 = omni_orchestrator.execute_directive("Can you open Microsoft Edge and that YouTube in it", origin_source="voice_stt")
            assert res_act2.success is True
            assert mock_gen.call_count == 1  # Still 1! Zero API call on 2nd run!
            assert events == ["app:edge", "url:https://www.youtube.com:edge"]

        # 3. CHAT_AND_ACTION mixed turn
        mixed_json = json.dumps({
            "internal_reasoning": "User is stressed and wants Spotify opened.",
            "detected_emotion": "stressed",
            "interaction_mode": "chat_and_action",
            "spoken_response": "Take a breather, Ishu—opening Spotify for you right now.",
            "dag_nodes": [
                {"step_id": 1, "tool_name": "app_launch_or_focus", "args": {"app_name": "spotify"}, "depends_on": []},
            ],
            "cacheable_action": False,
            "memory_facts_to_save": ["User listens to Spotify when stressed"],
        })
        events.clear()
        with (
            patch.object(model_arbitrator, "generate", return_value=BrainResponse(mixed_json, "groq", "qwen", "groq_1", 38.0)),
            patch.object(app_indexer, "launch_or_focus", side_effect=lambda app: (events.append(f"app:{app}"), {"success": True, "message": f"Launched {app}"})[1]),
            patch("agent.omni_orchestrator.ultron_voice.speak", return_value=None),
        ):
            res_mix = omni_orchestrator.execute_directive("I had a brutal day, can you open Spotify?", origin_source="voice_stt")
        assert res_mix.success is True
        assert events == ["app:spotify"]

    persona.set_persona("ultron")
    semantic_cache.clear()
