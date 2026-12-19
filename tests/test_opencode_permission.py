"""
Tests verifying OpenCode connection status + mandatory explicit-request and user-permission gating
across ActionFirewall, OpenCodeBridge, os_tools, SwarmCoordinator, ReAct, and OmniOrchestrator.
"""

from __future__ import annotations

from unittest.mock import patch

from agent.omni_orchestrator import omni_orchestrator
from agent.opencode_bridge import OpenCodeResult, opencode_bridge
from audio.tts_ultron_voice import ultron_voice
from brain.os_tools import execute_os_tool
from brain.react_engine import AutonomousReActEngine
from brain.swarm_coordinator import SwarmCoordinator, SwarmRole
from core.state_store import state_store
from security.action_firewall import RiskTier, action_firewall


def test_opencode_binary_connected_on_host() -> None:
    exe = opencode_bridge.find_executable()
    assert exe is not None
    assert opencode_bridge.is_available() is True


def test_action_firewall_forces_tier2_for_opencode() -> None:
    tier, reason = action_firewall.evaluate_action("delegate_to_opencode", "./workspace", {"prompt": "write app"})
    assert tier == RiskTier.TIER_2_CRITICAL
    assert "permission" in reason.lower()


def test_delegate_to_opencode_blocks_without_approval_and_stages_request() -> None:
    state_store.update_brain(pending_opencode_request=None)
    opencode_bridge.revoke_permission()

    with patch("agent.opencode_bridge.opencode_bridge.run_task") as mock_run:
        res = execute_os_tool("delegate_to_opencode", {"prompt": "write sorting script"})

    assert res["success"] is False
    assert res["requires_confirmation"] is True
    assert res["risk_tier"] == int(RiskTier.TIER_2_CRITICAL)
    mock_run.assert_not_called()
    pending = state_store.snapshot().brain.pending_opencode_request
    assert pending is not None and pending["prompt"] == "write sorting script"
    state_store.update_brain(pending_opencode_request=None)


def test_swarm_never_auto_uses_opencode_without_explicit_request_and_permission() -> None:
    sc = SwarmCoordinator()
    specs_normal = sc.partition_goal("refactor helper python module")
    coder = [s for s in specs_normal if s.role == SwarmRole.CODER][0]
    assert coder.args.get("use_opencode") is not True

    with patch("agent.opencode_bridge.opencode_bridge.run_task") as mock_run:
        out = sc.execute_swarm("use opencode to refactor helper python module", timeout_sec=5.0)
    mock_run.assert_not_called()
    assert any(r.error == "OPENCODE_PERMISSION_REQUIRED" for r in out["results"])
    state_store.update_brain(pending_opencode_request=None)


def test_orchestrator_asks_permission_and_runs_only_on_approval() -> None:
    state_store.update_brain(pending_opencode_request=None)
    opencode_bridge.revoke_permission()
    fake_res = OpenCodeResult(success=True, session_id="ses_perm", text_output="Done via OpenCode", touched_files=[])

    with patch.object(ultron_voice, "speak"), \
         patch("agent.opencode_bridge.opencode_bridge.run_task", return_value=fake_res) as mock_run:
        # 1. Status check reports connected without invoking OpenCode
        st_res = omni_orchestrator.execute_directive("is opencode connected", origin_source="voice_stt")
        assert st_res.success is True
        assert "connected" in st_res.message.lower()
        mock_run.assert_not_called()

        # 2. Requesting OpenCode without permission asks first
        ask_res = omni_orchestrator.execute_directive("use opencode to build a calculator", origin_source="voice_stt")
        assert ask_res.success is True
        assert "permission" in ask_res.message.lower()
        mock_run.assert_not_called()

        # 3. Saying 'no' cancels cleanly without invoking OpenCode
        deny_res = omni_orchestrator.execute_directive("no", origin_source="voice_stt")
        assert deny_res.success is True
        assert "cancelled" in deny_res.message.lower()
        mock_run.assert_not_called()

        # 4. Ask again then say 'yes' -> OpenCode executes once
        omni_orchestrator.execute_directive("use opencode to build a calculator", origin_source="voice_stt")
        ok_res = omni_orchestrator.execute_directive("yes", origin_source="voice_stt")
        assert ok_res.success is True
        assert mock_run.call_count == 1


def test_orchestrator_same_turn_explicit_permission_executes_once() -> None:
    state_store.update_brain(pending_opencode_request=None)
    fake_res = OpenCodeResult(success=True, session_id="ses_direct", text_output="Created module", touched_files=[])

    with patch.object(ultron_voice, "speak"), \
         patch("agent.opencode_bridge.opencode_bridge.run_task", return_value=fake_res) as mock_run:
        res = omni_orchestrator.execute_directive(
            "with my permission use opencode to create math_utils.py",
            origin_source="voice_stt",
        )
    assert res.success is True
    assert mock_run.call_count == 1


def test_react_engine_stops_and_asks_permission_if_model_picks_opencode() -> None:
    import json
    import types

    state_store.update_brain(pending_opencode_request=None)
    eng = AutonomousReActEngine()
    decision = {
        "thought": "Delegate to opencode",
        "phase": "EXEC",
        "tool": "delegate_to_opencode",
        "args": {"prompt": "write api.py"},
        "done": False,
        "final_answer": "",
    }
    fake_llm = types.SimpleNamespace(provider="groq", text=json.dumps(decision))
    with patch("brain.react_engine.model_arbitrator.generate", return_value=fake_llm), \
         patch("agent.opencode_bridge.opencode_bridge.run_task") as mock_run:
        rr = eng.run("write api.py", allow_llm=True, use_vision=False, max_iterations=3)

    assert rr.success is False
    assert rr.error == "OPENCODE_PERMISSION_REQUIRED"
    assert "permission" in rr.spoken_response.lower()
    mock_run.assert_not_called()
    state_store.update_brain(pending_opencode_request=None)
