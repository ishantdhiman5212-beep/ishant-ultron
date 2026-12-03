"""
Project Ultron - Executive Upgrade Verification Suite (`tests/test_autonomous_executive_v16.py`):
Verifies all 5 Executive Pillars:
1. ReAct Engine (Plan -> Execute -> Verify -> Self-Correct) + AST Python & File OS tools
2. Parallel Side-by-Side Execution (`ParallelTaskManager` + Kahn Wave-Parallel DAGExecutor)
3. Non-Destructive Full-Duplex Barge-In (halting TTS without killing background jobs + targeted cancel)
4. Locked 60 FPS Command Center HUD (`_render_clock`, cached QPixmap layers, `ParallelTaskMatrixWidget`, offloaded FG probe)
5. Smart Hybrid API + Local Reflex Optimization (zero-API clock/date/task status + routing telemetry)
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("ULTRON_DISABLE_PAID_TTS", "1")


def test_pillar1_react_self_correct_and_os_tools(tmp_path: Path) -> None:
    from brain.os_tools import execute_os_tool
    from brain.react_engine import react_engine
    from config.settings import settings

    # 1. External unapproved write triggers ActionFirewall Tier 2; sandbox/approved write succeeds cleanly
    gate_out = execute_os_tool("write_file", {"path": str(tmp_path / "demo.txt"), "content": "ultron-v16"})
    assert gate_out["success"] is False and gate_out.get("requires_confirmation") is True

    sandbox_file = Path(settings.DATA_ROOT) / "runtime_cache" / "sandbox" / f"test_v16_{int(time.time()*1000)}.txt"
    try:
        f_out = execute_os_tool("write_file", {"path": str(sandbox_file), "content": "ultron-v16"})
        assert f_out["success"] is True
        f_read = execute_os_tool("read_file", {"path": str(sandbox_file)})
        assert f_read["success"] is True and "ultron-v16" in f_read["content"]
    finally:
        sandbox_file.unlink(missing_ok=True)

    py_ok = execute_os_tool("run_python", {"code": "print(7 * 6)"})
    assert py_ok["success"] is True and "42" in py_ok["stdout"]

    py_bad = execute_os_tool("run_python", {"code": "import ctypes\nprint(1)"})
    assert py_bad["success"] is False and py_bad["error"] == "AST_VIOLATION"

    # 2. ReAct self-correction loop: fail step 1 -> inspect observation -> correct step 2 -> verify done
    llm_steps = iter([
        json.dumps({
            "thought": "Read file before checking path",
            "phase": "EXEC",
            "tool": "read_file",
            "args": {"path": str(tmp_path / "missing_xyz.txt")},
            "done": False,
        }),
        json.dumps({
            "thought": "Previous read failed; write target script & run Python instead",
            "phase": "CORRECT",
            "tool": "run_python",
            "args": {"code": "print('REACT_VERIFIED')"},
            "done": True,
            "final_answer": "Recovered from missing file and verified Python output, Ishu.",
        }),
    ])

    class _FakeResp:
        def __init__(self, text: str) -> None:
            self.text = text
            self.provider = "groq"

    with patch("brain.react_engine.model_arbitrator.generate", side_effect=lambda *a, **kw: _FakeResp(next(llm_steps))):
        res = react_engine.run("Compute and verify Python output", max_iterations=4, allow_llm=True)
    assert res.success is True
    assert res.iterations == 2
    assert len(res.traces) == 2
    assert res.traces[0].success is False
    assert res.traces[1].phase == "CORRECT" and res.traces[1].success is True


def test_pillar2_parallel_side_by_side_and_wave_dag() -> None:
    from brain.dag_planner import DAGNode, ToolName, UltronExecutionPlan
    from brain.executor import KahnDAGExecutor
    from core.task_manager import task_manager

    # 1. ParallelTaskManager executes 2 independent slow tasks concurrently (~0.15s total, not >= 0.30s serial)
    t0 = time.perf_counter()

    def _slow_job(label: str):
        def _run(ctx):
            ctx.update(phase="EXEC", progress=50, step_label=label)
            time.sleep(0.14)
            return {"success": True, "message": f"{label} ok"}

        return _run

    id1, fut1 = task_manager.submit_task("Job Alpha", _slow_job("Alpha"))
    id2, fut2 = task_manager.submit_task("Job Beta", _slow_job("Beta"))
    assert id1 != id2
    res1 = fut1.result(timeout=3.0)
    res2 = fut2.result(timeout=3.0)
    elapsed = time.perf_counter() - t0
    assert res1["success"] and res2["success"]
    assert elapsed < 0.26, f"Expected side-by-side concurrency (<0.26s), got {elapsed:.3f}s"

    # 2. KahnDAGExecutor runs independent wave nodes in parallel before dependent node
    ex = KahnDAGExecutor(max_workers=4)
    ex.register_handler(ToolName.WAIT_SECONDS, lambda a: (time.sleep(0.14), {"success": True, "message": "ok"})[1])
    ex.register_handler(ToolName.WINDOW_MANAGE, lambda a: {"success": True, "message": "done"})
    plan = UltronExecutionPlan(
        thought_trace="wave parallel test",
        spoken_response="Done.",
        dag_nodes=[
            DAGNode(step_id=1, tool_name=ToolName.WAIT_SECONDS, args={"seconds": 0.14}, depends_on=[]),
            DAGNode(step_id=2, tool_name=ToolName.WAIT_SECONDS, args={"seconds": 0.14}, depends_on=[]),
            DAGNode(step_id=3, tool_name=ToolName.WINDOW_MANAGE, args={"action": "minimize"}, depends_on=[1, 2]),
        ],
    )
    t_wave = time.perf_counter()
    report = ex.execute_plan(plan)
    dt_wave = time.perf_counter() - t_wave
    assert report.success is True and len(report.records) == 3
    assert dt_wave < 0.26, f"Expected wave nodes 1+2 concurrent (<0.26s), got {dt_wave:.3f}s"


def test_pillar3_non_destructive_duplex_barge_in_and_targeted_cancel() -> None:
    from core.state_machine import AgentState, state_machine
    from core.task_manager import task_manager
    from main import UltronSupervisor

    sup = UltronSupervisor()
    state_machine.transition_to(AgentState.STANDBY, reason="barge-in test ready")

    bg_cancelled_flag = False
    ctx = task_manager.create_task_record("Long running analysis", tier="REACT")
    try:
        spawns = []
        with (
            patch("agent.omni_orchestrator.omni_orchestrator.is_busy", return_value=True),
            patch("main.whisper_stt.transcribe_audio_array", return_value="what time is it right now"),
            patch("main.ultron_voice.stop_playback_instant") as mock_tts_stop,
            patch.object(sup, "execute_user_directive_async", side_effect=lambda g: spawns.append(g) or "T-99") as mock_spawn,
            patch.object(sup, "execute_user_directive") as mock_blocking_exec,
        ):
            sup.handle_voice_utterance(np.ones(3200, dtype=np.float32), state_before=AgentState.STANDBY)
            mock_tts_stop.assert_called()
            assert not ctx.cancel_event.is_set(), "Speech barge-in must NOT cancel running background tasks!"
            assert len(spawns) == 1 and "time" in spawns[0].lower()
            assert not mock_blocking_exec.called

        # Explicit targeted cancel stops ONLY that task ID
        with (
            patch("agent.omni_orchestrator.omni_orchestrator.is_busy", return_value=True),
            patch("main.whisper_stt.transcribe_audio_array", return_value=f"cancel task {ctx.task_id}"),
            patch("main.ultron_voice.speak", return_value=None),
        ):
            sup.handle_voice_utterance(np.ones(3200, dtype=np.float32), state_before=AgentState.STANDBY)
            assert ctx.cancel_event.is_set() is True
    finally:
        task_manager.cancel_task(ctx.task_id)


def test_pillar4_locked_60fps_hud_and_parallel_task_matrix() -> None:
    from PySide6.QtWidgets import QApplication
    from desktop_app import UltronDesktopApp
    from main import UltronSupervisor

    app = QApplication.instance() or QApplication([])
    assert app is not None

    sup = UltronSupervisor()
    win = UltronDesktopApp(sup)
    try:
        # Master 60FPS shared frame clock locked at <= 16ms
        assert win._render_clock.interval() <= 16
        assert win.ultron_view.orb_widget.external_clock is True
        assert hasattr(win.ultron_view, "task_matrix") and hasattr(win.ai_view, "task_matrix")

        # Live task snapshot renders without blocking GUI thread
        win._on_tasks_snapshot_ui([
            {"task_id": "T-01", "goal": "Build analytics script", "phase": "EXEC", "progress": 65, "status": "RUNNING"},
            {"task_id": "T-02", "goal": "Search docs", "phase": "VERIFY", "progress": 90, "status": "RUNNING"},
        ])
        assert "2 ACTIVE" in win.ultron_view.task_matrix.lbl_count.text()
        assert "2 ACTIVE" in win.ai_view.task_matrix.lbl_count.text()
    finally:
        win.close()


def test_pillar5_smart_hybrid_reflex_and_routing_stats() -> None:
    from brain.model_arbitrator import model_arbitrator
    from brain.reflex_router import reflex_router

    # Expanded atomic reflexes stay sub-millisecond & preserve strict 1-3 word Law 2 rules
    r_copy = reflex_router.route("save file")
    assert r_copy.matched is True and r_copy.latency_ms < 2.0
    assert reflex_router.route("can you please save file for me").matched is False

    # Zero-API local clock & date fast responders
    assert "Ishu" in (reflex_router.route_local_fast("what time is it") or "")
    assert "Ishu" in (reflex_router.route_local_fast("today's date") or "")

    before = model_arbitrator.get_routing_stats()
    model_arbitrator.record_routing_hit("reflex")
    model_arbitrator.record_routing_hit("cache")
    after = model_arbitrator.get_routing_stats()
    assert after["reflex_hits"] == before["reflex_hits"] + 1
    assert after["cache_hits"] == before["cache_hits"] + 1
