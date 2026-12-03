"""
Project Ultron HYPERION-CORE v21.0 Verification Suite
Covers all 6 systems:
  1. StreamingJsonFSM & Wave-0 Speculative Execution
  2. PredictiveIntentPrewarmer & Core-Affinity Disjoint Pre-fetch
  3. DeicticSpatialBuffer, ShmSeqLockBridge & DeicticCoRefResolver (-85ms offset)
  4. WinEventInterceptor, ProactiveSentinel & FullscreenGameGuard
  5. TransactionalLedger LIFO Rollback, TrajectoryCrystallizer & SoM Drift Healing
  6. BlenderTelemetryBridge, GeometricPreCritic, 2x2 WebP Composer & TopologicalHudWidget
"""

from __future__ import annotations

import os
import threading
import time
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from core.event_bus import event_bus
from core.shm_bridge import ShmSeqLockBridge
from core.state_store import state_store


# ---------------------------------------------------------------------------
# Pillar 1: StreamingJsonFSM (byte-by-byte clauses, Wave-0 safety, abort)
# ---------------------------------------------------------------------------
def test_streaming_json_fsm_byte_by_byte_clauses_and_finish() -> None:
    from brain.streaming_json_fsm import StreamingJsonFSM

    clauses: list[str] = []
    payload = (
        '{"thought_trace":"check",'
        '"spoken_response":"Scanning active window, checking telemetry. Ready now!",'
        '"dag_nodes":[]}'
    )
    fsm = StreamingJsonFSM(on_clause=clauses.append)
    # Feed 3 bytes at a time to simulate erratic SSE chunks
    for i in range(0, len(payload), 3):
        fsm.feed(payload[i : i + 3])

    res = fsm.finish()
    assert not res["aborted"]
    assert len(clauses) >= 2
    assert "Scanning active window," in clauses[0]
    assert res["spoken_response"] == "Scanning active window, checking telemetry. Ready now!"


def test_streaming_json_fsm_unicode_and_escaped_quotes() -> None:
    from brain.streaming_json_fsm import StreamingJsonFSM

    clauses: list[str] = []
    payload = '{"spoken_response":"Hello \\"Ishu\\", running check\\u2014done.","dag_nodes":[]}'
    fsm = StreamingJsonFSM(on_clause=clauses.append)
    fsm.feed(payload)
    res = fsm.finish()
    assert '"Ishu"' in res["spoken_response"]
    assert "\u2014" in res["spoken_response"]
    assert len(clauses) >= 1


def test_streaming_json_fsm_soft_clause_split_over_45_chars() -> None:
    from brain.streaming_json_fsm import StreamingJsonFSM

    clauses: list[str] = []
    long_sentence = (
        "Initiating parallel diagnostic pass across all active subsystems without waiting for completion."
    )
    fsm = StreamingJsonFSM(on_clause=clauses.append, clause_soft_limit=45)
    fsm.feed('{"spoken_response":"' + long_sentence + '","dag_nodes":[]}')
    fsm.finish()
    assert len(clauses) >= 2


def test_streaming_json_fsm_wave0_allows_only_tier0_no_deps() -> None:
    from brain.streaming_json_fsm import StreamingJsonFSM

    wave0: list[dict] = []
    payload = (
        '{"spoken_response":"Checking.",'
        '"dag_nodes":['
        '{"step_id":1,"tool_name":"system_telemetry","args":{},"depends_on":[]},'
        '{"step_id":2,"tool_name":"read_file","args":{"path":"a.txt"},"depends_on":[1]},'
        '{"step_id":3,"tool_name":"write_file","args":{"path":"x.txt"},"depends_on":[]},'
        '{"step_id":4,"tool_name":"run_powershell","args":{"command":"dir"},"depends_on":[]}'
        ']}'
    )
    fsm = StreamingJsonFSM(on_wave0_node=wave0.append)
    # Feed only up to the end of dag_nodes array BEFORE closing root object brace
    fsm.feed(payload[:-1])
    assert [n["step_id"] for n in wave0] == [1]
    assert [n["tool_name"] for n in wave0] == ["system_telemetry"]
    res = fsm.finish()
    assert len(res["dag_nodes"]) == 4


def test_streaming_json_fsm_wave0_blocks_unknown_or_high_risk_tools() -> None:
    from brain.streaming_json_fsm import StreamingJsonFSM

    wave0: list[dict] = []
    fsm = StreamingJsonFSM(on_wave0_node=wave0.append)
    fsm.feed(
        '{"spoken_response":"Ok.",'
        '"dag_nodes":['
        '{"step_id":10,"tool_name":"shell","args":{"cmd":"rm"},"depends_on":[]},'
        '{"step_id":11,"tool_name":"uia_inspect","args":{},"depends_on":[]}'
        ']}'
    )
    fsm.finish()
    assert [n["step_id"] for n in wave0] == [11]


def test_streaming_json_fsm_cancel_event_aborts_cleanly() -> None:
    from brain.streaming_json_fsm import StreamingJsonFSM

    cancel = threading.Event()
    clauses: list[str] = []
    fsm = StreamingJsonFSM(on_clause=clauses.append, cancel_event=cancel)
    fsm.feed('{"spoken_response":"First clause, ')
    assert len(clauses) == 1
    cancel.set()
    fsm.feed('second clause should never emit.","dag_nodes":[]}')
    res = fsm.finish()
    assert res["aborted"] is True
    assert len(clauses) == 1


# ---------------------------------------------------------------------------
# Pillar 1/2: PredictiveIntentPrewarmer
# ---------------------------------------------------------------------------
def test_predictive_prewarmer_threshold_and_cooldown() -> None:
    from audio.predictive_prewarmer import PredictiveIntentPrewarmer

    pre = PredictiveIntentPrewarmer(trigger_ms=300.0, cooldown_sec=5.0)
    try:
        assert pre.on_speech_sustained(180.0) is False
        with patch.object(pre, "_run_vision_prewarm") as mv, patch.object(pre, "_run_compute_prewarm") as mc:
            assert pre.on_speech_sustained(320.0, current_cursor=(120, 240)) is True
            # Cooldown prevents duplicate firing inside cooldown window
            assert pre.on_speech_sustained(450.0) is False
            time.sleep(0.05)
            mv.assert_called_once()
            mc.assert_called_once()
    finally:
        pre.shutdown()


def test_predictive_prewarmer_updates_state_store_summary() -> None:
    from audio.predictive_prewarmer import PredictiveIntentPrewarmer

    pre = PredictiveIntentPrewarmer(trigger_ms=250.0, cooldown_sec=0.1)
    try:
        with patch("automation.win32_input.win32_input.get_foreground_info", return_value={"hwnd": 42, "exe": "code.exe"}), \
             patch("automation.win_uia.win_uia.get_tree_elements", return_value=[{"name": "Explorer"}, {"name": "Run"}]):
            pre._run_vision_prewarm((300, 400))
        snap = state_store.snapshot().brain
        assert "Explorer" in snap.prewarmed_uia_summary
        assert snap.prewarmed_context_ts > 0.0
    finally:
        pre.shutdown()


# ---------------------------------------------------------------------------
# Pillar 2 & Core: ShmSeqLockBridge & DeicticSpatialBuffer / CoRefResolver
# ---------------------------------------------------------------------------
def test_shm_seqlock_bridge_write_read_wraparound() -> None:
    dt = np.dtype([("seq_val", "<i8"), ("x", "<f4")])
    shm_name = f"test_seq_{os.getpid()}_{time.perf_counter_ns() % 100000}"
    writer = ShmSeqLockBridge(shm_name, capacity=4, row_dtype=dt, create=True)
    reader = ShmSeqLockBridge(shm_name, capacity=4, row_dtype=dt, create=False)
    try:
        for i in range(1, 8):
            row = np.zeros((), dtype=dt)
            row["seq_val"] = i * 10
            row["x"] = float(i)
            writer.write_row(row)

        seq, latest = reader.read_latest()
        assert seq > 0 and latest is not None
        assert int(latest["seq_val"]) == 70

        _, valid, ordered = reader.read_ring_snapshot()
        assert valid == 4
        assert list(ordered["seq_val"]) == [40, 50, 60, 70]
    finally:
        reader.close(unlink=False)
        writer.close(unlink=True)


def test_shm_seqlock_concurrent_reader_writer_tear_free() -> None:
    dt = np.dtype([("a", "<i8"), ("b", "<i8")])
    shm_name = f"test_conc_{os.getpid()}_{time.perf_counter_ns() % 100000}"
    writer = ShmSeqLockBridge(shm_name, capacity=8, row_dtype=dt, create=True)
    reader = ShmSeqLockBridge(shm_name, capacity=8, row_dtype=dt, create=False)
    errors: list[str] = []
    stop_evt = threading.Event()

    def _writer() -> None:
        for k in range(1, 500):
            r = np.zeros((), dtype=dt)
            r["a"] = k
            r["b"] = k * 3
            writer.write_row(r)
        stop_evt.set()

    def _reader() -> None:
        while not stop_evt.is_set():
            _, row = reader.read_latest()
            if row is not None and int(row["b"]) != int(row["a"]) * 3:
                errors.append(f"Torn read: {row}")

    try:
        t_w = threading.Thread(target=_writer)
        t_r = threading.Thread(target=_reader)
        t_r.start()
        t_w.start()
        t_w.join(timeout=3.0)
        t_r.join(timeout=3.0)
        assert errors == []
    finally:
        reader.close(unlink=False)
        writer.close(unlink=True)


def test_deictic_spatial_buffer_85ms_motor_vocal_sync() -> None:
    from vision_gesture.deictic_resolver import DeicticSpatialBuffer, DeicticCoRefResolver, MOTOR_VOCAL_SYNC_OFFSET_NS

    buf = DeicticSpatialBuffer(use_shm=False, capacity=32)
    t0 = 1_000_000_000_000
    # 85ms ago cursor pointed at (420, 640); right now hand moved away to (900, 900)
    buf.push(420, 640, gesture_state=2, hand_xyz=(0.2, 0.4, -0.1), hovered_hwnd=101, ts_ns=t0)
    buf.push(900, 900, gesture_state=0, hand_xyz=(0.8, 0.8, 0.0), hovered_hwnd=202, ts_ns=t0 + MOTOR_VOCAL_SYNC_OFFSET_NS)

    resolver = DeicticCoRefResolver(buf)
    assert resolver.contains_deictic("fix this error") is True
    assert resolver.contains_deictic("open notepad") is False

    with patch("automation.win_uia.win_uia.element_from_point", return_value={"name": "Deploy Button", "control_type": "Button"}):
        hit = resolver.resolve_for_utterance("click this button", utterance_ts_ns=t0 + MOTOR_VOCAL_SYNC_OFFSET_NS)

    assert hit is not None
    assert (hit["cursor_x"], hit["cursor_y"]) == (420, 640)
    assert hit["hovered_hwnd"] == 101
    assert hit["uia_element"]["name"] == "Deploy Button"


# ---------------------------------------------------------------------------
# Pillar 3: WinEventInterceptor, ProactiveSentinel & FullscreenGameGuard
# ---------------------------------------------------------------------------
def test_win_event_interceptor_emits_to_event_bus() -> None:
    from automation.win_event_interceptor import WinEventInterceptor

    received: list[dict] = []
    sub_id = event_bus.subscribe("os/win_event", lambda ev: received.append(ev.payload))
    inter = WinEventInterceptor()
    try:
        inter.start()  # Passive in pytest (no global Win32 hook thread blocking)
        inter._emit_event("foreground", 777, 1, 0)
        time.sleep(0.05)
        assert any(p.get("event") == "foreground" and p.get("hwnd") == 777 for p in received)
    finally:
        inter.stop()


def test_proactive_sentinel_terminal_crash_and_staging() -> None:
    from agent.proactive_sentinel import ProactiveSentinel

    sentinel = ProactiveSentinel(base_cooldown_sec=120.0)
    tb_text = (
        'Traceback (most recent call last):\n'
        '  File "C:\\project\\app.py", line 88, in main\n'
        'ValueError: bad config format'
    )
    with patch("core.hardware_governor.hardware_governor.is_fullscreen_game_active", return_value=False):
        staged = sentinel.inspect_screen_text(tb_text, exe="WindowsTerminal.exe", title="PowerShell", is_foreground=True)

    assert staged is not None
    assert staged["pattern"] == "terminal_crash"
    assert staged["metadata"]["line_no"] == 88
    assert staged["metadata"]["exception"] == "ValueError"
    assert state_store.snapshot().brain.staged_proactive_action["pattern"] == "terminal_crash"


def test_proactive_sentinel_background_job_completion() -> None:
    from agent.proactive_sentinel import ProactiveSentinel

    sentinel = ProactiveSentinel(base_cooldown_sec=120.0)
    with patch("core.hardware_governor.hardware_governor.is_fullscreen_game_active", return_value=False):
        staged = sentinel.inspect_screen_text(
            "Frame 120 saved — Render complete in 4m 12s",
            exe="blender.exe",
            title="Blender Render",
            is_foreground=False,
        )
    assert staged is not None
    assert staged["pattern"] == "job_completion"


def test_proactive_sentinel_friction_loop_and_success_reset() -> None:
    from agent.proactive_sentinel import ProactiveSentinel

    sentinel = ProactiveSentinel(base_cooldown_sec=120.0)
    with patch("core.hardware_governor.hardware_governor.is_fullscreen_game_active", return_value=False):
        assert sentinel.record_ui_click_attempt("Submit", 55, success=False) is None
        assert sentinel.record_ui_click_attempt("Submit", 55, success=False) is None
        staged = sentinel.record_ui_click_attempt("Submit", 55, success=False)
        assert staged is not None and staged["pattern"] == "repetitive_friction"
        # Success resets history
        assert sentinel.record_ui_click_attempt("Submit", 55, success=True) is None
        assert sentinel.record_ui_click_attempt("Submit", 55, success=False) is None


def test_proactive_sentinel_clipboard_and_sensitive_privacy_filter() -> None:
    from agent.proactive_sentinel import ProactiveSentinel

    sentinel = ProactiveSentinel(base_cooldown_sec=120.0)
    with patch("core.hardware_governor.hardware_governor.is_fullscreen_game_active", return_value=False):
        # Password manager title must suppress immediately
        assert sentinel.inspect_clipboard_event('{"bad": json}', active_title="Bitwarden Vault") is None
        # Broken JSON stages repair opportunity (starts with {, ends with }, len > 20)
        res = sentinel.inspect_clipboard_event('{"key": [1, 2, 3, "broken":}', active_title="VS Code")
        assert res is not None and res["pattern"] == "clipboard_broken_json"


def test_proactive_sentinel_fullscreen_game_guard_and_cooldown() -> None:
    from agent.proactive_sentinel import ProactiveSentinel

    sentinel = ProactiveSentinel(base_cooldown_sec=120.0)
    tb_text = 'File "x.py", line 12\nTypeError: invalid int'
    with patch("core.hardware_governor.hardware_governor.is_fullscreen_game_active", return_value=True):
        assert sentinel.inspect_screen_text(tb_text, exe="wt.exe", title="PS") is None

    with patch("core.hardware_governor.hardware_governor.is_fullscreen_game_active", return_value=False):
        first = sentinel.inspect_screen_text(tb_text, exe="wt.exe", title="PS")
        second = sentinel.inspect_screen_text(tb_text, exe="wt.exe", title="PS")
        assert first is not None
        assert second is None  # Cooldown suppressed duplicate


# ---------------------------------------------------------------------------
# Pillar 4: TransactionalLedger, TrajectoryCrystallizer & SoM Drift Healing
# ---------------------------------------------------------------------------
def test_transactional_ledger_file_overwrite_and_new_file_rollback() -> None:
    from control.transactional_ledger import TransactionalLedger, TxState

    with tempfile.TemporaryDirectory() as tmp:
        existing = Path(tmp) / "config.txt"
        existing.write_text("ORIGINAL_STATE_V1", encoding="utf-8")
        created = Path(tmp) / "created_by_step2.txt"

        tx = TransactionalLedger("tx_unit_1")
        tx.snapshot_for_tool("1", "write_file", {"path": str(existing)})
        existing.write_text("CORRUPTED_BY_FAILED_STEP", encoding="utf-8")

        tx.snapshot_for_tool("2", "write_file", {"path": str(created)})
        created.write_text("TEMP_JUNK", encoding="utf-8")

        report = tx.rollback()
        assert report["success"] is True
        assert report["undone"] == 2
        assert tx.state == TxState.ROLLED_BACK
        assert existing.read_text(encoding="utf-8") == "ORIGINAL_STATE_V1"
        assert not created.exists()


def test_transactional_ledger_commit_clears_stack() -> None:
    from control.transactional_ledger import TransactionalLedger, TxState

    tx = TransactionalLedger("tx_unit_2")
    tx.push_compensator("1", "custom", "noop", lambda: True)
    assert tx.depth == 1
    tx.commit()
    assert tx.depth == 0
    assert tx.state == TxState.COMMITTED


def test_trajectory_crystallizer_prunes_lifts_and_binds() -> None:
    from control.trajectory_crystallizer import TrajectoryCrystallizer

    cryst = TrajectoryCrystallizer()
    traces = [
        SimpleNamespace(success=False, tool="click_target", args={"label": "Wrong"}),
        SimpleNamespace(success=True, tool="screen_inspect", args={}),
        SimpleNamespace(success=True, tool="browser_open", args={"url": "https://docs.python.org/3/"}),
        SimpleNamespace(success=True, tool="write_file", args={"path": "C:\\temp\\notes.md", "content": "ok"}),
        SimpleNamespace(success=True, tool="verify_screen", args={}),
    ]
    skill = cryst.crystallize_trace("Save https://docs.python.org/3/ notes to C:\\temp\\notes.md", traces, persist=False)
    assert skill is not None
    # Failed step + pure inspection steps pruned -> only browser_open & write_file remain
    assert [s["tool"] for s in skill.steps] == ["browser_open", "write_file"]
    assert "target_url" in skill.param_schema
    assert "target_file" in skill.param_schema

    bound = skill.bind({"target_url": "https://example.org", "target_file": "D:\\out.md"})
    assert bound[0]["args"]["url"] == "https://example.org"
    assert bound[1]["args"]["path"] == "D:\\out.md"


def test_trajectory_crystallizer_rejects_short_or_unsafe_python() -> None:
    from control.trajectory_crystallizer import TrajectoryCrystallizer

    cryst = TrajectoryCrystallizer()
    assert cryst.crystallize_trace("short", [SimpleNamespace(success=True, tool="read_file", args={})], persist=False) is None

    unsafe_traces = [
        SimpleNamespace(success=True, tool="run_python", args={"code": "import os; os.system('calc')"}),
        SimpleNamespace(success=True, tool="write_file", args={"path": "a.txt"}),
        SimpleNamespace(success=True, tool="read_file", args={"path": "a.txt"}),
    ]
    assert cryst.crystallize_trace("bad macro", unsafe_traces, persist=False) is None


def test_som_coordinate_drift_self_healing() -> None:
    from automation.vision_som import VisionSoMEngine, SoMMark

    som = VisionSoMEngine()
    healed_mark = SoMMark(mark_id=7, rect=(780, 580, 90, 30), center=(825, 595), label="Save Project", source="uia", confidence=1.0)
    with patch("automation.win_uia.win_uia.element_from_point", return_value={"name": "Cancel Button"}), \
         patch.object(som, "ground_screen", return_value=[healed_mark]), \
         patch("automation.ui_spatial_cache.UISpatialCache.record") as mock_rec:
        nx, ny, src = som._heal_drifted_target("code.exe", "Save Project", 100, 100, (0, 0, 1920, 1080))

    assert (nx, ny) == (825, 595)
    assert src == "spatial_cache_healed"
    mock_rec.assert_called_once()


# ---------------------------------------------------------------------------
# Pillar 5: BlenderTelemetryBridge, GeometricPreCritic & 2x2 WebP Critic
# ---------------------------------------------------------------------------
def test_geometric_pre_critic_detects_overlap_floating_clip_and_clean() -> None:
    from agent.blender_visual_critic import BLENDER_TELEMETRY_DTYPE, GeometricPreCritic

    bad = np.zeros((), dtype=BLENDER_TELEMETRY_DTYPE)
    bad["obj_count"] = 2
    bad["non_manifold_edges"] = 4
    bad["inverted_normals"] = 2
    bad["camera_clipped"] = 1
    bad["min_z"] = 0.85
    bad["aabb_mins"][0] = (0.0, 0.0, 0.85)
    bad["aabb_maxs"][0] = (2.0, 2.0, 2.85)
    bad["aabb_mins"][1] = (0.2, 0.2, 0.85)
    bad["aabb_maxs"][1] = (2.2, 2.2, 2.85)

    rep = GeometricPreCritic.evaluate(bad)
    assert rep.passed is False
    assert rep.aabb_overlap_ratio > 0.25
    assert rep.floating_z_delta > 0.15
    assert rep.camera_clipped is True
    assert rep.non_manifold_edges == 4
    assert rep.inverted_normals == 2

    clean = np.zeros((), dtype=BLENDER_TELEMETRY_DTYPE)
    clean["obj_count"] = 2
    clean["min_z"] = 0.0
    clean["aabb_mins"][0] = (0.0, 0.0, 0.0)
    clean["aabb_maxs"][0] = (1.0, 1.0, 1.0)
    clean["aabb_mins"][1] = (3.0, 0.0, 0.0)
    clean["aabb_maxs"][1] = (4.0, 1.0, 1.0)
    assert GeometricPreCritic.evaluate(clean).passed is True


def test_blender_telemetry_bridge_and_2x2_webp_composer() -> None:
    from agent.blender_visual_critic import BlenderTelemetryBridge, BlenderVisualCritic

    shm_name = f"test_blnd_{os.getpid()}_{time.perf_counter_ns() % 100000}"
    bridge = BlenderTelemetryBridge(shm_name=shm_name, create=True)
    try:
        seq = bridge.publish_scene_stats(
            aabbs=[((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)), ((2.0, 0.0, 0.0), (3.0, 1.0, 1.0))],
            non_manifold_edges=1,
            camera_clipped=True,
        )
        assert seq > 0
        row = bridge.read_latest_stats()
        assert row is not None and int(row["obj_count"]) == 2
        assert int(row["camera_clipped"]) == 1
    finally:
        bridge.close()

    quads = [np.full((64, 64, 3), fill_value=c * 50, dtype=np.uint8) for c in range(1, 5)]
    webp = BlenderVisualCritic.compose_2x2_viewport_webp(quads, size_each=64)
    assert webp is not None and webp[:4] == b"RIFF" and b"WEBP" in webp[:16]


def test_blender_visual_critic_loop_honors_parentheses_and_applies_patch() -> None:
    from agent.blender_visual_critic import BlenderVisualCritic, BlenderTelemetryBridge

    shm_name = f"test_crit_{os.getpid()}_{time.perf_counter_ns() % 100000}"
    bridge = BlenderTelemetryBridge(shm_name=shm_name, create=True)
    try:
        bridge.publish_scene_stats(
            aabbs=[((0.0, 0.0, 1.2), (1.0, 1.0, 2.2))],
        )
        critic = BlenderVisualCritic(telemetry_bridge=bridge)
        with patch("brain.model_arbitrator.model_arbitrator.generate", return_value=SimpleNamespace(text="APPROVED bpy.context note")):
            res = critic.critique_and_repair("ground cube", allow_vlm=True)
        # Operator precedence fix ensures APPROVED + 'bpy.' in text does NOT count as a patch!
        assert res["patch_code"] == ""
    finally:
        bridge.close()


# ---------------------------------------------------------------------------
# Pillar 6: Zero-VRAM Software-Rasterized TopologicalHudWidget
# ---------------------------------------------------------------------------
def test_topological_hud_widget_software_rasterizer_speed_and_themes() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from ui.topological_hud_widget import TopologicalHudWidget

    app = QApplication.instance() or QApplication([])
    assert app is not None

    w_gold = TopologicalHudWidget(theme="gold")
    w_pink = TopologicalHudWidget(theme="pink")
    try:
        w_gold.update_telemetry(speculative_active=True, sentinel_active=True, dag_count=4, wave_ratio=0.75)
        t0 = time.perf_counter_ns()
        for _ in range(30):
            w_gold.advance_frame()
        avg_ms = ((time.perf_counter_ns() - t0) / 1_000_000.0) / 30.0
        assert avg_ms < 5.0  # Typically <0.25ms per frame on Ryzen 7
        # Theme separation verified directly on BGRA buffer corner border
        assert tuple(w_gold._pixels[0, 0]) != tuple(w_pink._pixels[0, 0])
        assert int(w_gold._pixels[-8, 20, 1]) == 255  # Active DAG green bar pixel populated
    finally:
        w_gold.close()
        w_pink.close()


def test_hardware_and_state_store_invariants_preserved() -> None:
    assert state_store.snapshot().brain.speculative_wave_active in (True, False)
    from security.prompt_injection_shield import prompt_injection_shield

    assert prompt_injection_shield is not None


# ---------------------------------------------------------------------------
# Integration & Edge-Case Coverage Across All 6 Pillars
# ---------------------------------------------------------------------------
def test_streaming_json_fsm_skips_nested_objects_before_spoken_response() -> None:
    from brain.streaming_json_fsm import StreamingJsonFSM

    clauses: list[str] = []
    payload = (
        '{"meta":{"nested":[1,2,{"a":"b"}]},"enabled":true,'
        '"spoken_response":"Nested metadata skipped, line two.\\nDone.",'
        '"dag_nodes":[]}'
    )
    fsm = StreamingJsonFSM(on_clause=clauses.append)
    fsm.feed(payload)
    res = fsm.finish()
    assert "Nested metadata skipped," in clauses[0]
    assert "line two. Done." in res["spoken_response"]


def test_shm_seqlock_empty_read_returns_zero_none() -> None:
    dt = np.dtype([("val", "<i4")])
    shm_name = f"test_empty_{os.getpid()}_{time.perf_counter_ns() % 100000}"
    b = ShmSeqLockBridge(shm_name, capacity=4, row_dtype=dt, create=True)
    try:
        seq, row = b.read_latest()
        assert seq == 0 and row is None
        s2, cnt, arr = b.read_ring_snapshot()
        assert s2 == 0 and cnt == 0 and len(arr) == 0
    finally:
        b.close(unlink=True)


def test_transactional_ledger_move_and_copy_rollback() -> None:
    from control.transactional_ledger import TransactionalLedger

    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "alpha.txt"
        dst_move = Path(tmp) / "beta.txt"
        dst_copy = Path(tmp) / "copy.txt"
        src.write_text("MOVE_ME", encoding="utf-8")

        tx = TransactionalLedger("tx_movecopy")
        tx.snapshot_for_tool("1", "file_manage", {"action": "move", "path": str(src), "dest": str(dst_move)})
        src.rename(dst_move)

        tx.snapshot_for_tool("2", "file_manage", {"action": "copy", "path": str(dst_move), "dest": str(dst_copy)})
        dst_copy.write_text("MOVE_ME", encoding="utf-8")

        rep = tx.rollback()
        assert rep["success"] is True
        assert src.exists() and src.read_text(encoding="utf-8") == "MOVE_ME"
        assert not dst_move.exists()
        assert not dst_copy.exists()


def test_proactive_sentinel_valid_json_and_missing_path() -> None:
    from agent.proactive_sentinel import ProactiveSentinel

    sentinel = ProactiveSentinel(base_cooldown_sec=0.0)
    with patch("core.hardware_governor.hardware_governor.is_fullscreen_game_active", return_value=False):
        r1 = sentinel.inspect_clipboard_event('{"service": "ultron", "status": "ok"}', active_title="Notes")
        assert r1 is not None and r1["pattern"] == "clipboard_json"
        r2 = sentinel.inspect_clipboard_event(r"C:\projects\ultron\missing_file.py", active_title="Notes")
        assert r2 is not None and r2["pattern"] == "clipboard_broken_path"


def test_omega_cortex_think_streaming_emits_clauses_and_wave0() -> None:
    from brain.cognitive_cortex import OmegaCortex

    cortex = OmegaCortex()
    chunks = [
        '{"thought_trace":"check sys",',
        '"spoken_response":"Checking telemetry now, standing by.",',
        '"dag_nodes":[{"step_id":1,"tool_name":"system_telemetry","args":{},"depends_on":[]}]}',
    ]
    clauses: list[str] = []
    wave0: list[dict] = []

    with patch("brain.model_arbitrator.model_arbitrator.stream_generate", return_value=iter(chunks)):
        plan = cortex.think_streaming(
            "check system",
            on_clause=clauses.append,
            on_wave0_node=wave0.append,
            use_cache=False,
        )

    assert plan is not None
    assert any("Checking telemetry now," in c for c in clauses)
    assert [w["tool_name"] for w in wave0] == ["system_telemetry"]


def test_react_engine_rollback_on_failure_and_crystallize_on_3step_success() -> None:
    from brain.react_engine import AutonomousReActEngine

    eng = AutonomousReActEngine()
    decisions = iter([
        {"phase": "PLAN", "thought": "s1", "tool": "write_file", "args": {"path": "tmp_x.txt"}, "done": False},
        {"phase": "EXEC", "thought": "s2", "tool": "run_python", "args": {"code": "print(1)"}, "done": False},
        {"phase": "VERIFY", "thought": "s3", "tool": "read_file", "args": {"path": "tmp_x.txt"}, "done": True, "final_answer": "Done."},
    ])
    with patch.object(eng, "_extract_json", side_effect=lambda _t: next(decisions)), \
         patch("brain.model_arbitrator.model_arbitrator.generate", return_value=SimpleNamespace(provider="groq", text="{}")), \
         patch("brain.react_engine.execute_os_tool", return_value={"success": True, "message": "ok"}), \
         patch("control.trajectory_crystallizer.trajectory_crystallizer.crystallize_trace") as mock_cryst:
        res = eng.run("write and verify tmp_x.txt", use_vision=False)

    assert res.success is True and res.iterations == 3
    mock_cryst.assert_called_once()


def test_react_engine_triggers_rollback_when_iterations_fail() -> None:
    from brain.react_engine import AutonomousReActEngine

    eng = AutonomousReActEngine()
    with patch("brain.react_engine.execute_os_tool", return_value={"success": False, "message": "boom"}), \
         patch("control.transactional_ledger.TransactionalLedger.rollback") as mock_rb:
        res = eng.run("do something failing", max_iterations=1, allow_llm=False, use_vision=False)

    assert res.success is False
    mock_rb.assert_called_once()


def test_dag_executor_triggers_tx_rollback_on_node_failure() -> None:
    import asyncio
    from brain.executor import KahnDAGExecutor, DAGNode, ToolName, UltronExecutionPlan

    ex = KahnDAGExecutor()
    plan = UltronExecutionPlan(
        thought_trace="fail test",
        spoken_response="ok",
        dag_nodes=[DAGNode(step_id=1, tool_name=ToolName.SCREEN_READ_OR_SUMMARIZE, args={}, depends_on=[])],
    )
    with patch.dict(ex._tool_handlers, {ToolName.SCREEN_READ_OR_SUMMARIZE: lambda _a: {"success": False, "message": "fail"}}), \
         patch("control.transactional_ledger.TransactionalLedger.rollback") as mock_rb:
        rep = asyncio.run(ex.execute_plan_async(plan))

    assert rep.success is False
    mock_rb.assert_called_once()


def test_omni_orchestrator_executes_staged_proactive_confirmation() -> None:
    from agent.omni_orchestrator import omni_orchestrator
    from agent.omni_orchestrator import ExecutionResult

    state_store.update_brain(staged_proactive_action={"pattern": "terminal_crash", "action_prompt": "Fix app.py line 10"})
    try:
        with patch.object(omni_orchestrator, "_try_execute_omega_pipeline", return_value=ExecutionResult(success=True, message="Patched, Ishu.")):
            res = omni_orchestrator.execute_directive("yes")
        assert res.success is True and "Patched" in res.message
        assert state_store.snapshot().brain.staged_proactive_action is None
    finally:
        state_store.update_brain(staged_proactive_action=None)


def test_vision_som_records_failed_click_onto_sentinel() -> None:
    from automation.vision_som import VisionSoMEngine

    som = VisionSoMEngine()
    with patch.object(som, "resolve_live_target", return_value=None), \
         patch("automation.ui_spatial_cache.UISpatialCache.resolve", return_value=None), \
         patch("agent.proactive_sentinel.proactive_sentinel.record_ui_click_attempt") as mock_rec:
        res = som.click_live_target("MissingButton", fallback_on_demand=False)

    assert res["success"] is False
    mock_rec.assert_called_once()


def test_gesture_controller_publishes_6dof_event_on_orbit_3d() -> None:
    from vision_gesture.gesture_controller import GestureControllerManager
    from vision_gesture.gesture_fsm import GestureFrameOutput, GestureStateEnum

    mgr = GestureControllerManager()
    out = GestureFrameOutput(
        state=GestureStateEnum.ORBIT_3D,
        cursor_xy=(0.5, 0.5),
        click_xy=None,
        pinch_ratio=0.1,
        event="orbit",
    )
    published: list[dict] = []
    event_bus.subscribe("blender/gesture_6dof", lambda ev: published.append(ev.payload))
    with patch("automation.win32_input.win32_input.get_screen_size", return_value=(1920, 1080)), \
         patch("automation.win32_input.win32_input.move_mouse_abs", return_value=True):
        mgr.handle_frame_output(out)
    time.sleep(0.05)
    assert any(p.get("state") == GestureStateEnum.ORBIT_3D.value for p in published)


def test_blender_3d_engine_visual_critic_bounded_2_passes() -> None:
    from agent.blender_3d_engine import Blender3DEngine

    eng = Blender3DEngine()
    with patch("agent.blender_visual_critic.blender_visual_critic.critique_and_repair", return_value={"passed": False, "patch_code": "import bpy\nbpy.ops.wm.redraw_timer()"}) as mock_crit, \
         patch("control.blender_controller.blender_controller.execute_bpy_script", return_value=(True, "ok", {})) as mock_exec:
        count = eng._run_visual_critic_loop("fix cube", max_passes=2)

    assert count == 2
    assert mock_crit.call_count == 2
    assert mock_exec.call_count == 2


def test_blender_bpy_timer_hook_snippet_valid() -> None:
    from agent.blender_visual_critic import BlenderTelemetryBridge

    snippet = BlenderTelemetryBridge.build_bpy_timer_hook_snippet("test_shm")
    assert "bpy.app.timers.register" in snippet
    assert "test_shm" in snippet

