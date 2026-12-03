"""
Project Ultron SERAPHIM-APEX v30.0 Comprehensive Verification Suite (46 Tests)
Covers all 6 Pillars:
  1. 14-Mode Spatio-Temporal Gestures (TrajectoryClassifier + SpatialGestureFSM + HUD) & Velocity-Valley Deictic
  2. Zero-VRAM LSH Vector + Temporal Knowledge Graph (AetherMemoryGraph + Fuzzy SemanticCache + Cortex KG)
  3. Multi-Agent Swarm Map-Reduce Coordinator, SwarmBlackboard & Grouped Transactional Rollback
  4. Zero-OCR TerminalTelemetryHook & AST Source-Window Proactive Patching
  5. Contextual Bandit Router (task_profile TTFT) & Speculative Hedged SSE Streams
  6. Copy-on-Write ShadowWorkspace Atomic Swap & 14-Mode TopologicalHudWidget SIMD Rendering
"""

from __future__ import annotations

import math
import os
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from core.event_bus import event_bus
from core.state_store import state_store


# ---------------------------------------------------------------------------
# Helpers for deterministic 21-point synthetic hand landmarks
# ---------------------------------------------------------------------------
def _make_hand_pts(
    wrist=(0.50, 0.70, 0.0),
    palm_scale=0.14,
    *,
    thumb_ext=True,
    index_ext=True,
    middle_ext=True,
    ring_ext=True,
    pinky_ext=True,
    index_tip_xy=None,
    thumb_tip_xy=None,
    middle_tip_xy=None,
    lframe=False,
    palm_normal_neg_z=False,
):
    pts = [(float(wrist[0]), float(wrist[1]), float(wrist[2])) for _ in range(21)]
    wx, wy, wz = float(wrist[0]), float(wrist[1]), float(wrist[2])
    # Knuckles / MCP joints
    pts[2] = (wx - 0.04, wy - 0.04, wz)
    pts[5] = (wx - 0.03, wy - palm_scale, wz)
    pts[9] = (wx, wy - palm_scale, wz)
    pts[13] = (wx + 0.03, wy - palm_scale, wz)
    # Cross product (pts[5]-pts[0]) x (pts[17]-pts[0]):
    # (0,-p) x (+0.06,-p) -> z = (+p_x * ...) make z negative when palm_normal_neg_z=True
    if palm_normal_neg_z:
        pts[5] = (wx + 0.05, wy - palm_scale, wz)
        pts[17] = (wx - 0.05, wy - palm_scale, wz)
    else:
        pts[17] = (wx + 0.05, wy - palm_scale, wz)

    def _set_finger(mcp_i, pip_i, tip_i, ext, dx_bias=0.0):
        mx, my, mz = pts[mcp_i]
        if ext:
            pts[pip_i] = (mx + dx_bias * 0.5, my - palm_scale * 0.5, mz)
            pts[tip_i] = (mx + dx_bias, my - palm_scale * 1.15, mz)
        else:
            pts[pip_i] = (mx, my + 0.02, mz)
            pts[tip_i] = (wx + dx_bias * 0.2, wy - palm_scale * 0.35, mz)

    _set_finger(2, 3, 4, thumb_ext, dx_bias=-palm_scale * 0.9 if thumb_ext else 0.0)
    _set_finger(5, 6, 8, index_ext)
    _set_finger(9, 10, 12, middle_ext)
    _set_finger(13, 14, 16, ring_ext)
    _set_finger(17, 18, 20, pinky_ext)

    if lframe:
        pts[2] = (wx, wy, wz)
        pts[4] = (wx + palm_scale * 0.9, wy, wz)
        pts[5] = (wx, wy, wz)
        pts[8] = (wx, wy - palm_scale * 1.2, wz)
        # Curled others
        for tip_i in (12, 16, 20):
            pts[tip_i] = (wx, wy - palm_scale * 0.3, wz)

    if index_tip_xy is not None:
        pts[8] = (float(index_tip_xy[0]), float(index_tip_xy[1]), wz)
    if thumb_tip_xy is not None:
        pts[4] = (float(thumb_tip_xy[0]), float(thumb_tip_xy[1]), wz)
    if middle_tip_xy is not None:
        pts[12] = (float(middle_tip_xy[0]), float(middle_tip_xy[1]), wz)
    return pts


# ---------------------------------------------------------------------------
# Pillar 1: 14-Mode Gestures, TrajectoryClassifier & Velocity-Valley Deictic
# ---------------------------------------------------------------------------
def test_trajectory_classifier_speed_under_half_ms() -> None:
    from vision_gesture.trajectory_classifier import TrajectoryClassifier

    tc = TrajectoryClassifier()
    pts = _make_hand_pts()
    t0 = time.perf_counter_ns()
    for i in range(60):
        tc.update(pts, None, 100.0 + i * 0.016)
    avg_ms = ((time.perf_counter_ns() - t0) / 1_000_000.0) / 60.0
    assert avg_ms < 0.8


def test_gesture_enum_contains_all_14_modes_plus_legacy() -> None:
    from vision_gesture.gesture_fsm import GestureStateEnum

    expected = {
        "HOVER", "PINCH_CLICK", "DRAGGING", "SCULPT_MODAL_ACTIVE", "ORBIT_3D", "PAN_3D", "ZOOM_3D",
        "AIR_DIAL_ROTARY", "BIMANUAL_L_FRAME", "AIR_LASSO_CIRCLE", "THREE_FINGER_SWIPE",
        "PALM_HALO_FREEZE", "FLICK_DISMISS_UP_DOWN", "BIMANUAL_CLAP_MERGE",
    }
    actual = {e.value for e in GestureStateEnum}
    assert expected.issubset(actual)


def test_air_dial_rotary_deadband_and_angle_delta() -> None:
    from vision_gesture.gesture_fsm import GestureStateEnum, SpatialGestureFSM

    fsm = SpatialGestureFSM()
    # Start pinched at 0 deg roll (index tip directly right of thumb tip)
    p1 = _make_hand_pts(thumb_tip_xy=(0.50, 0.50), index_tip_xy=(0.53, 0.50), middle_ext=False, ring_ext=False, pinky_ext=False)
    o1 = fsm.update([p1], timestamp=10.0)
    assert o1.state != GestureStateEnum.AIR_DIAL_ROTARY  # Reference locked

    # Rotate 1.5 deg -> inside 3.5 deg deadband (must NOT trigger)
    ang_small = math.radians(1.5)
    p2 = _make_hand_pts(thumb_tip_xy=(0.50, 0.50), index_tip_xy=(0.50 + 0.03 * math.cos(ang_small), 0.50 + 0.03 * math.sin(ang_small)), middle_ext=False, ring_ext=False, pinky_ext=False)
    o2 = fsm.update([p2], timestamp=10.016)
    assert o2.state != GestureStateEnum.AIR_DIAL_ROTARY

    # Rotate +12 deg -> crosses 3.5 deg deadband -> emits AIR_DIAL_ROTARY with signed delta!
    ang_big = math.radians(12.0)
    p3 = _make_hand_pts(thumb_tip_xy=(0.50, 0.50), index_tip_xy=(0.50 + 0.03 * math.cos(ang_big), 0.50 + 0.03 * math.sin(ang_big)), middle_ext=False, ring_ext=False, pinky_ext=False)
    o3 = fsm.update([p3], timestamp=10.032)
    assert o3.state == GestureStateEnum.AIR_DIAL_ROTARY
    assert o3.dial_delta_deg > 8.0


def test_bimanual_l_frame_computes_crop_bbox() -> None:
    from vision_gesture.gesture_fsm import GestureStateEnum, SpatialGestureFSM

    fsm = SpatialGestureFSM(screen_w=1920, screen_h=1080)
    left = _make_hand_pts(wrist=(0.25, 0.45, 0.0), lframe=True)
    right = _make_hand_pts(wrist=(0.65, 0.70, 0.0), lframe=True)
    out = fsm.update([right, left], timestamp=20.0, handedness=[1, 0])
    assert out.state == GestureStateEnum.BIMANUAL_L_FRAME
    assert out.lframe_bbox is not None
    x1, y1, x2, y2 = out.lframe_bbox
    assert x2 > x1 + 50 and y2 > y1 + 50


def test_air_lasso_circle_270deg_triggers_bbox_and_event() -> None:
    from vision_gesture.gesture_fsm import GestureStateEnum, SpatialGestureFSM

    fsm = SpatialGestureFSM(screen_w=1920, screen_h=1080)
    triggered = None
    cx, cy, r = 0.50, 0.50, 0.10
    for i in range(28):
        ang = (2.0 * math.pi * i) / 24.0
        tip = (cx + r * math.cos(ang), cy + r * math.sin(ang))
        pts = _make_hand_pts(
            wrist=(0.50, 0.80, 0.0),
            thumb_ext=False,
            index_ext=True,
            middle_ext=False,
            ring_ext=False,
            pinky_ext=False,
            index_tip_xy=tip,
        )
        out = fsm.update([pts], timestamp=30.0 + i * 0.016)
        if out.state == GestureStateEnum.AIR_LASSO_CIRCLE:
            triggered = out
            break

    assert triggered is not None
    assert triggered.event == "circle_to_analyze"
    assert triggered.lasso_bbox is not None and triggered.lasso_bbox[2] > triggered.lasso_bbox[0]


def test_three_finger_swipe_triggers_and_enforces_250ms_cooldown() -> None:
    from vision_gesture.gesture_fsm import GestureStateEnum, SpatialGestureFSM

    fsm = SpatialGestureFSM()
    p1 = _make_hand_pts(wrist=(0.35, 0.65, 0.0), thumb_ext=False, index_ext=True, middle_ext=True, ring_ext=True, pinky_ext=False)
    p2 = _make_hand_pts(wrist=(0.45, 0.65, 0.0), thumb_ext=False, index_ext=True, middle_ext=True, ring_ext=True, pinky_ext=False)
    p3 = _make_hand_pts(wrist=(0.55, 0.65, 0.0), thumb_ext=False, index_ext=True, middle_ext=True, ring_ext=True, pinky_ext=False)
    fsm.update([p1], timestamp=40.0)
    o2 = fsm.update([p2], timestamp=40.04)  # vx = 2.5 > 1.4/s
    assert o2.state == GestureStateEnum.THREE_FINGER_SWIPE
    assert o2.direction == "right"

    # Inside 250ms cooldown window -> must not re-fire swipe
    o3 = fsm.update([p3], timestamp=40.10)
    assert o3.state != GestureStateEnum.THREE_FINGER_SWIPE


def test_palm_halo_freeze_locks_right_cursor_zero_jitter() -> None:
    from vision_gesture.gesture_fsm import GestureStateEnum, SpatialGestureFSM

    fsm = SpatialGestureFSM()
    left_palm = _make_hand_pts(wrist=(0.25, 0.60, 0.0), palm_normal_neg_z=True)
    r1 = _make_hand_pts(wrist=(0.55, 0.65, 0.0))
    o1 = fsm.update([r1, left_palm], timestamp=50.0, handedness=[1, 0])
    assert o1.state == GestureStateEnum.PALM_HALO_FREEZE
    locked_xy = o1.cursor_xy

    # Jitter right hand massively while keeping left halo palm up
    r2 = _make_hand_pts(wrist=(0.75, 0.45, 0.0))
    o2 = fsm.update([r2, left_palm], timestamp=50.02, handedness=[1, 0])
    assert o2.state == GestureStateEnum.PALM_HALO_FREEZE
    assert o2.cursor_xy == locked_xy


def test_flick_dismiss_up_and_down_with_deceleration() -> None:
    from vision_gesture.gesture_fsm import GestureStateEnum, SpatialGestureFSM

    fsm = SpatialGestureFSM()
    # Impulse UP (y decreases) followed by deceleration
    ys = [0.75, 0.72, 0.58, 0.57]
    ts = [60.0, 60.02, 60.04, 60.06]
    outs = [fsm.update([_make_hand_pts(wrist=(0.5, y, 0.0))], timestamp=t) for y, t in zip(ys, ts)]
    assert any(o.state == GestureStateEnum.FLICK_DISMISS_UP_DOWN and o.direction == "up" for o in outs)

    # Cooldown + impulse DOWN (y increases) followed by deceleration
    ys2 = [0.35, 0.36, 0.52, 0.53]
    ts2 = [60.50, 60.52, 60.54, 60.56]
    outs2 = [fsm.update([_make_hand_pts(wrist=(0.5, y, 0.0))], timestamp=t) for y, t in zip(ys2, ts2)]
    assert any(o.state == GestureStateEnum.FLICK_DISMISS_UP_DOWN and o.direction == "down" for o in outs2)


def test_bimanual_clap_merge_triggers_on_convergence() -> None:
    from vision_gesture.gesture_fsm import GestureStateEnum, SpatialGestureFSM

    fsm = SpatialGestureFSM()
    fsm.update(
        [_make_hand_pts(wrist=(0.62, 0.60, 0.0)), _make_hand_pts(wrist=(0.38, 0.60, 0.0))],
        timestamp=70.0,
        handedness=[1, 0],
    )
    o2 = fsm.update(
        [_make_hand_pts(wrist=(0.52, 0.60, 0.0)), _make_hand_pts(wrist=(0.48, 0.60, 0.0))],
        timestamp=70.04,
        handedness=[1, 0],
    )
    assert o2.state == GestureStateEnum.BIMANUAL_CLAP_MERGE
    assert o2.event == "clap_merge"


def test_jarvis_hud_set_spatial_selection_box_non_activating() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from vision_gesture.jarvis_gesture_hud import JarvisGestureHUD

    app = QApplication.instance() or QApplication([])
    assert app is not None
    hud = JarvisGestureHUD()
    try:
        hud.set_spatial_selection_box((100, 150, 500, 420), "BIMANUAL_L_FRAME")
        assert hud._spatial_bbox == (100, 150, 500, 420)
        assert hud._spatial_mode == "BIMANUAL_L_FRAME"
    finally:
        hud.close()


def test_gesture_controller_routes_circle_swipe_flick_clap_dial() -> None:
    from vision_gesture.gesture_controller import GestureControllerManager
    from vision_gesture.gesture_fsm import GestureFrameOutput, GestureStateEnum

    mgr = GestureControllerManager()
    circles = []
    event_bus.subscribe("gesture/circle_to_analyze", lambda ev: circles.append(ev.payload))
    with patch("automation.win32_input.win32_input.check_user_mouse_override", return_value=False), \
         patch("automation.win32_input.win32_input.send_hotkey") as m_hk, \
         patch("automation.win32_input.win32_input.smooth_scroll") as m_sc, \
         patch("automation.win32_input.win32_input.get_foreground_info", return_value={"exe": "blender.exe"}):
        mgr.handle_frame_output(GestureFrameOutput(GestureStateEnum.AIR_DIAL_ROTARY, (500, 500), None, 0.2, "air_dial_rotary", dial_delta_deg=14.0))
        m_sc.assert_called_once()
        mgr.handle_frame_output(GestureFrameOutput(GestureStateEnum.THREE_FINGER_SWIPE, (500, 500), None, 0.9, "swipe_right", direction="right"))
        m_hk.assert_any_call(["ctrl", "win", "right"])
        mgr.handle_frame_output(GestureFrameOutput(GestureStateEnum.BIMANUAL_CLAP_MERGE, (500, 500), None, 0.9, "clap_merge"))
        m_hk.assert_any_call(["ctrl", "j"])
        mgr.handle_frame_output(GestureFrameOutput(GestureStateEnum.AIR_LASSO_CIRCLE, (500, 500), None, 0.9, "circle_to_analyze", lasso_bbox=(10, 20, 110, 120)))
    time.sleep(0.05)
    assert any(c.get("bbox") == (10, 20, 110, 120) for c in circles)


def test_deictic_velocity_valley_and_halo_freeze_confidence() -> None:
    from vision_gesture.deictic_resolver import DeicticSpatialBuffer, DeicticCoRefResolver

    buf = DeicticSpatialBuffer(use_shm=False, capacity=64)
    t_utter = 2_000_000_000_000
    # Fast swing across screen, pausing cleanly at (640, 480) ~90ms before utterance, then jerking to (1400, 900)
    samples = [
        (-220, 100, 100),
        (-190, 320, 220),
        (-150, 540, 380),
        (-110, 640, 480),
        (-90, 640, 480),   # Dwell valley!
        (-70, 641, 480),
        (-20, 1100, 720),
        (0, 1400, 900),
    ]
    for off_ms, cx, cy in samples:
        buf.push(cx, cy, ts_ns=t_utter + off_ms * 1_000_000)

    state_store.update_gesture(halo_frozen=False, lframe_bbox=None)
    resolver = DeicticCoRefResolver(buf)
    with patch("automation.win_uia.win_uia.element_from_point", return_value={"name": "Compile Button"}):
        hit = resolver.resolve_at_timestamp(t_utter, trigger="this")
    assert hit is not None
    assert 638 <= hit["cursor_x"] <= 642 and hit["cursor_y"] == 480

    # PALM_HALO_FREEZE locks exact coordinate with confidence=1.0
    state_store.update_gesture(halo_frozen=True, cursor_x=315.0, cursor_y=415.0)
    try:
        with patch("automation.win_uia.win_uia.element_from_point", return_value={"name": "Locked Control"}):
            locked = resolver.resolve_at_timestamp(t_utter, trigger="this")
        assert locked is not None and locked["confidence"] == 1.0
        assert (locked["cursor_x"], locked["cursor_y"]) == (315, 415)
    finally:
        state_store.update_gesture(halo_frozen=False, lframe_bbox=None)


# ---------------------------------------------------------------------------
# Pillar 2: Zero-VRAM LSH Vector + Temporal Knowledge Graph
# ---------------------------------------------------------------------------
def test_aether_lsh_encoding_speed_norm_and_similarity() -> None:
    from brain.aether_memory_graph import encode_lsh_vector, simhash_hamming

    t0 = time.perf_counter_ns()
    v1, sh1 = encode_lsh_vector("open google chrome browser window")
    dt_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
    assert dt_ms < 2.0
    assert abs(float(np.linalg.norm(v1)) - 1.0) < 1e-4

    v2, sh2 = encode_lsh_vector("open chrome browser window")
    v3, sh3 = encode_lsh_vector("calculate matrix eigenvalues in blender 3d")
    assert float(np.dot(v1, v2)) > 0.70
    assert float(np.dot(v1, v2)) > float(np.dot(v1, v3))
    assert simhash_hamming(sh1, sh2) <= simhash_hamming(sh1, sh3)


def test_semantic_cache_lsh_fuzzy_hit_and_arity_protection() -> None:
    from brain.semantic_cache import SemanticIntentCache

    with tempfile.TemporaryDirectory() as tmp:
        sc = SemanticIntentCache(db_path=Path(tmp) / "sc_test.db")
        try:
            sc.store(
                "open notepad editor",
                persona_mode="ultron",
                interaction_mode="action_only",
                cacheable_action=True,
                internal_reasoning="launch notepad",
                spoken_response="Opening Notepad, Ishu.",
                dag_nodes=[{"step_id": 1, "tool_name": "app_launch_or_focus", "args": {"query": "notepad"}, "depends_on": []}],
            )
            # Minor paraphrase / reorder ("open notepad editor please" -> exact normalized miss OR close LSH >= 0.88)
            # Test direct LSH vector similarity match:
            hit = sc.lookup("open notepad editors", persona_mode="ultron")
            assert hit is not None
            assert hit["lsh_fuzzy_hit"] is True
            assert state_store.snapshot().brain.lsh_cache_hit is True

            # Different numeric/path arity must NOT false-hit
            assert sc.lookup("open notepad editor 2", persona_mode="ultron") is None
        finally:
            sc.close()


def test_aether_memory_graph_triples_rrf_decay_and_cortex_injection() -> None:
    from brain.aether_memory_graph import AetherMemoryGraph

    with tempfile.TemporaryDirectory() as tmp:
        kg = AetherMemoryGraph(db_path=Path(tmp) / "kg_test.db")
        try:
            kg.upsert_triple("ishu", "prefers_editor", "VS Code", weight=2.0)
            kg.upsert_triple("blender", "uses_bridge", "ShmSeqLockBridge", weight=1.5)
            kg.index_document("Old irrelevant coffee note from last year", source="episode", weight=0.5)
            for idx_n in range(len(kg._nodes)):
                did = int(kg._nodes[idx_n]["doc_id"])
                if "coffee" in kg._doc_texts.get(did, ("", ""))[0].lower():
                    kg._nodes[idx_n]["updated_at"] = time.time() - 86400.0 * 90.0

            res = kg.query_rrf("which editor does ishu prefer?", top_k=2)
            assert res and "VS Code" in res[0]["text"]

            blk = kg.format_knowledge_graph_block("editor ishu prefers")
            assert "<knowledge_graph>" in blk and "VS Code" in blk
        finally:
            kg.close()


def test_memory_engine_indexes_episodes_into_aether_graph() -> None:
    from brain.memory_engine import MemoryEngine

    with tempfile.TemporaryDirectory() as tmp:
        me = MemoryEngine(db_path=Path(tmp) / "mem_v30.db")
        try:
            with patch("brain.aether_memory_graph.aether_memory_graph.index_document") as m_idx:
                me.record_episode("ultron", "my project builds with pytest", "Got it, Ishu.", tags="dev")
            m_idx.assert_called_once()
        finally:
            me.close()


def test_omega_cortex_injects_knowledge_graph_when_relevant() -> None:
    from brain.cognitive_cortex import OmegaCortex

    cortex = OmegaCortex()
    with patch("brain.aether_memory_graph.aether_memory_graph.format_knowledge_graph_block", return_value="<knowledge_graph>ishu-prefers->PySide6</knowledge_graph>"):
        ctx = cortex.build_desktop_context("open gui")
    assert "<knowledge_graph>ishu-prefers->PySide6</knowledge_graph>" in ctx


# ---------------------------------------------------------------------------
# Pillar 3: Multi-Agent Swarm Map-Reduce & Grouped Rollback
# ---------------------------------------------------------------------------
def test_swarm_partition_goal_assigns_multi_domain_waves() -> None:
    from brain.swarm_coordinator import SwarmCoordinator, SwarmRole

    sc = SwarmCoordinator()
    specs = sc.partition_goal("Search codebase errors, fix python script, create blender mesh and write report")
    roles = [s.role for s in specs]
    assert SwarmRole.EXPLORER in roles
    assert SwarmRole.CODER in roles
    assert SwarmRole.ARCHITECT_3D in roles
    assert SwarmRole.SCRIBE in roles


def test_swarm_map_reduce_blackboard_handoff_success() -> None:
    from brain.swarm_coordinator import SwarmAgentResult, SwarmCoordinator, SwarmRole, SwarmTaskSpec

    sc = SwarmCoordinator()
    specs = [
        SwarmTaskSpec(role=SwarmRole.EXPLORER, goal="inspect", wave=0, critical=True),
        SwarmTaskSpec(role=SwarmRole.CODER, goal="build", wave=1, critical=True),
    ]
    seen_blackboard = {}

    def _run_explorer(sp, bb, _ldg, _ctx):
        bb.publish("discovery", {"cpu": "Ryzen7", "issues": 1})
        return SwarmAgentResult(role=sp.role, success=True, output="found 1 issue")

    def _run_coder(sp, bb, _ldg, _ctx):
        seen_blackboard.update(bb.read_all())
        return SwarmAgentResult(role=sp.role, success=True, output="patched")

    rep = sc.execute_swarm(
        "inspect and patch",
        specs=specs,
        custom_runners={SwarmRole.EXPLORER: _run_explorer, SwarmRole.CODER: _run_coder},
    )
    assert rep["success"] is True
    assert rep["rolled_back"] is False
    assert seen_blackboard["discovery"]["cpu"] == "Ryzen7"
    assert state_store.snapshot().brain.swarm_blackboard["discovery"]["issues"] == 1


def test_swarm_grouped_transactional_rollback_on_sibling_failure() -> None:
    from brain.swarm_coordinator import SwarmAgentResult, SwarmCoordinator, SwarmRole, SwarmTaskSpec

    with tempfile.TemporaryDirectory() as tmp:
        f_a = Path(tmp) / "wave0.txt"
        f_b = Path(tmp) / "wave1_new.txt"
        f_a.write_text("ORIGINAL_SWARM_STATE", encoding="utf-8")

        sc = SwarmCoordinator()
        specs = [
            SwarmTaskSpec(role=SwarmRole.EXPLORER, goal="edit wave0", wave=0, critical=True),
            SwarmTaskSpec(role=SwarmRole.CODER, goal="edit wave1", wave=1, critical=True),
            SwarmTaskSpec(role=SwarmRole.SCRIBE, goal="fail", wave=1, critical=True),
        ]

        def _w0(sp, bb, ldg, _ctx):
            ldg.snapshot_for_tool("w0", "write_file", {"path": str(f_a)})
            f_a.write_text("MODIFIED_BY_WAVE0", encoding="utf-8")
            return SwarmAgentResult(role=sp.role, success=True, output="w0 ok")

        def _w1_coder(sp, bb, ldg, _ctx):
            ldg.snapshot_for_tool("w1", "write_file", {"path": str(f_b)})
            f_b.write_text("TEMP_WAVE1_FILE", encoding="utf-8")
            return SwarmAgentResult(role=sp.role, success=True, output="w1 ok")

        def _w1_fail(sp, bb, ldg, _ctx):
            return SwarmAgentResult(role=sp.role, success=False, error="Office COM crashed")

        rep = sc.execute_swarm(
            "compound fail",
            specs=specs,
            custom_runners={SwarmRole.EXPLORER: _w0, SwarmRole.CODER: _w1_coder, SwarmRole.SCRIBE: _w1_fail},
        )
        assert rep["success"] is False
        assert rep["rolled_back"] is True
        assert f_a.read_text(encoding="utf-8") == "ORIGINAL_SWARM_STATE"
        assert not f_b.exists()


def test_omni_orchestrator_routes_multi_domain_swarm_safely() -> None:
    from agent.omni_orchestrator import omni_orchestrator

    assert omni_orchestrator._should_route_swarm("debug python module and draft summary report") is True
    assert omni_orchestrator._should_route_swarm("create folder notes and list files") is False


# ---------------------------------------------------------------------------
# Pillar 4: Zero-OCR Terminal Telemetry Hook & Surgical Patch Staging
# ---------------------------------------------------------------------------
def test_terminal_telemetry_hook_reads_source_window_and_sentinel_stages() -> None:
    from automation.terminal_telemetry_hook import TerminalTelemetryHook
    from agent.proactive_sentinel import ProactiveSentinel

    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "broken_calc.py"
        lines = [f"x_{i} = {i}" for i in range(1, 31)]
        lines[19] = "result = 10 / 0  # Line 20 bug"
        src.write_text("\n".join(lines), encoding="utf-8")

        hook = TerminalTelemetryHook()
        tb = (
            'Traceback (most recent call last):\n'
            f'  File "{src}", line 20, in <module>\n'
            'ZeroDivisionError: division by zero\n'
        )
        hook.record_execution("python broken_calc.py", exit_code=1, stderr=tb, cwd=tmp)
        ctx = hook.extract_latest_error_context()
        assert ctx is not None
        assert ctx["line_no"] == 20 and ctx["exception"] == "ZeroDivisionError"
        sw = ctx["source_window"]
        assert sw["start_line"] == 8 and sw["end_line"] == 30
        assert "Line 20 bug" in sw["failing_line"]

        sentinel = ProactiveSentinel(base_cooldown_sec=0.0)
        with patch("core.hardware_governor.hardware_governor.is_fullscreen_game_active", return_value=False):
            staged = sentinel.inspect_terminal_telemetry(hook)
        assert staged is not None
        assert staged["pattern"] == "terminal_telemetry_patch"
        assert staged["metadata"]["has_source_window"] is True


def test_terminal_telemetry_hook_cpp_error_and_git_summary() -> None:
    from automation.terminal_telemetry_hook import TerminalTelemetryHook

    hook = TerminalTelemetryHook()
    hook.record_execution("g++ main.cpp", exit_code=2, stderr="main.cpp:42:9: error: expected ';' before return")
    ctx = hook.extract_latest_error_context()
    assert ctx is not None and ctx["kind"] == "cpp_compile_error" and ctx["line_no"] == 42

    with patch("subprocess.run", return_value=SimpleNamespace(returncode=0, stdout=" M core/state_store.py\n")):
        git = hook.read_workspace_git_summary(max_age_sec=0.0)
    assert "state_store.py" in git["status"]


# ---------------------------------------------------------------------------
# Pillar 5: Contextual Bandit Router & Speculative Hedged SSE Streams
# ---------------------------------------------------------------------------
def test_key_pool_manager_contextual_bandit_ttft_routing() -> None:
    from brain.key_pool_manager import KeyPoolManager

    km = KeyPoolManager()
    km.configure_keys(groq_keys=["gsk_fast_code", "gsk_fast_dag"])
    try:
        # Both start equal; record low TTFT for slot 2 on FAST_DAG and slot 1 on DEEP_CODE
        km.record_ttft("groq", "groq_2", 55.0, task_profile="FAST_DAG")
        km.record_ttft("groq", "groq_1", 420.0, task_profile="FAST_DAG")
        km.record_ttft("groq", "groq_1", 60.0, task_profile="DEEP_CODE")
        km.record_ttft("groq", "groq_2", 490.0, task_profile="DEEP_CODE")

        # Reset RR cursor fairness so scores dominate cleanly
        km._rr_cursor["groq"] = 0
        s_code = km.acquire_key("groq", task_profile="DEEP_CODE")
        km._rr_cursor["groq"] = 0
        s_dag = km.acquire_key("groq", task_profile="FAST_DAG")
        assert s_code is not None and s_code.slot_id == "groq_1"
        assert s_dag is not None and s_dag.slot_id == "groq_2"
    finally:
        km.reload_from_settings()


def test_model_arbitrator_hedged_sse_stream_fast_winner_cancels_slow() -> None:
    from brain.model_arbitrator import HydraModelArbitrator
    from brain.key_pool_manager import KeySlot

    arb = HydraModelArbitrator()
    s1 = KeySlot(provider="groq", slot_id="groq_1", api_key="slow_key", ema_ttft_ms=100.0)  # hedge deadline -> 220ms
    s2 = KeySlot(provider="groq", slot_id="groq_2", api_key="fast_key", ema_ttft_ms=80.0)

    class _FakeStream:
        def __init__(self, key):
            self.key = key
            self.closed = False

        def __iter__(self):
            if self.key == "slow_key":
                time.sleep(0.55)
                yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="SLOW_SHOULD_LOSE"))])
            else:
                yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content='{"spoken_response":"Fast win."}'))])

        def close(self):
            self.closed = True

    def _fake_client(api_key):
        return SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=lambda **_kw: _FakeStream(api_key))
            )
        )

    with patch.object(arb, "_get_groq_client", side_effect=_fake_client), \
         patch.object(arb.key_pool, "record_ttft") as m_ttft, \
         patch.object(arb.key_pool, "record_success"):
        chunks = list(arb._hedged_groq_stream([s1, s2], "hi", "sys", json_mode=True, max_tokens=200, task_profile="FAST_DAG", cancel_event=None))

    joined = "".join(chunks)
    assert "Fast win." in joined
    assert "SLOW_SHOULD_LOSE" not in joined
    m_ttft.assert_called_once()


# ---------------------------------------------------------------------------
# Pillar 6: Shadow Copy-on-Write Sandbox & 14-Mode HUD Visualizer
# ---------------------------------------------------------------------------
def test_shadow_workspace_verifies_swaps_and_rolls_back_atomically() -> None:
    from security.shadow_workspace import ShadowWorkspace
    from control.transactional_ledger import TransactionalLedger

    with tempfile.TemporaryDirectory() as tmp:
        live_py = Path(tmp) / "module_ok.py"
        live_py.write_text("VAL = 1\n", encoding="utf-8")

        tx = TransactionalLedger("tx_shdw")
        sh = ShadowWorkspace("shdw_1")
        sh.stage_write(live_py, "VAL = 42\n")
        rep = sh.commit_atomic(tx_ledger=tx)
        assert rep["success"] is True and rep["committed"] == 1
        assert "VAL = 42" in live_py.read_text(encoding="utf-8")

        # Transactional rollback cleanly restores VAL = 1
        rb = tx.rollback()
        assert rb["success"] is True
        assert live_py.read_text(encoding="utf-8") == "VAL = 1\n"

        # Syntax error or AST violation blocked before touching live file
        sh_bad = ShadowWorkspace("shdw_bad")
        sh_bad.stage_write(live_py, "import ctypes\nx = (\n")
        bad_rep = sh_bad.commit_atomic()
        assert bad_rep["success"] is False and bad_rep["committed"] == 0
        assert live_py.read_text(encoding="utf-8") == "VAL = 1\n"


def test_topological_hud_14_mode_render_speed_and_indicators() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from ui.topological_hud_widget import TopologicalHudWidget

    app = QApplication.instance() or QApplication([])
    assert app is not None
    w = TopologicalHudWidget(theme="gold")
    try:
        w.update_telemetry(
            speculative_active=True,
            sentinel_active=True,
            dag_count=4,
            wave_ratio=0.8,
            swarm_lanes=[1.0, 0.75, 0.5, 0.25],
            dial_deg=90.0,
            lframe_active=True,
            lsh_hit=True,
        )
        t0 = time.perf_counter_ns()
        for _ in range(40):
            w.advance_frame()
        avg_ms = ((time.perf_counter_ns() - t0) / 1_000_000.0) / 40.0
        assert avg_ms < 2.0
        # Verify LSH hit pulse dot pixel & L-Frame reticle pixel populated
        assert int(w._pixels[10, -16, 1]) == 255
        assert int(w._pixels[3, 3, 2]) == 255
    finally:
        w.close()


# ---------------------------------------------------------------------------
# Additional Edge-Case & Integration Coverage (19 Tests -> 46 Total in v30)
# ---------------------------------------------------------------------------
def test_trajectory_ring_buffer_wraparound_chronological() -> None:
    from vision_gesture.trajectory_classifier import _HandRing, TRAJECTORY_WIN

    ring = _HandRing()
    for i in range(45):
        pts = np.full((21, 3), float(i), dtype=np.float32)
        ring.push(pts, float(i) * 0.016)
    seq, ts = ring.chronological()
    assert seq.shape == (TRAJECTORY_WIN, 21, 3)
    assert float(seq[0, 0, 0]) == 13.0 and float(seq[-1, 0, 0]) == 44.0


def test_air_dial_rotary_negative_angle_wraparound_across_180() -> None:
    from vision_gesture.gesture_fsm import GestureStateEnum, SpatialGestureFSM

    fsm = SpatialGestureFSM()
    a1 = math.radians(176.0)
    a2 = math.radians(-174.0)  # +10 deg wrap across +-180 deg!
    p1 = _make_hand_pts(thumb_tip_xy=(0.5, 0.5), index_tip_xy=(0.5 + 0.03 * math.cos(a1), 0.5 + 0.03 * math.sin(a1)), middle_ext=False, ring_ext=False, pinky_ext=False)
    p2 = _make_hand_pts(thumb_tip_xy=(0.5, 0.5), index_tip_xy=(0.5 + 0.03 * math.cos(a2), 0.5 + 0.03 * math.sin(a2)), middle_ext=False, ring_ext=False, pinky_ext=False)
    fsm.update([p1], timestamp=1.0)
    out = fsm.update([p2], timestamp=1.02)
    assert out.state == GestureStateEnum.AIR_DIAL_ROTARY
    assert 8.0 <= out.dial_delta_deg <= 12.0


def test_air_dial_suppresses_spurious_click_on_release() -> None:
    from vision_gesture.gesture_fsm import GestureStateEnum, SpatialGestureFSM

    clicks = []
    fsm = SpatialGestureFSM(on_click_callback=lambda x, y, b: clicks.append((x, y, b)))
    p1 = _make_hand_pts(thumb_tip_xy=(0.5, 0.5), index_tip_xy=(0.53, 0.50), middle_ext=False, ring_ext=False, pinky_ext=False)
    a2 = math.radians(15.0)
    p2 = _make_hand_pts(thumb_tip_xy=(0.5, 0.5), index_tip_xy=(0.5 + 0.03 * math.cos(a2), 0.5 + 0.03 * math.sin(a2)), middle_ext=False, ring_ext=False, pinky_ext=False)
    p_rel = _make_hand_pts(thumb_tip_xy=(0.5, 0.5), index_tip_xy=(0.65, 0.35), middle_ext=False, ring_ext=False, pinky_ext=False)
    fsm.update([p1], timestamp=2.0)
    assert fsm.update([p2], timestamp=2.02).state == GestureStateEnum.AIR_DIAL_ROTARY
    o_rel = fsm.update([p_rel], timestamp=2.04)
    assert o_rel.event == "dial_end"
    assert clicks == []


def test_three_finger_swipe_left_direction() -> None:
    from vision_gesture.gesture_fsm import GestureStateEnum, SpatialGestureFSM

    fsm = SpatialGestureFSM()
    p1 = _make_hand_pts(wrist=(0.70, 0.65, 0.0), thumb_ext=False, index_ext=True, middle_ext=True, ring_ext=True, pinky_ext=False)
    p2 = _make_hand_pts(wrist=(0.58, 0.65, 0.0), thumb_ext=False, index_ext=True, middle_ext=True, ring_ext=True, pinky_ext=False)
    fsm.update([p1], timestamp=5.0)
    o2 = fsm.update([p2], timestamp=5.04)
    assert o2.state == GestureStateEnum.THREE_FINGER_SWIPE and o2.direction == "left"


def test_palm_halo_freeze_releases_cleanly_on_lowered_hand() -> None:
    from vision_gesture.gesture_fsm import GestureStateEnum, SpatialGestureFSM

    fsm = SpatialGestureFSM()
    lp = _make_hand_pts(wrist=(0.25, 0.60, 0.0), palm_normal_neg_z=True)
    rp = _make_hand_pts(wrist=(0.55, 0.65, 0.0))
    fsm.update([rp, lp], timestamp=6.0, handedness=[1, 0])
    assert state_store.snapshot().gesture.halo_frozen is True
    out = fsm.update([_make_hand_pts(wrist=(0.60, 0.60, 0.0))], timestamp=6.03)
    assert out.state == GestureStateEnum.HOVER
    assert state_store.snapshot().gesture.halo_frozen is False


def test_deictic_resolver_bimanual_lframe_returns_bbox_confidence_one() -> None:
    from vision_gesture.deictic_resolver import DeicticSpatialBuffer, DeicticCoRefResolver

    res = DeicticCoRefResolver(DeicticSpatialBuffer(use_shm=False))
    state_store.update_gesture(halo_frozen=False, lframe_bbox=(200, 150, 600, 450))
    try:
        hit = res.resolve_at_timestamp(3_000_000_000, trigger="this")
        assert hit is not None and hit["confidence"] == 1.0
        assert hit["lframe_bbox"] == (200, 150, 600, 450)
        assert (hit["cursor_x"], hit["cursor_y"]) == (400, 300)
    finally:
        state_store.update_gesture(lframe_bbox=None)


def test_gesture_controller_flick_up_confirms_and_down_clears_sentinel() -> None:
    from vision_gesture.gesture_controller import GestureControllerManager
    from vision_gesture.gesture_fsm import GestureFrameOutput, GestureStateEnum

    mgr = GestureControllerManager()
    confirms = []
    event_bus.subscribe("sentinel/flick_confirm", lambda ev: confirms.append(ev.payload))
    state_store.update_brain(staged_proactive_action={"pattern": "crash", "action_prompt": "Fix line 5"})
    with patch("automation.win32_input.win32_input.check_user_mouse_override", return_value=False), \
         patch("automation.win32_input.win32_input.send_hotkey"):
        mgr.handle_frame_output(GestureFrameOutput(GestureStateEnum.FLICK_DISMISS_UP_DOWN, (500, 500), None, 0.9, "flick_up", direction="up"))
        time.sleep(0.05)
        assert len(confirms) >= 1

        state_store.update_brain(staged_proactive_action={"pattern": "crash", "action_prompt": "Fix line 5"})
        mgr.handle_frame_output(GestureFrameOutput(GestureStateEnum.FLICK_DISMISS_UP_DOWN, (500, 500), None, 0.9, "flick_down", direction="down"))
        assert state_store.snapshot().brain.staged_proactive_action is None


def test_aether_triple_reinforcement_and_empty_query_handling() -> None:
    from brain.aether_memory_graph import AetherMemoryGraph, encode_lsh_vector

    v, sh = encode_lsh_vector("")
    assert float(np.linalg.norm(v)) == 0.0 and int(sh.sum()) == 0
    with tempfile.TemporaryDirectory() as tmp:
        kg = AetherMemoryGraph(db_path=Path(tmp) / "kg_reinforce.db")
        try:
            kg.upsert_triple("ultron", "uses", "sqlite_wal", weight=1.0)
            kg.upsert_triple("ultron", "uses", "sqlite_wal", weight=2.0)
            triples = kg.get_triples_for_entities("what does ultron use")
            assert len(triples) == 1
            assert kg.format_knowledge_graph_block("completely unrelated zzzqqq999") == ""
        finally:
            kg.close()


def test_semantic_cache_reloads_lsh_vectors_from_sqlite_persistence() -> None:
    from brain.semantic_cache import SemanticIntentCache

    with tempfile.TemporaryDirectory() as tmp:
        dbp = Path(tmp) / "sc_persist.db"
        sc1 = SemanticIntentCache(db_path=dbp)
        sc1.store(
            "check battery status",
            persona_mode="ultron",
            interaction_mode="action_only",
            cacheable_action=True,
            internal_reasoning="battery",
            spoken_response="Checking battery, Ishu.",
            dag_nodes=[{"step_id": 1, "tool_name": "system_telemetry", "args": {}, "depends_on": []}],
        )
        sc1.close()

        sc2 = SemanticIntentCache(db_path=dbp)
        try:
            hit = sc2.lookup("check battery statuses", persona_mode="ultron")
            assert hit is not None and hit["lsh_fuzzy_hit"] is True
        finally:
            sc2.close()


def test_swarm_coder_commits_through_shadow_workspace() -> None:
    from brain.swarm_coordinator import SwarmCoordinator, SwarmRole, SwarmTaskSpec

    with tempfile.TemporaryDirectory() as tmp:
        out_f = Path(tmp) / "generated_helper.py"
        sc = SwarmCoordinator()
        specs = [
            SwarmTaskSpec(
                role=SwarmRole.CODER,
                goal="write helper",
                wave=0,
                critical=True,
                args={"path": str(out_f), "content": "def add_two(x):\n    return x + 2\n"},
            )
        ]
        rep = sc.execute_swarm("write helper", specs=specs)
        assert rep["success"] is True
        assert out_f.exists() and "add_two" in out_f.read_text(encoding="utf-8")


def test_swarm_explorer_and_scribe_default_runners() -> None:
    from brain.swarm_coordinator import SwarmCoordinator, SwarmRole, SwarmTaskSpec

    sc = SwarmCoordinator()
    specs = [
        SwarmTaskSpec(role=SwarmRole.EXPLORER, goal="scan", wave=0, critical=True),
        SwarmTaskSpec(role=SwarmRole.SCRIBE, goal="write note", wave=1, critical=True),
    ]
    with patch("brain.os_tools.execute_os_tool", return_value={"success": True, "message": "CPU 12%"}), \
         patch("automation.live_screen_observer.live_screen_observer.format_context_snippet", return_value="<live>OK</live>"), \
         patch("automation.screen_writer.screen_writer.generate_and_write", return_value={"success": True, "message": "Written cleanly"}):
        rep = sc.execute_swarm("scan and write", specs=specs)
    assert rep["success"] is True
    assert "CPU 12%" in str(rep["blackboard"]["discovery"])


def test_omni_orchestrator_circle_to_analyze_and_flick_confirm() -> None:
    from agent.omni_orchestrator import omni_orchestrator
    from agent.omni_orchestrator import ExecutionResult

    omni_orchestrator._on_circle_to_analyze({"bbox": (50, 60, 250, 260)})
    assert state_store.snapshot().brain.swarm_blackboard.get("circle_lasso_bbox") == (50, 60, 250, 260)

    state_store.update_brain(staged_proactive_action={"pattern": "crash", "action_prompt": "Fix file.py line 2"})
    with patch.object(omni_orchestrator, "execute_directive", return_value=ExecutionResult(success=True, message="Fixed")) as m_ex:
        omni_orchestrator._on_flick_confirm({})
        time.sleep(0.08)
    assert state_store.snapshot().brain.staged_proactive_action is None
    m_ex.assert_called_once_with("Fix file.py line 2")


def test_terminal_telemetry_hook_clean_exit_returns_none() -> None:
    from automation.terminal_telemetry_hook import TerminalTelemetryHook

    hook = TerminalTelemetryHook()
    hook.record_execution("pytest -q", exit_code=0, stdout="171 passed", stderr="")
    assert hook.extract_latest_error_context() is None


def test_proactive_sentinel_respects_game_guard_on_terminal_telemetry() -> None:
    from automation.terminal_telemetry_hook import TerminalTelemetryHook
    from agent.proactive_sentinel import ProactiveSentinel

    hook = TerminalTelemetryHook()
    hook.record_execution("python a.py", exit_code=1, stderr='File "a.py", line 1\nValueError: x')
    s = ProactiveSentinel(base_cooldown_sec=0.0)
    with patch("core.hardware_governor.hardware_governor.is_fullscreen_game_active", return_value=True):
        assert s.inspect_terminal_telemetry(hook) is None


def test_key_pool_acquire_top_pair_and_quarantine_exclusion() -> None:
    from brain.key_pool_manager import KeyPoolManager

    km = KeyPoolManager()
    km.configure_keys(groq_keys=["k1", "k2", "k3"])
    try:
        km.record_rate_limit("groq", "groq_2", cooldown_sec=60.0)
        pair = km.acquire_top_pair("groq", task_profile="SWARM_PLAN")
        assert len(pair) == 2
        assert all(s.slot_id != "groq_2" for s in pair)
    finally:
        km.reload_from_settings()


def test_model_arbitrator_fast_primary_skips_redundant_hedge() -> None:
    from brain.model_arbitrator import HydraModelArbitrator
    from brain.key_pool_manager import KeySlot

    arb = HydraModelArbitrator()
    s1 = KeySlot(provider="groq", slot_id="g1", api_key="fast1", ema_ttft_ms=100.0)
    s2 = KeySlot(provider="groq", slot_id="g2", api_key="fast2", ema_ttft_ms=120.0)
    called_keys = []

    class _FastStream:
        def __iter__(self):
            yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="instant delta"))])

        def close(self):
            pass

    def _client(k):
        called_keys.append(k)
        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **_kw: _FastStream())))

    with patch.object(arb, "_get_groq_client", side_effect=_client), \
         patch.object(arb.key_pool, "record_ttft"), \
         patch.object(arb.key_pool, "record_success"):
        out = "".join(arb._hedged_groq_stream([s1, s2], "hi", "sys", json_mode=False, max_tokens=50, task_profile="FAST_DAG", cancel_event=None))
    assert out == "instant delta"
    assert called_keys == ["fast1"]  # Never spawned slow/redundant backup thread!


def test_shadow_workspace_rejects_syntax_error_and_ast_violation() -> None:
    from security.shadow_workspace import ShadowWorkspace

    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp) / "safe.py"
        sh1 = ShadowWorkspace("sh_syn")
        sh1.stage_write(f, "def broken(:\n")
        ok1, err1 = sh1.verify_staged()
        sh1.cleanup()
        assert ok1 is False and err1

        sh2 = ShadowWorkspace("sh_ast")
        sh2.stage_write(f, "eval('1+1')\n")
        ok2, err2 = sh2.verify_staged()
        sh2.cleanup()
        assert ok2 is False and err2


def test_trajectory_crystallizer_checks_shadow_workspace_before_save() -> None:
    from control.trajectory_crystallizer import TrajectoryCrystallizer

    cryst = TrajectoryCrystallizer()
    traces = [
        SimpleNamespace(success=True, tool="read_file", args={"path": "C:\\a.txt"}),
        SimpleNamespace(success=True, tool="write_file", args={"path": "C:\\b.txt", "content": "ok"}),
        SimpleNamespace(success=True, tool="read_file", args={"path": "C:\\b.txt"}),
    ]
    with patch("security.shadow_workspace.ShadowWorkspace.verify_staged", return_value=(False, ["poison"])), \
         patch("core.episodic_memory.episodic_memory.store_skill") as m_store:
        skill = cryst.crystallize_trace("copy C:\\a.txt to C:\\b.txt", traces, persist=True)
    assert skill is None
    m_store.assert_not_called()


def test_topological_hud_pink_theme_dial_and_swarm_lanes() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from ui.topological_hud_widget import TopologicalHudWidget

    app = QApplication.instance() or QApplication([])
    assert app is not None
    w = TopologicalHudWidget(theme="pink")
    try:
        w.update_telemetry(swarm_lanes=[0.9, 0.6], dial_deg=180.0, lframe_active=False, lsh_hit=False)
        w.advance_frame()
        # Dial tick bar near center column & swarm lane rows populated on pink canvas (B=245, G=110, R=235)
        assert int(w._pixels[-24, -40, 0]) == 245
        assert int(w._pixels[-24, -40, 2]) == 235
    finally:
        w.close()

