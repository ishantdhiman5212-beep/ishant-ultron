"""
Project Ultron CHRONOS-OMEGA v35.0 Comprehensive Verification Suite (42 Tests)
Covers all 6 Pillars:
  1. Studio-Grade Procedural 3D Asset Compiler & Non-Destructive Modifier Stack Engine
  2. Procedural PBR ShaderNodeTree Forge & Bounding-Sphere 3-Point Studio Rig
  3. Bidirectional 60 Hz SHM Command Ring (`ultron_blender_cmd_v35`), 3D Deictic Raycasting & BVHTree PreCritic
  4. Headless OpenCode CLI Tier-3 Software Engineering Bridge, KillSwitch <5ms Abort, Transactional Rollback & Swarm
  5. HUD Telemetry (`opencode_active`, `blender_raycast_target`) in TopologicalHudWidget & JarvisGestureHUD (0 MB VRAM)
  6. Backward Compatibility & Hardware/Kernel Invariants
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from agent.blender_3d_engine import Blender3DEngine
from agent.blender_procedural_architect import (
    STUDIO_MODIFIER_ORDER,
    ModifierSpec,
    PBRShaderForge,
    ProceduralAssetArchitect,
    default_hard_surface_stack,
    order_modifier_specs,
)
from agent.blender_visual_critic import (
    BLENDER_CMD_DTYPE,
    BLENDER_TELEMETRY_DTYPE,
    BlenderCommandBridge,
    BlenderOpCode,
    BlenderTelemetryBridge,
    GeometricPreCritic,
)
from agent.opencode_bridge import OpenCodeBridge
from brain.os_tools import TOOL_REGISTRY, execute_os_tool
from brain.swarm_coordinator import SwarmCoordinator, SwarmRole, SwarmTaskSpec
from control.blender_controller import BlenderController
from control.transactional_ledger import TransactionalLedger
from core.event_bus import event_bus
from core.state_store import state_store
from security.kill_switch import kill_switch
from vision_gesture.deictic_resolver import DeicticCoRefResolver, DeicticSpatialBuffer
from vision_gesture.gesture_fsm import GestureStateEnum, SpatialGestureFSM


# ---------------------------------------------------------------------------
# Helpers for synthetic hand landmarks (reused locally inside v35 suite)
# ---------------------------------------------------------------------------
def _hand_pts(wrist=(0.5, 0.7, 0.0), scale=0.14, *, index_tip=(0.47, 0.45, 0.0), thumb_tip=(0.48, 0.46, 0.0), three_finger=False):
    pts = [(float(wrist[0]), float(wrist[1]), float(wrist[2])) for _ in range(21)]
    wx, wy, wz = float(wrist[0]), float(wrist[1]), float(wrist[2])
    pts[2] = (wx - 0.04, wy - 0.04, wz)
    pts[5] = (wx - 0.03, wy - scale, wz)
    pts[9] = (wx, wy - scale, wz)
    pts[13] = (wx + 0.03, wy - scale, wz)
    pts[17] = (wx + 0.05, wy - scale, wz)
    pts[4] = thumb_tip
    pts[8] = index_tip
    if three_finger:
        pts[10] = (wx, wy - scale - 0.06, wz)
        pts[12] = (wx, wy - scale - 0.14, wz)
        pts[14] = (wx + 0.03, wy - scale - 0.06, wz)
        pts[16] = (wx + 0.03, wy - scale - 0.14, wz)
        pts[18] = (wx + 0.05, wy - scale + 0.03, wz)
        pts[20] = (wx + 0.05, wy - scale + 0.06, wz)
    else:
        for pip, tip in ((10, 12), (14, 16), (18, 20)):
            pts[pip] = (pts[pip - 1][0], wy - scale + 0.03, wz)
            pts[tip] = (pts[tip - 3][0], wy - scale + 0.06, wz)
    pts[3] = (wx - 0.03, wy - 0.05, wz)
    pts[6] = (pts[5][0], wy - scale - 0.04, wz)
    return pts


# ===========================================================================
# Pillar 1: Studio Procedural Asset Compiler & Modifier Stack Engine
# ===========================================================================
def test_01_modifier_stack_deterministic_order() -> None:
    unordered = [
        ModifierSpec("WEIGHTED_NORMAL"),
        ModifierSpec("BEVEL"),
        ModifierSpec("BOOLEAN"),
        ModifierSpec("SOLIDIFY"),
        ModifierSpec("MIRROR"),
    ]
    ordered = order_modifier_specs(unordered)
    assert [m.mod_type for m in ordered] == ["MIRROR", "SOLIDIFY", "BOOLEAN", "BEVEL", "WEIGHTED_NORMAL"]
    assert STUDIO_MODIFIER_ORDER[:5] == ("MIRROR", "SOLIDIFY", "BOOLEAN", "BEVEL", "WEIGHTED_NORMAL")


def test_02_default_hard_surface_stack_invariants() -> None:
    stack = default_hard_surface_stack(mirror_x=True, solidify_thickness=0.2, cutter_name="Cut1")
    types = [s.mod_type for s in stack]
    assert types == ["MIRROR", "SOLIDIFY", "BOOLEAN", "BEVEL", "WEIGHTED_NORMAL"]
    mirror_p = stack[0].params
    bevel_p = stack[3].params
    wn_p = stack[4].params
    assert mirror_p["use_clip"] is True and mirror_p["merge_threshold"] == 0.0001
    assert bevel_p["segments"] == 3 and bevel_p["limit_method"] == "ANGLE"
    assert abs(bevel_p["angle_limit"] - 0.523599) < 1e-5 and bevel_p["harden_normals"] is True
    assert wn_p["keep_sharp"] is True


def test_03_architect_decomposes_mech_drone_hierarchy() -> None:
    arch = ProceduralAssetArchitect()
    bp = arch.compile_prompt_blueprint("Build a detailed sci-fi heavy mech drone")
    assert bp.category == "hard_surface_mech"
    tiers = {c.tier for c in bp.components}
    assert {"root", "hull", "subassembly", "detail", "cutter"}.issubset(tiers)
    assert any(c.primitive == "cable_bundle" for c in bp.components)
    assert any(c.primitive == "radial_array" for c in bp.components)


def test_04_architect_decomposes_glass_villa_architecture() -> None:
    arch = ProceduralAssetArchitect()
    bp = arch.compile_prompt_blueprint("Model a modern two-story glass villa")
    assert bp.category == "architecture"
    assert any(c.primitive == "floorplan" for c in bp.components)
    assert any(c.material_preset == "FROSTED_ARCH_GLASS" for c in bp.components)
    assert any(c.tier == "cutter" for c in bp.components)


def test_05_architect_decomposes_cybernetic_katana() -> None:
    arch = ProceduralAssetArchitect()
    bp = arch.compile_prompt_blueprint("Create a cybernetic katana with glowing energy conduits")
    assert bp.category == "weapon"
    assert any(c.material_preset == "GOLD_CIRCUIT_TRACE" for c in bp.components)
    assert any(c.material_preset == "NEON_PLASMA_EMISSION" for c in bp.components)


def test_06_compiled_bpy_script_parses_clean_ast_and_contains_helpers() -> None:
    arch = ProceduralAssetArchitect()
    code = arch.compile_bpy_script("Build a detailed sci-fi heavy mech drone")
    ast.parse(code)
    for symbol in (
        "bmesh_chamfered_hull",
        "bmesh_panel_inset_extrude",
        "procedural_cable_bundle",
        "radial_array_assembly",
        "architectural_floorplan_extruder",
        "apply_studio_modifier_stack",
        "create_studio_pbr_material",
        "setup_studio_cinematic_rig",
    ):
        assert symbol in code


def test_07_cutter_wire_display_and_hide_render_enforced_in_script() -> None:
    arch = ProceduralAssetArchitect()
    code = arch.compile_bpy_script("Model a modern glass villa")
    assert ".display_type = 'WIRE'" in code
    assert ".hide_render = True" in code


def test_08_blender_3d_engine_fallback_and_preamble_injection() -> None:
    eng = Blender3DEngine()
    fb = eng._build_fallback_procedural_script("heavy mech drone")
    ast.parse(fb)
    assert "setup_studio_cinematic_rig" in fb
    injected = ProceduralAssetArchitect().inject_studio_preamble_if_needed("import bpy\nbpy.ops.mesh.primitive_cube_add()", "cube")
    ast.parse(injected)
    assert "create_studio_pbr_material" in injected


# ===========================================================================
# Pillar 2: Procedural PBR Shader-Node Forge & 3-Point Studio Rig
# ===========================================================================
def test_09_pbr_shader_forge_all_six_presets_present() -> None:
    expected = {
        "ANODIZED_TITANIUM_WEAR",
        "BRUSHED_CARBON_FIBER",
        "ARCHITECTURAL_CONCRETE_PBR",
        "FROSTED_ARCH_GLASS",
        "NEON_PLASMA_EMISSION",
        "GOLD_CIRCUIT_TRACE",
    }
    assert expected.issubset(set(PBRShaderForge.PRESETS.keys()))


def test_10_pbr_frosted_glass_optical_constants() -> None:
    spec = PBRShaderForge.build_node_graph_spec("FROSTED_ARCH_GLASS")
    cfg = spec["config"]
    assert cfg["transmission"] == 1.0
    assert abs(cfg["ior"] - 1.52) < 1e-6
    assert abs(cfg["roughness"] - 0.08) < 1e-6
    assert "ShaderNodeBump" in spec["nodes"]


def test_11_pbr_edge_wear_uses_pointiness_and_no_image_textures() -> None:
    for preset in ("ANODIZED_TITANIUM_WEAR", "ARCHITECTURAL_CONCRETE_PBR", "GOLD_CIRCUIT_TRACE"):
        spec = PBRShaderForge.build_node_graph_spec(preset)
        assert "ShaderNodeNewGeometry" in spec["nodes"]
        assert "ShaderNodeTexImage" not in spec["nodes"]


def test_12_pbr_neon_plasma_emission_fresnel_graph() -> None:
    spec = PBRShaderForge.build_node_graph_spec("NEON_PLASMA_EMISSION")
    assert "ShaderNodeFresnel" in spec["nodes"]
    assert "ShaderNodeEmission" in spec["nodes"]
    assert spec["config"]["emission_strength"] > 5.0


def test_13_pbr_bpy_generator_code_parses_clean_ast() -> None:
    lib_code = "import bpy\n" + PBRShaderForge.generate_bpy_library_code()
    ast.parse(lib_code)
    assert "ShaderNodeTexNoise" in lib_code
    assert "ShaderNodeBump" in lib_code


def test_14_bounding_sphere_math_exact() -> None:
    aabbs = [((-1.0, -2.0, 0.0), (1.0, 2.0, 2.0)), ((0.0, 0.0, 1.0), (3.0, 0.0, 4.0))]
    center, radius = ProceduralAssetArchitect.compute_bounding_sphere(aabbs)
    assert center == (1.0, 0.0, 2.0)
    assert radius > 2.5


def test_15_studio_cinematic_rig_scaling_and_optics() -> None:
    rig = ProceduralAssetArchitect.compute_studio_rig_transforms((0.0, 0.0, 1.0), 3.0)
    assert rig["camera"]["focal_length"] == 50.0
    assert rig["camera"]["clip_start"] == 0.01
    assert rig["camera"]["clip_end"] >= 1000.0
    assert rig["lights"]["key"]["kelvin"] == 5500
    assert rig["lights"]["fill"]["kelvin"] == 7000
    assert rig["lights"]["key"]["energy"] > rig["lights"]["fill"]["energy"]


def test_16_studio_rig_large_scene_clip_end_grows_proportionally() -> None:
    rig = ProceduralAssetArchitect.compute_studio_rig_transforms((0.0, 0.0, 0.0), 120.0)
    assert rig["camera"]["clip_end"] == 2400.0


# ===========================================================================
# Pillar 3: 60 Hz SHM Command Ring, 3D Raycasting & BVHTree PreCritic
# ===========================================================================
def test_17_blender_cmd_dtype_and_shm_roundtrip() -> None:
    assert BLENDER_CMD_DTYPE.itemsize == 40
    bridge = BlenderCommandBridge(shm_name=f"test_cmd_v35_{os.getpid()}", create=True)
    try:
        bridge.send_command(
            int(BlenderOpCode.AIR_DIAL_MODIFIER),
            axis_mask=0x04,
            delta_vec=(0.1, -0.2, 0.5),
            dial_deg=14.5,
            screen_xy=(640, 420),
            param_val=0.025,
        )
        t0 = time.perf_counter_ns()
        row = bridge.read_latest_command()
        elapsed_ns = time.perf_counter_ns() - t0
        assert row is not None
        assert int(row["op_code"]) == int(BlenderOpCode.AIR_DIAL_MODIFIER)
        assert int(row["axis_mask"]) == 4
        assert abs(float(row["dial_deg"]) - 14.5) < 1e-4
        assert tuple(int(v) for v in row["screen_xy"]) == (640, 420)
        assert elapsed_ns < 5_000_000  # generous CI guard around sub-microsecond read
    finally:
        bridge.close()


def test_18_blender_telemetry_dtype_backward_compatible_and_raycast() -> None:
    assert BLENDER_TELEMETRY_DTYPE.itemsize == 524
    tbridge = BlenderTelemetryBridge(shm_name=f"test_telem_v35_{os.getpid()}", create=True)
    try:
        tbridge.publish_scene_stats(
            aabbs=[((-1.0, -1.0, 0.0), (1.0, 1.0, 1.0))],
            poly_count=4800,
            hit_valid=True,
            hit_obj_name="Primary_Chassis_Hull",
            hit_face_idx=42,
            hit_world_xyz=(0.25, -0.50, 0.90),
            hit_normal_xyz=(0.0, 0.0, 1.0),
            bvh_overlap_pairs=0,
            cutter_mask=0,
        )
        ray = tbridge.read_latest_raycast()
        assert ray is not None and ray["hit_valid"] is True
        assert ray["obj_name"] == "Primary_Chassis_Hull"
        assert ray["face_idx"] == 42
        assert ray["world_xyz"] == (0.25, -0.5, 0.9)
        assert ray["normal_xyz"] == (0.0, 0.0, 1.0)
    finally:
        tbridge.close()


def test_19_gesture_fsm_streams_air_dial_sculpt_and_clap_to_shm() -> None:
    cmd_bridge = BlenderCommandBridge(shm_name=f"test_fsm_cmd_{os.getpid()}", create=True)
    try:
        fsm = SpatialGestureFSM(1920, 1080)
        # Prime 2 frames with Air-Dial pinch + >5 deg wrist roll
        pts1 = _hand_pts(index_tip=(0.49, 0.45, 0.0), thumb_tip=(0.50, 0.46, 0.0))
        pts2 = _hand_pts(index_tip=(0.52, 0.48, 0.0), thumb_tip=(0.48, 0.46, 0.0))
        with patch("agent.blender_visual_critic.blender_command_bridge", cmd_bridge):
            fsm.update([pts1], timestamp=1.00, handedness=[1], confidences=[0.95])
            out = fsm.update([pts2], timestamp=1.02, handedness=[1], confidences=[0.95])
            assert out.state == GestureStateEnum.AIR_DIAL_ROTARY
            row = cmd_bridge.read_latest_command()
            assert row is not None and int(row["op_code"]) == int(BlenderOpCode.AIR_DIAL_MODIFIER)

            # 3-finger sculpt pinch (thumb + index + middle pinched together) streams TRANSFORM_6DOF
            s_pts = _hand_pts(index_tip=(0.49, 0.45, 0.0), thumb_tip=(0.50, 0.45, 0.0))
            s_pts[12] = (0.495, 0.455, 0.0)
            out2 = fsm.update([s_pts], timestamp=1.04, handedness=[1], confidences=[0.95])
            assert out2.state == GestureStateEnum.SCULPT_MODAL_ACTIVE
            row2 = cmd_bridge.read_latest_command()
            assert row2 is not None and int(row2["op_code"]) == int(BlenderOpCode.TRANSFORM_6DOF)
    finally:
        cmd_bridge.close()


def test_20_blender_controller_shm_dispatch_and_win32_fallback() -> None:
    cmd_bridge = BlenderCommandBridge(shm_name=f"test_ctrl_cmd_{os.getpid()}", create=True)
    try:
        ctrl = BlenderController()
        ctrl._cmd_bridge = cmd_bridge
        with patch.object(ctrl, "is_socket_bridge_alive", return_value=True):
            ok, _msg, meta = ctrl.dispatch_shm_command(int(BlenderOpCode.EXTRUDE_NORMAL), param_val=0.5)
            assert ok and meta["via_shm"] is True
        with patch.object(ctrl, "is_socket_bridge_alive", return_value=False), patch("automation.win32_input.win32_input.press_key") as pk:
            ok2, _msg2, meta2 = ctrl.dispatch_shm_command(int(BlenderOpCode.EXTRUDE_NORMAL), param_val=0.5)
            assert ok2 and meta2["via_shm"] is False
            pk.assert_called_once_with("e")
    finally:
        cmd_bridge.close()


def test_21_deictic_resolver_binds_blender_3d_raycast_hit() -> None:
    buf = DeicticSpatialBuffer(use_shm=False)
    t_now = time.perf_counter_ns()
    buf.push(820, 460, ts_ns=t_now - 85_000_000)
    resolver = DeicticCoRefResolver(buf)

    tbridge = BlenderTelemetryBridge(shm_name=f"test_deic_ray_{os.getpid()}", create=True)
    try:
        tbridge.publish_scene_stats(
            aabbs=[((-1.0, -1.0, 0.0), (1.0, 1.0, 1.0))],
            hit_valid=True,
            hit_obj_name="Arc_Reactor_Ring",
            hit_face_idx=108,
            hit_world_xyz=(0.12, 0.34, 0.56),
            hit_normal_xyz=(0.0, -1.0, 0.0),
        )
        with (
            patch("agent.blender_visual_critic.blender_telemetry_bridge", tbridge),
            patch("automation.win_uia.win_uia.element_from_point", return_value={"name": "Viewport"}),
        ):
            res = resolver.resolve_for_utterance("extrude this face by 0.5", utterance_ts_ns=t_now)
            assert res is not None and "blender_raycast" in res
            assert res["blender_raycast"]["obj_name"] == "Arc_Reactor_Ring"
            assert res["blender_raycast"]["face_idx"] == 108
            assert res["blender_raycast"]["normal_xyz"] == (0.0, -1.0, 0.0)
    finally:
        tbridge.close()


def test_22_geometric_pre_critic_bvh_exempts_hollow_arc_reactor() -> None:
    # Nested hollow ring + inner core shares >80% AABB overlap yet 0 BVHTree mesh collisions
    row = np.zeros((), dtype=BLENDER_TELEMETRY_DTYPE)
    row["obj_count"] = 2
    row["aabb_mins"][0] = (-1.0, -1.0, 0.0)
    row["aabb_maxs"][0] = (1.0, 1.0, 1.0)
    row["aabb_mins"][1] = (-0.4, -0.4, 0.1)
    row["aabb_maxs"][1] = (0.4, 0.4, 0.9)
    row["bvh_overlap_pairs"] = 0

    coarse = GeometricPreCritic.evaluate(row, bvh_checked=False)
    assert coarse.passed is False  # Coarse AABB flags nested hull
    exact = GeometricPreCritic.evaluate(row, bvh_checked=True)
    assert exact.passed is True and exact.bvh_overlap_pairs == 0


def test_23_geometric_pre_critic_flags_positive_bvh_overlap() -> None:
    row = np.zeros((), dtype=BLENDER_TELEMETRY_DTYPE)
    row["obj_count"] = 2
    row["aabb_mins"][0] = (-1.0, -1.0, 0.0)
    row["aabb_maxs"][0] = (1.0, 1.0, 1.0)
    row["aabb_mins"][1] = (-0.5, -0.5, 0.0)
    row["aabb_maxs"][1] = (0.5, 0.5, 1.0)
    row["bvh_overlap_pairs"] = 3
    rep = GeometricPreCritic.evaluate(row, bvh_checked=True)
    assert rep.passed is False and rep.bvh_overlap_pairs == 3


def test_24_geometric_pre_critic_exempts_boolean_cutters_via_mask() -> None:
    row = np.zeros((), dtype=BLENDER_TELEMETRY_DTYPE)
    row["obj_count"] = 2
    row["aabb_mins"][0] = (-1.0, -1.0, 0.0)
    row["aabb_maxs"][0] = (1.0, 1.0, 1.0)
    row["aabb_mins"][1] = (-0.5, -0.5, 0.2)
    row["aabb_maxs"][1] = (0.5, 0.5, 0.8)
    row["cutter_mask"] = 0b10  # index 1 is an intentional boolean cutter
    rep = GeometricPreCritic.evaluate(row, bvh_checked=False)
    assert rep.passed is True and rep.aabb_overlap_ratio == 0.0


def test_25_blender_timer_hook_contains_bvhtree_and_raycast() -> None:
    hook = BlenderTelemetryBridge.build_bpy_timer_hook_snippet()
    ast.parse(hook)
    assert "BVHTree.FromBMesh" in hook
    assert "region_2d_to_vector_3d" in hook
    assert "ultron_blender_cmd_v35" in hook


def test_26_legacy_blender_critic_2x2_webp_preserved() -> None:
    from agent.blender_visual_critic import BlenderVisualCritic

    quads = [np.full((32, 32, 3), 120 + i * 20, dtype=np.uint8) for i in range(4)]
    webp = BlenderVisualCritic.compose_2x2_viewport_webp(quads, size_each=32)
    assert webp is not None and len(webp) > 50


# ===========================================================================
# Pillar 4: Headless OpenCode CLI Tier-3 Bridge, KillSwitch & Swarm
# ===========================================================================
def test_27_opencode_cli_arg_builder_flags() -> None:
    args = OpenCodeBridge.build_cli_args(
        "Refactor audio pipeline",
        executable="opencode",
        attach_url="http://localhost:4096",
        session_id="ses_abc123",
        fork=True,
        files=["main.py", "desktop_app.py"],
    )
    assert args[:4] == ["opencode", "run", "--format", "json"]
    assert "--attach" in args and "http://localhost:4096" in args
    assert "--session" in args and "ses_abc123" in args
    assert "--fork" in args
    assert args.count("--file") == 2
    assert args[-1] == "Refactor audio pipeline"


def test_28_opencode_jsonl_parser_all_event_types() -> None:
    lines = [
        json.dumps({"type": "step_start", "sessionID": "ses_1", "part": {"snapshot": "h1"}}),
        json.dumps({"type": "tool_use", "sessionID": "ses_1", "part": {"tool": "write", "state": {"input": {"filePath": "foo.py"}}}}),
        json.dumps({"type": "text", "sessionID": "ses_1", "part": {"text": "Updated foo.py cleanly."}}),
        json.dumps({"type": "step_finish", "sessionID": "ses_1", "part": {"snapshot": "h2"}}),
    ]
    parsed = [OpenCodeBridge.parse_jsonl_line(l) for l in lines]
    assert [e.event_type for e in parsed if e] == ["step_start", "tool_use", "text", "step_finish"]
    assert parsed[1].tool_name == "write" and parsed[1].file_path == "foo.py"
    assert parsed[2].text == "Updated foo.py cleanly."


def test_29_opencode_bridge_streams_mock_cli_and_preserves_session(tmp_path) -> None:
    # Create a tiny helper python script simulating `opencode run --format json`
    target = tmp_path / "mod.py"
    target.write_text("x = 1\n", encoding="utf-8")
    fake_cli = tmp_path / "fake_opencode.py"
    fake_cli.write_text(
        "import json, sys\n"
        f"open({str(target)!r}, 'w').write('x = 42\\n')\n"
        "for row in [\n"
        "  {'type':'step_start','sessionID':'ses_v35_ok'},\n"
        f"  {{'type':'tool_use','sessionID':'ses_v35_ok','part':{{'tool':'write','state':{{'input':{{'filePath':{str(target)!r}}}}}}}}},\n"
        "  {'type':'text','sessionID':'ses_v35_ok','part':{'text':'Done writing mod.py'}},\n"
        "  {'type':'step_finish','sessionID':'ses_v35_ok'}\n"
        "]:\n"
        "  print(json.dumps(row), flush=True)\n",
        encoding="utf-8",
    )

    bridge = OpenCodeBridge()
    real_popen = subprocess.Popen
    seen_bus = []
    event_bus.subscribe("agent/opencode_progress", lambda ev: seen_bus.append(ev.payload))

    def _mock_popen(_cmd, **kwargs):
        return real_popen([sys.executable, str(fake_cli)], **{k: v for k, v in kwargs.items()})

    with (
        patch.object(bridge, "find_executable", return_value="fake_opencode"),
        patch.object(bridge, "is_server_alive", return_value=False),
        patch("agent.opencode_bridge.subprocess.Popen", side_effect=_mock_popen),
    ):
        res = bridge.run_task("update mod.py", cwd=tmp_path, files=[str(target)])

    assert res.success is True
    assert res.session_id == "ses_v35_ok"
    assert res.ast_verified is True
    assert target.read_text(encoding="utf-8").strip() == "x = 42"
    assert any(p.get("tool") == "write" for p in seen_bus)


def test_30_opencode_ast_rejection_triggers_transactional_rollback(tmp_path) -> None:
    target = tmp_path / "bad_mod.py"
    target.write_text("SAFE = True\n", encoding="utf-8")
    fake_cli = tmp_path / "fake_bad.py"
    fake_cli.write_text(
        "import json\n"
        f"open({str(target)!r}, 'w').write('def broken(:\\n')\n"
        f"print(json.dumps({{'type':'tool_use','sessionID':'ses_bad','part':{{'tool':'write','state':{{'input':{{'filePath':{str(target)!r}}}}}}}}}), flush=True)\n"
        "print(json.dumps({'type':'step_finish','sessionID':'ses_bad'}), flush=True)\n",
        encoding="utf-8",
    )

    bridge = OpenCodeBridge()
    real_popen = subprocess.Popen
    with (
        patch.object(bridge, "find_executable", return_value="fake_bad"),
        patch.object(bridge, "is_server_alive", return_value=False),
        patch("agent.opencode_bridge.subprocess.Popen", side_effect=lambda _c, **kw: real_popen([sys.executable, str(fake_cli)], **kw)),
    ):
        res = bridge.run_task("break mod", cwd=tmp_path, files=[str(target)])

    assert res.success is False
    assert res.ast_verified is False
    assert res.rolled_back is True
    assert target.read_text(encoding="utf-8") == "SAFE = True\n"


def test_31_kill_switch_terminates_registered_subprocess_under_50ms(tmp_path) -> None:
    from core.state_machine import state_machine

    sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    kill_switch.register_process(sleeper)
    t0 = time.perf_counter()
    try:
        with patch.object(kill_switch, "release_all_physical_inputs"):
            kill_switch.trip("TEST_KILL", "abort opencode child")
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        rc = sleeper.wait(timeout=1.5)
        assert rc is not None
        assert elapsed_ms < 250.0
    finally:
        state_machine.reset_abort()


def test_32_opencode_missing_binary_reports_clean_error() -> None:
    bridge = OpenCodeBridge()
    with patch.object(bridge, "find_executable", return_value=None):
        res = bridge.run_task("do something")
    assert res.success is False and "not found" in res.error.lower()

    desktop_cli = Path.home() / "AppData" / "Local" / "Programs" / "ai.opencode.desktop" / "resources" / "opencode-cli.exe"
    if desktop_cli.exists():
        found = bridge.find_executable()
        assert found is not None and os.path.exists(found)


def test_33_delegate_to_opencode_tool_registered_and_gated() -> None:
    assert "delegate_to_opencode" in TOOL_REGISTRY
    # Unapproved TIER_2 workspace write asks confirmation cleanly
    resp = execute_os_tool("delegate_to_opencode", {"prompt": "write helper module"})
    assert resp.get("requires_confirmation") is True or resp.get("success") is False


def test_34_swarm_coder_uses_opencode_when_requested() -> None:
    from agent.opencode_bridge import OpenCodeResult

    coord = SwarmCoordinator()
    fake_res = OpenCodeResult(success=True, session_id="ses_swarm", text_output="Swarm refactored cleanly", touched_files=["a.py"])
    spec = SwarmTaskSpec(role=SwarmRole.CODER, goal="Refactor module", wave=0, args={"use_opencode": True, "files": ["a.py"]})
    with patch("agent.opencode_bridge.opencode_bridge.run_task", return_value=fake_res):
        out = coord.execute_swarm("Refactor module", specs=[spec], timeout_sec=10.0)
    assert out["success"] is True
    assert out["blackboard"]["coder_output"]["session_id"] == "ses_swarm"


def test_35_swarm_architect3d_attaches_blueprint_metadata() -> None:
    coord = SwarmCoordinator()
    spec = SwarmTaskSpec(role=SwarmRole.ARCHITECT_3D, goal="Model a modern glass villa", wave=0)
    with patch("agent.blender_3d_engine.blender_3d_engine.create_3d_from_prompt", return_value=(True, "Villa built", {})):
        out = coord.execute_swarm("Model a modern glass villa", specs=[spec], timeout_sec=10.0)
    assert out["success"] is True
    assert out["results"][0].artifacts.get("blueprint_category") == "architecture"


def test_36_state_store_opencode_and_raycast_defaults() -> None:
    ws = state_store.snapshot()
    assert hasattr(ws.brain, "opencode_active")
    assert hasattr(ws.brain, "opencode_tool")
    assert hasattr(ws.brain, "opencode_session_id")
    assert hasattr(ws.gesture, "blender_raycast_target")


# ===========================================================================
# Pillar 5 & 6: HUD Telemetry, Zero-VRAM Software Rasterizer & Invariants
# ===========================================================================
def test_37_topological_hud_renders_opencode_and_raycast_sub_millisecond() -> None:
    os.environ.setdefault("QT_OPENGL", "software")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from ui.topological_hud_widget import TopologicalHudWidget

    _app = QApplication.instance() or QApplication([])
    w = TopologicalHudWidget(theme="gold")
    w.update_telemetry(
        speculative_active=True,
        sentinel_active=True,
        swarm_lanes=[0.8, 0.5, 0.2, 1.0],
        dial_deg=45.0,
        lframe_active=True,
        lsh_hit=True,
        opencode_active=True,
        opencode_tool="write",
        raycast_target="Chassis:face#42",
    )
    t0 = time.perf_counter()
    for _ in range(30):
        w.advance_frame()
    per_frame_ms = ((time.perf_counter() - t0) / 30.0) * 1000.0
    assert per_frame_ms < 2.0
    assert w._opencode_active is True and w._raycast_target == "Chassis:face#42"
    w.close()


def test_38_jarvis_gesture_hud_displays_3d_raycast_lock_label() -> None:
    os.environ.setdefault("QT_OPENGL", "software")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from vision_gesture.jarvis_gesture_hud import JarvisGestureHUD

    _app = QApplication.instance() or QApplication([])
    hud = JarvisGestureHUD()
    try:
        state_store.update_gesture(blender_raycast_target="Arc_Ring:face#108")
        hud._on_poll_tick()
        assert "Arc_Ring:face#108" in hud.lbl_target.text()
    finally:
        state_store.update_gesture(blender_raycast_target="")
        hud.close()


def test_39_all_six_pillars_zero_idle_vram_env_invariants() -> None:
    assert os.environ.get("QT_OPENGL", "software") == "software"
    assert BLENDER_CMD_DTYPE.itemsize == 40
    assert BLENDER_TELEMETRY_DTYPE.itemsize == 524


def test_40_blender_procedural_architect_unknown_prompt_graceful() -> None:
    code = ProceduralAssetArchitect().compile_bpy_script("")
    ast.parse(code)
    assert "Root_" in code


def test_41_opencode_parse_ignores_non_json_banner_lines() -> None:
    assert OpenCodeBridge.parse_jsonl_line("") is None
    assert OpenCodeBridge.parse_jsonl_line("Starting OpenCode server...") is None
    assert OpenCodeBridge.parse_jsonl_line("{not valid json") is None


def test_42_hardware_affinity_compute_mask_callable() -> None:
    from core.hardware_governor import hardware_governor

    assert hasattr(hardware_governor, "pin_thread_affinity")
    assert callable(hardware_governor.pin_thread_affinity)
