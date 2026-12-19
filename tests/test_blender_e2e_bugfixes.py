"""
Project Ultron CHRONOS-OMEGA v35.0 - End-to-End Blender 3D Bugfix & Upgrade Verification Suite
Covers all 6 confirmed autonomous 3D creation runtime fixes and 4 architectural upgrades:
  1. Codegen `thinking_budget=0`, Hydra failover, fence extraction, 3-line AST salvage, `validate_bpy_ast`, self-repair
  2. Headless `--python-exit-code 1` error surfacing, upfront AST guard & socket PING readiness barrier
  3. Regex 3D creation / edit / export intent routing in `OmniOrchestrator`, `DAGPlanner`, `SwarmCoordinator`
  4. `setup_studio_cinematic_rig()` ground snapping (`min_z==0`) & primary `MESH` active_object guarantee + refine guard
  5. `ultron_blender_telem_v21` (524B) & `ultron_blender_cmd_v35` (40B) SeqLock round-trip + timer hook + 2x2 WebP critic
  6. All 8 procedural archetypes running cleanly in Blender 5.3.0 (zero `use_nodes` warnings) & live socket export priority
"""

from __future__ import annotations

import ast
import json
import os
import socket
import subprocess
import tempfile
import threading
import time
import types
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from agent.blender_3d_engine import Blender3DEngine
from agent.blender_procedural_architect import ProceduralAssetArchitect, blender_architect
from agent.blender_visual_critic import (
    BLENDER_CMD_DTYPE,
    BLENDER_TELEMETRY_DTYPE,
    BlenderCommandBridge,
    BlenderOpCode,
    BlenderTelemetryBridge,
    BlenderVisualCritic,
)
from agent.dag_planner import dag_planner as agent_dag_planner
from agent.model_router import ModelRouter
from agent.omni_orchestrator import omni_orchestrator
from agent.schemas import ExecutionModality
from brain.swarm_coordinator import SwarmCoordinator, SwarmRole
from control.blender_controller import BlenderController, blender_controller


# ---------------------------------------------------------------------------
# BUG #1 & UPGRADES #1/#2: CODEGEN, AST SALVAGE, THINKING BUDGET & BLENDER 5.3 COMPAT
# ---------------------------------------------------------------------------


def test_01_extract_truncated_fenced_and_3line_ast_salvage() -> None:
    eng = Blender3DEngine()

    # Unclosed ```python fence truncated mid-expression on line 3
    truncated = (
        "```python\n"
        "import bpy\n"
        "bpy.ops.mesh.primitive_cube_add(size=1.2)\n"
        "scene = bpy.context.\n"
    )
    extracted = eng._extract_python_code(truncated)
    assert "```" not in extracted
    assert eng.validate_bpy_ast(extracted) is True
    assert "bpy.ops.mesh.primitive_cube_add" in extracted

    # Completely garbled truncation > 3 broken lines fails validate_bpy_ast cleanly
    broken = "```python\nimport bpy\na = (\nb = [\nc = {\nd = (\n"
    assert eng.validate_bpy_ast(broken) is False
    # Single-statement script rejected by validate_bpy_ast (requires >= 2 statements)
    assert eng.validate_bpy_ast("import bpy\n") is False


def test_02_model_router_thinking_budget_zero_and_hydra_failover() -> None:
    mr = ModelRouter()
    mr.gemini_key = "fake-gemini-key"
    captured_cfg = {}

    class FakeResp:
        text = "scene = bpy.context."  # Invalid/truncated AST from primary Gemini

    class FakeModels:
        def generate_content(self, *, model, contents, config):
            captured_cfg["config"] = config
            return FakeResp()

    fake_client = types.SimpleNamespace(models=FakeModels())
    mr._genai_client = fake_client

    with patch.object(mr, "_ensure_genai_client", return_value=fake_client), \
         patch("brain.model_arbitrator.model_arbitrator.generate") as mock_hydra:
        mock_hydra.return_value = types.SimpleNamespace(
            text="```python\nimport bpy\nbpy.ops.mesh.primitive_uv_sphere_add()\n```"
        )
        out = mr.query_code_brain("Build a chrome sphere", max_tokens=2048)

    assert "uv_sphere" in out
    cfg = captured_cfg.get("config")
    assert cfg is not None
    assert getattr(cfg, "max_output_tokens", 0) >= 8192
    tc = getattr(cfg, "thinking_config", None)
    if tc is not None:
        assert getattr(tc, "thinking_budget", None) == 0


def test_03_create_3d_falls_back_on_invalid_ast_or_failed_smoke() -> None:
    eng = Blender3DEngine()
    with patch("agent.model_router.model_router.query_code_brain", side_effect=[
        "Here is an explanation without code at all",
        "Still broken prose",
    ]), patch.object(blender_controller, "execute_bpy_script", return_value=(True, "ok", {})) as mock_exec:
        ok, _msg, _meta = eng.create_3d_from_prompt("Build a futuristic sports car", in_background=True, auto_refine=False)

    assert ok is True
    assert "Vehicle_Aero_Chassis" in eng.last_script_code
    assert mock_exec.call_count == 1


def test_04_self_healing_traceback_repair_and_blender5_compat_shim() -> None:
    eng = Blender3DEngine()
    arch = ProceduralAssetArchitect()

    legacy_llm = (
        "import bpy\n"
        "mat = bpy.data.materials.new('M')\n"
        "mat.use_nodes = True\n"
        "bsdf = mat.node_tree.nodes.get('Principled BSDF')\n"
        "bsdf.inputs['Emission'].default_value = (0.1, 0.9, 1.0, 1.0)\n"
        "bpy.context.scene.render.engine = 'BLENDER_EEVEE_NEXT'\n"
    )
    compat = arch.normalize_blender5_compat(legacy_llm)
    assert "mat.use_nodes = True" not in compat or "getattr(mat, 'node_tree'" in compat
    assert "ultron_set_bsdf_input(bsdf, 'Emission'" in compat
    assert "ultron_set_render_engine('BLENDER_EEVEE_NEXT')" in compat

    with patch("agent.model_router.model_router.query_code_brain", side_effect=[
        "```python\nimport bpy\nraise RuntimeError('bad api')\n```",
        "```python\nimport bpy\nbpy.ops.mesh.primitive_cube_add(size=1.5)\n```",
    ]), patch.object(blender_controller, "execute_bpy_script", side_effect=[
        (False, "Traceback (most recent call last):\nRuntimeError: bad api", {}),  # initial smoke fails
        (True, "ok", {}),  # repaired smoke passes
        (True, "gui ok", {"socket_ready": True}),  # final GUI launch
    ]) as mock_exec, patch.object(eng, "_run_visual_critic_loop", return_value=0), \
         patch.object(eng, "_save_recovery_checkpoint", return_value=""):
        ok, _msg, _meta = eng.create_3d_from_prompt("Make a glowing cube", auto_refine=False)

    assert ok is True
    assert "primitive_cube_add" in eng.last_script_code
    assert mock_exec.call_count == 3


# ---------------------------------------------------------------------------
# BUG #2: HEADLESS CRASH PROPAGATION & SOCKET PING READINESS BARRIER
# ---------------------------------------------------------------------------


def test_05_headless_blender_runtime_error_returns_false_with_exit_code_1() -> None:
    if not blender_controller.is_available():
        pytest.skip("Blender executable not present on host")

    # Syntax error caught immediately without launching Blender
    bad_syn_ok, bad_syn_msg, meta_syn = blender_controller.execute_bpy_script("import bpy\ndef broken(:\n", in_background=True)
    assert bad_syn_ok is False
    assert meta_syn.get("syntax_error") is True
    assert "SyntaxError" in bad_syn_msg

    # Unhandled RuntimeError caught via `--python-exit-code 1` + traceback detection
    ok, msg, meta = blender_controller.execute_bpy_script(
        'import bpy\nraise RuntimeError("boom_test_v35")\n',
        in_background=True,
        timeout=45.0,
    )
    assert ok is False
    assert "boom_test_v35" in msg or meta.get("traceback_detected") is True or meta.get("returncode", 0) != 0


def test_06_gui_socket_ping_readiness_barrier() -> None:
    ctrl = BlenderController()
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(4)
    port = int(srv.getsockname()[1])
    ctrl.socket_port = port
    stop_evt = threading.Event()

    def _mock_blender_srv() -> None:
        srv.settimeout(0.1)
        while not stop_evt.is_set():
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            data = conn.recv(1024).decode("utf-8", errors="ignore")
            req = json.loads(data.strip())
            if req.get("ping"):
                conn.sendall((json.dumps({"ok": True, "pong": True}) + "\n").encode("utf-8"))
            else:
                conn.sendall((json.dumps({"ok": True, "stdout": ""}) + "\n").encode("utf-8"))
            conn.close()

    t = threading.Thread(target=_mock_blender_srv, daemon=True)
    t.start()
    try:
        assert ctrl.ping_socket_bridge(timeout=0.5) is True

        # Non-int / mocked Popen with immediate PING barrier check
        fake_proc = MagicMock()
        fake_proc.pid = 999999
        fake_proc.poll.return_value = None
        with patch.object(ctrl, "is_available", return_value=True), \
             patch.object(ctrl, "is_socket_bridge_alive", return_value=False), \
             patch.object(ctrl, "wait_for_blender_window", return_value=True), \
             patch("subprocess.Popen", return_value=fake_proc):
            ok, _msg, meta = ctrl.execute_bpy_script("import bpy\nx = 1\n", in_background=False)
        assert ok is True
        assert meta.get("socket_ready") is True
    finally:
        stop_evt.set()
        srv.close()
        t.join(timeout=1.0)


# ---------------------------------------------------------------------------
# BUG #3: REGEX 3D ROUTING IN OMNI ORCHESTRATOR, DAG PLANNER & SWARM
# ---------------------------------------------------------------------------


def test_07_regex_3d_intent_routing_and_export_preservation() -> None:
    creation_prompts = [
        "create a futuristic sports car in blender",
        "make a house in blender",
        "build a 3d drone",
    ]
    for prompt in creation_prompts:
        plan = agent_dag_planner.plan_task(prompt)
        assert plan.nodes[0].modality == ExecutionModality.WIN32_FAST_PATH, f"Expected WIN32_FAST_PATH for {prompt}"
        with patch("agent.blender_3d_engine.blender_3d_engine.create_3d_from_prompt", return_value=(True, "Created 3D", {})) as mock_create, \
             patch("control.laptop_controller.laptop_controller.use_app_and_execute") as mock_app:
            res = omni_orchestrator._execute_win32_fast_path(plan.nodes[0])
        assert res.success is True
        mock_create.assert_called_once()
        mock_app.assert_not_called()

    # Export must NOT hijack into create_3d_from_prompt
    exp_plan = agent_dag_planner.plan_task("export model as glb in blender")
    with patch("agent.blender_3d_engine.blender_3d_engine.export_model", return_value=(True, "Exported glb")) as mock_exp, \
         patch("agent.blender_3d_engine.blender_3d_engine.create_3d_from_prompt") as mock_create:
        res_exp = omni_orchestrator._execute_win32_fast_path(exp_plan.nodes[0])
    assert res_exp.success is True
    mock_exp.assert_called_once_with("gltf")
    mock_create.assert_not_called()

    # SwarmCoordinator recognizes creative 3D tasks without literal "3d model" phrase
    sc = SwarmCoordinator()
    specs = sc.partition_goal("build a 3d futuristic drone and write report")
    roles = {s.role for s in specs}
    assert SwarmRole.ARCHITECT_3D in roles
    assert SwarmRole.SCRIBE in roles


# ---------------------------------------------------------------------------
# BUG #4: ACTIVE MESH SELECTION & GROUND CONTACT IN LIVE BLENDER 5.3.0
# ---------------------------------------------------------------------------


def test_08_studio_rig_selects_primary_mesh_and_snaps_ground_in_blender53() -> None:
    if not blender_controller.is_available():
        pytest.skip("Blender executable not present on host")

    script = (
        blender_architect.compile_bpy_script("Design a futuristic sports car")
        + "\nimport bpy, mathutils\n"
        + "ao = bpy.context.view_layer.objects.active\n"
        + "assert ao is not None and ao.type == 'MESH', f'Active was {ao}'\n"
        + "meshes = [o for o in bpy.context.scene.objects if o.type == 'MESH' and not o.hide_render and not o.get('_ultron_cutter')]\n"
        + "bpy.context.view_layer.update()\n"
        + "min_z = min((o.matrix_world @ mathutils.Vector(c)).z for o in meshes for c in o.bound_box)\n"
        + "assert abs(min_z) < 0.01, f'min_z={min_z}'\n"
        + "print('ASSERT_RIG_MESH_GROUND_OK')\n"
    )
    ok, msg, meta = blender_controller.execute_bpy_script(script, in_background=True, timeout=45.0)
    assert ok is True, msg
    assert "ASSERT_RIG_MESH_GROUND_OK" in meta.get("stdout", "")


def test_09_refine_model_defensive_mesh_selection_guard() -> None:
    eng = Blender3DEngine()
    with patch.object(blender_controller, "focus_blender", return_value=True), \
         patch.object(blender_controller, "is_socket_bridge_alive", return_value=True), \
         patch.object(blender_controller, "send_bpy_command", return_value=(True, {})) as mock_send, \
         patch.object(blender_controller, "set_viewport_view", return_value=(True, "Framed")), \
         patch.object(blender_controller, "set_shading", return_value=(True, "Material")), \
         patch.object(blender_controller, "get_blender_window_rect", return_value=(0, 0, 1280, 720)), \
         patch("vision.screen_grabber.screen_grabber.capture_region_to_disk", return_value=(Path("fake.png"), 0)), \
         patch("agent.model_router.model_router.query_brain_with_image", return_value='{"action": "finish"}'):
        ok, _msg = eng.refine_model_with_mouse_keyboard("Polish mesh", max_steps=1)

    assert ok is True
    assert mock_send.call_count >= 1
    assert "objects.active" in mock_send.call_args_list[0][0][0]


# ---------------------------------------------------------------------------
# BUG #5: TELEMETRY (524B) & COMMAND (40B) SHM SEQLOCK ROUND-TRIP + CRITIC WEBP
# ---------------------------------------------------------------------------


def test_10_shm_telem_and_cmd_seqlock_roundtrip_and_timer_hook() -> None:
    t_name = f"test_telem_{os.getpid()}_{int(time.time() * 1000)}"
    c_name = f"test_cmd_{os.getpid()}_{int(time.time() * 1000)}"
    tb = BlenderTelemetryBridge(shm_name=t_name, create=True)
    cb = BlenderCommandBridge(shm_name=c_name, create=True)
    try:
        assert BLENDER_TELEMETRY_DTYPE.itemsize == 524
        assert BLENDER_CMD_DTYPE.itemsize == 40

        seq_t = tb.publish_scene_stats(
            aabbs=[((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))],
            poly_count=256,
            non_manifold_edges=0,
            bvh_overlap_pairs=0,
            cutter_mask=2,
            hit_valid=True,
            hit_obj_name="Primary_Chassis_Hull",
            hit_face_idx=12,
        )
        assert seq_t >= 2
        row_t = tb.read_latest_stats()
        assert row_t is not None
        assert int(row_t["poly_count"]) == 256
        assert int(row_t["cutter_mask"]) == 2
        ray = tb.read_latest_raycast()
        assert ray is not None and ray["obj_name"] == "Primary_Chassis_Hull" and ray["face_idx"] == 12

        seq_c = cb.send_command(
            int(BlenderOpCode.AIR_DIAL_MODIFIER),
            axis_mask=0b111,
            delta_vec=(0.1, -0.2, 0.3),
            dial_deg=15.5,
            screen_xy=(640, 360),
            param_val=0.25,
        )
        assert seq_c >= 1
        row_c = cb.read_latest_command()
        assert row_c is not None
        assert int(row_c["op_code"]) == int(BlenderOpCode.AIR_DIAL_MODIFIER)
        assert abs(float(row_c["dial_deg"]) - 15.5) < 1e-4

        snippet = BlenderTelemetryBridge.build_bpy_timer_hook_snippet(shm_name=t_name, cmd_shm_name=c_name)
        ast.parse(snippet)
        assert "_UL_TELEM_STRUCT" in snippet
        assert "_UL_CMD_STRUCT" in snippet
        assert "_ul_apply_cmd" in snippet
    finally:
        tb.close()
        cb.close()


def test_11_visual_critic_loop_forwards_2x2_webp() -> None:
    eng = Blender3DEngine()
    fake_webp = b"RIFF\x00\x00\x00\x00WEBPfake"
    with patch.object(eng, "_capture_2x2_viewport_webp", return_value=fake_webp), \
         patch("agent.blender_visual_critic.blender_visual_critic.critique_and_repair", return_value={
             "passed": True, "geometric": None, "patch_code": "", "telemetry_stats": None
         }) as mock_crit:
        patches = eng._run_visual_critic_loop("Check drone framing", max_passes=2)

    assert patches == 0
    mock_crit.assert_called_once()
    assert mock_crit.call_args.kwargs.get("composite_webp") == fake_webp


# ---------------------------------------------------------------------------
# BUG #6: ALL 8 PROCEDURAL ARCHETYPES IN BLENDER 5.3.0 & LIVE SOCKET EXPORT PRIORITY
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "prompt,expected_cat",
    [
        ("Build a futuristic sports car", "vehicle"),
        ("Create a sleek orbital rocket ship", "aerospace"),
        ("Sculpt an armored dragon creature", "organic_creature"),
        ("Design an iron man sci-fi helmet", "prop_helmet"),
        ("Build a rocky crystal monolith terrain landscape", "environment"),
        ("Build a detailed sci-fi heavy mech drone", "hard_surface_mech"),
        ("Model a modern two-story glass villa", "architecture"),
        ("Create a cybernetic katana sword", "weapon"),
    ],
)
def test_12_all_8_archetypes_execute_cleanly_in_blender_53(prompt: str, expected_cat: str) -> None:
    if not blender_controller.is_available():
        pytest.skip("Blender executable not present on host")

    bp = blender_architect.compile_prompt_blueprint(prompt)
    assert bp.category == expected_cat
    script = (
        blender_architect.compile_bpy_script(prompt)
        + "\nimport bpy\n"
        + "ao = bpy.context.view_layer.objects.active\n"
        + "assert ao is not None and ao.type == 'MESH'\n"
    )
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(script)
        p = f.name
    try:
        proc = subprocess.run(
            [blender_controller.blender_exe, "-b", "--python-exit-code", "1", "--python", p],
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert proc.returncode == 0, f"{expected_cat} failed:\n{proc.stderr}"
        assert "Material.use_nodes" not in (proc.stderr or "")
    finally:
        os.unlink(p)


def test_13_export_model_prioritizes_live_socket_over_headless_replay(tmp_path) -> None:
    eng = Blender3DEngine()
    eng.last_script_code = "import bpy\nbpy.ops.mesh.primitive_cube_add()"
    out_file = tmp_path / "live_model.glb"

    def _fake_socket_export(code: str, timeout: float = 20.0):
        out_file.write_bytes(b"glTF_LIVE_SCENE_WITH_EDITS")
        return True, {"ok": True, "stdout": "Export SUCCESS"}

    with patch.object(blender_controller, "is_socket_bridge_alive", return_value=True), \
         patch.object(blender_controller, "send_bpy_command", side_effect=_fake_socket_export) as mock_sock, \
         patch.object(blender_controller, "execute_bpy_script") as mock_headless:
        ok, msg = eng.export_model(fmt="gltf", output_path=str(out_file))

    assert ok is True
    assert "live 3d model" in msg.lower()
    mock_sock.assert_called_once()
    mock_headless.assert_not_called()


def test_14_live_blender53_timer_hook_writes_shm_telemetry_and_consumes_cmd() -> None:
    if not blender_controller.is_available():
        pytest.skip("Blender executable not present on host")

    t_name = f"live_telem_{os.getpid()}_{int(time.time() * 1000)}"
    c_name = f"live_cmd_{os.getpid()}_{int(time.time() * 1000)}"
    tb = BlenderTelemetryBridge(shm_name=t_name, create=True)
    cb = BlenderCommandBridge(shm_name=c_name, create=True)
    try:
        # Enqueue a 6-DoF delta translate command (+2.5 on X) before Blender executes timer tick
        cb.send_command(int(BlenderOpCode.TRANSFORM_6DOF), delta_vec=(2.5, 0.0, 0.0))

        script = (
            "import bpy\n"
            "bpy.ops.mesh.primitive_cube_add(location=(0.0, 0.0, 1.0))\n"
            + BlenderTelemetryBridge.build_bpy_timer_hook_snippet(shm_name=t_name, cmd_shm_name=c_name)
            + "\n_ultron_scene_timer()\n"
            + "print('OBJ_X_AFTER_CMD:', round(bpy.context.active_object.location.x, 3))\n"
        )
        ok, msg, meta = blender_controller.execute_bpy_script(script, in_background=True, timeout=45.0)
        assert ok is True, msg
        assert "OBJ_X_AFTER_CMD: 2.5" in meta.get("stdout", "")

        stats = tb.read_latest_stats()
        assert stats is not None
        assert int(stats["obj_count"]) >= 1
        assert int(stats["poly_count"]) >= 6
    finally:
        tb.close()
        cb.close()
