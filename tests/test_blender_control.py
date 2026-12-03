"""
Unit and Integration Tests for Ultron Autonomous Blender Control and 3D Modeling Engine
Hardware: ASUS TUF Gaming A15, Windows 11
"""

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from control.blender_controller import blender_controller, BlenderController
from agent.blender_3d_engine import blender_3d_engine, Blender3DEngine
from agent.dag_planner import dag_planner, ExecutionModality
from agent.omni_orchestrator import omni_orchestrator


class TestBlenderAutonomousControl(unittest.TestCase):
    """Verifies Blender discovery, script execution, 3D modeling, and DAG routing."""

    def test_01_blender_discovery(self):
        """Verify Blender executable is discovered on Ishu's machine."""
        is_avail = blender_controller.is_available()
        self.assertTrue(is_avail, "Blender executable should be discovered.")
        self.assertIsNotNone(blender_controller.blender_exe)
        self.assertTrue(os.path.exists(blender_controller.blender_exe))
        print(f"\n[PASS] Blender detected at: {blender_controller.blender_exe}")

    def test_02_bpy_headless_script_execution(self):
        """Verify executing a headless bpy script generates a 3D scene successfully."""
        test_script = """
import bpy
bpy.ops.object.select_all(action='SELECT')
bpy.ops.object.delete()
bpy.ops.mesh.primitive_cube_add(size=2.0, location=(0, 0, 0))
cube = bpy.context.active_object
cube.name = "Test_Ultron_Cube"
print("SUCCESS_ULTRON_TEST_CUBE")
"""
        ok, msg, meta = blender_controller.execute_bpy_script(test_script, in_background=True)
        self.assertTrue(ok, f"Script execution failed: {msg}")
        self.assertIn("SUCCESS_ULTRON_TEST_CUBE", meta.get("stdout", ""))
        print(f"[PASS] Headless bpy script executed in {meta.get('elapsed', 0):.2f}s")

    def test_03_physical_hotkey_dispatch(self):
        """Verify physical shortcuts return success status without throwing errors."""
        with patch("pyautogui.press") as mock_press, \
             patch("pyautogui.hotkey") as mock_hotkey, \
             patch("control.blender_controller.BlenderController.focus_blender", return_value=True):

            ok, msg = blender_controller.switch_mode("edit")
            self.assertTrue(ok)

            ok, msg = blender_controller.select_element_type("face")
            self.assertTrue(ok)

            ok, msg = blender_controller.transform("extrude", value=2.0, axis="z")
            self.assertTrue(ok)

            ok, msg = blender_controller.set_viewport_view("front")
            self.assertTrue(ok)

            ok, msg = blender_controller.set_shading("rendered")
            self.assertTrue(ok)
            print("[PASS] Physical shortcut actuation verified.")

    def test_04_blender_3d_engine_prompt_to_3d(self):
        """Verify Blender3DEngine generates valid bpy code from text prompt."""
        with patch.object(blender_controller, "execute_bpy_script") as mock_exec, \
             patch("agent.model_router.model_router.query_code_brain") as mock_qb:
            mock_qb.return_value = "```python\nimport bpy\nbpy.ops.mesh.primitive_cube_add()\n```"
            mock_exec.return_value = (True, "Scene loaded", {"script_path": "temp.py"})

            ok, msg, meta = blender_3d_engine.create_3d_from_prompt("Cyberpunk Katana Sword with Neon Edge")
            self.assertTrue(ok)
            self.assertTrue(blender_3d_engine.session_active)
            self.assertIn("import bpy", blender_3d_engine.last_script_code)
            print("[PASS] Prompt-to-3D engine synthesized valid bpy script.")

    def test_05_blender_3d_engine_iterative_editing(self):
        """Verify iterative conversational editing ('like ChatGPT Astra')."""
        with patch.object(blender_controller, "execute_bpy_script") as mock_exec, \
             patch("agent.model_router.model_router.query_code_brain") as mock_qb:
            mock_qb.return_value = "```python\nimport bpy\nobj = bpy.context.active_object\n```"
            mock_exec.return_value = (True, "Edit applied", {})

            # 1. Mode switch
            with patch("control.blender_controller.BlenderController.switch_mode", return_value=(True, "Switched")):
                ok, msg = blender_3d_engine.edit_3d_model("Switch to edit mode")
                self.assertTrue(ok)

            # 2. Conversational material directive
            ok, msg = blender_3d_engine.edit_3d_model("Make it metallic gold")
            self.assertTrue(ok)
            print("[PASS] Iterative 3D conversational editing verified.")

    def test_06_dag_planner_blender_routing(self):
        """Verify DAGPlanner routes Blender commands to WIN32_FAST_PATH."""
        blender_directives = [
            "In Blender make a 3D model of a cyber drone",
            "Open Blender",
            "Create 3D model from image C:/Users/test.png",
            "Use Blender to extrude the top face",
            "Make a 3D model of a sports car in Blender",
            "Export 3D model as gltf",
            "Refine the 3D model in Blender to look more real",
            "Make the 3D model look more real using keyboard and mouse",
        ]
        for d in blender_directives:
            plan = dag_planner.plan_task(d)
            self.assertGreaterEqual(len(plan.nodes), 1)
            self.assertEqual(
                plan.nodes[0].modality,
                ExecutionModality.WIN32_FAST_PATH,
                f"Directive '{d}' should route to WIN32_FAST_PATH."
            )
        print(f"[PASS] DAGPlanner routed all {len(blender_directives)} Blender directives to WIN32_FAST_PATH.")

    def test_07_omni_orchestrator_fast_path_blender_execution(self):
        """Verify OmniOrchestrator dispatches Blender actions."""
        with patch("control.blender_controller.blender_controller.is_available", return_value=True), \
             patch("agent.blender_3d_engine.blender_3d_engine.create_3d_from_prompt", return_value=(True, "Created 3D drone", {})):

            plan = dag_planner.plan_task("In Blender make 3D model of a drone")
            node = plan.nodes[0]
            result = omni_orchestrator._execute_win32_fast_path(node)
            self.assertTrue(result.success)
            self.assertIn("drone", result.message.lower())
            print("[PASS] OmniOrchestrator successfully dispatched Blender 3D creation fast-path.")

    def test_08_keyboard_mouse_refinement_operators(self):
        """Verify window-aware mouse & keyboard UI refinement operators work without opening new Blender processes."""
        with patch.object(blender_controller, "focus_blender", return_value=True), \
             patch.object(blender_controller, "get_blender_window_rect", return_value=(0, 0, 1920, 1080)), \
             patch("control.physical_input.physical_input.move_to"), \
             patch("control.physical_input.physical_input.click"), \
             patch("pyautogui.moveTo"), \
             patch("pyautogui.click"), \
             patch("pyautogui.press"), \
             patch("pyautogui.hotkey"), \
             patch("pyautogui.write"), \
             patch("pyautogui.scroll"), \
             patch("pyautogui.mouseDown"), \
             patch("pyautogui.mouseUp"):

            ok1, _ = blender_controller.apply_subdivision_ui(levels=2)
            ok2, _ = blender_controller.bevel_edges_ui(drag_px=24, segments=4)
            ok3, _ = blender_controller.subdivide_and_smooth_ui()
            ok4, _ = blender_controller.sculpt_stroke_ui(brush="clay")
            ok5, _ = blender_controller.orbit_viewport_mouse()
            ok6, _ = blender_controller.zoom_viewport_mouse(2)
            self.assertTrue(all([ok1, ok2, ok3, ok4, ok5, ok6]))
            print("[PASS] Blender keyboard & mouse UI refinement operators verified.")

    def test_09_vision_guided_mouse_keyboard_refinement_loop(self):
        """Verify Vision-guided live viewport screenshot -> keyboard/mouse refinement loop."""
        fake_frame = Path(__file__).parent / "fake_vp.webp"
        with patch.object(blender_controller, "focus_blender", return_value=True), \
             patch.object(blender_controller, "get_blender_window_rect", return_value=(0, 0, 1920, 1080)), \
             patch.object(blender_controller, "set_viewport_view", return_value=(True, "Framed")), \
             patch.object(blender_controller, "set_shading", return_value=(True, "Material")), \
             patch("vision.screen_grabber.screen_grabber.capture_region_to_disk", return_value=(fake_frame, 0)), \
             patch("vision.screen_grabber.screen_grabber.capture_screen_to_disk", return_value=(fake_frame, 0)), \
             patch("agent.model_router.model_router.query_brain_with_image") as mock_vis, \
             patch("control.physical_input.physical_input.move_to"), \
             patch("pyautogui.moveTo"), \
             patch("pyautogui.click"), \
             patch("pyautogui.press"), \
             patch("pyautogui.hotkey"), \
             patch("pyautogui.write"), \
             patch("pyautogui.scroll"), \
             patch("pyautogui.mouseDown"), \
             patch("pyautogui.mouseUp"):

            mock_vis.side_effect = [
                '{"action": "add_subsurf", "levels": 2, "reason": "Smooth blocky silhouette"}',
                '{"action": "bevel_edges", "drag_px": 25, "segments": 4, "reason": "Add realistic edge highlights"}',
                '{"action": "sculpt_stroke", "brush": "clay", "start_ratio": [0.40, 0.48], "end_ratio": [0.45, 0.52], "reason": "Add surface detail"}',
                '{"action": "finish", "reason": "Looks smooth and realistic"}',
            ]
            ok, msg = blender_3d_engine.refine_model_with_mouse_keyboard(goal="Realistic sci-fi helmet", max_steps=5)
            self.assertTrue(ok)
            self.assertIn("3 live mouse/keyboard refinements", msg)
            print(f"[PASS] Vision-guided refinement loop verified: {msg}")

    def test_10_refinement_routing_via_orchestrator(self):
        """Verify 'Refine the 3D model' routes to live mouse/keyboard refinement instead of regenerating a bpy script."""
        with patch("agent.blender_3d_engine.blender_3d_engine.refine_model_with_mouse_keyboard", return_value=(True, "Refined 3 passes")) as mock_ref, \
             patch("agent.blender_3d_engine.blender_3d_engine.create_3d_from_prompt") as mock_create:
            plan = dag_planner.plan_task("Refine the 3D model in Blender to look more real")
            node = plan.nodes[0]
            result = omni_orchestrator._execute_win32_fast_path(node)
            self.assertTrue(result.success)
            mock_ref.assert_called_once()
            mock_create.assert_not_called()
            print("[PASS] Refinement directive routed to mouse/keyboard refinement loop without overwriting script.")

    def test_11_socket_bridge_bezier_sculpt_and_gui_controls(self):
        """Verify bpy socket preamble, BlenderGUIController Bezier curves, Shift-Smooth, loop cuts, pan/zoom, & shaders."""
        from control.blender_controller import BlenderGUIController, blender_gui_controller
        self.assertIs(blender_gui_controller, blender_controller)
        self.assertIn("127.0.0.1", blender_controller._generate_socket_listener_preamble())

        # Cubic Bezier path smoothness & abort respect
        pts = BlenderGUIController._bezier_curve_points((100, 100), (150, 80), (220, 140), (300, 120), steps=20)
        self.assertEqual(len(pts), 21)
        self.assertEqual(pts[0], (100, 100))
        self.assertEqual(pts[-1], (300, 120))

        with patch.object(blender_controller, "focus_blender", return_value=True), \
             patch.object(blender_controller, "get_blender_window_rect", return_value=(0, 0, 1920, 1080)), \
             patch("control.physical_input.physical_input.move_to"), \
             patch("control.physical_input.physical_input.click"), \
             patch("pyautogui.moveTo"), \
             patch("pyautogui.click"), \
             patch("pyautogui.press"), \
             patch("pyautogui.hotkey"), \
             patch("pyautogui.keyDown"), \
             patch("pyautogui.keyUp"), \
             patch("pyautogui.write"), \
             patch("pyautogui.scroll"), \
             patch("pyautogui.mouseDown"), \
             patch("pyautogui.mouseUp"):

            self.assertTrue(blender_controller.pan_viewport_mouse()[0])
            self.assertTrue(blender_controller.zoom_viewport_drag()[0])
            self.assertTrue(blender_controller.set_viewport_view("opposite")[0])
            self.assertTrue(blender_controller.toggle_proportional_editing()[0])
            self.assertTrue(blender_controller.loop_cut_ui(cuts=3)[0])
            self.assertTrue(blender_controller.sculpt_stroke_ui(brush="crease", radius_delta=20, strength_delta=15, smooth_overlay=True)[0])
            self.assertTrue(blender_controller.tune_shader_sliders_ui(metallic=0.9, roughness=0.2, subsurface=0.1)[0])
        print("[PASS] Socket bridge, Bezier sculpt strokes, and BlenderGUIController verified.")


if __name__ == "__main__":
    unittest.main()
