"""
Test Suite: Autonomous In-App Execution, Physical Mouse & Keypad Control
Verifies:
1. Direct Physical Mouse Actuation (Click, Double Click, Right Click, Move, Scroll)
2. Direct Physical Keypad & Keyboard Actuation (Type, Hotkeys, Modifiers)
3. Autonomous In-App Execution Engine (Focusing app, typing text, auto-saving)
4. End-to-end execution through OmniOrchestrator DAG Planner
"""

import sys
import time
import unittest
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from control.laptop_controller import laptop_controller
from control.physical_input import physical_input
from agent.omni_orchestrator import omni_orchestrator
from agent.dag_planner import DAGPlanner


class TestAutonomousAppAndMouseControl(unittest.TestCase):

    def setUp(self):
        self.planner = DAGPlanner()

    def test_01_mouse_move_and_coordinates(self):
        """Verifies physical mouse movement to coordinates."""
        ok, msg = laptop_controller.mouse_move(400, 300)
        self.assertTrue(ok)
        self.assertIn("400, 300", msg)

    def test_02_mouse_scroll(self):
        """Verifies mouse scroll up and down actuation."""
        ok_down, msg_down = laptop_controller.mouse_scroll("down", amount=2)
        self.assertTrue(ok_down)
        self.assertIn("down", msg_down)

        ok_up, msg_up = laptop_controller.mouse_scroll("up", amount=2)
        self.assertTrue(ok_up)
        self.assertIn("up", msg_up)

    def test_03_mouse_clicks(self):
        """Verifies click, right click, and double click."""
        ok_click, msg_click = laptop_controller.mouse_click(coords=(500, 400))
        self.assertTrue(ok_click)
        self.assertIn("500, 400", msg_click)

        ok_right, msg_right = laptop_controller.mouse_right_click(coords=(520, 420))
        self.assertTrue(ok_right)

        ok_double, msg_double = laptop_controller.mouse_double_click(coords=(500, 400))
        self.assertTrue(ok_double)

    def test_04_dag_planner_in_app_routing(self):
        """Verifies that in-app directives are mapped to Win32 Fast-Path laptop control."""
        plan1 = self.planner.plan_task("in notepad write meeting notes and save it")
        self.assertGreater(len(plan1.nodes), 0)
        self.assertEqual(plan1.nodes[0].modality.value, "WIN32_FAST_PATH")

        plan2 = self.planner.plan_task("use chrome to search ai news")
        self.assertGreater(len(plan2.nodes), 0)
        self.assertEqual(plan2.nodes[0].modality.value, "WIN32_FAST_PATH")

        plan3 = self.planner.plan_task("click on File")
        self.assertGreater(len(plan3.nodes), 0)
        self.assertEqual(plan3.nodes[0].modality.value, "WIN32_FAST_PATH")

        plan4 = self.planner.plan_task("scroll down")
        self.assertGreater(len(plan4.nodes), 0)
        self.assertEqual(plan4.nodes[0].modality.value, "WIN32_FAST_PATH")

    def test_05_autonomous_in_app_execution(self):
        """Verifies autonomous in-app execution engine focusing and typing into app."""
        # Test autonomous in-app typing into Notepad
        ok, msg = laptop_controller.use_app_and_execute("In Notepad, type Hello Ishu from Ultron Autonomous Engine and save it")
        self.assertTrue(ok)
        self.assertIn("Notepad", msg)

    def test_06_omni_orchestrator_in_app_end_to_end(self):
        """Verifies end-to-end execution of in-app directive through master orchestrator."""
        result = omni_orchestrator.execute_directive(
            "In Notepad type Autonomous AI Companion is Active and save it",
            origin_source="voice_stt"
        )
        self.assertTrue(result.success)
        self.assertTrue("Saved" in result.message or "Notepad" in result.message)

    def test_07_omni_orchestrator_mouse_control_end_to_end(self):
        """Verifies end-to-end execution of mouse click directive."""
        result = omni_orchestrator.execute_directive("click on screen", origin_source="voice_stt")
        self.assertTrue(result.success)


if __name__ == "__main__":
    unittest.main()
