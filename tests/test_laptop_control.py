"""
Test Suite: Project Ultron Sovereign Laptop Control & Desktop Automation Verification
Validates:
1. LaptopController app resolution & Start Menu discovery
2. Screenshot capture directly to Desktop
3. Desktop folder & file creation operations
4. System & window control routines
5. OmniOrchestrator fast-path routing (Actions vs Conversational)
"""

import os
import sys
import time
import unittest
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from control.laptop_controller import laptop_controller
from agent.omni_orchestrator import omni_orchestrator
from agent.dag_planner import dag_planner
from agent.schemas import ExecutionModality, ActionType
from core.state_machine import state_machine, AgentState


class TestLaptopControl(unittest.TestCase):
    """Verifies all laptop control capabilities and autonomous work execution."""

    @classmethod
    def setUpClass(cls):
        state_machine.transition_to(AgentState.STANDBY, reason="Test harness setup")

    def test_01_desktop_path_and_shortcuts_indexing(self):
        """Verifies correct Windows Desktop detection and Start Menu indexing."""
        self.assertTrue(laptop_controller.desktop_path.exists(), f"Desktop path does not exist: {laptop_controller.desktop_path}")
        self.assertGreater(len(laptop_controller._shortcut_cache), 5, "Start Menu shortcut cache should have indexed applications.")
        print(f"Verified Desktop Path: {laptop_controller.desktop_path}")
        print(f"Indexed {len(laptop_controller._shortcut_cache)} Start Menu shortcuts.")

    def test_02_app_resolution(self):
        """Verifies resolution of canonical and installed applications."""
        test_apps = ["notepad", "calc", "explorer", "code"]
        for app in test_apps:
            # We don't actually launch them all in batch, but check resolution logic
            raw = f"open {app}"
            self.assertFalse(omni_orchestrator._is_conversational_directive(raw), f"'{raw}' must NOT be treated as conversational QA!")

    def test_03_desktop_filesystem_operations(self):
        """Verifies creating folders, creating files, and listing files on Desktop."""
        test_folder = f"Ultron_Test_Dir_{int(time.time())}"
        test_file = f"Ultron_Test_Note_{int(time.time())}.txt"

        # 1. Create folder
        ok, msg = laptop_controller.create_desktop_folder(test_folder)
        self.assertTrue(ok, f"Failed creating folder: {msg}")
        folder_path = laptop_controller.desktop_path / test_folder
        self.assertTrue(folder_path.exists() and folder_path.is_dir())

        # 2. Create file
        ok, msg = laptop_controller.create_desktop_file(test_file, "Ultron Sovereign System Access Active.")
        self.assertTrue(ok, f"Failed creating file: {msg}")
        file_path = laptop_controller.desktop_path / test_file
        self.assertTrue(file_path.exists() and file_path.is_file())
        self.assertIn("Ultron Sovereign System Access Active.", file_path.read_text(encoding="utf-8"))

        # 3. List files
        ok, msg = laptop_controller.list_desktop_files()
        self.assertTrue(ok)
        self.assertIn("items on your Desktop", msg)

        # Cleanup
        try:
            if file_path.exists():
                file_path.unlink()
            if folder_path.exists():
                folder_path.rmdir()
        except Exception as e:
            print(f"Cleanup warning: {e}")

    def test_04_screenshot_capture(self):
        """Verifies capturing desktop screenshot directly to user's Desktop."""
        ok, msg = laptop_controller.take_screenshot()
        self.assertTrue(ok, f"Screenshot capture failed: {msg}")
        self.assertIn("Screenshot saved to your Desktop", msg)

        # Check for newly created Ultron_Screenshot_*.png
        found = list(laptop_controller.desktop_path.glob("Ultron_Screenshot_*.png"))
        self.assertTrue(len(found) > 0, "Screenshot file not found on Desktop!")
        latest_screenshot = max(found, key=lambda p: p.stat().st_mtime)
        file_size = latest_screenshot.stat().st_size
        self.assertGreater(file_size, 5000, "Screenshot file size too small (expected > 5KB).")
        print(f"Verified Screenshot Saved: {latest_screenshot.name} ({file_size / 1024:.1f} KB)")

        # Cleanup test screenshot
        try:
            latest_screenshot.unlink()
        except Exception:
            pass

    def test_05_intent_routing_laptop_vs_conversational(self):
        """Verifies that laptop commands are routed to Laptop Control and QA to Conversational."""
        laptop_commands = [
            ("open notepad", ExecutionModality.WIN32_FAST_PATH),
            ("open visual studio code", ExecutionModality.WIN32_FAST_PATH),
            ("open chrome", ExecutionModality.WIN32_FAST_PATH),
            ("close active window", ExecutionModality.WIN32_FAST_PATH),
            ("take a screenshot", ExecutionModality.WIN32_FAST_PATH),
            ("type hello world", ExecutionModality.WIN32_FAST_PATH),
            ("press enter", ExecutionModality.WIN32_FAST_PATH),
            ("volume up", ExecutionModality.WIN32_FAST_PATH),
            ("mute volume", ExecutionModality.WIN32_FAST_PATH),
            ("create folder named Research on desktop", ExecutionModality.WIN32_FAST_PATH),
            ("search for python tutorials on google", ExecutionModality.BROWSER_CDP)
        ]
        for cmd, expected_modality in laptop_commands:
            is_conv = omni_orchestrator._is_conversational_directive(cmd)
            self.assertFalse(is_conv, f"Command '{cmd}' should be identified as Laptop Action, but got Conversational!")
            plan = dag_planner.plan_task(cmd)
            self.assertEqual(plan.nodes[0].modality, expected_modality, f"'{cmd}' should be routed to {expected_modality}")

        conversational_queries = [
            "What is the theory of general relativity?",
            "Explain quantum superposition",
            "Who was Leonardo da Vinci?",
            "What are the benefits of neural networks?"
        ]
        for q in conversational_queries:
            is_conv = omni_orchestrator._is_conversational_directive(q)
            self.assertTrue(is_conv, f"Query '{q}' should be identified as Conversational QA!")

    def test_06_end_to_end_orchestrator_laptop_execution(self):
        """Verifies executing a real laptop action through OmniOrchestrator end-to-end."""
        test_folder_name = f"AutoWork_{int(time.time())}"
        directive = f"Create folder named {test_folder_name} on desktop"

        result = omni_orchestrator.execute_directive(directive, origin_source="voice_stt")
        self.assertTrue(result.success, f"Directive failed: {result.error}")
        self.assertIn("Created folder", result.message)

        # Verify folder exists on Desktop
        folder_path = laptop_controller.desktop_path / test_folder_name
        self.assertTrue(folder_path.exists())

        # Cleanup
        try:
            folder_path.rmdir()
        except Exception:
            pass

    def test_07_compound_workflow_decomposition(self):
        """Verifies multi-action compound directives are decomposed into sequential DAG nodes."""
        compound_directives = [
            ("open notepad and type Hello Ultron", 2),
            ("take a screenshot, then open desktop", 2),
            ("create folder named TestDAG on desktop and then open desktop", 2)
        ]
        for directive, expected_node_count in compound_directives:
            plan = dag_planner.plan_task(directive)
            self.assertEqual(len(plan.nodes), expected_node_count,
                             f"Directive '{directive}' should produce {expected_node_count} nodes, got {len(plan.nodes)}")
            self.assertEqual(plan.nodes[1].dependencies, ["node_1"], "Node 2 must depend on Node 1 sequentially")
            print(f"Verified Compound Decomposition for '{directive}': {[n.title for n in plan.nodes]}")

    def test_08_hardware_and_clipboard_intelligence(self):
        """Verifies battery telemetry, network IP, system time, and clipboard operations."""
        # Battery Telemetry
        ok, msg = laptop_controller.get_battery_status()
        self.assertTrue(ok)
        self.assertIn("Battery is at", msg)
        print(f"Verified Battery Telemetry: {msg}")

        # Network IP
        ok, msg = laptop_controller.get_network_status()
        self.assertTrue(ok)
        self.assertIn("Local IPv4 address is", msg)
        print(f"Verified Network Status: {msg}")

        # Current Time / Date
        ok, msg = laptop_controller.get_current_time_date()
        self.assertTrue(ok)
        self.assertIn("The current time is", msg)
        print(f"Verified System Time: {msg}")

        # Clipboard Read & Write
        test_clip = "Project Ultron Intelligence Matrix Active 2026."
        ok_w, msg_w = laptop_controller.write_clipboard(test_clip)
        self.assertTrue(ok_w)
        ok_r, msg_r = laptop_controller.read_clipboard()
        self.assertTrue(ok_r)
        self.assertIn("Project Ultron Intelligence Matrix Active", msg_r)
        print(f"Verified Clipboard Operations: {msg_r}")


if __name__ == "__main__":
    unittest.main()
