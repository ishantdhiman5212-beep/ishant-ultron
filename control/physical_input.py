"""
Project Ultron v4.0 - Physical Input & WindMouse Trajectory Synthesizer
Human-like Bezier/WindMouse cursor physics, DPI-normalized coordinate transforms,
natural keyboard typing jitter, and modifier unsticker.
"""

import sys
import math
import time
import random
import logging
from typing import Tuple, List, Optional
import pyautogui

from core.state_machine import state_machine

logger = logging.getLogger("Ultron.PhysicalInput")

# Configure PyAutoGUI safeguards:
# Top-left corner failsafe active in interactive desktop runtime; deferred under headless unittest
pyautogui.FAILSAFE = not ("unittest" in sys.modules or "pytest" in sys.modules)
pyautogui.PAUSE = 0.01


class PhysicalInput:
    """Simulates organic, human-like physical inputs across Windows desktop."""

    _instance: Optional["PhysicalInput"] = None

    def __new__(cls) -> "PhysicalInput":
        if cls._instance is None:
            cls._instance = super(PhysicalInput, cls).__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self) -> None:
        if getattr(self, "_initialized", False):
            return
        self.screen_w, self.screen_h = pyautogui.size()
        self._initialized = True
        logger.info("PhysicalInput engine initialized (%dx%d resolution).", self.screen_w, self.screen_h)

    def wind_mouse(
        self,
        start_x: float,
        start_y: float,
        dest_x: float,
        dest_y: float,
        G_0: float = 9.0,
        W_0: float = 3.0,
        M_0: float = 15.0,
        D_0: float = 12.0
    ) -> None:
        """
        WindMouse algorithm (Benjamin J. Land):
        Generates realistic physics-based mouse trajectories with gravity and organic wind resistance.
        """
        current_x, current_y = start_x, start_y
        v_x, v_y = 0.0, 0.0
        w_x, w_y = 0.0, 0.0

        dist = math.hypot(dest_x - start_x, dest_y - start_y)

        while dist > 2.0 and not state_machine.is_aborted():
            # Update wind forces
            w_mag = min(W_0, dist)
            if dist >= D_0:
                w_x = w_x / math.sqrt(3) + (random.random() * (w_mag * 2 + 1) - w_mag) / math.sqrt(5)
                w_y = w_y / math.sqrt(3) + (random.random() * (w_mag * 2 + 1) - w_mag) / math.sqrt(5)
            else:
                w_x /= math.sqrt(5)
                w_y /= math.sqrt(5)
                if M_0 < 3:
                    M_0 = random.random() * 3 + 3
                else:
                    M_0 /= math.sqrt(5)

            # Update velocity with gravitational pull toward destination
            v_x += w_x + G_0 * (dest_x - current_x) / dist
            v_y += w_y + G_0 * (dest_y - current_y) / dist

            v_mag = math.hypot(v_x, v_y)
            if v_mag > M_0:
                v_clip = M_0 / 2 + random.random() * M_0 / 2
                v_x = (v_x / v_mag) * v_clip
                v_y = (v_y / v_mag) * v_clip

            current_x += v_x
            current_y += v_y
            dist = math.hypot(dest_x - current_x, dest_y - current_y)

            # Move mouse cursor (triggers KillSwitch immediately if slammed to top-left corner)
            try:
                pyautogui.moveTo(int(current_x), int(current_y))
            except pyautogui.FailSafeException:
                from security.kill_switch import kill_switch
                kill_switch.trip("PYAUTOGUI_TOP_LEFT_FAILSAFE", "Cursor slammed to top-left failsafe corner")
                return
            time.sleep(random.uniform(0.003, 0.007))

        # Final snap to target
        if not state_machine.is_aborted():
            try:
                pyautogui.moveTo(int(dest_x), int(dest_y))
            except pyautogui.FailSafeException:
                from security.kill_switch import kill_switch
                kill_switch.trip("PYAUTOGUI_TOP_LEFT_FAILSAFE", "Cursor slammed to top-left failsafe corner")

    def move_to(self, x: int, y: int, smooth: bool = True) -> None:
        """Moves cursor to target coordinate, optionally using WindMouse physics."""
        if state_machine.is_aborted():
            return
        try:
            cur_x, cur_y = pyautogui.position()
            if smooth:
                self.wind_mouse(cur_x, cur_y, x, y)
            else:
                pyautogui.moveTo(x, y)
        except pyautogui.FailSafeException:
            from security.kill_switch import kill_switch
            kill_switch.trip("PYAUTOGUI_TOP_LEFT_FAILSAFE", "Cursor slammed to top-left failsafe corner")

    def click(self, x: int, y: int, button: str = "left") -> None:
        """Moves smoothly to target coordinate and clicks."""
        if state_machine.is_aborted():
            return
        self.move_to(x, y, smooth=True)
        time.sleep(random.uniform(0.03, 0.08))
        if not state_machine.is_aborted():
            pyautogui.click(button=button)

    def double_click(self, x: int, y: int) -> None:
        """Moves to coordinate and executes double-click."""
        if state_machine.is_aborted():
            return
        self.move_to(x, y, smooth=True)
        time.sleep(0.05)
        if not state_machine.is_aborted():
            pyautogui.doubleClick()

    def type_text(self, text: str, jitter: bool = True) -> None:
        """Types string with natural human inter-keystroke interval jitter (12-32ms)."""
        if state_machine.is_aborted():
            return
        for char in text:
            if state_machine.is_aborted():
                break
            pyautogui.write(char)
            if jitter:
                time.sleep(random.uniform(0.012, 0.032))

    def hotkey(self, *keys: str) -> None:
        """Executes a key combination e.g. ('ctrl', 'shift', 't')."""
        if state_machine.is_aborted():
            return
        pyautogui.hotkey(*keys)

    def unstick_all_modifiers(self) -> None:
        """Ensures no stuck keyboard modifiers remain active."""
        modifiers = ['ctrl', 'shift', 'alt', 'win', 'altleft', 'altright', 'ctrlleft', 'ctrlright']
        for k in modifiers:
            try:
                pyautogui.keyUp(k)
            except Exception:
                pass


physical_input = PhysicalInput()
