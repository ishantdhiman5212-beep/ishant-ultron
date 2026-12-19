"""
Ultron Sovereign System - Autonomous Blender Controller
Hardware Optimization: ASUS TUF Gaming A15 (RTX 3050 Laptop GPU, 16GB DDR5, AMD Ryzen 7 7435HS)
Sub-System: Control Bridge / 3D DCC Automation & Physical Input Actuation
"""

import os
import ast
import sys
import glob
import json
import time
import socket
import shutil
import logging
import subprocess
import tempfile
from pathlib import Path
from typing import Optional, Tuple, Dict, Any, List

import pyautogui
pyautogui.FAILSAFE = not ("unittest" in sys.modules or "pytest" in sys.modules)

try:
    import pydirectinput as _pydirectinput  # Optional hardware scan-code driver
except Exception:
    _pydirectinput = None

from core.state_machine import state_machine
from control.physical_input import physical_input

logger = logging.getLogger("Ultron.BlenderController")

# Known Blender paths on Windows
STANDARD_BLENDER_PATHS = [
    r"C:\Users\Ishant Dhiman\Blender\blender.exe",
    r"C:\Program Files\Blender Foundation\Blender 5.4\blender.exe",
    r"C:\Program Files\Blender Foundation\Blender 5.3\blender.exe",
    r"C:\Program Files\Blender Foundation\Blender 5.2\blender.exe",
    r"C:\Program Files\Blender Foundation\Blender 5.1\blender.exe",
    r"C:\Program Files\Blender Foundation\Blender 5.0\blender.exe",
    r"C:\Program Files\Blender Foundation\Blender 4.5\blender.exe",
    r"C:\Program Files\Blender Foundation\Blender 4.4\blender.exe",
    r"C:\Program Files\Blender Foundation\Blender 4.3\blender.exe",
    r"C:\Program Files\Blender Foundation\Blender 4.2\blender.exe",
    r"C:\Program Files\Blender Foundation\Blender 4.1\blender.exe",
    r"C:\Program Files\Blender Foundation\Blender 4.0\blender.exe",
    r"C:\Program Files\Blender Foundation\Blender 3.6\blender.exe",
    r"C:\Program Files\Steam\steamapps\common\Blender\blender.exe"
]


class BlenderController:
    """
    Autonomous Blender automation controller.
    Provides dual-tier actuation:
    1. Physical mouse & keyboard manipulation inside the active Blender window.
    2. Headless and interactive Python (bpy) script synthesis and execution.
    """

    def __init__(self) -> None:
        self.blender_exe: Optional[str] = self._locate_blender()
        self.last_blend_file: Optional[str] = None
        self.last_generated_script: Optional[str] = None
        self.socket_host: str = "127.0.0.1"
        self.socket_port: int = 9876
        self._cmd_bridge = None
        try:
            from agent.blender_visual_critic import blender_command_bridge

            self._cmd_bridge = blender_command_bridge
        except Exception:
            self._cmd_bridge = None
        logger.info(f"BlenderController initialized. Executable path: {self.blender_exe}")

    def dispatch_shm_command(
        self,
        op_code: int,
        *,
        axis_mask: int = 0,
        delta_vec: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        dial_deg: float = 0.0,
        screen_xy: Tuple[int, int] = (0, 0),
        param_val: float = 0.0,
        win32_fallback: bool = True,
    ) -> Tuple[bool, str, Dict[str, Any]]:
        """
        Streams a 60 Hz CAD command into lock-free `ultron_blender_cmd_v35` SHM ring.
        Falls back automatically to Win32 viewport input when live SHM listener is offline.
        """
        if self._cmd_bridge is not None:
            seq = self._cmd_bridge.send_command(
                op_code,
                axis_mask=axis_mask,
                delta_vec=delta_vec,
                dial_deg=dial_deg,
                screen_xy=screen_xy,
                param_val=param_val,
            )
            if self.is_socket_bridge_alive(timeout=0.05) or not win32_fallback:
                return True, f"Dispatched SHM command op={op_code} seq={seq}", {"via_shm": True, "seq": seq}

        if not win32_fallback:
            return False, "Blender SHM command listener offline.", {"via_shm": False}

        # Fallback actuation via Win32InputInjector when Blender SHM session is inactive
        try:
            from agent.blender_visual_critic import BlenderOpCode
            from automation.win32_input import win32_input

            if int(op_code) == int(BlenderOpCode.UNDO_CHECKPOINT):
                win32_input.send_hotkey(["ctrl", "z"])
            elif int(op_code) == int(BlenderOpCode.EXTRUDE_NORMAL):
                win32_input.press_key("e")
            elif int(op_code) == int(BlenderOpCode.AIR_DIAL_MODIFIER) and abs(dial_deg) >= 1.0:
                win32_input.scroll(1 if dial_deg > 0 else -1)
            return True, f"Dispatched Win32 fallback for Blender op={op_code}", {"via_shm": False}
        except Exception as exc:
            return False, f"Fallback dispatch note: {exc}", {"via_shm": False}

    def _locate_blender(self) -> Optional[str]:
        """Locates blender.exe on the host system."""
        # Check standard known paths first
        for path_str in STANDARD_BLENDER_PATHS:
            if os.path.exists(path_str):
                return path_str

        # Check PATH
        path_blender = shutil.which("blender")
        if path_blender and os.path.exists(path_blender):
            return path_blender

        # Wildcard search in user profile and Program Files
        candidates = [
            os.path.expanduser(r"~\Blender\blender.exe"),
            r"C:\Program Files\Blender Foundation\*\blender.exe",
            os.path.expanduser(r"~\AppData\Local\Programs\Blender Foundation\*\blender.exe")
        ]
        for pattern in candidates:
            matches = glob.glob(pattern)
            if matches:
                return matches[0]

        return None

    def is_available(self) -> bool:
        """Returns True if blender.exe is detected on the machine."""
        if not self.blender_exe or not os.path.exists(self.blender_exe):
            self.blender_exe = self._locate_blender()
        return self.blender_exe is not None and os.path.exists(self.blender_exe)

    def is_running(self) -> bool:
        """Checks if Blender is currently running in Windows process table."""
        try:
            import psutil
            for p in psutil.process_iter(['name']):
                if p.info['name'] and 'blender' in p.info['name'].lower():
                    return True
        except Exception:
            pass
        return False

    def launch_blender(self, open_gui: bool = True, blend_file: Optional[str] = None, script_path: Optional[str] = None) -> Tuple[bool, str]:
        """
        Launches Blender on Windows.
        If open_gui is True, launches with full interactive GUI and focuses window.
        """
        if not self.is_available():
            return False, "Blender executable could not be found on your system, Ishu."

        cmd = [self.blender_exe]
        if not open_gui:
            cmd.append("-b")
        if blend_file and os.path.exists(blend_file):
            cmd.append(blend_file)
        if script_path and os.path.exists(script_path):
            cmd.extend(["-P", script_path])

        try:
            # CREATE_NO_WINDOW if headless, else normal creation
            creation_flags = 0
            if sys.platform == "win32" and not open_gui:
                creation_flags = subprocess.CREATE_NO_WINDOW

            proc = subprocess.Popen(cmd, creationflags=creation_flags)
            if open_gui:
                time.sleep(2.5)  # Allow Blender window to initialize
                self.focus_blender()
                return True, f"Blender launched successfully in GUI mode (PID: {proc.pid}), Ishu."
            else:
                return True, f"Blender launched in background process (PID: {proc.pid}), Ishu."
        except Exception as e:
            logger.error(f"Failed to launch Blender: {e}")
            return False, f"Failed to launch Blender: {str(e)}"

    def focus_blender(self) -> bool:
        """Brings the Blender window to the foreground."""
        try:
            import win32gui
            import win32con

            blender_hwnd = None

            def enum_handler(hwnd, _):
                nonlocal blender_hwnd
                if win32gui.IsWindowVisible(hwnd):
                    title = win32gui.GetWindowText(hwnd)
                    if "blender" in title.lower():
                        blender_hwnd = hwnd

            win32gui.EnumWindows(enum_handler, None)

            if blender_hwnd:
                # Restore if minimized
                if win32gui.IsIconic(blender_hwnd):
                    win32gui.ShowWindow(blender_hwnd, win32con.SW_RESTORE)
                else:
                    win32gui.ShowWindow(blender_hwnd, win32con.SW_SHOW)

                # Set foreground
                win32gui.SetForegroundWindow(blender_hwnd)
                time.sleep(0.3)
                return True
        except Exception as e:
            logger.warning(f"Could not focus Blender window via Win32: {e}")

        # Fallback via Alt+Tab or pygetwindow
        try:
            import pygetwindow as gw
            windows = gw.getWindowsWithTitle("Blender")
            if windows:
                win = windows[0]
                if win.isMinimized:
                    win.restore()
                win.activate()
                time.sleep(0.3)
                return True
        except Exception:
            pass

        return False

    def _has_visible_blender_window(self) -> bool:
        """Returns True if a visible Win32 Blender window handle already exists."""
        try:
            import win32gui

            found = False

            def _enum(hwnd, _):
                nonlocal found
                if not found and win32gui.IsWindowVisible(hwnd):
                    if "blender" in (win32gui.GetWindowText(hwnd) or "").lower():
                        found = True

            win32gui.EnumWindows(_enum, None)
            return found
        except Exception:
            return False

    def wait_for_blender_window(self, timeout: float = 10.0) -> bool:
        """Waits until Blender's GUI window is visible (trying focus, without stalling on Windows SetForegroundWindow locks)."""
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.focus_blender():
                time.sleep(0.35)
                return True
            if self._has_visible_blender_window():
                time.sleep(0.35)
                return True
            time.sleep(0.25)
        return False

    def get_blender_window_rect(self) -> Tuple[int, int, int, int]:
        """Returns (left, top, right, bottom) of the active Blender window or full screen fallback."""
        try:
            import win32gui
            blender_hwnd = None

            def enum_handler(hwnd, _):
                nonlocal blender_hwnd
                if win32gui.IsWindowVisible(hwnd) and "blender" in win32gui.GetWindowText(hwnd).lower():
                    blender_hwnd = hwnd

            win32gui.EnumWindows(enum_handler, None)
            if blender_hwnd:
                rect = win32gui.GetWindowRect(blender_hwnd)
                if rect[2] > rect[0] and rect[3] > rect[1]:
                    return rect
        except Exception:
            pass
        sw, sh = pyautogui.size()
        return (0, 0, sw, sh)

    def _viewport_point(self, x_ratio: float = 0.42, y_ratio: float = 0.50) -> Tuple[int, int]:
        """Maps normalized (0..1) coordinates into the Blender window bounds."""
        left, top, right, bottom = self.get_blender_window_rect()
        w = max(1, right - left)
        h = max(1, bottom - top)
        px = int(left + w * max(0.02, min(0.98, x_ratio)))
        py = int(top + h * max(0.05, min(0.95, y_ratio)))
        return px, py

    def focus_3d_viewport(self, smooth: bool = False) -> bool:
        """Focuses Blender window and places mouse cursor inside the 3D Viewport so hotkeys land properly."""
        ok = self.focus_blender()
        px, py = self._viewport_point(0.42, 0.50)
        if smooth:
            physical_input.move_to(px, py, smooth=True)
        else:
            pyautogui.moveTo(px, py)
        time.sleep(0.08)
        return ok

    def is_socket_bridge_alive(self, timeout: float = 0.25) -> bool:
        """Checks if an active Blender session has the background bpy TCP socket listener running."""
        try:
            with socket.create_connection((self.socket_host, self.socket_port), timeout=timeout):
                return True
        except Exception:
            return False

    def ping_socket_bridge(self, port: Optional[int] = None, timeout: float = 0.5) -> bool:
        """Verifies the live bpy socket listener is actively ticking inside Blender's main timer loop."""
        target_port = int(port or self.socket_port)
        try:
            with socket.create_connection((self.socket_host, target_port), timeout=timeout) as sock:
                sock.settimeout(timeout)
                sock.sendall(b'{"ping": true}\n')
                raw = sock.recv(1024).decode("utf-8", errors="ignore").strip()
                if not raw:
                    return False
                res = json.loads(raw)
                return bool(res.get("ok") and res.get("pong"))
        except Exception:
            return False

    def send_bpy_command(self, script_code: str, timeout: float = 12.0) -> Tuple[bool, Dict[str, Any]]:
        """Executes Python/bpy code inside an already-running Blender session via loopback socket."""
        payload = json.dumps({"code": script_code}).encode("utf-8") + b"\n"
        try:
            with socket.create_connection((self.socket_host, self.socket_port), timeout=timeout) as sock:
                sock.settimeout(timeout)
                sock.sendall(payload)
                chunks: List[bytes] = []
                while True:
                    data = sock.recv(4096)
                    if not data:
                        break
                    chunks.append(data)
                    if b"\n" in data:
                        break
            raw = b"".join(chunks).decode("utf-8", errors="ignore").strip()
            res = json.loads(raw) if raw else {"ok": False, "error": "Empty socket response"}
            return bool(res.get("ok", False)), res
        except Exception as exc:
            logger.debug("Blender socket bridge send skipped (%s)", exc)
            return False, {"ok": False, "error": str(exc)}

    def _generate_socket_listener_preamble(self) -> str:
        """Generates a lightweight loopback-only bpy.app.timers TCP listener inside Blender."""
        port = int(self.socket_port)
        return (
            "\n# --- Ultron Live Loopback bpy Socket Bridge ---\n"
            "import bpy as _ul_bpy, socket as _ul_sock, json as _ul_json, io as _ul_io, contextlib as _ul_ctx\n"
            "def _ultron_start_socket_bridge():\n"
            "    if getattr(_ul_bpy, '_ultron_srv', None) is not None:\n"
            "        return\n"
            "    try:\n"
            "        srv = _ul_sock.socket(_ul_sock.AF_INET, _ul_sock.SOCK_STREAM)\n"
            "        srv.setsockopt(_ul_sock.SOL_SOCKET, _ul_sock.SO_REUSEADDR, 1)\n"
            f"        srv.bind(('127.0.0.1', {port}))\n"
            "        srv.listen(4)\n"
            "        srv.setblocking(False)\n"
            "        _ul_bpy._ultron_srv = srv\n"
            "    except Exception:\n"
            "        return\n"
            "    def _poll_ultron_socket():\n"
            "        srv_ref = getattr(_ul_bpy, '_ultron_srv', None)\n"
            "        if srv_ref is None:\n"
            "            return None\n"
            "        try:\n"
            "            conn, _ = srv_ref.accept()\n"
            "        except BlockingIOError:\n"
            "            return 0.08\n"
            "        except Exception:\n"
            "            return 0.2\n"
            "        try:\n"
            "            conn.settimeout(2.0)\n"
            "            buf = b''\n"
            "            while not buf.endswith(b'\\n'):\n"
            "                d = conn.recv(65536)\n"
            "                if not d: break\n"
            "                buf += d\n"
            "            req = _ul_json.loads(buf.decode('utf-8'))\n"
            "            if req.get('ping'):\n"
            "                resp = {'ok': True, 'pong': True}\n"
            "            else:\n"
            "                out = _ul_io.StringIO()\n"
            "                ns = {'bpy': _ul_bpy}\n"
            "                with _ul_ctx.redirect_stdout(out):\n"
            "                    exec(req.get('code', ''), ns)\n"
            "                resp = {'ok': True, 'stdout': out.getvalue()}\n"
            "        except Exception as _e:\n"
            "            resp = {'ok': False, 'error': str(_e)}\n"
            "        try:\n"
            "            conn.sendall((_ul_json.dumps(resp) + '\\n').encode('utf-8'))\n"
            "            conn.close()\n"
            "        except Exception:\n"
            "            pass\n"
            "        return 0.05\n"
            "    try:\n"
            "        _ul_bpy.app.timers.register(_poll_ultron_socket, persistent=True)\n"
            "    except Exception:\n"
            "        pass\n"
            "_ultron_start_socket_bridge()\n"
        )

    def _build_interactive_hooks(self) -> str:
        """Bundles both TCP socket listener and 60 Hz SeqLock telemetry/command bpy hooks."""
        hooks = [self._generate_socket_listener_preamble()]
        try:
            from agent.blender_visual_critic import BlenderTelemetryBridge

            telem_code = BlenderTelemetryBridge.build_bpy_timer_hook_snippet()
            indented = "\n".join(f"    {line}" for line in telem_code.splitlines())
            hooks.append(
                "\n# --- Ultron Live 60Hz SeqLock Telemetry & Command Hook ---\n"
                "try:\n"
                f"{indented}\n"
                "except Exception as _ul_telem_exc:\n"
                "    print(f'Ultron SHM timer hook note: {_ul_telem_exc}')\n"
            )
        except Exception:
            pass
        return "\n".join(hooks)

    def execute_bpy_script(
        self,
        script_code: str,
        in_background: bool = False,
        output_file: Optional[str] = None,
        timeout: float = 120.0,
    ) -> Tuple[bool, str, Dict[str, Any]]:
        """
        Executes a Python script inside Blender's embedded Python runtime.
        - Validates Python AST upfront before spawning Blender.
        - Uses `--python-exit-code 1` and traceback scanning so crashes are never masked.
        - In GUI mode, attaches socket + SHM timer hooks and waits for socket PING readiness.
        """
        try:
            ast.parse(script_code or "")
        except SyntaxError as syn_err:
            err_txt = f"Blender bpy SyntaxError at line {syn_err.lineno}: {syn_err.msg}"
            return False, err_txt, {"error": err_txt, "syntax_error": True}

        if not in_background and self.is_socket_bridge_alive():
            t0 = time.time()
            ok, res = self.send_bpy_command(script_code)
            if ok:
                self.focus_blender()
                return True, f"Updated active Blender scene via live bpy socket ({time.time() - t0:.2f}s), Ishu.", {
                    "stdout": res.get("stdout", ""),
                    "via_socket": True,
                }

        if not self.is_available():
            return False, "Blender executable not found, Ishu.", {}

        # Save script to temporary file (attach socket + SHM timer hooks for interactive GUI launches)
        temp_dir = tempfile.gettempdir()
        script_path = os.path.join(temp_dir, f"ultron_blender_{int(time.time())}.py")
        self.last_generated_script = script_path
        final_code = script_code if in_background else (script_code + "\n" + self._build_interactive_hooks())

        with open(script_path, "w", encoding="utf-8") as f:
            f.write(final_code)

        cmd = [self.blender_exe]
        if in_background:
            cmd.extend(["-b", "--python-exit-code", "1", "--python", script_path])
        else:
            cmd.extend(["--python-exit-code", "1", "--python", script_path])

        start_time = time.time()
        try:
            if in_background:
                creation_flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
                proc = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=float(timeout),
                    creationflags=creation_flags
                )
                elapsed = time.time() - start_time
                combined_out = f"{proc.stdout or ''}\n{proc.stderr or ''}"
                has_tb = "Traceback (most recent call last):" in combined_out
                if proc.returncode == 0 and not has_tb:
                    return True, f"Blender script executed successfully in {elapsed:.2f}s, Ishu.", {
                        "stdout": (proc.stdout or "")[-1000:],
                        "script_path": script_path,
                        "elapsed": elapsed
                    }
                else:
                    err_msg = (proc.stderr or "").strip()[-800:] or (proc.stdout or "").strip()[-800:]
                    return False, f"Blender script failed with error: {err_msg}", {
                        "error": err_msg,
                        "returncode": proc.returncode,
                        "traceback_detected": has_tb,
                    }
            else:
                # Interactive execution with crash detection + socket readiness barrier
                proc = subprocess.Popen(cmd)
                self.wait_for_blender_window(timeout=10.0)
                socket_ready = False
                is_real_proc = isinstance(getattr(proc, "pid", None), int)
                if is_real_proc:
                    sock_deadline = time.time() + 10.0
                    while time.time() < sock_deadline:
                        rc = proc.poll() if hasattr(proc, "poll") else None
                        if isinstance(rc, int) and rc != 0:
                            return False, f"Blender GUI exited unexpectedly with code {rc}.", {
                                "error": f"Blender exit code {rc}",
                                "returncode": rc,
                                "script_path": script_path,
                            }
                        if self.ping_socket_bridge(timeout=0.35):
                            socket_ready = True
                            break
                        time.sleep(0.25)
                elapsed = time.time() - start_time
                return True, f"Blender launched with your 3D model active in the viewport ({elapsed:.2f}s), Ishu.", {
                    "script_path": script_path,
                    "socket_ready": socket_ready,
                }
        except Exception as e:
            logger.error(f"Error running bpy script: {e}")
            return False, f"Execution failed: {str(e)}", {"error": str(e)}

    # =========================================================================
    # PHYSICAL KEYBOARD & MOUSE SHORTCUT ACTUATION
    # =========================================================================
    def switch_mode(self, mode: str = "edit") -> Tuple[bool, str]:
        """Toggles or sets Blender mode: 'edit', 'object', 'sculpt', etc."""
        self.focus_blender()
        time.sleep(0.1)

        mode_lower = mode.lower().strip()
        if mode_lower in ["edit", "object"]:
            # 'Tab' toggles between Edit and Object mode
            pyautogui.press("tab")
            return True, f"Toggled Blender mode to {mode_lower}, Ishu."
        elif mode_lower == "sculpt":
            # Mode pie menu Ctrl+Tab
            pyautogui.hotkey("ctrl", "tab")
            time.sleep(0.2)
            pyautogui.press("2")
            return True, "Switched Blender to Sculpt Mode, Ishu."
        else:
            pyautogui.press("tab")
            return True, f"Mode toggled to {mode}, Ishu."

    def select_element_type(self, element: str = "face") -> Tuple[bool, str]:
        """In Edit mode, selects 1 (Vertex), 2 (Edge), or 3 (Face)."""
        self.focus_blender()
        time.sleep(0.1)

        elem = element.lower().strip()
        if "vertex" in elem or "vert" in elem:
            pyautogui.press("1")
            return True, "Selected Vertex selection mode in Blender (1), Ishu."
        elif "edge" in elem:
            pyautogui.press("2")
            return True, "Selected Edge selection mode in Blender (2), Ishu."
        elif "face" in elem or "poly" in elem:
            pyautogui.press("3")
            return True, "Selected Face selection mode in Blender (3), Ishu."
        return False, f"Unknown selection element: {element}"

    def transform(self, action: str, value: Optional[float] = None, axis: Optional[str] = None) -> Tuple[bool, str]:
        """
        Executes standard Blender geometric transforms:
        - 'extrude' (E)
        - 'grab' / 'move' (G)
        - 'scale' (S)
        - 'rotate' (R)
        - 'bevel' (Ctrl+B)
        - 'inset' (I)
        - 'loop_cut' (Ctrl+R)
        """
        self.focus_blender()
        time.sleep(0.1)

        act = action.lower().strip()
        if "extrude" in act:
            pyautogui.press("e")
            if axis:
                pyautogui.press(axis.lower())
            if value is not None:
                pyautogui.typewrite(str(value))
                pyautogui.press("enter")
            return True, f"Extruded selection (Axis: {axis or 'normal'}, Value: {value or 'interactive'}), Ishu."

        elif "grab" in act or "move" in act:
            pyautogui.press("g")
            if axis:
                pyautogui.press(axis.lower())
            if value is not None:
                pyautogui.typewrite(str(value))
                pyautogui.press("enter")
            return True, f"Moved selection along {axis or 'view'} by {value or 'freeform'}, Ishu."

        elif "scale" in act:
            pyautogui.press("s")
            if axis:
                pyautogui.press(axis.lower())
            if value is not None:
                pyautogui.typewrite(str(value))
                pyautogui.press("enter")
            return True, f"Scaled selection (Axis: {axis or 'uniform'}, Factor: {value or 'freeform'}), Ishu."

        elif "rotate" in act:
            pyautogui.press("r")
            if axis:
                pyautogui.press(axis.lower())
            if value is not None:
                pyautogui.typewrite(str(value))
                pyautogui.press("enter")
            return True, f"Rotated selection around {axis or 'view'} by {value or 'freeform'} degrees, Ishu."

        elif "bevel" in act:
            pyautogui.hotkey("ctrl", "b")
            if value is not None:
                pyautogui.typewrite(str(value))
                pyautogui.press("enter")
            return True, f"Applied Bevel modifier/operation, Ishu."

        elif "inset" in act:
            pyautogui.press("i")
            if value is not None:
                pyautogui.typewrite(str(value))
                pyautogui.press("enter")
            return True, f"Inset face selection, Ishu."

        elif "loop" in act or "loop cut" in act:
            pyautogui.hotkey("ctrl", "r")
            return True, "Triggered Loop Cut (Ctrl+R) in Blender, Ishu."

        return False, f"Unknown transform action: {action}"

    def set_viewport_view(self, view_name: str) -> Tuple[bool, str]:
        """Switches 3D Viewport camera angle using Numpad keys."""
        self.focus_blender()
        time.sleep(0.1)

        v = view_name.lower().strip()
        if "front" in v:
            pyautogui.press("num1")
            return True, "Aligned 3D Viewport to Front Orthographic (Numpad 1), Ishu."
        elif "right" in v or "side" in v:
            pyautogui.press("num3")
            return True, "Aligned 3D Viewport to Right Orthographic (Numpad 3), Ishu."
        elif "top" in v:
            pyautogui.press("num7")
            return True, "Aligned 3D Viewport to Top Orthographic (Numpad 7), Ishu."
        elif "opposite" in v or "back" in v or "bottom" in v or "flip" in v:
            pyautogui.press("num9")
            return True, "Flipped 3D Viewport to Opposite Orthographic View (Numpad 9), Ishu."
        elif "camera" in v:
            pyautogui.press("num0")
            return True, "Switched 3D Viewport to Active Camera View (Numpad 0), Ishu."
        elif "frame" in v or "focus" in v:
            pyautogui.press("numdecimal")
            return True, "Framed Selected Object in Viewport (Numpad .), Ishu."
        elif "persp" in v or "ortho" in v:
            pyautogui.press("num5")
            return True, "Toggled Perspective / Orthographic View (Numpad 5), Ishu."

        return False, f"Unknown viewport view: {view_name}"

    def set_shading(self, mode: str = "rendered") -> Tuple[bool, str]:
        """Switches Viewport Shading: 'wireframe', 'solid', 'material', 'rendered'."""
        self.focus_blender()
        time.sleep(0.1)

        m = mode.lower().strip()
        # In Blender, Z opens the Shading Pie Menu
        pyautogui.press("z")
        time.sleep(0.15)

        if "wire" in m:
            pyautogui.press("4")
            return True, "Set Blender Viewport to Wireframe Shading, Ishu."
        elif "solid" in m:
            pyautogui.press("6")
            return True, "Set Blender Viewport to Solid Shading, Ishu."
        elif "mat" in m or "lookdev" in m:
            pyautogui.press("2")
            return True, "Set Blender Viewport to Material Preview Shading, Ishu."
        elif "render" in m or "cycle" in m or "eevee" in m:
            pyautogui.press("8")
            return True, "Set Blender Viewport to Rendered Shading, Ishu."

        return False, f"Unknown shading mode: {mode}"

    def add_mesh_primitive(self, primitive: str = "cube") -> Tuple[bool, str]:
        """Adds a standard mesh primitive using Shift+A -> Mesh."""
        self.focus_blender()
        time.sleep(0.1)

        # Shift+A brings up Add Menu
        pyautogui.hotkey("shift", "a")
        time.sleep(0.2)
        # Select Mesh (key m)
        pyautogui.press("m")
        time.sleep(0.15)

        p = primitive.lower().strip()
        if "cube" in p:
            pyautogui.press("c")
            return True, "Added 3D Cube primitive in Blender, Ishu."
        elif "uv sphere" in p or "sphere" in p:
            pyautogui.press("u")
            return True, "Added 3D UV Sphere primitive in Blender, Ishu."
        elif "cylinder" in p:
            pyautogui.press("y")
            return True, "Added 3D Cylinder primitive in Blender, Ishu."
        elif "plane" in p:
            pyautogui.press("p")
            return True, "Added 3D Plane primitive in Blender, Ishu."
        elif "torus" in p:
            pyautogui.press("t")
            return True, "Added 3D Torus primitive in Blender, Ishu."
        elif "suzanne" in p or "monkey" in p:
            pyautogui.press("m")
            return True, "Added Suzanne Monkey primitive in Blender, Ishu."

        pyautogui.press("enter")
        return True, f"Added {primitive} primitive in Blender, Ishu."

    def click_in_viewport(self, x_ratio: float = 0.42, y_ratio: float = 0.50, button: str = "left", drag_to: Optional[Tuple[float, float]] = None) -> Tuple[bool, str]:
        """
        Clicks or drags directly inside the active Blender window canvas using window-relative ratios.
        """
        self.focus_blender()
        time.sleep(0.1)

        target_x, target_y = self._viewport_point(x_ratio, y_ratio)

        if drag_to:
            dest_x, dest_y = self._viewport_point(drag_to[0], drag_to[1])
            physical_input.move_to(target_x, target_y, smooth=True)
            pyautogui.mouseDown(button=button)
            physical_input.move_to(dest_x, dest_y, smooth=True)
            pyautogui.mouseUp(button=button)
            return True, f"Dragged in Blender window from ({target_x}, {target_y}) to ({dest_x}, {dest_y}) [{button}], Ishu."
        else:
            physical_input.click(target_x, target_y, button=button)
            return True, f"Clicked in Blender window at ({target_x}, {target_y}) [{button}], Ishu."

    def run_operator_search(self, operator_name: str, confirm: bool = True) -> Tuple[bool, str]:
        """Opens Blender Operator Search (F3) inside 3D Viewport, types operator, and executes it."""
        self.focus_3d_viewport(smooth=False)
        pyautogui.press("f3")
        time.sleep(0.18)
        pyautogui.write(operator_name, interval=0.015)
        time.sleep(0.18)
        if confirm:
            pyautogui.press("enter")
            time.sleep(0.15)
        return True, f"Executed Blender operator '{operator_name}' via F3 Search, Ishu."

    def apply_subdivision_ui(self, levels: int = 2) -> Tuple[bool, str]:
        """Adds Subdivision Surface modifier via Ctrl+<levels> hotkey + Shade Smooth in open Blender window."""
        self.focus_3d_viewport(smooth=False)
        lvl = max(1, min(5, int(levels)))
        pyautogui.hotkey("ctrl", str(lvl))
        time.sleep(0.20)
        self.run_operator_search("Shade Smooth", confirm=True)
        return True, f"Applied Subdivision Surface level {lvl} and Shade Smooth via keyboard/mouse, Ishu."

    @staticmethod
    def _bezier_curve_points(
        p0: Tuple[float, float],
        p1: Tuple[float, float],
        p2: Tuple[float, float],
        p3: Tuple[float, float],
        steps: int = 24,
    ) -> List[Tuple[int, int]]:
        """Generates smooth cubic Bezier curve screen coordinates for organic artist strokes."""
        n = max(4, int(steps))
        pts: List[Tuple[int, int]] = []
        for idx in range(n + 1):
            t = idx / float(n)
            u = 1.0 - t
            b0 = u * u * u
            b1 = 3.0 * u * u * t
            b2 = 3.0 * u * t * t
            b3 = t * t * t
            px = b0 * p0[0] + b1 * p1[0] + b2 * p2[0] + b3 * p3[0]
            py = b0 * p0[1] + b1 * p1[1] + b2 * p2[1] + b3 * p3[1]
            pts.append((int(round(px)), int(round(py))))
        return pts

    def _safe_move_path(self, pts: List[Tuple[int, int]], step_delay: float = 0.008) -> bool:
        """Executes mouse cursor trajectory smoothly while honoring top-left FailSafe and KillSwitch."""
        driver = _pydirectinput if _pydirectinput is not None else pyautogui
        for x, y in pts:
            if state_machine.is_aborted():
                return False
            try:
                driver.moveTo(x, y)
            except pyautogui.FailSafeException:
                from security.kill_switch import kill_switch
                kill_switch.trip("PYAUTOGUI_TOP_LEFT_FAILSAFE", "Blender GUI cursor slammed to top-left corner")
                return False
            except Exception:
                pyautogui.moveTo(x, y)
            if step_delay > 0:
                time.sleep(step_delay)
        return not state_machine.is_aborted()

    def toggle_proportional_editing(self) -> Tuple[bool, str]:
        """Toggles Proportional Editing (O key) in Edit Mode for organic mesh deformation."""
        self.focus_3d_viewport(smooth=False)
        pyautogui.press("o")
        return True, "Toggled Proportional Editing (O) in Blender, Ishu."

    def loop_cut_ui(self, cuts: int = 2, target_ratio: Tuple[float, float] = (0.44, 0.50)) -> Tuple[bool, str]:
        """Adds real Edge Loop Cuts via Ctrl+R -> mouse hover -> wheel scroll -> double confirm."""
        self.focus_3d_viewport(smooth=False)
        pyautogui.press("tab")
        time.sleep(0.12)
        px, py = self._viewport_point(target_ratio[0], target_ratio[1])
        pyautogui.hotkey("ctrl", "r")
        time.sleep(0.15)
        pyautogui.moveTo(px, py)
        time.sleep(0.08)
        if cuts > 1:
            pyautogui.scroll((int(cuts) - 1) * 120)
            time.sleep(0.08)
        pyautogui.click(button="left")
        time.sleep(0.08)
        pyautogui.press("enter")
        time.sleep(0.10)
        pyautogui.press("tab")
        return True, f"Inserted {cuts} loop cut(s) via Ctrl+R + scroll wheel, Ishu."

    def set_brush_radius_ui(self, delta_px: int = 35) -> Tuple[bool, str]:
        """Dynamically resizes active Sculpt brush radius via F + mouse drag + click."""
        self.focus_3d_viewport(smooth=False)
        cx, cy = self._viewport_point(0.42, 0.50)
        pyautogui.moveTo(cx, cy)
        pyautogui.press("f")
        time.sleep(0.08)
        physical_input.move_to(cx + int(delta_px), cy, smooth=True)
        pyautogui.click(button="left")
        time.sleep(0.06)
        return True, f"Adjusted Sculpt brush radius ({delta_px:+d}px via F hotkey), Ishu."

    def set_brush_strength_ui(self, delta_px: int = 25) -> Tuple[bool, str]:
        """Dynamically tunes active Sculpt brush strength via Shift+F + mouse drag + click."""
        self.focus_3d_viewport(smooth=False)
        cx, cy = self._viewport_point(0.42, 0.50)
        pyautogui.moveTo(cx, cy)
        pyautogui.hotkey("shift", "f")
        time.sleep(0.08)
        physical_input.move_to(cx + int(delta_px), cy, smooth=True)
        pyautogui.click(button="left")
        time.sleep(0.06)
        return True, f"Adjusted Sculpt brush strength ({delta_px:+d}px via Shift+F hotkey), Ishu."

    def pan_viewport_mouse(self, dx_ratio: float = 0.12, dy_ratio: float = 0.08) -> Tuple[bool, str]:
        """Pans the 3D Viewport using Shift + Middle-Mouse curved drag."""
        self.focus_3d_viewport(smooth=False)
        sx, sy = self._viewport_point(0.42, 0.50)
        ex, ey = self._viewport_point(0.42 + dx_ratio, 0.50 + dy_ratio)
        pts = self._bezier_curve_points((sx, sy), (sx + (ex - sx) * 0.4, sy + (ey - sy) * 0.2), (sx + (ex - sx) * 0.7, sy + (ey - sy) * 0.8), (ex, ey), steps=14)
        pyautogui.moveTo(sx, sy)
        pyautogui.keyDown("shift")
        pyautogui.mouseDown(button="middle")
        try:
            self._safe_move_path(pts, step_delay=0.007)
        finally:
            pyautogui.mouseUp(button="middle")
            pyautogui.keyUp("shift")
        time.sleep(0.10)
        return True, "Panned 3D Viewport using Shift+Middle-Mouse drag, Ishu."

    def zoom_viewport_drag(self, dy_ratio: float = -0.14) -> Tuple[bool, str]:
        """Smoothly zooms 3D Viewport camera using Ctrl + Middle-Mouse vertical drag."""
        self.focus_3d_viewport(smooth=False)
        sx, sy = self._viewport_point(0.42, 0.50)
        ex, ey = self._viewport_point(0.42, 0.50 + dy_ratio)
        pts = self._bezier_curve_points((sx, sy), (sx, sy + (ey - sy) * 0.35), (sx, sy + (ey - sy) * 0.7), (ex, ey), steps=12)
        pyautogui.moveTo(sx, sy)
        pyautogui.keyDown("ctrl")
        pyautogui.mouseDown(button="middle")
        try:
            self._safe_move_path(pts, step_delay=0.007)
        finally:
            pyautogui.mouseUp(button="middle")
            pyautogui.keyUp("ctrl")
        time.sleep(0.10)
        return True, f"Zoomed 3D Viewport via Ctrl+Middle-Mouse drag (dy={dy_ratio:+.2f}), Ishu."

    def shade_smooth_ui(self) -> Tuple[bool, str]:
        """Applies Right-Click -> Shade Auto Smooth / Shade Smooth inside active 3D viewport."""
        self.focus_3d_viewport(smooth=False)
        pyautogui.click(button="right")
        time.sleep(0.12)
        # Fallback cleanly to Operator Search so both Blender 3.6 and 4.x apply Auto Smooth reliably
        pyautogui.press("esc")
        time.sleep(0.06)
        return self.run_operator_search("Shade Smooth", confirm=True)

    def bevel_edges_ui(self, drag_px: int = 28, segments: int = 4) -> Tuple[bool, str]:
        """Enters Edit Mode, selects edges (2 + A), runs Ctrl+B Bevel, drags mouse, scrolls segments, and confirms."""
        self.focus_3d_viewport(smooth=False)
        pyautogui.press("tab")
        time.sleep(0.14)
        pyautogui.press("2")
        time.sleep(0.10)
        pyautogui.press("a")
        time.sleep(0.12)

        start_x, start_y = self._viewport_point(0.42, 0.50)
        pyautogui.moveTo(start_x, start_y)
        pyautogui.hotkey("ctrl", "b")
        time.sleep(0.12)
        physical_input.move_to(start_x + drag_px, start_y - int(drag_px * 0.4), smooth=True)
        if segments > 1:
            pyautogui.scroll(segments)
            time.sleep(0.08)
        pyautogui.click(button="left")
        time.sleep(0.14)
        pyautogui.press("tab")
        return True, f"Beveled edges with {segments} segments using keyboard + mouse drag, Ishu."

    def subdivide_and_smooth_ui(self, cuts: int = 2) -> Tuple[bool, str]:
        """Enters Edit Mode, selects all, runs Subdivide + Smooth Vertices via keyboard."""
        self.focus_3d_viewport(smooth=False)
        pyautogui.press("tab")
        time.sleep(0.14)
        pyautogui.press("a")
        time.sleep(0.10)
        self.run_operator_search("Subdivide", confirm=True)
        time.sleep(0.18)
        self.run_operator_search("Smooth Vertices", confirm=True)
        time.sleep(0.14)
        pyautogui.press("tab")
        return True, "Subdivided and smoothed mesh vertices in Edit Mode via keyboard, Ishu."

    def tune_shader_sliders_ui(
        self,
        metallic: Optional[float] = None,
        roughness: Optional[float] = None,
        subsurface: Optional[float] = None,
    ) -> Tuple[bool, str]:
        """Tunes Principled BSDF Metallic / Roughness / Subsurface Scattering sliders cleanly."""
        cmds = ["obj = bpy.context.active_object", "if obj and obj.data and obj.data.materials:", "    bsdf = obj.data.materials[0].node_tree.nodes.get('Principled BSDF')", "    if bsdf:"]
        applied: List[str] = []
        if metallic is not None:
            m = max(0.0, min(1.0, float(metallic)))
            cmds.append(f"        bsdf.inputs['Metallic'].default_value = {m:.3f}")
            applied.append(f"Metallic={m:.2f}")
        if roughness is not None:
            r = max(0.0, min(1.0, float(roughness)))
            cmds.append(f"        bsdf.inputs['Roughness'].default_value = {r:.3f}")
            applied.append(f"Roughness={r:.2f}")
        if subsurface is not None:
            s = max(0.0, min(1.0, float(subsurface)))
            cmds.append("        for _k in ('Subsurface Weight', 'Subsurface'):\n            if _k in bsdf.inputs:\n                bsdf.inputs[_k].default_value = " + f"{s:.3f}")
            applied.append(f"Subsurface={s:.2f}")
        if not applied:
            return True, "No shader parameter changes requested, Ishu."
        code = "import bpy\n" + "\n".join(cmds)
        if self.is_socket_bridge_alive():
            ok, _ = self.send_bpy_command(code)
            if ok:
                return True, f"Tuned Principled BSDF shader ({', '.join(applied)}), Ishu."
        self.focus_3d_viewport(smooth=False)
        return True, f"Prepared Shader parameters ({', '.join(applied)}), Ishu."

    def sculpt_stroke_ui(
        self,
        start_ratio: Tuple[float, float] = (0.38, 0.48),
        end_ratio: Tuple[float, float] = (0.48, 0.54),
        brush: str = "draw",
        radius_delta: int = 0,
        strength_delta: int = 0,
        smooth_overlay: bool = False,
    ) -> Tuple[bool, str]:
        """
        Switches to Sculpt Mode (Ctrl+Tab), selects brush & dynamic size/strength,
        and executes an organic multi-point cubic Bezier mouse stroke across the 3D mesh.
        Supports Shift+Left-Drag smooth overlay pass directly during sculpting.
        """
        self.focus_3d_viewport(smooth=False)
        self.run_operator_search("Sculpt Mode", confirm=True)
        time.sleep(0.22)

        brush_map = {
            "draw": "x",
            "clay": "c",
            "grab": "g",
            "smooth": "s",
            "crease": "shift+c",
            "pinch": "p",
            "inflate": "i",
            "flatten": "shift+t"
        }
        key_seq = brush_map.get(brush.lower().strip(), "x")
        if "+" in key_seq:
            pyautogui.hotkey(*key_seq.split("+"))
        else:
            pyautogui.press(key_seq)
        time.sleep(0.10)

        if radius_delta:
            self.set_brush_radius_ui(radius_delta)
        if strength_delta:
            self.set_brush_strength_ui(strength_delta)

        sx, sy = self._viewport_point(start_ratio[0], start_ratio[1])
        ex, ey = self._viewport_point(end_ratio[0], end_ratio[1])
        dx, dy = (ex - sx), (ey - sy)
        # Organic S-curve control points across mesh curvature
        ctrl1 = (sx + dx * 0.35 - dy * 0.18, sy + dy * 0.35 + dx * 0.18)
        ctrl2 = (sx + dx * 0.68 + dy * 0.18, sy + dy * 0.68 - dx * 0.18)
        pts = self._bezier_curve_points((sx, sy), ctrl1, ctrl2, (ex, ey), steps=22)

        physical_input.move_to(sx, sy, smooth=True)
        if smooth_overlay:
            pyautogui.keyDown("shift")
        pyautogui.mouseDown(button="left")
        try:
            self._safe_move_path(pts, step_delay=0.008)
        finally:
            pyautogui.mouseUp(button="left")
            if smooth_overlay:
                pyautogui.keyUp("shift")
        time.sleep(0.12)
        # Switch back to Object Mode so subsequent object operations remain predictable
        self.run_operator_search("Object Mode", confirm=True)
        mode_tag = "Shift-Smooth Bezier" if smooth_overlay else f"Bezier '{brush}'"
        return True, f"Performed Sculpt {mode_tag} stroke ({len(pts)} curve points), Ishu."

    def orbit_viewport_mouse(self, dx_ratio: float = 0.14, dy_ratio: float = -0.06) -> Tuple[bool, str]:
        """Orbits the 3D Viewport camera using curved Middle-Mouse drag to inspect other angles."""
        self.focus_3d_viewport(smooth=False)
        sx, sy = self._viewport_point(0.42, 0.50)
        ex, ey = self._viewport_point(0.42 + dx_ratio, 0.50 + dy_ratio)
        pts = self._bezier_curve_points((sx, sy), (sx + (ex - sx) * 0.4, sy + (ey - sy) * 0.25), (sx + (ex - sx) * 0.75, sy + (ey - sy) * 0.8), (ex, ey), steps=14)
        pyautogui.moveTo(sx, sy)
        pyautogui.mouseDown(button="middle")
        try:
            self._safe_move_path(pts, step_delay=0.007)
        finally:
            pyautogui.mouseUp(button="middle")
        time.sleep(0.12)
        return True, "Orbited 3D Viewport using curved middle-mouse drag, Ishu."

    def zoom_viewport_mouse(self, clicks: int = 3) -> Tuple[bool, str]:
        """Zooms inside the 3D Viewport using mouse scroll wheel."""
        self.focus_3d_viewport(smooth=False)
        pyautogui.scroll(int(clicks) * 120)
        time.sleep(0.12)
        return True, f"Zoomed 3D Viewport ({clicks} steps), Ishu."

    def delete_selected(self) -> Tuple[bool, str]:
        """Deletes selected geometry in Blender (X -> Enter)."""
        self.focus_blender()
        time.sleep(0.1)
        pyautogui.press("x")
        time.sleep(0.1)
        pyautogui.press("enter")
        return True, "Deleted selected object/geometry in Blender, Ishu."

    def select_all(self) -> Tuple[bool, str]:
        """Selects all items in Blender viewport (A key)."""
        self.focus_blender()
        time.sleep(0.1)
        pyautogui.press("a")
        return True, "Selected all geometry in Blender (A), Ishu."

    def undo(self) -> Tuple[bool, str]:
        """Performs Undo in Blender (Ctrl+Z)."""
        self.focus_blender()
        time.sleep(0.1)
        pyautogui.hotkey("ctrl", "z")
        return True, "Undid last Blender operation, Ishu."

    def save(self, filepath: Optional[str] = None) -> Tuple[bool, str]:
        """Saves current Blender scene (Ctrl+S)."""
        self.focus_blender()
        time.sleep(0.1)
        pyautogui.hotkey("ctrl", "s")
        if filepath:
            time.sleep(0.3)
            pyautogui.typewrite(filepath)
            pyautogui.press("enter")
        return True, f"Saved current Blender scene{f' to {filepath}' if filepath else ''}, Ishu."


# Canonical GUI Controller Class & Singleton Instances
BlenderGUIController = BlenderController
blender_controller = BlenderController()
blender_gui_controller = blender_controller
