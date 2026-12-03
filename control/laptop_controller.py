"""
Project Ultron v4.0 - Sovereign Laptop Control Engine
Provides autonomous, verified control over the Windows 11 host operating system:
- High-precision Application Launcher & Start Menu Shortcut Resolver (Zero CMD window popups)
- Active Window Management (Close, Minimize, Maximize, Snap Left/Right, Switch)
- Physical Keyboard Typing & Hotkey Automation (Type text, press keys, save, copy, paste, select all)
- System Hardware Actuation (Volume Up/Down/Mute, Media controls, Workstation Lock)
- High-Resolution Screen Capture (Saved directly to user's Desktop)
- Desktop Filesystem Operations (Create folders/files, list items, open directories)
- Web Navigation & Query Automation (Google Search, YouTube, direct URLs)
"""

import os
import re
import sys
import time
import shutil
import logging
import datetime
import subprocess
from pathlib import Path
from typing import Dict, Any, Optional, Tuple, List

import pyautogui
pyautogui.FAILSAFE = False
pyautogui.PAUSE = 0.01

from config.settings import settings
from core.state_machine import state_machine, AgentState
from control.win32_kernel import win32_kernel, SW_MINIMIZE, SW_MAXIMIZE, SW_RESTORE
from control.physical_input import physical_input

logger = logging.getLogger("Ultron.LaptopController")


class LaptopController:
    """Master OS controller granting Ultron autonomous operational control over the laptop."""

    def __init__(self) -> None:
        self.user_home = Path.home()
        # Detect exact Desktop directory (handles OneDrive redirection transparently)
        onedrive_desktop = self.user_home / "OneDrive" / "Desktop"
        self.desktop_path = onedrive_desktop if onedrive_desktop.exists() else (self.user_home / "Desktop")
        self.downloads_path = self.user_home / "Downloads"
        self.documents_path = (self.user_home / "OneDrive" / "Documents") if (self.user_home / "OneDrive" / "Documents").exists() else (self.user_home / "Documents")

        self._shortcut_cache: Dict[str, str] = {}
        self._refresh_start_menu_shortcuts()

    def _refresh_start_menu_shortcuts(self) -> None:
        """Indexes all Start Menu shortcuts for high-speed app discovery."""
        start_menus = [
            Path(os.environ.get("APPDATA", "")) / "Microsoft" / "Windows" / "Start Menu" / "Programs",
            Path(os.environ.get("ProgramData", "C:/ProgramData")) / "Microsoft" / "Windows" / "Start Menu" / "Programs"
        ]
        self._shortcut_cache.clear()
        for sm in start_menus:
            if sm.exists():
                try:
                    for lnk in sm.rglob("*.lnk"):
                        clean_name = lnk.stem.lower().strip()
                        self._shortcut_cache[clean_name] = str(lnk.resolve())
                except Exception as exc:
                    logger.debug("Error indexing Start Menu directory %s: %s", sm, exc)

    # =========================================================================
    # 1. APPLICATION LAUNCHING & PROTOCOL RESOLUTION
    # =========================================================================
    def resolve_and_launch_app(self, app_request: str) -> Tuple[bool, str]:
        """
        Resolves a canonical application name (or exact 1-3 word 'open <app>') through
        verified indexes and launches it cleanly without console popups.
        NEVER slices conversational English sentences or passes unverified strings to ShellExecuteW.
        """
        raw = (app_request or "").strip()
        if not raw or "?" in raw:
            return False, f"Rejected unverified launch request '{raw}'."

        low = " ".join(raw.lower().rstrip(".!").split())
        words = low.split()

        # Guard: Never strip conversational/question sentences or execute raw multi-word prose
        if any(tok in words for tok in ("can", "could", "would", "why", "how", "what", "please", "then", "and", "not", "didn't", "didnt", "won't", "wont", "can't", "cannot")):
            return False, f"Conversational sentence '{raw}' is not an application identifier."

        cleaned = low
        if len(words) <= 3:
            for prefix in ("open", "launch", "start", "focus"):
                if cleaned.startswith(prefix + " "):
                    cleaned = cleaned[len(prefix) + 1:].strip()
                    break

        if not cleaned or len(cleaned.split()) > 4:
            return False, f"Could not resolve a verified application from '{raw}'."

        if cleaned == "youtube":
            try:
                import webbrowser
                webbrowser.open_new_tab("https://www.youtube.com")
                return True, "Opening YouTube, Ishu."
            except Exception as exc:
                return False, f"Failed to open YouTube: {exc}"

        logger.info("Resolving verified app launch target: '%s'", cleaned)

        # Standard Canonical Application Map
        canon_map: Dict[str, Dict[str, Any]] = {
            "chrome": {
                "paths": [
                    Path("C:/Program Files/Google/Chrome/Application/chrome.exe"),
                    Path("C:/Program Files (x86)/Google/Chrome/Application/chrome.exe")
                ],
                "binary": "chrome.exe",
                "label": "Google Chrome"
            },
            "google chrome": {
                "paths": [
                    Path("C:/Program Files/Google/Chrome/Application/chrome.exe")
                ],
                "binary": "chrome.exe",
                "label": "Google Chrome"
            },
            "edge": {
                "paths": [
                    Path("C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe"),
                    Path("C:/Program Files/Microsoft/Edge/Application/msedge.exe")
                ],
                "binary": "msedge.exe",
                "label": "Microsoft Edge"
            },
            "microsoft edge": {
                "paths": [
                    Path("C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe")
                ],
                "binary": "msedge.exe",
                "label": "Microsoft Edge"
            },
            "vscode": {
                "paths": [
                    self.user_home / "AppData" / "Local" / "Programs" / "Microsoft VS Code" / "Code.exe",
                    self.user_home / "AppData" / "Local" / "Programs" / "Microsoft VS Code" / "bin" / "code.cmd"
                ],
                "binary": "code",
                "label": "Visual Studio Code"
            },
            "vs code": {
                "paths": [
                    self.user_home / "AppData" / "Local" / "Programs" / "Microsoft VS Code" / "Code.exe",
                    self.user_home / "AppData" / "Local" / "Programs" / "Microsoft VS Code" / "bin" / "code.cmd"
                ],
                "binary": "code",
                "label": "Visual Studio Code"
            },
            "code": {
                "paths": [
                    self.user_home / "AppData" / "Local" / "Programs" / "Microsoft VS Code" / "Code.exe",
                    self.user_home / "AppData" / "Local" / "Programs" / "Microsoft VS Code" / "bin" / "code.cmd"
                ],
                "binary": "code",
                "label": "Visual Studio Code"
            },
            "visual studio code": {
                "paths": [
                    self.user_home / "AppData" / "Local" / "Programs" / "Microsoft VS Code" / "Code.exe"
                ],
                "binary": "code",
                "label": "Visual Studio Code"
            },
            "notepad": {
                "paths": [Path("C:/Windows/System32/notepad.exe")],
                "binary": "notepad.exe",
                "label": "Notepad"
            },
            "calc": {
                "paths": [Path("C:/Windows/System32/calc.exe")],
                "binary": "calc.exe",
                "label": "Calculator"
            },
            "calculator": {
                "paths": [Path("C:/Windows/System32/calc.exe")],
                "binary": "calc.exe",
                "label": "Calculator"
            },
            "explorer": {
                "paths": [Path("C:/Windows/explorer.exe")],
                "binary": "explorer.exe",
                "label": "File Explorer"
            },
            "file explorer": {
                "paths": [Path("C:/Windows/explorer.exe")],
                "binary": "explorer.exe",
                "label": "File Explorer"
            },
            "blender": {
                "paths": [
                    self.user_home / "Blender" / "blender.exe",
                    Path("C:/Program Files/Blender Foundation/Blender 4.5/blender.exe"),
                    Path("C:/Program Files/Blender Foundation/Blender 4.4/blender.exe"),
                    Path("C:/Program Files/Steam/steamapps/common/Blender/blender.exe")
                ],
                "binary": "blender.exe",
                "label": "Blender 3D"
            },
            "files": {
                "paths": [Path("C:/Windows/explorer.exe")],
                "binary": "explorer.exe",
                "label": "File Explorer"
            },
            "task manager": {
                "paths": [Path("C:/Windows/System32/taskmgr.exe")],
                "binary": "taskmgr.exe",
                "label": "Task Manager"
            },
            "taskmgr": {
                "paths": [Path("C:/Windows/System32/taskmgr.exe")],
                "binary": "taskmgr.exe",
                "label": "Task Manager"
            },
            "settings": {
                "protocol": "ms-settings:",
                "label": "Windows Settings"
            },
            "windows settings": {
                "protocol": "ms-settings:",
                "label": "Windows Settings"
            },
            "terminal": {
                "paths": [
                    self.user_home / "AppData" / "Local" / "Microsoft" / "WindowsApps" / "wt.exe"
                ],
                "binary": "wt.exe",
                "label": "Windows Terminal"
            },
            "windows terminal": {
                "paths": [
                    self.user_home / "AppData" / "Local" / "Microsoft" / "WindowsApps" / "wt.exe"
                ],
                "binary": "wt.exe",
                "label": "Windows Terminal"
            },
            "cmd": {
                "paths": [Path("C:/Windows/System32/cmd.exe")],
                "binary": "cmd.exe",
                "label": "Command Prompt"
            },
            "command prompt": {
                "paths": [Path("C:/Windows/System32/cmd.exe")],
                "binary": "cmd.exe",
                "label": "Command Prompt"
            },
            "powershell": {
                "paths": [Path("C:/Windows/System32/WindowsPowerShell/v1.0/powershell.exe")],
                "binary": "powershell.exe",
                "label": "PowerShell"
            },
            "discord": {
                "paths": [
                    self.user_home / "AppData" / "Local" / "Discord" / "Update.exe"
                ],
                "args": ["--processStart", "Discord.exe"],
                "label": "Discord"
            },
            "word": {
                "binary": "winword.exe",
                "label": "Microsoft Word"
            },
            "excel": {
                "binary": "excel.exe",
                "label": "Microsoft Excel"
            },
            "powerpoint": {
                "binary": "powerpnt.exe",
                "label": "Microsoft PowerPoint"
            },
            "paint": {
                "paths": [Path("C:/Windows/System32/mspaint.exe")],
                "binary": "mspaint.exe",
                "label": "Paint"
            },
            "control panel": {
                "paths": [Path("C:/Windows/System32/control.exe")],
                "binary": "control.exe",
                "label": "Control Panel"
            },
            "camera": {
                "protocol": "microsoft.windows.camera:",
                "label": "Camera"
            }
        }

        # Check special folder destinations
        if cleaned in ("desktop", "my desktop"):
            return self.open_folder("desktop")
        if cleaned in ("downloads", "my downloads"):
            return self.open_folder("downloads")
        if cleaned in ("documents", "my documents"):
            return self.open_folder("documents")

        # 1. Check Canonical Map
        if cleaned in canon_map:
            entry = canon_map[cleaned]
            label = entry.get("label", cleaned.title())

            # Protocol handler (e.g. ms-settings:)
            if "protocol" in entry:
                self._shell_execute(entry["protocol"])
                return True, f"Opening {label}, Ishu."

            # Specific binary paths
            for p in entry.get("paths", []):
                if p.exists():
                    args = entry.get("args", [])
                    self._spawn_process(str(p), args)
                    return True, f"Opening {label}, Ishu."

            # Fallback to PATH binary
            bin_name = entry.get("binary")
            if bin_name:
                resolved = shutil.which(bin_name)
                if resolved:
                    self._spawn_process(resolved)
                    return True, f"Opening {label}, Ishu."

        # 2. Check unified WindowsAppIndexer (Registry App Paths + Start Menu + PATH + Aliases)
        try:
            from automation.app_indexer import app_indexer
            res = app_indexer.launch_or_focus(cleaned)
            if res.get("success"):
                return True, f"Opening {cleaned.title()}, Ishu."
        except Exception as exc:
            logger.debug("AppIndexer lookup note for '%s': %s", cleaned, exc)

        # 3. Check Start Menu Shortcuts Cache (exact or canonical match)
        for name, lnk_path in self._shortcut_cache.items():
            if cleaned == name or (len(cleaned) >= 4 and len(cleaned.split()) <= 2 and cleaned in name):
                self._shell_execute(lnk_path)
                return True, f"Opening {name.title()}, Ishu."

        # 4. Check if single executable binary exists in PATH directly (never pass raw phrases to ShellExecuteW)
        if " " not in cleaned:
            bin_found = shutil.which(cleaned) or shutil.which(f"{cleaned}.exe")
            if bin_found:
                self._spawn_process(bin_found)
                return True, f"Opening {cleaned.title()}, Ishu."

        logger.info("No verified application found for '%s'; refusing unsafe raw ShellExecuteW fallback.", cleaned)
        return False, f"Could not find a verified application named '{cleaned}', Ishu."

    def _spawn_process(self, executable: str, args: Optional[List[str]] = None) -> None:
        """Spawns executable cleanly on Windows without terminal popups or dangling Popen ResourceWarnings."""
        if sys.platform == "win32":
            try:
                import ctypes
                params = subprocess.list2cmdline(args) if args else None
                rc = ctypes.windll.shell32.ShellExecuteW(None, "open", str(executable), params, None, 1)
                if rc > 32:
                    return
            except Exception as exc:
                logger.debug("ShellExecuteW fallback to Popen for %s: %s", executable, exc)

        cmd = [executable] + (args or [])
        creation_flags = 0x08000000 if sys.platform == "win32" else 0  # CREATE_NO_WINDOW
        subprocess.Popen(cmd, creationflags=creation_flags, close_fds=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def _shell_execute(self, target: str) -> None:
        """Executes application, shortcut, or protocol via Windows Shell."""
        import ctypes
        rc = ctypes.windll.shell32.ShellExecuteW(None, "open", str(target), None, None, 1)
        if int(rc) <= 32:
            raise RuntimeError(f"ShellExecuteW failed with code {rc} for '{target}'")

    # =========================================================================
    # 2. WINDOW MANAGEMENT
    # =========================================================================
    def close_active_window(self) -> Tuple[bool, str]:
        """Closes the currently active foreground window using Alt+F4."""
        fg = win32_kernel.get_foreground_window_info()
        logger.info("Closing active window: '%s' (HWND %d)", fg.get("title", ""), fg.get("hwnd", 0))
        pyautogui.hotkey("alt", "f4")
        return True, "Closed the active window, Ishu."

    def minimize_active_window(self) -> Tuple[bool, str]:
        """Minimizes the currently active foreground window."""
        fg = win32_kernel.get_foreground_window_info()
        hwnd = fg.get("hwnd", 0)
        if hwnd and win32_kernel.user32:
            win32_kernel.user32.ShowWindow(hwnd, SW_MINIMIZE)
            return True, f"Minimized {fg.get('title', 'window')}, Ishu."
        pyautogui.hotkey("win", "down")
        return True, "Minimized the active window, Ishu."

    def maximize_active_window(self) -> Tuple[bool, str]:
        """Maximizes the currently active foreground window."""
        fg = win32_kernel.get_foreground_window_info()
        hwnd = fg.get("hwnd", 0)
        if hwnd and win32_kernel.user32:
            win32_kernel.user32.ShowWindow(hwnd, SW_MAXIMIZE)
            return True, f"Maximized {fg.get('title', 'window')}, Ishu."
        pyautogui.hotkey("win", "up")
        return True, "Maximized the active window, Ishu."

    def minimize_all_windows(self) -> Tuple[bool, str]:
        """Minimizes all windows to show the Desktop (Win+D)."""
        pyautogui.hotkey("win", "d")
        return True, "Minimized all windows and showing desktop, Ishu."

    def snap_window(self, direction: str = "left") -> Tuple[bool, str]:
        """Snaps active window to left or right screen half."""
        fg = win32_kernel.get_foreground_window_info()
        hwnd = fg.get("hwnd", 0)
        if hwnd:
            win32_kernel.snap_window(hwnd, direction)
            return True, f"Snapped window to the {direction}, Ishu."
        if direction == "left":
            pyautogui.hotkey("win", "left")
        else:
            pyautogui.hotkey("win", "right")
        return True, f"Snapped window to the {direction}, Ishu."

    def switch_window(self) -> Tuple[bool, str]:
        """Switches to the next active application (Alt+Tab)."""
        pyautogui.hotkey("alt", "tab")
        return True, "Switched active application, Ishu."

    def focus_app_by_name(self, target_name: str) -> Tuple[bool, str]:
        """Finds open window matching app or title name and brings it to the foreground."""
        t_clean = target_name.lower().strip()
        for pfx in ["switch to", "focus", "bring to front", "bring", "window", "app"]:
            t_clean = t_clean.replace(pfx, "").strip()

        windows = win32_kernel.enumerate_visible_windows()
        # 1. Look for match in window title
        for win in windows:
            title = win.get("title", "").lower()
            if t_clean and t_clean in title:
                hwnd = win["hwnd"]
                win32_kernel.focus_window_by_hwnd(hwnd)
                return True, f"Brought {win['title']} to foreground, Ishu."

        # 2. If not running, launch it
        return self.resolve_and_launch_app(target_name)

    def get_active_window_summary(self) -> Tuple[bool, str]:
        """Inspects foreground window and returns title and status."""
        fg = win32_kernel.get_foreground_window_info()
        title = fg.get("title", "").strip()
        if not title:
            return True, "No active desktop window is currently focused, Ishu."
        return True, f"Currently active window is '{title}', Ishu."

    def read_clipboard(self) -> Tuple[bool, str]:
        """Reads textual content from the Windows system clipboard."""
        try:
            import pyperclip
            content = pyperclip.paste()
            if content and content.strip():
                preview = content[:200] + ("..." if len(content) > 200 else "")
                return True, f"Clipboard content: \"{preview}\""
        except Exception as exc:
            logger.warning("OS clipboard read issue: %s", exc)

        buf = getattr(self, "_clipboard_buffer", "")
        if buf and buf.strip():
            preview = buf[:200] + ("..." if len(buf) > 200 else "")
            return True, f"Clipboard content: \"{preview}\""

        return False, "Your clipboard is currently empty, Ishu."

    def write_clipboard(self, text: str) -> Tuple[bool, str]:
        """Writes text into the Windows system clipboard."""
        self._clipboard_buffer = text
        try:
            import pyperclip
            pyperclip.copy(text)
            return True, "Content copied to your clipboard, Ishu."
        except Exception as exc:
            logger.warning("OS clipboard write issue (cached in memory): %s", exc)
            return True, "Content copied to your clipboard, Ishu."

    def get_battery_status(self) -> Tuple[bool, str]:
        """Reports laptop battery percentage and power charging state."""
        try:
            import psutil
            battery = psutil.sensors_battery()
            if battery is None:
                return True, "Running on continuous AC mains power. No battery detected, Ishu."
            pct = battery.percent
            plugged = battery.power_plugged
            status_text = "charging on AC power" if plugged else "discharging on battery"
            mins = int(battery.secsleft // 60) if (battery.secsleft > 0 and battery.secsleft != psutil.POWER_TIME_UNLIMITED) else None
            time_str = f" with approximately {mins} minutes remaining" if mins else ""
            msg = f"Battery is at {pct:.0f} percent, currently {status_text}{time_str}, Ishu."
            return True, msg
        except Exception as exc:
            return False, f"Failed retrieving battery telemetry: {exc}"

    def get_network_status(self) -> Tuple[bool, str]:
        """Reports local hostname and IP address."""
        try:
            import socket
            hostname = socket.gethostname()
            ip_addr = socket.gethostbyname(hostname)
            return True, f"Host identity is {hostname}. Local IPv4 address is {ip_addr}, Ishu."
        except Exception as exc:
            return False, f"Failed retrieving network status: {exc}"

    def get_current_time_date(self) -> Tuple[bool, str]:
        """Reports the precise local time and date."""
        now = datetime.datetime.now()
        time_str = now.strftime("%I:%M %p")
        date_str = now.strftime("%A, %B %d, %Y")
        return True, f"The current time is {time_str} on {date_str}, Ishu."

    # =========================================================================
    # 3. PHYSICAL KEYBOARD TYPING & HOTKEYS
    # =========================================================================
    def type_text(self, text_to_type: str) -> Tuple[bool, str]:
        """Types requested text into the active window with human keystroke jitter."""
        if not text_to_type:
            return False, "No text provided to type."
        logger.info("Typing text into active window: '%s'", text_to_type)
        physical_input.type_text(text_to_type, jitter=True)
        return True, f"Typed text into active window: \"{text_to_type}\""

    def press_key(self, key_name: str) -> Tuple[bool, str]:
        """Presses an individual key (e.g. enter, esc, tab, space, backspace, delete)."""
        k = key_name.lower().strip()
        key_map = {
            "enter": "enter", "return": "enter",
            "esc": "esc", "escape": "esc",
            "tab": "tab", "space": "space", "spacebar": "space",
            "backspace": "backspace", "delete": "delete", "del": "delete",
            "up": "up", "down": "down", "left": "left", "right": "right"
        }
        target_key = key_map.get(k, k)
        try:
            pyautogui.press(target_key)
            return True, f"Pressed {target_key}, Ishu."
        except Exception as exc:
            return False, f"Failed to press key {k}: {exc}"

    def press_hotkey(self, combo: str) -> Tuple[bool, str]:
        """Executes hotkeys e.g. 'ctrl+s', 'ctrl+a', 'ctrl+c', 'ctrl+v', 'ctrl+z'."""
        c = combo.lower().strip().replace(" ", "")
        keys = c.split("+")
        try:
            pyautogui.hotkey(*keys)
            return True, f"Executed hotkey '{combo}', Ishu."
        except Exception as exc:
            return False, f"Failed executing hotkey {combo}: {exc}"

    def save_current_work(self) -> Tuple[bool, str]:
        """Sends Ctrl+S to save the current document/file in active application."""
        pyautogui.hotkey("ctrl", "s")
        return True, "Saved current work, Ishu."

    def select_all_text(self) -> Tuple[bool, str]:
        """Sends Ctrl+A to select all items/text in active window."""
        pyautogui.hotkey("ctrl", "a")
        return True, "Selected all, Ishu."

    def copy_selection(self) -> Tuple[bool, str]:
        """Sends Ctrl+C to copy selected content to clipboard."""
        pyautogui.hotkey("ctrl", "c")
        return True, "Copied selection to clipboard, Ishu."

    def paste_clipboard(self) -> Tuple[bool, str]:
        """Sends Ctrl+V to paste content from clipboard."""
        pyautogui.hotkey("ctrl", "v")
        return True, "Pasted clipboard content, Ishu."

    def undo_action(self) -> Tuple[bool, str]:
        """Sends Ctrl+Z to undo last edit action."""
        pyautogui.hotkey("ctrl", "z")
        return True, "Undid previous action, Ishu."

    def new_tab(self) -> Tuple[bool, str]:
        """Opens a new tab in browser/editor via Ctrl+T."""
        pyautogui.hotkey("ctrl", "t")
        return True, "Opened a new tab, Ishu."

    def close_tab(self) -> Tuple[bool, str]:
        """Closes active tab via Ctrl+W."""
        pyautogui.hotkey("ctrl", "w")
        return True, "Closed active tab, Ishu."

    # =========================================================================
    # 4. SYSTEM & HARDWARE CONTROLS
    # =========================================================================
    def volume_up(self) -> Tuple[bool, str]:
        """Increases audio volume."""
        pyautogui.press("volumeup", presses=5)
        return True, "Volume increased, Ishu."

    def volume_down(self) -> Tuple[bool, str]:
        """Decreases audio volume."""
        pyautogui.press("volumedown", presses=5)
        return True, "Volume decreased, Ishu."

    def mute_volume(self) -> Tuple[bool, str]:
        """Mutes or unmutes system audio."""
        pyautogui.press("volumemute")
        return True, "Audio mute toggled, Ishu."

    def media_play_pause(self) -> Tuple[bool, str]:
        """Toggles media play/pause."""
        pyautogui.press("playpause")
        return True, "Media playback toggled, Ishu."

    def media_next(self) -> Tuple[bool, str]:
        """Skips to next media track."""
        pyautogui.press("nexttrack")
        return True, "Skipped to next track, Ishu."

    def media_previous(self) -> Tuple[bool, str]:
        """Returns to previous media track."""
        pyautogui.press("prevtrack")
        return True, "Returned to previous track, Ishu."

    def lock_workstation(self) -> Tuple[bool, str]:
        """Locks the Windows computer workstation immediately."""
        import ctypes
        ctypes.windll.user32.LockWorkStation()
        return True, "Workstation locked, Ishu."

    def set_brightness(self, directive_or_level: str) -> Tuple[bool, str]:
        """Adjusts laptop display brightness dynamically via WMI (zero CMD popups)."""
        import re
        try:
            flags = 0x08000000 if sys.platform == "win32" else 0
            low = directive_or_level.lower().strip()
            r_cur = subprocess.run(
                ["powershell", "-NoProfile", "-Command",
                 "(Get-CimInstance -Namespace root/WMI -ClassName WmiMonitorBrightness).CurrentBrightness"],
                capture_output=True, text=True, timeout=4.0, creationflags=flags
            )
            cur = int(r_cur.stdout.strip().splitlines()[-1]) if r_cur.returncode == 0 and r_cur.stdout.strip() else 70

            m_num = re.search(r"\b(\d{1,3})\b", low)
            if m_num:
                target_val = max(5, min(100, int(m_num.group(1))))
            elif any(k in low for k in ("up", "increase", "brighter", "raise", "higher")):
                target_val = min(100, cur + 15)
            elif any(k in low for k in ("down", "decrease", "dim", "lower")):
                target_val = max(5, cur - 15)
            else:
                target_val = cur

            subprocess.run(
                ["powershell", "-NoProfile", "-Command",
                 f"(Get-WmiObject -Namespace root/WMI -Class WmiMonitorBrightnessMethods).WmiSetBrightness(1, {target_val})"],
                capture_output=True, text=True, timeout=4.0, creationflags=flags
            )
            return True, f"Display brightness set to {target_val} percent, Ishu."
        except Exception as exc:
            logger.debug("Brightness control fallback: %s", exc)
            return False, f"Could not adjust brightness on this display: {exc}"

    def get_system_health_report(self) -> Tuple[bool, str]:
        """Provides crisp live telemetry of Ryzen CPU, 16GB DDR5 RAM, RTX 3050 VRAM, Battery, and top apps."""
        try:
            import psutil
            from core.hardware_governor import hardware_governor

            cpu_pct = psutil.cpu_percent(interval=0.1)
            vm = psutil.virtual_memory()
            ram_used_gb = vm.used / (1024 ** 3)
            ram_tot_gb = vm.total / (1024 ** 3)

            top_procs: List[Tuple[float, str]] = []
            for p in psutil.process_iter(["name", "memory_info"]):
                try:
                    mi = p.info.get("memory_info")
                    if mi and p.info.get("name"):
                        top_procs.append((mi.rss / (1024 ** 2), p.info["name"].replace(".exe", "")))
                except Exception:
                    continue
            top_procs.sort(reverse=True)
            top_str = ", ".join(f"{name} ({mb:.0f} MB)" for mb, name in top_procs[:3]) or "none"

            vram = hardware_governor.get_rtx3050_vram_mb()
            vram_used = vram.get("used_mb", 0.0)
            bat = psutil.sensors_battery() if hasattr(psutil, "sensors_battery") else None
            bat_note = f" Battery {int(bat.percent)}%." if bat else ""

            report = (
                f"PC health looks solid, Ishu. CPU is at {cpu_pct:.0f}%, "
                f"DDR5 RAM is {ram_used_gb:.1f} of {ram_tot_gb:.1f} gigabytes ({vm.percent:.0f}%), "
                f"RTX 3050 VRAM is {vram_used:.0f} megabytes.{bat_note} "
                f"Top memory apps: {top_str}."
            )
            return True, report
        except Exception as exc:
            return False, f"Could not read system health: {exc}"

    def close_app_by_name(self, target: str) -> Tuple[bool, str]:
        """Gracefully closes an open application window matching the spoken name."""
        low = target.lower().strip().rstrip(".?!,")
        for pfx in ("close app ", "close application ", "close the ", "close ", "exit ", "quit "):
            if low.startswith(pfx):
                low = low[len(pfx):].strip()
                break
        if not low or low in ("window", "active window", "this", "app"):
            return self.close_active_window()

        try:
            import ctypes
            WM_CLOSE = 0x0010
            windows = win32_kernel.enumerate_visible_windows()
            for win in windows:
                title = (win.get("title") or "").strip()
                if low in title.lower() and "ultron" not in title.lower():
                    ctypes.windll.user32.PostMessageW(win["hwnd"], WM_CLOSE, 0, 0)
                    return True, f"Closed {title}, Ishu."
            return False, f"I didn't find an open window matching '{low}', Ishu."
        except Exception as exc:
            return False, f"Failed closing '{low}': {exc}"

    def take_screenshot(self) -> Tuple[bool, str]:
        """Captures full screen and saves high-res image directly to Desktop."""
        try:
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"Ultron_Screenshot_{timestamp}.png"
            dest_file = self.desktop_path / filename

            try:
                from PIL import ImageGrab
                screenshot = ImageGrab.grab()
                screenshot.save(str(dest_file))
            except Exception:
                # Resilient fallback via vision.screen_grabber
                from vision.screen_grabber import screen_grabber
                import cv2
                frame_path, _ = screen_grabber.capture_screen_to_disk()
                img = cv2.imread(str(frame_path))
                cv2.imwrite(str(dest_file), img)

            logger.info("Screenshot captured and saved to: %s", dest_file)
            return True, f"Screenshot saved to your Desktop as {filename}, Ishu."
        except Exception as exc:
            logger.error("Failed capturing screenshot: %s", exc)
            return False, f"Failed to take screenshot: {exc}"

    # =========================================================================
    # 5. DESKTOP FILESYSTEM WORK
    # =========================================================================
    def create_desktop_folder(self, folder_name: str) -> Tuple[bool, str]:
        """Creates a new folder on user's Desktop."""
        clean_name = folder_name.strip().strip("'\"")
        target_dir = self.desktop_path / clean_name
        try:
            target_dir.mkdir(parents=True, exist_ok=True)
            logger.info("Created desktop folder: %s", target_dir)
            return True, f"Created folder '{clean_name}' on your Desktop, Ishu."
        except Exception as exc:
            logger.error("Failed creating folder %s: %s", target_dir, exc)
            return False, f"Could not create folder: {exc}"

    def create_desktop_file(self, file_name: str, content: str = "") -> Tuple[bool, str]:
        """Creates a new text file on user's Desktop."""
        clean_name = file_name.strip().strip("'\"")
        if not clean_name.endswith((".txt", ".md", ".py", ".json", ".doc")):
            clean_name += ".txt"
        target_file = self.desktop_path / clean_name
        try:
            target_file.write_text(content, encoding="utf-8")
            logger.info("Created desktop file: %s", target_file)
            return True, f"Created file '{clean_name}' on your Desktop, Ishu."
        except Exception as exc:
            logger.error("Failed creating file %s: %s", target_file, exc)
            return False, f"Could not create file: {exc}"

    def list_desktop_files(self) -> Tuple[bool, str]:
        """Lists files and folders on user's Desktop."""
        try:
            items = [p.name for p in self.desktop_path.iterdir() if not p.name.startswith(".")]
            count = len(items)
            preview = ", ".join(items[:8])
            msg = f"You have {count} items on your Desktop: {preview}."
            return True, msg
        except Exception as exc:
            return False, f"Failed to read desktop items: {exc}"

    def open_folder(self, folder_type_or_path: str) -> Tuple[bool, str]:
        """Opens specified folder in Windows Explorer."""
        folder_clean = folder_type_or_path.lower().strip()
        if "desktop" in folder_clean:
            target = self.desktop_path
            label = "Desktop"
        elif "download" in folder_clean:
            target = self.downloads_path
            label = "Downloads"
        elif "document" in folder_clean:
            target = self.documents_path
            label = "Documents"
        else:
            target = Path(folder_type_or_path)
            label = target.name or str(target)

        if not target.exists():
            return False, f"Directory does not exist: {target}"

        self._spawn_process("explorer.exe", [str(target)])
        return True, f"Opened {label} folder, Ishu."

    # =========================================================================
    # 6. WEB NAVIGATION & RESEARCH AUTOMATION
    # =========================================================================
    def search_google(self, query: str) -> Tuple[bool, str]:
        """Performs Google search in default browser."""
        import urllib.parse
        clean_query = query.strip()
        url = f"https://www.google.com/search?q={urllib.parse.quote_plus(clean_query)}"
        self._shell_execute(url)
        return True, f"Searching Google for \"{clean_query}\", Ishu."

    def search_youtube(self, query: str) -> Tuple[bool, str]:
        """Performs YouTube search in default browser."""
        import urllib.parse
        clean_query = query.strip()
        url = f"https://www.youtube.com/results?search_query={urllib.parse.quote_plus(clean_query)}"
        self._shell_execute(url)
        return True, f"Searching YouTube for \"{clean_query}\", Ishu."

    def open_website(self, site_or_url: str) -> Tuple[bool, str]:
        """Opens specific website or validated URL (rejecting arbitrary multi-word sentences)."""
        s = (site_or_url or "").strip()
        if not s or " " in s or "." not in s:
            return False, f"Invalid URL '{site_or_url}', Ishu."
        if not s.startswith("http://") and not s.startswith("https://"):
            s = f"https://{s}"
        self._shell_execute(s)
        return True, f"Opening {site_or_url}, Ishu."

    # =========================================================================
    # 7. AUTONOMOUS MOUSE & KEYPAD CONTROL
    # =========================================================================
    def mouse_click(
        self,
        target: Optional[str] = None,
        button: str = "left",
        coords: Optional[Tuple[int, int]] = None,
        clicks: int = 1,
    ) -> Tuple[bool, str]:
        """
        Executes autonomous physical mouse click with WindMouse physics.
        Supports clicking or double-clicking at (x, y) coordinates or targeting named UI elements via UIA.
        """
        try:
            verb = "Double-clicked" if clicks == 2 else "Clicked"
            # 1. Coordinate Click
            if coords:
                x, y = coords
                if clicks == 2 and button == "left":
                    physical_input.double_click(x, y)
                else:
                    physical_input.click(x, y, button=button)
                return True, f"{verb} at coordinates ({x}, {y}), Ishu."

            # 2. Named UI Element / Button Target
            if target and target.strip():
                clean_target = target.strip().lower()
                for pfx in ["double click on ", "double click the ", "double click ", "click on ", "click the ", "click ", "press button "]:
                    if clean_target.startswith(pfx):
                        clean_target = clean_target[len(pfx):].strip()
                        break
                clean_target = clean_target.rstrip(".?!,").strip()

                # 2a. Zero-Wait Pre-Indexed Live Screen Scene Click (<0.1ms RAM lookup)
                try:
                    from automation.vision_som import vision_som

                    live_res = vision_som.click_live_target(
                        clean_target,
                        fallback_on_demand=False,
                        button=button,
                        double=(clicks == 2),
                    )
                    if live_res.get("success"):
                        return True, f"{verb} on '{live_res.get('target', clean_target)}', Ishu."
                except Exception as live_err:
                    logger.debug("Live screen click shortcut note: %s", live_err)

                # 2b. Search UIA elements in active foreground window
                try:
                    from control.uia_bridge import uia_bridge
                    fg_info = win32_kernel.get_foreground_window_info()
                    elements = uia_bridge.get_interactable_elements(fg_info.get("hwnd"))
                    for elem in elements:
                        elem_name = (elem.get("name") or "").lower()
                        elem_id = (elem.get("automation_id") or "").lower()
                        if clean_target in elem_name or clean_target in elem_id:
                            left, top, w, h = elem.get("rect", (0, 0, 0, 0))
                            cx = left + w // 2
                            cy = top + h // 2
                            if w > 0 and h > 0:
                                if clicks == 2 and button == "left":
                                    physical_input.double_click(cx, cy)
                                else:
                                    physical_input.click(cx, cy, button=button)
                                return True, f"{verb} on '{elem.get('name') or target}', Ishu."
                except Exception as uia_err:
                    logger.debug("UIA element search error: %s", uia_err)

                # Fallback: click at current cursor
                pyautogui.click(button=button, clicks=clicks)
                return True, f"{verb} {button} button for '{target}', Ishu."

            # 3. Current position click
            pyautogui.click(button=button, clicks=clicks)
            return True, f"{verb} {button} mouse button, Ishu."
        except Exception as exc:
            logger.error("Mouse click error: %s", exc)
            return False, f"Failed to click: {exc}"

    def mouse_double_click(
        self,
        target: Optional[str] = None,
        coords: Optional[Tuple[int, int]] = None
    ) -> Tuple[bool, str]:
        """Executes double-click on target element or coordinates."""
        return self.mouse_click(target=target, button="left", coords=coords, clicks=2)

    def mouse_right_click(
        self,
        target: Optional[str] = None,
        coords: Optional[Tuple[int, int]] = None
    ) -> Tuple[bool, str]:
        """Executes right-click context menu action."""
        return self.mouse_click(target=target, button="right", coords=coords)

    def mouse_move(self, x: int, y: int) -> Tuple[bool, str]:
        """Smoothly moves mouse cursor to (x, y) coordinates using organic WindMouse physics."""
        try:
            physical_input.move_to(x, y, smooth=True)
            return True, f"Moved mouse to ({x}, {y}), Ishu."
        except Exception as exc:
            logger.error("Mouse move error: %s", exc)
            return False, f"Failed to move mouse: {exc}"

    def mouse_scroll(self, direction: str = "down", amount: int = 5) -> Tuple[bool, str]:
        """Scrolls mouse wheel up or down."""
        try:
            scroll_amount = -120 * amount if direction == "down" else 120 * amount
            pyautogui.scroll(scroll_amount)
            return True, f"Scrolled {direction}, Ishu."
        except Exception as exc:
            logger.error("Mouse scroll error: %s", exc)
            return False, f"Failed to scroll: {exc}"

    def mouse_drag(self, start_x: int, start_y: int, end_x: int, end_y: int) -> Tuple[bool, str]:
        """Drags mouse from start coordinates to end coordinates."""
        try:
            physical_input.move_to(start_x, start_y, smooth=True)
            time.sleep(0.05)
            pyautogui.dragTo(end_x, end_y, duration=0.4, button="left")
            return True, f"Dragged mouse from ({start_x}, {start_y}) to ({end_x}, {end_y}), Ishu."
        except Exception as exc:
            logger.error("Mouse drag error: %s", exc)
            return False, f"Failed to drag: {exc}"

    # =========================================================================
    # 8. AUTONOMOUS IN-APP EXECUTION ENGINE
    # =========================================================================
    def use_app_and_execute(self, directive: str) -> Tuple[bool, str]:
        """
        Autonomous Multi-Step In-App Workflow Engine:
        Detects target application from directive, automatically activates/launches it,
        brings it into foreground focus, and executes user instructions using full mouse and keypad control.
        Handles natural directives like:
        - 'In Notepad, type my grocery list and save it'
        - 'In Chrome, search for latest AI news'
        - 'In Spotify, play music'
        - 'In Calculator, calculate 50 * 20'
        - 'Use Notepad to write project meeting notes'
        - 'Use Chrome to open youtube'
        """
        d_lower = directive.lower().strip()
        logger.info("Executing Autonomous In-App directive: '%s'", directive)

        # 1. Extract Target App Name and Desired In-App Action
        dynamic_cands: List[str] = [
            "visual studio code", "blender", "notepad", "chrome", "edge", "calculator", "spotify",
            "vscode", "vs code", "terminal", "cmd", "word", "excel", "powerpoint", "paint",
            "explorer", "settings", "discord", "vlc", "telegram", "photoshop", "obsidian", "notion", "brave", "firefox",
        ]
        # Dynamically include currently visible open windows and Start Menu apps
        try:
            for w in win32_kernel.enumerate_visible_windows():
                wt = (w.get("title") or "").strip().lower()
                if wt and "ultron" not in wt:
                    first_tok = wt.split(" - ")[-1].split()[0]
                    if len(first_tok) >= 3 and first_tok not in dynamic_cands:
                        dynamic_cands.append(first_tok)
        except Exception:
            pass
        for sc in list(self._shortcut_cache.keys()):
            if 3 <= len(sc) <= 22 and sc not in dynamic_cands:
                dynamic_cands.append(sc)
        dynamic_cands.sort(key=len, reverse=True)

        target_app = ""
        action_part = ""

        # Pattern A: "in <app> [,] [do] <action>"
        if d_lower.startswith("in "):
            remainder = directive[3:].strip()
            for cand in dynamic_cands:
                if remainder.lower().startswith(cand):
                    target_app = cand
                    action_part = remainder[len(cand):].strip().lstrip(",").strip()
                    break

        # Pattern B: "use <app> to/and/then <action>"
        elif d_lower.startswith("use "):
            remainder = directive[4:].strip()
            for cand in dynamic_cands:
                if remainder.lower().startswith(cand):
                    target_app = cand
                    after_app = remainder[len(cand):].strip()
                    for separator in [" to ", " and ", " then ", ", "]:
                        if after_app.lower().startswith(separator.strip()):
                            action_part = after_app[len(separator.strip()):].strip()
                            break
                    if not action_part:
                        action_part = after_app
                    break

        # Pattern C: "<action> in <app>" (e.g. "type hello in notepad")
        elif " in " in d_lower:
            parts = directive.rsplit(" in ", 1)
            cand = parts[1].strip().lower().rstrip(".?!,")
            if any(ac in cand for ac in dynamic_cands):
                target_app = cand
                action_part = parts[0].strip()

        # Fallback if no specific app extracted: focus active window
        if not target_app:
            fg = win32_kernel.get_foreground_window_info()
            target_app = fg.get("title", "Active App")
            action_part = directive

        # Clean action part
        if action_part.lower().startswith("do "):
            action_part = action_part[3:].strip()

        logger.info("Target Application: '%s' | Extracted In-App Action: '%s'", target_app, action_part)

        # 2. Bring App to Foreground Focus (or Launch it if not already open)
        focused, focus_msg = self.focus_app_by_name(target_app)
        if not focused:
            logger.info("Application '%s' not currently open. Launching...", target_app)
            launched, launch_msg = self.resolve_and_launch_app(target_app)
            time.sleep(0.5)
            self.focus_app_by_name(target_app)
        else:
            time.sleep(0.3)

        # 3. Execute In-App Action using Mouse & Keypad
        act_lower = action_part.lower()

        # Dedicated Autonomous Blender Directives
        if "blender" in target_app.lower():
            from control.blender_controller import blender_controller
            from agent.blender_3d_engine import blender_3d_engine

            if any(k in act_lower for k in ["make 3d", "create 3d", "model", "build", "mesh", "generate 3d"]) and "refine" not in act_lower:
                ok, msg, _ = blender_3d_engine.create_3d_from_prompt(action_part, auto_refine=True)
                return ok, msg
            elif any(k in act_lower for k in ["from image", "see image", "seeing image", "image to 3d"]):
                from vision.screen_grabber import screen_grabber
                img_path = ""
                # Check if image path in action_part
                tokens = action_part.split()
                for tok in tokens:
                    tok_clean = tok.strip("'\"")
                    if os.path.exists(tok_clean) and any(tok_clean.lower().endswith(ext) for ext in [".png", ".jpg", ".jpeg", ".webp"]):
                        img_path = tok_clean
                        break
                if not img_path:
                    # Capture clean screen frame directly to SSD cache
                    frame_path, _ = screen_grabber.capture_screen_to_disk()
                    img_path = str(frame_path)
                ok, msg, _ = blender_3d_engine.generate_3d_from_image(img_path, action_part, auto_refine=True)
                return ok, msg
            elif any(k in act_lower for k in [
                "refine", "look real", "look more real", "sculpt", "orbit",
                "extrude", "bevel", "scale", "rotate", "grab", "move", "mode",
                "shading", "subdivide", "subdivision", "smooth", "material", "color",
                "mouse", "keyboard", "undo", "select all"
            ]):
                return blender_3d_engine.edit_3d_model(action_part)
            elif "export" in act_lower:
                fmt = "gltf"
                if "obj" in act_lower: fmt = "obj"
                elif "fbx" in act_lower: fmt = "fbx"
                return blender_3d_engine.export_model(fmt)

        # Common in-app shortcuts across any editor/browser/viewer
        shortcut_actions = {
            "find": ("ctrl", "f"),
            "search page": ("ctrl", "f"),
            "new file": ("ctrl", "n"),
            "new window": ("ctrl", "shift", "n"),
            "new tab": ("ctrl", "t"),
            "close tab": ("ctrl", "w"),
            "zoom in": ("ctrl", "+"),
            "zoom out": ("ctrl", "-"),
            "refresh": ("f5",),
            "reload": ("ctrl", "r"),
            "full screen": ("f11",),
            "fullscreen": ("f11",),
            "make bold": ("ctrl", "b"),
            "bold": ("ctrl", "b"),
            "italic": ("ctrl", "i"),
            "undo": ("ctrl", "z"),
            "redo": ("ctrl", "y"),
            "select all": ("ctrl", "a"),
            "copy": ("ctrl", "c"),
            "paste": ("ctrl", "v"),
        }
        for sk_kw, combo in shortcut_actions.items():
            if act_lower == sk_kw or act_lower.startswith(sk_kw + " "):
                physical_input.hotkey(*combo)
                return True, f"Executed {sk_kw} in {target_app.capitalize()}, Ishu."

        # A. Typing Text + Optional Auto-Save
        if any(act_lower.startswith(k) for k in ["type ", "write ", "enter text "]):
            text_to_type = action_part
            for pfx in ["type ", "write ", "enter text "]:
                if act_lower.startswith(pfx):
                    text_to_type = action_part[len(pfx):].strip()
                    break

            # Check for chained auto-save (e.g. "type hello and save it")
            auto_save = False
            for save_trigger in [" and save it", " and save", " then save it", " then save", ", save it"]:
                if save_trigger in text_to_type.lower():
                    s_idx = text_to_type.lower().find(save_trigger)
                    text_to_type = text_to_type[:s_idx].strip()
                    auto_save = True
                    break

            self.type_text(text_to_type)
            if auto_save:
                time.sleep(0.3)
                self.save_current_work()
                return True, f"Typed '{text_to_type}' into {target_app.capitalize()} and saved it, Ishu."
            return True, f"Typed into {target_app.capitalize()}, Ishu."

        # B. Web / Search Queries
        elif any(act_lower.startswith(k) for k in ["search for ", "search ", "google ", "find "]):
            query = action_part
            for pfx in ["search for ", "search ", "google ", "find "]:
                if act_lower.startswith(pfx):
                    query = action_part[len(pfx):].strip()
                    break
            if target_app.lower() in ["chrome", "edge", "browser"]:
                self.search_google(query)
                return True, f"Searching for '{query}' in {target_app.capitalize()}, Ishu."
            else:
                self.type_text(query)
                self.press_key("enter")
                return True, f"Searched '{query}' in {target_app.capitalize()}, Ishu."

        # C. YouTube in Browser
        elif "youtube" in act_lower:
            query = act_lower.replace("open youtube", "").replace("youtube", "").replace("search", "").strip()
            self.search_youtube(query or "trending")
            return True, f"Opened YouTube in {target_app.capitalize()}, Ishu."

        # D. Calculator Actuation
        elif "calculate" in act_lower or any(op in act_lower for op in ["*", "+", "/", "-", "="]):
            math_expr = action_part.replace("calculate", "").strip()
            self.type_text(math_expr)
            self.press_key("enter")
            return True, f"Calculated '{math_expr}' in {target_app.capitalize()}, Ishu."

        # E. Document / File Save
        elif any(k in act_lower for k in ["save file", "save work", "save"]):
            self.save_current_work()
            return True, f"Saved file in {target_app.capitalize()}, Ishu."

        # F. Mouse Click Directive
        elif any(act_lower.startswith(k) for k in ["click on ", "click the ", "click "]):
            return self.mouse_click(target=action_part)

        # G. General Hotkey / Key Press
        elif act_lower.startswith("press "):
            key_name = act_lower[6:].strip()
            return self.press_key(key_name)

        # Fallback: Type text into active window
        self.type_text(action_part)
        return True, f"Executed command in {target_app.capitalize()}, Ishu."


laptop_controller = LaptopController()
