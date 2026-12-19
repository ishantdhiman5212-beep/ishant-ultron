"""
Project Ultron OMEGA-SPEC v5.0 - OS Controls (Window Snap, Virtual Desktops, pycaw Audio, Brightness)
Provides deterministic Win32 window management, per-app & master `pycaw` WASAPI volume,
virtual desktop switching, WMI brightness, and safe shell execution.
"""

from __future__ import annotations

import ctypes
import logging
import os
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional

from automation.win32_input import win32_input

logger = logging.getLogger("Ultron.OSControls")


class OSControlsEngine:
    """Unified Windows 11 OS control plane."""

    def _get_master_volume_interface(self) -> Any:
        if sys.platform != "win32":
            return None
        try:
            from pycaw.pycaw import AudioUtilities

            speakers = AudioUtilities.GetSpeakers()
            return speakers.EndpointVolume
        except Exception as exc:
            logger.debug("pycaw EndpointVolume note: %s", exc)
            return None

    def get_master_volume_pct(self) -> Optional[int]:
        vol = self._get_master_volume_interface()
        if vol is None:
            return None
        try:
            return int(round(float(vol.GetMasterVolumeLevelScalar()) * 100.0))
        except Exception:
            return None

    def set_master_volume_pct(self, level_pct: int) -> bool:
        vol = self._get_master_volume_interface()
        lvl = max(0, min(100, int(level_pct)))
        if vol is not None:
            try:
                vol.SetMasterVolumeLevelScalar(lvl / 100.0, None)
                return True
            except Exception:
                pass
        return False

    def set_app_volume_pct(self, app_exe: str, level_pct: int) -> bool:
        """Adjusts per-application WASAPI volume via `pycaw` AudioSessionManager."""
        if sys.platform != "win32":
            return False
        lvl = max(0.0, min(1.0, float(level_pct) / 100.0))
        target = (app_exe or "").lower().strip()
        try:
            from pycaw.pycaw import AudioUtilities

            sessions = AudioUtilities.GetAllSessions()
            updated = False
            for session in sessions:
                proc = session.Process
                if proc and target in proc.name().lower():
                    session.SimpleAudioVolume.SetMasterVolume(lvl, None)
                    updated = True
            return updated
        except Exception as exc:
            logger.debug("Per-app pycaw volume failed: %s", exc)
            return False

    def control_media_or_volume(self, args: Dict[str, Any]) -> Dict[str, Any]:
        action = str(args.get("action", "")).lower()
        delta = int(args.get("delta", 10))
        app_name = str(args.get("app_name", "")).strip()

        if app_name and "level" in args:
            ok = self.set_app_volume_pct(app_name, int(args["level"]))
            return {"success": ok, "message": f"Set {app_name} volume to {args['level']}%"}

        if action == "volume_set":
            lvl = int(args.get("level", 50))
            ok = self.set_master_volume_pct(lvl)
            return {"success": ok, "message": f"Volume set to {lvl}%"}

        if action == "volume_up":
            cur = self.get_master_volume_pct()
            if cur is not None and self.set_master_volume_pct(min(100, cur + delta)):
                return {"success": True, "message": f"Volume raised to {min(100, cur + delta)}%"}
            win32_input.send_hotkey(["volume_up"])
            return {"success": True, "message": "Volume up"}

        if action == "volume_down":
            cur = self.get_master_volume_pct()
            if cur is not None and self.set_master_volume_pct(max(0, cur - delta)):
                return {"success": True, "message": f"Volume lowered to {max(0, cur - delta)}%"}
            win32_input.send_hotkey(["volume_down"])
            return {"success": True, "message": "Volume down"}

        if action in ("mute", "unmute"):
            vol = self._get_master_volume_interface()
            if vol is not None:
                try:
                    vol.SetMute(1 if action == "mute" else 0, None)
                    return {"success": True, "message": f"Audio {action}d"}
                except Exception:
                    pass
            win32_input.send_hotkey(["volume_mute"])
            return {"success": True, "message": f"Audio {action} toggled"}

        media_map = {
            "play_pause": "media_play_pause",
            "next_track": "media_next",
            "previous_track": "media_prev",
        }
        if action in media_map:
            ok = win32_input.send_hotkey([media_map[action]])
            return {"success": ok, "message": f"Media {action}"}

        return {"success": False, "message": f"Unknown media/volume action '{action}'"}

    def manage_window(self, action: str) -> Dict[str, Any]:
        """Handles window snap, minimize, maximize, close, show desktop, & virtual desktops."""
        act = (action or "").lower().strip()
        if act == "snap_left":
            ok = win32_input.send_hotkey(["win", "left"])
            return {"success": ok, "message": "Snapped window left"}
        if act == "snap_right":
            ok = win32_input.send_hotkey(["win", "right"])
            return {"success": ok, "message": "Snapped window right"}
        if act == "show_desktop":
            ok = win32_input.send_hotkey(["win", "d"])
            return {"success": ok, "message": "Toggled desktop"}
        if act == "virtual_desktop_next":
            ok = win32_input.send_hotkey(["ctrl", "win", "right"])
            return {"success": ok, "message": "Switched to next virtual desktop"}
        if act == "virtual_desktop_prev":
            ok = win32_input.send_hotkey(["ctrl", "win", "left"])
            return {"success": ok, "message": "Switched to previous virtual desktop"}
        if act == "virtual_desktop_new":
            ok = win32_input.send_hotkey(["ctrl", "win", "d"])
            return {"success": ok, "message": "Created new virtual desktop"}
        if act == "task_view":
            ok = win32_input.send_hotkey(["win", "tab"])
            return {"success": ok, "message": "Opened Task View"}

        if sys.platform == "win32" and win32_input.user32:
            hwnd = int(win32_input.user32.GetForegroundWindow())
            if hwnd:
                if act in ("minimize", "minimize_window", "minimize_this"):
                    win32_input.user32.ShowWindow(hwnd, 6)  # SW_MINIMIZE
                    return {"success": True, "message": "Minimized window"}
                if act in ("maximize", "maximize_window", "maximize_this"):
                    win32_input.user32.ShowWindow(hwnd, 3)  # SW_MAXIMIZE
                    return {"success": True, "message": "Maximized window"}
                if act in ("close", "close_window", "close_this"):
                    win32_input.user32.PostMessageW(hwnd, 0x0010, 0, 0)  # WM_CLOSE
                    return {"success": True, "message": "Closed active window"}

        return {"success": False, "message": f"Window action '{act}' could not execute"}

    @staticmethod
    def set_brightness(level_pct: int) -> bool:
        """Sets display brightness via Windows WMI without visible console window."""
        if sys.platform != "win32":
            return False
        lvl = max(0, min(100, int(level_pct)))
        try:
            cmd = (
                f"(Get-WmiObject -Namespace root/WMI -Class WmiMonitorBrightnessMethods)"
                f".WmiSetBrightness(1, {lvl})"
            )
            subprocess.run(
                ["powershell", "-NoProfile", "-Command", cmd],
                timeout=3.0,
                creationflags=0x08000000,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
            return True
        except Exception:
            return False

    @staticmethod
    def list_open_windows(limit: int = 30) -> List[Dict[str, Any]]:
        """Lists visible top-level external windows (`hwnd`, `exe`, `title`, `rect`, `minimized`)."""
        if sys.platform != "win32" or not win32_input.user32:
            return []
        from ctypes import wintypes
        import psutil

        results: List[Dict[str, Any]] = []
        user32 = win32_input.user32
        WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

        def _cb(hwnd: int, _lp: int) -> bool:
            if len(results) >= limit or not user32.IsWindowVisible(hwnd):
                return True
            pid = wintypes.DWORD(0)
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
            pid_val = int(pid.value)
            if not pid_val or pid_val == os.getpid():
                return True
            title = win32_input._safe_window_title(hwnd, pid_val)
            exe = ""
            try:
                exe = psutil.Process(pid_val).name()
            except Exception:
                pass
            if not title and not exe:
                return True
            rect = win32_input.get_window_rect(hwnd) or (0, 0, 0, 0)
            results.append(
                {
                    "hwnd": int(hwnd),
                    "exe": exe,
                    "title": title,
                    "rect": rect,
                    "minimized": bool(user32.IsIconic(hwnd)),
                }
            )
            return True

        user32.EnumWindows(WNDENUMPROC(_cb), 0)
        return results

    @staticmethod
    def tile_windows_side_by_side(left_app: str, right_app: str) -> Dict[str, Any]:
        """Opens/focuses two apps cleanly and tiles them 50/50 side-by-side (`Win+Left` & `Win+Right`)."""
        from automation.app_indexer import app_indexer

        r1 = app_indexer.launch_or_focus(left_app, wait_for_window=True, timeout_sec=3.0)
        if not r1.get("success"):
            return {"success": False, "message": f"Left app error: {r1.get('message')}"}
        time.sleep(0.12)
        win32_input.send_hotkey(["win", "left"])
        time.sleep(0.12)
        win32_input.press_key("escape")  # Close Windows Snap Assist overlay if it pops up

        r2 = app_indexer.launch_or_focus(right_app, wait_for_window=True, timeout_sec=3.0)
        if not r2.get("success"):
            return {"success": False, "message": f"Right app error: {r2.get('message')}"}
        time.sleep(0.12)
        win32_input.send_hotkey(["win", "right"])
        return {"success": True, "message": f"Tiled '{left_app}' (left) and '{right_app}' (right) side-by-side."}


os_controls = OSControlsEngine()
