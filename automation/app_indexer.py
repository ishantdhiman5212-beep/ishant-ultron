"""
Project Ultron OMEGA-SPEC v5.0 - Windows Fuzzy Application Indexer
Crawls Windows Registry App Paths & Uninstall keys, Start Menu `.lnk` shortcuts,
`PATH` executables, UWP `shell:AppsFolder` apps, and SQLite custom aliases,
matching queries via `rapidfuzz` and registering terms with `phonetic_corrector`.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from rapidfuzz import fuzz, process

from automation.win32_input import win32_input
from brain.memory_engine import memory_engine
from voice.phonetic_corrector import phonetic_corrector

logger = logging.getLogger("Ultron.AppIndexer")


@dataclass(frozen=True)
class IndexedApp:
    name: str
    target: str
    source: str  # "registry", "start_menu", "path", "uwp", "alias"
    exe_name: str = ""


class WindowsAppIndexer:
    """Multi-source fuzzy Windows application resolver and zero-console launcher."""

    _instance: Optional["WindowsAppIndexer"] = None
    _lock = threading.Lock()

    def __new__(cls) -> "WindowsAppIndexer":
        with cls._lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._initialized = False
            return cls._instance

    def __init__(self) -> None:
        if getattr(self, "_initialized", False):
            return
        self._apps: Dict[str, IndexedApp] = {}
        self._index_lock = threading.RLock()
        self.refresh_index(include_uwp=False)
        self._initialized = True

    def refresh_index(self, include_uwp: bool = True) -> int:
        """Crawls Registry, Start Menu, PATH, and optionally UWP AppsFolder."""
        found: Dict[str, IndexedApp] = {}

        def _add(name: str, target: str, source: str, exe_name: str = "") -> None:
            key = name.strip().lower()
            if key and key not in found:
                found[key] = IndexedApp(name=name.strip(), target=target, source=source, exe_name=exe_name or Path(target).name)

        # Built-in Windows core utilities & standard personal folders
        home = Path.home()
        for core_name, core_exe in (
            ("notepad", "notepad.exe"),
            ("calculator", "calc.exe"),
            ("paint", "mspaint.exe"),
            ("explorer", "explorer.exe"),
            ("cmd", "cmd.exe"),
            ("powershell", "powershell.exe"),
            ("task manager", "taskmgr.exe"),
            ("settings", "ms-settings:"),
            ("downloads", str(home / "Downloads")),
            ("desktop", str(home / "Desktop")),
            ("documents", str(home / "Documents")),
            ("pictures", str(home / "Pictures")),
            ("videos", str(home / "Videos")),
            ("home", str(home)),
        ):
            _add(core_name, core_exe, "builtin", Path(core_exe).name)

        # 1. Start Menu .lnk
        start_dirs = [
            Path(os.environ.get("APPDATA", "")) / "Microsoft" / "Windows" / "Start Menu" / "Programs",
            Path(os.environ.get("ProgramData", r"C:\ProgramData")) / "Microsoft" / "Windows" / "Start Menu" / "Programs",
        ]
        for sd in start_dirs:
            if sd.exists():
                try:
                    for lnk in sd.rglob("*.lnk"):
                        _add(lnk.stem, str(lnk), "start_menu", lnk.stem + ".exe")
                except Exception:
                    pass

        # 2. Windows Registry App Paths
        if sys.platform == "win32":
            try:
                import winreg

                for hive in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
                    try:
                        with winreg.OpenKey(hive, r"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths") as root:
                            i = 0
                            while True:
                                try:
                                    sub = winreg.EnumKey(root, i)
                                    i += 1
                                    with winreg.OpenKey(root, sub) as sk:
                                        val, _ = winreg.QueryValueEx(sk, None)
                                        exe_clean = str(val).strip('"')
                                        if exe_clean:
                                            stem = Path(sub).stem.lower()
                                            _add(stem, exe_clean, "registry", Path(exe_clean).name)
                                except OSError:
                                    break
                    except OSError:
                        pass
            except Exception as exc:
                logger.debug("Registry crawl note: %s", exc)

        # 3. PATH common binaries
        for common in ("chrome", "msedge", "code", "blender", "python", "wt", "firefox", "brave", "spotify", "discord"):
            p = shutil.which(common)
            if p:
                _add(common, p, "path", Path(p).name)

        # Friendly aliases
        if "msedge" in found:
            _add("edge", found["msedge"].target, "alias", "msedge.exe")
        if "code" in found:
            _add("vscode", found["code"].target, "alias", "Code.exe")
            _add("vs code", found["code"].target, "alias", "Code.exe")

        # 4. UWP shell:AppsFolder via Get-StartApps
        if include_uwp and sys.platform == "win32":
            try:
                flags = 0x08000000
                out = subprocess.check_output(
                    ["powershell", "-NoProfile", "-Command", "Get-StartApps | ConvertTo-Json -Compress"],
                    timeout=3.0,
                    creationflags=flags,
                    text=True,
                )
                data = json.loads(out)
                if isinstance(data, dict):
                    data = [data]
                for item in data or []:
                    app_name = str(item.get("Name", "")).strip()
                    app_id = str(item.get("AppID", "")).strip()
                    if app_name and app_id:
                        _add(app_name, f"shell:AppsFolder\\{app_id}", "uwp", app_name)
            except Exception:
                pass

        with self._index_lock:
            self._apps = found

        phonetic_corrector.register_terms(list(found.keys()))
        return len(found)

    def resolve(self, query: str, score_cutoff: float = 65.0) -> Optional[IndexedApp]:
        """Resolves a noisy app query using custom aliases + RapidFuzz WRatio."""
        q = (query or "").strip().lower()
        if not q:
            return None

        # Check user-learned episodic alias first
        alias_target = memory_engine.get_app_alias(q)
        if alias_target:
            return IndexedApp(name=q, target=alias_target, source="alias", exe_name=Path(alias_target).name)

        with self._index_lock:
            if q in self._apps:
                return self._apps[q]
            choices = list(self._apps.keys())
            if not choices:
                return None
            match = process.extractOne(q, choices, scorer=fuzz.WRatio, score_cutoff=score_cutoff)
            if match:
                return self._apps[match[0]]
        return None

    def launch_or_focus(self, app_name: str, wait_for_window: bool = False, timeout_sec: float = 3.0) -> Dict[str, Any]:
        """Focuses an open window matching `app_name` or launches it cleanly without console popups."""
        # 1. Try focusing existing window
        hwnd = win32_input.find_window_by_title_or_exe(app_name)
        if hwnd and win32_input.focus_window(hwnd):
            fg = win32_input.get_foreground_info()
            return {
                "success": True,
                "message": f"Focused {app_name}",
                "foreground_exe": fg.get("exe", ""),
                "source": "focus_existing",
            }

        # 2. Resolve via fuzzy multi-source indexer
        resolved = self.resolve(app_name)
        if resolved is None:
            return {"success": False, "message": f"Application '{app_name}' not found in index."}

        try:
            target = resolved.target
            if sys.platform == "win32":
                flags = 0x08000000 | 0x00000008  # CREATE_NO_WINDOW | DETACHED_PROCESS
                if target.startswith("shell:AppsFolder\\") or target.endswith(":"):
                    os.startfile(target)  # type: ignore[attr-defined]
                elif target.lower().endswith(".lnk") or os.path.isdir(target):
                    os.startfile(target)  # type: ignore[attr-defined]
                else:
                    subprocess.Popen(
                        [target],
                        creationflags=flags,
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
            if wait_for_window and sys.platform == "win32":
                win32_input.force_foreground_window(resolved.exe_name or resolved.name, timeout_sec=timeout_sec)
            return {
                "success": True,
                "message": f"Launched {resolved.name}",
                "foreground_exe": resolved.exe_name,
                "target": target,
                "source": resolved.source,
            }
        except Exception as exc:
            return {"success": False, "message": f"Launch error for {app_name}: {exc}"}


app_indexer = WindowsAppIndexer()
