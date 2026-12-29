"""
Project Ultron - Autonomous Windows OS Toolkit (`brain/os_tools.py`)
Unified, firewall-gated & AST-verified executive tools for the ReAct reasoning engine:
- Filesystem management (`list_dir`, `read_file`, `write_file`, `search_files`, `mkdir`)
- Isolated AST-verified Python execution & PowerShell/CLI automation (`run_python`, `run_shell`)
- Windows UIA tree inspection & live control actuation (`uia_inspect`, `uia_act`, `screen_click`, `screen_type`, `hotkey`, `scroll`)
- Application lifecycle & window orchestration (`app_launch`, `window_manage`, `blender_cad`)
- Live Web/Browser automation (`browser_open`, `browser_search`, `browser_dom`)
- System telemetry snapshot (`system_telemetry`)
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import psutil

from config.settings import settings
from security.action_firewall import RiskTier, action_firewall
from security.ast_code_verifier import verify_python_code
from security.privacy_redactor import privacy_redactor

logger = logging.getLogger("Ultron.OSTools")

_NO_WINDOW_FLAGS = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
_SAFE_READ_EXTS = frozenset({
    ".txt", ".md", ".py", ".json", ".yaml", ".yml", ".toml", ".ini", ".cfg",
    ".csv", ".log", ".html", ".css", ".js", ".ts", ".ps1", ".bat", ".xml",
})


def _resolve_user_path(raw_path: str) -> Path:
    p = Path(os.path.expandvars(os.path.expanduser(str(raw_path or ".").strip())))
    if not p.is_absolute():
        p = Path(settings.WORKSPACE_DIR) / p
    return p.resolve()


def _truncate_text(text: str, limit: int = 2400) -> str:
    txt = (text or "").strip()
    if len(txt) <= limit:
        return txt
    return txt[:limit] + f"\n... [truncated {len(txt) - limit} chars]"


def tool_list_dir(args: Dict[str, Any]) -> Dict[str, Any]:
    path_str = str(args.get("path", ".") or ".")
    target = _resolve_user_path(path_str)
    tier, reason = action_firewall.evaluate_action("list_dir", str(target), {"path": str(target)})
    if tier == RiskTier.TIER_3_FORBIDDEN:
        return {"success": False, "error": reason, "message": reason}
    if not target.exists() or not target.is_dir():
        return {"success": False, "message": f"Directory not found: {target}"}
    items: List[Dict[str, Any]] = []
    max_items = max(1, min(80, int(args.get("limit", 40) or 40)))
    for entry in sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))[:max_items]:
        items.append({
            "name": entry.name,
            "type": "dir" if entry.is_dir() else "file",
            "size": entry.stat().st_size if entry.is_file() else 0,
        })
    summary = ", ".join(f"{it['name']}{'/' if it['type']=='dir' else ''}" for it in items[:20])
    return {"success": True, "path": str(target), "count": len(items), "items": items, "message": f"{len(items)} items in {target}: {summary}"}


def tool_read_file(args: Dict[str, Any]) -> Dict[str, Any]:
    path_str = str(args.get("path", "") or "").strip()
    if not path_str:
        return {"success": False, "message": "Missing 'path' argument."}
    target = _resolve_user_path(path_str)
    tier, reason = action_firewall.evaluate_action("read_file", str(target), {"path": str(target)})
    if tier == RiskTier.TIER_3_FORBIDDEN:
        return {"success": False, "error": reason, "message": reason}
    if not target.exists() or not target.is_file():
        return {"success": False, "message": f"File not found: {target}"}
    max_chars = max(200, min(8000, int(args.get("max_chars", 3500) or 3500)))
    try:
        content = target.read_text(encoding="utf-8", errors="replace")
        return {
            "success": True,
            "path": str(target),
            "bytes": target.stat().st_size,
            "content": _truncate_text(content, max_chars),
            "message": f"Read {min(len(content), max_chars)} chars from {target.name}",
        }
    except Exception as exc:
        return {"success": False, "message": f"Failed reading {target}: {exc}"}


def tool_write_file(args: Dict[str, Any]) -> Dict[str, Any]:
    path_str = str(args.get("path", "") or "").strip()
    content = str(args.get("content", "") or "")
    append_mode = bool(args.get("append", False))
    if not path_str:
        return {"success": False, "message": "Missing 'path' argument."}
    target = _resolve_user_path(path_str)
    tier, reason = action_firewall.evaluate_action("write_file", str(target), {"file_path": str(target)})
    if tier == RiskTier.TIER_3_FORBIDDEN:
        return {"success": False, "error": reason, "message": reason}
    if tier == RiskTier.TIER_2_CRITICAL and not bool(args.get("approved", False)):
        return {
            "success": False,
            "requires_confirmation": True,
            "risk_tier": int(tier),
            "message": f"Firewall confirmation required: {reason}",
        }
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        if append_mode:
            with open(target, "a", encoding="utf-8") as fh:
                fh.write(content)
        else:
            target.write_text(content, encoding="utf-8")
        return {
            "success": True,
            "path": str(target),
            "bytes_written": len(content.encode("utf-8")),
            "message": f"Wrote {len(content)} chars to {target.name}",
        }
    except Exception as exc:
        return {"success": False, "message": f"Write failed for {target}: {exc}"}


def tool_search_files(args: Dict[str, Any]) -> Dict[str, Any]:
    pattern = str(args.get("pattern", "*") or "*").strip()
    root_str = str(args.get("path", ".") or ".")
    root = _resolve_user_path(root_str)
    if not root.exists():
        return {"success": False, "message": f"Search path does not exist: {root}"}
    tier, reason = action_firewall.evaluate_action("search_files", str(root), {"path": str(root), "pattern": pattern})
    if tier == RiskTier.TIER_3_FORBIDDEN:
        return {"success": False, "error": reason, "message": reason}
    matches: List[str] = []
    limit = max(1, min(50, int(args.get("limit", 25) or 25)))
    try:
        for p in root.rglob(pattern):
            if any(part in (".git", "__pycache__", "node_modules", ".pytest_cache") for part in p.parts):
                continue
            matches.append(str(p.relative_to(root)) if p.is_relative_to(root) else str(p))
            if len(matches) >= limit:
                break
        return {"success": True, "root": str(root), "matches": matches, "count": len(matches), "message": f"Found {len(matches)} matches"}
    except Exception as exc:
        return {"success": False, "message": f"Search failed: {exc}"}


def tool_mkdir(args: Dict[str, Any]) -> Dict[str, Any]:
    path_str = str(args.get("path", "") or "").strip()
    if not path_str:
        return {"success": False, "message": "Missing directory 'path'."}
    target = _resolve_user_path(path_str)
    tier, reason = action_firewall.evaluate_action("mkdir", str(target), {"file_path": str(target)})
    if tier == RiskTier.TIER_3_FORBIDDEN:
        return {"success": False, "error": reason, "message": reason}
    try:
        target.mkdir(parents=True, exist_ok=True)
        return {"success": True, "path": str(target), "message": f"Directory ready: {target}"}
    except Exception as exc:
        return {"success": False, "message": f"mkdir failed: {exc}"}


def tool_run_python(args: Dict[str, Any]) -> Dict[str, Any]:
    code = str(args.get("code", "") or "").strip()
    timeout_sec = max(1.0, min(60.0, float(args.get("timeout_sec", 20.0) or 20.0)))
    if not code:
        return {"success": False, "message": "Missing Python 'code'."}

    tier, reason = action_firewall.evaluate_action("python_exec", code[:180], {"code_len": len(code)})
    if tier == RiskTier.TIER_3_FORBIDDEN:
        return {"success": False, "error": reason, "message": reason}

    safe_ok, violations = verify_python_code(code)
    if not safe_ok:
        return {
            "success": False,
            "error": "AST_VIOLATION",
            "violations": violations,
            "message": f"AST security check rejected Python code: {'; '.join(violations[:3])}",
        }

    sandbox_dir = Path(settings.DATA_ROOT) / "runtime_cache" / "sandbox"
    sandbox_dir.mkdir(parents=True, exist_ok=True)
    script_path = sandbox_dir / f"react_py_{uuid.uuid4().hex[:8]}.py"
    try:
        script_path.write_text(code, encoding="utf-8")
        t0 = time.perf_counter()
        proc = subprocess.run(
            [sys.executable, str(script_path)],
            cwd=str(settings.WORKSPACE_DIR),
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            creationflags=_NO_WINDOW_FLAGS,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        out = _truncate_text(proc.stdout, 2000)
        err = _truncate_text(proc.stderr, 1500)
        ok = proc.returncode == 0
        return {
            "success": ok,
            "returncode": proc.returncode,
            "stdout": out,
            "stderr": err,
            "duration_ms": round(elapsed_ms, 1),
            "message": out or err or f"Python exited with code {proc.returncode}",
        }
    except subprocess.TimeoutExpired:
        return {"success": False, "error": "TIMEOUT", "message": f"Python execution timed out after {timeout_sec}s"}
    except Exception as exc:
        return {"success": False, "message": f"Python execution error: {exc}"}
    finally:
        try:
            script_path.unlink(missing_ok=True)
        except Exception:
            pass


def tool_run_shell(args: Dict[str, Any]) -> Dict[str, Any]:
    cmd = str(args.get("command", "") or args.get("cmd", "") or "").strip()
    timeout_sec = max(1.0, min(45.0, float(args.get("timeout_sec", 15.0) or 15.0)))
    if not cmd:
        return {"success": False, "message": "Missing shell 'command'."}

    tier, reason = action_firewall.evaluate_action("shell_exec", cmd, {"command": cmd})
    if tier == RiskTier.TIER_3_FORBIDDEN:
        return {"success": False, "error": reason, "message": reason}
    if tier == RiskTier.TIER_2_CRITICAL and not bool(args.get("approved", False)):
        return {
            "success": False,
            "requires_confirmation": True,
            "risk_tier": int(tier),
            "message": f"Firewall confirmation required before shell command: {reason}",
        }

    try:
        shell_bin = "powershell" if sys.platform == "win32" else "/bin/sh"
        exec_args = (
            [shell_bin, "-NoProfile", "-NonInteractive", "-Command", cmd]
            if sys.platform == "win32"
            else [shell_bin, "-c", cmd]
        )
        t0 = time.perf_counter()
        proc = subprocess.run(
            exec_args,
            cwd=str(settings.WORKSPACE_DIR),
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            creationflags=_NO_WINDOW_FLAGS,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        out = _truncate_text(proc.stdout, 2000)
        err = _truncate_text(proc.stderr, 1500)
        return {
            "success": proc.returncode == 0,
            "returncode": proc.returncode,
            "stdout": out,
            "stderr": err,
            "duration_ms": round(elapsed_ms, 1),
            "message": out or err or f"Shell exited with code {proc.returncode}",
        }
    except subprocess.TimeoutExpired:
        return {"success": False, "error": "TIMEOUT", "message": f"Shell command timed out after {timeout_sec}s"}
    except Exception as exc:
        return {"success": False, "message": f"Shell execution error: {exc}"}


def tool_uia_inspect(args: Dict[str, Any]) -> Dict[str, Any]:
    from automation.win32_input import win32_input
    from automation.win_uia import win_uia

    fg = win32_input.get_foreground_info()
    title = str(fg.get("title", "") or "")
    if title and privacy_redactor.is_window_sensitive(title):
        return {"success": False, "error": "PRIVACY_REDACTED", "message": "Sensitive window protected by privacy shield."}

    max_el = max(5, min(60, int(args.get("max_elements", 30) or 30)))
    hwnd = fg.get("hwnd") or None
    elements = win_uia.get_tree_elements(hwnd=hwnd, max_elements=max_el)
    compact = [
        {
            "name": str(e.get("name", ""))[:45],
            "automation_id": str(e.get("automation_id", ""))[:30],
            "control_type": int(e.get("control_type", 0) or 0),
            "rect": e.get("rect"),
        }
        for e in elements
        if e.get("name") or e.get("automation_id")
    ]
    return {
        "success": True,
        "foreground_exe": fg.get("exe", ""),
        "foreground_title": title[:80],
        "foreground_hwnd": int(fg.get("hwnd", 0) or 0),
        "element_count": len(compact),
        "elements": compact[:25],
        "message": f"Inspected {len(compact)} controls in {fg.get('exe') or 'Desktop'}",
    }


def tool_uia_act(args: Dict[str, Any]) -> Dict[str, Any]:
    from automation.win_uia import win_uia
    from automation.vision_som import vision_som

    action = str(args.get("action", "click") or "click").lower()
    target = str(args.get("target", "") or args.get("target_text", "") or "").strip()
    text = str(args.get("text", "") or "")
    if not target:
        return {"success": False, "message": "Missing target label for uia_act."}
    if action in ("toggle", "expand", "collapse", "select", "set_value"):
        return win_uia.click_or_type(action=action, target=target, text=text)
    if action == "type" and text:
        res = vision_som.click_and_write_live_target(target, text)
    else:
        res = vision_som.click_live_target(target, fallback_on_demand=False)
    if res.get("success"):
        return res
    return win_uia.click_or_type(action=action, target=target, text=text)


def tool_app_launch(args: Dict[str, Any]) -> Dict[str, Any]:
    from automation.app_indexer import app_indexer

    app_name = str(args.get("app_name", "") or args.get("target", "") or "").strip()
    if not app_name:
        return {"success": False, "message": "Missing app_name."}
    return app_indexer.launch_or_focus(
        app_name,
        wait_for_window=bool(args.get("wait_for_window", False)),
        timeout_sec=float(args.get("timeout_sec", 3.0) or 3.0),
    )


def tool_window_manage(args: Dict[str, Any]) -> Dict[str, Any]:
    from automation.os_controls import os_controls

    act = str(args.get("action", "minimize") or "minimize").strip().lower()
    if act == "list":
        wins = os_controls.list_open_windows(limit=int(args.get("limit", 25) or 25))
        summary = ", ".join(f"{w['exe']} ({w['title'][:30]})" for w in wins[:10])
        return {"success": True, "count": len(wins), "windows": wins, "message": f"{len(wins)} open windows: {summary}"}
    if act in ("tile", "side_by_side"):
        return os_controls.tile_windows_side_by_side(str(args.get("left_app", "")), str(args.get("right_app", "")))
    return os_controls.manage_window(act)


def tool_hotkey_or_type(args: Dict[str, Any]) -> Dict[str, Any]:
    from automation.win32_input import win32_input

    mode = str(args.get("mode", "type") or "type").lower()
    if mode == "scroll":
        clicks = int(args.get("clicks", -5) or -5)
        ok = win32_input.smooth_scroll(clicks)
        return {"success": ok, "message": f"Scrolled {clicks} ticks"}
    return win32_input.execute_keyboard(args)


def tool_browser(args: Dict[str, Any]) -> Dict[str, Any]:
    from automation.browser_cdp import browser_cdp

    act = str(args.get("action", "search") or "search").lower()
    if act == "open_url":
        return browser_cdp.open_url(str(args.get("url", "") or args.get("target", "")), browser=str(args.get("browser", "")))
    if act == "switch_tab":
        return browser_cdp.switch_tab(str(args.get("target", "") or args.get("query", "")))
    if act == "dom":
        return browser_cdp.dom_interact(
            action=str(args.get("dom_action", "click")),
            target=str(args.get("target", "")),
            text=str(args.get("text", "")),
            submit=bool(args.get("submit", False)),
            timeout_sec=float(args.get("timeout_sec", 5.0) or 5.0),
        )
    if act == "read":
        return browser_cdp.read_active_page(max_chars=int(args.get("max_chars", 2200) or 2200))
    if act == "tab":
        return browser_cdp.tab_control(str(args.get("tab_action", "new_tab")))
    if act == "youtube":
        return browser_cdp.youtube_action(action=str(args.get("yt_action", "search")), query=str(args.get("query", "")))
    return browser_cdp.search(str(args.get("query", "") or args.get("target", "")), engine=str(args.get("engine", "google")), browser=str(args.get("browser", "")))


def tool_screen_inspect(args: Dict[str, Any]) -> Dict[str, Any]:
    from automation.live_screen_observer import live_screen_observer
    from automation.vision_som import vision_som

    prompt = str(args.get("prompt", "Summarize the active screen") or "Summarize the active screen")
    scene = live_screen_observer.get_or_capture_scene(max_age_sec=1.5)
    legend = live_screen_observer.format_som_csv_legend(scene, max_label_chars=40)
    if args.get("summarize_vlm", False):
        return vision_som.read_and_summarize(prompt)
    return {
        "success": True,
        "foreground_exe": scene.foreground_exe,
        "window_title": scene.window_title,
        "element_count": len(scene.elements),
        "legend_csv": _truncate_text(legend, 1600),
        "message": f"Captured live screen for {scene.foreground_exe or 'Desktop'} ({len(scene.elements)} elements)",
    }


def tool_gui_agent(args: Dict[str, Any]) -> Dict[str, Any]:
    from automation.gui_agent_loop import gui_agent_loop

    goal = str(args.get("goal", "") or "").strip()
    if not goal:
        return {"success": False, "message": "Missing GUI goal."}
    if "blender" in goal.lower() and any(k in goal.lower() for k in ("model", "reactor", "drone", "house", "sword", "arm", "car", "3d", "cube", "mesh")):
        return gui_agent_loop.execute_blender_cad_plan(goal)
    return gui_agent_loop.run_task(goal, max_steps=int(args.get("max_steps", 6) or 6))


def tool_system_telemetry(_args: Dict[str, Any]) -> Dict[str, Any]:
    vm = psutil.virtual_memory()
    cpu = psutil.cpu_percent(interval=None)
    bat = psutil.sensors_battery() if hasattr(psutil, "sensors_battery") else None
    bat_str = f"{int(bat.percent)}% ({'AC' if bat.power_plugged else 'BAT'})" if bat else "AC"
    vram = {}
    try:
        from core.vram_guard import vram_guard
        snap = vram_guard.sample_vram()
        vram = {"used_mb": round(snap.used_mb, 1), "free_mb": round(snap.free_mb, 1), "stage": snap.stage}
    except Exception:
        pass
    msg = f"CPU {cpu:.1f}%, RAM {vm.used // (1024*1024)}/{vm.total // (1024*1024)} MB ({vm.percent:.0f}%), Power {bat_str}"
    return {"success": True, "cpu_pct": cpu, "ram_pct": vm.percent, "vram": vram, "battery": bat_str, "message": msg}


def tool_screen_write(args: Dict[str, Any]) -> Dict[str, Any]:
    from automation.screen_writer import screen_writer

    instruction = str(args.get("instruction", "") or args.get("topic", "") or args.get("prompt", "") or "").strip()
    literal_text = args.get("text")
    target_app = str(args.get("target_app", "") or args.get("app", "") or "").strip()
    target_hwnd = int(args.get("hwnd", 0) or 0) or None
    speed = str(args.get("speed", "fast") or "fast").lower()
    clear_existing = bool(args.get("clear", False))

    if not instruction and literal_text is None:
        return {"success": False, "message": "Missing instruction or text for screen_write."}
    return screen_writer.generate_and_write(
        instruction or str(literal_text or ""),
        target_app=target_app,
        target_hwnd=target_hwnd,
        literal_text=str(literal_text) if literal_text is not None else None,
        speed="human" if speed == "human" else "fast",
        clear_existing=clear_existing,
    )


def tool_mouse_act(args: Dict[str, Any]) -> Dict[str, Any]:
    from automation.win32_input import win32_input
    from automation.vision_som import vision_som

    action = str(args.get("action", "click") or "click").strip().lower()
    target = str(args.get("target", "") or "").strip()

    if action == "scroll":
        clicks = int(args.get("clicks", -5) or -5)
        x = int(args["x"]) if "x" in args and args["x"] is not None else None
        y = int(args["y"]) if "y" in args and args["y"] is not None else None
        ok = win32_input.smooth_scroll(clicks, x=x, y=y)
        return {"success": ok, "message": f"Scrolled {clicks} ticks"}

    if action == "drag":
        x1, y1 = int(args.get("x1", 0)), int(args.get("y1", 0))
        x2, y2 = int(args.get("x2", 0)), int(args.get("y2", 0))
        ok = win32_input.drag_and_drop(x1, y1, x2, y2, duration_ms=int(args.get("duration_ms", 200) or 200))
        return {"success": ok, "message": f"Dragged ({x1},{y1}) -> ({x2},{y2})"}

    if target and ("x" not in args or "y" not in args):
        if action in ("click", "double_click", "right_click"):
            return vision_som.click_live_target(target, fallback_on_demand=True)

    x = int(args.get("x", 0) or 0)
    y = int(args.get("y", 0) or 0)
    if action == "move":
        ok = win32_input.ballistic_move(x, y)
        return {"success": ok, "message": f"Moved cursor to ({x},{y})"}
    button = "right" if "right" in action else "left"
    double = "double" in action
    ok = win32_input.ballistic_move_and_click(x, y, button=button, double=double)
    return {"success": ok, "message": f"Mouse {action} at ({x},{y})"}


def tool_clipboard(args: Dict[str, Any]) -> Dict[str, Any]:
    from automation.win32_input import win32_input

    act = str(args.get("action", "get") or "get").strip().lower()
    if act == "set":
        txt = str(args.get("text", "") or "")
        ok = win32_input.set_clipboard_text(txt)
        return {"success": ok, "message": f"Copied {len(txt)} chars to clipboard" if ok else "Clipboard write failed"}
    if act == "paste":
        txt = args.get("text")
        if txt is not None:
            ok = win32_input.paste_text_preserve_clipboard(str(txt))
            return {"success": ok, "message": f"Pasted {len(str(txt))} chars preserving clipboard"}
        ok = win32_input.send_hotkey(["ctrl", "v"])
        return {"success": ok, "message": "Triggered Ctrl+V paste"}
    clip = win32_input.get_clipboard_text()
    return {
        "success": clip is not None,
        "text": _truncate_text(clip or "", 1800),
        "message": _truncate_text(clip or "(Clipboard empty)", 400),
    }


def tool_office_com(args: Dict[str, Any]) -> Dict[str, Any]:
    from control.com_office_bridge import com_office_bridge

    app = str(args.get("app", "word") or "word").strip().lower()
    raw_path = str(args.get("path", "") or "").strip()
    path = _resolve_user_path(raw_path) if raw_path else Path(settings.WORKSPACE_DIR) / f"ultron_{app}_{int(time.time())}"
    if app == "word":
        if not str(path).lower().endswith(".docx"):
            path = path.with_suffix(".docx")
        tier, reason = action_firewall.evaluate_action("file_write", str(path))
        if tier == RiskTier.TIER_3_FORBIDDEN:
            return {"success": False, "error": "FIREWALL_BLOCKED", "message": reason}
        path.parent.mkdir(parents=True, exist_ok=True)
        title = str(args.get("title", "") or "")
        paras = args.get("paragraphs") or [str(args.get("text", "") or "")]
        ok = com_office_bridge.word_create_document(path, title, [str(p) for p in paras])
        return {"success": ok, "path": str(path), "message": f"Created Word doc '{path.name}'" if ok else "Word COM failed"}

    if app == "excel":
        if not str(path).lower().endswith((".xlsx", ".xls")):
            path = path.with_suffix(".xlsx")
        tier, reason = action_firewall.evaluate_action("file_write", str(path))
        if tier == RiskTier.TIER_3_FORBIDDEN:
            return {"success": False, "error": "FIREWALL_BLOCKED", "message": reason}
        path.parent.mkdir(parents=True, exist_ok=True)
        cells = args.get("cells") or {}
        sheet = str(args.get("sheet", "") or "")
        ok = com_office_bridge.excel_write_cells(path, sheet, dict(cells))
        return {"success": ok, "path": str(path), "message": f"Updated Excel '{path.name}'" if ok else "Excel COM failed"}

    if app in ("ppt", "powerpoint"):
        if not str(path).lower().endswith(".pptx"):
            path = path.with_suffix(".pptx")
        tier, reason = action_firewall.evaluate_action("file_write", str(path))
        if tier == RiskTier.TIER_3_FORBIDDEN:
            return {"success": False, "error": "FIREWALL_BLOCKED", "message": reason}
        path.parent.mkdir(parents=True, exist_ok=True)
        slides = list(args.get("slides") or [])
        ok = com_office_bridge.powerpoint_create_presentation(path, slides)
        return {"success": ok, "path": str(path), "message": f"Created PowerPoint '{path.name}'" if ok else "PowerPoint COM failed"}

    if app == "outlook":
        to_addr = str(args.get("to", "") or "")
        subj = str(args.get("subject", "") or "")
        body = str(args.get("body", "") or "")
        ok = com_office_bridge.outlook_draft_email(to_addr, subj, body)
        return {"success": ok, "message": f"Drafted Outlook email to '{to_addr}'" if ok else "Outlook COM failed"}

    return {"success": False, "message": f"Unsupported office app '{app}'."}


def tool_browser_read(args: Dict[str, Any]) -> Dict[str, Any]:
    from automation.browser_cdp import browser_cdp

    return browser_cdp.read_active_page(max_chars=int(args.get("max_chars", 2200) or 2200))


def tool_file_manage(args: Dict[str, Any]) -> Dict[str, Any]:
    import shutil

    act = str(args.get("action", "exists") or "exists").strip().lower()
    src = _resolve_user_path(str(args.get("path", "") or ""))
    if act == "exists":
        return {"success": True, "exists": src.exists(), "is_dir": src.is_dir(), "path": str(src), "message": f"{src} exists={src.exists()}"}

    if act == "latest_download":
        from automation.smart_waiter import smart_waiter

        return smart_waiter.wait_for_download(
            directory=str(args.get("path", "")).strip() or None,
            timeout_sec=float(args.get("timeout_sec", 0.5) or 0.5),
            since_ts=0.0,
        )

    if act == "delete":
        tier, reason = action_firewall.evaluate_action("file_delete", str(src))
        if tier == RiskTier.TIER_3_FORBIDDEN:
            return {"success": False, "error": "FIREWALL_BLOCKED", "message": reason}
        if tier == RiskTier.TIER_2_CRITICAL and not args.get("confirmed", False):
            return {"success": False, "requires_confirmation": True, "message": f"Delete confirmation required: {reason}"}
        if not src.exists():
            return {"success": False, "message": f"Path not found: {src}"}
        if src.is_dir():
            shutil.rmtree(src)
        else:
            src.unlink()
        return {"success": True, "message": f"Deleted {src}"}

    if act in ("copy", "move"):
        dst_raw = str(args.get("dest", "") or args.get("destination", "") or "").strip()
        if not dst_raw:
            return {"success": False, "message": "Missing destination path."}
        dst = _resolve_user_path(dst_raw)
        tier, reason = action_firewall.evaluate_action("file_write", str(dst))
        if tier == RiskTier.TIER_3_FORBIDDEN:
            return {"success": False, "error": "FIREWALL_BLOCKED", "message": reason}
        if not src.exists():
            return {"success": False, "message": f"Source not found: {src}"}
        dst.parent.mkdir(parents=True, exist_ok=True)
        if act == "copy":
            if src.is_dir():
                shutil.copytree(src, dst, dirs_exist_ok=True)
            else:
                shutil.copy2(src, dst)
            return {"success": True, "path": str(dst), "message": f"Copied '{src.name}' -> '{dst}'"}
        shutil.move(str(src), str(dst))
        return {"success": True, "path": str(dst), "message": f"Moved '{src.name}' -> '{dst}'"}

    return {"success": False, "message": f"Unsupported file_manage action '{act}'."}


def tool_process_manage(args: Dict[str, Any]) -> Dict[str, Any]:
    query = str(args.get("query", "") or args.get("name", "") or "").strip().lower()
    procs: List[Dict[str, Any]] = []
    for p in psutil.process_iter(["pid", "name", "memory_info"]):
        try:
            name = (p.info.get("name") or "").strip()
            if query and query not in name.lower():
                continue
            mem = p.info.get("memory_info")
            rss_mb = round((mem.rss / (1024 * 1024)), 1) if mem else 0.0
            procs.append({"pid": p.info["pid"], "name": name, "ram_mb": rss_mb})
        except Exception:
            continue
    procs.sort(key=lambda item: item["ram_mb"], reverse=True)
    top = procs[:15]
    return {
        "success": True,
        "count": len(procs),
        "processes": top,
        "message": ", ".join(f"{p['name']}({p['ram_mb']}MB)" for p in top[:8]) or "No matching processes",
    }


def tool_verify_screen(args: Dict[str, Any]) -> Dict[str, Any]:
    from automation.win32_input import win32_input
    from automation.win_uia import win_uia

    fg = win32_input.get_foreground_info()
    expected_app = str(args.get("expected_app", "") or "").strip().lower()
    expected_text = str(args.get("contains", "") or args.get("expected_text", "") or "").strip().lower()
    elems = win_uia.get_tree_elements(hwnd=int(fg.get("hwnd", 0) or 0), max_elements=35)
    labels = [str(e.get("name", "") or "") for e in elems if str(e.get("name", "") or "").strip()]

    app_ok = True
    if expected_app:
        fg_blob = f"{fg.get('exe', '')} {fg.get('title', '')}".lower()
        app_ok = expected_app in fg_blob

    text_ok = True
    if expected_text:
        joined = " ".join(labels).lower() + f" {(fg.get('title') or '').lower()}"
        text_ok = expected_text in joined

    return {
        "success": app_ok and text_ok,
        "foreground_exe": fg.get("exe", ""),
        "foreground_title": fg.get("title", ""),
        "sample_labels": labels[:10],
        "message": f"FG={fg.get('exe')} | app_ok={app_ok} text_ok={text_ok} | labels={len(labels)}",
    }


def tool_delegate_to_opencode(args: Dict[str, Any]) -> Dict[str, Any]:
    """Tier-3 delegation to local OpenCode CLI session; strictly gated behind explicit user permission."""
    from agent.opencode_bridge import opencode_bridge
    from core.state_store import state_store

    prompt = str(args.get("prompt", "") or args.get("goal", "") or "").strip()
    if not prompt:
        return {"success": False, "message": "Missing 'prompt' for delegate_to_opencode."}

    target_cwd = str(args.get("cwd", "") or settings.WORKSPACE_DIR).strip()
    tier, reason = action_firewall.evaluate_action("delegate_to_opencode", target_cwd, {"prompt": prompt[:180]})
    if tier == RiskTier.TIER_3_FORBIDDEN:
        return {"success": False, "error": reason, "message": reason}

    approved = bool(args.get("approved", False)) or opencode_bridge.consume_permission(prompt)
    if not approved:
        files_req = list(args.get("files") or [])
        state_store.update_brain(
            pending_opencode_request={
                "prompt": prompt,
                "cwd": target_cwd,
                "files": files_req,
                "session_id": args.get("session_id"),
                "created_at": time.time(),
            }
        )
        return {
            "success": False,
            "requires_confirmation": True,
            "risk_tier": int(RiskTier.TIER_2_CRITICAL),
            "tool": "delegate_to_opencode",
            "pending_opencode_prompt": prompt,
            "message": (
                f"Ishu, permission is required before I use OpenCode for '{prompt[:100]}'. "
                "Say 'yes' or 'allow OpenCode' to proceed, or 'no' to cancel."
            ),
        }

    files = list(args.get("files") or [])
    res = opencode_bridge.run_task(
        prompt,
        cwd=target_cwd,
        files=files,
        session_id=args.get("session_id"),
        fork=bool(args.get("fork", False)),
        timeout_sec=float(args.get("timeout_sec", 120.0) or 120.0),
        require_permission=True,
        approved=True,
    )
    return {
        "success": res.success,
        "session_id": res.session_id,
        "touched_files": res.touched_files,
        "ast_verified": res.ast_verified,
        "rolled_back": res.rolled_back,
        "error": res.error,
        "message": res.text_output or (f"OpenCode completed ({len(res.touched_files)} files)." if res.success else res.error),
    }


def tool_numbers_overlay(args: Dict[str, Any]) -> Dict[str, Any]:
    from automation.vision_som import vision_som

    action = str(args.get("action", "show")).strip().lower()
    if action == "show":
        return vision_som.show_numbers(monitor_index=int(args.get("monitor_index", 1)))
    if action == "hide":
        return vision_som.hide_numbers()
    if action == "click":
        return vision_som.click_numbered_control(
            int(args.get("num", args.get("id", 0))),
            button=str(args.get("button", "left")),
            double=bool(args.get("double", False)),
        )
    return {"success": False, "message": f"Unknown numbers_overlay action '{action}'."}


def tool_user_workflow(args: Dict[str, Any]) -> Dict[str, Any]:
    from brain.user_workflows import user_workflow_engine

    action = str(args.get("action", "list")).strip().lower()
    name = str(args.get("name", ""))
    if action == "save":
        return user_workflow_engine.save_workflow(name, str(args.get("steps", "")))
    if action == "run":
        return user_workflow_engine.run_workflow(name, args.get("input"))
    if action == "delete":
        return user_workflow_engine.delete_workflow(name)
    return user_workflow_engine.list_workflows()


def tool_wait(args: Dict[str, Any]) -> Dict[str, Any]:
    from automation.smart_waiter import smart_waiter

    kind = str(args.get("kind", "settle") or "settle").strip().lower()
    timeout_s = float(args.get("timeout_sec", 5.0) or 5.0)
    if kind == "window":
        return smart_waiter.wait_for_window(str(args.get("target", "")), timeout_sec=timeout_s, focus=bool(args.get("focus", True)))
    if kind == "download":
        return smart_waiter.wait_for_download(directory=args.get("path"), timeout_sec=timeout_s)
    if kind == "text":
        return smart_waiter.wait_until_text(str(args.get("target", "")), timeout_sec=timeout_s)
    return smart_waiter.wait_for_screen_settle(timeout_ms=int(args.get("timeout_ms", 900) or 900))


def tool_screenshot_clipboard(args: Dict[str, Any]) -> Dict[str, Any]:
    from automation.vision_som import vision_som

    action = str(args.get("action", "copy") or "copy").strip().lower()
    if action == "highlight":
        return vision_som.highlight_target(str(args.get("target", "")), ttl_ms=int(args.get("ttl_ms", 5000) or 5000))
    region = args.get("region")
    reg_tuple = tuple(int(v) for v in region) if isinstance(region, (list, tuple)) and len(region) == 4 else None
    return vision_som.copy_screenshot_to_clipboard(region=reg_tuple)  # type: ignore[arg-type]


def tool_zoom_screenshot(args: Dict[str, Any]) -> Dict[str, Any]:
    """Captures a non-mutating pixel-accurate zoom crop from the active screenshot with inverse coordinate mapping."""
    from automation.vision_som import vision_som

    return vision_som.zoom_screenshot(
        x=int(args.get("x", 0) or 0),
        y=int(args.get("y", 0) or 0),
        width=int(args.get("width", 400) or 400),
        height=int(args.get("height", 300) or 300),
        output_width=int(args.get("output_width", 1024) or 1024),
        state_id=args.get("state_id"),
    )


TOOL_REGISTRY: Dict[str, Callable[[Dict[str, Any]], Dict[str, Any]]] = {
    "list_dir": tool_list_dir,
    "read_file": tool_read_file,
    "write_file": tool_write_file,
    "search_files": tool_search_files,
    "mkdir": tool_mkdir,
    "file_manage": tool_file_manage,
    "run_python": tool_run_python,
    "run_shell": tool_run_shell,
    "process_manage": tool_process_manage,
    "uia_inspect": tool_uia_inspect,
    "uia_act": tool_uia_act,
    "mouse_act": tool_mouse_act,
    "clipboard": tool_clipboard,
    "app_launch": tool_app_launch,
    "window_manage": tool_window_manage,
    "hotkey_or_type": tool_hotkey_or_type,
    "screen_write": tool_screen_write,
    "office_com": tool_office_com,
    "browser": tool_browser,
    "browser_read": tool_browser_read,
    "screen_inspect": tool_screen_inspect,
    "verify_screen": tool_verify_screen,
    "gui_agent": tool_gui_agent,
    "system_telemetry": tool_system_telemetry,
    "delegate_to_opencode": tool_delegate_to_opencode,
    "numbers_overlay": tool_numbers_overlay,
    "user_workflow": tool_user_workflow,
    "wait": tool_wait,
    "screenshot_clipboard": tool_screenshot_clipboard,
    "zoom_screenshot": tool_zoom_screenshot,
}


def execute_os_tool(tool_name: str, args: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Dispatches a named OS tool safely through schema argument repair, idempotency, and the unified registry."""
    from automation.visual_preflight import action_idempotency
    from security.argument_repair import repair_tool_arguments

    norm = (tool_name or "").strip().lower()
    fn = TOOL_REGISTRY.get(norm)
    if fn is None:
        return {"success": False, "error": "UNKNOWN_TOOL", "message": f"Unknown OS tool '{tool_name}'."}

    clean_args, repaired_paths, repair_err = repair_tool_arguments(norm, args)
    if repair_err is not None:
        return {"success": False, "error": repair_err, "message": f"Malformed arguments for tool '{norm}'."}
    if repaired_paths:
        logger.debug("ArgumentRepair normalized %s fields: %s", norm, repaired_paths)

    idem_key = str(clean_args.get("idempotency_key") or "").strip()
    if idem_key:
        outcome, cached = action_idempotency.acquire(idem_key, norm, clean_args)
        if outcome == "conflict":
            return dict(cached or {"success": False, "error": "IDEMPOTENCY_CONFLICT"})
        if outcome == "replay" and cached is not None:
            return dict(cached)
        if outcome == "in_flight":
            return {"success": False, "error": "ACTION_IN_FLIGHT", "message": f"Action '{idem_key}' already in flight."}

    try:
        res = fn(clean_args)
        if idem_key:
            action_idempotency.complete(idem_key, res)
        return res
    except Exception as exc:
        if idem_key:
            action_idempotency.abort(idem_key)
        logger.warning("OS tool '%s' raised exception: %s", norm, exc)
        return {"success": False, "error": type(exc).__name__, "message": str(exc)}
