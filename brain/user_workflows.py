"""
Project Ultron SKY-FORGE v36.0 - Parameterized Local User Workflows Engine
Inspired by OpenSky's `workflows.js`:
- Declarative 1-8 step user automation macros persisted atomically via `os.replace`
- Voice/text commands:
    * `save workflow <name>: <step1>; <step2>; ...`
    * `run workflow <name>` / `run workflow <name> with <value or json>`
    * `list workflows` / `delete workflow <name>`
- Strict template binding: `{{var}}` inputs fill designated text/target slots ONLY (cannot alter actions)
- Per-step foreground HWND lock, 4s `wait for <control>` UIA/OCR polling, and `borrow_pointer_and_click`
"""

from __future__ import annotations

import json
import logging
import os
import re
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from config.settings import settings

logger = logging.getLogger("Ultron.UserWorkflows")

MAX_WORKFLOW_STEPS = 8

_ALIAS_KEYS: Dict[str, str] = {
    "control": "ctrl",
    "ctl": "ctrl",
    "cmd": "ctrl",
    "command": "ctrl",
    "win": "win",
    "windows": "win",
    "super": "win",
    "return": "enter",
    "esc": "escape",
    "del": "delete",
    "bs": "backspace",
    "spacebar": "space",
    "arrowup": "up",
    "arrow_up": "up",
    "arrowdown": "down",
    "arrow_down": "down",
    "arrowleft": "left",
    "arrow_left": "left",
    "arrowright": "right",
    "arrow_right": "right",
    "pgup": "pageup",
    "pgdn": "pagedown",
    "equal": "=",
    "equals": "=",
    "minus": "-",
}


def normalize_shortcut_chord(raw: str) -> str:
    parts = [p.strip().lower() for p in re.sub(r"\s+", " ", str(raw or "").strip()).split("+")]
    return "+".join(_ALIAS_KEYS.get(p, p) for p in parts if p)


def _split_workflow_steps(body: str) -> List[str]:
    if "\n" in body and ";" not in body:
        lines = [ln.strip() for ln in body.splitlines()]
    else:
        lines = [seg.strip() for seg in re.split(r"[;\n]+", body)]
    return [ln for ln in lines if ln]


class UserWorkflowEngine:
    """Stores, compiles, binds, and safely executes deterministic multi-step user workflows."""

    _RE_SAVE = re.compile(r"^(?:save|create)\s+workflow\s+([a-z0-9 _-]{2,48}?)\s*:\s*([\s\S]+)$", re.IGNORECASE)
    _RE_LIST = re.compile(r"^list\s+workflows?$", re.IGNORECASE)
    _RE_DELETE = re.compile(r"^(?:delete|remove)\s+workflow\s+([a-z0-9 _-]{2,48})$", re.IGNORECASE)
    _RE_RUN = re.compile(r"^run\s+workflow\s+([a-z0-9 _-]{2,48}?)(?:\s+(?:with|using)\s+([\s\S]+))?$", re.IGNORECASE)
    _RE_VAR_ONLY = re.compile(r"^\{\{([a-z][a-z0-9_]{0,31})\}\}$", re.IGNORECASE)

    def __init__(self, storage_path: Optional[Path] = None) -> None:
        self._storage_path = storage_path or (Path(settings.DATA_ROOT) / "user_workflows.json")

    def _load_all(self) -> Dict[str, Dict[str, Any]]:
        if not self._storage_path.exists():
            return {}
        try:
            data = json.loads(self._storage_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _save_all(self, data: Dict[str, Dict[str, Any]]) -> None:
        self._storage_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=str(self._storage_path.parent), prefix=".wf_", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(data, fh, indent=2)
            os.replace(tmp_name, self._storage_path)
        finally:
            try:
                if os.path.exists(tmp_name):
                    os.remove(tmp_name)
            except Exception:
                pass

    @classmethod
    def compile_steps(cls, lines: List[str]) -> Tuple[List[Dict[str, Any]], List[str]]:
        """Parses and validates workflow DSL lines into concrete AST steps and required parameter names."""
        if not lines or len(lines) > MAX_WORKFLOW_STEPS:
            raise ValueError(f"Expected 1-{MAX_WORKFLOW_STEPS} workflow steps.")
        fields: List[str] = []
        steps: List[Dict[str, Any]] = []

        for raw in lines:
            cmd = raw.strip()
            if not cmd or len(cmd) > 600:
                raise ValueError("Invalid workflow step length.")

            if re.fullmatch(r"wait", cmd, re.IGNORECASE):
                steps.append({"action": "wait"})
                continue

            m_target = re.match(r"^(click|wait for|expect)\s+(.+)$", cmd, re.IGNORECASE)
            if m_target:
                act = m_target.group(1).lower()
                val = m_target.group(2).strip()
                step: Dict[str, Any] = {"action": act, "text": val}
                m_var = cls._RE_VAR_ONLY.match(val)
                if m_var:
                    fname = m_var.group(1)
                    if fname not in fields:
                        fields.append(fname)
                    step["field"] = fname
                elif "{" in val or "}" in val:
                    raise ValueError("Use full placeholder {{field}} for variable targets.")
                steps.append(step)
                continue

            m_type = re.match(r"^type\s+([\s\S]+)$", cmd, re.IGNORECASE)
            if m_type:
                val = m_type.group(1).strip()
                step = {"action": "type", "text": val}
                m_var = cls._RE_VAR_ONLY.match(val)
                if m_var:
                    fname = m_var.group(1)
                    if fname not in fields:
                        fields.append(fname)
                    step["field"] = fname
                elif "{" in val or "}" in val:
                    raise ValueError("Use a clean placeholder like type {{query}}.")
                steps.append(step)
                continue

            m_open = re.match(r"^open\s+(.+)$", cmd, re.IGNORECASE)
            if m_open:
                steps.append({"action": "open", "text": m_open.group(1).strip().lower()})
                continue

            m_press = re.match(r"^press\s+(.+)$", cmd, re.IGNORECASE)
            if m_press:
                chord = normalize_shortcut_chord(m_press.group(1))
                if not re.fullmatch(r"(?:(?:ctrl|alt|shift|win)\+){0,3}[a-z0-9,=.\[\]/-]+", chord):
                    raise ValueError(f"Unsupported key chord: {chord}")
                steps.append({"action": "press", "text": chord})
                continue

            m_scroll = re.match(r"^scroll\s+(up|down)(?:\s+(\d{1,4}))?$", cmd, re.IGNORECASE)
            if m_scroll:
                direction = m_scroll.group(1).lower()
                mag = int(m_scroll.group(2) or 5)
                steps.append({"action": "scroll", "clicks": mag if direction == "up" else -mag})
                continue

            raise ValueError(f"Unrecognized workflow step: '{cmd}'")

        return steps, fields

    @staticmethod
    def bind_inputs(steps: List[Dict[str, Any]], fields: List[str], raw_arg: Optional[str]) -> List[Dict[str, Any]]:
        """Binds runtime values strictly into declared `field` slots without mutating control flow."""
        if not fields:
            if raw_arg and raw_arg.strip():
                raise ValueError("This workflow does not accept input arguments.")
            return [dict(s) for s in steps]

        arg = (raw_arg or "").strip()
        if not arg:
            raise ValueError(f"Missing workflow input(s): {', '.join(fields)}")

        if arg.startswith("{"):
            try:
                parsed = json.loads(arg)
            except Exception as exc:
                raise ValueError(f"Invalid workflow JSON inputs: {exc}") from exc
            if not isinstance(parsed, dict):
                raise ValueError("Workflow inputs JSON must be an object.")
            inputs = {k: str(v) for k, v in parsed.items()}
        elif len(fields) == 1:
            inputs = {fields[0]: arg}
        else:
            raise ValueError(f"Expected JSON object with fields: {', '.join(fields)}")

        for fname in fields:
            val = inputs.get(fname, "").strip()
            if not val or len(val) > 1200:
                raise ValueError(f"Expected valid non-empty value for '{fname}'.")

        bound: List[Dict[str, Any]] = []
        for s in steps:
            copy_s = {k: v for k, v in s.items() if k != "field"}
            if "field" in s:
                copy_s["text"] = inputs[s["field"]]
            bound.append(copy_s)
        return bound

    def save_workflow(self, name: str, body: str) -> Dict[str, Any]:
        key = " ".join(str(name or "").strip().lower().split())
        if not key:
            return {"success": False, "message": "Workflow name is required."}
        lines = _split_workflow_steps(body)
        steps, fields = self.compile_steps(lines)
        all_wf = self._load_all()
        all_wf[key] = {
            "name": key,
            "steps": steps,
            "fields": fields,
            "updated_at": time.time(),
        }
        self._save_all(all_wf)
        return {
            "success": True,
            "name": key,
            "step_count": len(steps),
            "fields": fields,
            "message": f"Saved workflow '{key}' ({len(steps)} steps).",
        }

    def list_workflows(self) -> Dict[str, Any]:
        all_wf = self._load_all()
        names = sorted(all_wf.keys())
        if not names:
            return {"success": True, "workflows": [], "message": "No saved user workflows yet, Ishu."}
        summary = ", ".join(
            f"{n} ({len(all_wf[n].get('steps', []))} steps)" for n in names
        )
        return {"success": True, "workflows": names, "message": f"Saved workflows: {summary}."}

    def delete_workflow(self, name: str) -> Dict[str, Any]:
        key = " ".join(str(name or "").strip().lower().split())
        all_wf = self._load_all()
        if key not in all_wf:
            return {"success": False, "message": f"Workflow '{key}' was not found."}
        del all_wf[key]
        self._save_all(all_wf)
        return {"success": True, "message": f"Deleted workflow '{key}'."}

    def run_workflow(
        self,
        name: str,
        raw_arg: Optional[str] = None,
        *,
        takeover_check: Optional[Callable[[], bool]] = None,
    ) -> Dict[str, Any]:
        """Executes saved workflow with per-step window consistency & physical takeover checks."""
        from automation.app_indexer import app_indexer
        from automation.input_stability_guard import input_stability_guard
        from automation.vision_som import vision_som
        from automation.win32_input import win32_input

        key = " ".join(str(name or "").strip().lower().split())
        all_wf = self._load_all()
        wf = all_wf.get(key)
        if not wf:
            return {"success": False, "message": f"Workflow '{key}' not found."}

        steps = self.bind_inputs(wf.get("steps", []), wf.get("fields", []), raw_arg)
        expected_hwnd: Optional[int] = None

        def _guard_takeover() -> Optional[str]:
            if takeover_check is not None and takeover_check():
                return "Paused: workflow aborted by operator."
            if win32_input.check_user_mouse_override() or input_stability_guard.is_mouse_button_pressed():
                return "Paused: you took mouse control."
            return None

        for step in steps:
            err = _guard_takeover()
            if err:
                return {"success": False, "message": err}

            act = step["action"]
            if act == "wait":
                for _ in range(8):
                    time.sleep(0.05)
                    err = _guard_takeover()
                    if err:
                        return {"success": False, "message": err}
                continue

            if act == "open":
                res = app_indexer.launch_or_focus(str(step.get("text", "")))
                if not res.get("success"):
                    return {"success": False, "message": str(res.get("message") or f"Could not open {step.get('text')}")}
                time.sleep(0.25)
                expected_hwnd = int((win32_input.get_foreground_info() or {}).get("hwnd") or 0) or None
                continue

            if act in ("wait for", "expect"):
                target_lbl = str(step.get("text", ""))
                timeout_s = 4.0 if act == "wait for" else 0.1
                deadline = time.monotonic() + timeout_s
                matched_mark = None
                while True:
                    err = _guard_takeover()
                    if err:
                        return {"success": False, "message": err}
                    fg_hwnd = int((win32_input.get_foreground_info() or {}).get("hwnd") or 0)
                    if expected_hwnd and fg_hwnd and fg_hwnd != expected_hwnd:
                        return {"success": False, "message": "Paused: the active window changed during workflow."}
                    marks = vision_som.ground_screen(emit_overlay=False)
                    lbl_map = {m.label.strip().lower(): m for m in marks if m.label.strip()}
                    hit = vision_som._match_label_in_index(target_lbl, {k: m.center for k, m in lbl_map.items()}, min_score=78.0)
                    if hit is not None:
                        matched_mark = hit
                        expected_hwnd = expected_hwnd or fg_hwnd or None
                        break
                    if time.monotonic() >= deadline:
                        return {"success": False, "message": f"Expected control '{target_lbl}' not visible in active window."}
                    time.sleep(0.15)
                _ = matched_mark
                continue

            if act == "click":
                target_lbl = str(step.get("text", ""))
                if expected_hwnd:
                    fg_now = input_stability_guard.await_settled_foreground(expected_hwnd=expected_hwnd, timeout_ms=140)
                    if fg_now and fg_now != expected_hwnd:
                        return {"success": False, "message": "Paused: foreground window changed before workflow click."}
                marks = vision_som.ground_screen(emit_overlay=False)
                lbl_map = {m.label.strip().lower(): m.center for m in marks if m.label.strip()}
                hit = vision_som._match_label_in_index(target_lbl, lbl_map, min_score=78.0)
                if hit is None:
                    return {"success": False, "message": f"Control '{target_lbl}' not found to click."}
                _lbl, (cx, cy) = hit
                if not win32_input.borrow_pointer_and_click(cx, cy, expected_hwnd=expected_hwnd):
                    return {"success": False, "message": f"Workflow click paused on '{target_lbl}'."}
                continue

            if act == "type":
                anchor = input_stability_guard.capture_focus_anchor()
                ok_focus, focus_msg = input_stability_guard.verify_focus_anchor_intact(anchor)
                if not ok_focus:
                    return {"success": False, "message": focus_msg}
                if not win32_input.write_multiline_text(str(step.get("text", "")), speed="fast"):
                    return {"success": False, "message": "Workflow typing failed cleanly."}
                continue

            if act == "press":
                keys = [k.strip() for k in str(step.get("text", "")).split("+") if k.strip()]
                if expected_hwnd:
                    fg_now = input_stability_guard.await_settled_foreground(expected_hwnd=expected_hwnd, timeout_ms=140)
                    if fg_now and fg_now != expected_hwnd:
                        return {"success": False, "message": "Paused: foreground window changed before shortcut."}
                win32_input.send_hotkey(keys)
                continue

            if act == "scroll":
                win32_input.scroll(int(step.get("clicks", -5)))
                continue

        return {"success": True, "message": f"Workflow '{key}' completed cleanly, Ishu."}

    def try_handle_command(self, text: str) -> Optional[Dict[str, Any]]:
        """Intercepts `save workflow`, `list workflows`, `delete workflow`, `run workflow` cleanly."""
        raw = (text or "").strip()
        if not raw:
            return None

        if self._RE_LIST.match(raw):
            return self.list_workflows()

        m_save = self._RE_SAVE.match(raw)
        if m_save:
            try:
                return self.save_workflow(m_save.group(1), m_save.group(2))
            except Exception as exc:
                return {"success": False, "message": str(exc)}

        m_del = self._RE_DELETE.match(raw)
        if m_del:
            return self.delete_workflow(m_del.group(1))

        m_run = self._RE_RUN.match(raw)
        if m_run:
            try:
                return self.run_workflow(m_run.group(1), m_run.group(2))
            except Exception as exc:
                return {"success": False, "message": str(exc)}

        return None


user_workflow_engine = UserWorkflowEngine()
