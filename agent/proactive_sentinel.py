"""
Project Ultron HYPERION-CORE v21.0 - Proactive Co-Pilot Sentinel (Zero-API Local Classifier)
Combines WinEvent signals + LiveScreenObserver dirty OCR + Clipboard events locally in <1.5ms
(0 Cloud API calls) to detect 4 high-value user assistance opportunities:
  1. Terminal / Compiler / Pytest Crash (File, Line, Exception, Symbol)
  2. Long Background Job Completion (Blender render, pip/cargo/npm build, downloads)
  3. Repetitive UI Friction Loop (>=3 failed clicks on unresponsive/error dialogs)
  4. Clipboard Code / Stack Trace / Broken Path Intelligence (PrivacyRedactor filtered)
Stages a ready-to-fire repair DAG in `StateStore.brain.staged_proactive_action` while respecting
`FullscreenGameGuard` and exponential 120s cooldowns.
"""

from __future__ import annotations

import logging
import re
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, Optional, Tuple

from core.event_bus import EventPriority, event_bus
from core.hardware_governor import hardware_governor
from core.state_store import state_store
from security.privacy_redactor import privacy_redactor

logger = logging.getLogger("Ultron.ProactiveSentinel")

_PYTHON_TB_LINE_RE = re.compile(r'File\s+"([^"]+)"\s*,\s*line\s*(\d+)', re.I)
_EXCEPTION_RE = re.compile(
    r"\b(SyntaxError|TypeError|ValueError|KeyError|AttributeError|IndexError|"
    r"NameError|ImportError|ModuleNotFoundError|FileNotFoundError|OSError|PermissionError|"
    r"TimeoutError|ConnectionError|ReferenceError|AssertionError|RuntimeError|ZeroDivisionError|FAILED)\b(?::\s*([^\n]{0,120}))?"
)
_COMPLETION_RE = re.compile(
    r"\b(?:successfully installed|finished\s+in\s+\d|render\s+complete|frame\s+\d+\s+saved|"
    r"built\s+in\s+\d|compiled\s+successfully|download\s+complete|100%\s+completed)\b",
    re.I,
)
_TERM_HINTS = ("terminal", "powershell", "cmd", "code.exe", "pycharm", "windowsterminal", "wt.exe")
_JOB_HINTS = ("blender", "windowsterminal", "powershell", "cmd", "chrome", "msedge")


class FullscreenGameGuard:
    """Suppresses all proactive suggestions when an RTX 3050 fullscreen DXGI/Vulkan game runs."""

    @staticmethod
    def is_suppressed() -> bool:
        try:
            return bool(hardware_governor.is_fullscreen_game_active())
        except Exception:
            return False


class ProactiveSentinel:
    """Zero-API local anomaly & opportunity classifier with cooldown and staged DAGs."""

    def __init__(self, base_cooldown_sec: float = 120.0) -> None:
        self.base_cooldown_sec = float(base_cooldown_sec)
        self._cooldown_multiplier: int = 1
        self._last_trigger_ts: float = 0.0
        self._lock = threading.Lock()
        self._click_history: Deque[Tuple[float, str, int]] = deque(maxlen=12)
        self._last_sig: str = ""
        self._running = False

    def start(self) -> None:
        with self._lock:
            if self._running:
                return
            self._running = True
        event_bus.subscribe("os/win_event", self._on_win_event)

    def stop(self) -> None:
        with self._lock:
            self._running = False

    def _on_win_event(self, event: Any) -> None:
        payload = event.payload if hasattr(event, "payload") else event
        if not isinstance(payload, dict):
            return
        if payload.get("event") in ("foreground", "alert"):
            try:
                scene = state_store.get_live_scene()
                if scene is not None:
                    self.inspect_screen_text(
                        getattr(scene, "visible_text_summary", "") or "",
                        exe=str(getattr(scene, "foreground_exe", "") or ""),
                        title=str(getattr(scene, "window_title", "") or ""),
                        is_foreground=True,
                    )
            except Exception:
                pass

    def _in_cooldown(self, sig: str) -> bool:
        now = time.monotonic()
        with self._lock:
            eff_cd = self.base_cooldown_sec * self._cooldown_multiplier
            if sig == self._last_sig and (now - self._last_trigger_ts) < eff_cd:
                return True
            if (now - self._last_trigger_ts) < min(20.0, self.base_cooldown_sec):
                return True
        return False

    def _stage_opportunity(
        self,
        *,
        pattern: str,
        sig: str,
        prompt: str,
        dag_plan: Dict[str, Any],
        metadata: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        if FullscreenGameGuard.is_suppressed() or self._in_cooldown(sig):
            return None

        now = time.monotonic()
        with self._lock:
            if sig == self._last_sig:
                self._cooldown_multiplier = min(4, self._cooldown_multiplier * 2)
            else:
                self._cooldown_multiplier = 1
            self._last_sig = sig
            self._last_trigger_ts = now

        staged = {
            "pattern": pattern,
            "prompt": prompt,
            "summary": prompt,
            "action_prompt": str(dag_plan.get("goal") or prompt),
            "dag_plan": dag_plan,
            "metadata": metadata,
            "staged_at": time.time(),
        }
        state_store.update_brain(staged_proactive_action=staged)
        event_bus.publish(
            "sentinel/proactive_staged",
            {"pattern": pattern, "prompt": prompt, "summary": prompt, "metadata": metadata},
            priority=EventPriority.HIGH,
            source="proactive_sentinel",
        )
        return staged

    def inspect_screen_text(
        self,
        text: str,
        *,
        exe: str = "",
        title: str = "",
        is_foreground: bool = True,
    ) -> Optional[Dict[str, Any]]:
        """Classifies dirty OCR / terminal text in <1.5ms with 0 cloud API calls."""
        if not text or FullscreenGameGuard.is_suppressed():
            return None
        if privacy_redactor.is_window_sensitive(title):
            return None

        redacted, _ = privacy_redactor.redact_sensitive_text(text)
        blob_id = f"{exe} {title}".lower()

        # Pattern 1: Terminal / Compiler / Pytest Crash
        if any(h in blob_id for h in _TERM_HINTS) or _PYTHON_TB_LINE_RE.search(redacted):
            exc_m = _EXCEPTION_RE.search(redacted)
            tb_matches = _PYTHON_TB_LINE_RE.findall(redacted)
            if exc_m and (tb_matches or exc_m.group(1) != "FAILED"):
                exc_type = exc_m.group(1)
                file_path, line_no = tb_matches[-1] if tb_matches else ("", "")
                line_int = int(line_no) if line_no.isdigit() else 0
                short_name = Path(file_path).name if file_path else (title[:24] or "terminal")
                loc_hint = f" on line {line_int}" if line_int else f" in {short_name}"
                prompt = f"Ishu, caught {exc_type}{loc_hint}. Patch it?"
                dag = {
                    "goal": f"Inspect and fix {exc_type} at {file_path}:{line_int} ({exc_m.group(2) or ''})",
                    "tool": "read_file" if file_path else "screen_inspect",
                    "args": {"path": file_path} if file_path else {},
                    "react_fallback": True,
                }
                return self._stage_opportunity(
                    pattern="terminal_crash",
                    sig=f"crash:{exc_type}:{short_name}:{line_int}",
                    prompt=prompt,
                    dag_plan=dag,
                    metadata={"file_path": file_path, "line_no": line_int, "exception": exc_type},
                )

        # Pattern 2: Background Long-Job Completion
        if (not is_foreground) and any(h in blob_id for h in _JOB_HINTS) and _COMPLETION_RE.search(redacted):
            comp_m = _COMPLETION_RE.search(redacted)
            matched = comp_m.group(0) if comp_m else "job complete"
            app_disp = (exe or title or "job")[:24]
            prompt = f"Ishu, {app_disp} finished. Bring to front?"
            dag = {"tool": "app_launch", "args": {"target": exe or title}, "react_fallback": False}
            return self._stage_opportunity(
                pattern="job_completion",
                sig=f"job:{app_disp}:{matched.lower()[:24]}",
                prompt=prompt,
                dag_plan=dag,
                metadata={"app": app_disp, "signal": matched},
            )
        return None

    def record_ui_click_attempt(self, target_label: str, hwnd: int = 0, *, success: bool = True) -> Optional[Dict[str, Any]]:
        """Pattern 3: Detects >=3 rapid failed clicks on an unresponsive/error control."""
        if success:
            self._click_history.clear()
            return None
        now = time.monotonic()
        self._click_history.append((now, (target_label or "").strip().lower(), int(hwnd or 0)))
        recent = [x for x in self._click_history if (now - x[0]) <= 12.0 and x[1] == (target_label or "").strip().lower()]
        if len(recent) >= 3:
            prompt = f"Ishu, '{target_label[:18]}' seems stuck. Retry via UIA?"
            dag = {
                "goal": f"Resolve unresponsive control '{target_label}' in hwnd={hwnd}",
                "tool": "uia_inspect",
                "args": {},
                "react_fallback": True,
            }
            return self._stage_opportunity(
                pattern="repetitive_friction",
                sig=f"friction:{target_label[:24]}:{hwnd}",
                prompt=prompt,
                dag_plan=dag,
                metadata={"target": target_label, "hwnd": hwnd, "failures": len(recent)},
            )
        return None

    def inspect_terminal_telemetry(self, hook: Optional[Any] = None) -> Optional[Dict[str, Any]]:
        """
        SERAPHIM-APEX v30.0: Reads zero-OCR traceback + `[N-12 : N+12]` disk source slice
        from `TerminalTelemetryHook` and stages an AST-ready surgical patch DAG.
        """
        if FullscreenGameGuard.is_suppressed():
            return None
        try:
            if hook is None:
                from automation.terminal_telemetry_hook import terminal_telemetry_hook

                hook = terminal_telemetry_hook
            ctx = hook.extract_latest_error_context()
            if not ctx:
                return None
            exc_type = str(ctx.get("exception") or "Error")
            fpath = str(ctx.get("file_path") or "")
            lnum = int(ctx.get("line_no") or 0)
            short_name = Path(fpath).name if fpath else "script"
            src_block = ctx.get("source_window") or {}
            code_slice = str(src_block.get("source_window") or "")
            prompt = f"Ishu, caught {exc_type} at {short_name}:{lnum}. Patch it?"
            dag = {
                "goal": (
                    f"Patch {exc_type} ({ctx.get('message', '')}) in {fpath}:{lnum}.\n"
                    + (f"Source context:\n{code_slice}" if code_slice else "")
                ),
                "tool": "write_file" if fpath else "read_file",
                "args": {"path": fpath} if fpath else {},
                "source_window": src_block,
                "react_fallback": True,
            }
            return self._stage_opportunity(
                pattern="terminal_telemetry_patch",
                sig=f"term:{exc_type}:{short_name}:{lnum}",
                prompt=prompt,
                dag_plan=dag,
                metadata={
                    "file_path": fpath,
                    "line_no": lnum,
                    "exception": exc_type,
                    "has_source_window": bool(code_slice),
                },
            )
        except Exception as exc:
            logger.debug("inspect_terminal_telemetry skipped: %s", exc)
            return None

    def inspect_clipboard_event(self, clip_text: str, *, active_title: str = "") -> Optional[Dict[str, Any]]:
        """Pattern 4: Detects copied stack traces, JSON blobs, or local file paths safely."""
        if not clip_text or FullscreenGameGuard.is_suppressed() or privacy_redactor.is_window_sensitive(active_title):
            return None
        redacted, had_redaction = privacy_redactor.redact_sensitive_text(clip_text)
        if had_redaction and not _PYTHON_TB_LINE_RE.search(redacted):
            return None

        if _PYTHON_TB_LINE_RE.search(redacted) and _EXCEPTION_RE.search(redacted):
            exc_m = _EXCEPTION_RE.search(redacted)
            tb_m = _PYTHON_TB_LINE_RE.search(redacted)
            exc_type = exc_m.group(1) if exc_m else "Error"
            line_no = int(tb_m.group(2)) if tb_m else 0
            return self._stage_opportunity(
                pattern="clipboard_traceback",
                sig=f"clip_tb:{exc_type}:{line_no}",
                prompt=f"Ishu, fix copied {exc_type}?",
                dag_plan={"goal": f"Diagnose and fix clipboard traceback:\n{redacted[:800]}", "react_fallback": True},
                metadata={"exception": exc_type, "line_no": line_no},
            )

        stripped = redacted.strip()
        if stripped.startswith("{") and stripped.endswith("}") and len(stripped) > 20:
            import json
            try:
                json.loads(stripped)
                return self._stage_opportunity(
                    pattern="clipboard_json",
                    sig=f"clip_json:{len(stripped)}",
                    prompt="Ishu, inspect copied JSON?",
                    dag_plan={"goal": f"Validate and summarize JSON:\n{stripped[:600]}", "react_fallback": True},
                    metadata={"kind": "json", "chars": len(stripped)},
                )
            except Exception:
                return self._stage_opportunity(
                    pattern="clipboard_broken_json",
                    sig=f"clip_badjson:{len(stripped)}",
                    prompt="Ishu, repair copied broken JSON?",
                    dag_plan={"goal": f"Fix malformed JSON in clipboard:\n{stripped[:600]}", "react_fallback": True},
                    metadata={"kind": "broken_json", "chars": len(stripped)},
                )

        if re.match(r"^[A-Za-z]:\\[^\n]{3,240}$", stripped):
            p = Path(stripped)
            if not p.exists():
                return self._stage_opportunity(
                    pattern="clipboard_broken_path",
                    sig=f"clip_path:{stripped[:48]}",
                    prompt="Ishu, locate missing path?",
                    dag_plan={"tool": "search_files", "args": {"pattern": f"*{p.name}*"}, "react_fallback": True},
                    metadata={"missing_path": stripped},
                )
        return None


proactive_sentinel = ProactiveSentinel()
