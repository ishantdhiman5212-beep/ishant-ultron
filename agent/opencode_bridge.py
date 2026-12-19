"""
Project Ultron CHRONOS-OMEGA v35.0 - Headless OpenCode CLI Tier-3 Software Engineering Bridge
Runs strictly on CPU/DDR5 RAM pinned to Ryzen compute cores [8..15] (0 MB VRAM):
- Supports direct `opencode run --format json` & attached `--attach http://localhost:4096`
- Streams newline-delimited JSONL stdout (`step_start`, `tool_use`, `text`, `step_finish`, `error`)
- Snapshots touched files inside `TransactionalLedger`, registers active subprocess PID inside
  `security/kill_switch.py` (<5ms abort), and audits modified `.py` files via `ASTCodeVerifier`.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from core.config import settings
from core.event_bus import EventPriority, event_bus
from core.hardware_governor import hardware_governor
from core.state_store import state_store
from control.transactional_ledger import TransactionalLedger
from security.ast_code_verifier import verify_python_code
from security.kill_switch import kill_switch

logger = logging.getLogger("Ultron.OpenCodeBridge")

_NO_WINDOW = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0


@dataclass
class OpenCodeEvent:
    event_type: str
    session_id: str = ""
    tool_name: str = ""
    file_path: str = ""
    text: str = ""
    snapshot_hash: str = ""
    error: str = ""
    raw: Dict[str, Any] = field(default_factory=dict)


@dataclass
class OpenCodeResult:
    success: bool
    session_id: str = ""
    text_output: str = ""
    events: List[OpenCodeEvent] = field(default_factory=list)
    touched_files: List[str] = field(default_factory=list)
    ast_verified: bool = True
    rolled_back: bool = False
    error: str = ""
    duration_ms: float = 0.0


class OpenCodeBridge:
    """Non-blocking Tier-3 CLI/HTTP bridge into local OpenCode autonomous coding sessions."""

    def __init__(self, default_attach_url: str = "http://localhost:4096") -> None:
        self.default_attach_url = default_attach_url
        self._lock = threading.RLock()
        self.last_session_id: str = ""
        self._granted_permission_until: float = 0.0
        self._granted_prompt_hint: str = ""

    def grant_permission(self, prompt: str = "", ttl_sec: float = 120.0) -> None:
        """Grants a short-lived one-shot authorization for OpenCode execution."""
        with self._lock:
            self._granted_permission_until = time.time() + max(5.0, float(ttl_sec))
            self._granted_prompt_hint = str(prompt or "").strip().lower()

    def revoke_permission(self) -> None:
        """Immediately revokes any pending one-shot OpenCode authorization."""
        with self._lock:
            self._granted_permission_until = 0.0
            self._granted_prompt_hint = ""

    def has_permission(self, prompt: str = "") -> bool:
        """Checks whether an unexpired one-shot user permission grant exists."""
        with self._lock:
            if time.time() > self._granted_permission_until:
                self._granted_permission_until = 0.0
                self._granted_prompt_hint = ""
                return False
            if self._granted_prompt_hint and prompt:
                return self._granted_prompt_hint in prompt.lower() or prompt.lower() in self._granted_prompt_hint
            return True

    def consume_permission(self, prompt: str = "") -> bool:
        """Atomically verifies and consumes a one-shot OpenCode permission grant."""
        with self._lock:
            if not self.has_permission(prompt):
                return False
            self._granted_permission_until = 0.0
            self._granted_prompt_hint = ""
            return True

    @staticmethod
    def find_executable() -> Optional[str]:
        found = shutil.which("opencode") or shutil.which("opencode-cli")
        if found and os.path.exists(found):
            return found
        local_app = os.environ.get("LOCALAPPDATA", "")
        app_data = os.environ.get("APPDATA", "")
        candidates = [
            Path(local_app) / "Programs" / "ai.opencode.desktop" / "resources" / "opencode-cli.exe",
            Path.home() / "AppData" / "Local" / "Programs" / "ai.opencode.desktop" / "resources" / "opencode-cli.exe",
            Path(local_app) / "Programs" / "OpenCode" / "resources" / "opencode-cli.exe",
            Path.home() / ".opencode" / "bin" / "opencode.exe",
            Path.home() / ".opencode" / "bin" / "opencode",
            Path(app_data) / "npm" / "opencode.cmd",
            Path(local_app) / "opencode" / "opencode.exe",
        ]
        for c in candidates:
            try:
                if c.exists():
                    return str(c)
            except Exception:
                pass
        return None

    def is_available(self, check_server: bool = False) -> bool:
        if self.find_executable() is not None:
            return True
        if check_server:
            return self.is_server_alive(self.default_attach_url)
        return False

    @staticmethod
    def is_server_alive(attach_url: str = "http://localhost:4096", timeout: float = 0.25) -> bool:
        try:
            req = urllib.request.Request(attach_url.rstrip("/") + "/health", method="GET")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return int(getattr(resp, "status", 200)) < 500
        except Exception:
            return False

    @staticmethod
    def build_cli_args(
        prompt: str,
        *,
        executable: str = "opencode",
        attach_url: Optional[str] = None,
        session_id: Optional[str] = None,
        fork: bool = False,
        files: Optional[Sequence[str]] = None,
        model: Optional[str] = None,
    ) -> List[str]:
        cmd: List[str] = [executable, "run", "--format", "json"]
        if attach_url:
            cmd.extend(["--attach", str(attach_url)])
        if session_id:
            cmd.extend(["--session", str(session_id)])
        if fork:
            cmd.append("--fork")
        if model:
            cmd.extend(["--model", str(model)])
        for f in list(files or []):
            fp = str(f or "").strip()
            if fp:
                cmd.extend(["--file", fp])
        cmd.append(str(prompt or ""))
        return cmd

    @staticmethod
    def parse_jsonl_line(raw_line: str) -> Optional[OpenCodeEvent]:
        """Parses one newline-delimited OpenCode `--format json` stdout line safely."""
        clean = (raw_line or "").strip()
        if not clean or not clean.startswith("{"):
            return None
        try:
            data = json.loads(clean)
        except Exception:
            return None
        if not isinstance(data, dict):
            return None

        ev_type = str(data.get("type") or "").strip().lower() or "unknown"
        ses_id = str(data.get("sessionID") or data.get("sessionId") or data.get("session_id") or "")
        part = data.get("part") if isinstance(data.get("part"), dict) else {}

        tool_name = str(part.get("tool") or data.get("tool") or "")
        state_obj = part.get("state") if isinstance(part.get("state"), dict) else {}
        inp = state_obj.get("input") if isinstance(state_obj.get("input"), dict) else {}
        fpath = str(inp.get("filePath") or inp.get("path") or part.get("filePath") or data.get("file") or "")
        text = str(part.get("text") or data.get("text") or "")
        snap_hash = str(part.get("snapshot") or data.get("snapshot") or "")
        err = ""
        if ev_type == "error":
            err_obj = data.get("error")
            err = str(err_obj.get("message") if isinstance(err_obj, dict) else (err_obj or part.get("error") or "OpenCode error"))

        return OpenCodeEvent(
            event_type=ev_type,
            session_id=ses_id,
            tool_name=tool_name,
            file_path=fpath,
            text=text,
            snapshot_hash=snap_hash,
            error=err,
            raw=data,
        )

    def _emit_progress(self, ev: OpenCodeEvent) -> None:
        if ev.session_id:
            with self._lock:
                self.last_session_id = ev.session_id
        tool_label = ev.tool_name or ev.event_type
        state_store.update_brain(
            opencode_active=(ev.event_type not in ("step_finish", "error")),
            opencode_tool=tool_label[:32],
            opencode_session_id=ev.session_id or self.last_session_id,
        )
        event_bus.publish(
            "agent/opencode_progress",
            {
                "event_type": ev.event_type,
                "session_id": ev.session_id or self.last_session_id,
                "tool": ev.tool_name,
                "file_path": ev.file_path,
                "snapshot_hash": ev.snapshot_hash,
                "text": ev.text[:240],
                "error": ev.error,
            },
            priority=EventPriority.NORMAL,
            source="opencode_bridge",
        )

    def run_task(
        self,
        prompt: str,
        *,
        cwd: Optional[str | Path] = None,
        files: Optional[Sequence[str]] = None,
        session_id: Optional[str] = None,
        fork: bool = False,
        attach_if_alive: bool = True,
        timeout_sec: float = 120.0,
        cancel_event: Optional[threading.Event] = None,
        tx_ledger: Optional[TransactionalLedger] = None,
        on_event: Optional[Callable[[OpenCodeEvent], None]] = None,
        require_permission: bool = False,
        approved: bool = False,
    ) -> OpenCodeResult:
        """
        Executes headless OpenCode task synchronously on a Ryzen [8..15] compute thread
        with transactional pre-snapshot, <5ms KillSwitch PID tracking, and post-AST audit.
        """
        t0 = time.perf_counter_ns()
        if require_permission and not (approved or self.consume_permission(prompt)):
            return OpenCodeResult(
                success=False,
                error="OPENCODE_PERMISSION_REQUIRED: Explicit user permission is required before running OpenCode.",
                duration_ms=round((time.perf_counter_ns() - t0) / 1_000_000.0, 2),
            )
        try:
            hardware_governor.pin_thread_affinity("compute")
        except Exception:
            pass

        exe = self.find_executable()
        if exe is None:
            return OpenCodeResult(
                success=False,
                error="OpenCode CLI binary not found on PATH; install OpenCode or configure PATH.",
                duration_ms=round((time.perf_counter_ns() - t0) / 1_000_000.0, 2),
            )

        work_dir = Path(cwd or settings.WORKSPACE_DIR).resolve()
        ledger = tx_ledger or TransactionalLedger(tx_id=f"opencode_{int(time.time())}")
        target_files = [str((work_dir / f).resolve() if not Path(f).is_absolute() else Path(f).resolve()) for f in list(files or [])]
        for idx, tf in enumerate(target_files):
            ledger.snapshot_for_tool(f"oc_pre_{idx}", "write_file", {"path": tf})

        attach_url = self.default_attach_url if (attach_if_alive and self.is_server_alive(self.default_attach_url)) else None
        cmd = self.build_cli_args(
            prompt,
            executable=exe,
            attach_url=attach_url,
            session_id=session_id,
            fork=fork,
            files=list(files or []),
        )

        events: List[OpenCodeEvent] = []
        text_chunks: List[str] = []
        touched: List[str] = list(target_files)
        active_session = str(session_id or "")
        killed = False
        err_msg = ""

        state_store.update_brain(opencode_active=True, opencode_tool="starting", opencode_session_id=active_session)
        proc = subprocess.Popen(
            cmd,
            cwd=str(work_dir),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=_NO_WINDOW,
        )
        kill_switch.register_process(proc)
        try:
            deadline = time.monotonic() + max(5.0, float(timeout_sec))
            assert proc.stdout is not None
            for raw_line in proc.stdout:
                if (cancel_event is not None and cancel_event.is_set()) or time.monotonic() > deadline:
                    killed = True
                    kill_switch.terminate_process_tree(proc)
                    err_msg = "Cancelled or timed out mid-stream."
                    break
                ev = self.parse_jsonl_line(raw_line)
                if ev is None:
                    continue
                events.append(ev)
                if ev.session_id:
                    active_session = ev.session_id
                if ev.text:
                    text_chunks.append(ev.text)
                if ev.file_path and ev.file_path not in touched:
                    touched.append(ev.file_path)
                if ev.error:
                    err_msg = ev.error
                self._emit_progress(ev)
                if on_event:
                    try:
                        on_event(ev)
                    except Exception:
                        pass

            rc = proc.poll()
            if rc is None and not killed:
                rem = max(0.2, deadline - time.monotonic())
                rc = proc.wait(timeout=rem)
            if rc and rc != 0 and not err_msg:
                stderr_tail = (proc.stderr.read() if proc.stderr else "")[-600:]
                err_msg = stderr_tail.strip() or f"OpenCode exited with code {rc}"
        except Exception as exc:
            err_msg = str(exc)
            kill_switch.terminate_process_tree(proc)
            killed = True
        finally:
            kill_switch.unregister_process(proc)
            state_store.update_brain(opencode_active=False, opencode_tool="", opencode_session_id=active_session or self.last_session_id)

        # Post-run static AST verification on any touched Python files
        ast_ok = True
        ast_errors: List[str] = []
        for fpath in touched:
            p = Path(fpath)
            if not p.is_absolute():
                p = (work_dir / p).resolve()
            if p.suffix.lower() == ".py" and p.exists():
                ok_v, err_v = verify_python_code(p.read_text(encoding="utf-8", errors="replace"))
                if not ok_v:
                    ast_ok = False
                    ast_errors.append(f"{p.name}: {err_v}")

        rolled_back = False
        if killed or not ast_ok or bool(err_msg):
            if ledger.depth > 0 and (killed or not ast_ok):
                ledger.rollback()
                rolled_back = True
            if ast_errors:
                err_msg = "; ".join(ast_errors)
            return OpenCodeResult(
                success=False,
                session_id=active_session or self.last_session_id,
                text_output="".join(text_chunks).strip(),
                events=events,
                touched_files=touched,
                ast_verified=ast_ok,
                rolled_back=rolled_back,
                error=err_msg or "OpenCode execution failed",
                duration_ms=round((time.perf_counter_ns() - t0) / 1_000_000.0, 2),
            )

        return OpenCodeResult(
            success=True,
            session_id=active_session or self.last_session_id,
            text_output="".join(text_chunks).strip(),
            events=events,
            touched_files=touched,
            ast_verified=True,
            rolled_back=False,
            duration_ms=round((time.perf_counter_ns() - t0) / 1_000_000.0, 2),
        )


opencode_bridge = OpenCodeBridge()
