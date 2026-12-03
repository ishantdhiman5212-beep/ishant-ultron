"""
Project Ultron SERAPHIM-APEX v30.0 - Zero-OCR Terminal / IDE Telemetry Hook
Captures ring-buffered child process `stdout`/`stderr`, exit codes, active workspace
`git status --porcelain` / `git diff`, and Python/C++ traceback file+line slices
`[N-12 : N+12]` in `<0.5 ms` without screen OCR.
"""

from __future__ import annotations

import logging
import re
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional

from core.config import settings

logger = logging.getLogger("Ultron.TerminalTelemetryHook")

_PY_TB_RE = re.compile(r'File\s+"([^"]+)"\s*,\s*line\s*(\d+)', re.I)
_CPP_ERR_RE = re.compile(r"([A-Za-z]:\\[^:\n]+|[^:\s\n]+\.(?:cpp|cc|c|h|hpp)):(\d+):\d*:\s*(?:fatal\s+)?error:\s*([^\n]+)", re.I)
_EXC_LINE_RE = re.compile(
    r"\b(SyntaxError|IndentationError|TypeError|ValueError|KeyError|AttributeError|IndexError|"
    r"NameError|ImportError|ModuleNotFoundError|AssertionError|RuntimeError|ZeroDivisionError)\b(?::\s*([^\n]{0,160}))?"
)


@dataclass
class TerminalRecord:
    command: str
    exit_code: int
    stdout_tail: str
    stderr_tail: str
    cwd: str
    recorded_at: float = field(default_factory=time.time)


class TerminalTelemetryHook:
    """Thread-safe zero-OCR terminal stdout/stderr & source-context ring buffer."""

    def __init__(self, maxlen: int = 128) -> None:
        self._lock = threading.Lock()
        self._ring: Deque[TerminalRecord] = deque(maxlen=max(16, int(maxlen)))
        self._git_cache_ts: float = 0.0
        self._git_cache_val: Dict[str, Any] = {"status": "", "diff_stat": ""}

    def record_execution(
        self,
        command: str,
        *,
        exit_code: int,
        stdout: str = "",
        stderr: str = "",
        cwd: str = "",
    ) -> TerminalRecord:
        rec = TerminalRecord(
            command=(command or "")[:240],
            exit_code=int(exit_code),
            stdout_tail=(stdout or "")[-4000:],
            stderr_tail=(stderr or "")[-4000:],
            cwd=str(cwd or settings.WORKSPACE_DIR),
        )
        with self._lock:
            self._ring.append(rec)
        return rec

    def get_recent(self, count: int = 5) -> List[TerminalRecord]:
        with self._lock:
            return list(self._ring)[-max(1, int(count)) :]

    @staticmethod
    def read_source_window(file_path: str, line_no: int, radius: int = 12) -> Optional[Dict[str, Any]]:
        """Pre-reads `[max(1, N-12) : N+12]` cleanly from disk around failing source line `N`."""
        raw_p = (file_path or "").strip()
        if not raw_p or line_no <= 0:
            return None
        p = Path(raw_p)
        if not p.is_absolute():
            p = (Path(settings.WORKSPACE_DIR) / p).resolve()
        if not p.exists() or not p.is_file():
            return None
        try:
            all_lines = p.read_text(encoding="utf-8", errors="ignore").splitlines()
            start = max(1, int(line_no) - int(radius))
            end = min(len(all_lines), int(line_no) + int(radius))
            snippet = [
                f"{ln:4d}{' >' if ln == line_no else '  '}: {all_lines[ln - 1]}"
                for ln in range(start, end + 1)
            ]
            return {
                "path": str(p),
                "line_no": int(line_no),
                "start_line": start,
                "end_line": end,
                "source_window": "\n".join(snippet),
                "failing_line": all_lines[line_no - 1] if 1 <= line_no <= len(all_lines) else "",
            }
        except Exception as exc:
            logger.debug("Source window read note for %s: %s", p, exc)
            return None

    def extract_latest_error_context(self) -> Optional[Dict[str, Any]]:
        """Parses the most recent non-zero command failure with exact `[N-12 : N+12]` disk context."""
        with self._lock:
            if not self._ring:
                return None
            rec = self._ring[-1]
        if rec.exit_code == 0 and not rec.stderr_tail.strip():
            return None
        blob = f"{rec.stderr_tail}\n{rec.stdout_tail}"
        tb_hits = _PY_TB_RE.findall(blob)
        exc_m = _EXC_LINE_RE.search(blob)
        if tb_hits or exc_m:
            fpath, lstr = tb_hits[-1] if tb_hits else ("", "0")
            lnum = int(lstr) if lstr.isdigit() else 0
            exc_type = exc_m.group(1) if exc_m else "RuntimeError"
            exc_msg = (exc_m.group(2) or "").strip() if exc_m else ""
            src_ctx = self.read_source_window(fpath, lnum, radius=12) if (fpath and lnum > 0) else None
            return {
                "kind": "python_traceback",
                "command": rec.command,
                "exit_code": rec.exit_code,
                "exception": exc_type,
                "message": exc_msg,
                "file_path": fpath,
                "line_no": lnum,
                "source_window": src_ctx,
            }
        cpp_m = _CPP_ERR_RE.search(blob)
        if cpp_m:
            fpath, lstr, msg = cpp_m.group(1), cpp_m.group(2), cpp_m.group(3)
            lnum = int(lstr)
            src_ctx = self.read_source_window(fpath, lnum, radius=12)
            return {
                "kind": "cpp_compile_error",
                "command": rec.command,
                "exit_code": rec.exit_code,
                "exception": "CompileError",
                "message": msg.strip(),
                "file_path": fpath,
                "line_no": lnum,
                "source_window": src_ctx,
            }
        return None

    def read_workspace_git_summary(self, max_age_sec: float = 5.0) -> Dict[str, Any]:
        """Captures `git status --porcelain` and `git diff --stat` cleanly (cached 5s)."""
        now = time.monotonic()
        with self._lock:
            if (now - self._git_cache_ts) < max_age_sec:
                return dict(self._git_cache_val)
        cwd = str(settings.WORKSPACE_DIR)
        res = {"status": "", "diff_stat": ""}
        try:
            st = subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=cwd,
                capture_output=True,
                text=True,
                timeout=1.5,
            )
            if st.returncode == 0:
                res["status"] = st.stdout.strip()[:1200]
            df = subprocess.run(
                ["git", "diff", "--stat"],
                cwd=cwd,
                capture_output=True,
                text=True,
                timeout=1.5,
            )
            if df.returncode == 0:
                res["diff_stat"] = df.stdout.strip()[:800]
        except Exception:
            pass
        with self._lock:
            self._git_cache_ts = now
            self._git_cache_val = dict(res)
        return res


terminal_telemetry_hook = TerminalTelemetryHook()
