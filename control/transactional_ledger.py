"""
Project Ultron HYPERION-CORE v21.0 - Transactional OS State & Compensating Rollback Ledger
Provides ACID-style undo stacks before mutative OS/file/window/screen/Blender actions execute.
If step K fails post-condition verification and cannot recover within bounded retries, inverse
compensating actions run in reverse topological (LIFO) order and log cleanly to `AuditLedger`.
"""

from __future__ import annotations

import logging
import shutil
import threading
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from core.audit_ledger import audit_ledger
from core.config import settings

logger = logging.getLogger("Ultron.TransactionalLedger")


class TxState(str, Enum):
    IDLE = "IDLE"
    RECORDING = "RECORDING"
    COMMITTED = "COMMITTED"
    ROLLING_BACK = "ROLLING_BACK"
    ROLLED_BACK = "ROLLED_BACK"
    ROLLBACK_PARTIAL = "ROLLBACK_PARTIAL"


@dataclass
class UndoEntry:
    step_id: str
    tool_name: str
    description: str
    compensate_fn: Callable[[], bool]
    recorded_at: float = field(default_factory=time.time)


class TransactionalLedger:
    """Per-execution undo/compensating stack supporting automatic LIFO rollback."""

    _MAX_RAM_BACKUP_BYTES = 4 * 1024 * 1024  # 4 MB threshold for inline RAM snapshot
    _GROUP_LOCK = threading.Lock()
    _GROUP_LEDGERS: Dict[str, List["TransactionalLedger"]] = {}

    def __init__(self, tx_id: Optional[str] = None, *, tx_group_id: Optional[str] = None) -> None:
        self.tx_id = tx_id or f"tx_{uuid.uuid4().hex[:10]}"
        self.tx_group_id = tx_group_id
        self.state: TxState = TxState.RECORDING
        self._stack: List[UndoEntry] = []
        self._backup_dir = settings.DATA_ROOT / "runtime_cache" / "tx_backup" / self.tx_id
        if tx_group_id:
            with self._GROUP_LOCK:
                self._GROUP_LEDGERS.setdefault(tx_group_id, []).append(self)

    @classmethod
    def rollback_group(cls, tx_group_id: str) -> Dict[str, Any]:
        """SERAPHIM-APEX v30.0: Atomically rolls back all sibling swarm ledgers in reverse LIFO order."""
        with cls._GROUP_LOCK:
            ledgers = list(reversed(cls._GROUP_LEDGERS.pop(tx_group_id, [])))
        total_undone = 0
        total_fail = 0
        reports = []
        for ldg in ledgers:
            r = ldg.rollback()
            total_undone += int(r.get("undone", 0))
            total_fail += int(r.get("failures", 0))
            reports.append(r)
        return {
            "success": total_fail == 0,
            "tx_group_id": tx_group_id,
            "ledgers_rolled_back": len(ledgers),
            "undone": total_undone,
            "failures": total_fail,
            "reports": reports,
        }

    @classmethod
    def commit_group(cls, tx_group_id: str) -> None:
        with cls._GROUP_LOCK:
            ledgers = cls._GROUP_LEDGERS.pop(tx_group_id, [])
        for ldg in ledgers:
            ldg.commit()

    @property
    def depth(self) -> int:
        return len(self._stack)

    def push_compensator(self, step_id: str, tool_name: str, description: str, compensate_fn: Callable[[], bool]) -> None:
        if self.state != TxState.RECORDING:
            self.state = TxState.RECORDING
        self._stack.append(UndoEntry(step_id=step_id, tool_name=tool_name, description=description, compensate_fn=compensate_fn))

    def snapshot_for_tool(self, step_id: str, tool_name: str, args: Dict[str, Any]) -> None:
        """Captures lightweight pre-state compensating operations before mutative tool runs."""
        t = (tool_name or "").strip().lower()

        if t in ("write_file", "file_manage"):
            raw_path = str(args.get("path", "") or "").strip()
            if not raw_path:
                return
            target = Path(raw_path)
            if not target.is_absolute():
                target = (Path(settings.WORKSPACE_DIR) / target).resolve()
            act = str(args.get("action", "write") or "write").lower()

            if t == "file_manage" and act == "move":
                dst_raw = str(args.get("dest") or args.get("destination") or "").strip()
                if dst_raw:
                    dst = Path(dst_raw)
                    if not dst.is_absolute():
                        dst = (Path(settings.WORKSPACE_DIR) / dst).resolve()
                    self.push_compensator(
                        step_id,
                        t,
                        f"Restore moved path '{dst}' -> '{target}'",
                        lambda src=target, d=dst: self._undo_move(src, d),
                    )
                return

            if t == "file_manage" and act == "copy":
                dst_raw = str(args.get("dest") or args.get("destination") or "").strip()
                if dst_raw:
                    dst = Path(dst_raw)
                    if not dst.is_absolute():
                        dst = (Path(settings.WORKSPACE_DIR) / dst).resolve()
                    if not dst.exists():
                        self.push_compensator(
                            step_id,
                            t,
                            f"Remove copied artifact '{dst}'",
                            lambda p=dst: self._undo_created_path(p),
                        )
                return

            if target.exists() and target.is_file():
                try:
                    size = target.stat().st_size
                    if size <= self._MAX_RAM_BACKUP_BYTES:
                        prev_bytes = target.read_bytes()
                        self.push_compensator(
                            step_id,
                            t,
                            f"Restore previous file bytes for '{target.name}'",
                            lambda p=target, b=prev_bytes: self._undo_file_bytes(p, b),
                        )
                    else:
                        self._backup_dir.mkdir(parents=True, exist_ok=True)
                        bak = self._backup_dir / f"{len(self._stack)}_{target.name}"
                        shutil.copy2(target, bak)
                        self.push_compensator(
                            step_id,
                            t,
                            f"Restore large file '{target.name}' from backup",
                            lambda p=target, bpath=bak: self._undo_file_backup(p, bpath),
                        )
                except Exception as exc:
                    logger.debug("Snapshot read failed for %s: %s", target, exc)
            elif not target.exists():
                self.push_compensator(
                    step_id,
                    t,
                    f"Delete newly created file '{target.name}'",
                    lambda p=target: self._undo_created_path(p),
                )

        elif t in ("window_manage", "window_move"):
            try:
                from automation.win32_input import win32_input
                fg = win32_input.get_foreground_info()
                hwnd = int(args.get("hwnd") or fg.get("hwnd") or 0)
                if hwnd:
                    rect = win32_input.get_window_rect(hwnd)
                    self.push_compensator(
                        step_id,
                        t,
                        f"Restore HWND {hwnd} rect {rect}",
                        lambda h=hwnd, r=rect: self._undo_window_rect(h, r),
                    )
            except Exception:
                pass

        elif t in ("screen_write", "universal_screen_write", "clipboard"):
            try:
                from automation.win32_input import win32_input
                prev_clip = win32_input.get_clipboard_text()
                if prev_clip is not None:
                    self.push_compensator(
                        step_id,
                        t,
                        "Restore prior clipboard CF_UNICODETEXT",
                        lambda txt=prev_clip: bool(win32_input.set_clipboard_text(txt)),
                    )
            except Exception:
                pass

    @staticmethod
    def _undo_file_bytes(path: Path, data: bytes) -> bool:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return True

    @staticmethod
    def _undo_file_backup(path: Path, backup_path: Path) -> bool:
        if not backup_path.exists():
            return False
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(backup_path, path)
        return True

    @staticmethod
    def _undo_created_path(path: Path) -> bool:
        if path.exists():
            if path.is_dir():
                shutil.rmtree(path, ignore_errors=True)
            else:
                path.unlink(missing_ok=True)
        return True

    @staticmethod
    def _undo_move(orig_src: Path, moved_dst: Path) -> bool:
        if moved_dst.exists():
            orig_src.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(moved_dst), str(orig_src))
            return True
        return False

    @staticmethod
    def _undo_window_rect(hwnd: int, rect: tuple) -> bool:
        import sys
        if sys.platform != "win32":
            return True
        try:
            import ctypes
            l, t, r, b = [int(v) for v in rect]
            w = max(80, r - l)
            h = max(80, b - t)
            return bool(ctypes.windll.user32.SetWindowPos(int(hwnd), 0, l, t, w, h, 0x0014))
        except Exception:
            return False

    def rollback(self) -> Dict[str, Any]:
        """Executes compensating actions in reverse topological (LIFO) order."""
        if not self._stack:
            self.state = TxState.ROLLED_BACK
            return {"success": True, "tx_id": self.tx_id, "undone": 0, "state": self.state.value}

        self.state = TxState.ROLLING_BACK
        undone = 0
        failures = 0
        details: List[str] = []

        while self._stack:
            entry = self._stack.pop()
            try:
                ok = bool(entry.compensate_fn())
                if ok:
                    undone += 1
                    details.append(f"OK:{entry.description}")
                else:
                    failures += 1
                    details.append(f"FAIL:{entry.description}")
            except Exception as exc:
                failures += 1
                details.append(f"ERR:{entry.description} ({exc})")

        self.state = TxState.ROLLED_BACK if failures == 0 else TxState.ROLLBACK_PARTIAL
        try:
            audit_ledger.record_entry(
                actor="transactional_ledger",
                action=f"rollback:{self.tx_id}",
                target="; ".join(details)[:300],
                risk_tier=1,
                outcome=self.state.value,
            )
        except Exception:
            pass
        return {
            "success": failures == 0,
            "tx_id": self.tx_id,
            "undone": undone,
            "failures": failures,
            "state": self.state.value,
            "details": details,
        }

    def commit(self) -> None:
        """Marks transaction cleanly committed and purges temporary disk backups."""
        self.state = TxState.COMMITTED
        self._stack.clear()
        if self._backup_dir.exists():
            shutil.rmtree(self._backup_dir, ignore_errors=True)
