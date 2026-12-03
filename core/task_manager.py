"""
Project Ultron - Asynchronous Parallel Task Coordinator (`core/task_manager.py`)
Enables simultaneous side-by-side execution of independent directives, ReAct workflows,
coding/file jobs, and conversational turns using an isolated asyncio loop + thread pool.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterator, List, Optional

from core.event_bus import EventPriority, event_bus
from core.state_store import state_store

logger = logging.getLogger("Ultron.TaskManager")


@dataclass
class TaskRecord:
    task_id: str
    goal: str
    origin_source: str = "voice_stt"
    tier: str = "EXEC"
    status: str = "QUEUED"  # QUEUED, RUNNING, COMPLETED, FAILED, CANCELLED
    phase: str = "PLAN"  # PLAN, EXEC, VERIFY, CORRECT, DONE, FAILED
    progress: int = 0
    step_label: str = "Queued"
    provider_badge: str = "HYBRID"
    started_at: float = field(default_factory=time.time)
    finished_at: Optional[float] = None
    result_summary: str = ""
    error: str = ""
    cancel_event: threading.Event = field(default_factory=threading.Event, repr=False)

    def to_public_dict(self) -> Dict[str, Any]:
        now = self.finished_at if self.finished_at is not None else time.time()
        return {
            "task_id": self.task_id,
            "goal": self.goal[:96],
            "origin": self.origin_source,
            "tier": self.tier,
            "status": self.status,
            "phase": self.phase,
            "progress": int(max(0, min(100, self.progress))),
            "step_label": self.step_label[:72],
            "provider_badge": self.provider_badge,
            "elapsed_sec": round(max(0.0, now - self.started_at), 2),
            "result_summary": self.result_summary[:140],
            "error": self.error[:120],
        }


class TaskContext:
    """Per-task handle passed to parallel workers for cancellation checks & UI progress updates."""

    def __init__(self, manager: "ParallelTaskManager", record: TaskRecord) -> None:
        self._manager = manager
        self.record = record
        self.task_id = record.task_id
        self.cancel_event = record.cancel_event

    @property
    def is_cancelled(self) -> bool:
        return self.cancel_event.is_set()

    def update(
        self,
        *,
        phase: Optional[str] = None,
        progress: Optional[int] = None,
        step_label: Optional[str] = None,
        provider_badge: Optional[str] = None,
    ) -> None:
        self._manager.update_task(
            self.task_id,
            phase=phase,
            progress=progress,
            step_label=step_label,
            provider_badge=provider_badge,
        )


class ParallelTaskManager:
    """Thread-safe parallel task scheduler with isolated asyncio loop & live HUD snapshot stream."""

    _instance: Optional["ParallelTaskManager"] = None
    _singleton_lock = threading.Lock()

    def __new__(cls, *args: Any, **kwargs: Any) -> "ParallelTaskManager":
        with cls._singleton_lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._initialized = False
            return cls._instance

    def __init__(self, max_workers: int = 6) -> None:
        if getattr(self, "_initialized", False):
            return
        self._lock = threading.RLock()
        self._pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="UltronTaskPool")
        self._tasks: Dict[str, TaskRecord] = {}
        self._task_order: List[str] = []
        self._seq: int = 0
        self._recent_ttl_sec: float = 12.0

        # Dedicated background asyncio event loop for non-blocking coroutine tasks
        self._async_loop: Optional[asyncio.AbstractEventLoop] = None
        self._async_thread: Optional[threading.Thread] = None
        self._loop_ready = threading.Event()
        self._initialized = True

    def _ensure_async_loop(self) -> asyncio.AbstractEventLoop:
        with self._lock:
            if self._async_loop is not None and self._async_loop.is_running():
                return self._async_loop
            self._loop_ready.clear()

            def _loop_runner() -> None:
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                self._async_loop = loop
                self._loop_ready.set()
                try:
                    loop.run_forever()
                finally:
                    try:
                        loop.close()
                    except Exception:
                        pass

            self._async_thread = threading.Thread(target=_loop_runner, name="UltronAsyncLoop", daemon=True)
            self._async_thread.start()
        self._loop_ready.wait(timeout=2.0)
        assert self._async_loop is not None
        return self._async_loop

    def run_coro_async(self, coro: Any) -> Future:
        """Schedules an `asyncio` coroutine onto the persistent background event loop."""
        loop = self._ensure_async_loop()
        return asyncio.run_coroutine_threadsafe(coro, loop)

    def _publish_snapshot(self) -> None:
        snap = self.get_snapshot()
        state_store.update_brain(active_tasks=snap)
        event_bus.publish("tasks/snapshot", {"tasks": snap}, priority=EventPriority.NORMAL, source="task_manager")

    def create_task_record(
        self,
        goal: str,
        *,
        origin_source: str = "voice_stt",
        tier: str = "EXEC",
        provider_badge: str = "HYBRID",
    ) -> TaskContext:
        with self._lock:
            self._seq += 1
            tid = f"T-{self._seq:02d}"
            rec = TaskRecord(
                task_id=tid,
                goal=(goal or "").strip(),
                origin_source=origin_source,
                tier=tier,
                status="RUNNING",
                phase="PLAN",
                progress=5,
                step_label="Initializing pipeline",
                provider_badge=provider_badge,
            )
            self._tasks[tid] = rec
            self._task_order.append(tid)
            if len(self._task_order) > 36:
                stale = self._task_order[:-24]
                for old_id in stale:
                    r = self._tasks.get(old_id)
                    if r and r.status in ("COMPLETED", "FAILED", "CANCELLED"):
                        self._tasks.pop(old_id, None)
                        self._task_order.remove(old_id)
        self._publish_snapshot()
        return TaskContext(self, rec)

    def update_task(
        self,
        task_id: str,
        *,
        status: Optional[str] = None,
        phase: Optional[str] = None,
        progress: Optional[int] = None,
        step_label: Optional[str] = None,
        provider_badge: Optional[str] = None,
        result_summary: Optional[str] = None,
        error: Optional[str] = None,
    ) -> None:
        with self._lock:
            rec = self._tasks.get(task_id)
            if rec is None:
                return
            if status is not None:
                rec.status = status
                if status in ("COMPLETED", "FAILED", "CANCELLED") and rec.finished_at is None:
                    rec.finished_at = time.time()
            if phase is not None:
                rec.phase = phase
            if progress is not None:
                rec.progress = int(max(0, min(100, progress)))
            if step_label is not None:
                rec.step_label = step_label
            if provider_badge is not None:
                rec.provider_badge = provider_badge
            if result_summary is not None:
                rec.result_summary = result_summary
            if error is not None:
                rec.error = error
        self._publish_snapshot()

    def complete_task(self, task_id: str, success: bool, summary: str = "", error: str = "") -> None:
        with self._lock:
            rec = self._tasks.get(task_id)
            cancelled = bool(rec and rec.cancel_event.is_set())
        if cancelled:
            self.update_task(
                task_id,
                status="CANCELLED",
                phase="DONE",
                step_label="Cancelled",
                result_summary=summary or "Cancelled by operator",
            )
            return
        self.update_task(
            task_id,
            status="COMPLETED" if success else "FAILED",
            phase="DONE" if success else "FAILED",
            progress=100 if success else (rec.progress if rec else 0),
            step_label="Done" if success else "Halted",
            result_summary=summary,
            error=error,
        )

    @contextmanager
    def track_sync_task(
        self,
        goal: str,
        *,
        origin_source: str = "voice_stt",
        tier: str = "EXEC",
    ) -> Iterator[TaskContext]:
        """Tracks synchronous callers seamlessly in the live parallel task registry."""
        ctx = self.create_task_record(goal, origin_source=origin_source, tier=tier)
        try:
            yield ctx
        except Exception as exc:
            self.complete_task(ctx.task_id, success=False, error=str(exc))
            raise
        else:
            with self._lock:
                still_running = ctx.record.status == "RUNNING"
            if still_running:
                self.complete_task(ctx.task_id, success=True, summary="Completed")

    def submit_task(
        self,
        goal: str,
        fn: Callable[[TaskContext], Any],
        *,
        origin_source: str = "voice_stt",
        tier: str = "EXEC",
        provider_badge: str = "HYBRID",
    ) -> Tuple[str, Future]:
        """Submits an independent task to run asynchronously side-by-side in the worker pool."""
        ctx = self.create_task_record(goal, origin_source=origin_source, tier=tier, provider_badge=provider_badge)

        def _runner() -> Any:
            try:
                res = fn(ctx)
                with self._lock:
                    cur_status = ctx.record.status
                if cur_status == "RUNNING":
                    ok = bool(getattr(res, "success", True)) if res is not None else True
                    msg = str(getattr(res, "message", "") or getattr(res, "spoken_response", "") or "")
                    err = str(getattr(res, "error", "") or "")
                    self.complete_task(ctx.task_id, success=ok, summary=msg, error=err)
                return res
            except Exception as exc:
                self.complete_task(ctx.task_id, success=False, error=str(exc))
                raise

        fut = self._pool.submit(_runner)
        return ctx.task_id, fut

    def active_count(self) -> int:
        with self._lock:
            return sum(1 for r in self._tasks.values() if r.status in ("QUEUED", "RUNNING"))

    def list_active_tasks(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [
                self._tasks[tid].to_public_dict()
                for tid in self._task_order
                if tid in self._tasks and self._tasks[tid].status in ("QUEUED", "RUNNING")
            ]

    def get_snapshot(self, limit: int = 8) -> List[Dict[str, Any]]:
        """Returns active tasks + recent completed tasks (within TTL) for UI Command Center."""
        now = time.time()
        with self._lock:
            items: List[Dict[str, Any]] = []
            for tid in reversed(self._task_order):
                rec = self._tasks.get(tid)
                if rec is None:
                    continue
                if rec.status in ("QUEUED", "RUNNING") or (
                    rec.finished_at is not None and (now - rec.finished_at) <= self._recent_ttl_sec
                ):
                    items.append(rec.to_public_dict())
                    if len(items) >= limit:
                        break
            return items

    def cancel_task(self, task_id: str) -> bool:
        clean_id = (task_id or "").strip().upper()
        with self._lock:
            rec = self._tasks.get(clean_id)
            if rec is None:
                return False
            rec.cancel_event.set()
            if rec.status in ("QUEUED", "RUNNING"):
                rec.status = "CANCELLED"
                rec.phase = "DONE"
                rec.step_label = "Cancelled by operator"
                rec.finished_at = time.time()
        self._publish_snapshot()
        return True

    def cancel_all(self) -> int:
        count = 0
        now = time.time()
        with self._lock:
            for rec in self._tasks.values():
                if rec.status in ("QUEUED", "RUNNING"):
                    rec.cancel_event.set()
                    rec.status = "CANCELLED"
                    rec.phase = "DONE"
                    rec.step_label = "Aborted"
                    rec.finished_at = now
                    count += 1
        if count:
            self._publish_snapshot()
        return count

    def describe_active_tasks(self) -> str:
        active = self.list_active_tasks()
        if not active:
            return "All pipelines are standing by cleanly, Ishu."
        parts = [f"{t['task_id']} ({t['goal'][:38]} - {t['progress']}%)" for t in active[:4]]
        return f"I have {len(active)} active task{'s' if len(active) > 1 else ''} running in parallel, Ishu: " + "; ".join(parts)

    def shutdown(self) -> None:
        self.cancel_all()
        with self._lock:
            loop = self._async_loop
            self._async_loop = None
        if loop is not None and loop.is_running():
            try:
                loop.call_soon_threadsafe(loop.stop)
            except Exception:
                pass
        try:
            self._pool.shutdown(wait=False)
        except Exception:
            pass


task_manager = ParallelTaskManager()
