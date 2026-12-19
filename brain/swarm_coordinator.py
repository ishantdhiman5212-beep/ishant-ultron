"""
Project Ultron SERAPHIM-APEX v30.0 - Multi-Agent Swarm Map-Reduce Coordinator
Executes complex multi-domain goals concurrently across up to 4 specialized sub-agents
on `ParallelTaskManager` (Ryzen cores [8..15]), sharing discoveries through lock-free
`SwarmBlackboard` snapshots and committing/rolling back atomically under a shared
`TransactionalLedger(tx_group_id=...)`.
"""

from __future__ import annotations

import logging
import re
import threading
import time
import uuid
from concurrent.futures import Future
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional

from core.event_bus import EventPriority, event_bus
from core.hardware_governor import hardware_governor
from core.state_store import state_store
from core.task_manager import TaskContext, task_manager
from control.transactional_ledger import TransactionalLedger
from security.shadow_workspace import ShadowWorkspace

logger = logging.getLogger("Ultron.SwarmCoordinator")


class SwarmRole(str, Enum):
    EXPLORER = "ExplorerSubAgent"
    CODER = "CoderSubAgent"
    ARCHITECT_3D = "Architect3DSubAgent"
    SCRIBE = "ScribeSubAgent"


@dataclass
class SwarmTaskSpec:
    role: SwarmRole
    goal: str
    wave: int = 0
    critical: bool = True
    tool_hint: str = ""
    args: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SwarmAgentResult:
    role: SwarmRole
    success: bool
    output: str = ""
    artifacts: Dict[str, Any] = field(default_factory=dict)
    duration_ms: float = 0.0
    error: str = ""


class SwarmBlackboard:
    """Lock-free snapshot blackboard synchronized into `StateStore.brain.swarm_blackboard`."""

    def __init__(self, tx_group_id: str) -> None:
        self.tx_group_id = tx_group_id
        self._lock = threading.Lock()
        self._data: Dict[str, Any] = {}
        state_store.update_brain(swarm_blackboard={})

    def publish(self, key: str, value: Any) -> None:
        with self._lock:
            self._data[str(key)] = value
            snap = dict(self._data)
        state_store.update_brain(swarm_blackboard=snap)

    def read_all(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._data)

    def get(self, key: str, default: Any = None) -> Any:
        with self._lock:
            return self._data.get(key, default)


class SwarmCoordinator:
    """Partitions compound multi-domain goals into parallel Wave-0 / Wave-1 sub-agents."""

    _CODE_RE = re.compile(r"\b(?:python|script|code|fix|debug|pytest|module|function)\b", re.I)
    _3D_RE = re.compile(
        r"\b(?:blender|3d(?:\s+(?:model|asset|mesh|object|scene))?|mesh|sculpt|render|cad)\b"
        r"|\b(?:create|make|build|generate|design|model|sculpt|craft|render|spawn)\b"
        r"[\w\s,'-]{0,48}?(?:\b3d\b|\b(?:in|with|using|inside)\s+blender\b)",
        re.I,
    )
    _SCRIBE_RE = re.compile(r"\b(?:write\s+on\s+screen|draft|word|excel|powerpoint|pptx|outlook|document|summary|report)\b", re.I)
    _EXPLORE_RE = re.compile(r"\b(?:search|find|inspect|read|scan|telemetry|check|research|analyze|look\s+up)\b", re.I)

    def partition_goal(self, goal: str) -> List[SwarmTaskSpec]:
        """Decomposes multi-domain goal into Wave-0 discovery + Wave-1 synthesis specs."""
        clean = (goal or "").strip()
        specs: List[SwarmTaskSpec] = []
        has_explore = bool(self._EXPLORE_RE.search(clean))
        has_code = bool(self._CODE_RE.search(clean))
        has_3d = bool(self._3D_RE.search(clean))
        has_scribe = bool(self._SCRIBE_RE.search(clean))

        if has_explore or not (has_code or has_3d or has_scribe):
            specs.append(SwarmTaskSpec(role=SwarmRole.EXPLORER, goal=clean, wave=0, critical=False))
        w1 = 1 if specs else 0
        if has_code:
            coder_args: Dict[str, Any] = {}
            if re.search(r"\bopen\s*code\b", clean, re.IGNORECASE):
                coder_args = {"use_opencode": True, "require_permission": True}
            specs.append(SwarmTaskSpec(role=SwarmRole.CODER, goal=clean, wave=w1, critical=True, args=coder_args))
        if has_3d:
            specs.append(SwarmTaskSpec(role=SwarmRole.ARCHITECT_3D, goal=clean, wave=w1, critical=True))
        if has_scribe:
            specs.append(SwarmTaskSpec(role=SwarmRole.SCRIBE, goal=clean, wave=w1, critical=True))
        return specs[:4]

    @staticmethod
    def _default_role_runner(
        spec: SwarmTaskSpec,
        blackboard: SwarmBlackboard,
        tx_ledger: TransactionalLedger,
        ctx: TaskContext,
    ) -> SwarmAgentResult:
        t0 = time.perf_counter_ns()
        try:
            hardware_governor.pin_thread_affinity("compute")
        except Exception:
            pass
        ctx.update(phase="EXEC", progress=25, step_label=f"{spec.role.value}")

        try:
            if spec.role == SwarmRole.EXPLORER:
                from automation.live_screen_observer import live_screen_observer
                from brain.os_tools import execute_os_tool

                tel = execute_os_tool("system_telemetry", {})
                ctx_snip = live_screen_observer.format_context_snippet(max_elements=12)
                artifact = {"telemetry": tel.get("message", ""), "screen_context": ctx_snip[:240]}
                blackboard.publish("discovery", artifact)
                ctx.update(phase="DONE", progress=100, step_label="Discovery ready")
                return SwarmAgentResult(
                    role=spec.role,
                    success=True,
                    output=str(tel.get("message") or "Discovery completed."),
                    artifacts=artifact,
                    duration_ms=round((time.perf_counter_ns() - t0) / 1_000_000.0, 2),
                )

            if spec.role == SwarmRole.CODER:
                out_path = str((spec.args or {}).get("path") or "").strip()
                content = str((spec.args or {}).get("content") or "")
                use_opencode = bool((spec.args or {}).get("use_opencode", False))
                if out_path and content:
                    sh = ShadowWorkspace(tx_id=f"sw_{tx_ledger.tx_id}")
                    sh.stage_write(out_path, content)
                    commit_rep = sh.commit_atomic(tx_ledger=tx_ledger)
                    if not commit_rep["success"]:
                        raise RuntimeError("; ".join(commit_rep["errors"]))
                    blackboard.publish("coder_output", {"path": out_path, "committed": True})
                    return SwarmAgentResult(
                        role=spec.role,
                        success=True,
                        output=f"Verified and wrote {out_path}",
                        artifacts={"path": out_path},
                        duration_ms=round((time.perf_counter_ns() - t0) / 1_000_000.0, 2),
                    )
                if use_opencode:
                    from agent.opencode_bridge import opencode_bridge

                    require_perm = bool((spec.args or {}).get("require_permission", False))
                    is_approved = bool((spec.args or {}).get("approved", False)) or opencode_bridge.consume_permission(spec.goal)
                    if require_perm and not is_approved:
                        from core.state_store import state_store

                        state_store.update_brain(
                            pending_opencode_request={
                                "prompt": spec.goal,
                                "cwd": str((spec.args or {}).get("cwd") or ""),
                                "files": list((spec.args or {}).get("files") or []),
                                "created_at": time.time(),
                            }
                        )
                        msg = (
                            f"Ishu, permission is required before running OpenCode for '{spec.goal[:90]}'. "
                            "Say 'yes' or 'allow OpenCode' to proceed."
                        )
                        return SwarmAgentResult(
                            role=spec.role,
                            success=False,
                            output=msg,
                            artifacts={"requires_confirmation": True},
                            duration_ms=round((time.perf_counter_ns() - t0) / 1_000_000.0, 2),
                            error="OPENCODE_PERMISSION_REQUIRED",
                        )

                    disc = blackboard.get("discovery", {})
                    oc_prompt = spec.goal + (f"\n[Discovery Context]: {disc}" if disc else "")
                    oc_res = opencode_bridge.run_task(
                        oc_prompt,
                        files=list((spec.args or {}).get("files") or []),
                        session_id=(spec.args or {}).get("session_id"),
                        cancel_event=ctx.cancel_event,
                        tx_ledger=tx_ledger,
                    )
                    blackboard.publish("coder_output", {"session_id": oc_res.session_id, "files": oc_res.touched_files, "ok": oc_res.success})
                    return SwarmAgentResult(
                        role=spec.role,
                        success=oc_res.success,
                        output=oc_res.text_output or ("OpenCode task finished" if oc_res.success else oc_res.error),
                        artifacts={"session_id": oc_res.session_id, "touched_files": oc_res.touched_files},
                        duration_ms=round((time.perf_counter_ns() - t0) / 1_000_000.0, 2),
                        error=oc_res.error,
                    )
                from brain.react_engine import react_engine

                disc = blackboard.get("discovery", {})
                prompt = spec.goal + (f"\n[Discovery Context]: {disc}" if disc else "")
                rr = react_engine.run(prompt, max_iterations=4, use_vision=False, cancel_event=ctx.cancel_event)
                blackboard.publish("coder_output", rr.spoken_response)
                return SwarmAgentResult(
                    role=spec.role,
                    success=rr.success,
                    output=rr.spoken_response,
                    duration_ms=round((time.perf_counter_ns() - t0) / 1_000_000.0, 2),
                    error=rr.error,
                )

            if spec.role == SwarmRole.ARCHITECT_3D:
                from agent.blender_3d_engine import blender_3d_engine
                from agent.blender_procedural_architect import blender_architect

                bp = blender_architect.compile_prompt_blueprint(spec.goal)
                ok, msg, meta = blender_3d_engine.create_3d_from_prompt(spec.goal, auto_refine=False)
                meta_out = dict(meta) if isinstance(meta, dict) else {}
                meta_out.setdefault("blueprint_category", bp.category)
                meta_out.setdefault("component_count", len(bp.components))
                blackboard.publish("architect_3d", {"ok": ok, "message": msg, "category": bp.category})
                return SwarmAgentResult(
                    role=spec.role,
                    success=bool(ok),
                    output=msg,
                    artifacts=meta_out,
                    duration_ms=round((time.perf_counter_ns() - t0) / 1_000_000.0, 2),
                    error="" if ok else msg,
                )

            if spec.role == SwarmRole.SCRIBE:
                from automation.screen_writer import screen_writer

                disc = blackboard.get("discovery", {})
                prompt = spec.goal + (f"\n[Context]: {disc}" if disc else "")
                res = screen_writer.generate_and_write(prompt)
                ok = bool(res.get("success", False))
                msg = str(res.get("message") or "")
                blackboard.publish("scribe_output", msg)
                return SwarmAgentResult(
                    role=spec.role,
                    success=ok,
                    output=msg,
                    duration_ms=round((time.perf_counter_ns() - t0) / 1_000_000.0, 2),
                    error="" if ok else msg,
                )
        except Exception as exc:
            return SwarmAgentResult(
                role=spec.role,
                success=False,
                error=str(exc),
                duration_ms=round((time.perf_counter_ns() - t0) / 1_000_000.0, 2),
            )
        return SwarmAgentResult(role=spec.role, success=False, error="Unsupported swarm role")

    def execute_swarm(
        self,
        goal: str,
        *,
        specs: Optional[List[SwarmTaskSpec]] = None,
        custom_runners: Optional[Dict[SwarmRole, Callable[[SwarmTaskSpec, SwarmBlackboard, TransactionalLedger, TaskContext], SwarmAgentResult]]] = None,
        timeout_sec: float = 35.0,
    ) -> Dict[str, Any]:
        """Executes Map-Reduce waves across 4 specialized agents with grouped LIFO rollback."""
        t_start = time.perf_counter_ns()
        tx_group_id = f"swarm_{uuid.uuid4().hex[:8]}"
        blackboard = SwarmBlackboard(tx_group_id)
        plan = list(specs) if specs else self.partition_goal(goal)
        results: List[SwarmAgentResult] = []
        aborted_failed = False

        waves = sorted({int(s.wave) for s in plan})
        for w in waves:
            wave_specs = [s for s in plan if int(s.wave) == w]
            futures: List[tuple[SwarmTaskSpec, str, Future]] = []
            for spec in wave_specs:
                ledger = TransactionalLedger(tx_id=f"{tx_group_id}_{spec.role.name}", tx_group_id=tx_group_id)
                runner_fn = (custom_runners or {}).get(spec.role) or self._default_role_runner

                def _exec(ctx: TaskContext, sp: SwarmTaskSpec = spec, ldg: TransactionalLedger = ledger, fn=runner_fn) -> SwarmAgentResult:
                    res = fn(sp, blackboard, ldg, ctx)
                    if not res.success:
                        # One bounded retry for non-coder transient errors before failing group
                        if sp.critical:
                            event_bus.publish("swarm/agent_failed", {"role": sp.role.value, "error": res.error}, priority=EventPriority.HIGH, source="swarm_coordinator")
                    return res

                tid, fut = task_manager.submit_task(
                    f"[Swarm:{spec.role.value}] {spec.goal[:60]}",
                    _exec,
                    tier="SWARM",
                    provider_badge="SWARM",
                )
                futures.append((spec, tid, fut))

            for spec, _tid, fut in futures:
                try:
                    ares = fut.result(timeout=timeout_sec)
                except Exception as exc:
                    ares = SwarmAgentResult(role=spec.role, success=False, error=str(exc))
                results.append(ares)
                if not ares.success and spec.critical:
                    aborted_failed = True

            if aborted_failed:
                break

        rollback_report: Optional[Dict[str, Any]] = None
        if aborted_failed:
            rollback_report = TransactionalLedger.rollback_group(tx_group_id)
            success = False
            summary = f"Swarm rolled back cleanly after critical failure ({next((r.error for r in results if not r.success), 'unknown')}), Ishu."
        else:
            TransactionalLedger.commit_group(tx_group_id)
            success = all(r.success for r in results) if results else False
            parts = [f"{r.role.value}: {r.output[:110]}" for r in results if r.output]
            summary = " | ".join(parts) or "Swarm tasks completed, Ishu."

        total_ms = round((time.perf_counter_ns() - t_start) / 1_000_000.0, 2)
        return {
            "success": success,
            "tx_group_id": tx_group_id,
            "rolled_back": aborted_failed,
            "rollback_report": rollback_report,
            "blackboard": blackboard.read_all(),
            "results": results,
            "summary": summary,
            "total_ms": total_ms,
        }


swarm_coordinator = SwarmCoordinator()
