"""
Project Ultron OMEGA-SPEC v5.0 - Kahn's Topological Async DAG Executor
Runs `UltronExecutionPlan` nodes in dependency order using Kahn's algorithm,
verifies `expected_postcondition` after each node, and supports bounded replanning
and instant `CancellationToken` barge-in.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from brain.dag_planner import DAGNode, ToolName, UltronExecutionPlan
from config.persona import persona
from core.event_bus import EventPriority, event_bus
from core.state_store import state_store
from core.telemetry import telemetry
from voice.barge_in import CancellationToken

logger = logging.getLogger("Ultron.DAGExecutor")


@dataclass
class NodeExecutionRecord:
    step_id: int
    tool_name: str
    success: bool
    message: str
    postcondition_met: bool
    duration_ms: float


@dataclass
class PlanExecutionReport:
    success: bool
    thought_trace: str
    spoken_response: str
    records: List[NodeExecutionRecord] = field(default_factory=list)
    total_ms: float = 0.0
    aborted: bool = False


class KahnDAGExecutor:
    """Topological async DAG runner with postcondition verification & self-healing retry."""

    def __init__(self, max_workers: int = 4) -> None:
        self._pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="DAGWorker")
        self._tool_handlers: Dict[ToolName, Callable[[Dict[str, Any]], Dict[str, Any]]] = {}

    def register_handler(self, tool_name: ToolName, handler: Callable[[Dict[str, Any]], Dict[str, Any]]) -> None:
        """Registers a deterministic tool handler for a given `ToolName`."""
        self._tool_handlers[tool_name] = handler

    def _ensure_default_handlers(self) -> None:
        if self._tool_handlers:
            return
        try:
            from automation.app_indexer import app_indexer
            from automation.browser_cdp import browser_cdp
            from automation.gui_agent_loop import gui_agent_loop
            from automation.os_controls import os_controls
            from automation.vision_som import vision_som
            from automation.win32_input import win32_input
            from automation.win_uia import win_uia

            self._tool_handlers[ToolName.APP_LAUNCH_OR_FOCUS] = lambda args: app_indexer.launch_or_focus(
                str(args.get("app_name", ""))
            )
            self._tool_handlers[ToolName.BROWSER_OPEN_URL] = lambda args: browser_cdp.open_url(
                str(args.get("url", "")), browser=str(args.get("browser", ""))
            )
            self._tool_handlers[ToolName.BROWSER_SEARCH] = lambda args: browser_cdp.search(
                str(args.get("query", "")), engine=str(args.get("engine", "google")), browser=str(args.get("browser", ""))
            )
            self._tool_handlers[ToolName.BROWSER_YOUTUBE_ACTION] = lambda args: browser_cdp.youtube_action(
                action=str(args.get("action", "search")), query=str(args.get("query", ""))
            )
            self._tool_handlers[ToolName.BROWSER_TAB_CONTROL] = lambda args: browser_cdp.tab_control(
                str(args.get("action", "new_tab"))
            )
            dom_handler = lambda args: browser_cdp.dom_interact(
                action=str(args.get("action", "click")), target=str(args.get("target", ""))
            )
            self._tool_handlers[ToolName.BROWSER_DOM_INTERACT] = dom_handler
            self._tool_handlers[ToolName.BROWSER_DOM_ACTION] = dom_handler
            self._tool_handlers[ToolName.WINDOW_MANAGE] = lambda args: os_controls.manage_window(
                str(args.get("action", "minimize"))
            )

            def _uia_or_live_handler(args: Dict[str, Any]) -> Dict[str, Any]:
                tgt = str(args.get("target", "") or args.get("target_text", ""))
                act = str(args.get("action", "click")).lower()
                txt = str(args.get("text", ""))
                if tgt and act in ("click", "type"):
                    res_live = (
                        vision_som.click_and_write_live_target(tgt, txt)
                        if act == "type" and txt
                        else vision_som.click_live_target(tgt, fallback_on_demand=False)
                    )
                    if res_live.get("success"):
                        return res_live
                return win_uia.click_or_type(action=act, target=tgt, text=txt)

            def _screen_click_handler(args: Dict[str, Any]) -> Dict[str, Any]:
                tgt = str(args.get("target_text", "") or args.get("target", ""))
                wait_s = float(args.get("wait_timeout_sec", 0.0) or 0.0)
                if wait_s > 0.0 and tgt:
                    return vision_som.wait_and_click_target(tgt, timeout_sec=wait_s)
                return vision_som.click_live_target(
                    tgt,
                    x=args.get("x"),
                    y=args.get("y"),
                    button=str(args.get("button", "left")),
                    double=bool(args.get("double", False)),
                )

            def _screen_type_handler(args: Dict[str, Any]) -> Dict[str, Any]:
                tgt = str(args.get("target_text", "") or args.get("target", ""))
                txt = str(args.get("text", ""))
                clear_first = bool(args.get("clear_first", True))
                submit_key = str(args.get("submit_key", "enter"))
                wait_s = float(args.get("wait_timeout_sec", 0.0) or 0.0)
                if wait_s > 0.0 and tgt:
                    return vision_som.wait_and_click_target(
                        tgt,
                        timeout_sec=wait_s,
                        text=txt,
                        clear_first=clear_first,
                        submit_key=submit_key,
                    )
                return vision_som.click_and_write_live_target(
                    tgt,
                    text=txt,
                    clear_first=clear_first,
                    submit_key=submit_key,
                    x=args.get("x"),
                    y=args.get("y"),
                )

            self._tool_handlers[ToolName.UIA_CLICK_OR_TYPE] = _uia_or_live_handler
            self._tool_handlers[ToolName.SCREEN_CLICK_TARGET] = _screen_click_handler
            self._tool_handlers[ToolName.SCREEN_TYPE_TARGET] = _screen_type_handler
            self._tool_handlers[ToolName.GUI_AGENT_RUN] = lambda args: gui_agent_loop.run_task(
                str(args.get("goal", "")),
                max_steps=int(args.get("max_steps", 6)),
            )
            self._tool_handlers[ToolName.VISION_SOM_CLICK] = lambda args: vision_som.click_mark(
                mark_id=int(args.get("mark_id", 1))
            )
            kbd_handler = lambda args: (
                {"success": win32_input.scroll(int(args.get("clicks", -5))), "message": "Scrolled"}
                if str(args.get("mode", "")).lower() == "scroll"
                else win32_input.execute_keyboard(args)
            )
            self._tool_handlers[ToolName.KEYBOARD_HOTKEY_OR_TYPE] = kbd_handler
            self._tool_handlers[ToolName.KEYBOARD_SHORTCUT_OR_TYPE] = kbd_handler
            from automation.screen_writer import screen_writer
            self._tool_handlers[ToolName.SCREEN_WRITE] = lambda args: screen_writer.generate_and_write(
                str(args.get("instruction", "") or args.get("topic", "") or args.get("text", "") or ""),
                target_app=str(args.get("target_app", "") or args.get("app", "") or ""),
                literal_text=str(args["text"]) if "text" in args and "instruction" not in args and "topic" not in args else None,
            )
            self._tool_handlers[ToolName.SYSTEM_MEDIA_OR_VOLUME] = lambda args: os_controls.control_media_or_volume(args)
            self._tool_handlers[ToolName.SCREEN_READ_OR_SUMMARIZE] = lambda args: vision_som.read_and_summarize(
                str(args.get("prompt", "Summarize the screen"))
            )
            self._tool_handlers[ToolName.WAIT_DURATION] = self._handle_wait
            self._tool_handlers[ToolName.WAIT_SECONDS] = self._handle_wait
        except Exception as exc:
            logger.debug("Default automation handler registration deferred: %s", exc)

    @staticmethod
    def _handle_wait(args: Dict[str, Any]) -> Dict[str, Any]:
        sec = min(10.0, max(0.0, float(args.get("seconds", 0.5))))
        time.sleep(sec)
        return {"success": True, "message": f"Waited {sec:.2f}s"}

    @staticmethod
    def topological_sort(nodes: List[DAGNode]) -> List[DAGNode]:
        """Orders `DAGNode`s deterministically using Kahn's algorithm."""
        if not nodes:
            return []
        by_id: Dict[int, DAGNode] = {n.step_id: n for n in nodes}
        in_degree: Dict[int, int] = {n.step_id: 0 for n in nodes}
        adj: Dict[int, List[int]] = {n.step_id: [] for n in nodes}

        for n in nodes:
            for dep in n.depends_on:
                if dep in by_id and dep != n.step_id:
                    adj[dep].append(n.step_id)
                    in_degree[n.step_id] += 1

        q: deque[int] = deque(sorted(sid for sid, deg in in_degree.items() if deg == 0))
        ordered: List[DAGNode] = []
        while q:
            curr = q.popleft()
            ordered.append(by_id[curr])
            for nxt in sorted(adj[curr]):
                in_degree[nxt] -= 1
                if in_degree[nxt] == 0:
                    q.append(nxt)

        if len(ordered) != len(nodes):
            raise ValueError("Cycle detected in DAG plan nodes.")
        return ordered

    @staticmethod
    def _verify_postcondition(node: DAGNode, result: Dict[str, Any]) -> bool:
        if not result.get("success", False):
            return False
        cond = (node.expected_postcondition or "").strip().lower()
        if not cond:
            return True
        if cond.startswith("foreground_exe:"):
            expected_exe = cond.split(":", 1)[1].strip()
            src = str(result.get("source", "")).lower()
            if src in ("registry", "start_menu", "path", "uwp", "alias", "builtin"):
                try:
                    from automation.win32_input import win32_input
                    focused = win32_input.force_foreground_window(expected_exe, timeout_sec=min(2.5, max(0.8, node.timeout_sec * 0.5)))
                    if focused:
                        return True
                except Exception:
                    pass
            actual_exe = str(result.get("foreground_exe", "")).lower()
            if actual_exe:
                return expected_exe in actual_exe or actual_exe in expected_exe
        return True

    async def execute_plan_async(
        self,
        plan: UltronExecutionPlan,
        cancel_token: Optional[CancellationToken] = None,
    ) -> PlanExecutionReport:
        """Executes DAG waves concurrently via Kahn's topological layering with bounded self-healing retry."""
        self._ensure_default_handlers()
        t_start = time.perf_counter_ns()
        ordered = self.topological_sort(plan.dag_nodes)
        records_by_id: Dict[int, NodeExecutionRecord] = {}
        status_by_id: Dict[int, str] = {n.step_id: "PENDING" for n in ordered}

        # Build dependency waves for true parallel side-by-side execution
        by_id: Dict[int, DAGNode] = {n.step_id: n for n in ordered}
        in_degree: Dict[int, int] = {n.step_id: 0 for n in ordered}
        adj: Dict[int, List[int]] = {n.step_id: [] for n in ordered}
        for n in ordered:
            for dep in n.depends_on:
                if dep in by_id and dep != n.step_id:
                    adj[dep].append(n.step_id)
                    in_degree[n.step_id] += 1

        # Sync Ai Hoshino facial expression when active
        if persona.is_anime_mode():
            event_bus.publish("ui/ai_expression", {"expression": "focused", "duration": 3.0}, source="dag_executor")

        state_store.update_brain(
            last_dag_nodes=[{"step_id": n.step_id, "tool": n.tool_name.value, "status": "PENDING"} for n in ordered]
        )

        loop = asyncio.get_running_loop()
        all_ok = True
        wave_ids = sorted(sid for sid, deg in in_degree.items() if deg == 0)
        tx = None
        try:
            from control.transactional_ledger import TransactionalLedger

            tx = TransactionalLedger(tx_id=f"dag_{int(t_start % 1_000_000)}")
        except Exception:
            tx = None

        async def _run_node(node: DAGNode) -> NodeExecutionRecord:
            handler = self._tool_handlers.get(node.tool_name)
            t_node = time.perf_counter_ns()
            res: Dict[str, Any] = {"success": False, "message": f"No handler for {node.tool_name.value}"}
            post_ok = False
            if tx is not None:
                try:
                    tx.snapshot_for_tool(str(node.step_id), node.tool_name.value, node.args)
                except Exception:
                    pass
            for attempt in range(2):  # Bounded self-healing retry
                if handler is None or (cancel_token is not None and cancel_token.is_cancelled):
                    break
                try:
                    res = await asyncio.wait_for(
                        loop.run_in_executor(self._pool, handler, node.args),
                        timeout=node.timeout_sec,
                    )
                    post_ok = self._verify_postcondition(node, res)
                    if res.get("success") and post_ok:
                        break
                except Exception as exc:
                    res = {"success": False, "message": str(exc)}
                if attempt == 0:
                    await asyncio.sleep(0.08)
            node_ms = (time.perf_counter_ns() - t_node) / 1_000_000.0
            ok_node = bool(res.get("success", False) and post_ok)
            return NodeExecutionRecord(
                step_id=node.step_id,
                tool_name=node.tool_name.value,
                success=ok_node,
                message=str(res.get("message", "")),
                postcondition_met=post_ok,
                duration_ms=round(node_ms, 2),
            )

        while wave_ids:
            if cancel_token is not None and cancel_token.is_cancelled:
                if tx is not None:
                    try:
                        tx.rollback()
                    except Exception:
                        pass
                ordered_recs = [records_by_id[n.step_id] for n in ordered if n.step_id in records_by_id]
                return PlanExecutionReport(
                    success=False,
                    thought_trace=plan.thought_trace,
                    spoken_response="Cancelled, Ishu.",
                    records=ordered_recs,
                    total_ms=(time.perf_counter_ns() - t_start) / 1_000_000.0,
                    aborted=True,
                )

            wave_nodes = [by_id[sid] for sid in wave_ids]
            for sid in wave_ids:
                status_by_id[sid] = "RUNNING"

            wave_records = await asyncio.gather(*(_run_node(n) for n in wave_nodes))
            next_wave: List[int] = []
            for rec in wave_records:
                records_by_id[rec.step_id] = rec
                status_by_id[rec.step_id] = "DONE" if rec.success else "FAILED"
                if not rec.success:
                    all_ok = False
                for nxt in sorted(adj[rec.step_id]):
                    in_degree[nxt] -= 1
                    if in_degree[nxt] == 0:
                        next_wave.append(nxt)

            progress_snapshot = [
                {"step_id": n.step_id, "tool": n.tool_name.value, "status": status_by_id.get(n.step_id, "PENDING")}
                for n in ordered
            ]
            state_store.update_brain(last_dag_nodes=progress_snapshot)
            if wave_records:
                event_bus.publish(
                    topic="brain/dag_progress",
                    payload={
                        "step_id": wave_records[-1].step_id,
                        "tool": wave_records[-1].tool_name,
                        "success": all_ok,
                        "nodes": progress_snapshot,
                    },
                    priority=EventPriority.NORMAL,
                    source="dag_executor",
                )
            wave_ids = sorted(next_wave)

        records = [records_by_id[n.step_id] for n in ordered if n.step_id in records_by_id]

        if tx is not None:
            try:
                if all_ok:
                    tx.commit()
                else:
                    tx.rollback()
            except Exception:
                pass

        if persona.is_anime_mode() and all_ok:
            event_bus.publish("ui/ai_expression", {"expression": "happy", "duration": 3.0}, source="dag_executor")

        total_ms = (time.perf_counter_ns() - t_start) / 1_000_000.0
        telemetry.record_ms("dag_execute_ms", total_ms)
        return PlanExecutionReport(
            success=all_ok,
            thought_trace=plan.thought_trace,
            spoken_response=plan.spoken_response,
            records=records,
            total_ms=round(total_ms, 2),
        )

    def execute_plan(
        self,
        plan: UltronExecutionPlan,
        cancel_token: Optional[CancellationToken] = None,
    ) -> PlanExecutionReport:
        """Synchronous convenience wrapper running `execute_plan_async` cleanly."""
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running and running.is_running():
            fut = self._pool.submit(asyncio.run, self.execute_plan_async(plan, cancel_token))
            return fut.result()
        return asyncio.run(self.execute_plan_async(plan, cancel_token))


dag_executor = KahnDAGExecutor()
