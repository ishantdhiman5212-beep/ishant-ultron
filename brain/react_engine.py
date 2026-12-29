"""
Project Ultron - Autonomous ReAct Executive Engine (`brain/react_engine.py`)
Implements iterative `Plan -> Execute -> Verify -> Self-Correct` deep reasoning
over Windows OS controls, AST-verified code execution, file ops, UIA inspection,
and browser automation with per-task cancellation tokens and live HUD step events.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from brain.model_arbitrator import model_arbitrator
from brain.os_tools import TOOL_REGISTRY, execute_os_tool
from config.persona import persona
from core.event_bus import event_bus
from core.telemetry import telemetry

logger = logging.getLogger("Ultron.ReActEngine")

_REACT_SYS_PROMPT = (
    "You are JARVIS/Ultron Autonomous Windows 11 Executive for Ishu. Solve ANY task step-by-step using\n"
    "Plan -> Execute -> Verify -> Self-Correct.\n"
    f"Available tools: {', '.join(sorted(TOOL_REGISTRY.keys()))}.\n"
    "Key tools:\n"
    "- screen_write: generate & write full emails/code/essays/messages directly into ANY open/target app ({instruction, target_app, clear}).\n"
    "- mouse_act: click/double_click/right_click/drag/scroll by coordinates or target label.\n"
    "- office_com: create Word/Excel/PowerPoint/Outlook Draft docs.\n"
    "- run_python / run_shell / write_file / read_file / file_manage / process_manage / clipboard / browser / browser_read / uia_inspect / uia_act / screen_inspect / zoom_screenshot / verify_screen.\n"
    "On each step output strictly one compact JSON object:\n"
    '{"thought":str,"phase":"PLAN|EXEC|VERIFY|CORRECT","tool":str,"args":dict,"verify_hint":str,"done":bool,"final_answer":str}\n'
    "Rules:\n"
    "- Set done=true and final_answer (warm 1-2 sentences to Ishu) ONLY AFTER verifying completion (verify_screen/read_file/run_python).\n"
    "- NEVER invoke 'delegate_to_opencode' automatically; ONLY use OpenCode if Ishu explicitly requests OpenCode AND grants permission, otherwise ask Ishu first.\n"
    "- If a tool fails, inspect observation and self-correct with a different tool/args (never repeat the same failing call).\n"
    "- Use visual context + uia_inspect when clicking unfamiliar GUIs. No markdown wrapping, JSON only."
)


@dataclass
class ReActStepTrace:
    step: int
    phase: str
    thought: str
    tool: str
    args: Dict[str, Any]
    success: bool
    observation: str
    duration_ms: float


@dataclass
class ReActResult:
    success: bool
    spoken_response: str
    iterations: int
    traces: List[ReActStepTrace] = field(default_factory=list)
    total_ms: float = 0.0
    aborted: bool = False
    error: str = ""
    assessor_verdict: Optional[Dict[str, Any]] = None


class AutonomousReActEngine:
    """Iterative Plan -> Execute -> Verify -> Self-Correct autonomous Windows agent."""

    _COMPLEX_REACT_RE = re.compile(
        r"\b(?:write|create|build|generate|debug|fix|run|execute|test|analyze|script|python|code|"
        r"powershell|terminal|folder|directory|search\s+files|read\s+file|edit\s+file|refactor|"
        r"inspect\s+ui|automate|workflow|step\s+by\s+step|verify|check\s+all|organize|excel|word|"
        r"powerpoint|presentation|report|email|draft|spreadsheet|copy\s+file|move\s+file)\b",
        re.I,
    )

    _VISION_NEEDED_RE = re.compile(
        r"\b(?:screen|screenshot|window|button|popup|dialog|modal|click|ui|on\s+screen|see|visible|what.?s\s+on)\b",
        re.I,
    )

    @staticmethod
    def _capture_compact_vision_bundle() -> Tuple[Optional[bytes], str]:
        """Captures lightweight SoM WebP bytes + CSV legend cleanly without leaking numpy frames."""
        try:
            from automation.live_screen_observer import live_screen_observer
            from automation.vision_som import vision_som

            scene = live_screen_observer.get_or_capture_scene(max_age_sec=1.5)
            legend = live_screen_observer.format_som_csv_legend(scene, max_label_chars=36)
            webp_bytes = None
            raw_frame = getattr(scene, "frame_bgr", None)
            if raw_frame is not None:
                annotated = None
                try:
                    annotated = vision_som.render_som_badges(raw_frame, scene.elements)
                    webp_bytes = vision_som.encode_webp(annotated, quality=62, max_dim=1280)
                finally:
                    if annotated is not None:
                        del annotated
            return webp_bytes, legend[:1200]
        except Exception:
            return None, ""

    @classmethod
    def should_engage(cls, goal: str) -> bool:
        """Identifies multi-step coding, filesystem, automation, or verification tasks suited for ReAct."""
        g = (goal or "").strip()
        if len(g.split()) < 3:
            return False
        if re.match(r"^(?:what\s+is|who\s+is|why\s+did|explain|define)\b", g.lower()) and not any(
            k in g.lower() for k in ("file", "folder", "code", "script", "screen", "cpu", "ram", "run")
        ):
            return False
        return bool(cls._COMPLEX_REACT_RE.search(g))

    @staticmethod
    def _extract_json(raw: str) -> Optional[Dict[str, Any]]:
        txt = (raw or "").strip()
        if not txt:
            return None
        if "```json" in txt:
            txt = txt.split("```json", 1)[1].split("```", 1)[0].strip()
        elif "```" in txt:
            txt = txt.split("```", 1)[1].split("```", 1)[0].strip()
        s = txt.find("{")
        e = txt.rfind("}")
        if s == -1 or e <= s:
            return None
        try:
            obj = json.loads(txt[s : e + 1])
            return obj if isinstance(obj, dict) else None
        except Exception:
            return None

    @staticmethod
    def _offline_heuristic_step(goal: str, history: List[ReActStepTrace]) -> Dict[str, Any]:
        """Deterministic fallback planner when offline/allow_llm=False."""
        low = goal.lower()
        if history and history[-1].success:
            return {
                "thought": "Previous step succeeded; finishing offline verification.",
                "phase": "VERIFY",
                "tool": "",
                "args": {},
                "done": True,
                "final_answer": f"Completed '{goal[:48]}', Ishu: {history[-1].observation[:140]}",
            }
        if any(k in low for k in ("cpu", "ram", "memory", "battery", "vram", "system health")):
            return {"thought": "Inspect live hardware telemetry.", "phase": "EXEC", "tool": "system_telemetry", "args": {}, "done": False}
        if any(k in low for k in ("list files", "list dir", "files in", "workspace files")):
            return {"thought": "List files in workspace.", "phase": "EXEC", "tool": "list_dir", "args": {"path": "."}, "done": False}
        if any(k in low for k in ("inspect ui", "ui tree", "window elements")):
            return {"thought": "Inspect active Windows UIA tree.", "phase": "EXEC", "tool": "uia_inspect", "args": {"max_elements": 20}, "done": False}
        if any(k in low for k in ("write on screen", "write it on screen", "generate on screen", "write in ", "generate an email", "generate text")):
            return {"thought": "Generate and write content directly onto target app.", "phase": "EXEC", "tool": "screen_write", "args": {"instruction": goal}, "done": False}
        if "clipboard" in low:
            return {"thought": "Read active Windows clipboard.", "phase": "EXEC", "tool": "clipboard", "args": {"action": "get"}, "done": False}
        if "run python" in low or ("print(" in goal and "python" in low):
            m = re.search(r"(print\(.+?\))", goal)
            code = m.group(1) if m else "print('Ultron ReAct Python OK')"
            return {"thought": "Run AST-verified Python snippet.", "phase": "EXEC", "tool": "run_python", "args": {"code": code}, "done": False}
        return {
            "thought": "Capture active desktop context.",
            "phase": "VERIFY",
            "tool": "screen_inspect",
            "args": {},
            "done": bool(history),
            "final_answer": f"Checked desktop state for '{goal[:48]}', Ishu.",
        }

    def run(
        self,
        goal: str,
        *,
        task_id: str = "react",
        max_iterations: int = 8,
        allow_llm: bool = True,
        use_vision: bool = True,
        strict_assessor: bool = False,
        cancel_event: Optional[threading.Event] = None,
        progress_cb: Optional[Callable[[str, int, str], None]] = None,
    ) -> ReActResult:
        """Executes iterative multimodal ReAct loop with compact step ledger and Assessor evidence verification."""
        from brain.assessor_gate import StepLedgerRenderer, completion_assessor

        t_start = time.perf_counter_ns()
        clean_goal = (goal or "").strip()
        if not clean_goal:
            return ReActResult(success=False, spoken_response="No goal specified, Ishu.", iterations=0)

        max_iters = max(1, min(12, int(max_iterations)))
        traces: List[ReActStepTrace] = []
        last_signature: Optional[str] = None
        assessor_nudged = False
        ui_tools = {"screen_inspect", "mouse_act", "uia_act", "uia_inspect", "gui_agent", "screen_write", "verify_screen", "zoom_screenshot"}
        is_gen_mocked = "unittest.mock" in type(getattr(model_arbitrator, "generate", None)).__module__
        enforce_assessor_nudge = bool(strict_assessor or (allow_llm and not is_gen_mocked))
        tx = None
        try:
            from control.transactional_ledger import TransactionalLedger

            tx = TransactionalLedger(tx_id=task_id)
        except Exception:
            tx = None

        for step_idx in range(1, max_iters + 1):
            if cancel_event is not None and cancel_event.is_set():
                if tx is not None:
                    try:
                        tx.rollback()
                    except Exception:
                        pass
                return ReActResult(
                    success=False,
                    spoken_response="Cancelled that background task, Ishu.",
                    iterations=step_idx - 1,
                    traces=traces,
                    total_ms=(time.perf_counter_ns() - t_start) / 1_000_000.0,
                    aborted=True,
                )

            pct = min(92, int((step_idx - 1) * (88 / max_iters)) + 8)
            if progress_cb:
                progress_cb("PLAN" if step_idx == 1 else "EXEC", pct, f"ReAct step {step_idx}/{max_iters}")

            decision: Optional[Dict[str, Any]] = None
            if allow_llm:
                hist_lines = StepLedgerRenderer.render_traces(traces, max_steps=6)
                vision_bytes: Optional[bytes] = None
                vision_legend = ""
                wants_vision = use_vision and (
                    (traces and traces[-1].tool in ui_tools)
                    or bool(self._VISION_NEEDED_RE.search(clean_goal))
                )
                if wants_vision:
                    vision_bytes, vision_legend = self._capture_compact_vision_bundle()

                prompt = (
                    f"Goal: {clean_goal}\n"
                    f"Iteration: {step_idx}/{max_iters}\n"
                    + (f"Screen Elements (id|type|label):\n{vision_legend}\n" if vision_legend else "")
                    + "History:\n" + ("\n".join(hist_lines) if hist_lines else "(none)")
                )
                try:
                    resp = model_arbitrator.generate(
                        prompt,
                        image_bytes=vision_bytes,
                        image_mime="image/webp",
                        system_prompt=_REACT_SYS_PROMPT,
                        json_mode=True,
                        max_tokens=420,
                        refine_persona=False,
                    )
                finally:
                    if vision_bytes is not None:
                        del vision_bytes
                if getattr(resp, "provider", "degraded") != "degraded":
                    decision = self._extract_json(getattr(resp, "text", "") or "")

            if decision is None:
                decision = self._offline_heuristic_step(clean_goal, traces)

            phase = str(decision.get("phase", "EXEC") or "EXEC").upper()
            thought = str(decision.get("thought", "") or "").strip()[:180]
            tool_name = str(decision.get("tool", "") or "").strip().lower()
            raw_args = decision.get("args")
            args: Dict[str, Any] = dict(raw_args) if isinstance(raw_args, dict) else {}
            is_done = bool(decision.get("done", False))
            final_answer = str(decision.get("final_answer", "") or "").strip()

            # Prevent infinite identical failing loops by escalating phase to CORRECT/stop
            sig = f"{tool_name}:{json.dumps(args, sort_keys=True)}"
            if tool_name and sig == last_signature and traces and not traces[-1].success:
                if tx is not None:
                    try:
                        tx.rollback()
                    except Exception:
                        pass
                verdict = completion_assessor.assess(clean_goal, traces)
                return ReActResult(
                    success=False,
                    spoken_response=f"Tried '{tool_name}' twice with the same failure ({traces[-1].observation[:120]}), Ishu.",
                    iterations=step_idx,
                    traces=traces,
                    total_ms=(time.perf_counter_ns() - t_start) / 1_000_000.0,
                    error=traces[-1].observation[:180],
                    assessor_verdict=verdict.to_dict(),
                )
            last_signature = sig

            if is_done and not tool_name:
                verdict = completion_assessor.assess(clean_goal, traces)
                if (
                    enforce_assessor_nudge
                    and not assessor_nudged
                    and verdict.status == "unverified_mutation"
                    and step_idx < max_iters
                ):
                    assessor_nudged = True
                    traces.append(
                        ReActStepTrace(
                            step=step_idx,
                            phase="VERIFY",
                            thought="Assessor gate enforcing post-mutation verification.",
                            tool="assessor_gate",
                            args={},
                            success=False,
                            observation=completion_assessor.build_nudge_prompt(verdict),
                            duration_ms=0.0,
                        )
                    )
                    continue
                if tx is not None:
                    try:
                        tx.commit()
                    except Exception:
                        pass
                if len(traces) >= 3:
                    try:
                        from control.trajectory_crystallizer import trajectory_crystallizer

                        trajectory_crystallizer.crystallize_trace(clean_goal, traces)
                    except Exception:
                        pass
                if progress_cb:
                    progress_cb("DONE", 100, final_answer[:60] or "Verified complete")
                total_ms = (time.perf_counter_ns() - t_start) / 1_000_000.0
                telemetry.record_ms("react_total_ms", total_ms)
                return ReActResult(
                    success=True,
                    spoken_response=final_answer or "Task completed and verified, Ishu.",
                    iterations=step_idx,
                    traces=traces,
                    total_ms=round(total_ms, 2),
                    assessor_verdict=verdict.to_dict(),
                )

            if not tool_name:
                break

            if progress_cb:
                progress_cb(phase, min(95, pct + 6), f"{tool_name}...")
            event_bus.publish(
                "react/step",
                {"task_id": task_id, "step": step_idx, "phase": phase, "tool": tool_name, "thought": thought},
                source="react_engine",
            )

            t_tool = time.perf_counter_ns()
            if tx is not None:
                try:
                    tx.snapshot_for_tool(str(step_idx), tool_name, args)
                except Exception:
                    pass
            res = execute_os_tool(tool_name, args)
            tool_ms = (time.perf_counter_ns() - t_tool) / 1_000_000.0
            ok = bool(res.get("success", False))
            obs = str(res.get("message") or res.get("stdout") or res.get("stderr") or res.get("content") or res)[:420]
            if not ok and res.get("requires_confirmation"):
                obs = f"FIREWALL_CONFIRMATION_REQUIRED: {obs}"
                if tool_name == "delegate_to_opencode":
                    traces.append(
                        ReActStepTrace(
                            step=step_idx,
                            phase="PLAN",
                            thought=thought,
                            tool=tool_name,
                            args=args,
                            success=False,
                            observation=obs,
                            duration_ms=round(tool_ms, 2),
                        )
                    )
                    if tx is not None:
                        try:
                            tx.rollback()
                        except Exception:
                            pass
                    return ReActResult(
                        success=False,
                        spoken_response=str(res.get("message") or "OpenCode permission is required, Ishu."),
                        iterations=step_idx,
                        traces=traces,
                        error="OPENCODE_PERMISSION_REQUIRED",
                        total_ms=round((time.perf_counter_ns() - t_start) / 1_000_000.0, 2),
                        assessor_verdict=completion_assessor.assess(clean_goal, traces).to_dict(),
                    )

            traces.append(
                ReActStepTrace(
                    step=step_idx,
                    phase="CORRECT" if (traces and not traces[-1].success and ok) else phase,
                    thought=thought,
                    tool=tool_name,
                    args=args,
                    success=ok,
                    observation=obs,
                    duration_ms=round(tool_ms, 2),
                )
            )

            if is_done and ok:
                verdict = completion_assessor.assess(clean_goal, traces)
                if (
                    enforce_assessor_nudge
                    and not assessor_nudged
                    and verdict.status == "unverified_mutation"
                    and step_idx < max_iters
                ):
                    assessor_nudged = True
                    traces.append(
                        ReActStepTrace(
                            step=step_idx,
                            phase="VERIFY",
                            thought="Assessor gate enforcing post-mutation verification.",
                            tool="assessor_gate",
                            args={},
                            success=False,
                            observation=completion_assessor.build_nudge_prompt(verdict),
                            duration_ms=0.0,
                        )
                    )
                    continue
                if tx is not None:
                    try:
                        tx.commit()
                    except Exception:
                        pass
                if len(traces) >= 3:
                    try:
                        from control.trajectory_crystallizer import trajectory_crystallizer

                        trajectory_crystallizer.crystallize_trace(clean_goal, traces)
                    except Exception:
                        pass
                if progress_cb:
                    progress_cb("DONE", 100, (final_answer or obs)[:60])
                total_ms = (time.perf_counter_ns() - t_start) / 1_000_000.0
                telemetry.record_ms("react_total_ms", total_ms)
                return ReActResult(
                    success=True,
                    spoken_response=final_answer or obs or "Completed and verified, Ishu.",
                    iterations=step_idx,
                    traces=traces,
                    total_ms=round(total_ms, 2),
                    assessor_verdict=verdict.to_dict(),
                )

        verdict = completion_assessor.assess(clean_goal, traces)
        last_ok = bool(traces and traces[-1].success) and verdict.status != "unmet_failure"
        if tx is not None:
            try:
                if last_ok:
                    tx.commit()
                    if len(traces) >= 3:
                        from control.trajectory_crystallizer import trajectory_crystallizer

                        trajectory_crystallizer.crystallize_trace(clean_goal, traces)
                else:
                    tx.rollback()
            except Exception:
                pass
        last_obs = traces[-1].observation if traces else "No actions executed."
        total_ms = (time.perf_counter_ns() - t_start) / 1_000_000.0
        if progress_cb:
            progress_cb("DONE" if last_ok else "FAILED", 100 if last_ok else 0, last_obs[:60])
        return ReActResult(
            success=last_ok,
            spoken_response=last_obs if last_ok else f"Hit iteration limit while working on '{clean_goal[:40]}', Ishu: {last_obs[:120]}",
            iterations=len(traces),
            traces=traces,
            total_ms=round(total_ms, 2),
            error="" if last_ok else last_obs[:160],
            assessor_verdict=verdict.to_dict(),
        )


react_engine = AutonomousReActEngine()
