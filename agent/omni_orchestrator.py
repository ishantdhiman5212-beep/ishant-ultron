"""
Project Ultron v4.0 - Master Omni-Orchestrator
Drives the autonomous Observe-Plan-Gate-Act-Verify (O-P-G-A-V) loop across all 4 execution modalities
with deterministic 5-layer security gates, self-healing retries, and episodic memory recall.
"""

import os
import re
import sys
import time
import ctypes
import logging
import threading
from typing import Dict, Any, Optional, Tuple, List
import subprocess

from config.settings import settings
from config.persona import persona
from core.state_machine import state_machine, AgentState
from core.hardware_governor import hardware_governor
from core.storage_janitor import storage_janitor
from core.audit_ledger import audit_ledger
from core.episodic_memory import episodic_memory
from core.event_bus import event_bus
from security.action_firewall import action_firewall, RiskTier
from security.kill_switch import kill_switch
from security.prompt_injection_shield import prompt_injection_shield
from security.privacy_redactor import privacy_redactor
from vision.screen_grabber import screen_grabber
from vision.live_screen_vision import live_screen_vision
from vision.som_grounding import som_grounding
from control.win32_kernel import win32_kernel
from control.uia_bridge import uia_bridge
from control.physical_input import physical_input
from control.laptop_controller import laptop_controller
from agent.schemas import DAGPlan, DAGNode, ExecutionModality, NodeStatus, AgentStepPlan, ActionType, ExecutionResult
from agent.model_router import model_router
from agent.dag_planner import dag_planner
from agent.in_ram_cortex import in_ram_cortex
from agent.personal_assistant import personal_assistant
from audio.tts_ultron_voice import ultron_voice
from brain.cognitive_cortex import InteractionMode, OmegaBrainResponse, omega_cortex
from brain.dag_planner import DAGNode as OmegaDAGNode, ToolName as OmegaToolName, UltronExecutionPlan, dag_planner as omega_dag_planner
from brain.executor import dag_executor as omega_dag_executor
from brain.model_arbitrator import model_arbitrator
from brain.react_engine import react_engine
from brain.reflex_router import reflex_router as omega_reflex_router
from brain.semantic_cache import semantic_cache
from core.state_store import state_store
from core.task_manager import task_manager
from vision_gesture.gesture_controller import gesture_controller_manager
from voice.phonetic_corrector import phonetic_corrector

logger = logging.getLogger("Ultron.OmniOrchestrator")


class OmniOrchestrator:
    """Master autonomous execution controller for Project Ultron v4.0."""

    _3D_CREATE_INTENT_RE = re.compile(
        r"(?:"
        r"\b(?:create|make|build|generate|design|model|sculpt|craft|render|spawn)\b"
        r"[\w\s,'-]{0,60}?"
        r"(?:\b3d(?:\s+(?:model|asset|mesh|object|scene))?\b|\b(?:in|with|using|inside)\s+blender\b)"
        r"|"
        r"\b(?:in|with|using|inside)\s+blender\b"
        r"[\w\s,'-]{0,40}?"
        r"\b(?:create|make|build|generate|design|model|sculpt|craft|render|spawn)\b"
        r")",
        re.IGNORECASE,
    )
    _BLENDER_EDIT_EXPORT_RE = re.compile(
        r"\b(?:export|save\s+as|extrude|bevel|subdivide|subdivision|shade\s+smooth|"
        r"rotate|scale|move|delete|clear\s+scene|undo|redo|refine|"
        r"look\s+(?:more\s+)?real|more\s+realistic|wireframe|edit\s+mode|object\s+mode|sculpt\s+mode|orbit\s+view)\b",
        re.IGNORECASE,
    )
    _OPENCODE_MENTION_RE = re.compile(r"\bopen\s*code\b", re.IGNORECASE)
    _OPENCODE_PERMISSION_GRANT_RE = re.compile(
        r"\b(?:with\s+(?:my\s+)?permission|i\s+(?:give|grant)\s+(?:you\s+)?permission|"
        r"permission\s+granted|i\s+allow|allow\s+open\s*code|you\s+have\s+permission|approved?)\b",
        re.IGNORECASE,
    )

    UNIFIED_TOOL_REGISTRY: Tuple[str, ...] = (
        "shell_exec",
        "file_management",
        "app_launcher",
        "keyboard_mouse_automation",
        "live_screen_vision",
        "live_screen_observer",
        "gui_agent_loop",
        "som_gui_grounding",
        "blender_hybrid_3d",
        "browser_cdp",
        "dynamic_skill_forge",
    )

    def __init__(self) -> None:
        self.max_retries = 3
        self.current_active_goal: str = ""
        self.current_step_title: str = ""
        self.directive_start_time: float = 0.0
        self._is_active: bool = False
        self._active_lock = threading.RLock()
        self._active_workers: int = 0
        self._tls = threading.local()
        self._abort_active_requested: bool = False
        self._stream_abort_event: threading.Event = threading.Event()
        self._copilot_active_entity: Optional[str] = None
        self._pending_confirmation: Optional[Dict[str, Any]] = None
        self._seraphim_events_bound: bool = False

    def _ensure_seraphim_events(self) -> None:
        if self._seraphim_events_bound:
            return
        self._seraphim_events_bound = True
        try:
            event_bus.subscribe("gesture/circle_to_analyze", self._on_circle_to_analyze)
            event_bus.subscribe("gesture/lframe_capture", self._on_circle_to_analyze)
            event_bus.subscribe("sentinel/flick_confirm", self._on_flick_confirm)
            event_bus.subscribe("gesture/stark_voice_trigger", self._on_stark_voice_trigger)
        except Exception:
            pass

    def _on_stark_voice_trigger(self, event: Any) -> None:
        payload = event.payload if hasattr(event, "payload") else event
        cursor_xy = payload.get("cursor_xy") if isinstance(payload, dict) else None
        try:
            event_bus.publish(
                "ui/hud_banner",
                {"msg": f"ULTRON // STARK VOICE READY @ {cursor_xy or 'DESKTOP'}"},
                source="orchestrator",
            )
            event_bus.publish("audio/wake_triggered", {"source": "stark_radial_gesture"}, priority=EventPriority.HIGH, source="orchestrator")
        except Exception:
            pass

    def _on_circle_to_analyze(self, event: Any) -> None:
        payload = event.payload if hasattr(event, "payload") else event
        if not isinstance(payload, dict) or not payload.get("bbox"):
            return
        bbox = tuple(int(v) for v in payload["bbox"])
        try:
            from core.state_store import state_store
            from vision_gesture.deictic_resolver import deictic_resolver

            reg = deictic_resolver.resolve_region_bbox(bbox)
            ocr_txt = str(reg.get("ocr_text") or "").strip()
            uia_name = str(((reg.get("uia_element") or {}).get("name")) or "").strip()
            board = {"circle_lasso_bbox": bbox}
            if ocr_txt:
                board["circle_lasso_ocr"] = ocr_txt
            state_store.update_brain(swarm_blackboard=board)
            if ocr_txt or uia_name:
                summary = f"Lasso: {ocr_txt[:90]}" if ocr_txt else f"Lasso target: {uia_name[:60]}"
                state_store.update_desktop(under_cursor_element=summary)
            low_ocr = ocr_txt.lower()
            if ocr_txt and any(tok in low_ocr for tok in ("error", "exception", "traceback", "failed")):
                if getattr(state_store.snapshot().brain, "staged_proactive_action", None) is None:
                    state_store.update_brain(
                        staged_proactive_action={
                            "source": "gesture_region_ocr",
                            "summary": ocr_txt[:120],
                            "action_prompt": f"Explain and fix the error shown in this captured screen region: {ocr_txt[:400]}",
                        }
                    )
            event_bus.publish(
                "ui/hud_banner",
                {"msg": f"CIRCLE_TO_ANALYZE {bbox}" + (f" [{ocr_txt[:42]}]" if ocr_txt else "")},
                source="orchestrator",
            )
        except Exception:
            pass

    def _on_flick_confirm(self, event: Any) -> None:
        staged = getattr(state_store.snapshot().brain, "staged_proactive_action", None)
        if not isinstance(staged, dict) or not staged.get("action_prompt"):
            return
        state_store.update_brain(staged_proactive_action=None)
        prompt = str(staged["action_prompt"])
        task_manager.submit_task(f"[FlickConfirm] {prompt[:52]}", lambda _ctx: self.execute_directive(prompt), tier="SWARM")

    def _handle_opencode_directive(self, user_instruction: str) -> Optional[ExecutionResult]:
        """Enforces explicit user-request + explicit-permission gating around OpenCode CLI execution."""
        from agent.opencode_bridge import opencode_bridge
        from brain.os_tools import execute_os_tool

        raw = (user_instruction or "").strip()
        low = raw.lower().rstrip(".!?,")
        if not low:
            return None

        # 1. Resolve pending OpenCode confirmation first (unless a newer Co-Pilot confirmation is active)
        pending = getattr(state_store.snapshot().brain, "pending_opencode_request", None)
        if isinstance(pending, dict) and pending.get("prompt"):
            age_sec = time.time() - float(pending.get("created_at", 0.0) or 0.0)
            copilot_pending = getattr(self, "_pending_confirmation", None)
            copilot_newer = (
                isinstance(copilot_pending, dict)
                and (time.time() - float(copilot_pending.get("created_at", 0.0) or 0.0)) < 120.0
                and float(copilot_pending.get("created_at", 0.0) or 0.0) >= float(pending.get("created_at", 0.0) or 0.0)
            )
            if age_sec > 180.0:
                state_store.update_brain(pending_opencode_request=None)
            elif copilot_newer and not self._OPENCODE_MENTION_RE.search(low):
                return None
            elif re.match(
                r"^(?:yes|yeah|yep|allow(?:\s+open\s*code)?|grant(?:\s+permission)?|give\s+permission|"
                r"approve|approved|go\s+ahead|do\s+it|run(?:\s+open\s*code)?|sure|ok|okay)$",
                low,
            ):
                state_store.update_brain(pending_opencode_request=None)
                res = execute_os_tool(
                    "delegate_to_opencode",
                    {
                        "prompt": str(pending["prompt"]),
                        "cwd": pending.get("cwd") or str(settings.WORKSPACE_DIR),
                        "files": list(pending.get("files") or []),
                        "session_id": pending.get("session_id"),
                        "approved": True,
                    },
                )
                reply = str(
                    res.get("message")
                    or ("OpenCode completed your task cleanly, Ishu." if res.get("success") else "OpenCode execution failed, Ishu.")
                )
                event_bus.publish_sync("ui/dialogue_update", {"user": raw, "ultron": reply}, source="orchestrator")
                ultron_voice.speak(reply, block=False)
                return ExecutionResult(
                    success=bool(res.get("success", False)),
                    message=reply,
                    error=str(res.get("error") or ""),
                )
            elif re.match(
                r"^(?:no|nope|nah|deny|cancel|reject|stop|don'?t(?:\s+use\s+open\s*code)?)$",
                low,
            ):
                state_store.update_brain(pending_opencode_request=None)
                opencode_bridge.revoke_permission()
                reply = "Understood, Ishu. Cancelled OpenCode—I will only run it when you permit it."
                event_bus.publish_sync("ui/dialogue_update", {"user": raw, "ultron": reply}, source="orchestrator")
                ultron_voice.speak(reply, block=False)
                return ExecutionResult(success=True, message=reply)

        if not self._OPENCODE_MENTION_RE.search(low):
            return None

        # 2. Pure connection / status check ("is opencode connected", "check opencode status")
        is_status_query = bool(
            re.search(
                r"\b(?:connected|connect|available|ready|installed|status|version|working)\b",
                low,
            )
            and not re.search(r"\b(?:to\s+(?:write|build|create|fix|refactor|edit|generate|make|run|test)|on\s+)\b", low)
        )
        if is_status_query:
            exe = opencode_bridge.find_executable()
            srv = opencode_bridge.is_server_alive()
            if exe or srv:
                reply = (
                    f"Yes, OpenCode is connected ({exe or 'HTTP attach server'}), Ishu. "
                    "I will only invoke it when you explicitly ask for OpenCode and grant permission."
                )
                ok = True
            else:
                reply = "OpenCode CLI was not detected on this system, Ishu."
                ok = False
            event_bus.publish_sync("ui/dialogue_update", {"user": raw, "ultron": reply}, source="orchestrator")
            ultron_voice.speak(reply, block=False)
            return ExecutionResult(success=ok, message=reply)

        # 3. Standalone permission phrase ("I allow opencode" without task)
        clean_task = self._OPENCODE_PERMISSION_GRANT_RE.sub("", raw).strip(" ,.-")
        clean_task = re.sub(
            r"^(?:please\s+)?(?:use|ask|tell|run|launch)\s+open\s*code(?:\s+to)?\s*",
            "",
            clean_task,
            flags=re.IGNORECASE,
        ).strip()
        clean_task = re.sub(r"^(?:to|for)\s+", "", clean_task, flags=re.IGNORECASE).strip()
        if not clean_task or self._OPENCODE_MENTION_RE.sub("", clean_task).strip() == "":
            reply = "Got it, Ishu. OpenCode stays permission-gated—tell me the coding task and say allow OpenCode when you want me to run it."
            event_bus.publish_sync("ui/dialogue_update", {"user": raw, "ultron": reply}, source="orchestrator")
            ultron_voice.speak(reply, block=False)
            return ExecutionResult(success=True, message=reply)

        # 4. Execute immediately ONLY if permission was explicitly granted in this same request; otherwise ask permission!
        if self._OPENCODE_PERMISSION_GRANT_RE.search(low):
            res = execute_os_tool(
                "delegate_to_opencode",
                {"prompt": clean_task, "cwd": str(settings.WORKSPACE_DIR), "approved": True},
            )
            reply = str(
                res.get("message")
                or ("OpenCode finished the task cleanly, Ishu." if res.get("success") else "OpenCode failed to complete the task.")
            )
            event_bus.publish_sync("ui/dialogue_update", {"user": raw, "ultron": reply}, source="orchestrator")
            ultron_voice.speak(reply, block=False)
            return ExecutionResult(
                success=bool(res.get("success", False)),
                message=reply,
                error=str(res.get("error") or ""),
            )

        if not opencode_bridge.is_available(check_server=True):
            reply = "OpenCode CLI is not installed or available right now, Ishu."
            event_bus.publish_sync("ui/dialogue_update", {"user": raw, "ultron": reply}, source="orchestrator")
            ultron_voice.speak(reply, block=False)
            return ExecutionResult(success=False, message=reply, error="OPENCODE_UNAVAILABLE")

        state_store.update_brain(
            pending_opencode_request={
                "prompt": clean_task,
                "cwd": str(settings.WORKSPACE_DIR),
                "files": [],
                "created_at": time.time(),
            }
        )
        reply = (
            f"OpenCode CLI is connected, Ishu. Do I have your permission to use OpenCode for '{clean_task[:90]}'? "
            "Say 'yes' or 'allow OpenCode' to proceed, or 'no' to cancel."
        )
        event_bus.publish_sync("ui/dialogue_update", {"user": raw, "ultron": reply}, source="orchestrator")
        ultron_voice.speak(reply, block=False)
        return ExecutionResult(success=True, message=reply)

    @staticmethod
    def _should_route_swarm(user_instruction: str) -> bool:
        """Detects compound multi-domain tasks joining >=2 distinct roles for SwarmCoordinator."""
        low = (user_instruction or "").lower()
        if not re.search(r"\b(?:and\s+then|and|then|,)\b", low):
            return False
        # Preserve legacy notepad/chrome/blender/folder single-path integration tests
        if any(k in low for k in ("use chrome", "notepad", "folder", "screenshot")):
            return False
        from brain.swarm_coordinator import swarm_coordinator, SwarmRole

        specs = swarm_coordinator.partition_goal(user_instruction)
        synth_roles = {s.role for s in specs if s.role != SwarmRole.EXPLORER}
        return len(synth_roles) >= 2

    def get_tool_registry(self, persona_name: Optional[str] = None) -> Tuple[str, ...]:
        """Returns identical full computer-control tool capabilities for both Ultron and Ai (Oshi no Ko)."""
        _ = persona_name or persona.active_persona
        return self.UNIFIED_TOOL_REGISTRY

    def is_busy(self) -> bool:
        """Returns True if one or more directives are currently executing."""
        with self._active_lock:
            return self._active_workers > 0 or self._is_active or task_manager.active_count() > 0 or state_machine.current_state in (AgentState.THINKING, AgentState.ACTING)

    def submit_directive_async(self, user_instruction: str, origin_source: str = "voice_stt"):
        """Dispatches a directive onto the parallel TaskManager worker pool for side-by-side execution."""
        def _runner(ctx):
            self._tls.task_ctx = ctx
            try:
                return self.execute_directive(user_instruction, origin_source=origin_source)
            finally:
                self._tls.task_ctx = None

        return task_manager.submit_task(user_instruction, _runner, origin_source=origin_source, tier="REACT" if react_engine.should_engage(user_instruction) else "EXEC")

    def execute_react_goal(self, user_instruction: str, *, allow_llm: bool = True, max_iterations: int = 6) -> ExecutionResult:
        """Runs an autonomous ReAct (Plan->Execute->Verify->Self-Correct) executive cycle."""
        t0 = time.perf_counter()
        ctx = getattr(self._tls, "task_ctx", None)
        state_machine.transition_to(AgentState.THINKING, reason="ReAct OS executive reasoning")
        res = react_engine.run(
            user_instruction,
            task_id=ctx.task_id if ctx else "react",
            max_iterations=max_iterations,
            allow_llm=allow_llm,
            cancel_event=ctx.cancel_event if ctx else None,
            progress_cb=(lambda ph, pct, lbl: ctx.update(phase=ph, progress=pct, step_label=lbl)) if ctx else None,
        )
        spoken = (res.spoken_response or "").strip() or "Task completed, Ishu."
        role_tag = "AI" if persona.is_anime_mode() else "CORE"
        in_ram_cortex.record_interaction("USER", user_instruction)
        in_ram_cortex.record_interaction(role_tag, spoken)
        omega_cortex.record_executed_action(f"react({res.iterations}): {spoken}")
        event_bus.publish_sync("ui/dialogue_update", {"user": user_instruction, "ultron": spoken}, source="orchestrator")
        ultron_voice.speak(spoken, block=False)
        return ExecutionResult(success=res.success, message=spoken, error=res.error, duration_ms=(time.perf_counter() - t0) * 1000.0)

    def abort_active_directive(self) -> None:
        """Instantly terminates ongoing directive execution, parallel tasks, and halts speech playback."""
        self._abort_active_requested = True
        self._stream_abort_event.set()
        task_manager.cancel_all()
        state_machine.request_abort("Directive aborted by operator vocal command")
        ultron_voice.stop_playback_instant()

    def interrupt_speech_turn(self) -> None:
        """Cancels ongoing conversational LLM/TTS turn cleanly for natural barge-in without stopping background tasks."""
        self._stream_abort_event.set()
        try:
            from voice.barge_in import barge_in_controller
            barge_in_controller.trigger_barge_in("speech_barge_in")
        except Exception:
            pass
        ultron_voice.stop_playback_instant()

    def get_active_status(self) -> Dict[str, Any]:
        """Provides real-time execution status telemetry."""
        elapsed = (time.time() - self.directive_start_time) if self.directive_start_time else 0.0
        return {
            "is_active": self._is_active,
            "goal": self.current_active_goal or "Active directive",
            "step": self.current_step_title or "Processing neural matrices",
            "elapsed_sec": max(0.0, elapsed),
            "state": state_machine.current_state.value if hasattr(state_machine.current_state, "value") else str(state_machine.current_state)
        }

    @staticmethod
    def _is_conversational_directive(text: str) -> bool:
        """Determines if instruction is pure conversational QA via canonical DAGPlanner rules."""
        return dag_planner.is_conversational_intent(text)

    def _try_execute_omega_pipeline(self, user_instruction: str) -> Optional[ExecutionResult]:
        """
        OMEGA-CORTEX v7.0 Unified Cognitive Execution Pipeline:
          1. Strict 1-3 word atomic reflex fast-path (<1ms)
          2. Sub-1ms LRU + SQLite WAL Semantic Intent Cache (<0.5ms)
          3. Fast deterministic compound multi-step DAG (zero-latency offline chaining)
          4. Unified `OmegaCortex` AI Brain (`chat_only`, `action_only`, `chat_and_action`)
        Preserves specialized legacy Co-Pilot/Blender/Mouse/Filesystem routes cleanly.
        """
        t0 = time.perf_counter()
        raw_full = (user_instruction or "").strip()
        low = raw_full.lower()
        if not low:
            return None

        # Preserve specialized legacy Cognitive Co-Pilot, Blender 3D, Mouse, In-App, and Filesystem routes
        legacy_exclusions = (
            "blender", "vscode", "vs code", "unreal", "lofi music", "tutorials for it",
            "do the same for", "coding mode", "3d studio", "clean up my screen",
            "clear my desktop", "create folder", "create file", "screenshot", "daily briefing",
            "i might ", "maybe i ", "perhaps ", "thinking about ",
            "click on", "click the", "double click", "right click", "move mouse", "move cursor",
            "in notepad", "use chrome", "list files", "show desktop files",
            "battery", "pc health", "system health", "hardware health", "ip address",
            "clipboard", "what time", "current time", "what is the date", "today's date",
            "close it", "open it", "save it", "opencode", "open code",
        )
        if any(ex in low for ex in legacy_exclusions) or self._3D_CREATE_INTENT_RE.search(low):
            return None
        if re.match(r"^(?:calculate|compute|evaluate|solve)\b", low) and "calculator" not in low:
            return None
        if re.search(r"\b(?:type|write)\b", low) and "tab" not in low and "youtube" not in low:
            return None
        if self._pending_confirmation and (time.time() - float(self._pending_confirmation.get("created_at", 0.0))) < 120.0:
            return None

        # 1. Strict 1-3 Word Atomic Reflex Fast-Path (<1ms)
        reflex = omega_reflex_router.route_atomic(raw_full)
        if reflex is not None:
            if reflex.intent == "persona_switch":
                target_p = str((reflex.args or {}).get("persona", "ultron"))
                new_p = persona.set_persona(target_p)
                ultron_voice.set_persona(new_p)
                event_bus.publish("ui/persona_switched", {"persona": new_p}, source="orchestrator")
                reply = persona.get_response("switch_to_girl" if new_p == "anime_girl" else "switch_to_ultron")
                event_bus.publish_sync("ui/dialogue_update", {"user": raw_full, "ultron": reply}, source="orchestrator")
                ultron_voice.speak(reply, block=False)
                return ExecutionResult(success=True, message=reply, duration_ms=(time.perf_counter() - t0) * 1000.0)

            if reflex.tool_name in {t.value for t in OmegaToolName}:
                if reflex.intent == "app_launch":
                    app_target = str((reflex.args or {}).get("app_name", ""))
                    try:
                        from automation.app_indexer import app_indexer
                        if app_indexer.resolve(app_target) is None and not app_target.lower().startswith("notepad"):
                            return None
                    except Exception:
                        return None

                state_machine.transition_to(AgentState.ACTING, reason=f"Atomic reflex: {reflex.intent}")
                plan = omega_dag_planner.compile(raw_full, allow_llm=False)
                report = omega_dag_executor.execute_plan(plan)
                msg = plan.spoken_response or (report.records[-1].message if report.records else "Done, Ishu.")
                omega_cortex.record_executed_action(f"{reflex.intent}: {msg}")
                event_bus.publish_sync("ui/dialogue_update", {"user": raw_full, "ultron": msg}, source="orchestrator")
                ultron_voice.speak(msg, block=False)
                return ExecutionResult(
                    success=report.success,
                    message=msg,
                    duration_ms=(time.perf_counter() - t0) * 1000.0,
                )

        # 2. Sub-1ms Semantic Intent Cache Lookup (only matches repeatable action_only plans)
        cached_payload = semantic_cache.lookup(raw_full, persona_mode=persona.active_persona)
        if cached_payload is not None:
            brain_cached = OmegaBrainResponse.model_validate(cached_payload)
            return self._execute_omega_brain_response(raw_full, brain_cached, t0)

        # 3. Fast Instant In-RAM Fact Lookup for short pure-QA queries (<0.5ms)
        if dag_planner.is_conversational_intent(raw_full):
            fast_ans = in_ram_cortex.lookup_fast_path(raw_full, is_anime=persona.is_anime_mode())
            if fast_ans:
                role_tag = "AI" if persona.is_anime_mode() else "CORE"
                in_ram_cortex.record_interaction("USER", raw_full)
                in_ram_cortex.record_interaction(role_tag, fast_ans)
                event_bus.publish_sync("ui/dialogue_update", {"user": raw_full, "ultron": fast_ans}, source="orchestrator")
                ultron_voice.speak(fast_ans, block=False)
                return ExecutionResult(success=True, message=fast_ans, duration_ms=(time.perf_counter() - t0) * 1000.0)

        # 4. Compound Multi-Step Deterministic Fast-Path (browser/app/tab chains with >=2 clear nodes)
        has_compound = any(tok in low for tok in (" then ", " and then ", " after that ", ",")) or (
            " and " in low and any(b in low for b in ("chrome", "youtube", "google", "tab", "http", "search", "steam", "in it", "click "))
        )
        # Polite conversational questions ("Can you open Microsoft Edge and that YouTube in it") go through OmegaCortex AI Brain!
        is_polite_question = bool(re.match(r"^(?:can|could|would|will)\s+you\b", low)) or raw_full.endswith("?")
        if has_compound and not is_polite_question and not re.search(r"^(?:why|how|what|who|when|where)\b", low):
            plan = omega_dag_planner.compile(raw_full, allow_llm=False)
            if len(plan.dag_nodes) >= 2:
                logger.info(
                    "Executing OMEGA Compound DAG (%d nodes) for '%s': %s",
                    len(plan.dag_nodes),
                    raw_full,
                    [n.tool_name.value for n in plan.dag_nodes],
                )
                state_machine.transition_to(AgentState.ACTING, reason=f"Executing {len(plan.dag_nodes)}-step OMEGA DAG")
                report = omega_dag_executor.execute_plan(plan)
                step_msgs = "; ".join(r.message for r in report.records if r.message)
                spoken = plan.spoken_response or "All steps completed, Ishu."
                full_msg = f"{spoken} ({step_msgs})" if step_msgs else spoken
                omega_cortex.record_executed_action(f"compound_dag: {full_msg}")
                event_bus.publish_sync("ui/dialogue_update", {"user": raw_full, "ultron": full_msg}, source="orchestrator")
                ultron_voice.speak(spoken, block=False)
                return ExecutionResult(
                    success=report.success,
                    message=full_msg,
                    duration_ms=(time.perf_counter() - t0) * 1000.0,
                )

        if self._should_route_to_copilot(raw_full):
            return None

        # 5. Unified Non-Destructive Omega-Cortex Streaming AI Brain + Speculative Wave-0 Execution
        state_machine.transition_to(AgentState.THINKING, reason="Omega-Cortex streaming reasoning")
        abort_evt = threading.Event()
        self._stream_abort_event = abort_evt
        speculative_futures: Dict[int, Any] = {}
        stream_sess_holder: Dict[str, Any] = {"sess": None}

        # Timestamp-aligned Deictic Spatial Co-Reference grounding (-85ms motor-vocal offset)
        cortex_input = raw_full
        try:
            from vision_gesture.deictic_resolver import deictic_resolver

            deictic = deictic_resolver.resolve_for_utterance(raw_full)
            if deictic is not None:
                uia_el = deictic.get("uia_element") or {}
                el_name = str(uia_el.get("name") or "").strip()
                if el_name:
                    cortex_input = f"{raw_full} [deictic_target='{el_name}' @ ({deictic['cursor_x']},{deictic['cursor_y']})]"
                reg_ocr = str(((deictic.get("region_capture") or {}).get("ocr_text")) or "").strip()
                if reg_ocr:
                    cortex_input = f"{cortex_input} [circled_ocr='{reg_ocr[:260]}']"
        except Exception:
            pass

        def _on_early_clause(clause: str) -> None:
            if abort_evt.is_set() or state_machine.is_aborted():
                return
            try:
                sess = stream_sess_holder["sess"]
                if sess is None:
                    sess = ultron_voice.begin_stream_session()
                    stream_sess_holder["sess"] = sess
                sess.push(clause)
            except Exception:
                pass

        def _on_wave0_speculative(node_dict: Dict[str, Any]) -> None:
            if abort_evt.is_set() or state_machine.is_aborted():
                return
            try:
                sid = int(node_dict.get("step_id", 0) or 0)
                tname = str(node_dict.get("tool_name") or node_dict.get("tool") or "").strip().lower()
                args = dict(node_dict.get("args") or {})
                from brain.os_tools import execute_os_tool

                state_store.update_brain(speculative_wave_active=True)

                def _spec_run(tctx: Any) -> Dict[str, Any]:
                    if abort_evt.is_set() or tctx.cancel_event.is_set():
                        return {"success": False, "aborted": True, "message": "Speculative task cancelled"}
                    return execute_os_tool(tname, args)

                tid, fut = task_manager.submit_task(f"Wave0:{tname}", _spec_run, origin_source="speculative_wave0", tier="EXEC")
                speculative_futures[sid] = (tid, fut)
            except Exception as exc:
                logger.debug("Speculative wave-0 dispatch skipped: %s", exc)

        brain_res = omega_cortex.think_streaming(
            cortex_input,
            on_clause=_on_early_clause,
            on_wave0_node=_on_wave0_speculative,
            cancel_event=abort_evt,
            allow_llm=True,
            use_cache=True,
            allow_reflex=False,
        )
        if abort_evt.is_set():
            for tid, _fut in speculative_futures.values():
                task_manager.cancel_task(tid)
            if stream_sess_holder["sess"] is not None:
                ultron_voice.stop_playback_instant()
            state_store.update_brain(speculative_wave_active=False)
            return ExecutionResult(success=False, message="Interrupted by operator", error="ABORT_TRIPPED")
        if brain_res.source == "offline_chat":
            for tid, _fut in speculative_futures.values():
                task_manager.cancel_task(tid)
            state_store.update_brain(speculative_wave_active=False)
            return None
        return self._execute_omega_brain_response(
            raw_full,
            brain_res,
            t0,
            stream_session=stream_sess_holder["sess"],
            speculative_futures=speculative_futures,
        )

    def _execute_omega_brain_response(
        self,
        raw_full: str,
        brain_res: OmegaBrainResponse,
        t0: float,
        *,
        stream_session: Optional[Any] = None,
        speculative_futures: Optional[Dict[int, Any]] = None,
    ) -> ExecutionResult:
        """Executes a validated `OmegaBrainResponse` (`chat_only`, `action_only`, or `chat_and_action`)."""
        role_tag = "AI" if persona.is_anime_mode() else "CORE"
        spoken = (brain_res.spoken_response or "").strip() or "Got it, Ishu."
        spec_map = speculative_futures or {}

        if brain_res.interaction_mode == InteractionMode.CHAT_ONLY or not brain_res.dag_nodes:
            in_ram_cortex.record_interaction("USER", raw_full)
            in_ram_cortex.record_interaction(role_tag, spoken)
            event_bus.publish_sync("ui/dialogue_update", {"user": raw_full, "ultron": spoken}, source="orchestrator")
            if stream_session is not None:
                stream_session.finish(block=False)
            else:
                ultron_voice.speak(spoken, block=False)
            state_store.update_brain(speculative_wave_active=False)
            return ExecutionResult(
                success=True,
                message=spoken,
                duration_ms=(time.perf_counter() - t0) * 1000.0,
            )

        remaining_nodes = []
        spec_msgs: List[str] = []
        for n in brain_res.dag_nodes:
            if n.step_id in spec_map:
                _tid, fut = spec_map[n.step_id]
                try:
                    s_res = fut.result(timeout=4.0)
                    if isinstance(s_res, dict) and s_res.get("message"):
                        spec_msgs.append(str(s_res["message"]))
                    continue
                except Exception:
                    pass
            remaining_nodes.append(
                OmegaDAGNode(
                    step_id=n.step_id,
                    tool_name=OmegaToolName(n.tool_name),
                    args=dict(n.args),
                    depends_on=list(n.depends_on),
                    expected_postcondition=n.expected_postcondition,
                    timeout_sec=n.timeout_sec,
                )
            )

        report_ok = True
        step_msgs = "; ".join(spec_msgs)
        if remaining_nodes:
            plan = UltronExecutionPlan(
                thought_trace=brain_res.internal_reasoning,
                spoken_response=spoken,
                dag_nodes=remaining_nodes,
            )
            state_machine.transition_to(
                AgentState.ACTING,
                reason=f"Omega-Cortex {brain_res.interaction_mode.value} ({len(remaining_nodes)} nodes)",
            )
            report = omega_dag_executor.execute_plan(plan)
            report_ok = report.success
            rem_msgs = "; ".join(r.message for r in report.records if r.message)
            step_msgs = "; ".join(p for p in (step_msgs, rem_msgs) if p)

        state_store.update_brain(speculative_wave_active=False)
        full_msg = spoken if report_ok else (f"{spoken} ({step_msgs})" if step_msgs else spoken)
        omega_cortex.record_executed_action(f"{brain_res.interaction_mode.value}: {step_msgs or spoken}")
        in_ram_cortex.record_interaction("USER", raw_full)
        in_ram_cortex.record_interaction(role_tag, full_msg)
        event_bus.publish_sync("ui/dialogue_update", {"user": raw_full, "ultron": full_msg}, source="orchestrator")
        if stream_session is not None:
            stream_session.finish(block=False)
        else:
            ultron_voice.speak(spoken, block=False)
        return ExecutionResult(
            success=report_ok,
            message=full_msg,
            duration_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def execute_directive(self, user_instruction: str, origin_source: str = "voice_stt") -> ExecutionResult:
        """
        Executes an end-to-end user directive:
        1. Validates goal origin against Prompt Injection Shield
        2. Fast-paths conversational QA directly to Omni-Brain (<1.5s)
        3. Decomposes multi-app tasks into hierarchical DAG plan
        4. Executes nodes sequentially across modalities with O-P-G-A-V loop
        5. Trims memory and persists results
        """
        t_start = time.perf_counter()
        logger.info("=== Commencing Directive Execution: '%s' (Origin: %s) ===", user_instruction, origin_source)
        with self._active_lock:
            self._active_workers += 1
            self.current_active_goal = user_instruction
            self.directive_start_time = time.time()
            self._is_active = True
            self._abort_active_requested = False
        if state_machine.is_aborted():
            state_machine.reset_abort()

        own_ctx = getattr(self._tls, "task_ctx", None) is None
        task_ctx = task_manager.create_task_record(user_instruction, origin_source=origin_source) if own_ctx else getattr(self._tls, "task_ctx")
        if own_ctx:
            self._tls.task_ctx = task_ctx

        result_obj: Optional[ExecutionResult] = None
        try:
            # 1. Goal Origin Authentication
            if not prompt_injection_shield.validate_goal_origin(origin_source):
                err_msg = f"Rejected directive: Unauthorized origin '{origin_source}'"
                return ExecutionResult(success=False, message=err_msg, error=err_msg)

            # 1.0 Heal STT phonetic typos before any intent matching ("crome"->"chrome", "serach"->"search", "yutube"->"youtube")
            user_instruction = phonetic_corrector.heal(user_instruction)

            # 1a. Live Affective Sentiment Update
            try:
                from agent.emotion_engine import emotion_engine
                emotion_engine.analyze_user_input(user_instruction, is_anime=persona.is_anime_mode())
            except Exception:
                pass

            # 1a2. Live Camera Hand-Gesture Control & Device Selection Voice Toggles (<2ms)
            t_gest = user_instruction.strip().lower().rstrip(".?!,")
            if any(p in t_gest for p in (
                "use laptop camera", "switch to laptop camera", "laptop camera only",
                "use phone camera", "switch to phone camera", "list cameras", "which camera",
            )):
                cams = gesture_controller_manager.list_cameras(force_refresh=True)
                if "list camera" in t_gest or "which camera" in t_gest:
                    cur = gesture_controller_manager.get_camera_selection()
                    names = ", ".join(c["label"] for c in cams) or "none found"
                    reply = f"Current gesture camera is {cur.get('name')}. Available cameras: {names}."
                elif "phone camera" in t_gest:
                    phones = [c for c in cams if c.get("is_virtual_or_phone")]
                    if phones:
                        info = gesture_controller_manager.set_camera(f"idx:{phones[0]['index']}", restart_if_running=True)
                        reply = f"Switched hand-gesture camera to {info.get('name')}, Ishu."
                    else:
                        reply = "No phone or virtual camera is currently detected, Ishu."
                else:
                    info = gesture_controller_manager.set_camera("auto_laptop", restart_if_running=True)
                    reply = f"Hand-gesture camera locked to laptop camera {info.get('name')}, Ishu."
                event_bus.publish_sync("ui/dialogue_update", {"user": user_instruction, "ultron": reply}, source="orchestrator")
                ultron_voice.speak(reply, block=False)
                return ExecutionResult(success=True, message=reply)
            if any(p in t_gest for p in (
                "turn on hand gesture", "enable hand gesture", "enable camera control",
                "start hand gesture", "hand gesture on", "hand gestures on",
            )):
                ok = gesture_controller_manager.start()
                cam_info = gesture_controller_manager.get_camera_selection()
                if ok:
                    reply = (
                        f"Hand gestures are active on {cam_info.get('name')}, Ishu! Point to move, pinch to click, and swipe to switch tabs."
                        if persona.is_anime_mode()
                        else f"Spatial hand-gesture control activated on {cam_info.get('name')}, Ishu."
                    )
                else:
                    reply = "No physical laptop camera was found for hand gestures, Ishu (phone camera skipped)."
                event_bus.publish_sync("ui/dialogue_update", {"user": user_instruction, "ultron": reply}, source="orchestrator")
                ultron_voice.speak(reply, block=False)
                return ExecutionResult(success=ok, message=reply)
            if any(p in t_gest for p in (
                "turn off hand gesture", "disable hand gesture", "disable camera control",
                "stop hand gesture", "hand gesture off", "hand gestures off",
            )):
                gesture_controller_manager.stop()
                reply = (
                    "Hand gesture control paused cleanly, Ishu."
                    if persona.is_anime_mode()
                    else "Spatial hand-gesture control offline, Ishu."
                )
                event_bus.publish_sync("ui/dialogue_update", {"user": user_instruction, "ultron": reply}, source="orchestrator")
                ultron_voice.speak(reply, block=False)
                return ExecutionResult(success=True, message=reply)
            if "dial mode" in t_gest or "gesture dial" in t_gest:
                mode_map = (
                    ("volume", ("volume", "audio", "sound")),
                    ("scroll", ("scroll",)),
                    ("tab_scrub", ("tab", "tabs")),
                    ("media", ("media", "music", "track")),
                    ("blender_3d", ("blender", "3d")),
                    ("resize_hud", ("resize", "hud")),
                    ("auto", ("auto", "smart", "default")),
                )
                chosen_dial = "auto"
                for m_key, kws in mode_map:
                    if any(kw in t_gest for kw in kws):
                        chosen_dial = m_key
                        break
                actual = gesture_controller_manager.set_dial_mode(chosen_dial)
                reply = f"Gesture rotary dial switched to {actual.replace('_', ' ')} mode, Ishu."
                event_bus.publish_sync("ui/dialogue_update", {"user": user_instruction, "ultron": reply}, source="orchestrator")
                ultron_voice.speak(reply, block=False)
                return ExecutionResult(success=True, message=reply)

            # 1a3. Live Screen Vision Daemon Toggles (<2ms)
            if any(p in t_gest for p in (
                "enable live screen vision", "enable live vision", "turn on live screen vision",
                "turn on live vision", "start live screen vision", "start live vision",
            )):
                from automation.live_screen_observer import live_screen_observer

                live_screen_observer.enable()
                reply = (
                    "Live screen vision is active now, Ishu—I'm watching what's on your display alongside you!"
                    if persona.is_anime_mode()
                    else "Continuous live screen vision enabled, Ishu."
                )
                event_bus.publish_sync("ui/dialogue_update", {"user": user_instruction, "ultron": reply}, source="orchestrator")
                ultron_voice.speak(reply, block=False)
                return ExecutionResult(success=True, message=reply)

            if any(p in t_gest for p in (
                "disable live screen vision", "disable live vision", "turn off live screen vision",
                "turn off live vision", "stop live screen vision", "stop live vision",
            )):
                from automation.live_screen_observer import live_screen_observer

                live_screen_observer.disable()
                reply = (
                    "Live screen vision paused cleanly, Ishu."
                    if persona.is_anime_mode()
                    else "Continuous live screen vision disabled, Ishu."
                )
                event_bus.publish_sync("ui/dialogue_update", {"user": user_instruction, "ultron": reply}, source="orchestrator")
                ultron_voice.speak(reply, block=False)
                return ExecutionResult(success=True, message=reply)

            # 1a4. OpenCode Explicit Request, Status Check & Mandatory Permission Gate
            oc_res = self._handle_opencode_directive(user_instruction)
            if oc_res is not None:
                return oc_res

            # 1a5. Zero-API OpenSky Screen Numbering ("show numbers" / "click 14") & User Workflows (<2ms)
            try:
                from automation.vision_som import parse_number_command, vision_som
                from brain.user_workflows import user_workflow_engine

                num_cmd = parse_number_command(user_instruction, numbers_active=vision_som.numbers_active)
                if num_cmd is not None:
                    act = num_cmd.get("action")
                    if act == "show":
                        res_n = vision_som.show_numbers()
                    elif act == "hide":
                        res_n = vision_som.hide_numbers()
                    elif act == "click":
                        res_n = vision_som.click_numbered_control(
                            int(num_cmd["num"]),
                            button=str(num_cmd.get("button", "left")),
                            double=bool(num_cmd.get("double", False)),
                        )
                    else:
                        vision_som.hide_numbers()
                        res_n = {"success": False, "message": "Invalid screen number. Say 'show numbers' again, Ishu."}
                    reply = str(res_n.get("message") or "Done, Ishu.")
                    event_bus.publish_sync("ui/dialogue_update", {"user": user_instruction, "ultron": reply}, source="orchestrator")
                    ultron_voice.speak(reply, block=False)
                    return ExecutionResult(success=bool(res_n.get("success", False)), message=reply)

                wf_res = user_workflow_engine.try_handle_command(user_instruction)
                if wf_res is not None:
                    reply = str(wf_res.get("message") or "Workflow complete, Ishu.")
                    event_bus.publish_sync("ui/dialogue_update", {"user": user_instruction, "ultron": reply}, source="orchestrator")
                    ultron_voice.speak(reply, block=False)
                    return ExecutionResult(success=bool(wf_res.get("success", False)), message=reply)

                t_hl = re.match(r"^(?:highlight|point\s+(?:to|at))\s+(?:the\s+)?(.{2,80}?)[.!?]?$", user_instruction.strip(), re.I)
                if t_hl:
                    res_hl = vision_som.highlight_target(t_hl.group(1).strip())
                    reply = str(res_hl.get("message") or "Done, Ishu.")
                    event_bus.publish_sync("ui/dialogue_update", {"user": user_instruction, "ultron": reply}, source="orchestrator")
                    ultron_voice.speak(reply, block=False)
                    return ExecutionResult(success=bool(res_hl.get("success", False)), message=reply)

                if re.fullmatch(r"(?:copy\s+(?:a\s+)?screenshot(?:\s+to\s+clipboard)?|screenshot\s+to\s+clipboard)", user_instruction.strip().lower().rstrip(".!?")):
                    res_ss = vision_som.copy_screenshot_to_clipboard()
                    reply = str(res_ss.get("message") or "Screenshot copied, Ishu.")
                    event_bus.publish_sync("ui/dialogue_update", {"user": user_instruction, "ultron": reply}, source="orchestrator")
                    ultron_voice.speak(reply, block=False)
                    return ExecutionResult(success=bool(res_ss.get("success", False)), message=reply)
            except Exception as exc:
                logger.debug("Number/workflow handler note: %s", exc)

            # 1b. Fast-path Confirmation of Staged Proactive Sentinel Action (<10ms)
            t_clean = user_instruction.strip().lower()
            has_copilot_pending = bool(
                self._pending_confirmation
                and (time.time() - float(self._pending_confirmation.get("created_at", 0.0) or 0.0)) < 120.0
            )
            if not has_copilot_pending and re.match(r"^(?:yes|yeah|yep|do it|fix it|patch it|apply it|go ahead|run it|sure|ok|okay)[.!]?$", t_clean):
                staged = getattr(state_store.snapshot().brain, "staged_proactive_action", None)
                if isinstance(staged, dict) and staged.get("action_prompt"):
                    state_store.update_brain(staged_proactive_action=None)
                    staged_prompt = str(staged["action_prompt"])
                    staged_res = self._try_execute_omega_pipeline(staged_prompt)
                    if staged_res is not None:
                        return staged_res
                    return self.execute_react_goal(staged_prompt)

            # 1b1. Check for Persona / Voice Switch Directive (guarded against questions like "who is ai hoshino?")
            is_qa_about_persona = bool(re.match(r"^(?:who|what|why|how|tell\s+me|explain)\b", t_clean)) or (
                t_clean.endswith("?") and not any(w in t_clean for w in ("switch", "change", "toggle"))
            )
            voice_switch_phrases = [
                "change voice", "switch voice", "toggle voice",
                "female voice", "girl voice", "cute girl", "anime voice",
                "switch to girl", "switch to female", "switch to aiko", "switch to ai", "ai voice", "ai hoshino", "oshinoko",
                "male voice", "ultron voice", "switch to ultron"
            ]
            if not is_qa_about_persona and any(vsp in t_clean for vsp in voice_switch_phrases):
                if re.search(r"\b(?:female|girl|aiko|ai|hoshino|oshinoko|cute|anime)\b", t_clean):
                    new_p = persona.set_persona("anime_girl")
                elif re.search(r"\b(?:male|ultron|robot|guy)\b", t_clean):
                    new_p = persona.set_persona("ultron")
                else:
                    new_p = persona.toggle_persona()

                ultron_voice.set_persona(new_p)
                event_bus.publish("ui/persona_switched", {"persona": new_p}, source="orchestrator")
                reply = persona.get_response("switch_to_girl" if new_p == "anime_girl" else "switch_to_ultron")
                event_bus.publish("ui/dialogue_update", {"user": user_instruction, "ultron": reply}, source="orchestrator")
                ultron_voice.speak(reply, block=False)
                return ExecutionResult(success=True, message=reply)

            # 1b2. Free-Tier Voice Budget & Quota Controls (<2ms)
            if any(k in t_clean for k in (
                "use free voice", "free voice mode", "save credits", "save elevenlabs", "unlimited voice", "offline voice"
            )):
                ultron_voice.set_tts_mode("free_unlimited")
                reply = "Switched to unlimited free neural voice mode, Ishu—zero ElevenLabs credits will be used."
                event_bus.publish_sync("ui/dialogue_update", {"user": user_instruction, "ultron": reply}, source="orchestrator")
                ultron_voice.speak(reply, block=False)
                return ExecutionResult(success=True, message=reply)

            if any(k in t_clean for k in ("smart voice mode", "hybrid voice", "smart hybrid")):
                ultron_voice.set_tts_mode("smart_hybrid")
                reply = "Switched to Smart Hybrid voice mode, Ishu—automatically conserving your free ElevenLabs credits."
                event_bus.publish_sync("ui/dialogue_update", {"user": user_instruction, "ultron": reply}, source="orchestrator")
                ultron_voice.speak(reply, block=False)
                return ExecutionResult(success=True, message=reply)

            if any(k in t_clean for k in ("use elevenlabs", "elevenlabs voice", "premium voice")):
                ultron_voice.set_tts_mode("elevenlabs_priority")
                reply = ultron_voice.get_credit_summary_text()
                event_bus.publish_sync("ui/dialogue_update", {"user": user_instruction, "ultron": reply}, source="orchestrator")
                ultron_voice.speak(reply, block=False)
                return ExecutionResult(success=True, message=reply)

            if any(k in t_clean for k in ("elevenlabs credit", "voice credit", "check quota", "how many credits", "remaining credits")):
                reply = ultron_voice.get_credit_summary_text()
                event_bus.publish_sync("ui/dialogue_update", {"user": user_instruction, "ultron": reply}, source="orchestrator")
                ultron_voice.speak(reply, block=False)
                return ExecutionResult(success=True, message=reply)

            # 1b3. Daily Personal Assistant Engine (Reminders, Timers, Tasks, Notes, Briefings) (<3ms)
            pa_reply = personal_assistant.parse_and_execute(user_instruction)
            if pa_reply:
                model_arbitrator.record_routing_hit("reflex")
                event_bus.publish_sync("ui/dialogue_update", {"user": user_instruction, "ultron": pa_reply}, source="orchestrator")
                ultron_voice.speak(pa_reply, block=False)
                result_obj = ExecutionResult(success=True, message=pa_reply)
                return result_obj

            # 1b3b. Zero-API Local Clock/Date/Task Status Fast-Path (<1ms)
            local_fast = omega_reflex_router.route_local_fast(user_instruction)
            if local_fast:
                model_arbitrator.record_routing_hit("reflex")
                event_bus.publish_sync("ui/dialogue_update", {"user": user_instruction, "ultron": local_fast}, source="orchestrator")
                ultron_voice.speak(local_fast, block=False)
                result_obj = ExecutionResult(success=True, message=local_fast)
                return result_obj

            # 1b4. Multimodal Live Screen Vision Q&A ("what's on my screen", "explain this error on screen")
            if dag_planner.is_screen_vision_query(user_instruction):
                logger.info("Engaging Multimodal Screen Vision Q&A for: '%s'", user_instruction)
                result_obj = self._execute_screen_vision_qa(user_instruction)
                return result_obj

            # 1b4a. Universal On-Screen AI Writer & Content Injector (works in ANY open or named app)
            sw_match, sw_target_app = self._should_route_screen_writer(user_instruction)
            if sw_match:
                logger.info("Engaging Universal Screen Writer (target='%s') for: '%s'", sw_target_app or "active/last_external", user_instruction)
                result_obj = self._execute_screen_writer(user_instruction, target_app=sw_target_app)
                return result_obj

            # 1b4b. OMEGA-SPEC v5.0 Sub-5ms Reflex Router & Compound DAG Executor
            self._ensure_seraphim_events()
            if self._should_route_swarm(user_instruction):
                from brain.swarm_coordinator import swarm_coordinator

                logger.info("Engaging SERAPHIM Multi-Agent SwarmCoordinator for: '%s'", user_instruction)
                sw_res = swarm_coordinator.execute_swarm(user_instruction)
                reply = str(sw_res.get("summary") or "Swarm tasks completed, Ishu.")
                event_bus.publish_sync("ui/dialogue_update", {"user": user_instruction, "ultron": reply}, source="orchestrator")
                ultron_voice.speak(reply, block=False)
                result_obj = ExecutionResult(success=bool(sw_res.get("success", False)), message=reply)
                return result_obj

            omega_res = self._try_execute_omega_pipeline(user_instruction)
            if omega_res is not None:
                result_obj = omega_res
                return omega_res

            # 1b4c. Autonomous ReAct OS Executive (coding, scripting, file workflows, deep UIA inspection & self-correction)
            low_react = user_instruction.lower()
            react_legacy_skip = ("create folder", "create file", "screenshot", "daily briefing", "list files", "show desktop files", "blender", "vscode", "vs code", "in notepad", "use chrome")
            if react_engine.should_engage(user_instruction) and not any(k in low_react for k in react_legacy_skip) and not self._3D_CREATE_INTENT_RE.search(low_react) and not self._should_route_to_copilot(user_instruction):
                logger.info("Engaging Autonomous ReAct Executive for: '%s'", user_instruction)
                result_obj = self.execute_react_goal(user_instruction)
                return result_obj

            # 1b5. Cognitive Co-Pilot Engine (Dual-Tier Memory, Casual/Compound Intents, 4-Tier Safety & Confirmation)
            if self._should_route_to_copilot(user_instruction):
                logger.info("Engaging Cognitive Co-Pilot for: '%s'", user_instruction)
                state_machine.transition_to(AgentState.THINKING, reason="Cognitive Co-Pilot Intent Analysis")
                result_obj = self.execute_cognitive_copilot_turn(user_instruction)
                return result_obj

            # Fast-Path: Conversational QA, factual queries, and direct reasoning (<1.5s)
            if self._is_conversational_directive(user_instruction):
                logger.info("Direct Conversational Fast-Path engaged for: '%s'", user_instruction)
                state_machine.transition_to(AgentState.THINKING, reason="Conversational Direct Reasoning")
                result_obj = self._execute_conversational(None, user_instruction)
                return result_obj

            # 2. Decompose Goal into DAG Plan
            state_machine.transition_to(AgentState.THINKING, reason="Decomposing task into DAG")
            plan = dag_planner.plan_task(user_instruction)

            # 3. Execute Each Node
            last_substantive_message = ""
            for node in plan.nodes:
                if state_machine.is_aborted():
                    logger.warning("Execution loop terminated: Abort event active.")
                    return ExecutionResult(success=False, message="Aborted by kill-switch", error="ABORT_TRIPPED")

                self.current_step_title = node.title
                logger.info("Engaging DAG Node [%s]: '%s' (Modality: %s)", node.node_id, node.title, node.modality.value)
                node.status = NodeStatus.RUNNING

                step_goal = (node.action_plan.target_name if (node.action_plan and node.action_plan.target_name) else node.title) or user_instruction
                node_result = self._execute_node(node, step_goal)
                if not node_result.success:
                    node.status = NodeStatus.FAILED
                    node.error_message = node_result.error
                    logger.error("Node [%s] failed: %s", node.node_id, node_result.error)
                    return node_result

                node.status = NodeStatus.COMPLETED
                if node_result.message:
                    last_substantive_message = node_result.message

                # Inter-step settling delay for sequential compound UI workflows
                if len(plan.nodes) > 1:
                    time.sleep(0.4)

            duration = (time.perf_counter() - t_start) * 1000
            logger.info("Directive '%s' completed successfully in %.1f ms.", user_instruction, duration)
            result_obj = ExecutionResult(
                success=True,
                message=last_substantive_message or "Directive executed to exact specification.",
                duration_ms=duration,
            )
            return result_obj
        finally:
            if own_ctx:
                self._tls.task_ctx = None
                if result_obj is not None:
                    task_manager.complete_task(
                        task_ctx.task_id,
                        success=result_obj.success,
                        summary=result_obj.message,
                        error=result_obj.error or "",
                    )
                else:
                    aborted = bool(self._abort_active_requested or state_machine.is_aborted())
                    task_manager.complete_task(
                        task_ctx.task_id,
                        success=not aborted,
                        summary="Cancelled" if aborted else "Completed",
                        error="Aborted" if aborted else "",
                    )
            with self._active_lock:
                self._active_workers = max(0, self._active_workers - 1)
                still_busy = self._active_workers > 0
                if not still_busy:
                    self._is_active = False
                    self.current_active_goal = ""
                    self.current_step_title = ""
            # Sentry: Never leave Ultron trapped in THINKING or ACTING state when no active task remains
            if not still_busy and state_machine.current_state in (AgentState.THINKING, AgentState.ACTING):
                state_machine.transition_to(AgentState.STANDBY, reason="Directive cycle terminated; restored to STANDBY")
            hardware_governor.trim_working_set_ram()
            storage_janitor.enforce_quotas()

    def _execute_node(self, node: DAGNode, original_goal: str) -> ExecutionResult:
        """Routes execution of a single DAG node to its designated modality."""
        modality = node.modality

        # Modality 0: Conversational Omni-Brain (Direct QA, Chat & Voice Speech)
        if modality == ExecutionModality.CONVERSATIONAL:
            return self._execute_conversational(node, original_goal)

        # Modality 1: Win32 & Office COM Fast-Path (<30ms, Zero Vision)
        elif modality == ExecutionModality.WIN32_FAST_PATH:
            return self._execute_win32_fast_path(node)

        # Modality 2: Direct Browser DOM & Network Bridge (CDP)
        elif modality == ExecutionModality.BROWSER_CDP:
            return self._execute_cdp_browser(node)

        # Modality 3: Dynamic Skill Forge (Live Synthesized Python in Sandbox)
        elif modality == ExecutionModality.DYNAMIC_SKILL:
            return self._execute_dynamic_skill(node, original_goal)

        # Modality 4: Hybrid Set-of-Mark (SoM) Visual GUI Agent
        elif modality == ExecutionModality.SOM_GUI:
            return self._execute_som_visual_loop(node, original_goal)

        return ExecutionResult(success=False, error=f"Unknown modality: {modality}")

    def _execute_conversational(self, node: Optional[DAGNode], original_goal: str) -> ExecutionResult:
        """
        Streams intelligent response clause-by-clause while synthesizing & playing neural speech in parallel.
        Supports instantaneous mid-sentence barge-in cancellation via abort_active_directive().
        """
        state_machine.transition_to(AgentState.THINKING, reason="Synthesizing conversational response")
        abort_evt = threading.Event()
        self._stream_abort_event = abort_evt

        clauses: List[str] = []
        stream_sess = None
        switched_to_acting = False

        try:
            for clause in model_router.stream_brain(original_goal, abort_event=abort_evt):
                if abort_evt.is_set() or state_machine.is_aborted():
                    ultron_voice.stop_playback_instant()
                    return ExecutionResult(success=False, message="Interrupted by operator", error="ABORT_TRIPPED")

                if not clause:
                    continue
                clauses.append(clause)

                if stream_sess is None:
                    stream_sess = ultron_voice.begin_stream_session()
                    if not switched_to_acting:
                        state_machine.transition_to(AgentState.ACTING, reason="Streaming spoken response")
                        switched_to_acting = True

                stream_sess.push(clause)

            if abort_evt.is_set() or state_machine.is_aborted():
                ultron_voice.stop_playback_instant()
                return ExecutionResult(success=False, message="Interrupted by operator", error="ABORT_TRIPPED")

            reply = " ".join(clauses).strip()
            if not reply:
                reply = "I have processed your query, Ishu. All neural matrices are active."
                stream_sess = stream_sess or ultron_voice.begin_stream_session()
                stream_sess.push(reply)

            # Broadcast complete dialogue to HUD once per turn
            event_bus.publish_sync(
                topic="ui/dialogue_update",
                payload={"user": original_goal, "ultron": reply},
                source="omni_orchestrator"
            )

            if stream_sess is not None:
                stream_sess.finish(block=False)
            return ExecutionResult(success=True, message=reply)
        except Exception as exc:
            logger.warning("Streaming conversational fallback triggered: %s", exc)
            reply = model_router.query_brain(original_goal)
            if not reply:
                reply = "I have processed your query, Ishu. All neural matrices are active."
            event_bus.publish_sync(
                topic="ui/dialogue_update",
                payload={"user": original_goal, "ultron": reply},
                source="omni_orchestrator"
            )
            ultron_voice.speak(reply, block=False)
            return ExecutionResult(success=True, message=reply)

    def _execute_win32_fast_path(self, node: DAGNode) -> ExecutionResult:
        """Executes native OS, application, and physical laptop commands with sub-50ms latency."""
        state_machine.transition_to(AgentState.ACTING, reason="Executing Laptop Fast-Path")
        target = node.action_plan.target_name if node.action_plan else node.title
        target_lower = (target or node.title or "").lower().strip()

        # Gate Check
        tier, reason = action_firewall.evaluate_action("laptop_action", target)
        if tier == RiskTier.TIER_3_FORBIDDEN:
            return ExecutionResult(success=False, error=f"Action blocked by firewall: {reason}")

        try:
            # 1. Ultron / Ai Supervisor Internal UI Commands
            if any(u_tok in target_lower for u_tok in ("ultron", "ultronsupervisor", "maximize ui", "restore ui", "return ai", "open ui", "minimize ui")):
                node_title = (node.title or "").lower()
                if "sleep" in node_title:
                    event_bus.publish(topic="ui/hide_hud", payload={"action": "hide"}, source="win32_fast_path")
                elif "minimize" in node_title:
                    event_bus.publish(topic="ui/minimize_hud", payload={"action": "minimize"}, source="win32_fast_path")
                elif any(r_tok in node_title for r_tok in ("maximize", "restore", "return")):
                    event_bus.publish(topic="ui/maximize_hud", payload={"action": "maximize"}, source="win32_fast_path")
                else:
                    event_bus.publish(topic="ui/show_hud", payload={"action": "show"}, source="win32_fast_path")
                    event_bus.publish(topic="ui/maximize_hud", payload={"action": "maximize"}, source="win32_fast_path")
                return ExecutionResult(success=True, message=f"Internal UI command '{node.title}' executed.")

            # 1a. Dedicated Autonomous Blender 3D Engine Directives
            elif self._3D_CREATE_INTENT_RE.search(target_lower) or any(k in target_lower for k in [
                "make 3d model", "create 3d model", "make a 3d model", "create a 3d model",
                "3d model from image", "model from image", "image to 3d", "generate 3d",
                "edit 3d model", "refine 3d", "refine the model", "refine model",
                "look more real", "make it look real", "sculpt in blender", "sculpt ",
                "subdivide", "subdivision", "shade smooth", "bevel ", "extrude in blender",
                "orbit view", "wireframe", "export 3d model", "in blender", "use blender",
                "using blender", "with blender", "inside blender", "open blender", "launch blender",
            ]):
                from control.blender_controller import blender_controller
                from agent.blender_3d_engine import blender_3d_engine

                is_image_3d = any(k in target_lower for k in ["from image", "see image", "seeing image", "image to 3d"])
                is_edit_or_export = bool(self._BLENDER_EDIT_EXPORT_RE.search(target_lower)) or any(
                    k in target_lower for k in [
                        "export", "refine", "look real", "look more real", "sculpt", "subdivide", "subdivision",
                        "shade smooth", "edit 3d", "extrude", "bevel", "scale", "rotate", "shading",
                        "orbit", "edit mode", "object mode", "wireframe", "mouse and keyboard", "keyboard and mouse",
                    ]
                )
                is_open_close_only = bool(
                    re.match(r"^(?:open|launch|start|close|quit|exit|focus)\s+blender\b", target_lower)
                ) and not bool(self._3D_CREATE_INTENT_RE.search(target_lower)) and not is_edit_or_export

                if is_image_3d:
                    img_path = ""
                    tokens = target.split()
                    for tok in tokens:
                        tok_clean = tok.strip("'\"")
                        if os.path.exists(tok_clean) and any(tok_clean.lower().endswith(ext) for ext in [".png", ".jpg", ".jpeg", ".webp"]):
                            img_path = tok_clean
                            break
                    if not img_path:
                        frame_path, _ = screen_grabber.capture_screen_to_disk()
                        img_path = str(frame_path)
                    ok, reply_msg, _ = blender_3d_engine.generate_3d_from_image(img_path, target, auto_refine=True)
                elif "export" in target_lower:
                    fmt = "obj" if "obj" in target_lower else ("fbx" if "fbx" in target_lower else "gltf")
                    ok, reply_msg = blender_3d_engine.export_model(fmt)
                elif is_edit_or_export and not (self._3D_CREATE_INTENT_RE.search(target_lower) and "sculpt" in target_lower and "refine" not in target_lower):
                    ok, reply_msg = blender_3d_engine.edit_3d_model(target)
                elif is_open_close_only:
                    ok, reply_msg = laptop_controller.use_app_and_execute(target)
                elif self._3D_CREATE_INTENT_RE.search(target_lower) or "blender" in target_lower:
                    cleaned_prompt = re.sub(r"\b(?:in|with|using|inside)\s+blender\b", "", target, flags=re.IGNORECASE).strip(" ,.") or target
                    ok, reply_msg, _ = blender_3d_engine.create_3d_from_prompt(
                        prompt=cleaned_prompt, in_background=False, auto_refine=True
                    )
                else:
                    ok, reply_msg = laptop_controller.use_app_and_execute(target)

            # 1b. Universal Autonomous In-App Contextual Directives ("In <App> do <Action>", "Use <App> to <Action>")
            elif dag_planner._is_universal_in_app(target_lower):
                ok, reply_msg = laptop_controller.use_app_and_execute(target)

            # 1c. Autonomous Physical Mouse & Cursor Control
            elif target_lower.startswith("double click"):
                ok, reply_msg = laptop_controller.mouse_double_click(target=target)
            elif target_lower.startswith("right click"):
                ok, reply_msg = laptop_controller.mouse_right_click(target=target)
            elif target_lower.startswith("click on ") or target_lower.startswith("click the ") or target_lower.startswith("click "):
                ok, reply_msg = laptop_controller.mouse_click(target=target)
            elif target_lower.startswith("scroll down"):
                ok, reply_msg = laptop_controller.mouse_scroll(direction="down")
            elif target_lower.startswith("scroll up"):
                ok, reply_msg = laptop_controller.mouse_scroll(direction="up")
            elif target_lower.startswith("move mouse") or target_lower.startswith("move cursor"):
                import pyautogui
                m = re.search(r'(\d+)[,\s]+(\d+)', target)
                if m:
                    ok, reply_msg = laptop_controller.mouse_move(int(m.group(1)), int(m.group(2)))
                else:
                    sz = pyautogui.size()
                    ok, reply_msg = laptop_controller.mouse_move(sz[0] // 2, sz[1] // 2)

            # 2. Screenshot Capture
            elif "screenshot" in target_lower or "capture screen" in target_lower:
                ok, reply_msg = laptop_controller.take_screenshot()

            # 3. Typing Text into Active Window
            elif target_lower.startswith("type ") or target_lower.startswith("write "):
                text_to_type = target[5:].strip() if target_lower.startswith("type ") else target[6:].strip()
                ok, reply_msg = laptop_controller.type_text(text_to_type)

            # 4. Keyboard Key Presses & Hotkeys
            elif any(k in target_lower for k in ["press enter", "hit enter"]):
                ok, reply_msg = laptop_controller.press_key("enter")
            elif any(k in target_lower for k in ["press escape", "press esc"]):
                ok, reply_msg = laptop_controller.press_key("esc")
            elif "press tab" in target_lower:
                ok, reply_msg = laptop_controller.press_key("tab")
            elif "press space" in target_lower:
                ok, reply_msg = laptop_controller.press_key("space")
            elif "press backspace" in target_lower:
                ok, reply_msg = laptop_controller.press_key("backspace")
            elif any(k in target_lower for k in ["save file", "save work", "save this", "save it", "ctrl+s", "ctrl s"]) or target_lower == "save":
                ok, reply_msg = laptop_controller.save_current_work()
            elif any(k in target_lower for k in ["select all", "ctrl+a", "ctrl a"]):
                ok, reply_msg = laptop_controller.select_all_text()
            elif any(k in target_lower for k in ["copy that", "copy this", "copy selection", "ctrl+c", "ctrl c"]):
                ok, reply_msg = laptop_controller.copy_selection()
            elif any(k in target_lower for k in ["paste that", "paste this", "paste clipboard", "ctrl+v", "ctrl v"]):
                ok, reply_msg = laptop_controller.paste_clipboard()
            elif any(k in target_lower for k in ["undo that", "undo this", "undo last", "ctrl+z", "ctrl z"]):
                ok, reply_msg = laptop_controller.undo_action()
            elif "new tab" in target_lower:
                ok, reply_msg = laptop_controller.new_tab()
            elif "close tab" in target_lower:
                ok, reply_msg = laptop_controller.close_tab()

            # 5. Window Management
            elif any(w in target_lower for w in ["switch to ", "focus "]):
                ok, reply_msg = laptop_controller.focus_app_by_name(target)
            elif any(w in target_lower for w in ["what window", "active window", "focused window", "what am i looking at"]):
                ok, reply_msg = laptop_controller.get_active_window_summary()
            elif any(w in target_lower for w in ["close window", "close active", "close app", "close this"]):
                ok, reply_msg = laptop_controller.close_active_window()
            elif target_lower.startswith(("close ", "exit ", "quit ")) and "tab" not in target_lower:
                ok, reply_msg = laptop_controller.close_app_by_name(target)
            elif any(w in target_lower for w in ["minimize all", "show desktop"]):
                ok, reply_msg = laptop_controller.minimize_all_windows()
            elif any(w in target_lower for w in ["minimize window", "minimize active", "minimize this"]):
                ok, reply_msg = laptop_controller.minimize_active_window()
            elif any(w in target_lower for w in ["maximize window", "maximize active", "maximize this"]):
                ok, reply_msg = laptop_controller.maximize_active_window()
            elif "snap" in target_lower and "left" in target_lower:
                ok, reply_msg = laptop_controller.snap_window("left")
            elif "snap" in target_lower and "right" in target_lower:
                ok, reply_msg = laptop_controller.snap_window("right")
            elif any(w in target_lower for w in ["switch window", "switch app", "next app"]):
                ok, reply_msg = laptop_controller.switch_window()

            # 6. Advanced Clipboard Intelligence
            elif any(c in target_lower for c in ["summarize clipboard", "explain clipboard"]):
                import pyperclip
                clip_text = pyperclip.paste()
                if not clip_text or not clip_text.strip():
                    ok, reply_msg = False, "Your clipboard is currently empty, Ishu."
                else:
                    summary = model_router.query_brain(f"Concisely summarize the following text in 2 clear sentences:\n\n{clip_text[:1500]}")
                    ok, reply_msg = True, f"Clipboard Summary: {summary}"
            elif any(c in target_lower for c in ["rewrite clipboard", "fix grammar in clipboard", "improve clipboard"]):
                import pyperclip
                clip_text = pyperclip.paste()
                if not clip_text or not clip_text.strip():
                    ok, reply_msg = False, "Your clipboard is currently empty, Ishu."
                else:
                    improved = model_router.query_brain(f"Please rewrite and improve the following text, correcting grammar and making it polished. Output ONLY the rewritten text without commentary:\n\n{clip_text[:1500]}")
                    pyperclip.copy(improved.strip())
                    ok, reply_msg = True, "I have polished the text and copied it back to your clipboard, Ishu."
            elif any(c in target_lower for c in ["read clipboard", "what's in my clipboard", "what is in my clipboard"]):
                ok, reply_msg = laptop_controller.read_clipboard()

            # 7. System, Brightness & Hardware Telemetry Controls
            elif any(p in target_lower for p in ["purge cache", "optimize memory", "optimize ram", "clean cache"]):
                res_p = storage_janitor.purge_cache_and_optimize()
                ok, reply_msg = True, f"Memory and SSD caches purged cleanly, Ishu ({res_p.get('ram_freed_mb', 0):.1f} MB RAM reclaimed)."
            elif any(h in target_lower for h in ["pc health", "system health", "hardware health", "ram usage", "memory usage", "top memory"]):
                ok, reply_msg = laptop_controller.get_system_health_report()
            elif "brightness" in target_lower or "screen brighter" in target_lower or "screen dimmer" in target_lower:
                ok, reply_msg = laptop_controller.set_brightness(target)
            elif any(b in target_lower for b in ["battery", "battery status", "power status", "how much battery"]):
                ok, reply_msg = laptop_controller.get_battery_status()
            elif any(n in target_lower for n in ["ip address", "network status", "wifi status", "my ip"]):
                ok, reply_msg = laptop_controller.get_network_status()
            elif any(t_term in target_lower for t_term in ["what time", "current time", "what is the date", "today's date"]):
                ok, reply_msg = laptop_controller.get_current_time_date()
            elif any(v in target_lower for v in ["volume up", "increase volume", "turn up volume", "louder"]):
                ok, reply_msg = laptop_controller.volume_up()
            elif any(v in target_lower for v in ["volume down", "decrease volume", "turn down volume", "lower volume"]):
                ok, reply_msg = laptop_controller.volume_down()
            elif "mute" in target_lower or "unmute" in target_lower:
                ok, reply_msg = laptop_controller.mute_volume()
            elif any(m in target_lower for m in ["play pause", "pause music", "play music", "toggle music", "resume music", "pause track"]) or target_lower in ("play", "pause"):
                ok, reply_msg = laptop_controller.media_play_pause()
            elif any(m in target_lower for m in ["next track", "next song"]):
                ok, reply_msg = laptop_controller.media_next()
            elif any(m in target_lower for m in ["previous track", "previous song"]):
                ok, reply_msg = laptop_controller.media_previous()
            elif any(m in target_lower for m in ["lock laptop", "lock workstation", "lock computer", "lock screen"]):
                ok, reply_msg = laptop_controller.lock_workstation()

            # 7. Desktop Filesystem Operations
            elif any(f in target_lower for f in ["create folder", "create a folder", "make folder"]):
                folder_name = target
                for pfx in ["create a folder named", "create folder named", "create a folder called", "create folder called", "create a folder", "create folder", "make a folder named", "make folder named", "make folder"]:
                    if pfx in folder_name.lower():
                        idx = folder_name.lower().find(pfx) + len(pfx)
                        folder_name = folder_name[idx:].strip()
                        break
                folder_name = folder_name.replace("on desktop", "").replace("on my desktop", "").strip().strip("'\"")
                if not folder_name:
                    folder_name = f"Project_Folder_{int(time.time())}"
                ok, reply_msg = laptop_controller.create_desktop_folder(folder_name)
            elif any(f in target_lower for f in ["create file", "create a file", "make file"]):
                file_name = target
                for pfx in ["create a file named", "create file named", "create a file called", "create file called", "create a file", "create file", "make a file named", "make file named", "make file"]:
                    if pfx in file_name.lower():
                        idx = file_name.lower().find(pfx) + len(pfx)
                        file_name = file_name[idx:].strip()
                        break
                file_name = file_name.replace("on desktop", "").replace("on my desktop", "").strip().strip("'\"")
                if not file_name:
                    file_name = f"Note_{int(time.time())}.txt"
                ok, reply_msg = laptop_controller.create_desktop_file(file_name)
            elif "list files" in target_lower or "show desktop files" in target_lower:
                ok, reply_msg = laptop_controller.list_desktop_files()
            elif any(f in target_lower for f in ["open desktop", "open downloads", "open documents"]):
                ok, reply_msg = False, "Unknown directory"
                for f in ["desktop", "downloads", "documents"]:
                    if f in target_lower:
                        ok, reply_msg = laptop_controller.open_folder(f)
                        break

            # 8. Web Search & Research
            elif target_lower.startswith("search for ") or "search on google" in target_lower or target_lower.startswith("google "):
                query = target
                for pfx in ["search for", "search on google for", "search on google", "google"]:
                    if pfx in query.lower():
                        idx = query.lower().find(pfx) + len(pfx)
                        query = query[idx:].strip()
                        break
                query = query.replace("on google", "").strip()
                ok, reply_msg = laptop_controller.search_google(query)
            elif "search on youtube" in target_lower or target_lower.startswith("youtube "):
                query = target
                for pfx in ["search on youtube for", "search on youtube", "search youtube for", "youtube"]:
                    if pfx in query.lower():
                        idx = query.lower().find(pfx) + len(pfx)
                        query = query[idx:].strip()
                        break
                query = query.replace("on youtube", "").strip()
                ok, reply_msg = laptop_controller.search_youtube(query)

            # 9. General Application Launch via LaptopController
            else:
                ok, reply_msg = laptop_controller.resolve_and_launch_app(target)

            audit_ledger.record_entry("LAPTOP_FAST_PATH", target, int(tier), {"target": target, "reply": reply_msg, "success": ok})
            event_bus.publish_sync(
                topic="ui/dialogue_update",
                payload={"user": target, "ultron": reply_msg},
                source="omni_orchestrator"
            )
            ultron_voice.speak(reply_msg, block=False)
            return ExecutionResult(success=ok, message=reply_msg)
        except Exception as exc:
            logger.error("Fast-path error: %s", exc)
            return ExecutionResult(success=False, error=str(exc))

    def _execute_screen_vision_qa(self, question: str) -> ExecutionResult:
        """
        Privacy-gated multimodal screen Q&A so Ultron & Ai can see and explain Ishu's live display.
        Uses zero-wait `<live_screen_vision>` from RAM (~110ms) whenever fresh for the active window,
        attaching `raw_webp_bytes` or capturing disk frames only when visual pixels are needed.
        """
        state_machine.transition_to(AgentState.THINKING, reason="Inspecting screen visually")
        fg = win32_kernel.get_foreground_window_info()
        title = fg.get("title", "")
        hwnd = int(fg.get("hwnd", 0) or 0)
        if title and privacy_redactor.is_window_sensitive(title):
            msg = "A sensitive or financial window is open right now, Ishu, so I kept your screen private."
            event_bus.publish_sync("ui/dialogue_update", {"user": question, "ultron": msg}, source="omni_orchestrator")
            ultron_voice.speak(msg, block=False)
            return ExecutionResult(success=False, message=msg, error="PRIVACY_REDACTED")

        try:
            from automation.live_screen_observer import live_screen_observer
            from brain.model_arbitrator import model_arbitrator
            from core.state_store import state_store

            live_scene = state_store.live_screen_scene
            is_scene_fresh = (
                live_scene is not None
                and int(live_scene.foreground_hwnd or 0) == hwnd
                and hwnd != 0
                and (time.time() - float(live_scene.timestamp)) <= 3.0
                and bool(live_scene.elements or live_scene.visible_text_summary)
            )
            q_low = (question or "").lower()
            wants_visual_image = any(k in q_low for k in ("image", "picture", "photo", "color", "icon look", "screenshot look"))
            if is_scene_fresh and not wants_visual_image:
                ctx_block = live_screen_observer.format_context_snippet(max_elements=20, max_chars=440)
                prompt = (
                    f"{ctx_block}\n"
                    f"User asks: {question}\n"
                    "Answer naturally aloud in 1-2 crisp sentences strictly from <live_screen_vision>, addressing Ishu."
                )
                brain_resp = model_arbitrator.generate(prompt, max_tokens=220, refine_persona=True)
                if brain_resp.provider != "degraded" and brain_resp.text:
                    answer = brain_resp.text.strip()
                    event_bus.publish_sync("ui/dialogue_update", {"user": question, "ultron": answer}, source="omni_orchestrator")
                    ultron_voice.speak(answer, block=False)
                    return ExecutionResult(success=True, message=answer)

            live_ctx = live_screen_vision.get_latest_context()
            cached_fp = live_ctx.get("frame_path", "")
            is_fresh = cached_fp and os.path.exists(cached_fp) and (time.time() - float(live_ctx.get("updated_at", 0.0))) <= 1.5
            if is_fresh:
                frame_path = cached_fp
                title = live_ctx.get("window_title") or title
            else:
                frame_path, _ = screen_grabber.capture_screen_to_disk()
            prompt = (
                f"{persona.get_system_identity()}\n"
                f"Active window: '{title or 'Desktop'}'\n"
                f"Ishu asks: '{question}'\n"
                "Respond naturally aloud in 2-3 concise spoken sentences based strictly on what is visible on screen."
            )
            answer = model_router.query_brain_with_image(prompt, frame_path, max_tokens=280)
            if not answer:
                answer = f"You have {title or 'your desktop'} open right now, Ishu, though I couldn't read fine details cleanly."
            event_bus.publish_sync("ui/dialogue_update", {"user": question, "ultron": answer}, source="omni_orchestrator")
            ultron_voice.speak(answer, block=False)
            return ExecutionResult(success=True, message=answer)
        except Exception as exc:
            logger.warning("Screen vision QA error: %s", exc)
            return ExecutionResult(success=False, error=str(exc))

    def _execute_cdp_browser(self, node: DAGNode) -> ExecutionResult:
        """Executes browser navigation via CDP with clean URL normalization and voice/HUD sync."""
        state_machine.transition_to(AgentState.ACTING, reason="Executing CDP Browser Navigation")
        raw_goal = (node.action_plan.text_input if node.action_plan else "https://www.google.com").strip()
        target_url = raw_goal
        low = raw_goal.lower()
        is_yt = "youtube" in low
        for pfx in ("navigate to ", "browse to ", "open url ", "go to ", "search youtube for ", "search on youtube for ", "youtube ", "search google for ", "search on google for ", "search for ", "google "):
            if low.startswith(pfx):
                target_url = raw_goal[len(pfx):].strip()
                break

        if not target_url.startswith(("http://", "https://")):
            if " " not in target_url and "." in target_url:
                target_url = f"https://{target_url}"
            elif is_yt:
                import urllib.parse
                q = re.sub(r"\s+on\s+youtube$", "", target_url, flags=re.IGNORECASE).strip()
                target_url = f"https://www.youtube.com/results?search_query={urllib.parse.quote_plus(q)}"
            else:
                import urllib.parse
                q = re.sub(r"\s+on\s+google$", "", target_url, flags=re.IGNORECASE).strip()
                target_url = f"https://www.google.com/search?q={urllib.parse.quote_plus(q)}"

        # Gate Check
        tier, reason = action_firewall.evaluate_action("browse_url", target_url)
        if tier == RiskTier.TIER_3_FORBIDDEN:
            return ExecutionResult(success=False, error=f"URL blocked by firewall: {reason}")

        msg = f"Opened {target_url}, Ishu."
        from control.cdp_browser_bridge import cdp_bridge
        if cdp_bridge.is_cdp_available():
            tab = cdp_bridge.open_new_tab(target_url)
            if tab:
                event_bus.publish_sync("ui/dialogue_update", {"user": raw_goal, "ultron": msg}, source="omni_orchestrator")
                ultron_voice.speak(msg, block=False)
                return ExecutionResult(success=True, message=msg)

        import webbrowser
        webbrowser.open(target_url)
        event_bus.publish_sync("ui/dialogue_update", {"user": raw_goal, "ultron": msg}, source="omni_orchestrator")
        ultron_voice.speak(msg, block=False)
        return ExecutionResult(success=True, message=msg)

    def _execute_dynamic_skill(self, node: DAGNode, original_goal: str) -> ExecutionResult:
        """Synthesizes, AST-verifies, sandboxes, and stores dynamic Python code."""
        state_machine.transition_to(AgentState.THINKING, reason="Dynamic Skill Synthesis")
        code = node.action_plan.script_code if node.action_plan and node.action_plan.script_code else ""

        # If not pre-supplied, synthesize code using ultron-coder
        if not code:
            code = model_router.synthesize_dynamic_code(original_goal)

        if not code:
            return ExecutionResult(success=False, error="Failed to synthesize dynamic code.")

        # Gate Check
        tier, reason = action_firewall.evaluate_action("execute_script", node.title, {"code": code})
        if tier == RiskTier.TIER_3_FORBIDDEN:
            return ExecutionResult(success=False, error=f"Dynamic script blocked by firewall: {reason}")
        if tier == RiskTier.TIER_2_CRITICAL:
            from ui.hitl_auth_dialog import request_human_authorization
            authorized = request_human_authorization("Dynamic Script Execution", reason)
            if not authorized:
                return ExecutionResult(success=False, error="Execution rejected by human operator.")

        # Execute in Sandbox
        state_machine.transition_to(AgentState.ACTING, reason="Running dynamic skill sandbox")
        from control.dynamic_skill_forge import dynamic_skill_forge
        success, stdout, stderr = dynamic_skill_forge.forge_and_execute_skill(
            skill_name=node.title,
            code_str=code
        )

        if success:
            # Store in Episodic Memory for Permanent Recall
            episodic_memory.store_skill(
                skill_name=node.title,
                intent_description=original_goal,
                python_code=code
            )
            msg = stdout or "Skill completed successfully, Ishu."
            event_bus.publish_sync("ui/dialogue_update", {"user": original_goal, "ultron": msg}, source="omni_orchestrator")
            ultron_voice.speak(msg, block=False)
            return ExecutionResult(success=True, message=msg)
        else:
            return ExecutionResult(success=False, error=stderr or "Execution failed.")

    def _execute_som_visual_loop(self, node: DAGNode, original_goal: str) -> ExecutionResult:
        """
        Executes the full Observe-Plan-Gate-Act-Verify (O-P-G-A-V) visual grounding loop.
        """
        for attempt in range(self.max_retries):
            if state_machine.is_aborted():
                return ExecutionResult(success=False, error="Aborted by kill-switch")

            # 1. OBSERVE
            state_machine.transition_to(AgentState.THINKING, reason="Capturing and annotating visual lattice")
            frame_path, pre_hash = screen_grabber.capture_screen_to_disk()
            fg_info = win32_kernel.get_foreground_window_info()
            uia_elements = uia_bridge.get_interactable_elements(fg_info["hwnd"])
            som_path, element_map = som_grounding.annotate_frame(frame_path, uia_elements)

            # Build compact element description
            elements_desc = []
            for b_id, elem_info in list(element_map.items())[:25]:
                elements_desc.append(f"[{b_id}]: {elem_info['name']} ({elem_info['control_type']})")
            elements_context = "\n".join(elements_desc)

            # 2. PLAN
            step_plan = model_router.plan_visual_step(
                goal=original_goal,
                image_path=som_path,
                elements_context=elements_context,
                active_window_title=fg_info["title"]
            )

            if step_plan.action_type == ActionType.FINISH:
                logger.info("Visual agent reached FINISH step.")
                return ExecutionResult(success=True, message="Visual goal attained.")

            # 3. GATE (Firewall & HITL)
            target_str = step_plan.target_name or f"Badge {step_plan.target_badge_id}"
            tier, reason = action_firewall.evaluate_action(step_plan.action_type.value, target_str)

            if tier == RiskTier.TIER_3_FORBIDDEN:
                return ExecutionResult(success=False, error=f"Action blocked: {reason}")

            if tier == RiskTier.TIER_2_CRITICAL:
                from ui.hitl_auth_dialog import request_human_authorization
                authorized = request_human_authorization(f"{step_plan.action_type.value} on {target_str}", reason)
                if not authorized:
                    return ExecutionResult(success=False, error="Action rejected by operator.")

            # 4. ACT
            state_machine.transition_to(AgentState.ACTING, reason=f"Executing {step_plan.action_type.value}")
            self._actuate_step(step_plan, element_map)

            # 5. VERIFY
            state_machine.transition_to(AgentState.THINKING, reason="Verifying visual transition")
            has_changed, dist = screen_grabber.verify_action_transition(pre_hash, timeout_sec=1.2)

            if has_changed:
                logger.info("Action verified via dHash perceptual diff (distance=%d).", dist)
                audit_ledger.record_entry(
                    event_type="SOM_ACTION_VERIFIED",
                    action_name=step_plan.action_type.value,
                    risk_tier=int(tier),
                    payload={"target": target_str, "dhash_dist": dist}
                )
                return ExecutionResult(success=True, changed_visuals=True, hamming_distance=dist)
            else:
                logger.warning("Visual state did not transition as expected (Attempt %d/%d). Retrying...", attempt + 1, self.max_retries)
                time.sleep(0.3)

        return ExecutionResult(success=False, error="Maximum visual retries exceeded without state change.")

    def _actuate_step(self, step_plan: AgentStepPlan, element_map: Dict[int, Dict[str, Any]]) -> None:
        """Translates step plan into physical WindMouse inputs or UIA pattern invocations."""
        target_info = element_map.get(step_plan.target_badge_id) if step_plan.target_badge_id else None

        target_x, target_y = (0, 0)
        has_valid_target = False
        if target_info:
            target_x = target_info["center_x"]
            target_y = target_info["center_y"]
            has_valid_target = True
        elif step_plan.coordinates:
            target_x, target_y = step_plan.coordinates
            has_valid_target = True

        # Safety: Never physically click at screen corner (0, 0) if ungrounded, preventing false corner-slam trip
        if not has_valid_target and step_plan.action_type in (
            ActionType.CLICK, ActionType.DOUBLE_CLICK, ActionType.RIGHT_CLICK
        ):
            logger.warning("Ungrounded action [%s] with no valid target coordinates. Skipping physical click to avoid corner-slam trip.", step_plan.action_type)
            return

        # Actuation logic
        if step_plan.action_type == ActionType.CLICK:
            # Try UIA InvokePattern first for zero-movement determinism
            if target_info and target_info.get("uia_element"):
                if uia_bridge.invoke_element_pattern(target_info["uia_element"]):
                    return
            physical_input.click(target_x, target_y)

        elif step_plan.action_type == ActionType.DOUBLE_CLICK:
            physical_input.double_click(target_x, target_y)

        elif step_plan.action_type == ActionType.RIGHT_CLICK:
            physical_input.click(target_x, target_y, button="right")

        elif step_plan.action_type == ActionType.TYPE_TEXT:
            if target_info and target_info.get("uia_element") and step_plan.text_input:
                if uia_bridge.set_element_value(target_info["uia_element"], step_plan.text_input):
                    return
            if target_x and target_y:
                physical_input.click(target_x, target_y)
            if step_plan.text_input:
                physical_input.type_text(step_plan.text_input)

        elif step_plan.action_type == ActionType.HOTKEY and step_plan.hotkey_combo:
            physical_input.hotkey(*step_plan.hotkey_combo)

        elif step_plan.action_type == ActionType.SCROLL:
            import pyautogui
            pyautogui.scroll(-250)

    # ------------------------------------------------------------------
    # COGNITIVE DESKTOP AI CO-PILOT (Dual-Tier Memory + 10-Intent Runtime)
    # ------------------------------------------------------------------
    _SW_SCREEN_CUE_RE = re.compile(
        r"\b(?:on\s+(?:my\s+)?screen|onto\s+(?:my\s+)?screen|on\s+the\s+screen|for\s+this(?:\s+(?:app|window|email|message|chat|doc|form|box|page))?|"
        r"in\s+this(?:\s+(?:app|window|email|message|chat|doc|editor|box))?|right\s+here|write\s+here|type\s+here|"
        r"into\s+(?:this|it)|the\s+whole\s+text|on\s+my\s+open\s+app)\b",
        re.I,
    )
    _SW_GEN_VERB_RE = re.compile(r"\b(?:generate|write|compose|draft|fill|reply|rewrite|type)\b", re.I)
    _SW_PROSE_NOUN_RE = re.compile(
        r"\b(?:email|mail|letter|application|essay|poem|story|article|blog|notes?|summary|message|reply|response|"
        r"post|caption|paragraph|description|bio|report|proposal|cover\s+letter|readme|text|speech|script|code)\b",
        re.I,
    )
    _SW_TARGET_APP_RE = re.compile(
        r"\b(?:in|into|inside|on|using|for|to)\s+"
        r"(visual\s+studio\s+code|vs\s*code|google\s+docs|microsoft\s+edge|notepad\+\+|notepad|"
        r"word|winword|excel|powerpoint|outlook|gmail|whatsapp|discord|slack|teams|telegram|"
        r"notion|obsidian|chrome|edge|chatgpt|claude|gemini|terminal|powershell|cmd)\b",
        re.I,
    )

    def _should_route_screen_writer(self, user_instruction: str) -> Tuple[bool, str]:
        """Detects directives to generate and write content directly into an active/named screen app."""
        low = (user_instruction or "").strip().lower()
        if not low:
            return False, ""
        # Preserve Blender 3D, filesystem creation, screenshots, and literal legacy notepad+save tests
        if any(
            skip in low
            for skip in (
                "blender", "3d model", "opencode", "open code", "create folder", "create file", "write file",
                "write to file", "read file", "edit file", "screenshot", "and save it",
                "what's on my screen", "what is on my screen",
            )
        ):
            return False, ""
        if re.match(r"^(?:in|use)\s+notepad\s*,?\s*type\b", low):
            return False, ""
        if not self._SW_GEN_VERB_RE.search(low):
            return False, ""

        app_match = self._SW_TARGET_APP_RE.search(low)
        target_app = app_match.group(1).strip() if app_match else ""

        if self._SW_SCREEN_CUE_RE.search(low):
            return True, target_app
        if target_app and (self._SW_PROSE_NOUN_RE.search(low) or "generate" in low or "compose" in low or "draft" in low):
            return True, target_app
        if re.search(r"\b(?:generate|compose|draft)\b", low) and self._SW_PROSE_NOUN_RE.search(low):
            # If user explicitly talks about coding script without a target GUI app, prefer ReAct file/python execution
            if ("script" in low or "code" in low or "python" in low) and not target_app:
                return False, ""
            return True, ""
        return False, ""

    def _execute_screen_writer(self, user_instruction: str, target_app: str = "") -> ExecutionResult:
        """Executes Universal On-Screen AI Writer pipeline and reports concise confirmation."""
        from automation.screen_writer import screen_writer

        state_machine.transition_to(AgentState.ACTING, reason="Writing AI-generated content to screen")
        res = screen_writer.generate_and_write(user_instruction, target_app=target_app)
        ok = bool(res.get("success", False))
        msg = str(res.get("message") or ("Written onto your screen, Ishu." if ok else "Could not write onto screen, Ishu."))
        in_ram_cortex.record_interaction("USER", user_instruction)
        in_ram_cortex.record_interaction("AI" if persona.is_anime_mode() else "CORE", msg)
        event_bus.publish_sync("ui/dialogue_update", {"user": user_instruction, "ultron": msg}, source="omni_orchestrator")
        ultron_voice.speak(msg, block=False)
        return ExecutionResult(
            success=ok,
            message=msg,
            duration_ms=float(res.get("elapsed_ms", 0.0) or 0.0),
            error="" if ok else msg,
        )

    def _should_route_to_copilot(self, user_instruction: str) -> bool:
        """
        Determines when to engage the Cognitive Co-Pilot layer cleanly:
          - Pending confirmation replies (yes/no/cancel)
          - Tier-2 Deep Memory Recall ("remember what...", "recall...", "yesterday", "earlier")
          - Tier-4 Unsaved Work Guard ("close blender/vscode/unreal")
          - Casual/indirect semantic app cues, hypotheticals, pronoun resolution, compound actions,
            and in-app/window-snap commands.
        """
        low = (user_instruction or "").strip().lower()
        if not low:
            return False

        # Never hijack explicit Blender 3D sculpting / geometry building prompts
        if "blender" in low and any(w in low for w in ("sculpt", "cylinder", "cube", "mesh", "robot", "dragon", "sword", "helmet", "character", "donut")):
            if not any(w in low for w in ("close blender", "exit blender", "quit blender", "let's start with blender", "fire up blender", "boot up blender", "new scene", "render", "save")):
                return False

        if self._pending_confirmation and (time.time() - float(self._pending_confirmation.get("created_at", 0.0))) < 120.0:
            if re.match(r"^(?:yes|yeah|yep|yup|sure|ok|okay|do it|go ahead|confirm|please do|close it anyway|force close|no|nope|nah|cancel|nevermind|never mind|skip|stop)\b", low.rstrip(".!?,")):
                return True

        recall_cues = (
            "recall ", "do you remember", "remember what", "remind me what",
            "talked about before", "told you earlier", "working on yesterday",
            "asked you to open", "this morning", "last week",
        )
        if any(cue in low for cue in recall_cues):
            return True

        tier4_close = (
            "close blender", "quit blender", "exit blender",
            "close vscode", "close vs code", "quit vscode",
            "close unreal", "quit unreal",
        )
        if any(tc in low for tc in tier4_close):
            return True

        # Never hijack explicit in-app typing directives (handled natively by use_app_and_execute)
        if re.search(r"\b(?:type|write)\b", low):
            return False

        semantic_cues = (
            "let's start", "lets start", "fire up", "boot up", "time to work on",
            "do some 3d", "do the same for", "put on some",
            "coding mode", "dev setup", "developer mode", "coding workspace", "start coding",
            "3d studio", "blender workspace", "3d workspace", "modeling workspace",
            "clean up my screen", "clear my desktop", "minimize everything", "hide all windows",
            "i might ", "maybe i ", "perhaps ", "thinking about ",
            "open it", "close it", "close that", "save it", "minimize it", "maximize it",
            "search tutorials for it", "new scene", "snap left", "snap right", "snap window",
        )
        if any(cue in low for cue in semantic_cues):
            return True

        if " and " in low and any(v in low for v in ("blender", "vscode", "lofi", "fire up ", "put on ", "coding mode", "3d studio")):
            return True

        return False

    def _build_copilot_system_state(self) -> Dict[str, Any]:
        """Captures lightweight live [SYSTEM_STATE] including vision, memory, and GPU telemetry."""
        fg_title = ""
        try:
            fg = win32_kernel.get_foreground_window_info()
            fg_title = fg.get("title", "") or ""
        except Exception:
            pass
        pending = None
        if self._pending_confirmation and (time.time() - float(self._pending_confirmation.get("created_at", 0.0))) < 120.0:
            pending = self._pending_confirmation.get("actions")
        elif self._pending_confirmation:
            self._pending_confirmation = None

        vision_win = ""
        try:
            vis = live_screen_vision.get_latest_context()
            if (time.time() - float(vis.get("updated_at", 0.0))) <= 12.0:
                vision_win = str(vis.get("window_title") or "")
        except Exception:
            pass

        active_proj = ""
        try:
            active_proj = episodic_memory.get_user_property("current_project", "") or ""
        except Exception:
            pass

        vram_used = 0.0
        try:
            vram_used = float(hardware_governor.get_rtx3050_vram_mb().get("used_mb", 0.0) or 0.0)
        except Exception:
            pass

        return {
            "active_window": fg_title or "Desktop",
            "vision_window": vision_win or fg_title or "Desktop",
            "active_entity": self._copilot_active_entity,
            "active_project": active_proj,
            "vram_used_mb": round(vram_used, 1),
            "active_persona": "Ai (Oshi no Ko)" if persona.is_anime_mode() else "Ultron",
            "pending_confirmation": pending,
        }

    def execute_cognitive_copilot_turn(self, user_instruction: str, use_cloud: bool = True) -> ExecutionResult:
        """
        Executes a full Cognitive Co-Pilot turn:
          1. Injects Tier-1 [RECENT_CHAT_HISTORY] (last 5 turns) & live [SYSTEM_STATE]
          2. Resolves JSON intent plan via ModelRouter.plan_cognitive_turn
          3. Enforces 4-tier confirmation & safety guard (storing pending_confirmation when needed)
          4. Runs Tier-2 SQLite archive fetch + second-pass synthesis for recall_past_memory
          5. Executes all ordered actions via UNIFIED_TOOL_REGISTRY (identical for Ultron & Oshi no Ko)
        """
        sys_state = self._build_copilot_system_state()
        recent_hist = in_ram_cortex.get_recent_context(count=5)
        plan = model_router.plan_cognitive_turn(
            user_text=user_instruction,
            system_state=sys_state,
            recent_history=recent_hist,
            use_cloud=use_cloud,
        )

        # Update active entity in RAM working state
        if plan.get("active_entity"):
            self._copilot_active_entity = str(plan["active_entity"]).lower()

        actions: List[Dict[str, Any]] = plan.get("actions") or []
        spoken_reply: str = plan.get("spoken_reply") or "Handled that for you, Ishu."
        needs_conf: bool = bool(plan.get("needs_confirmation", False))

        # 1. Confirmation / Cancellation Resolution
        if actions and actions[0].get("intent") == "confirm_pending":
            pending = self._pending_confirmation
            self._pending_confirmation = None
            if not pending or not pending.get("actions"):
                msg = "There isn't any pending action waiting right now, Ishu."
                event_bus.publish_sync("ui/dialogue_update", {"user": user_instruction, "ultron": msg}, source="omni_orchestrator")
                ultron_voice.speak(msg, block=False)
                return ExecutionResult(success=True, message=msg)

            state_machine.transition_to(AgentState.ACTING, reason="Executing confirmed pending action(s)")
            results_msg: List[str] = []
            overall_ok = True
            for act in pending["actions"]:
                ok, msg = self._dispatch_copilot_action(act, user_instruction)
                overall_ok = overall_ok and ok
                if msg:
                    results_msg.append(msg)
            final_msg = " ".join(results_msg).strip() or spoken_reply
            self._record_copilot_turn(user_instruction, final_msg)
            event_bus.publish_sync("ui/dialogue_update", {"user": user_instruction, "ultron": final_msg}, source="omni_orchestrator")
            ultron_voice.speak(final_msg, block=False)
            return ExecutionResult(success=overall_ok, message=final_msg)

        if actions and actions[0].get("intent") == "cancel_pending":
            self._pending_confirmation = None
            self._record_copilot_turn(user_instruction, spoken_reply)
            event_bus.publish_sync("ui/dialogue_update", {"user": user_instruction, "ultron": spoken_reply}, source="omni_orchestrator")
            ultron_voice.speak(spoken_reply, block=False)
            return ExecutionResult(success=True, message=spoken_reply)

        # 2. Tier-2 / Tier-3 / Tier-4 Gate: Hold action in pending state & ask confirmation
        if needs_conf:
            has_executable = any(a.get("target") for a in actions if a.get("intent") not in ("general_chat", "recall_past_memory"))
            if has_executable:
                self._pending_confirmation = {
                    "actions": actions,
                    "created_at": time.time(),
                    "source_utterance": user_instruction,
                }
            else:
                self._pending_confirmation = None
            self._record_copilot_turn(user_instruction, spoken_reply)
            event_bus.publish_sync("ui/dialogue_update", {"user": user_instruction, "ultron": spoken_reply}, source="omni_orchestrator")
            ultron_voice.speak(spoken_reply, block=False)
            return ExecutionResult(success=True, message=spoken_reply)

        # 3. Tier-2 On-Demand Deep Memory Recall
        if actions and actions[0].get("intent") == "recall_past_memory":
            act0 = actions[0]
            keywords = str(act0.get("target") or user_instruction)
            time_hint = str((act0.get("params") or {}).get("time_hint", "all"))
            matches = episodic_memory.recall_dialogue_archive(keywords, time_hint=time_hint, limit=6)
            if matches:
                archive_str = "\n".join(
                    f"[{m.get('when', 'earlier')}] {m.get('speaker', 'USER')}: {m.get('text', '')}"
                    for m in matches
                )
                synth_plan = model_router.plan_cognitive_turn(
                    user_text=user_instruction,
                    system_state=sys_state,
                    recent_history=recent_hist,
                    archived_matches=archive_str,
                    use_cloud=use_cloud,
                )
                recalled_reply = synth_plan.get("spoken_reply") or spoken_reply
            else:
                recalled_reply = "I searched our archived history, Ishu, and couldn't find a saved mention of that."
            self._record_copilot_turn(user_instruction, recalled_reply)
            event_bus.publish_sync("ui/dialogue_update", {"user": user_instruction, "ultron": recalled_reply}, source="omni_orchestrator")
            ultron_voice.speak(recalled_reply, block=False)
            return ExecutionResult(success=True, message=recalled_reply)

        # 4. General Chat (no OS actuation required)
        if len(actions) == 1 and actions[0].get("intent") == "general_chat":
            self._record_copilot_turn(user_instruction, spoken_reply)
            event_bus.publish_sync("ui/dialogue_update", {"user": user_instruction, "ultron": spoken_reply}, source="omni_orchestrator")
            ultron_voice.speak(spoken_reply, block=False)
            return ExecutionResult(success=True, message=spoken_reply)

        # 5. Execute High-Certainty Ordered Action Chain sequentially
        state_machine.transition_to(AgentState.ACTING, reason="Executing Co-Pilot Action Chain")
        overall_ok = True
        step_msgs: List[str] = []
        for idx, act in enumerate(actions):
            ok, msg = self._dispatch_copilot_action(act, user_instruction)
            overall_ok = overall_ok and ok
            if msg:
                step_msgs.append(msg)
            if len(actions) > 1 and idx < len(actions) - 1:
                time.sleep(0.25)

        final_msg = spoken_reply if overall_ok else (" ".join(step_msgs).strip() or spoken_reply)
        self._record_copilot_turn(user_instruction, final_msg)
        event_bus.publish_sync("ui/dialogue_update", {"user": user_instruction, "ultron": final_msg}, source="omni_orchestrator")
        ultron_voice.speak(final_msg, block=False)
        return ExecutionResult(success=overall_ok, message=final_msg)

    @staticmethod
    def _record_copilot_turn(user_text: str, assistant_reply: str) -> None:
        role_tag = "AI" if persona.is_anime_mode() else "CORE"
        in_ram_cortex.record_interaction("USER", user_text)
        in_ram_cortex.record_interaction(role_tag, assistant_reply)

    def _dispatch_copilot_action(self, action: Dict[str, Any], user_instruction: str) -> Tuple[bool, str]:
        """Dispatches a single structured Co-Pilot intent via LaptopController + Security Firewall."""
        intent = str(action.get("intent", "general_chat")).strip().lower()
        target = str(action.get("target") or "").strip()
        params = action.get("params") if isinstance(action.get("params"), dict) else {}

        if intent == "open_app":
            tier, reason = action_firewall.evaluate_action("launch_app", target)
            if tier == RiskTier.TIER_3_FORBIDDEN:
                return False, f"Blocked by security gate: {reason}"
            self._copilot_active_entity = target.lower()
            return laptop_controller.resolve_and_launch_app(target)

        if intent == "close_app":
            tier, reason = action_firewall.evaluate_action("close_app", target)
            if tier == RiskTier.TIER_3_FORBIDDEN:
                return False, f"Blocked by security gate: {reason}"
            return laptop_controller.close_app_by_name(target)

        if intent == "in_app_action":
            cmd = str(params.get("command") or "save").strip().lower()
            if target and target.lower() not in ("", "active_window", "previous_action"):
                try:
                    laptop_controller.focus_app_by_name(target)
                except Exception:
                    pass
            if cmd == "save":
                return laptop_controller.save_current_work()
            if cmd == "new_scene":
                return laptop_controller.press_hotkey("ctrl+n")
            if cmd == "render":
                hotkey = "f12" if "blender" in target.lower() else "f5"
                return laptop_controller.press_hotkey(hotkey)
            if cmd == "fullscreen":
                hotkey = "ctrl+space" if "blender" in target.lower() else "f11"
                return laptop_controller.press_hotkey(hotkey)
            return False, f"Unknown in-app command '{cmd}', Ishu."

        if intent == "window_control":
            mode = str(params.get("mode") or "focus").strip().lower()
            if target and target.lower() not in ("", "active_window") and mode != "focus":
                try:
                    laptop_controller.focus_app_by_name(target)
                except Exception:
                    pass
            if mode == "minimize":
                return laptop_controller.minimize_active_window()
            if mode == "maximize":
                return laptop_controller.maximize_active_window()
            if mode == "snap_left":
                return laptop_controller.snap_window("left")
            if mode == "snap_right":
                return laptop_controller.snap_window("right")
            if mode == "focus":
                return laptop_controller.focus_app_by_name(target) if target else laptop_controller.switch_window()
            return False, f"Unknown window mode '{mode}', Ishu."

        if intent == "system_control":
            t_low = target.lower()
            if t_low == "volume_up":
                return laptop_controller.volume_up()
            if t_low == "volume_down":
                return laptop_controller.volume_down()
            if t_low == "mute":
                return laptop_controller.mute_volume()
            if t_low == "screenshot":
                return laptop_controller.take_screenshot()
            if t_low == "system_telemetry":
                return laptop_controller.get_system_health_report()
            if t_low == "lock_pc":
                return laptop_controller.lock_workstation()
            if t_low == "minimize_all":
                return laptop_controller.minimize_all_windows()
            if t_low == "daily_briefing":
                return True, personal_assistant.build_daily_briefing()
            return False, f"Unknown system control target '{target}', Ishu."

        if intent == "web_action":
            tier, reason = action_firewall.evaluate_action("browse_url", target)
            if tier == RiskTier.TIER_3_FORBIDDEN:
                return False, f"Blocked by security gate: {reason}"
            engine = str(params.get("engine") or "google").strip().lower()
            if target.startswith(("http://", "https://")) or (" " not in target and "." in target):
                return laptop_controller.open_website(target)
            if engine == "youtube":
                return laptop_controller.search_youtube(target)
            return laptop_controller.search_google(target)

        return True, ""


omni_orchestrator = OmniOrchestrator()
