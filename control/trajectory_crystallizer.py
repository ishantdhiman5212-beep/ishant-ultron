"""
Project Ultron HYPERION-CORE v21.0 - DAG Trajectory Crystallizer & Self-Healing Patcher
When `AutonomousReActEngine` solves a goal in `>=3` steps (`done=True`):
  1. Prunes failed intermediate trials & inspection-only noise from `traces`.
  2. Lifts concrete paths/URLs/titles/numbers into typed template variables (`$target_file`, `$search_query`, `$target_app`).
  3. Audits synthesized parameterization with `ASTCodeVerifier` safety constraints and persists as a
     `ParameterizedSkillDAG` into `EpisodicMemory` + `SemanticIntentCache` for zero-LLM replay.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from core.episodic_memory import episodic_memory
from security.ast_code_verifier import verify_python_code

logger = logging.getLogger("Ultron.TrajectoryCrystallizer")

_PATH_VAL_RE = re.compile(r"^(?:[A-Za-z]:[/\\]|/|~[/\\]|\.[/\\]|workspace[/\\]).+")
_URL_VAL_RE = re.compile(r"^https?://\S+", re.I)

_PRUNABLE_NOOP_TOOLS = frozenset({"uia_inspect", "screen_inspect", "verify_screen", "list_dir"})


@dataclass
class ParameterizedSkillDAG:
    skill_name: str
    goal_template: str
    param_schema: Dict[str, str]  # var_name -> type ("path"|"url"|"query"|"app"|"str"|"int")
    steps: List[Dict[str, Any]] = field(default_factory=list)
    default_params: Dict[str, Any] = field(default_factory=dict)

    def bind(self, overrides: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """Instantiates concrete tool steps from template variables + caller overrides."""
        params = dict(self.default_params)
        if overrides:
            params.update(overrides)

        def _subst(val: Any) -> Any:
            if isinstance(val, str):
                out = val
                for k, v in params.items():
                    out = out.replace(f"${k}", str(v))
                return out
            if isinstance(val, dict):
                return {dk: _subst(dv) for dk, dv in val.items()}
            if isinstance(val, list):
                return [_subst(dv) for dv in val]
            return val

        return [{"tool": s["tool"], "args": _subst(s["args"])} for s in self.steps]


class TrajectoryCrystallizer:
    """Compiles successful >=3-step ReAct execution traces into reusable zero-LLM macros."""

    @staticmethod
    def _lift_literals(
        goal: str,
        raw_steps: List[Dict[str, Any]],
    ) -> Tuple[str, List[Dict[str, Any]], Dict[str, str], Dict[str, Any]]:
        param_schema: Dict[str, str] = {}
        default_params: Dict[str, Any] = {}
        val_to_var: Dict[str, str] = {}
        goal_tmpl = goal

        def _alloc_var(base: str, typ: str, value: Any) -> str:
            s_val = str(value)
            if s_val in val_to_var:
                return val_to_var[s_val]
            name = base
            idx = 2
            while name in param_schema:
                name = f"{base}_{idx}"
                idx += 1
            param_schema[name] = typ
            default_params[name] = value
            val_to_var[s_val] = name
            return name

        lifted_steps: List[Dict[str, Any]] = []
        for st in raw_steps:
            tool = str(st["tool"])
            new_args: Dict[str, Any] = {}
            for ak, av in (st.get("args") or {}).items():
                if isinstance(av, str) and av.strip():
                    ak_low = ak.lower()
                    if _URL_VAL_RE.match(av.strip()):
                        vn = _alloc_var("target_url", "url", av.strip())
                        new_args[ak] = f"${vn}"
                    elif ak_low in ("path", "dest", "destination", "file") or _PATH_VAL_RE.match(av.strip()):
                        vn = _alloc_var("target_file", "path", av.strip())
                        new_args[ak] = f"${vn}"
                    elif ak_low in ("query", "topic", "search", "instruction"):
                        vn = _alloc_var("search_query", "query", av.strip())
                        new_args[ak] = f"${vn}"
                    elif ak_low in ("app", "app_name", "target_app"):
                        vn = _alloc_var("target_app", "app", av.strip())
                        new_args[ak] = f"${vn}"
                    else:
                        new_args[ak] = av
                else:
                    new_args[ak] = av
            lifted_steps.append({"tool": tool, "args": new_args})

        for lit, vname in sorted(val_to_var.items(), key=lambda x: len(x[0]), reverse=True):
            if len(lit) >= 3:
                goal_tmpl = goal_tmpl.replace(lit, f"${vname}")

        return goal_tmpl, lifted_steps, param_schema, default_params

    def crystallize_trace(
        self,
        goal: str,
        traces: List[Any],
        *,
        persist: bool = True,
    ) -> Optional[ParameterizedSkillDAG]:
        """Compiles `traces` if `len(traces) >= 3` and verified clean."""
        if not traces or len(traces) < 3:
            return None

        # 1. Prune failed intermediate trials
        succeeded = []
        for tr in traces:
            ok = getattr(tr, "success", tr.get("success") if isinstance(tr, dict) else False)
            tool = str(getattr(tr, "tool", tr.get("tool", "") if isinstance(tr, dict) else "") or "").strip().lower()
            args = dict(getattr(tr, "args", tr.get("args", {}) if isinstance(tr, dict) else {}) or {})
            if ok and tool:
                succeeded.append({"tool": tool, "args": args})

        if not succeeded:
            return None

        # 2. Prune trailing pure-verify steps & redundant consecutive inspections
        filtered: List[Dict[str, Any]] = []
        for item in succeeded:
            if item["tool"] in _PRUNABLE_NOOP_TOOLS and len(succeeded) > 1:
                continue
            filtered.append(item)
        if not filtered:
            filtered = [succeeded[-1]]

        # 3. Lift concrete literals into template parameters
        goal_tmpl, steps, schema, defaults = self._lift_literals(goal, filtered)
        slug = re.sub(r"[^a-z0-9]+", "_", (goal or "skill").lower()).strip("_")[:48] or "crystallized_skill"

        # 4. Verify safety of any embedded Python step with ASTCodeVerifier
        for st in steps:
            if st["tool"] == "run_python" and "code" in st["args"]:
                safe, reason = verify_python_code(str(st["args"]["code"]))
                if not safe:
                    logger.warning("Crystallizer blocked unsafe skill snippet: %s", reason)
                    return None

        skill = ParameterizedSkillDAG(
            skill_name=f"macro_{slug}",
            goal_template=goal_tmpl,
            param_schema=schema,
            steps=steps,
            default_params=defaults,
        )

        if persist:
            replay_code = (
                "from brain.os_tools import execute_os_tool\n"
                f"STEPS = {json.dumps(steps)}\n"
                "def run_macro(**kwargs):\n"
                "    out = []\n"
                "    for s in STEPS:\n"
                "        out.append(execute_os_tool(s['tool'], s['args']))\n"
                "    return out\n"
            )
            ok_ast, _ = verify_python_code(replay_code)
            if ok_ast:
                try:
                    from security.shadow_workspace import ShadowWorkspace

                    sh = ShadowWorkspace(tx_id=f"cryst_{slug[:24]}")
                    sh.stage_write(f"runtime_cache/skills/{skill.skill_name}.py", replay_code)
                    ok_shadow, _ = sh.verify_staged()
                    sh.cleanup()
                    if not ok_shadow:
                        return None
                    episodic_memory.store_skill(
                        skill.skill_name,
                        skill.goal_template,
                        replay_code,
                        tags=f"crystallized,{','.join(sorted(schema.keys()))}",
                    )
                except Exception as exc:
                    logger.debug("Skill store note: %s", exc)

        return skill


trajectory_crystallizer = TrajectoryCrystallizer()
