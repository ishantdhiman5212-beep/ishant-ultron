"""
Project Ultron NOCA-AEGIS v37.0 - Step Ledger Renderer & Independent Completion Assessor
Adapted from NVIDIA NOCA (`ledger.py`, `orchestrator.py`):
  1. `StepLedgerRenderer`: Keeps recent/failed/verification step evidence detailed while
     compressing routine historical steps (`BRIEF=240`, `EVIDENCE=1200`, `TAIL=3`).
  2. `CompletionAssessor`: Independently validates whether mutative actions (`write_file`,
     `mkdir`, `file_manage`, `run_shell`, GUI actions) are backed by post-mutation verification
     proof or deterministic filesystem/AST verification — preventing premature `done=true` claims.
"""

from __future__ import annotations

import ast
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence


BRIEF_LIMIT = 240
EVIDENCE_LIMIT = 1200
TAIL_WINDOW = 3

READ_VERIFY_TOOLS = frozenset({
    "read_file",
    "list_dir",
    "search_files",
    "verify_screen",
    "screen_inspect",
    "uia_inspect",
    "browser_read",
    "system_telemetry",
    "process_manage",
    "zoom_screenshot",
    "run_python",
})

MUTATIVE_TOOLS = frozenset({
    "write_file",
    "mkdir",
    "file_manage",
    "run_shell",
    "uia_act",
    "mouse_act",
    "hotkey_or_type",
    "screen_write",
    "office_com",
    "gui_agent",
    "app_launch",
    "window_manage",
    "delegate_to_opencode",
})


@dataclass
class AssessmentVerdict:
    status: str  # "satisfied" | "unverified_mutation" | "unmet_failure" | "empty"
    verified_after_last_mutation: bool
    total_mutations: int
    total_verifications: int
    unresolved_failures: List[str] = field(default_factory=list)
    missing_checks: List[str] = field(default_factory=list)
    evidence_steps: List[int] = field(default_factory=list)
    deterministic_checks: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "verified_after_last_mutation": self.verified_after_last_mutation,
            "total_mutations": self.total_mutations,
            "total_verifications": self.total_verifications,
            "unresolved_failures": list(self.unresolved_failures),
            "missing_checks": list(self.missing_checks),
            "evidence_steps": list(self.evidence_steps),
            "deterministic_checks": list(self.deterministic_checks),
        }


class StepLedgerRenderer:
    """Renders compact, evidence-preserving execution history for ReAct & Swarm loops."""

    @staticmethod
    def _clip(text: str, limit: int) -> str:
        s = str(text or "").strip()
        if len(s) <= limit:
            return s
        return s[:limit] + f"... [+{len(s) - limit} chars]"

    @classmethod
    def render_traces(cls, traces: Sequence[Any], *, max_steps: int = 8) -> List[str]:
        if not traces:
            return []
        recent = list(traces[-max(1, int(max_steps)) :])
        total = len(recent)
        lines: List[str] = []
        for idx, tr in enumerate(recent):
            is_tail = idx >= total - TAIL_WINDOW
            is_evidence = (tr.tool in READ_VERIFY_TOOLS and tr.success) or not tr.success
            obs_limit = EVIDENCE_LIMIT if (is_tail or is_evidence) else BRIEF_LIMIT
            args_str = json.dumps(tr.args or {}, ensure_ascii=False, default=str)[:160]
            obs_str = cls._clip(tr.observation, obs_limit)
            lines.append(
                f"#{tr.step} [{tr.phase}] {tr.tool}({args_str}) -> ok={tr.success}: {obs_str}"
            )
        return lines


class CompletionAssessor:
    """Independent post-execution evidence & side-effect verification authority."""

    @staticmethod
    def _resolve_candidate_path(raw_path: str) -> Optional[Path]:
        if not raw_path or not isinstance(raw_path, str):
            return None
        try:
            from config.settings import settings

            p = Path(raw_path.strip())
            if not p.is_absolute():
                p = Path(settings.WORKSPACE_DIR) / p
            return p.resolve()
        except Exception:
            return None

    @classmethod
    def run_deterministic_probes(cls, traces: Sequence[Any]) -> List[Dict[str, Any]]:
        """
        Zero-LLM physical proof checks for filesystem & Python code mutations:
        - `write_file` / `mkdir`: verifies target exists cleanly on disk
        - `.py` files written by `write_file`: verifies valid Python syntax via `ast.parse`
        """
        checks: List[Dict[str, Any]] = []
        for tr in traces:
            if not tr.success:
                continue
            args = tr.args if isinstance(tr.args, dict) else {}
            if tr.tool == "write_file" and args.get("path"):
                p = cls._resolve_candidate_path(str(args["path"]))
                if p is not None:
                    exists = p.is_file()
                    ast_ok = True
                    ast_err = ""
                    if exists and p.suffix.lower() == ".py":
                        try:
                            ast.parse(p.read_text(encoding="utf-8", errors="replace"))
                        except SyntaxError as exc:
                            ast_ok = False
                            ast_err = f"SyntaxError line {exc.lineno}: {exc.msg}"
                    checks.append(
                        {
                            "step": tr.step,
                            "tool": tr.tool,
                            "target": str(p),
                            "exists": exists,
                            "ast_ok": ast_ok,
                            "error": ast_err,
                        }
                    )
            elif tr.tool == "mkdir" and args.get("path"):
                p = cls._resolve_candidate_path(str(args["path"]))
                if p is not None:
                    checks.append(
                        {
                            "step": tr.step,
                            "tool": tr.tool,
                            "target": str(p),
                            "exists": p.is_dir(),
                            "ast_ok": True,
                            "error": "",
                        }
                    )
        return checks

    @classmethod
    def assess(
        cls,
        goal: str,
        traces: Sequence[Any],
        *,
        run_probes: bool = True,
    ) -> AssessmentVerdict:
        if not traces:
            return AssessmentVerdict(
                status="empty",
                verified_after_last_mutation=False,
                total_mutations=0,
                total_verifications=0,
                missing_checks=["No execution steps recorded."],
            )

        last_mutation_idx = -1
        total_mutations = 0
        total_verifications = 0
        evidence_steps: List[int] = []
        last_failed_by_sig: Dict[str, str] = {}

        for idx, tr in enumerate(traces):
            tool = str(getattr(tr, "tool", "") or "").lower()
            ok = bool(getattr(tr, "success", False))
            if tool in MUTATIVE_TOOLS:
                total_mutations += 1
                if ok:
                    last_mutation_idx = idx
            if tool in READ_VERIFY_TOOLS and ok:
                total_verifications += 1
                evidence_steps.append(int(tr.step))
            if not ok:
                last_failed_by_sig[f"step_{tr.step}_{tool}"] = str(getattr(tr, "observation", "") or "failed")[:120]
            elif tool in READ_VERIFY_TOOLS or getattr(tr, "phase", "") == "CORRECT":
                # Subsequent successful verification/correction resolves prior transient tool failures
                last_failed_by_sig.clear()

        det_checks = cls.run_deterministic_probes(traces) if run_probes else []
        det_failures = [
            f"{c['tool']}:{c['target']} ({c['error'] or 'missing on disk'})"
            for c in det_checks
            if (not c["exists"]) or (not c["ast_ok"])
        ]
        if det_failures:
            return AssessmentVerdict(
                status="unmet_failure",
                verified_after_last_mutation=False,
                total_mutations=total_mutations,
                total_verifications=total_verifications,
                unresolved_failures=det_failures,
                missing_checks=det_failures,
                evidence_steps=evidence_steps,
                deterministic_checks=det_checks,
            )

        verified_after_last_mutation = True
        missing_checks: List[str] = []
        if last_mutation_idx >= 0:
            has_step_verify = any(
                i > last_mutation_idx
                and str(getattr(traces[i], "tool", "")).lower() in READ_VERIFY_TOOLS
                and bool(getattr(traces[i], "success", False))
                for i in range(len(traces))
            )
            mut_step = traces[last_mutation_idx]
            has_det_verify = any(int(c["step"]) == int(mut_step.step) and c["exists"] and c["ast_ok"] for c in det_checks)
            verified_after_last_mutation = has_step_verify or has_det_verify
            if not verified_after_last_mutation:
                missing_checks.append(
                    f"Mutative step #{mut_step.step} ({mut_step.tool}) lacks post-action verification (read_file/verify_screen/uia_inspect)."
                )

        unresolved = list(last_failed_by_sig.values())
        if unresolved:
            status = "unmet_failure"
        elif missing_checks:
            status = "unverified_mutation"
        else:
            status = "satisfied"

        return AssessmentVerdict(
            status=status,
            verified_after_last_mutation=verified_after_last_mutation,
            total_mutations=total_mutations,
            total_verifications=total_verifications,
            unresolved_failures=unresolved,
            missing_checks=missing_checks,
            evidence_steps=evidence_steps,
            deterministic_checks=det_checks,
        )

    @staticmethod
    def build_nudge_prompt(verdict: AssessmentVerdict) -> str:
        checks = "; ".join(verdict.missing_checks) or "Run a read-only verification step."
        return (
            f"ASSESSOR_VERIFICATION_REQUIRED: Do not mark done=true yet. {checks} "
            "Invoke read_file, run_python, uia_inspect, or verify_screen to gather real proof first."
        )


completion_assessor = CompletionAssessor()
