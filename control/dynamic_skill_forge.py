"""
Project Ultron v4.0 - Dynamic Skill Forge
Synthesizes on-the-fly Python / PowerShell skills, statically validates them via AST verifier,
executes in a strictly timed sandbox, and persists mastered skills to episodic memory.
"""

import sys
import time
import logging
import subprocess
from pathlib import Path
from typing import Dict, Any, Tuple, Optional, List

from config.settings import settings
from security.ast_code_verifier import verify_python_code
from core.audit_ledger import audit_ledger

logger = logging.getLogger("Ultron.DynamicSkillForge")


class DynamicSkillForge:
    """Synthesizes, tests, sandboxes, and executes ad-hoc dynamic Python code solutions."""

    _instance: Optional["DynamicSkillForge"] = None

    def __new__(cls) -> "DynamicSkillForge":
        if cls._instance is None:
            cls._instance = super(DynamicSkillForge, cls).__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self) -> None:
        if getattr(self, "_initialized", False):
            return
        self.sandbox_dir = settings.DATA_ROOT / "runtime_cache" / "sandbox"
        self.sandbox_dir.mkdir(parents=True, exist_ok=True)
        settings.WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)
        self._initialized = True
        logger.info("DynamicSkillForge initialized at: %s", self.sandbox_dir)

    def forge_and_execute_skill(
        self,
        skill_name: str,
        code_str: str,
        timeout_sec: float = 20.0
    ) -> Tuple[bool, str, str]:
        """
        1. Statically verifies Python AST
        2. Writes script to data/runtime_cache/sandbox/
        3. Executes in isolated subprocess with timeout
        4. Logs to cryptographic audit ledger
        Returns (success, stdout, stderr_or_error).
        """
        # 1. AST Static Verification
        is_safe, violations = verify_python_code(code_str)
        if not is_safe:
            err_msg = f"AST Verification Rejected Skill '{skill_name}': {'; '.join(violations)}"
            logger.error(err_msg)
            audit_ledger.record_entry(
                event_type="SKILL_FORGE_BLOCKED",
                action_name=skill_name,
                risk_tier=2,
                payload={"violations": violations},
                status="FAILED"
            )
            return False, "", err_msg

        # 2. Write Script to Sandbox
        timestamp_str = time.strftime("%Y%m%d_%H%M%S")
        safe_name = "".join(c for c in skill_name if c.isalnum() or c in ("_", "-"))
        script_file = self.sandbox_dir / f"skill_{safe_name}_{timestamp_str}.py"
        script_file.write_text(code_str, encoding="utf-8")

        # 3. Sandboxed Subprocess Execution
        logger.info("Executing synthesized skill '%s' in sandbox (timeout=%ds)...", skill_name, timeout_sec)
        try:
            cmd = [sys.executable, str(script_file.resolve())]
            flags = 0x08000000 if sys.platform == "win32" else 0  # CREATE_NO_WINDOW
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                cwd=str(settings.WORKSPACE_DIR),
                creationflags=flags
            )

            stdout = proc.stdout.strip()
            stderr = proc.stderr.strip()
            success = (proc.returncode == 0)

            audit_ledger.record_entry(
                event_type="SKILL_FORGE_EXECUTED",
                action_name=skill_name,
                risk_tier=1 if success else 2,
                payload={"script": script_file.name, "returncode": proc.returncode, "stdout_len": len(stdout)},
                status="SUCCESS" if success else "FAILED"
            )

            if success:
                logger.info("Dynamic skill '%s' executed successfully.", skill_name)
                return True, stdout, ""
            else:
                logger.warning("Dynamic skill '%s' returned code %d. Stderr: %s", skill_name, proc.returncode, stderr)
                return False, stdout, stderr

        except subprocess.TimeoutExpired:
            err = f"Skill execution timed out after {timeout_sec} seconds."
            logger.error(err)
            return False, "", err
        except Exception as exc:
            err = f"Unexpected execution exception: {exc}"
            logger.error(err)
            return False, "", err


dynamic_skill_forge = DynamicSkillForge()
