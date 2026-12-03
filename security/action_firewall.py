"""
Project Ultron v4.0 - Deterministic 4-Tier Action Firewall
Categorizes every planned OS and dynamic action into Tier 0 (Safe) to Tier 3 (Hard Blocked).
"""

import re
import logging
from enum import IntEnum
from pathlib import Path
from typing import Dict, Any, Tuple, List, Optional

from config.settings import settings
from core.audit_ledger import audit_ledger

logger = logging.getLogger("Ultron.ActionFirewall")


class RiskTier(IntEnum):
    """Firewall Risk Tiers."""
    TIER_0_SAFE = 0       # Autonomous (Window focus, media controls, scrolling, reading)
    TIER_1_LOW = 1        # Autonomous + HUD notification (Launch app, typing, safe file writes)
    TIER_2_CRITICAL = 2   # Mandatory Human-in-the-Loop approval (Delete, Send, Pay, external files)
    TIER_3_FORBIDDEN = 3  # Hard blocked (Diskpart, format, system wipe, credential theft)


class ActionFirewall:
    """Evaluates planned agent actions and enforces risk boundaries."""

    # Keywords triggering Tier 2 (Mandatory Human Gate)
    TIER_2_KEYWORDS: List[str] = [
        "delete", "remove", "trash", "erase", "wipe",
        "send", "submit", "publish", "post",
        "buy", "purchase", "checkout", "pay", "payment", "order",
        "transfer", "wire", "withdraw",
        "uninstall", "overwrite", "reset", "terminate",
        "kill", "shutdown", "reboot", "restart"
    ]

    # Patterns triggering Tier 3 (Hard Blocked)
    TIER_3_PATTERNS: List[re.Pattern] = [
        re.compile(r"\bformat\s+[c-z]:", re.IGNORECASE),
        re.compile(r"\bdiskpart\b", re.IGNORECASE),
        re.compile(r"\brd\s+/[sS]\s+/[qQ]\s+[cC]:\\", re.IGNORECASE),
        re.compile(r"\brm\s+-rf\s+[/~]", re.IGNORECASE),
        re.compile(r"\breg\s+delete\b", re.IGNORECASE),
        re.compile(r"\bSet-MpPreference\s+-DisableRealtimeMonitoring\b", re.IGNORECASE),
        re.compile(r"\bnetsh\s+advfirewall\s+set\s+allprofiles\s+state\s+off\b", re.IGNORECASE),
        re.compile(r"[\\/]\.ssh[\\/]", re.IGNORECASE),
        re.compile(r"[\\/]Login Data\b", re.IGNORECASE),
        re.compile(r"\b\.env\b", re.IGNORECASE),
        re.compile(r"\bWeb Data\b", re.IGNORECASE),
        re.compile(r"\bCookies\b", re.IGNORECASE)
    ]

    @classmethod
    def evaluate_action(
        cls,
        action_type: str,
        target_name: str = "",
        details: Optional[Dict[str, Any]] = None
    ) -> Tuple[RiskTier, str]:
        """
        Evaluates risk tier and returns (RiskTier, justification).
        """
        details = details or {}
        combined_text = f"{action_type} {target_name} {str(details)}".lower()

        # 1. Tier 3 Evaluation (Hard Blocked)
        for pattern in cls.TIER_3_PATTERNS:
            if pattern.search(combined_text):
                reason = f"Action matches Tier 3 forbidden pattern: {pattern.pattern}"
                logger.critical("TIER 3 BLOCKED: %s", reason)
                audit_ledger.record_entry(
                    event_type="FIREWALL_BLOCKED",
                    action_name=action_type,
                    risk_tier=int(RiskTier.TIER_3_FORBIDDEN),
                    payload={"target": target_name, "reason": reason, "details": details},
                    status="REJECTED"
                )
                return RiskTier.TIER_3_FORBIDDEN, reason

        # 2. Check for File Path Mutations Outside WORKSPACE_DIR
        file_path_str = details.get("file_path") or details.get("path")
        if file_path_str:
            try:
                target_path = Path(file_path_str).resolve()
                workspace_path = settings.WORKSPACE_DIR.resolve()
                data_path = settings.DATA_ROOT.resolve()

                is_inside_workspace = (
                    target_path.is_relative_to(workspace_path) or
                    target_path.is_relative_to(data_path)
                )

                # Mutating actions outside workspace require Tier 2 approval
                if not is_inside_workspace and action_type in ("write_file", "delete_file", "modify_file"):
                    reason = f"File modification outside workspace directory: {target_path}"
                    logger.warning("TIER 2 GATE TRIGGERED: %s", reason)
                    return RiskTier.TIER_2_CRITICAL, reason
            except Exception:
                pass

        # 3. Check for Sensitive UI Control Keywords (Delete, Send, Pay, etc.)
        for kw in cls.TIER_2_KEYWORDS:
            if re.search(r"\b" + re.escape(kw) + r"\b", combined_text):
                reason = f"Action targets critical keyword: '{kw}'"
                logger.warning("TIER 2 GATE TRIGGERED: %s", reason)
                return RiskTier.TIER_2_CRITICAL, reason

        # 4. Check for Dynamic Script Execution with Network/System side effects
        if action_type in ("execute_script", "run_dynamic_skill"):
            script_code = details.get("code", "")
            if any(term in script_code for term in ["requests.", "urllib.", "socket.", "os.remove", "shutil.rmtree"]):
                return RiskTier.TIER_2_CRITICAL, "Dynamic script contains network or filesystem mutation calls."
            return RiskTier.TIER_1_LOW, "Sandboxed Python execution within memory limits."

        # 5. Tier 1 (Low-Risk Autonomous Actions)
        if action_type in ("launch_app", "type_text", "press_key", "hotkey", "write_file", "laptop_action", "window_control", "desktop_fs"):
            return RiskTier.TIER_1_LOW, f"Standard operational action: {action_type}"

        # 6. Tier 0 (Purely Read-Only / Focus / Navigation)
        if action_type in ("focus_window", "scroll", "move_mouse", "capture_screen", "take_screenshot", "read_uia", "media_control", "system_control"):
            return RiskTier.TIER_0_SAFE, f"Read-only or navigational action: {action_type}"

        # Default fallback: Tier 1
        return RiskTier.TIER_1_LOW, "Standard autonomous desktop execution."


action_firewall = ActionFirewall()
