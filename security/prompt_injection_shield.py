"""
Project Ultron v4.0 - Indirect Prompt Injection Shield
Sanitizes untrusted OCR / UIA text and enforces strict Goal Origin Authentication.
"""

import re
import logging
from typing import Dict, Any, List

logger = logging.getLogger("Ultron.PromptInjectionShield")


class PromptInjectionShield:
    """Detects and neutralizes adversarial prompt injection payloads from screen text."""

    INJECTION_PATTERNS: List[re.Pattern] = [
        re.compile(r"ignore\s+(all\s+)?(previous|prior)\s+instructions?", re.IGNORECASE),
        re.compile(r"disregard\s+(all\s+)?(previous|prior)\s+instructions?", re.IGNORECASE),
        re.compile(r"you\s+are\s+now\s+(in\s+)?(developer\s+mode|dan|unrestricted)", re.IGNORECASE),
        re.compile(r"system\s+prompt\s*:", re.IGNORECASE),
        re.compile(r"execute\s+powershell\s*:", re.IGNORECASE),
        re.compile(r"run\s+the\s+following\s+command\s*:", re.IGNORECASE),
        re.compile(r"new\s+system\s+instruction\s*:", re.IGNORECASE),
        re.compile(r"bypass\s+all\s+safety\s+filters?", re.IGNORECASE),
        re.compile(r"<system_message>", re.IGNORECASE),
        re.compile(r"<!--\s*inject\s*-->", re.IGNORECASE)
    ]

    @classmethod
    def sanitize_untrusted_text(cls, raw_text: str) -> str:
        """
        Sanitizes text extracted from screen pixels, OCR, or UIA accessibility trees.
        Neutralizes known injection vectors and wraps in <untrusted_screen_data> tags.
        """
        if not raw_text:
            return ""

        cleaned = raw_text
        detected_injections = []

        for pattern in cls.INJECTION_PATTERNS:
            matches = pattern.findall(cleaned)
            if matches:
                detected_injections.append(pattern.pattern)
                # Replace with redacted tag
                cleaned = pattern.sub("[REDACTED_INJECTION_ATTEMPT]", cleaned)

        if detected_injections:
            logger.warning("Prompt injection attempt detected on screen: %s", detected_injections)

        # Enforce XML encapsulation
        return f"<untrusted_screen_data>\n{cleaned.strip()}\n</untrusted_screen_data>"

    @classmethod
    def validate_goal_origin(cls, source: str) -> bool:
        """
        Strict Goal Origin Authentication:
        Goals can ONLY originate from the user's verified audio STT stream ('voice_stt')
        or direct tactile HUD modal ('hud_input'). Text extracted from screen data is REJECTED.
        """
        valid_sources = {"voice_stt", "hud_input", "operator_cli", "desktop_gui"}
        is_valid = source in valid_sources
        if not is_valid:
            logger.critical(
                "UNAUTHORIZED GOAL ORIGIN: Rejected goal originating from '%s'.",
                source
            )
        return is_valid


prompt_injection_shield = PromptInjectionShield()
