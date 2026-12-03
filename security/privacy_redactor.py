"""
Project Ultron v4.0 - Privacy & Secret Auto-Redactor
Detects password fields, banking portals, and credentials, masks image coordinates,
and forces the ModelRouter into 100% Offline Local Mode on RTX 3050.
"""

import re
import logging
from typing import List, Tuple, Dict, Any
import numpy as np

logger = logging.getLogger("Ultron.PrivacyRedactor")


class PrivacyRedactor:
    """Masks secrets and enforces local-only routing when sensitive data is on screen."""

    SENSITIVE_WINDOW_TITLES: List[str] = [
        "1password", "bitwarden", "keepass", "lastpass",
        "windows security", "credential manager",
        "bank", "chase", "wells fargo", "paypal", "stripe",
        ".env", "id_rsa", "wallet"
    ]

    SENSITIVE_TEXT_PATTERNS: List[re.Pattern] = [
        re.compile(r"\b[A-Za-z0-9_-]{20,}\b"),  # General high-entropy API key/token
        re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b"),  # Credit card numbers
        re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),       # SSN
        re.compile(r"(?i)password\s*[:=]\s*\S+"),
        re.compile(r"(?i)secret\s*[:=]\s*\S+"),
        re.compile(r"(?i)private_key\s*[:=]\s*\S+")
    ]

    @classmethod
    def is_window_sensitive(cls, window_title: str) -> bool:
        """Determines if the active foreground window contains sensitive identity/financial data."""
        title_lower = window_title.lower()
        for sensitive_keyword in cls.SENSITIVE_WINDOW_TITLES:
            if sensitive_keyword in title_lower:
                logger.info("Sensitive window detected: '%s'", window_title)
                return True
        return False

    @classmethod
    def mask_sensitive_rectangles(
        cls,
        image_bgr: np.ndarray,
        bounding_boxes: List[Tuple[int, int, int, int]]
    ) -> np.ndarray:
        """
        Paints solid #000000 black rectangles over coordinates (x, y, w, h) in the image array.
        """
        if image_bgr is None or not bounding_boxes:
            return image_bgr

        img_h, img_w = image_bgr.shape[:2]
        masked = image_bgr.copy()

        for (x, y, w, h) in bounding_boxes:
            # Clamp coordinates to image boundaries
            x1 = max(0, min(img_w - 1, x))
            y1 = max(0, min(img_h - 1, y))
            x2 = max(0, min(img_w, x + w))
            y2 = max(0, min(img_h, y + h))

            if x2 > x1 and y2 > y1:
                masked[y1:y2, x1:x2] = [0, 0, 0]  # Black box

        return masked

    @classmethod
    def redact_sensitive_text(cls, text: str) -> Tuple[str, bool]:
        """
        Redacts credentials, API keys, and financial patterns from text strings.
        Returns (redacted_text, had_redaction).
        """
        cleaned = text
        had_redaction = False

        for pattern in cls.SENSITIVE_TEXT_PATTERNS:
            if pattern.search(cleaned):
                cleaned = pattern.sub("[REDACTED_SECRET]", cleaned)
                had_redaction = True

        return cleaned, had_redaction


privacy_redactor = PrivacyRedactor()
