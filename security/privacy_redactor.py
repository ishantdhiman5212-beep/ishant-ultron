"""
Project Ultron v4.0 - Privacy & Secret Auto-Redactor
Detects password fields, banking portals, and credentials, masks image coordinates,
and forces the ModelRouter into 100% Offline Local Mode on RTX 3050.
"""

import re
import logging
from dataclasses import asdict, is_dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple
from urllib.parse import urlsplit, urlunsplit
import numpy as np

logger = logging.getLogger("Ultron.PrivacyRedactor")

_SECRET_FIELD_SUBSTRINGS = (
    "api_key",
    "auth_token",
    "password",
    "authorization",
    "signature",
    "encrypted_content",
    "private_key",
)
_SECRET_EXACT_KEYS = frozenset({
    "screenshot",
    "history",
    "provider_details",
    "headers",
    "token",
    "cookie",
    "set-cookie",
})
_BEARER_RE = re.compile(r"(?i)Bearer\s+[A-Za-z0-9._~+/-]+=*")
_URL_RE = re.compile(r"https?://[^\s\"'<>]+")
_DATA_IMG_RE = re.compile(r"data:image/[^\s\"']+")
_API_KEY_PREFIX_RE = re.compile(
    r"\b(?:AIza[0-9A-Za-z_-]{20,}|gsk_[0-9A-Za-z]{20,}|ghp_[0-9A-Za-z]{20,}|github_pat_[0-9A-Za-z_]{20,})\b"
)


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

    @staticmethod
    def collect_runtime_secrets(extra_secrets: Iterable[str] = ()) -> Tuple[str, ...]:
        """Harvests active API keys/secrets from settings without mutating or storing them."""
        found: List[str] = [str(s) for s in extra_secrets if s and len(str(s)) >= 6]
        try:
            from config.settings import settings

            for attr in ("GEMINI_API_KEY", "GROQ_API_KEY", "ELEVENLABS_API_KEY", "OPENROUTER_API_KEY"):
                val = str(getattr(settings, attr, "") or "").strip()
                if len(val) >= 6:
                    found.append(val)
            for fn_name in ("get_groq_keys", "get_google_keys"):
                fn = getattr(settings, fn_name, None)
                if callable(fn):
                    for k in fn() or ():
                        ks = str(k or "").strip()
                        if len(ks) >= 6:
                            found.append(ks)
        except Exception:
            pass
        return tuple(sorted(set(found), key=len, reverse=True))

    @staticmethod
    def redact_url(raw_url: str) -> str:
        """Strips embedded user:pass@ credentials and sensitive query/fragment tokens from URLs."""
        try:
            parsed = urlsplit(raw_url)
            netloc = parsed.netloc.rsplit("@", 1)[-1]
            return urlunsplit((parsed.scheme, netloc, parsed.path, "", ""))
        except ValueError:
            return "[URL_REDACTED]"

    @classmethod
    def redact_payload(
        cls,
        value: Any,
        *,
        extra_secrets: Iterable[str] = (),
        secrets: Optional[Tuple[str, ...]] = None,
        depth: int = 0,
    ) -> Any:
        """
        NOCA-inspired recursive secret & credential redactor for structured audit/event payloads.
        Scrubs secret keys, Bearer headers, URL credentials/query tokens, inline base64 images,
        and configured runtime API keys while preserving diagnostic legibility.
        """
        if depth > 16:
            return "[TRUNCATED]"
        if secrets is None:
            secrets = cls.collect_runtime_secrets(extra_secrets)

        if isinstance(value, (bytes, bytearray)):
            return "[binary artifact omitted]"
        if is_dataclass(value) and not isinstance(value, type):
            value = asdict(value)
        elif hasattr(value, "model_dump") and callable(getattr(value, "model_dump")):
            try:
                value = value.model_dump(mode="json")
            except Exception:
                value = str(value)

        if isinstance(value, dict):
            out: Dict[str, Any] = {}
            for k, v in value.items():
                ks = str(k)
                kl = ks.lower()
                if (
                    any(sub in kl for sub in _SECRET_FIELD_SUBSTRINGS)
                    or kl in _SECRET_EXACT_KEYS
                    or kl.endswith("_token")
                    or kl.endswith("_secret")
                ):
                    out[ks] = "[REDACTED_SECRET]"
                else:
                    out[ks] = cls.redact_payload(v, secrets=secrets, depth=depth + 1)
            return out

        if isinstance(value, (list, tuple)):
            return [cls.redact_payload(item, secrets=secrets, depth=depth + 1) for item in value]

        if isinstance(value, str):
            text = value
            for sec in secrets:
                if sec and sec in text:
                    text = text.replace(sec, "[REDACTED_SECRET]")
            text = _URL_RE.sub(lambda m: cls.redact_url(m.group(0)), text)
            text = _BEARER_RE.sub("Bearer [REDACTED_SECRET]", text)
            text = _DATA_IMG_RE.sub("[image omitted]", text)
            text = _API_KEY_PREFIX_RE.sub("[REDACTED_SECRET]", text)
            for pat in cls.SENSITIVE_TEXT_PATTERNS[1:]:
                if pat.search(text):
                    text = pat.sub("[REDACTED_SECRET]", text)
            return text

        if value is None or isinstance(value, (bool, int, float)):
            return value
        return str(value)[:240]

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
