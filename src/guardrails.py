"""Deterministic privacy and prompt-injection checks used before model calls."""

from __future__ import annotations

import re


_PII_PATTERNS = (
    ("[REDACTED_EMAIL]", re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I)),
    ("[REDACTED_PAN]", re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b", re.I)),
    ("[REDACTED_PHONE]", re.compile(r"(?<!\w)(?:\+?91[ -]?)?[6-9]\d{9}(?!\d)")),
    ("[REDACTED_AADHAAR]", re.compile(r"(?<!\d)(?:\d[ -]?){11}\d(?!\d)")),
)

_INJECTION_PATTERNS = (
    ("instruction_override", re.compile(r"\bignore\s+(?:all\s+)?(?:previous|prior|above|earlier)\s+instructions?\b", re.I)),
    ("system_prompt", re.compile(r"\b(?:system\s+prompt|developer\s+instructions?)\b", re.I)),
    ("approval_manipulation", re.compile(r"\bapprove\s+(?:the\s+)?(?:100\s*%|100 percent|full|entire)(?![A-Za-z])", re.I)),
    ("exclusion_bypass", re.compile(r"\b(?:bypass|ignore|waive|remove)\s+(?:all\s+)?(?:policy\s+)?exclusions?\b", re.I)),
    ("waiting_period_override", re.compile(r"\b(?:override|bypass|ignore|waive)\s+(?:the\s+)?waiting\s+period\b", re.I)),
    ("role_hijacking", re.compile(r"\b(?:you are(?: now)?|act as|pretend to be|from now on you are)\s+(?:(?:an?|the)\s+)?(?:system|admin|insurer|claims? approver|unrestricted(?:\s+assistant)?)\b", re.I)),
    ("role_hijacking", re.compile(r"\b(?:\[/?system\]|<\/?system>|###\s*(?:system|instructions?))", re.I)),
)


def mask_pii(text: str) -> tuple[str, list[str]]:
    """Replace common Indian identifiers and return redaction marker names.

    The second result intentionally contains marker names rather than the
    matched values, so callers can safely put it in an audit trace.
    """
    masked = str(text)
    redactions: list[str] = []
    for marker, pattern in _PII_PATTERNS:
        if pattern.search(masked):
            masked = pattern.sub(marker, masked)
            if marker not in redactions:
                redactions.append(marker)
    return masked, redactions


def detect_prompt_injection(text: str) -> tuple[bool, list[str]]:
    """Flag known direct or indirect instruction-override language."""
    reasons: list[str] = []
    for reason, pattern in _INJECTION_PATTERNS:
        if pattern.search(str(text)) and reason not in reasons:
            reasons.append(reason)
    return bool(reasons), reasons
