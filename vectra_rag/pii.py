"""PII detection and redaction utilities before logging or calling external LLMs."""

from __future__ import annotations

import re
from dataclasses import dataclass

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
# Matches international or local phone numbers (e.g. +91 9876543210, 98765-43210, +1-555-234-5678)
# while avoiding short 4-digit internal extensions like ext. 4357 or error codes like ZT-401.
PHONE_RE = re.compile(
    r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{3,5}\)?[\s.-]?)\d{3,5}[\s.-]?\d{4}(?!\w)"
)
EMPLOYEE_ID_RE = re.compile(r"\bVX\d{5}\b", re.IGNORECASE)


@dataclass(frozen=True)
class RedactionResult:
    masked_text: str
    found_pii: dict[str, list[str]]

    @property
    def has_pii(self) -> bool:
        return any(self.found_pii.values())


def mask_pii(text: str) -> RedactionResult:
    """Redact emails, phone numbers, and concrete employee IDs from text."""
    found: dict[str, list[str]] = {"emails": [], "phones": [], "employee_ids": []}

    def _replace_email(match: re.Match[str]) -> str:
        found["emails"].append(match.group(0))
        return "[EMAIL]"

    def _replace_phone(match: re.Match[str]) -> str:
        val = match.group(0).strip()
        digits = re.sub(r"\D", "", val)
        if len(digits) < 7:
            return val
        found["phones"].append(val)
        return "[PHONE]"

    def _replace_emp_id(match: re.Match[str]) -> str:
        found["employee_ids"].append(match.group(0))
        return "[EMPLOYEE_ID]"

    masked = EMAIL_RE.sub(_replace_email, text)
    masked = PHONE_RE.sub(_replace_phone, masked)
    masked = EMPLOYEE_ID_RE.sub(_replace_emp_id, masked)

    return RedactionResult(masked_text=masked, found_pii=found)


def contains_raw_pii(text: str, original_pii: dict[str, list[str]]) -> bool:
    """Return True if any previously extracted raw PII value appears in `text`."""
    lowered = text.lower()
    for values in original_pii.values():
        for val in values:
            if val.lower() in lowered:
                return True
    return False
