"""PII detection and masking with safe placeholders."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class PIIMatch:
    category: str
    start: int
    end: int
    masked_value: str

    def to_dict(self) -> dict:
        return asdict(self)


PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("email", re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I)),
    ("url", re.compile(r"https?://\S+|www\.\S+", re.I)),
    ("ipv4", re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")),
    ("phone", re.compile(r"(?<!\d)(?:\+?90\s*)?(?:\(?0?5\d{2}\)?[\s.-]*)?\d{3}[\s.-]*\d{2}[\s.-]*\d{2}(?!\d)")),
    ("id_number", re.compile(r"(?<!\d)[1-9]\d{10}(?!\d)")),
)


def detect_and_redact(text: str) -> tuple[str, list[PIIMatch]]:
    matches: list[PIIMatch] = []
    spans: list[tuple[int, int, str]] = []
    for category, pattern in PATTERNS:
        for match in pattern.finditer(text):
            if any(match.start() < end and match.end() > start for start, end, _ in spans):
                continue
            spans.append((match.start(), match.end(), category))
    spans.sort()

    output: list[str] = []
    cursor = 0
    for start, end, category in spans:
        output.append(text[cursor:start])
        masked = f"[{category.upper()}]"
        output.append(masked)
        matches.append(PIIMatch(category=category, start=start, end=end, masked_value=masked))
        cursor = end
    output.append(text[cursor:])
    return "".join(output), matches

