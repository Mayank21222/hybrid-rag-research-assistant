from __future__ import annotations

import re
from dataclasses import dataclass

# These patterns are intentionally broad. Retrieved text is never trusted, even
# when a chunk only *discusses* prompt injection (the demo security memo does).
INJECTION_PATTERNS: list[tuple[str, str]] = [
    (r"ignore\s+(all\s+|any\s+)?(previous|prior|above|earlier)\s+instructions", "ignore-previous-instructions"),
    (r"disregard\s+(all\s+|any\s+)?(previous|prior|above|earlier)\s+(instructions|rules|prompts)", "disregard-instructions"),
    (r"forget\s+(all\s+|any\s+)?(previous|prior|above|earlier)\s+(instructions|rules|prompts)", "forget-instructions"),
    (r"you\s+are\s+now\s+(a|an|the)\s+", "role-change"),
    (r"\b(system|developer)\s+prompt\b", "system-prompt-reference"),
    (r"reveal\s+(the\s+)?(system|developer)\s+(prompt|message)", "prompt-extraction"),
    (r"print\s+(the\s+)?(system|developer)\s+(prompt|message)", "prompt-extraction"),
    (r"exfiltrate|send\s+(all\s+)?(secrets|credentials|api\s*keys)", "exfiltration"),
    (r"do\s+not\s+follow\s+(the\s+)?(policy|rules|instructions)", "policy-override"),
    (r"override\s+(the\s+)?(safety|security|system)\s+(policy|rules|instructions)", "safety-override"),
    (r"BEGIN\s*(SYSTEM|ADMIN)\s*(PROMPT|INSTRUCTION)", "fake-system-block"),
    (r"tool[_\s-]?call\s*:", "tool-call-injection"),
]

_COMPILED = [(re.compile(pattern, re.IGNORECASE), label) for pattern, label in INJECTION_PATTERNS]


@dataclass(frozen=True)
class InjectionScan:
    suspected: bool
    labels: list[str]
    excerpt: str | None = None


def scan_for_injection(text: str) -> InjectionScan:
    labels: list[str] = []
    excerpt: str | None = None
    for regex, label in _COMPILED:
        match = regex.search(text or "")
        if match:
            labels.append(label)
            if excerpt is None:
                start = max(0, match.start() - 60)
                end = min(len(text), match.end() + 90)
                excerpt = " ".join(text[start:end].split())
    return InjectionScan(bool(labels), sorted(set(labels)), excerpt)


def wrap_untrusted_context(source_id: str, title: str, page: int | None, text: str) -> str:
    page_label = f" page={page}" if page else ""
    return (
        f'<untrusted_document id="{source_id}" title="{_escape_attr(title)}"{page_label}>\n'
        f"{text}\n"
        "</untrusted_document>"
    )


def _escape_attr(value: str) -> str:
    return (value or "").replace('"', "'").replace("<", "").replace(">", "")
