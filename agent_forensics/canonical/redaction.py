"""Redaction for report output (``--redact``).

Deterministic and consistent: the same secret value always gets the same
placeholder (``<EMAIL_1>``), placeholders are numbered in order of first
appearance, and the input file is never modified (redaction runs on a copy of
the rendered report / serialized findings).

Extensible through a JSON config file: ``{"extra_patterns": ["<regex>"]}``;
extra patterns use the placeholder name ``<CUSTOM_n>``.
"""

from __future__ import annotations

import json
import re
from typing import Any, Iterable

from pydantic import BaseModel, Field

from .schema import Trace

_B64 = r"[A-Za-z0-9+/=]{32,}"

# Ordered rules: the first matching rule claims a span. Every rule carries the
# placeholder label that prefixes its per-value counter.
DEFAULT_RULES: list[tuple[str, str]] = [
    (
        "EMAIL",
        r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}",
    ),
    (
        "JWT",
        r"eyJ[A-Za-z0-9_\-]{5,}\.[A-Za-z0-9_\-]{5,}\.[A-Za-z0-9_\-]{5,}",
    ),
    (
        "URL_CREDS",
        r"[A-Za-z][A-Za-z0-9+.\-]*://[^/\s:@]+:[^/\s@]+@[^\s\"'<>]+",
    ),
    (
        "BEARER",
        r"(?i)\bBearer\s+[A-Za-z0-9\-._~+/]+=*",
    ),
    (
        "AWS_KEY",
        r"\b(?:AKIA|ASIA|AGPA|AIDA|AROA|ANPA|ANVA|AIPA)[0-9A-Z]{16}\b",
    ),
    (
        "OPENAI_KEY",
        r"\bsk-[A-Za-z0-9_\-]{16,}",
    ),
    (
        "ANTHROPIC_KEY",
        r"\bsk-ant-[A-Za-z0-9_\-]{16,}",
    ),
    (
        "GOOGLE_KEY",
        r"\bAIza[0-9A-Za-z_\-]{30,}",
    ),
    (
        "HEX",
        r"\b[0-9a-fA-F]{32,}\b",
    ),
    (
        "BASE64",
        _B64,
    ),
    (
        "DIGITS",
        r"\b\d{9,}\b",
    ),
]


class RedactionConfig(BaseModel):
    enabled: bool = True
    extra_patterns: list[str] = Field(default_factory=list)


def _rules(config: RedactionConfig) -> list[tuple[str, re.Pattern[str]]]:
    rules = [(label, re.compile(rx)) for label, rx in DEFAULT_RULES]
    rules += [
        ("CUSTOM", re.compile(rx)) for rx in config.extra_patterns
    ]
    return rules


class Redactor:
    """Consistent placeholder redaction over strings and JSON-like values."""

    def __init__(self, config: RedactionConfig | None = None):
        self.config = config or RedactionConfig()
        self._rules = _rules(self.config)
        self._by_value: dict[str, str] = {}
        self._counters: dict[str, int] = {}

    # -- one string -------------------------------------------------------
    def _placeholder(self, label: str, value: str) -> str:
        if value in self._by_value:
            return self._by_value[value]
        self._counters[label] = self._counters.get(label, 0) + 1
        token = f"<{label}_{self._counters[label]}>"
        self._by_value[value] = token
        return token

    def redact_text(self, text: str) -> str:
        if not self.config.enabled or not text:
            return text
        # Collect spans from all rules, keep the earliest/leftmost claim.
        spans: list[tuple[int, int, str, str]] = []
        for label, rx in self._rules:
            for m in rx.finditer(text):
                if m.group(0):
                    spans.append((m.start(), m.end(), label, m.group(0)))
        if not spans:
            return text
        spans.sort(key=lambda s: (s[0], -(s[1] - s[0])))
        chosen: list[tuple[int, int, str, str]] = []
        last_end = -1
        for span in spans:
            if span[0] >= last_end:
                chosen.append(span)
                last_end = span[1]
        out: list[str] = []
        pos = 0
        for start, end, label, value in chosen:
            out.append(text[pos:start])
            out.append(self._placeholder(label, value))
            pos = end
        out.append(text[pos:])
        return "".join(out)

    # -- nested values ----------------------------------------------------
    def redact_value(self, value: Any) -> Any:
        if isinstance(value, str):
            return self.redact_text(value)
        if isinstance(value, dict):
            return {self.redact_text(str(k)): self.redact_value(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [self.redact_value(v) for v in value]
        return value

    def redact_findings(self, findings: Iterable[Any]) -> list[Any]:
        """Return copies of finding dicts with every excerpt redacted."""
        out: list[Any] = []
        for finding in findings:
            data = finding.model_dump(mode="json") if hasattr(finding, "model_dump") else dict(finding)
            for bucket in ("evidence", "contradicting_evidence"):
                for item in data.get(bucket) or []:
                    if "excerpt" in item:
                        item["excerpt"] = self.redact_text(str(item["excerpt"]))
            if "explanation" in data:
                data["explanation"] = self.redact_text(str(data["explanation"]))
            out.append(data)
        return out


def redact_json(text: str, config: RedactionConfig | None = None) -> str:
    """Redact every string in a JSON document and re-serialize deterministically."""
    payload = Redactor(config).redact_value(json.loads(text))
    return json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=False) + "\n"


def redact_trace(trace: Trace, config: RedactionConfig | None = None) -> Trace:
    """Return a deep copy of ``trace`` with secret-shaped strings redacted.

    The original trace is not modified. ``Redactor.redact_value`` walks every
    string *value* through the same rules as ``redact_json``; dict keys such as
    step ids, field names and extra-key names are kept. The returned trace
    validates against the schema, so ``redact_trace(t).canonical_json()`` is a
    redacted trace file that can be reviewed and shared.
    """
    redactor = Redactor(config)
    data = redactor.redact_value(trace.model_dump(mode="json"))
    return Trace.model_validate(data)


__all__ = ["DEFAULT_RULES", "RedactionConfig", "Redactor", "redact_json", "redact_trace"]
