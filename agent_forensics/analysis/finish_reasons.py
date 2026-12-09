"""Provider-specific finish_reason normalization.

Kept deliberately small and auditable. Add rows here; never branch on
provider inside rules.

`normalize()` returns (canonical, recognized):
  canonical in {stop, length, tool_calls, content_filter}
  recognized = False  -> caller MUST emit UNRESOLVED (per spec).
"""

from __future__ import annotations

from typing import Optional

OPENAI: dict[str, str] = {
    "stop": "stop",
    "length": "length",
    "tool_calls": "tool_calls",
    "function_call": "tool_calls",  # legacy OpenAI
    "content_filter": "content_filter",
}

ANTHROPIC: dict[str, str] = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "max_tokens": "length",
    "tool_use": "tool_calls",
    "refusal": "content_filter",
}

GEMINI: dict[str, str] = {
    "STOP": "stop",
    "MAX_TOKENS": "length",
    "SAFETY": "content_filter",
    "RECITATION": "content_filter",
    # "OTHER" is a real Gemini value whose semantic is unspecified.
    # Per spec we must NOT silently map it — leave it unrecognized.
}

_TABLES: dict[str, dict[str, str]] = {
    "openai": OPENAI,
    "anthropic": ANTHROPIC,
    "google": GEMINI,
    "gemini": GEMINI,
}


def _canonical_for(raw: str, table: dict[str, str]) -> Optional[str]:
    return table.get(raw) or table.get(raw.lower())


def normalize(
    provider: Optional[str], raw: Optional[str]
) -> tuple[Optional[str], bool]:
    """Normalize a provider finish_reason.

    Returns (canonical_or_None, recognized).
    - raw is None / empty  -> (None, False)
    - provider known       -> look up only that table
    - provider unknown     -> look up all tables; conflicting canonical
                              meanings for the same raw value -> (None, False)
    """
    if not raw:
        return None, False

    key = (provider or "").strip().lower()
    if key in _TABLES:
        canon = _canonical_for(raw, _TABLES[key])
        return canon, canon is not None

    # Unknown provider — combined lookup with conflict detection.
    hits = {
        c
        for table in _TABLES.values()
        for c in [_canonical_for(raw, table)]
        if c is not None
    }
    if len(hits) == 1:
        return next(iter(hits)), True
    return None, False
