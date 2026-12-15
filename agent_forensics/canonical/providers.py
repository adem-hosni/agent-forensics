"""Classifier over :mod:`provider_data` (data in, class out; no rule logic)."""

from __future__ import annotations

from typing import Optional

from .provider_data import PROVIDER_DATA

PROVIDERS = tuple(sorted(PROVIDER_DATA))

_MODEL_PREFIXES: tuple[tuple[str, str], ...] = (
    ("claude", "anthropic"),
    ("gpt", "openai"),
    ("o1", "openai"),
    ("o3", "openai"),
    ("o4", "openai"),
    ("text-davinci", "openai"),
    ("gemini", "gemini"),
    ("models/gemini", "gemini"),
    ("mistral", "mistral"),
    ("mixtral", "mistral"),
    ("codestral", "mistral"),
    ("open-mistral", "mistral"),
    ("llama", "ollama"),
    ("qwen", "ollama"),
    ("gemma", "ollama"),
    ("phi", "ollama"),
)

_SYSTEM_ALIASES: dict[str, str] = {
    "openai": "openai",
    "anthropic": "anthropic",
    "google": "gemini",
    "google_genai": "gemini",
    "google-generativeai": "gemini",
    "vertex_ai": "gemini",
    "gemini": "gemini",
    "mistralai": "mistral",
    "mistral": "mistral",
    "ollama": "ollama",
    "ollama_chat": "ollama",
}


def provider_from_record(raw: Optional[str], model: Optional[str]) -> str:
    """Map the recorder's provider label (or its model name) to a provider."""
    key = (raw or "").strip().lower()
    if key in PROVIDER_DATA:
        return key
    if key in _SYSTEM_ALIASES:
        return _SYSTEM_ALIASES[key]
    return provider_from_model(model)


def provider_from_model(model: Optional[str]) -> str:
    name = (model or "").strip().lower()
    if not name:
        return "other"
    for prefix, provider in _MODEL_PREFIXES:
        if name.startswith(prefix):
            return provider
    if "/" in name:  # "provider/model" (Ollama tags, OpenRouter ids)
        head, tail = name.split("/", 1)
        if head in _SYSTEM_ALIASES:
            return _SYSTEM_ALIASES[head]
        return provider_from_model(tail)
    return "other"


def classify_finish(
    provider: str, raw: Optional[str], block_reason: Optional[str] = None
) -> str:
    """Map a raw provider value to an internal class.

    With no finish value at all (or an unlisted value for a provider without a
    default), returns ``unknown``; the detectors turn ``unknown`` into an
    unresolved note, never a finding. A block reason (Gemini ``promptFeedback``)
    is used when there is no candidate finish reason.
    """
    data = PROVIDER_DATA.get(provider)
    if data is None:
        # Unknown provider label: only a value that every table agrees on is
        # usable; anything else stays unknown (an unresolved note, not a finding).
        return _cross_provider_class(raw) if raw else "unknown"
    if raw is None:
        if block_reason:
            return data["no_candidates_classes"].get(block_reason, "unknown")
        return "unknown"
    table = data["raw_chat"]
    if raw in table:
        return table[raw]
    # Provider values are case-sensitive in the data file; try the exact key
    # only, then a case-insensitive unique match for robustness on raw JSON.
    hits = {cls for key, cls in table.items() if key.lower() == raw.lower()}
    if len(hits) == 1:
        return hits.pop()
    if block_reason:
        return data["no_candidates_classes"].get(block_reason, "unknown")
    return table.get("_default", "unknown")


def normalize(provider: Optional[str], raw: Optional[str]) -> tuple[Optional[str], bool]:
    """Legacy alias: ``(canonical, recognized)`` using the class table.

    Kept for callers written against ``analysis.finish_reasons.normalize``; the
    canonical detectors use :func:`classify_finish` directly.
    """
    if not raw:
        return None, False
    cls = classify_finish(provider or "other", raw)
    if cls == "unknown":
        return None, False
    return cls, True


def _cross_provider_class(raw: str) -> str:
    hits = {
        classify_finish(provider, raw)
        for provider in PROVIDER_DATA
        if raw in PROVIDER_DATA[provider]["raw_chat"]
    }
    hits.discard("unknown")
    return hits.pop() if len(hits) == 1 else "unknown"


def is_truncated(provider: str, raw: Optional[str]) -> bool:
    return classify_finish(provider, raw) == "truncated"


def incomplete_reason_class(provider: str, reason: Optional[str]) -> Optional[str]:
    if not reason:
        return None
    data = PROVIDER_DATA.get(provider) or {}
    return data.get("incomplete_reasons", {}).get(reason)


__all__ = [
    "PROVIDERS",
    "classify_finish",
    "incomplete_reason_class",
    "is_truncated",
    "provider_from_model",
    "provider_from_record",
]
