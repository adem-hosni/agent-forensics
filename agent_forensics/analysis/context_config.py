from __future__ import annotations

from pydantic import BaseModel, Field


class PromptDiffConfig(BaseModel):
    max_evidence_chars: int = Field(
        default=2000,
        description="Maximum characters of an excerpt / unified-diff included in a finding.",
    )
    max_diff_lines: int = Field(
        default=40,
        description="Maximum unified-diff lines included per changed segment.",
    )
    treat_unknown_role_as_other: bool = Field(
        default=True,
        description="If True, messages without a recognised role go to 'unknown'.",
    )
    volatile_patterns: list[str] = Field(
        default_factory=lambda: [
            r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}",
            r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z?",
            r"\b\d{10,}\b",
        ],
        description="Applied on a copy of segment content before hashing; raw text "
        "is kept in evidence.",
    )


# Minimal context-window table — verify before relying.
_CONTEXT_WINDOWS: dict[str, int] = {
    # OpenAI
    "gpt-4o": 128_000,
    "gpt-4o-mini": 128_000,
    "gpt-4-turbo": 128_000,
    "gpt-4": 8_192,
    "gpt-3.5-turbo": 16_385,
    # Anthropic
    "claude-3-opus": 200_000,
    "claude-3-sonnet": 200_000,
    "claude-3-haiku": 200_000,
    "claude-3-5-sonnet": 200_000,
    "claude-3-7-sonnet": 200_000,
    # Google
    "gemini-1.5-pro": 1_000_000,
    "gemini-1.5-flash": 1_000_000,
}


class ContextChecksConfig(BaseModel):
    max_evidence_chars: int = Field(
        default=400,
        description="Maximum characters of any excerpt placed in evidence.",
    )
    min_substring_needle_len: int = Field(
        default=2,
        description="Shortest value eligible for ungrounded-argument substring matching.",
    )
    min_ungrounded_arg_value_len: int = Field(
        default=6,
        description="Tool-arg value must be at least this long to be checked for ungroundedness.",
    )
    token_budget_threshold: float = Field(
        default=0.85,
        description="Flag if total approximate tokens / context window exceeds this.",
    )
    token_segment_share_threshold: float = Field(
        default=0.50,
        description="Flag if a single segment category exceeds this share of the window.",
    )
    supersession_markers: list[str] = Field(
        default_factory=lambda: ["deprecated", "superseded", "no longer", "obsolete"],
        description="Substrings whose presence marks a segment as superseding earlier values.",
    )
    truncation_markers: list[str] = Field(
        default_factory=lambda: [
            "[truncated]",
            "[TRUNCATED]",
            "... [truncated]",
            "<truncated>",
            "[snip]",
            "... (omitted)",
        ],
        description="Substrings whose presence marks a segment as truncated.",
    )
    superseded_keys: list[str] = Field(
        default_factory=lambda: ["status", "state"],
        description="Field names whose differing earlier/later values indicate supersession.",
    )
    context_windows: dict[str, int] = Field(
        default_factory=lambda: dict(_CONTEXT_WINDOWS),
        description="Model name -> context window size. 'verify before relying'. "
        "Substring-matched against model_name (longest match wins).",
    )
    context_window_verified: bool = Field(
        default=False,
        description="Set to True once the table has been checked against the provider docs.",
    )
    decision_adjacency_calls: int = Field(
        default=2,
        description="A finding whose segment is within this many LLM calls of the "
        "decision step is eligible for SUSPECTED escalation.",
    )
    # Rule context_checks.state_prompt_divergence — compare a key: value pair in
    # the assembled prompt against the newest value of the same key in recorded
    # state. Only enabled when state_history/final_state are recorded.
    state_divergence_enabled: bool = Field(
        default=True,
        description="Compare policy-like 'key: value' pairs in the decision "
        "prompt against the newest value for the same key in state_history / "
        "final_state; a disagreement with no supersession marker is stale context.",
    )
    state_divergence_min_value_len: int = Field(
        default=1,
        description="Ignore prompt values shorter than this (avoids empty/boolean "
        "noise). Default 1 keeps single-digit numerics like '0.5'.",
    )
