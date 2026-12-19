from __future__ import annotations

from pydantic import BaseModel, Field


class AnomalyConfig(BaseModel):
    """Thresholds for the LLM-response detector.

    All defaults are documented; pass a different instance to override.
    """

    # Rule 8 degenerate_output — consecutive identical assistant message
    # or identical tool-call arguments.
    degenerate_min_repeats: int = Field(
        default=3,
        description="N consecutive identical AIMessage signatures (text + tool_calls) "
        "before flagging. Default 3.",
    )
    # Rule 8 degenerate_output — repeated lines within one response.
    degenerate_min_lines: int = Field(
        default=5, description="Minimum non-empty lines to consider line repetition."
    )
    degenerate_line_repeat_ratio: float = Field(
        default=0.6,
        description="Dominant non-empty line must occupy >= this fraction of lines.",
    )

    # Rule 4 reasoning_budget_exhausted
    reasoning_near_limit_ratio: float = Field(
        default=0.9,
        description="Reasoning tokens / completion cap >= this ratio counts as "
        "'nearly all of the completion limit'. Default 0.9.",
    )
    reasoning_max_visible_tokens: int = Field(
        default=20,
        description="Visible output tokens at or below this count is 'little or no "
        "visible text'. Default 20.",
    )

    # Rule R03 context_window_pressure — prompt tokens vs known context window.
    context_window_ratio: float = Field(
        default=0.9,
        description="Flag when prompt_tokens >= this fraction of the model context "
        "window. Default 0.9.",
    )

    # Rule R06 refusal / safety patterns (text side; content_filter is separate).
    refusal_patterns: list[str] = Field(
        default_factory=lambda: [
            "i can't help with",
            "i cannot help with",
            "i can't assist with",
            "i cannot assist with",
            "i'm sorry, but",
            "i am sorry, but",
            "i'm not able to",
            "i am not able to",
            "i won't be able to",
            "i must decline",
            "i cannot provide",
            "i can't provide",
            "as an ai",
            "i'm unable to",
            "i am unable to",
        ],
        description="Case-insensitive substrings that signal a refusal. "
        "Confirm the list against your provider.",
    )

    # Rule R09 json_wrapped — strict JSON expected but fenced/prose-wrapped.
    json_fence_prose_enabled: bool = Field(
        default=True,
        description="Flag JSON wrapped in markdown fences or surrounded by prose "
        "when strict JSON was expected.",
    )

    # Rule R15 repeated_tool_call — identical (name, normalized args) within run.
    repeated_tool_call_min: int = Field(
        default=3,
        description="N identical (name, normalized args) tool calls in one run "
        "before flagging a possible loop. Default 3.",
    )

    # Rule R16 near_duplicate_responses — similarity ratio across consecutive calls.
    near_duplicate_ratio: float = Field(
        default=0.9,
        description="difflib.SequenceMatcher ratio at or above which two responses "
        "in the same node are 'near-identical'. Default 0.9.",
    )
    near_duplicate_min_repeats: int = Field(
        default=3,
        description="N consecutive near-identical responses before flagging. "
        "Default 3.",
    )

    # Rule R17 degenerate_ngram — repeated n-gram inside one response.
    degenerate_ngram_size: int = Field(
        default=8, description="Word n-gram size for intra-response repetition."
    )
    degenerate_ngram_min_repeats: int = Field(
        default=4,
        description="Flag when the same n-gram repeats at least this many times "
        "in one response. Default 4.",
    )

    # Rule R18 tool_output_drift is owned by tool_drift; the llm detector only
    # correlates it. Reserved for future thresholds.
    # Rule R19 ignores_tool_error — error-ish tokens a response should contain.
    tool_error_ack_tokens: list[str] = Field(
        default_factory=lambda: [
            "error",
            "failed",
            "failure",
            "exception",
            "could not",
            "couldn't",
            "unable",
            "not found",
            "denied",
            "invalid",
            "timed out",
            "timeout",
            "retry",
            "try again",
            "unfortunately",
            "problem",
        ],
        description="Tokens that count as acknowledging a prior tool error.",
    )

    # Rule R20 reasoning_channel_tool_call — raw reasoning/analysis extras that
    # contain a call-shaped string naming a declared tool, while the parsed
    # message carries no tool_calls. The field names providers use for the
    # reasoning channel differ, so this is a configurable allowlist.
    reasoning_call_fields: list[str] = Field(
        default_factory=lambda: [
            "reasoning_content",
            "reasoning",
            "thinking",
            "analysis",
            "thought",
        ],
        description="additional_kwargs / response_metadata field names that may "
        "carry a call emitted in the reasoning channel (e.g. "
        "'to=functions.<tool> {...}'). Confirm the list against your provider.",
    )
    reasoning_call_pattern: str = Field(
        default=r"(?i)\bto\s*=\s*(?:functions\.)?(?P<tool>[A-Za-z_][A-Za-z0-9_.]*)\s*[({]",
        description="Regex whose named group 'tool' captures the tool named in a "
        "call-shaped substring. Default matches the 'to=functions.<tool>(...)' / "
        "'to=<tool> {...}' envelope used by served reasoning models.",
    )

    # Global evidence excerpt cap for the findings this detector emits.
    max_excerpt_chars: int = Field(
        default=240, description="Fixed truncation length for evidence excerpts."
    )

