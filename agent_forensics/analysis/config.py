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
