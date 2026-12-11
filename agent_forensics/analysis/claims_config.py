from __future__ import annotations

from pydantic import BaseModel, Field


class ClaimsConfig(BaseModel):
    """Configuration for the unsupported-claim detector.

    The detector cannot judge whether an answer is *correct* (that needs an
    oracle). It only checks whether an answer asserts a completed action that
    the recorded tool activity does not support.
    """

    completion_verbs: tuple[str, ...] = Field(
        default=(
            "updated",
            "update",
            "sent",
            "send",
            "created",
            "create",
            "deleted",
            "delete",
            "booked",
            "book",
            "saved",
            "save",
            "completed",
            "complete",
            "done",
        ),
        description="Verbs that assert an action was performed. Matched as whole "
        "words, case-insensitive.",
    )

    claim_map: dict[str, str] = Field(
        default_factory=dict,
        description="Optional {phrase: tool_name}. If a phrase appears in the "
        "final answer, a successful call to tool_name is required.",
    )

    max_span_chars: int = Field(
        default=200,
        description="Maximum length of the claiming-text excerpt in evidence.",
    )
