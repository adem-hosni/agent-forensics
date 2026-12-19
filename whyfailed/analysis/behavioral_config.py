from __future__ import annotations

from pydantic import BaseModel, Field


class BehavioralConfig(BaseModel):
    """Thresholds for the final-answer detector (failure classes 1 and 5).

    This detector does not judge whether an answer is *correct* — that needs an
    oracle and an LLM call, which the project forbids. It only checks whether a
    completed run produced a usable final answer and whether that answer
    directly contradicts a decision-like fact the run itself fetched.
    """

    max_answer_chars: int = Field(
        default=2000,
        description="Only the first N characters of the final answer are scanned "
        "for contradictions. Default 2000.",
    )
    placeholder_answers: list[str] = Field(
        default_factory=lambda: [
            "",
            "[no answer]",
            "no answer",
            "n/a",
            "na",
            "i don't know",
            "i do not know",
            "unable to answer",
            "cannot answer",
            "can't answer",
        ],
        description="Normalized final answers that mean 'no usable answer'.",
    )
