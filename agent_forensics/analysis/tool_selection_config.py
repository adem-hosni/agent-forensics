from __future__ import annotations

from pydantic import BaseModel, Field


class ToolSelectionConfig(BaseModel):
    """Thresholds for the wrong-tool-selection detector (failure class 2).

    Every rule is deterministic and reasoned from recorded data only.
    """

    # Rule 2 tool_mismatch_vs_baseline needs at least this many successful
    # baselines that all agree on the tool used at the same step before the
    # mismatch is reported. One baseline is a hint, several are a pattern.
    min_baselines_agreement: int = Field(
        default=1,
        description="Number of baselines that must agree on the baseline tool "
        "choice at a step before a differing failing-run choice is flagged.",
    )
    # Only flag a schema violation when the recorded schema actually constrains
    # the argument in question. Set False to also report unknown keys even when
    # the schema does not forbid additional properties.
    flag_unknown_keys: bool = Field(
        default=False,
        description="When a bound tool's args_schema omits additionalProperties "
        "or sets it true, do not flag extra argument keys. Default False.",
    )

    # Rule 3 intent_tool_match — the user named one tool's object explicitly
    # (a domain noun) and the model chose a different tool whose own description
    # does not mention that object. Deterministic; see tool_selection._rule_intent.
    intent_match_enabled: bool = Field(
        default=True,
        description="Flag when the user request names a domain object that maps "
        "to one tool, but a different tool (not mentioning that object) is chosen.",
    )
    intent_noun_hints: dict[str, list[str]] = Field(
        default_factory=lambda: {
            "refund_policy": ["policy", "policies"],
            "kb": ["knowledge base", "kb", "article"],
        },
        description="tool-name signal -> words in the user request that name that "
        "tool's object. Choose signals that do not also appear in other tools' "
        "descriptions, or the rule will stay silent. Verify against your tool set.",
    )
    intent_min_token_len: int = Field(
        default=3,
        description="A request token must be at least this long to be matched "
        "against a bound tool's description (avoids short-token noise).",
    )
