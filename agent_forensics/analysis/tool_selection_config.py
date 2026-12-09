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
