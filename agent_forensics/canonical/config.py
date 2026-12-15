"""Detector thresholds, redaction patterns and engine limits."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class DetectorConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # loop
    loop_threshold: int = Field(
        default=3,
        description="Same tool called this many times with equivalent arguments "
        "before it counts as a loop. Default 3.",
    )
    loop_near_identical_ratio: float = Field(
        default=0.9,
        description="difflib ratio at or above which two string argument values "
        "are near-identical. Default 0.9.",
    )

    # tool_output_drift
    drift_baseline_max_schema_fields: int = 200
    output_import: bool = True

    # premature_termination / general
    max_excerpt_chars: int = 300


class RedactionConfig(BaseModel):
    """Redaction rules. ``--redact`` uses the defaults plus any config file."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    extra_patterns: list[str] = Field(default_factory=list)


def load_redaction_config(path: Optional[str]) -> RedactionConfig:
    """Read extra regexes from a JSON config file (``{"extra_patterns": [...]}``)."""
    if not path:
        return RedactionConfig()
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return RedactionConfig.model_validate(data)


__all__ = ["DetectorConfig", "RedactionConfig", "load_redaction_config"]
