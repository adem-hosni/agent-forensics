from __future__ import annotations

from pydantic import BaseModel, Field


class ToolDriftConfig(BaseModel):
    """Thresholds for tool-output drift. All defaults documented here."""

    baseline_max_calls_per_tool: int = Field(
        default=50,
        description="Cap on baseline calls per tool used for learning.",
    )
    min_calls_structural: int = Field(
        default=3,
        description="Below this, structural rules cannot run for a tool → UNRESOLVED.",
    )
    min_calls_statistical: int = Field(
        default=20,
        description="Below this, statistical rules cannot run → UNRESOLVED per rule.",
    )
    min_runs_for_change_point: int = Field(
        default=10,
        description="Minimum baseline runs before change-point analysis is attempted.",
    )
    small_sample_threshold: int = Field(
        default=5,
        description="Below this, a small-sample warning is attached.",
    )

    # Per-field thresholds
    missing_field_presence: float = Field(
        default=0.95,
        description="Baseline presence rate at or above this = 'required field'.",
    )
    new_field_presence: float = Field(
        default=0.05,
        description="Below this baseline presence rate, a path is 'new'.",
    )
    null_change_threshold: float = Field(
        default=0.05,
        description="Baseline null-rate below this + failing is null → null_change.",
    )
    type_change_threshold: float = Field(
        default=0.05,
        description="Baseline rate of the failing type below this → type_change.",
    )
    enum_max_cardinality: int = Field(
        default=20,
        description="If distinct values at a path exceed this, no enum is stored.",
    )
    enum_min_samples: int = Field(
        default=10,
        description="Minimum values at a path before an enum is stored.",
    )
    format_min_rate: float = Field(
        default=0.9,
        description="String-format class must match this fraction to be stored.",
    )
    format_min_samples: int = Field(
        default=5,
        description="Minimum string samples before a format class is stored.",
    )

    # Range rules
    range_iqr_multiplier: float = Field(
        default=4.0,
        description="Values beyond q1 - k*IQR or q3 + k*IQR are range outliers.",
    )
    unit_shift_factors: list[float] = Field(
        default_factory=lambda: [10.0, 100.0, 1000.0, 60.0, 3600.0, 0.1, 0.01, 0.001],
        description="Common unit-change factors to recognise explicitly.",
    )
    unit_shift_tolerance: float = Field(
        default=0.15,
        description="Relative tolerance for matching a unit-shift factor.",
    )

    # Length rules
    length_outlier_ratio: float = Field(
        default=5.0,
        description="Output length is an outlier above this multiple of q3 "
        "or below q1 divided by this multiple.",
    )

    # Volatile fields to ignore (leaf names, exact match)
    ignore_paths: list[str] = Field(
        default_factory=lambda: [
            "created_at",
            "updated_at",
            "timestamp",
            "time",
            "date",
            "request_id",
            "requestId",
            "trace_id",
            "span_id",
            "cursor",
            "next_cursor",
            "next_page_token",
            "nonce",
            "salt",
            "started_at",
            "finished_at",
            "completed_at",
        ],
        description="Leaf names skipped during profiling and comparison.",
    )
    per_tool_ignore: dict[str, list[str]] = Field(
        default_factory=dict,
        description="Per-tool leaf-name ignore list (merged with ignore_paths).",
    )

    # Redaction
    redact_pattern: str = Field(
        default=r"(?i)(api[-_]?key|token|secret|password|authorization|bearer|credential)",
        description="Regex; string values matching it are stored as '[REDACTED]' "
        "inside profiles.",
    )
    max_stored_enum_values: int = Field(
        default=50, description="Cap on distinct values stored per enum."
    )
    max_string_length_in_finding: int = Field(
        default=200, description="Truncate strings in evidence excerpts."
    )

    # Downstream matching
    min_downstream_needle_len: int = Field(
        default=2,
        description="Values whose string form is shorter than this are ignored "
        "during downstream matching. Very short values (2–3 chars) have a higher "
        "false-positive rate; raise this if the data permits.",
    )
    # Rule 11
    error_keys: list[str] = Field(
        default_factory=lambda: [
            "error",
            "errors",
            "err",
            "failure",
            "exception",
            "fault",
            "problem",
        ],
        description="Key names that indicate an error inside a success payload.",
    )
    error_text_words: list[str] = Field(
        default_factory=lambda: [
            "error",
            "failed",
            "failure",
            "exception",
            "traceback",
            "not found",
            "unauthorized",
            "forbidden",
            "denied",
            "timeout",
        ],
        description="Substrings in string values that indicate error text.",
    )
