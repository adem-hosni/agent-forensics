from __future__ import annotations
from pydantic import BaseModel, Field


class ReportConfig(BaseModel):
    # 2.x adds run_id / baseline_run_id / locator to evidence references.
    schema_version: str = "2.0.0"
    coverage_threshold: float = Field(
        default=0.8,
        description="Fraction of detectors that must run clean to emit the "
        "'no_input_fault_detected' elimination hypothesis.",
    )
    severity_classes: dict[str, int] = Field(
        default_factory=lambda: {
            "llm_response": 1,
            "tool_selection": 1,
            "behavioral": 1,
            "missing_steps": 1,
            "tool_drift": 2,
            "config_diff": 2,
            "context_checks": 3,
            "prompt_diff": 3,
        },
        description="Lower integer = more severe = ranked earlier.",
    )
    max_evidence_chars_md: int = Field(default=200)
    max_evidence_chars_json: int = Field(default=400)
    max_hypothesis_evidence_items: int = Field(default=5)
    min_downstream_needle_len: int = Field(default=2)
    redact_pattern: str = Field(
        default=r"(?i)(api[-_]?key|token|secret|password|authorization|bearer|credential)"
    )
    default_baseline_k: int = Field(default=5)
    required_steps: dict[str, list[str]] = Field(
        default_factory=dict,
        description="graph_id -> declared required tool/node names for the "
        "missing_steps detector. Load with analysis.missing_steps_config."
        "load_required_steps.",
    )
    disabled_detectors: list[str] = Field(
        default_factory=list,
        description="Detector names to skip entirely (marked not_run in coverage).",
    )
    suppressed_rules: list[str] = Field(
        default_factory=list,
        description="rule_id prefixes whose findings are dropped before ranking "
        "(a per-project allowlist of known/expected findings).",
    )
    suppressed_fingerprints: list[str] = Field(
        default_factory=list,
        description="Exact finding_id values to drop (stable per rule+step+path).",
    )
