from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Optional

from pydantic import BaseModel, Field

from ..analysis.findings import Finding, FindingStatus


class RankTuple(BaseModel):
    """Each field is the numeric value used by ranking. Lower is better."""

    has_confirmed_in_anchor: int  # 0 = yes, 1 = no
    min_steps_to_anchor: int
    consumed_downstream: int  # 0 = yes, 1 = no
    contradicting_count: int
    novelty: int  # 0 = novel, 1 = seen in baseline
    severity_class: int
    tie_break_category: str
    tie_break_rule_id: str
    tie_break_step_id: str


class Hypothesis(BaseModel):
    id: str
    title: str
    category: str
    status: FindingStatus
    rank: int
    rank_tuple: RankTuple
    rank_reason: str
    finding_ids: list[str]
    linked_findings: list[Finding]
    supporting_evidence: list[dict]
    contradicting_evidence: list[dict]
    how_to_verify: list[str]
    data_gaps: list[str] = Field(default_factory=list)


class CoverageRow(BaseModel):
    detector: str
    status: str  # found | clean | data_gap | not_run
    finding_count: int = 0
    ruled_out_count: int = 0
    detail: str = ""


class CoverageMatrix(BaseModel):
    rows: list[CoverageRow]
    found_count: int = 0
    clean_count: int
    total_count: int
    coverage_percent: float
    clean_percent: float = 0.0
    detectors_run: list[str]
    detectors_not_run: list[str]


class DataGap(BaseModel):
    rule_id: str
    detector: str
    detail: str
    proposed_change: str


class Elimination(BaseModel):
    status: FindingStatus = FindingStatus.UNRESOLVED
    emitted: bool
    coverage_percent: float
    clean_percent: float = 0.0
    coverage_threshold: float
    message: str
    covered_checks: list[str]
    data_gap_checks: list[str]
    missing_detectors: list[str]


class Report(BaseModel):
    schema_version: str
    run_id: str
    anchor_step_id: Optional[str]
    note: Optional[str]
    baseline_run_ids: list[str]

    coverage: CoverageMatrix
    hypotheses: list[Hypothesis]
    confirmed_findings: list[Finding]
    confirmed_hypotheses: list[Hypothesis] = Field(default_factory=list)
    suspected_hypotheses: list[Hypothesis]
    unresolved_findings: list[Finding]
    ruled_out_findings: list[Finding]
    data_gaps: list[DataGap]
    elimination: Elimination

    content_hash: str = ""
    generated_at: Optional[datetime] = None


def now_utc() -> datetime:
    return datetime.now(timezone.utc)
