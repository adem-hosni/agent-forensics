"""Canonical finding model, the one shared status function, and ranking.

Separate from :mod:`agent_forensics.analysis.findings` (the legacy detector
contract) on purpose: the legacy model is consumed by the existing report and
its tests, and the canonical contract differs (step-scoped evidence excerpts,
``missing_data``, ``caused_by``, ``severity``, deterministic ids).

Status rules (one function, :func:`derive_status`):

* ``confirmed``  - the primary evidence sits on a step whose ``capture_level``
  is ``raw`` and there is no contradicting evidence.
* ``suspected``  - evidence exists but comes from ``parsed_only``/``partial``
  data, or contradicting evidence exists, or the rule is heuristic by nature.
* ``unresolved`` - an anomaly is visible but the data needed to decide cannot be
  seen; ``missing_data`` states exactly what is missing.
"""

from __future__ import annotations

import hashlib
import json
from enum import Enum
from typing import Any, Iterable, Optional

from pydantic import BaseModel, Field

MAX_EXCERPT_CHARS = 300
TRUNCATION_MARKER = "…[truncated]"


class Status(str, Enum):
    CONFIRMED = "confirmed"
    SUSPECTED = "suspected"
    UNRESOLVED = "unresolved"


class Severity(str, Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


SEVERITY_RANK = {Severity.HIGH: 0, Severity.MEDIUM: 1, Severity.LOW: 2}
STATUS_RANK = {Status.CONFIRMED: 0, Status.SUSPECTED: 1, Status.UNRESOLVED: 2}


def excerpt(value: Any, limit: int = MAX_EXCERPT_CHARS) -> str:
    """String form of a recorded value, capped with an explicit marker."""
    if isinstance(value, str):
        text = value
    else:
        try:
            text = json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            text = str(value)
    if len(text) <= limit:
        return text
    keep = max(limit - len(TRUNCATION_MARKER), 0)
    return text[:keep] + TRUNCATION_MARKER


class EvidenceItem(BaseModel):
    step_id: str
    field_path: str
    excerpt: str = ""


class Finding(BaseModel):
    id: str = ""
    detector: str
    failure_type: str
    status: Status
    title: str
    explanation: str
    evidence: list[EvidenceItem] = Field(default_factory=list)
    contradicting_evidence: list[EvidenceItem] = Field(default_factory=list)
    missing_data: list[str] = Field(default_factory=list)
    caused_by: Optional[str] = None
    severity: Severity = Severity.MEDIUM
    step_ids: list[str] = Field(default_factory=list)

    def primary_step_id(self) -> str:
        return self.step_ids[0] if self.step_ids else ""


class Candidate(BaseModel):
    """A detector's raw output before the shared status function runs."""

    detector: str
    failure_type: str
    title: str
    explanation: str
    heuristic: bool = False
    severity: Severity = Severity.MEDIUM
    evidence: list[EvidenceItem] = Field(default_factory=list)
    contradicting_evidence: list[EvidenceItem] = Field(default_factory=list)
    missing_data: list[str] = Field(default_factory=list)
    caused_by: Optional[str] = None
    step_ids: list[str] = Field(default_factory=list)


def derive_status(
    *,
    evidence: Iterable[EvidenceItem],
    contradicting_evidence: Iterable[EvidenceItem] = (),
    missing_data: Iterable[str] = (),
    primary_capture_level: Optional[str] = None,
    heuristic: bool = False,
    no_evidence_status: Optional[Status] = None,
) -> Status:
    """The single implementation of the confirmed/suspected/unresolved rules.

    ``primary_capture_level`` is the capture level of the step the evidence is
    about. ``no_evidence_status`` lets a detector say "we saw an anomaly but
    have no recorded evidence for it" -> ``unresolved`` (the default when
    ``missing_data`` is non-empty and there is no evidence at all).
    """
    evidence = list(evidence)
    contradicting = list(contradicting_evidence)
    if not evidence:
        if no_evidence_status is not None:
            return no_evidence_status
        # Still unresolved; the caller must still say what is missing.
        return Status.UNRESOLVED
    if contradicting:
        return Status.SUSPECTED
    if heuristic:
        return Status.SUSPECTED
    if primary_capture_level != "raw":
        return Status.SUSPECTED
    return Status.CONFIRMED


def make_finding(candidate: Candidate, primary_capture_level: Optional[str]) -> Finding:
    status = derive_status(
        evidence=candidate.evidence,
        contradicting_evidence=candidate.contradicting_evidence,
        missing_data=candidate.missing_data,
        primary_capture_level=primary_capture_level,
        heuristic=candidate.heuristic,
    )
    finding = Finding(
        detector=candidate.detector,
        failure_type=candidate.failure_type,
        status=status,
        title=candidate.title,
        explanation=candidate.explanation,
        evidence=list(candidate.evidence),
        contradicting_evidence=list(candidate.contradicting_evidence),
        missing_data=sorted(set(candidate.missing_data)),
        caused_by=candidate.caused_by,
        severity=candidate.severity,
        step_ids=list(candidate.step_ids),
    )
    finding.id = finding_id(finding)
    return finding


def finding_id(finding: Finding) -> str:
    """Deterministic id: failure type, detector, evidence steps and field paths.

    No counter and no timestamp: two findings that differ only in the value
    they cite (e.g. two template findings built in a test) still get distinct
    ids because their field paths differ.
    """
    key = json.dumps(
        [
            finding.failure_type,
            finding.detector,
            finding.step_ids,
            [[e.step_id, e.field_path] for e in finding.evidence],
            [[e.step_id, e.field_path] for e in finding.contradicting_evidence],
        ],
        ensure_ascii=False,
    )
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:10]
    return f"{finding.failure_type}:{digest}"


# ------------------------------------------------------------------ causal chains


LOOP_TYPES = {"loop"}
INVALID_ARG_TYPES = {"invalid_tool_args"}


def link_causal_chains(findings: list[Finding], step_index: dict[str, int]) -> None:
    """Set ``caused_by`` from the initial upstream rules (deterministic).

    Rules (upstream step N, downstream finding after N):

    * truncation at N + invalid_tool_args at the same step N -> truncation root;
    * tool_output_drift at N + (invalid_tool_args or loop) after N -> drift root;
    * empty_tool_output at N + loop starting at N+1 -> the empty output is root.

    A downstream finding keeps its existing ``caused_by`` when one is set (an
    explicit link from the detector wins).
    """
    def idx(f: Finding) -> int:
        return step_index.get(f.primary_step_id(), 10**9)

    truncations = [f for f in findings if f.failure_type == "truncation"]
    empty_outputs = [f for f in findings if f.failure_type == "empty_tool_output"]
    drifts = [f for f in findings if f.failure_type == "tool_output_drift"]

    def link(f: Finding) -> Optional[str]:
        if f.failure_type in INVALID_ARG_TYPES:
            same = [t for t in truncations if idx(t) == idx(f)]
            if same:
                return min(same, key=idx).id
        if f.failure_type in INVALID_ARG_TYPES | LOOP_TYPES:
            before = [d for d in drifts if idx(d) < idx(f)]
            if before:
                return max(before, key=idx).id
        if f.failure_type in LOOP_TYPES and f.step_ids:
            earlier = [e for e in empty_outputs if idx(e) < idx(f)]
            if earlier:
                return max(earlier, key=idx).id
        # No initial rule links this finding: nothing downstream links it
        # either, so it is not part of a chain.
        return None

    for f in findings:
        if not f.caused_by:
            f.caused_by = link(f)


# ------------------------------------------------------------------ ranking


def rank_key(
    finding: Finding,
    step_index: dict[str, int],
    is_root: bool,
    in_chain: bool,
    has_children: bool = False,
) -> tuple:
    """Causal root first, then severity, status, step index (then stable ties).

    ``has_children`` lists a finding that explains downstream findings first;
    any other member of a chain ranks after findings outside a chain.
    """
    return (
        3 if in_chain and not has_children else 0,
        SEVERITY_RANK[finding.severity],
        STATUS_RANK[finding.status],
        step_index.get(finding.primary_step_id(), 10**9),
        finding.failure_type,
        finding.primary_step_id(),
    )


def roots_of(findings: list[Finding]) -> list[Finding]:
    """Findings that no other finding blames (chain roots)."""
    blamed = {f.caused_by for f in findings if f.caused_by}
    return [f for f in findings if f.id not in blamed]


def rank_findings(findings: list[Finding], step_index: dict[str, int]) -> list[Finding]:
    ids = {f.id for f in findings}
    # Links only count between findings of this set: a caused_by that names a
    # finding we cannot see here must not reorder the visible findings.
    linked = {f.id for f in findings if f.caused_by and f.caused_by in ids}
    blamed = {
        f.caused_by for f in findings if f.caused_by and f.caused_by in ids
    }
    parents = {b for b in blamed if b}
    return sorted(
        findings,
        key=lambda f: rank_key(
            f,
            step_index,
            is_root=f.id not in parents,
            in_chain=f.id in linked or f.id in blamed,
            has_children=f.id in parents,
        ),
    )


__all__ = [
    "Candidate",
    "EvidenceItem",
    "Finding",
    "MAX_EXCERPT_CHARS",
    "Severity",
    "Status",
    "TRUNCATION_MARKER",
    "derive_status",
    "excerpt",
    "finding_id",
    "link_causal_chains",
    "make_finding",
    "rank_findings",
    "roots_of",
]
