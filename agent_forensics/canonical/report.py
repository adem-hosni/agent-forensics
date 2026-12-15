"""Deterministic report: build, render (text / markdown), redact."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field

from .config import DetectorConfig
from .detectors import DETECTORS, TraceIndex, detect_recursion_limit
from .findings import (
    Finding,
    Severity,
    Status,
    link_causal_chains,
    make_finding,
    rank_findings,
    roots_of,
)
from .redaction import RedactionConfig, Redactor
from .schema import Trace

REPORT_SCHEMA_VERSION = "canonical-1"


class CaptureQuality(BaseModel):
    steps_by_level: dict[str, int] = Field(default_factory=dict)
    parsed_only_steps: list[str] = Field(default_factory=list)
    partial_steps: list[str] = Field(default_factory=list)
    note: str = ""
    import_warnings: list[str] = Field(default_factory=list)
    missing_data_hints: list[str] = Field(default_factory=list)


class AnalysisReport(BaseModel):
    report_schema_version: str = REPORT_SCHEMA_VERSION
    run_id: str
    summary: dict[str, int] = Field(default_factory=dict)
    root_causes: list[Finding] = Field(default_factory=list)
    findings: list[Finding] = Field(default_factory=list)
    confirmed: list[Finding] = Field(default_factory=list)
    suspected: list[Finding] = Field(default_factory=list)
    unresolved: list[Finding] = Field(default_factory=list)
    capture_quality: CaptureQuality = Field(default_factory=CaptureQuality)

    def canonical_json(self) -> str:
        import json

        return json.dumps(
            self.model_dump(mode="json"),
            sort_keys=True,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ) + "\n"


def analyze_trace(
    trace: Trace,
    config: Optional[DetectorConfig] = None,
    baselines: Optional[list[Trace]] = None,
) -> AnalysisReport:
    """Run every detector, derive statuses, link chains and rank."""
    cfg = config or DetectorConfig()
    index = TraceIndex.build(trace)
    candidates = []
    for name in ("empty_response", "truncation", "invalid_tool_args", "loop",
                 "tool_output_drift", "empty_tool_output", "premature_termination"):
        fn = DETECTORS[name]
        kwargs = {"baselines": baselines or []} if name == "tool_output_drift" else {}
        candidates.extend(fn(index, cfg, **kwargs))
    # Recursion-limit errors become loop findings (also run when loop is clean).
    if not any(c.failure_type == "loop" for c in candidates):
        candidates.extend(detect_recursion_limit(index, cfg))

    findings: list[Finding] = []
    for cand in candidates:
        step = index.by_id.get(cand.step_ids[0]) if cand.step_ids else None
        level = step.capture_level if step is not None else None
        findings.append(make_finding(cand, level))

    link_causal_chains(findings, index.order)
    ranked = rank_findings(findings, index.order)
    by_id = {f.id: f for f in ranked}
    for f in ranked:
        if f.caused_by and f.caused_by in by_id:
            continue
        f.caused_by = None
    roots = [f for f in ranked if f.id not in {x.caused_by for x in ranked if x.caused_by}]
    roots = [f for f in roots if f.id in {r.id for r in roots_of(ranked)}]

    summary = {
        Status.CONFIRMED.value: sum(1 for f in ranked if f.status == Status.CONFIRMED),
        Status.SUSPECTED.value: sum(1 for f in ranked if f.status == Status.SUSPECTED),
        Status.UNRESOLVED.value: sum(1 for f in ranked if f.status == Status.UNRESOLVED),
        "total": len(ranked),
    }
    return AnalysisReport(
        run_id=trace.run_id,
        summary=summary,
        root_causes=roots,
        findings=ranked,
        confirmed=[f for f in ranked if f.status == Status.CONFIRMED],
        suspected=[f for f in ranked if f.status == Status.SUSPECTED],
        unresolved=[f for f in ranked if f.status == Status.UNRESOLVED],
        capture_quality=_capture_quality(trace),
    )


def _capture_quality(trace: Trace) -> CaptureQuality:
    counts: dict[str, int] = {}
    parsed_only: list[str] = []
    partial: list[str] = []
    for step in trace.ordered():
        counts[step.capture_level] = counts.get(step.capture_level, 0) + 1
        if step.capture_level == "parsed_only":
            parsed_only.append(step.step_id)
        elif step.capture_level == "partial":
            partial.append(step.step_id)
    note = ""
    if parsed_only or partial:
        note = (
            "Steps without a raw provider body cannot produce confirmed findings: "
            "findings on them are reported as suspected or unresolved."
        )
    return CaptureQuality(
        steps_by_level=dict(sorted(counts.items())),
        parsed_only_steps=parsed_only,
        partial_steps=partial,
        note=note,
        import_warnings=list(trace.import_warnings),
        missing_data_hints=list(trace.missing_data_hints),
    )


STATUS_ORDER = [Status.CONFIRMED, Status.SUSPECTED, Status.UNRESOLVED]


def _evidence_lines(finding: Finding, prefix: str) -> list[str]:
    lines = []
    for ev in finding.evidence:
        lines.append(f"  {prefix} `{ev.step_id}` {ev.field_path}: {ev.excerpt}")
    return lines


def _finding_block_md(f: Finding, heading: str, rank: int | None = None) -> list[str]:
    label = f"{rank}. " if rank is not None else ""
    lines = [f"{heading} {label}[{f.status.value.upper()}] {f.title}  ", f"- id: `{f.id}`",
             f"- severity: {f.severity.value}", f"- {f.explanation}"]
    if f.caused_by:
        lines.append(f"- caused_by: `{f.caused_by}`")
    lines.append("- supporting evidence:")
    lines.extend(_evidence_lines(f, "-"))
    if f.contradicting_evidence:
        lines.append("- contradicting evidence:")
        lines.extend(_evidence_lines(f, "-"))
    if f.missing_data:
        lines.append("- missing_data: " + ", ".join(f"`{m}`" for m in f.missing_data))
    return lines


def render_markdown(report: AnalysisReport) -> str:
    out = [f"# Root-cause report — run `{report.run_id}`", ""]
    s = report.summary
    out.append(
        f"Summary: {s.get('total', 0)} findings — "
        f"{s.get('confirmed', 0)} confirmed, {s.get('suspected', 0)} suspected, "
        f"{s.get('unresolved', 0)} unresolved."
    )
    out.append("")
    out.append("## Root-cause hypotheses")
    out.append("")
    if not report.root_causes:
        out.append("_None._")
    for i, f in enumerate(report.root_causes, start=1):
        out.extend(_finding_block_md(f, "###", i))
        linked = [c for c in report.findings if c.caused_by == f.id]
        if linked:
            out.append("- downstream (caused by this):")
            for c in linked:
                out.append(f"  - `{c.id}` [{c.status.value}] {c.title}")
        out.append("")
    sections = (
        ("Confirmed", report.confirmed),
        ("Suspected", report.suspected),
        ("Unresolved", report.unresolved),
    )
    for title, items in sections:
        out.append(f"## {title}")
        out.append("")
        if not items:
            out.append("_None._")
        for f in items:
            out.extend(_finding_list_md(f))
        out.append("")
    out.append("## Capture quality")
    out.append("")
    cq = report.capture_quality
    levels = ", ".join(f"{k}={v}" for k, v in cq.steps_by_level.items()) or "none"
    out.append(f"- steps by capture level: {levels}")
    if cq.parsed_only_steps:
        out.append("- parsed_only steps: " + ", ".join(f"`{s}`" for s in cq.parsed_only_steps))
    if cq.partial_steps:
        out.append("- partial steps: " + ", ".join(f"`{s}`" for s in cq.partial_steps))
    if cq.note:
        out.append(f"- {cq.note}")
    for hint in cq.missing_data_hints:
        out.append(f"- missing recording: {hint}")
    for warning in cq.import_warnings:
        out.append(f"- import warning: {warning}")
    out.append("")
    return "\n".join(out)


def _finding_list_md(f: Finding) -> list[str]:
    lines = [f"- `{f.id}` [{f.status.value}] {f.title} (severity {f.severity.value})"]
    if f.step_ids:
        lines.append("  - steps: " + ", ".join(f"`{s}`" for s in f.step_ids))
    if f.missing_data:
        lines.append("  - missing_data: " + ", ".join(f"`{m}`" for m in f.missing_data))
    lines.append(f"  - {f.explanation}")
    lines.extend(_evidence_lines(f, "-"))
    if f.contradicting_evidence:
        lines.append("- contradicting evidence:")
        lines.extend(_evidence_lines(f, "-"))
    return lines


def render_text(report: AnalysisReport) -> str:
    s = report.summary
    out = [f"run {report.run_id}",
           f"findings: {s.get('total', 0)} total, {s.get('confirmed', 0)} confirmed, "
           f"{s.get('suspected', 0)} suspected, {s.get('unresolved', 0)} unresolved", ""]
    out.append("ROOT CAUSES")
    if not report.root_causes:
        out.append("  none")
    for i, f in enumerate(report.root_causes, start=1):
        out.append(f"  {i}. [{f.status.value}] {f.title}  (severity {f.severity.value}, id {f.id})")
        out.append(f"     {f.explanation}")
        for ev in f.evidence:
            out.append(f"     + {ev.step_id} {ev.field_path}: {ev.excerpt}")
        for ev in f.contradicting_evidence:
            out.append(f"     - {ev.step_id} {ev.field_path}: {ev.excerpt}")
        for c in report.findings:
            if c.caused_by == f.id:
                out.append(f"     -> {c.id} [{c.status.value}] {c.title}")
    for title, items in (("CONFIRMED", report.confirmed), ("SUSPECTED", report.suspected),
                         ("UNRESOLVED", report.unresolved)):
        out.append("")
        out.append(title)
        if not items:
            out.append("  none")
        for f in items:
            out.append(f"  - {f.id} [{f.status.value}] {f.title}")
            if f.missing_data:
                out.append("    missing: " + ", ".join(f.missing_data))
    out.append("")
    out.append("CAPTURE QUALITY")
    cq = report.capture_quality
    out.append("  steps: " + ", ".join(f"{k}={v}" for k, v in cq.steps_by_level.items()))
    if cq.parsed_only_steps:
        out.append("  parsed_only: " + ", ".join(cq.parsed_only_steps))
    if cq.partial_steps:
        out.append("  partial: " + ", ".join(cq.partial_steps))
    for hint in cq.missing_data_hints:
        out.append(f"  missing: {hint}")
    return "\n".join(out) + "\n"


def render(report: AnalysisReport, fmt: str, redact: bool = False,
           redaction_config: Optional[RedactionConfig] = None) -> str:
    if fmt == "json":
        text = report.canonical_json()
        if redact:
            from .redaction import redact_json

            return redact_json(text, redaction_config)
        return text
    if redact:
        redactor = Redactor(redaction_config)
        copy = report.model_copy(deep=True)
        for f in copy.findings + copy.root_causes + copy.confirmed + copy.suspected + copy.unresolved:
            for ev in f.evidence + f.contradicting_evidence:
                ev.excerpt = redactor.redact_text(ev.excerpt)
            f.explanation = redactor.redact_text(f.explanation)
            f.title = redactor.redact_text(f.title)
        copy.capture_quality.missing_data_hints = [
            redactor.redact_text(h) for h in copy.capture_quality.missing_data_hints
        ]
        report = copy
    if fmt == "md":
        return render_markdown(report)
    return render_text(report)


__all__ = [
    "AnalysisReport",
    "CaptureQuality",
    "SEVERITY_RANK",
    "Status",
    "analyze_trace",
    "render",
    "render_markdown",
    "render_text",
]

# Re-export for callers that want the severity vocabulary.
SEVERITY_RANK = {s.value: i for i, s in enumerate(Severity)}
