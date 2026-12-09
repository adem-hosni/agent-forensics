"""Markdown + JSON rendering."""

from __future__ import annotations

import json
import re

from .config import ReportConfig
from .model import Report


def _truncate(s: str, n: int) -> str:
    if s is None:
        return ""
    s = str(s)
    return s if len(s) <= n else s[: n - 1] + "…"


def _redact(s: str, cfg: ReportConfig, n: int) -> str:
    if s is None:
        return ""
    s = str(s)
    if re.search(cfg.redact_pattern, s):
        return "[REDACTED]"
    return _truncate(s, n)


def _render_hypothesis_md(h, cfg: ReportConfig) -> str:
    lines = [
        f"### {h.rank}. [{h.status.value}] {h.title}",
        f"- **Category:** `{h.category}`",
        f"- **Hypothesis ID:** `{h.id}`",
        f"- **Why ranked here:** {h.rank_reason}",
        "- **Supporting evidence:**",
    ]
    for ev in h.supporting_evidence[: cfg.max_hypothesis_evidence_items]:
        excerpt = _redact(str(ev.get("excerpt", "")), cfg, cfg.max_evidence_chars_md)
        where = f"`{', '.join(ev.get('step_ids') or [])}`"
        if ev.get("run_id"):
            where += f" (run `{str(ev['run_id'])[:8]}`)"
        if ev.get("locator"):
            where += f" [{ev['locator']}]"
        lines.append(f"  - `{ev.get('rule_id')}` at steps {where} — {excerpt}")
    if h.contradicting_evidence:
        lines.append("- **Contradicting evidence:**")
        for ev in h.contradicting_evidence:
            where = f"step `{ev.get('step_id')}`"
            if ev.get("baseline_run_id"):
                where += f" in baseline `{str(ev['baseline_run_id'])[:8]}`"
            if ev.get("locator"):
                where += f" [{ev['locator']}]"
            lines.append(
                f"  - `{ev.get('rule_id')}` {where} — "
                f"{_redact(str(ev.get('excerpt', '')), cfg, cfg.max_evidence_chars_md)}"
            )
    if h.how_to_verify:
        lines.append("- **How to verify:**")
        for v in h.how_to_verify:
            lines.append(f"  - {_redact(v, cfg, cfg.max_evidence_chars_md)}")
    if h.data_gaps:
        lines.append("- **Data gaps:**")
        for g in h.data_gaps:
            lines.append(f"  - {_redact(g, cfg, cfg.max_evidence_chars_md)}")
    return "\n".join(lines)


def render_markdown(report: Report, config: ReportConfig | None = None) -> str:
    cfg = config or ReportConfig()
    out: list[str] = []
    out.append("# Forensics Report")
    out.append("")
    out.append(f"- **Run:** `{report.run_id}`")
    out.append(f"- **Anchor step:** `{report.anchor_step_id or 'none'}`")
    if report.note:
        out.append(f"- **Note:** {report.note}")
    if report.baseline_run_ids:
        out.append(
            "- **Baselines:** " + ", ".join(f"`{b}`" for b in report.baseline_run_ids)
        )
    out.append(
        f"- **Coverage:** {report.coverage.coverage_percent:.1f}% "
        f"({report.coverage.found_count + report.coverage.clean_count}"
        f"/{report.coverage.total_count} detectors decisive — "
        f"{report.coverage.found_count} found, {report.coverage.clean_count} clean)"
    )
    out.append(f"- **Content hash:** `{report.content_hash}`")
    if report.generated_at:
        out.append(f"- **Generated at:** {report.generated_at.isoformat()}")
    out.append("")

    out.append("## Top 3 Hypotheses")
    out.append("")
    if not report.hypotheses:
        out.append("_No hypotheses — see coverage matrix and data gaps below._")
        out.append("")
    else:
        for h in report.hypotheses[:3]:
            out.append(_render_hypothesis_md(h, cfg))
            out.append("")

    out.append("## Coverage Matrix")
    out.append("")
    out.append("| Detector | Status | Findings | Ruled out | Detail |")
    out.append("|---|---|---|---|---|")
    for row in report.coverage.rows:
        out.append(
            f"| `{row.detector}` | {row.status} | {row.finding_count} | "
            f"{row.ruled_out_count} | {row.detail} |"
        )
    out.append("")

    if len(report.hypotheses) > 3:
        out.append(f"## Remaining Hypotheses ({len(report.hypotheses) - 3})")
        out.append("")
        for h in report.hypotheses[3:]:
            out.append(_render_hypothesis_md(h, cfg))
            out.append("")

    out.append("## Confirmed Findings")
    out.append("")
    if not report.confirmed_findings:
        out.append("_none_")
    else:
        for f in report.confirmed_findings:
            out.append(
                f"- `{f.rule_id}` — {_redact(f.title, cfg, cfg.max_evidence_chars_md)} "
                f"(steps: {', '.join(f.step_ids)})"
            )
    out.append("")

    out.append("## Confirmed Causes")
    out.append("")
    if not report.confirmed_hypotheses:
        out.append("_none_")
    else:
        for h in report.confirmed_hypotheses:
            out.append(f"- **#{h.rank}** {h.title} — {h.rank_reason}")
    out.append("")

    out.append("## Suspected Causes")
    out.append("")
    if not report.suspected_hypotheses:
        out.append("_none_")
    else:
        for h in report.suspected_hypotheses:
            out.append(f"- **#{h.rank}** {h.title} — {h.rank_reason}")
    out.append("")

    out.append("## Unresolved")
    out.append("")
    if not report.unresolved_findings:
        out.append("_none_")
    else:
        for f in report.unresolved_findings:
            out.append(
                f"- `{f.rule_id}` — {_redact(f.detail, cfg, cfg.max_evidence_chars_md)}"
            )
    out.append("")

    out.append("## Ruled Out")
    out.append("")
    if not report.ruled_out_findings:
        out.append("_none_")
    else:
        for f in report.ruled_out_findings:
            out.append(
                f"- `{f.rule_id}` — {_redact(f.detail, cfg, cfg.max_evidence_chars_md)}"
            )
    out.append("")

    out.append("## Data Gaps — What to Capture Next")
    out.append("")
    if not report.data_gaps:
        out.append("_none_")
    else:
        for g in report.data_gaps:
            out.append(
                f"- `{g.rule_id}` ({g.detector}): {_redact(g.detail, cfg, cfg.max_evidence_chars_md)}"
            )
            out.append(
                f"  - **Proposed:** {_redact(g.proposed_change, cfg, cfg.max_evidence_chars_md)}"
            )
    out.append("")

    out.append("## Elimination Hypothesis")
    out.append("")
    out.append(f"- **Emitted:** {report.elimination.emitted}")
    out.append(
        f"- **Clean detectors:** {report.elimination.clean_percent:.1f}% "
        f"(threshold {report.elimination.coverage_threshold:.0f}%)"
    )
    out.append(f"- **Message:** {report.elimination.message}")
    if report.elimination.missing_detectors:
        out.append(
            f"- **Detectors not run:** {', '.join(report.elimination.missing_detectors)}"
        )
    out.append("")

    return "\n".join(out)


def render_json(report: Report, config: ReportConfig | None = None) -> str:
    return report.model_dump_json(indent=2)


def validate_json(text: str) -> Report:
    """Round-trip a rendered JSON string through the Pydantic Report model.

    Schema 1.x reports predate evidence ``run_id``; an empty ``run_id`` means
    "the report's run", so it is filled in explicitly on load instead of
    failing validation or being silently misread.
    """
    report = Report.model_validate_json(text)
    if report.schema_version.startswith("1."):
        for finding in [
            *report.confirmed_findings,
            *report.unresolved_findings,
            *report.ruled_out_findings,
        ]:
            for ev in [*finding.evidence, *finding.contradicting_evidence]:
                if not ev.run_id and not ev.baseline_run_id:
                    ev.run_id = report.run_id
    return report
