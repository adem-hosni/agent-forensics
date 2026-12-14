"""Anchor resolution, finding IDs, linking rules, ranking, coverage."""

from __future__ import annotations

import hashlib
import json
import logging
import re
from typing import Any, Callable, Optional

from ..analysis.findings import Finding, FindingBundle, FindingStatus
from ..events import LLMCall, WorkflowTrace
from .config import ReportConfig
from .model import CoverageMatrix, CoverageRow, RankTuple

logger = logging.getLogger(__name__)


_LLM_RESPONSE_BARE_RULES = {
    "empty_response",
    "truncated_by_length",
    "blocked_response",
    "reasoning_budget_exhausted",
    "invalid_or_partial_json",
    "finish_reason_mismatch",
    "unknown_tool_call",
    "degenerate_output",
    "empty_or_missing_generations",
    "mid_structure_truncation",
    "context_window_pressure",
    "completion_at_max_tokens",
    "refusal_response",
    "json_wrapped",
    "structured_output_schema_violation",
    "raw_parsed_disagree",
    "degenerate_ngram_repetition",
    "tool_args_violate_schema",
    "reasoning_channel_tool_call",
    "repeated_tool_call",
    "near_duplicate_responses",
    "ignores_tool_error",
}


# ------------------------------------------------------------------ IDs


def finding_id(finding: Finding) -> str:
    key = "|".join(
        [
            finding.rule_id,
            ",".join(sorted(finding.step_ids)),
            finding.field_paths[0] if finding.field_paths else "",
        ]
    )
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]


def hypothesis_id(finding_ids: list[str]) -> str:
    key = "|".join(sorted(finding_ids))
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]


# ------------------------------------------------------------------ anchor


def resolve_anchor(trace: WorkflowTrace, override: Optional[str]) -> Optional[LLMCall]:
    if not trace.llm_calls:
        return None
    if override:
        for c in trace.llm_calls:
            if str(c.run_id) == override:
                return c
        return None
    if trace.errors:
        times = [e.error_time for e in trace.errors if e.error_time]
        if times:
            cutoff = min(times)
            candidates = [
                c for c in trace.llm_calls if c.end_time and c.end_time <= cutoff
            ]
            if candidates:
                return max(candidates, key=lambda c: c.end_time)
    return trace.llm_calls[-1]


def anchor_prompt_text(anchor: Optional[LLMCall]) -> str:
    if anchor is None or not isinstance(anchor.prompts, dict):
        return ""
    parts: list[str] = []
    for m in anchor.prompts.get("messages") or []:
        if not isinstance(m, dict):
            continue
        c = m.get("content")
        if isinstance(c, str):
            parts.append(c)
        elif isinstance(c, list):
            for b in c:
                if isinstance(b, dict) and isinstance(b.get("text"), str):
                    parts.append(b["text"])
    return "\n".join(parts)


# ------------------------------------------------------------------ step time / distance


def _finding_start_time(finding: Finding, trace: WorkflowTrace):
    for step_id in finding.step_ids:
        for c in trace.llm_calls:
            if str(c.run_id) == step_id:
                return c.start_time
        for t in trace.tool_calls:
            if str(t.run_id) == step_id:
                return t.start_time
        for n in trace.nodes:
            if str(n.run_id) == step_id:
                return n.start_time
    return None


def steps_to_anchor(finding: Finding, trace: WorkflowTrace, anchor: LLMCall) -> int:
    ids = [str(c.run_id) for c in trace.llm_calls]
    try:
        anchor_idx = ids.index(str(anchor.run_id))
    except ValueError:
        return 999

    for step_id in finding.step_ids:
        if step_id in ids:
            return abs(ids.index(step_id) - anchor_idx)

    t = _finding_start_time(finding, trace)
    if t is None:
        return 999
    best = None
    for c in trace.llm_calls:
        if c.end_time and c.end_time <= t:
            idx = ids.index(str(c.run_id))
            if best is None or idx > best:
                best = idx
    if best is not None:
        return abs(best - anchor_idx)
    return 999


# ------------------------------------------------------------------ linking rules


_TOOL_NAME_RE = re.compile(r"Tool '([^']+)'")


class LinkingRule:
    def __init__(
        self,
        id: str,
        description: str,
        predicate: Callable[[Finding, Finding], bool],
    ):
        self.id = id
        self.description = description
        self.predicate = predicate


def _tool_names(finding: Finding) -> set[str]:
    out: set[str] = set()
    m = _TOOL_NAME_RE.search(finding.title)
    if m:
        out.add(m.group(1))
    parts = finding.rule_id.split(".")
    if len(parts) >= 4 and parts[0] == "tool_drift" and parts[1] == "tools":
        out.add(parts[3])
    return out


def _segment_ids(finding: Finding) -> set[str]:
    return {ev.step_id for ev in finding.evidence if "#" in ev.step_id}


def _is_pair(a: Finding, b: Finding, r1: str, r2: str) -> bool:
    return (a.rule_id == r1 and b.rule_id == r2) or (
        a.rule_id == r2 and b.rule_id == r1
    )


LINKING_RULES: list[LinkingRule] = [
    LinkingRule(
        "shared_step_id",
        "Both findings reference the same step id.",
        lambda a, b: bool(set(a.step_ids) & set(b.step_ids)),
    ),
    LinkingRule(
        "shared_field_path",
        "Both findings reference the same field path.",
        lambda a, b: bool(set(a.field_paths) & set(b.field_paths)),
    ),
    LinkingRule(
        "shared_tool_name",
        "Both findings concern the same tool (from title or rule_id).",
        lambda a, b: bool(_tool_names(a) & _tool_names(b)),
    ),
    LinkingRule(
        "shared_segment_id",
        "Both findings cite the same segment id in evidence.",
        lambda a, b: bool(_segment_ids(a) & _segment_ids(b)),
    ),
    LinkingRule(
        "truncation_plus_invalid_json",
        "truncated_by_length and invalid_or_partial_json on the same step.",
        lambda a, b: _is_pair(
            a,
            b,
            "llm_response.truncated_by_length",
            "llm_response.invalid_or_partial_json",
        )
        and bool(set(a.step_ids) & set(b.step_ids)),
    ),
]


def link_findings(findings: list[Finding]) -> list[list[Finding]]:
    n = len(findings)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x: int, y: int) -> None:
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[rx] = ry

    for i in range(n):
        for j in range(i + 1, n):
            if any(r.predicate(findings[i], findings[j]) for r in LINKING_RULES):
                union(i, j)

    groups: dict[int, list[Finding]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(findings[i])
    return [sorted(g, key=finding_id) for g in groups.values()]


# ------------------------------------------------------------------ category


def category_of(finding: Finding) -> str:
    rule = finding.rule_id
    if rule.startswith("tool_drift."):
        return "tool_output_drift"
    if rule.startswith("config_diff."):
        return "config_change"
    if rule.startswith("llm_response.") or rule in _LLM_RESPONSE_BARE_RULES:
        return "llm_response_anomaly"
    if rule.startswith("tool_selection."):
        return "wrong_tool_selection"
    if rule.startswith("behavioral."):
        return "behavioral_failure"
    if rule.startswith("claims."):
        return "behavioral_failure"
    if rule.startswith("missing_steps."):
        return "missing_step"
    if rule.startswith("context_checks.") or rule.startswith("prompt_diff."):
        return "context_problem"
    return "no_input_fault_detected"


def detector_of(finding: Finding) -> str:
    """Detector name behind a rule id.

    `llm_response` emits bare rule ids ("empty_response"), every other detector
    namespaces them ("config_diff.tools.removed.list_orders"), so the bare set
    must be mapped explicitly instead of defaulting to the raw rule id.
    """
    rid = finding.rule_id
    if rid in _LLM_RESPONSE_BARE_RULES or rid.startswith("llm_response."):
        return "llm_response"
    return rid.split(".", 1)[0]


_STATUS_ORDER = {
    FindingStatus.CONFIRMED: 0,
    FindingStatus.SUSPECTED: 1,
    FindingStatus.UNRESOLVED: 2,
    FindingStatus.RULED_OUT: 3,
}


def order_group(
    findings: list[Finding], severity_classes: dict[str, int]
) -> list[Finding]:
    """Order a linked group so its lead finding is the most decisive one.

    The group is a set; the hypothesis title, category and supporting-evidence
    order are taken from its first member, so the lead must be chosen
    deterministically. Detector severity comes first (it encodes how strongly a
    rule class points at a root cause), then finding status (CONFIRMED before
    SUSPECTED), then rule id and step id for stability.
    """

    def key(f: Finding):
        return (
            severity_classes.get(detector_of(f), 9),
            _STATUS_ORDER.get(f.status, 9),
            f.rule_id,
            f.step_ids[0] if f.step_ids else "",
        )

    return sorted(findings, key=key)



# ------------------------------------------------------------------ anchor / downstream checks


def _as_needle(excerpt: Any, max_len: int) -> Optional[str]:
    if excerpt is None:
        return None
    s = excerpt if isinstance(excerpt, str) else str(excerpt)
    s = s.strip()
    if not s:
        return None
    return s[:max_len]


def is_in_anchor(
    finding: Finding, anchor: LLMCall, anchor_text: str, min_len: int
) -> bool:
    if finding.status != FindingStatus.CONFIRMED:
        return False
    if anchor is not None and str(anchor.run_id) in finding.step_ids:
        return True
    if not anchor_text:
        return False
    for ev in finding.evidence[:3]:
        needle = _as_needle(ev.excerpt, 400)
        if needle and len(needle) >= min_len and needle in anchor_text:
            return True
    return False


def is_consumed_downstream(
    finding: Finding, trace: WorkflowTrace, min_len: int
) -> bool:
    if finding.status != FindingStatus.CONFIRMED:
        return False
    t0 = _finding_start_time(finding, trace)
    if t0 is None:
        return False
    for ev in finding.evidence[:3]:
        needle = _as_needle(ev.excerpt, 400)
        if not needle or len(needle) < min_len:
            continue
        for llm in trace.llm_calls:
            if llm.start_time and llm.start_time > t0:
                if needle in anchor_prompt_text(llm):
                    return True
        for tc in trace.tool_calls:
            if tc.start_time and tc.start_time > t0:
                try:
                    if needle in json.dumps(tc.input, default=str):
                        return True
                except Exception:
                    logger.warning(
                        "downstream-consumption check could not serialize a tool "
                        "input for %s; that evidence item is not checked",
                        finding.rule_id,
                        exc_info=True,
                    )
        for snap in trace.state_history:
            try:
                if needle in json.dumps(snap.values, default=str):
                    return True
            except Exception:
                logger.warning(
                    "downstream-consumption check could not serialize a state "
                    "snapshot for %s; that evidence item is not checked",
                    finding.rule_id,
                    exc_info=True,
                )
    return False


# ------------------------------------------------------------------ rank tuple


def build_rank_tuple(
    findings: list[Finding],
    trace: WorkflowTrace,
    anchor: Optional[LLMCall],
    anchor_text: str,
    cfg: ReportConfig,
) -> RankTuple:
    has_anchor = (
        0
        if any(
            is_in_anchor(f, anchor, anchor_text, cfg.min_downstream_needle_len)
            for f in findings
        )
        else 1
    )

    if anchor is not None:
        min_steps = min(steps_to_anchor(f, trace, anchor) for f in findings)
    else:
        min_steps = 999

    consumed = (
        0
        if any(
            is_consumed_downstream(f, trace, cfg.min_downstream_needle_len)
            for f in findings
        )
        else 1
    )

    contradicting = sum(len(f.contradicting_evidence) for f in findings)
    novelty = 0 if contradicting == 0 else 1

    severity = min(cfg.severity_classes.get(detector_of(f), 9) for f in findings)

    # Tie-break: category, rule_id, step_id — lowest across all findings
    cats = sorted(category_of(f) for f in findings)
    rules = sorted(f.rule_id for f in findings)
    steps = sorted(s for f in findings for s in f.step_ids) or [""]

    return RankTuple(
        has_confirmed_in_anchor=has_anchor,
        min_steps_to_anchor=min_steps,
        consumed_downstream=consumed,
        contradicting_count=contradicting,
        novelty=novelty,
        severity_class=severity,
        tie_break_category=cats[0] if cats else "",
        tie_break_rule_id=rules[0] if rules else "",
        tie_break_step_id=steps[0],
    )


def rank_sort_key(rt: RankTuple) -> tuple:
    return (
        rt.has_confirmed_in_anchor,
        rt.min_steps_to_anchor,
        rt.consumed_downstream,
        rt.contradicting_count,
        rt.novelty,
        rt.severity_class,
        rt.tie_break_category,
        rt.tie_break_rule_id,
        rt.tie_break_step_id,
    )


def explain_rank(rt: RankTuple) -> str:
    return (
        f"anchor_confirmed={'yes' if rt.has_confirmed_in_anchor == 0 else 'no'}, "
        f"steps_to_anchor={rt.min_steps_to_anchor}, "
        f"consumed_downstream={'yes' if rt.consumed_downstream == 0 else 'no'}, "
        f"contradictions={rt.contradicting_count}, "
        f"novelty={'novel' if rt.novelty == 0 else 'seen-in-baseline'}, "
        f"severity={rt.severity_class}"
    )


# ------------------------------------------------------------------ coverage


def build_coverage(
    detector_results: dict[str, Optional[FindingBundle]],
    disabled: frozenset[str] | set[str] = frozenset(),
) -> CoverageMatrix:
    """Summarize what each detector could decide.

    `coverage_percent` is the fraction of detectors that produced a decisive
    result (ran clean OR emitted a hard finding) — a detector that only emitted
    UNRESOLVED findings, that crashed, or that was disabled is a gap. `clean_percent`
    is the narrower fraction that came back clean; only that one justifies the
    'no_input_fault_detected' elimination.
    """
    rows: list[CoverageRow] = []
    clean = 0
    found = 0
    enabled_names = [n for n in detector_results if n not in disabled]
    total = len(enabled_names)
    for name in sorted(detector_results):
        bundle = detector_results[name]
        if name in disabled:
            rows.append(
                CoverageRow(detector=name, status="not_run", detail="disabled")
            )
            continue
        if bundle is None:
            rows.append(
                CoverageRow(detector=name, status="not_run", detail="detector raised")
            )
            continue
        has_hard = any(
            f.status in (FindingStatus.CONFIRMED, FindingStatus.SUSPECTED)
            for f in bundle.findings
        )
        has_unresolved = any(
            f.status == FindingStatus.UNRESOLVED for f in bundle.findings
        )
        has_clean = bool(bundle.ruled_out)

        if has_hard:
            rows.append(
                CoverageRow(
                    detector=name,
                    status="found",
                    finding_count=len(bundle.findings),
                    ruled_out_count=len(bundle.ruled_out),
                )
            )
            found += 1
        elif has_unresolved:
            rows.append(
                CoverageRow(
                    detector=name,
                    status="data_gap",
                    finding_count=len(bundle.findings),
                    ruled_out_count=len(bundle.ruled_out),
                    detail="only UNRESOLVED findings",
                )
            )
        elif has_clean:
            rows.append(
                CoverageRow(
                    detector=name,
                    status="clean",
                    ruled_out_count=len(bundle.ruled_out),
                )
            )
            clean += 1
        else:
            rows.append(
                CoverageRow(
                    detector=name, status="data_gap", detail="no findings, no ruled_out"
                )
            )

    decisive = found + clean
    return CoverageMatrix(
        rows=rows,
        found_count=found,
        clean_count=clean,
        total_count=total,
        coverage_percent=(100.0 * decisive / total) if total else 0.0,
        clean_percent=(100.0 * clean / total) if total else 0.0,
        detectors_run=sorted(
            n for n, b in detector_results.items() if b is not None and n not in disabled
        ),
        detectors_not_run=sorted(
            n for n, b in detector_results.items() if b is None or n in disabled
        ),
    )
