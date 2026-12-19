"""build_report — invoke detectors, group findings, rank hypotheses."""

from __future__ import annotations

import logging
from typing import Optional

from ..analysis import (
    AnomalyConfig,
    BehavioralConfig,
    ClaimsConfig,
    ConfigDiffConfig,
    ContextChecksConfig,
    DETECTORS,
    MissingStepsConfig,
    PromptDiffConfig,
    ToolDriftConfig,
    ToolSelectionConfig,
)
from ..analysis.findings import Finding, FindingBundle, FindingStatus
from ..analysis.protocol import run_detector
from ..analysis.tool_profiles import learn_tool_profiles
from ..events import WorkflowTrace
from ..storage.ids import compute_graph_id
from .builders import (
    anchor_prompt_text,
    build_coverage,
    build_rank_tuple,
    category_of,
    detector_of,
    explain_rank,
    finding_id,
    hypothesis_id,
    link_findings,
    order_group,
    rank_sort_key,
    resolve_anchor,
)
from .config import ReportConfig
from .model import (
    DataGap,
    Elimination,
    Hypothesis,
    RankTuple,
    Report,
    now_utc,
)

logger = logging.getLogger(__name__)


_DETECTOR_ORDER = (
    "llm_response",
    "config_diff",
    "tool_drift",
    "prompt_diff",
    "context_checks",
    "tool_selection",
    "behavioral",
    "claims",
    "missing_steps",
)


def _invoke_detectors(
    trace: WorkflowTrace,
    baselines: list[WorkflowTrace],
    store,
    anchor_step_id: Optional[str],
    cfg: Optional["ReportConfig"] = None,
) -> dict[str, Optional[FindingBundle]]:
    cfg = cfg or ReportConfig()
    results: dict[str, Optional[FindingBundle]] = {}

    disabled = set(cfg.disabled_detectors or ())
    baseline_one = baselines[0] if baselines else None
    profiles = learn_tool_profiles(baselines) if baselines else {}
    graph_id = compute_graph_id(trace.graph_topology)
    required = list(cfg.required_steps.get(graph_id, [])) if graph_id else []

    # Positional arguments + keyword arguments each detector may consume.
    plan: dict[str, tuple[tuple, dict]] = {
        "llm_response": ((), {"store": store, "config": AnomalyConfig()}),
        "config_diff": (
            (baselines,),
            {"store": store, "config": ConfigDiffConfig()},
        ),
        "tool_drift": (
            (profiles,),
            {
                "store": store,
                "config": ToolDriftConfig(),
                "baseline_runs": baselines or None,
            },
        ),
        "prompt_diff": (
            (baseline_one,),
            {"store": store, "config": PromptDiffConfig()},
        ),
        "context_checks": (
            (),
            {"store": store, "config": ContextChecksConfig(), "step": anchor_step_id},
        ),
        "tool_selection": (
            (baselines,),
            {"store": store, "config": ToolSelectionConfig()},
        ),
        "behavioral": ((), {"store": store, "config": BehavioralConfig()}),
        "claims": ((), {"store": store, "config": ClaimsConfig()}),
        "missing_steps": (
            (baselines,),
            {"store": store, "config": MissingStepsConfig(), "required": required},
        ),
    }

    for name in _DETECTOR_ORDER:
        if name in disabled:
            results[name] = None  # surfaced as not_run in coverage
            continue
        positional, kwargs = plan[name]
        try:
            results[name] = run_detector(
                DETECTORS[name], trace, positional=positional, kwargs=kwargs
            )
        except Exception:
            logger.exception("%s failed", name)
            results[name] = None

    return results


def _apply_suppressions(
    bundles: dict[str, Optional[FindingBundle]], cfg: "ReportConfig"
) -> None:
    """Drop suppressed findings in place (per-project allowlist / expected)."""
    prefixes = tuple(cfg.suppressed_rules or ())
    fingerprints = set(cfg.suppressed_fingerprints or ())
    if not prefixes and not fingerprints:
        return
    for name, bundle in bundles.items():
        if bundle is None:
            continue
        kept = []
        for f in bundle.findings:
            if prefixes and f.rule_id.startswith(prefixes):
                continue
            if fingerprints and finding_id(f) in fingerprints:
                continue
            kept.append(f)
        bundle.findings = kept


def _hypothesis_status(
    findings: list[Finding],
    trace: WorkflowTrace,
    anchor,
    anchor_text: str,
    cfg: ReportConfig,
) -> FindingStatus:
    from .builders import is_consumed_downstream, is_in_anchor

    confirmed_any = False
    for f in findings:
        # A detector may have already upgraded a CONFIRMED finding to SUSPECTED
        # (because it verified downstream consumption). Preserve that verdict.
        if f.status == FindingStatus.SUSPECTED:
            return FindingStatus.SUSPECTED
        if f.status != FindingStatus.CONFIRMED:
            continue
        confirmed_any = True
        # A confirmed finding whose fault was already consumed downstream (or
        # that lives in the anchor prompt) is consistent with, but not the
        # demonstrated root cause: keep it SUSPECTED.
        if is_in_anchor(f, anchor, anchor_text, cfg.min_downstream_needle_len):
            return FindingStatus.SUSPECTED
        if is_consumed_downstream(f, trace, cfg.min_downstream_needle_len):
            return FindingStatus.SUSPECTED
    # A confirmed finding that was not consumed is the directly demonstrated
    # cause the contract allows to be reported as CONFIRMED.
    if confirmed_any:
        return FindingStatus.CONFIRMED
    return FindingStatus.UNRESOLVED


def _merge_how_to_verify(findings: list[Finding]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for f in findings:
        v = f.how_to_verify.strip()
        if v and v not in seen:
            seen.add(v)
            out.append(v)
    return out


def _hypothesis_title(findings: list[Finding], category: str) -> str:
    first = findings[0]
    if len(findings) == 1:
        return first.title
    return f"{first.title} (+ {len(findings) - 1} linked)"


def _build_hypotheses(
    findings: list[Finding],
    trace: WorkflowTrace,
    anchor,
    cfg: ReportConfig,
) -> list[Hypothesis]:
    anchor_text = anchor_prompt_text(anchor)
    groups = link_findings(findings)

    hypotheses: list[Hypothesis] = []
    for group in groups:
        group = order_group(group, cfg.severity_classes)
        fids = [finding_id(f) for f in group]
        category = category_of(group[0])
        status = _hypothesis_status(group, trace, anchor, anchor_text, cfg)
        rt = build_rank_tuple(group, trace, anchor, anchor_text, cfg)
        h = Hypothesis(
            id=hypothesis_id(fids),
            title=_hypothesis_title(group, category),
            category=category,
            status=status,
            rank=0,
            rank_tuple=rt,
            rank_reason=explain_rank(rt),
            finding_ids=fids,
            linked_findings=group,
            supporting_evidence=[
                {
                    "rule_id": f.rule_id,
                    "step_ids": f.step_ids,
                    "run_id": (f.evidence[0].run_id if f.evidence else ""),
                    "baseline_run_id": (
                        f.evidence[0].baseline_run_id if f.evidence else None
                    ),
                    "locator": (f.evidence[0].locator if f.evidence else None),
                    "excerpt": (f.evidence[0].excerpt if f.evidence else ""),
                }
                for f in group[: cfg.max_hypothesis_evidence_items]
            ],
            contradicting_evidence=[
                {
                    "rule_id": f.rule_id,
                    "step_id": ev.step_id,
                    "run_id": ev.run_id,
                    "baseline_run_id": ev.baseline_run_id,
                    "locator": ev.locator,
                    "excerpt": ev.excerpt,
                }
                for f in group
                for ev in f.contradicting_evidence
            ],
            how_to_verify=_merge_how_to_verify(group),
            data_gaps=[f.detail for f in group if f.status == FindingStatus.UNRESOLVED],
        )
        hypotheses.append(h)

    hypotheses.sort(key=lambda h: rank_sort_key(h.rank_tuple))
    for i, h in enumerate(hypotheses, start=1):
        h.rank = i
    return hypotheses


def _build_elimination(
    coverage, cfg: ReportConfig, has_hard_finding: bool
) -> Elimination:
    covered = [row.detector for row in coverage.rows if row.status == "clean"]
    gaps = [row.detector for row in coverage.rows if row.status == "data_gap"]
    missing = [row.detector for row in coverage.rows if row.status == "not_run"]
    eligible = (
        not has_hard_finding
        and coverage.clean_percent / 100.0 >= cfg.coverage_threshold
    )
    if eligible:
        msg = (
            "no_input_fault_detected: no confirmed input-side fault; every "
            "detector that could run came back clean. Model reasoning is out "
            "of scope for these checks."
        )
    elif has_hard_finding:
        msg = (
            "elimination hypothesis suppressed: at least one confirmed finding exists."
        )
    else:
        msg = (
            "insufficient coverage: fewer than "
            f"{int(cfg.coverage_threshold * 100)}% of detectors ran clean."
        )
    return Elimination(
        emitted=eligible,
        coverage_percent=coverage.coverage_percent,
        clean_percent=coverage.clean_percent,
        coverage_threshold=cfg.coverage_threshold * 100.0,
        message=msg,
        covered_checks=covered,
        data_gap_checks=gaps,
        missing_detectors=missing,
    )


def _build_data_gaps(findings: list[Finding]) -> list[DataGap]:
    seen: set[str] = set()
    out: list[DataGap] = []
    for f in findings:
        if f.status != FindingStatus.UNRESOLVED:
            continue
        if f.rule_id in seen:
            continue
        seen.add(f.rule_id)
        out.append(
            DataGap(
                rule_id=f.rule_id,
                detector=detector_of(f),
                detail=f.detail or "missing data",
                proposed_change=f.how_to_verify or "extend recorder",
            )
        )
    out.sort(key=lambda g: (g.detector, g.rule_id))
    return out


def _content_hash(report: Report) -> str:
    import hashlib

    payload = report.model_copy(
        update={
            "generated_at": None,
            "content_hash": "",
        }
    )
    blob = payload.model_dump_json(indent=2)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def _str_id(v) -> str:
    return str(v)


def build_report(
    run_id,
    store,
    config: Optional[ReportConfig] = None,
    anchor: Optional[str] = None,
    baseline=None,
    note: Optional[str] = None,
) -> Report:
    cfg = config or ReportConfig()

    trace = store.load(run_id)
    if baseline is None:
        baseline_traces = store.list_successful_baselines(
            trace.run_id, k=cfg.default_baseline_k
        )
    else:
        # list of ids or traces
        baseline_traces = []
        for b in baseline:
            if isinstance(b, WorkflowTrace):
                baseline_traces.append(b)
            else:
                baseline_traces.append(store.load(b))

    anchor_call = resolve_anchor(trace, anchor)
    anchor_step_id = _str_id(anchor_call.run_id) if anchor_call else None

    detector_results = _invoke_detectors(
        trace,
        baseline_traces,
        store,
        anchor_step_id,
        cfg=cfg,
    )
    _apply_suppressions(detector_results, cfg)
    coverage = build_coverage(detector_results, disabled=frozenset(cfg.disabled_detectors or ()))

    all_findings: list[Finding] = []
    all_ruled: list[Finding] = []
    for name in _DETECTOR_ORDER:
        bundle = detector_results.get(name)
        if bundle is None:
            continue
        all_findings.extend(bundle.findings)
        all_ruled.extend(bundle.ruled_out)

    hard_findings = [
        f
        for f in all_findings
        if f.status in (FindingStatus.CONFIRMED, FindingStatus.SUSPECTED)
    ]
    hypotheses = (
        _build_hypotheses(
            hard_findings,
            trace,
            anchor_call,
            cfg,
        )
        if hard_findings
        else []
    )

    confirmed = [f for f in all_findings if f.status == FindingStatus.CONFIRMED]
    unresolved = [f for f in all_findings if f.status == FindingStatus.UNRESOLVED]
    confirmed_hyps = [h for h in hypotheses if h.status == FindingStatus.CONFIRMED]
    suspected = [h for h in hypotheses if h.status == FindingStatus.SUSPECTED]
    gaps = _build_data_gaps(all_findings)
    elimination = _build_elimination(
        coverage,
        cfg,
        has_hard_finding=bool(hard_findings),
    )

    report = Report(
        schema_version=cfg.schema_version,
        run_id=_str_id(trace.run_id),
        anchor_step_id=anchor_step_id,
        note=note,
        baseline_run_ids=[_str_id(b.run_id) for b in baseline_traces],
        coverage=coverage,
        hypotheses=hypotheses,
        confirmed_findings=confirmed,
        confirmed_hypotheses=confirmed_hyps,
        suspected_hypotheses=suspected,
        unresolved_findings=unresolved,
        ruled_out_findings=all_ruled,
        data_gaps=gaps,
        elimination=elimination,
        content_hash="",
        generated_at=now_utc(),
    )
    report.content_hash = _content_hash(report)
    return report
