"""Detector: missing required / baseline steps.

Deterministic, no LLM. Two rules:

* ``missing_steps.required_step_missing`` (CONFIRMED) — a user-declared tool or
  node name (``required`` in :class:`MissingStepsConfig`, or a value loaded from
  a graph-id keyed file via :func:`load_required_steps`) never executes in the
  run. The declaration is the evidence that the step was expected.
* ``missing_steps.baseline_step_missing`` (SUSPECTED) — a tool or node that
  executes in *all* successful baselines is absent from this run. Requires at
  least ``min_baselines`` baselines; below that it emits UNRESOLVED stating the
  count. Steps present in only some baselines (conditional branches) are
  ignored.

Every finding cites the declared requirement or the baseline run ids, and the
closest executed nodes immediately before and after where the step should have
appeared.
"""

from __future__ import annotations

from typing import Any, Iterable, Optional

from ..events import NodeExecution, ToolCall, WorkflowTrace
from .findings import Evidence, Finding, FindingBundle, FindingStatus
from .missing_steps_config import MissingStepsConfig
from .refs import finalize_findings


def _graph_node_names(trace: WorkflowTrace) -> set[str]:
    topo = trace.graph_topology or {}
    nodes = topo.get("nodes") if isinstance(topo, dict) else None
    names: set[str] = set()
    if isinstance(nodes, list):
        for n in nodes:
            if isinstance(n, dict):
                # skip internal runnables; keep user-facing node ids
                nid = n.get("id")
                if isinstance(nid, str) and not nid.startswith("__"):
                    names.add(nid)
    return names


def _executed_step_names(trace: WorkflowTrace) -> set[str]:
    """Names of tools and nodes that executed at least once."""
    names = {t.tool_name for t in trace.tool_calls if t.tool_name}
    names |= {n.name for n in trace.nodes if n.name}
    return names


def _ordered_events(trace: WorkflowTrace) -> list[tuple[float, str, Any]]:
    """Tool calls and node executions ordered by start_time."""
    events: list[tuple[float, str, Any]] = []
    for t in trace.tool_calls:
        if t.start_time is not None:
            events.append((t.start_time.timestamp(), "tool", t))
    for n in trace.nodes:
        if n.start_time is not None:
            events.append((n.start_time.timestamp(), "node", n))
    events.sort(key=lambda e: (e[0], e[1]))
    return events


def _neighbor_evidence(
    trace: WorkflowTrace, events: list[tuple[float, str, Any]]
) -> tuple[Optional[Evidence], Optional[Evidence]]:
    """Closest executed node before and after the last tool/node boundary.

    Since a missing step has no position of its own, we anchor on the final
    executed event: the node before it and after it (usually the finalize node)
    bracket where the missing step would have run.
    """
    node_events = [(i, e) for i, e in enumerate(events) if e[1] == "node"]
    if not node_events:
        return None, None

    def _node_index(ev: Any) -> Optional[int]:
        for i, n in enumerate(trace.nodes):
            if n is ev:
                return i
        return None

    idx, ev = node_events[-1]
    before_ev = node_events[-2][1] if len(node_events) >= 2 else None
    node_idx = _node_index(ev[2])
    before = None
    if before_ev is not None:
        before = Evidence(
            step_id=str(getattr(before_ev[2], "run_id", "")),
            field_path=f"nodes[{_node_index(before_ev[2]) or 0}].name",
            excerpt=getattr(before_ev[2], "name", None),
            locator="closest executed node before the missing step",
        )
    after = None
    if node_idx is not None:
        after = Evidence(
            step_id=str(getattr(ev[2], "run_id", "")),
            field_path=f"nodes[{node_idx}].name",
            excerpt=getattr(ev[2], "name", None),
            locator="closest executed node after the missing step",
        )
    return before, after


def _declaration_evidence(trace: WorkflowTrace, name: str) -> Evidence:
    """Evidence for the requirement itself (run-level)."""
    return Evidence(
        step_id="",
        field_path="graph_topology",
        excerpt=name,
        locator=f"declared required step {name!r}",
    )


def _required_rule(
    trace: WorkflowTrace, required: Iterable[str]
) -> list[Finding]:
    declared = list(dict.fromkeys(n for n in required if n))
    if not declared:
        return []
    executed = _executed_step_names(trace)
    events = _ordered_events(trace)
    before, after = _neighbor_evidence(trace, events)
    findings: list[Finding] = []
    for name in declared:
        if name in executed:
            continue
        evidence = [_declaration_evidence(trace, name)]
        if before is not None:
            evidence.append(before)
        if after is not None:
            evidence.append(after)
        findings.append(
            Finding(
                rule_id="missing_steps.required_step_missing",
                title=f"Required step {name!r} did not execute",
                status=FindingStatus.CONFIRMED,
                step_ids=[],
                field_paths=["graph_topology"],
                evidence=evidence,
                contradicting_evidence=[],
                how_to_verify=(
                    f"Confirm no tool_calls[] or nodes[] named {name!r} exist in "
                    "this run."
                ),
                detail=(
                    f"declared required step {name!r} has zero executions "
                    f"(executed: {sorted(executed)})"
                ),
            )
        )
    return findings


def _baseline_rule(
    trace: WorkflowTrace,
    baselines: list[WorkflowTrace],
    cfg: MissingStepsConfig,
) -> list[Finding]:
    n = len(baselines)
    if n < cfg.min_baselines:
        return [
            Finding(
                rule_id="missing_steps.baseline_step_missing",
                title="Baseline step check cannot be evaluated",
                status=FindingStatus.UNRESOLVED,
                step_ids=[],
                field_paths=["graph_topology"],
                evidence=[
                    Evidence(
                        step_id="",
                        field_path="run_id",
                        excerpt=str(b.run_id),
                        baseline_run_id=str(b.run_id),
                        locator="baseline run",
                    )
                    for b in baselines
                ],
                contradicting_evidence=[],
                how_to_verify=(
                    f"Provide at least {cfg.min_baselines} successful baselines "
                    "for this graph."
                ),
                detail=(
                    f"only {n} baseline(s) available; need >= "
                    f"{cfg.min_baselines} to test for a universally-present step"
                ),
            )
        ]

    per_baseline: list[set[str]] = [
        _executed_step_names(b) for b in baselines
    ]
    universal = set.intersection(*per_baseline) if per_baseline else set()
    executed = _executed_step_names(trace)
    # Only names that executed in the failing run's own tool/node vocabulary
    # matter; a step absent but never part of the graph is still absence.
    missing = sorted(universal - executed)
    if not missing:
        return []

    events = _ordered_events(trace)
    before, after = _neighbor_evidence(trace, events)
    findings: list[Finding] = []
    for name in missing:
        evidence = [
            Evidence(
                step_id="",
                field_path="run_id",
                excerpt=str(b.run_id),
                baseline_run_id=str(b.run_id),
                locator=f"baseline executed {name!r}",
            )
            for b in baselines
        ]
        if before is not None:
            evidence.append(before)
        if after is not None:
            evidence.append(after)
        findings.append(
            Finding(
                rule_id="missing_steps.baseline_step_missing",
                title=f"Step {name!r} present in all baselines but missing here",
                status=FindingStatus.SUSPECTED,
                step_ids=[],
                field_paths=["graph_topology"],
                evidence=evidence,
                contradicting_evidence=[],
                how_to_verify=(
                    f"Every one of {n} baselines executed {name!r}; this run did "
                    "not. Confirm the step was required for this request."
                ),
                detail=(
                    f"{name!r} executed in all {n} baselines but not in this run"
                ),
            )
        )
    return findings


def detect_missing_steps(
    trace: Optional[WorkflowTrace],
    baselines: Optional[list[WorkflowTrace]] = None,
    required: Optional[Iterable[str]] = None,
    store: object = None,
    config: Optional[MissingStepsConfig] = None,
) -> FindingBundle:
    """Detector entry point for missing required / baseline steps.

    Works with no baselines: only ``required_step_missing`` runs then.
    """
    cfg = config or MissingStepsConfig()
    if trace is None:
        return FindingBundle(findings=[], ruled_out=[])

    required_names = list(required) if required is not None else list(cfg.required)
    baseline_list = list(baselines or [])

    findings: list[Finding] = []
    ruled_out: list[Finding] = []

    req = _required_rule(trace, required_names)
    if req:
        findings.extend(req)
    else:
        ruled_out.append(
            Finding(
                rule_id="missing_steps.required_step_missing",
                title="All declared required steps executed",
                status=FindingStatus.RULED_OUT,
                how_to_verify="Re-run with -v; the check ran and found nothing.",
                detail=(
                    f"{len(required_names)} declared requirement(s); "
                    f"{len(_executed_step_names(trace))} distinct step(s) executed"
                ),
            )
        )

    base = _baseline_rule(trace, baseline_list, cfg)
    if base:
        findings.extend(base)
    else:
        ruled_out.append(
            Finding(
                rule_id="missing_steps.baseline_step_missing",
                title="No universally-present baseline step is missing",
                status=FindingStatus.RULED_OUT,
                how_to_verify="Re-run with -v; the check ran and found nothing.",
                detail=f"evaluated {len(baseline_list)} baseline(s)",
            )
        )

    findings.sort(key=lambda f: (f.rule_id, f.title))
    ruled_out.sort(key=lambda f: f.rule_id)
    finalize_findings(findings, trace, baselines=baseline_list)
    return FindingBundle(findings=findings, ruled_out=ruled_out)
