"""Run every registered detector on a trace, exactly as the report engine does.

Used by the gap-analysis script and tests so they can see *which* findings fired,
including the ones the report would drop as UNRESOLVED. The detector plan mirrors
``agent_forensics.report.engine._invoke_detectors``; keep them in step.
"""

from __future__ import annotations

from typing import Optional

from agent_forensics.analysis import (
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
from agent_forensics.analysis.protocol import run_detector
from agent_forensics.analysis.tool_profiles import learn_tool_profiles
from agent_forensics.events import WorkflowTrace
from agent_forensics.storage.ids import compute_graph_id

# Detectors that need baselines to say anything; none of the fixture agents
# supply baselines, so these are reported as "no baseline" rather than "clean".
BASELINE_DEPENDENT = {"tool_drift", "prompt_diff", "tool_selection", "missing_steps"}


def detector_plan(
    trace: WorkflowTrace,
    baselines: Optional[list[WorkflowTrace]] = None,
    store=None,
    anchor_step_id: Optional[str] = None,
) -> dict[str, tuple[tuple, dict]]:
    baselines = list(baselines or [])
    baseline_one = baselines[0] if baselines else None
    profiles = learn_tool_profiles(baselines) if baselines else {}
    graph_id = compute_graph_id(trace.graph_topology)
    return {
        "llm_response": ((), {"store": store, "config": AnomalyConfig()}),
        "config_diff": ((baselines,), {"store": store, "config": ConfigDiffConfig()}),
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
            {"store": store, "config": MissingStepsConfig(), "required": []},
        ),
    }


def run_all_detectors(
    trace: WorkflowTrace,
    baselines: Optional[list[WorkflowTrace]] = None,
    store=None,
) -> dict[str, object]:
    """Return ``{detector_name: FindingBundle}`` for every registered detector."""
    plan = detector_plan(trace, baselines, store)
    out: dict[str, object] = {}
    for name, fn in DETECTORS.items():
        positional, kwargs = plan[name]
        out[name] = run_detector(fn, trace, positional=positional, kwargs=kwargs)
    return out


def hard_findings(bundles: dict[str, object]) -> list:
    """CONFIRMED or SUSPECTED findings across all bundles, sorted stably."""
    from agent_forensics.analysis.findings import FindingStatus

    hard = (FindingStatus.CONFIRMED, FindingStatus.SUSPECTED)
    out = []
    for bundle in bundles.values():
        if bundle is None:
            continue
        out.extend(f for f in bundle.findings if f.status in hard)
    out.sort(key=lambda f: (f.rule_id, f.step_ids[0] if f.step_ids else ""))
    return out
