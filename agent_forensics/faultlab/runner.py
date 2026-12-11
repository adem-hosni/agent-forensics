"""Run healthy baselines, faulty runs, and clean controls end-to-end."""

from __future__ import annotations

import random
import time
import uuid
from dataclasses import dataclass, field
from typing import Optional

from agent_forensics import LangGraphCapture
from agent_forensics.analysis.findings import FindingStatus
from agent_forensics.report import Report, build_report, ReportConfig
from agent_forensics.storage import SqlAlchemyStore
from langchain_core.messages import AIMessage, HumanMessage

from .fake_model import ScriptedChatModel
from .faults import Fault, FaultVariant
from .injectors import RunContext
from .reference_agent import (
    DEFAULT_SYSTEM_PROMPT,
    DEFAULT_TOOLS,
    build_reference_graph,
    healthy_script,
)


@dataclass
class ScenarioResult:
    scenario_id: str
    fault_id: Optional[str]  # None for clean runs
    variant_id: Optional[int]
    seed: int
    run_id: str
    expected_category: Optional[str]
    expected_rule: Optional[str]
    expected_status: Optional[str]
    # Filled in after analysis
    detected_rule: Optional[str] = None
    detected_status: Optional[str] = None
    top1_category: Optional[str] = None
    top3_categories: list[str] = field(default_factory=list)
    elimination_emitted: bool = False
    anchor_matches: bool = False
    confirmed_count: int = 0
    suspected_count: int = 0
    unresolved_count: int = 0
    analysis_seconds: float = 0.0
    harness_error: Optional[str] = None
    applied: bool = False

    def to_dict(self) -> dict:
        return {
            "scenario_id": self.scenario_id,
            "fault_id": self.fault_id,
            "variant_id": self.variant_id,
            "seed": self.seed,
            "run_id": self.run_id,
            "expected_category": self.expected_category,
            "expected_rule": self.expected_rule,
            "expected_status": self.expected_status,
            "detected_rule": self.detected_rule,
            "detected_status": self.detected_status,
            "top1_category": self.top1_category,
            "top3_categories": self.top3_categories,
            "elimination_emitted": self.elimination_emitted,
            "anchor_matches": self.anchor_matches,
            "confirmed_count": self.confirmed_count,
            "suspected_count": self.suspected_count,
            "unresolved_count": self.unresolved_count,
            "analysis_seconds": self.analysis_seconds,
            "harness_error": self.harness_error,
            "applied": self.applied,
        }


def _user_input(rng: random.Random) -> str:
    # Deterministic variation from the seed.
    cid = f"C-{rng.randint(100, 999):03d}"
    templates = [
        f"Customer {cid} is asking about a refund.",
        f"Please help customer {cid}.",
        f"Can you check {cid}'s account?",
    ]
    return rng.choice(templates)


def _run_one(
    *,
    store: SqlAlchemyStore,
    seed: int,
    fault: Optional[Fault] = None,
    variant: Optional[FaultVariant] = None,
) -> tuple[str, RunContext, Optional[str]]:
    """Run one graph execution; return (run_id, ctx, harness_error?)."""
    rng = random.Random(seed)
    ctx = RunContext()

    if fault and variant:
        try:
            variant.install(ctx)
        except Exception as exc:
            return ("", ctx, f"install failed: {exc}")

    user_input = _user_input(rng)
    script = healthy_script(
        user_input.split()[1] if len(user_input.split()) > 1 else "C-001"
    )

    model_name = ctx.model_name_override or "scripted-reference"
    base_model = ScriptedChatModel(
        responses=script,
        model_name=model_name,
    )
    model = ctx.wrap_model(base_model)

    tools = [t for t in DEFAULT_TOOLS if t.name not in ctx.removed_tool_names]
    tools += ctx.extra_tools
    tools = [ctx.wrap_tool(t) for t in tools]

    graph = build_reference_graph(
        model,
        tools,
        system_prompt=ctx.system_prompt_override or DEFAULT_SYSTEM_PROMPT,
    )

    thread_id = f"seed-{seed}-{uuid.uuid4().hex[:8]}"
    capture = LangGraphCapture(
        graph,
        checkpointer_config={"configurable": {"thread_id": thread_id}},
    )
    try:
        trace = __import__("anyio").run(
            capture.ainvoke,
            {"messages": [HumanMessage(content=user_input)]},
            {"configurable": {"thread_id": thread_id}},
        )
    except Exception as exc:
        return ("", ctx, f"run failed: {exc}")

    store.save_trace(trace, replace=True)
    return (str(trace.run_id), ctx, None)


def _analyze(
    store: SqlAlchemyStore,
    run_id: str,
    baseline_ids: list[str],
    required_steps: Optional[list[str]] = None,
) -> tuple[Report, float]:
    t0 = time.perf_counter()
    cfg = ReportConfig()
    if required_steps:
        from agent_forensics.storage.ids import compute_graph_id

        trace = store.load(run_id)
        gid = compute_graph_id(trace.graph_topology)
        if gid:
            cfg.required_steps = {gid: list(required_steps)}
    report = build_report(
        run_id,
        store,
        config=cfg,
        baseline=baseline_ids,
    )
    elapsed = time.perf_counter() - t0
    return report, elapsed


def _match_finding(
    report: Report, expected_detector: str, expected_rule: str
) -> Optional[tuple[str, FindingStatus]]:
    """Return (rule_id, status) for the matching finding, or None."""

    # Normalize rule id (llm_response emits bare ids)
    def short(rid: str) -> str:
        return rid.split(".", 1)[1] if "." in rid else rid

    wanted_short = short(expected_rule)
    all_findings = (
        list(report.confirmed_findings)
        + list(report.unresolved_findings)
        + [f for h in report.hypotheses for f in h.linked_findings]
    )
    for f in all_findings:
        if short(f.rule_id) == wanted_short:
            return (f.rule_id, f.status)
    return None


def run_scenario(
    *,
    store: SqlAlchemyStore,
    seed: int,
    fault: Optional[Fault] = None,
    variant: Optional[FaultVariant] = None,
    baseline_run_ids: list[str],
) -> ScenarioResult:
    scenario_id = (
        f"{fault.id}--v{variant.variant_id}--s{seed}"
        if fault and variant
        else f"clean--s{seed}"
    )
    run_id, ctx, err = _run_one(store=store, seed=seed, fault=fault, variant=variant)
    if err:
        return ScenarioResult(
            scenario_id=scenario_id,
            fault_id=fault.id if fault else None,
            variant_id=variant.variant_id if variant else None,
            seed=seed,
            run_id="",
            expected_category=fault.expected_category if fault else None,
            expected_rule=fault.expected_rule if fault else None,
            expected_status=fault.expected_status if fault else None,
            harness_error=err,
        )

    report, elapsed = _analyze(
        store, run_id, baseline_run_ids,
        required_steps=(fault.required_steps if fault else None),
    )

    res = ScenarioResult(
        scenario_id=scenario_id,
        fault_id=fault.id if fault else None,
        variant_id=variant.variant_id if variant else None,
        seed=seed,
        run_id=run_id,
        expected_category=fault.expected_category if fault else None,
        expected_rule=fault.expected_rule if fault else None,
        expected_status=fault.expected_status if fault else None,
        elimination_emitted=report.elimination.emitted,
        confirmed_count=len(report.confirmed_findings),
        suspected_count=len(report.suspected_hypotheses),
        unresolved_count=len(report.unresolved_findings),
        analysis_seconds=elapsed,
        applied=ctx.applied,
    )

    if fault and fault.expected_detector != "none":
        match = _match_finding(report, fault.expected_detector, fault.expected_rule)
        if match:
            res.detected_rule, res.detected_status = match[0], match[1].value

    if report.hypotheses:
        res.top1_category = report.hypotheses[0].category
        res.top3_categories = [h.category for h in report.hypotheses[:3]]

    if not ctx.applied:
        res.harness_error = "fault hook never fired"

    return res


def run_plan(
    *,
    store: SqlAlchemyStore,
    faults: list[Fault],
    seeds: list[int],
    baseline_runs: int,
    clean_runs: int,
) -> dict:
    # 1. Generate baselines for each seed
    baseline_ids_by_seed: dict[int, list[str]] = {}
    for seed in seeds:
        ids: list[str] = []
        for i in range(baseline_runs):
            rid, _, err = _run_one(store=store, seed=seed * 1_000_000 + i)
            if err:
                raise RuntimeError(f"baseline failed: {err}")
            ids.append(rid)
        baseline_ids_by_seed[seed] = ids

    results: list[ScenarioResult] = []

    # 2. Faulty runs
    for fault in faults:
        for variant in fault.variants:
            for seed in seeds:
                results.append(
                    run_scenario(
                        store=store,
                        seed=seed,
                        fault=fault,
                        variant=variant,
                        baseline_run_ids=baseline_ids_by_seed[seed],
                    )
                )

    # 3. Clean runs (not used as baselines)
    for i in range(clean_runs):
        seed = 900_000_000 + i
        rid, _, err = _run_one(store=store, seed=seed)
        if err:
            continue
        report, elapsed = _analyze(
            store, rid, baseline_ids_by_seed[seeds[0]] if seeds else []
        )
        results.append(
            ScenarioResult(
                scenario_id=f"clean--s{seed}",
                fault_id=None,
                variant_id=None,
                seed=seed,
                run_id=rid,
                expected_category=None,
                expected_rule=None,
                expected_status=None,
                elimination_emitted=report.elimination.emitted,
                confirmed_count=len(report.confirmed_findings),
                suspected_count=len(report.suspected_hypotheses),
                unresolved_count=len(report.unresolved_findings),
                top1_category=(
                    report.hypotheses[0].category if report.hypotheses else None
                ),
                analysis_seconds=elapsed,
                applied=True,
            )
        )

    return {
        "results": [r.to_dict() for r in results],
        "baselines_by_seed": {str(k): v for k, v in baseline_ids_by_seed.items()},
    }
