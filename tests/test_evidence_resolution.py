"""Every evidence item emitted by a detector must resolve to recorded data."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest

from agent_forensics.analysis import (
    AnomalyConfig,
    ConfigDiffConfig,
    ContextChecksConfig,
    PromptDiffConfig,
    ToolDriftConfig,
    detect_context_issues,
    detect_llm_response_anomalies,
    detect_tool_output_drift,
    diff_assembled_prompts,
    diff_config_fingerprints,
    learn_tool_profiles,
)
from agent_forensics.analysis.findings import Evidence, FindingStatus
from agent_forensics.analysis.refs import EvidenceResolutionError, resolve_evidence
from agent_forensics.events import LLMCall, NodeExecution, ToolCall, WorkflowTrace

BASE = datetime(2026, 1, 1, tzinfo=timezone.utc)
RUN = uuid4()


def _llm(*, system="You are a support agent.", content="ok", run_id=None, messages=None):
    nid = uuid4()
    if messages is None:
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": "where is order 123?"},
        ]
    return LLMCall(
        model_name="gpt-4o",
        provider="openai",
        llm_config={"model_name": "gpt-4o", "temperature": 0.0, "max_tokens": 256},
        temperature=0.0,
        max_tokens=256,
        run_id=run_id or uuid4(),
        parent_run_id=nid,
        start_time=BASE,
        end_time=BASE + timedelta(seconds=1),
        prompts={
            "messages": messages,
        },
        responses={
            "generations": [
                [
                    {
                        "generation_info": {"finish_reason": "stop"},
                        "message": {
                            "content": content,
                            "tool_calls": [],
                            "response_metadata": {"model_name": "gpt-4o"},
                        },
                    }
                ]
            ]
        },
    )


def _trace(*, llm_calls, tool_calls=(), run_id=None, nodes=()):
    return WorkflowTrace(
        run_id=run_id or uuid4(),
        start_time=BASE,
        end_time=BASE + timedelta(seconds=5),
        llm_calls=list(llm_calls),
        tool_calls=list(tool_calls),
        nodes=list(nodes),
        graph_topology={"nodes": [{"id": "agent"}], "edges": []},
        completed=True,
    )


def _tool(name="lookup", output=None, run_id=None):
    return ToolCall(
        tool_name=name,
        tool_call_id=f"tc-{run_id}",
        run_id=run_id or uuid4(),
        start_time=BASE,
        end_time=BASE + timedelta(seconds=1),
        status="success",
        raw_output=output if output is not None else {"a": 1, "b": "two"},
        output_type="json",
        tool_metadata={"name": name, "description": "Lookup.", "args_schema": {"q": "str"}},
    )


def _evidence(findings):
    for finding in findings:
        for ev in [*finding.evidence, *finding.contradicting_evidence]:
            yield finding, ev


def _assert_resolves(findings, trace, baselines=()):
    seen = []
    for finding, ev in _evidence(findings):
        assert "[]" not in ev.field_path, (
            f"{finding.rule_id} left an unindexed field_path: {ev.field_path}"
        )
        assert ev.run_id or ev.baseline_run_id, (
            f"{finding.rule_id} evidence has no run reference"
        )
        value = resolve_evidence(ev, trace, baselines)
        assert value is not None or ev.field_path.endswith("output")
        seen.append(ev.field_path)
    assert seen, "fixture produced no evidence; the test would be vacuous"


# ------------------------------------------------------------------ detectors


def test_config_diff_and_prompt_diff_evidence_resolves():
    """The two-run baseline case from the audit report."""
    baseline_llm = _llm(system="You are a terse assistant.")
    failing_llm = _llm(system="You are verbose and mention the refund policy.")
    baseline = _trace(llm_calls=[baseline_llm])
    failing = _trace(llm_calls=[failing_llm])

    cfg_bundle = diff_config_fingerprints(
        failing, [baseline], config=ConfigDiffConfig()
    )
    _assert_resolves(cfg_bundle.findings, failing, [baseline])

    prompt_bundle = diff_assembled_prompts(
        failing, baseline, config=PromptDiffConfig()
    )
    _assert_resolves(prompt_bundle.findings, failing, [baseline])

    # Baseline-side evidence must name the baseline run, not a fake "baselines:N".
    baseline_ev = [
        ev
        for _, ev in _evidence(prompt_bundle.findings)
        if ev.baseline_run_id is not None
    ]
    assert baseline_ev, "expected at least one baseline-side evidence item"
    assert all(ev.baseline_run_id == str(baseline.run_id) for ev in baseline_ev)


def test_context_and_llm_response_evidence_resolves():
    empty = _llm(content="")  # empty response => llm_response finding
    llm_trace = _trace(llm_calls=[empty])
    llm_bundle = detect_llm_response_anomalies(llm_trace, config=AnomalyConfig())
    _assert_resolves(llm_bundle.findings, llm_trace)

    # An orphan tool result gives context_checks concrete recorded evidence.
    ctx_call = _llm(
        messages=[
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "hi"},
            {"role": "tool", "content": "result", "tool_call_id": "ghost"},
        ]
    )
    ctx_trace = _trace(llm_calls=[ctx_call])
    ctx_bundle = detect_context_issues(ctx_trace, config=ContextChecksConfig())
    _assert_resolves(ctx_bundle.findings, ctx_trace)


def test_tool_drift_evidence_resolves():
    baselines = [
        _trace(llm_calls=[_llm()], tool_calls=[_tool(run_id=uuid4())])
        for _ in range(3)
    ]
    failing_tool = _tool(output={"a": "now-a-string", "b": "two"})
    failing = _trace(llm_calls=[_llm()], tool_calls=[failing_tool])

    profiles = learn_tool_profiles(baselines, config=ToolDriftConfig())
    bundle = detect_tool_output_drift(
        failing,
        profiles,
        config=ToolDriftConfig(),
        baseline_runs=baselines,
    )
    _assert_resolves(bundle.findings, failing, baselines)


# ------------------------------------------------------------------ resolver


def test_unresolvable_reference_raises():
    trace = _trace(llm_calls=[_llm()])
    bogus = Evidence(
        run_id=str(trace.run_id),
        step_id=str(uuid4()),
        field_path="llm_calls[0].prompts.messages",
    )
    with pytest.raises(EvidenceResolutionError):
        resolve_evidence(bogus, trace)


def test_mismatched_index_raises():
    call = _llm()
    other = _llm()
    trace = _trace(llm_calls=[call, other])
    wrong = Evidence(
        run_id=str(trace.run_id),
        step_id=str(other.run_id),
        field_path="llm_calls[0].prompts.messages",
    )
    with pytest.raises(EvidenceResolutionError):
        resolve_evidence(wrong, trace)


def test_flat_response_shape_evidence_resolves():
    """Some traces store `responses` as the message dict, not generations."""
    call = _llm(content="")
    call.responses = {
        "content": "",
        "tool_calls": [],
        "additional_kwargs": {},
        "response_metadata": {},
        "usage_metadata": {},
    }
    trace = _trace(llm_calls=[call])
    bundle = detect_llm_response_anomalies(trace, config=AnomalyConfig())
    _assert_resolves(bundle.findings, trace)


# ------------------------------------------------------------------ schema


def test_old_schema_report_fills_evidence_run_id():
    from agent_forensics.report.render import validate_json

    payload = {
        "schema_version": "1.0.0",
        "run_id": str(RUN),
        "anchor_step_id": None,
        "note": None,
        "baseline_run_ids": [],
        "coverage": {
            "rows": [],
            "found_count": 0,
            "clean_count": 0,
            "total_count": 0,
            "coverage_percent": 0.0,
            "clean_percent": 0.0,
            "detectors_run": [],
            "detectors_not_run": [],
        },
        "hypotheses": [],
        "confirmed_findings": [
            {
                "rule_id": "empty_response",
                "title": "t",
                "status": "CONFIRMED",
                "step_ids": [],
                "field_paths": [],
                "how_to_verify": "v",
                "evidence": [
                    {"step_id": "s", "field_path": "llm_calls[0].responses", "excerpt": "x"}
                ],
                "contradicting_evidence": [],
            }
        ],
        "suspected_hypotheses": [],
        "unresolved_findings": [],
        "ruled_out_findings": [],
        "data_gaps": [],
        "elimination": {
            "emitted": False,
            "coverage_percent": 0.0,
            "clean_percent": 0.0,
            "coverage_threshold": 80.0,
            "message": "",
            "covered_checks": [],
            "data_gap_checks": [],
            "missing_detectors": [],
        },
        "content_hash": "",
    }
    import json

    report = validate_json(json.dumps(payload))
    ev = report.confirmed_findings[0].evidence[0]
    assert ev.run_id == str(RUN)


def test_new_reports_use_schema_2():
    trace = _trace(llm_calls=[_llm(content="")])
    report = _build_report_for(trace)
    assert report.schema_version == "2.0.0"
    for finding in report.confirmed_findings:
        for ev in finding.evidence:
            assert ev.run_id == str(trace.run_id)


def _build_report_for(trace):
    from agent_forensics.report.engine import build_report
    from agent_forensics.storage.store import SqlAlchemyStore

    store = SqlAlchemyStore("sqlite://")
    store.save_trace(trace)
    return build_report(trace.run_id, store, baseline=[])
