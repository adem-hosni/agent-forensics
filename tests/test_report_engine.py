from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest

from agent_forensics.analysis.findings import (
    Evidence,
    Finding,
    FindingBundle,
    FindingStatus,
)
from agent_forensics.events import LLMCall, NodeExecution, ToolCall, WorkflowTrace
from agent_forensics.report import (
    ReportConfig,
    build_report,
    render_json,
    render_markdown,
    validate_json,
)
from agent_forensics.storage import SqlAlchemyStore

BASE = datetime(2024, 1, 1, tzinfo=timezone.utc)


def _node(name="agent", run_id=None):
    return NodeExecution(
        name=name,
        run_id=run_id or uuid4(),
        parent_run_id=None,
        start_time=BASE,
        end_time=BASE + timedelta(milliseconds=50),
    )


def _llm(
    node_run_id=None,
    messages=None,
    run_id=None,
    started_at=None,
    model_name="gpt-4o",
):
    return LLMCall(
        model_name=model_name,
        provider="openai",
        llm_config={},
        run_id=run_id or uuid4(),
        parent_run_id=node_run_id,
        start_time=started_at or BASE,
        end_time=(started_at or BASE) + timedelta(milliseconds=10),
        prompts={
            "messages": messages
            or [
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "hi"},
            ]
        },
        responses={
            "generations": [
                [
                    {
                        "message": {"content": "ok"},
                        "generation_info": {"finish_reason": "stop"},
                    }
                ]
            ]
        },
        token_usage={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
        generation_info={"finish_reason": "stop"},
    )


def _trace(
    *,
    nodes=None,
    llm_calls=None,
    tool_calls=None,
    errors=None,
    completed=True,
    had_error=False,
):
    return WorkflowTrace(
        run_id=uuid4(),
        start_time=BASE,
        end_time=BASE,
        completed=completed,
        failed=not completed,
        had_error=had_error,
        nodes=nodes or [],
        llm_calls=llm_calls or [],
        tool_calls=tool_calls or [],
        errors=errors or [],
        graph_topology={"nodes": [{"id": "agent"}], "edges": []},
    )


def _clean_bundle() -> FindingBundle:
    """A bundle representing 'detector ran, found nothing, produced summary'."""
    return FindingBundle(
        findings=[],
        ruled_out=[
            Finding(
                rule_id="mock.ruled_out",
                title="mock-clean",
                status=FindingStatus.RULED_OUT,
                step_ids=[],
                field_paths=[],
                evidence=[],
                contradicting_evidence=[],
                how_to_verify="none",
                detail="mock-clean",
            )
        ],
    )


@pytest.fixture()
def store():
    return SqlAlchemyStore("sqlite://")


def _save_two_runs(store):
    node = _node()
    bl = _trace(nodes=[node], llm_calls=[_llm(node.run_id)])
    store.save_trace(bl)
    node2 = _node()
    fail = _trace(
        nodes=[node2],
        llm_calls=[_llm(node2.run_id)],
        completed=False,
        had_error=True,
    )
    store.save_trace(fail)
    return bl, fail


# ---- basic path ---------------------------------------------------


def test_report_clean_runs_emit_elimination(store, monkeypatch):
    """With every detector returning 'ran clean', the elimination hypothesis
    must be emitted and the coverage matrix must be 100%."""
    from agent_forensics.report import engine

    for name in (
        "llm_response",
        "config_diff",
        "tool_drift",
        "prompt_diff",
        "context_checks",
        "tool_selection",
        "behavioral",
        "claims",
        "missing_steps",
    ):
        monkeypatch.setitem(engine.DETECTORS, name, lambda *a, **k: _clean_bundle())

    _save_two_runs(store)
    fail = store.list_runs(only_successful=False)[-1]
    report = build_report(fail.run_id, store, baseline=[])

    assert report.hypotheses == []
    assert report.elimination.emitted is True
    assert report.coverage.coverage_percent == 100.0
    assert report.coverage.clean_count == 9
    assert report.coverage.total_count == 9
    assert report.coverage.detectors_not_run == []


def test_report_missing_baseline_no_crash(store):
    _save_two_runs(store)
    fail = store.list_runs(only_successful=False)[-1]
    report = build_report(fail.run_id, store)  # auto baselines
    assert report.run_id == str(fail.run_id)


def test_report_markdown_byte_identical(store):
    _save_two_runs(store)
    fail = store.list_runs(only_successful=False)[-1]
    r1 = build_report(fail.run_id, store, baseline=[])
    r2 = build_report(fail.run_id, store, baseline=[])
    assert r1.content_hash == r2.content_hash


def test_report_json_roundtrip(store):
    _save_two_runs(store)
    fail = store.list_runs(only_successful=False)[-1]
    report = build_report(fail.run_id, store, baseline=[])
    text = render_json(report)
    back = validate_json(text)
    assert back.content_hash == report.content_hash


def test_report_anchor_override(store):
    _save_two_runs(store)
    fail = store.list_runs(only_successful=False)[-1]
    trace = store.load(fail.run_id)
    target = trace.llm_calls[-1]
    report = build_report(fail.run_id, store, anchor=str(target.run_id), baseline=[])
    assert report.anchor_step_id == str(target.run_id)


# ---- hypothesis linking ------------------------------------------


def test_linked_findings_merge(store):
    from agent_forensics.report import builders

    f1 = Finding(
        rule_id="llm_response.empty_response",
        title="t1",
        status=FindingStatus.CONFIRMED,
        step_ids=["X"],
        field_paths=["p"],
        evidence=[],
        contradicting_evidence=[],
        how_to_verify="v",
    )
    f2 = Finding(
        rule_id="context_checks.missing_system_prompt",
        title="t2",
        status=FindingStatus.CONFIRMED,
        step_ids=["X"],
        field_paths=["q"],
        evidence=[],
        contradicting_evidence=[],
        how_to_verify="v",
    )
    groups = builders.link_findings([f1, f2])
    assert len(groups) == 1


def test_unrelated_findings_separate(store):
    from agent_forensics.report import builders

    f1 = Finding(
        rule_id="llm_response.empty_response",
        title="t1",
        status=FindingStatus.CONFIRMED,
        step_ids=["A"],
        field_paths=["p"],
        evidence=[],
        contradicting_evidence=[],
        how_to_verify="v",
    )
    f2 = Finding(
        rule_id="config_diff.prompt_system",
        title="t2",
        status=FindingStatus.CONFIRMED,
        step_ids=["B"],
        field_paths=["q"],
        evidence=[],
        contradicting_evidence=[],
        how_to_verify="v",
    )
    groups = builders.link_findings([f1, f2])
    assert len(groups) == 2


# ---- coverage ----------------------------------------------------


def test_detector_of_normalizes_bare_llm_rules():
    """`llm_response` emits bare rule ids; severity lookup must still work."""
    from agent_forensics.report import builders

    f = Finding(
        rule_id="empty_response",
        title="t",
        status=FindingStatus.SUSPECTED,
        step_ids=["X"],
        field_paths=[],
        evidence=[],
        contradicting_evidence=[],
        how_to_verify="v",
    )
    assert builders.detector_of(f) == "llm_response"
    assert builders.category_of(f) == "llm_response_anomaly"


def test_coverage_counts_found_as_decisive():
    """A detector that emitted a hard finding is covered, not a 0% gap."""
    from agent_forensics.report import builders

    hard = Finding(
        rule_id="empty_response",
        title="t",
        status=FindingStatus.SUSPECTED,
        step_ids=["X"],
        field_paths=[],
        evidence=[],
        contradicting_evidence=[],
        how_to_verify="v",
    )
    unresolved = Finding(
        rule_id="tool_drift.insufficient_baseline",
        title="t",
        status=FindingStatus.UNRESOLVED,
        step_ids=["X"],
        field_paths=[],
        evidence=[],
        contradicting_evidence=[],
        how_to_verify="v",
    )
    coverage = builders.build_coverage(
        {
            "llm_response": FindingBundle(findings=[hard], ruled_out=[]),
            "tool_drift": FindingBundle(findings=[unresolved], ruled_out=[]),
        }
    )
    assert coverage.found_count == 1
    assert coverage.clean_count == 0
    assert coverage.coverage_percent == 50.0
    assert coverage.clean_percent == 0.0


def test_hypothesis_lead_is_most_severe_finding(store, monkeypatch):
    """The group's title/category come from its most decisive finding, not
    from hash order."""
    from agent_forensics.report import engine

    for name in ("config_diff", "tool_drift", "prompt_diff", "context_checks"):
        monkeypatch.setitem(engine.DETECTORS, name, lambda *a, **k: _clean_bundle())

    def bundle(*a, **k):
        text_diff = Finding(
            rule_id="prompt_diff.segment_changed",
            title="Segment changed in failing prompt",
            status=FindingStatus.CONFIRMED,
            step_ids=["S1"],
            field_paths=[],
            evidence=[],
            contradicting_evidence=[],
            how_to_verify="v",
        )
        empty = Finding(
            rule_id="empty_response",
            title="LLM response has no visible text and no tool calls",
            status=FindingStatus.SUSPECTED,
            step_ids=["S1"],
            field_paths=[],
            evidence=[],
            contradicting_evidence=[],
            how_to_verify="v",
        )
        return FindingBundle(findings=[text_diff, empty], ruled_out=[])

    monkeypatch.setitem(engine.DETECTORS, "llm_response", bundle)
    monkeypatch.setitem(engine.DETECTORS, "prompt_diff", lambda *a, **k: FindingBundle(findings=[], ruled_out=[]))

    _save_two_runs(store)
    fail = store.list_runs(only_successful=False)[-1]
    report = build_report(fail.run_id, store, baseline=[])

    assert report.hypotheses
    top = report.hypotheses[0]
    assert top.category == "llm_response_anomaly"
    assert top.rank_tuple.severity_class == 1


def test_confirmed_finding_not_consumed_is_confirmed_hypothesis(store, monkeypatch):
    """A confirmed input-side fault that was not consumed downstream must be
    reported as a CONFIRMED hypothesis, not hidden as UNRESOLVED."""
    from agent_forensics.report import engine

    for name in ("config_diff", "tool_drift", "prompt_diff", "context_checks"):
        monkeypatch.setitem(engine.DETECTORS, name, lambda *a, **k: _clean_bundle())

    def bundle(*a, **k):
        return FindingBundle(
            findings=[
                Finding(
                    rule_id="llm_response.empty_response",
                    title="LLM response is empty",
                    status=FindingStatus.CONFIRMED,
                    step_ids=["S1"],
                    field_paths=[],
                    evidence=[
                        Evidence(step_id="S1", field_path="responses.content", excerpt="")
                    ],
                    contradicting_evidence=[],
                    how_to_verify="v",
                )
            ],
            ruled_out=[],
        )

    monkeypatch.setitem(engine.DETECTORS, "llm_response", bundle)

    _save_two_runs(store)
    fail = store.list_runs(only_successful=False)[-1]
    report = build_report(fail.run_id, store, baseline=[])

    assert len(report.confirmed_hypotheses) == 1
    assert report.confirmed_hypotheses[0].status == FindingStatus.CONFIRMED
    assert report.suspected_hypotheses == []


def test_suspected_never_reported_confirmed(store, monkeypatch):
    """A finding already downgraded to SUSPECTED (consumed downstream) must
    never surface as a CONFIRMED hypothesis."""
    from agent_forensics.report import engine

    for name in ("config_diff", "tool_drift", "prompt_diff", "context_checks"):
        monkeypatch.setitem(engine.DETECTORS, name, lambda *a, **k: _clean_bundle())

    def bundle(*a, **k):
        return FindingBundle(
            findings=[
                Finding(
                    rule_id="llm_response.empty_response",
                    title="LLM response is empty",
                    status=FindingStatus.SUSPECTED,
                    step_ids=["S1"],
                    field_paths=[],
                    evidence=[],
                    contradicting_evidence=[],
                    how_to_verify="v",
                )
            ],
            ruled_out=[],
        )

    monkeypatch.setitem(engine.DETECTORS, "llm_response", bundle)

    _save_two_runs(store)
    fail = store.list_runs(only_successful=False)[-1]
    report = build_report(fail.run_id, store, baseline=[])

    assert report.confirmed_hypotheses == []
    assert all(h.status == FindingStatus.SUSPECTED for h in report.hypotheses)


def test_missing_detector_reported_as_not_run(monkeypatch):
    from agent_forensics.report import engine

    def blow(*a, **k):
        raise RuntimeError("boom")

    monkeypatch.setitem(engine.DETECTORS, "config_diff", blow)

    store = SqlAlchemyStore("sqlite://")
    _save_two_runs(store)
    fail = store.list_runs(only_successful=False)[-1]
    report = build_report(fail.run_id, store, baseline=[])
    rows = {r.detector: r for r in report.coverage.rows}
    assert rows["config_diff"].status == "not_run"
    assert "config_diff" in report.coverage.detectors_not_run


def test_elimination_insufficient_coverage(store, monkeypatch):
    """When too many detectors fail to run, the elimination hypothesis is
    suppressed with 'insufficient coverage', not a false positive."""
    from agent_forensics.report import engine

    for name in ("llm_response", "prompt_diff", "context_checks"):
        monkeypatch.setitem(engine.DETECTORS, name, lambda *a, **k: _clean_bundle())

    def blow(*a, **k):
        raise RuntimeError("boom")

    monkeypatch.setitem(engine.DETECTORS, "config_diff", blow)
    monkeypatch.setitem(engine.DETECTORS, "tool_drift", blow)

    _save_two_runs(store)
    fail = store.list_runs(only_successful=False)[-1]
    report = build_report(fail.run_id, store, baseline=[])

    assert report.elimination.emitted is False
    assert "insufficient coverage" in report.elimination.message.lower()
    assert report.coverage.clean_count == 6
    assert report.coverage.total_count == 9
    assert set(report.coverage.detectors_not_run) == {
        "config_diff",
        "tool_drift",
    }


# ---- redaction ---------------------------------------------------


def test_report_redacts_secret_excerpts(store):
    _save_two_runs(store)
    fail = store.list_runs(only_successful=False)[-1]
    report = build_report(fail.run_id, store, baseline=[])
    md = render_markdown(report)
    assert "api_key=" not in md


# ---- determinism -------------------------------------------------


def test_content_hash_stable(store):
    _save_two_runs(store)
    fail = store.list_runs(only_successful=False)[-1]
    a = build_report(fail.run_id, store, baseline=[]).content_hash
    b = build_report(fail.run_id, store, baseline=[]).content_hash
    assert a == b


# ---- schema -----------------------------------------------------


def test_json_schema_file_parses():
    with open("agent_forensics/report/report_schema.json", "r", encoding="utf-8") as fh:
        schema = json.load(fh)
    assert schema["title"] == "AgentForensicsReport"
    assert "run_id" in schema["required"]


# ---- suppression / disable ---------------------------------------


def test_disabled_detector_is_not_run_and_marked(store, monkeypatch):
    from agent_forensics.report import engine

    called = set()

    def make(name):
        def fn(*a, **k):
            called.add(name)
            return _clean_bundle()

        return fn

    for name in engine.DETECTORS:
        monkeypatch.setitem(engine.DETECTORS, name, make(name))

    _save_two_runs(store)
    fail = store.list_runs(only_successful=False)[-1]
    cfg = ReportConfig(disabled_detectors=["behavioral"])
    report = build_report(fail.run_id, store, baseline=[], config=cfg)

    assert "behavioral" not in called
    row = next(r for r in report.coverage.rows if r.detector == "behavioral")
    assert row.status == "not_run"
    assert "behavioral" in report.coverage.detectors_not_run


def test_suppressed_rule_dropped_from_report(store, monkeypatch):
    from agent_forensics.report import engine
    from agent_forensics.analysis.findings import Finding, FindingStatus

    def with_finding(*a, **k):
        return FindingBundle(
            findings=[
                Finding(
                    rule_id="llm_response.empty_response",
                    title="t",
                    status=FindingStatus.CONFIRMED,
                    step_ids=["x"],
                    field_paths=[],
                    evidence=[],
                    contradicting_evidence=[],
                    how_to_verify="v",
                )
            ],
            ruled_out=[],
        )

    for name in engine.DETECTORS:
        monkeypatch.setitem(engine.DETECTORS, name, with_finding)

    _save_two_runs(store)
    fail = store.list_runs(only_successful=False)[-1]
    cfg = ReportConfig(
        suppressed_rules=["llm_response.empty_response"],
        suppressed_fingerprints=[],
    )
    report = build_report(fail.run_id, store, baseline=[], config=cfg)
    assert report.confirmed_findings == []

def _record_a08_report():
    from fixtures.harness import run_agent

    store = SqlAlchemyStore("sqlite://")
    result = run_agent("A08_empty_response_no_tool_call")
    store.save_trace(result.trace)
    return build_report(result.trace.run_id, store, baseline=[])


def test_r20_surfaces_as_llm_response_anomaly_in_report():
    """End-to-end: the A08 run yields one llm_response_anomaly hypothesis that
    links R05 (empty_response) and R20 (reasoning_channel_tool_call)."""
    report = _record_a08_report()
    llm = [h for h in report.hypotheses if h.category == "llm_response_anomaly"]
    assert len(llm) == 1
    rules = {f.rule_id for f in llm[0].linked_findings}
    assert "empty_response" in rules
    assert "reasoning_channel_tool_call" in rules
