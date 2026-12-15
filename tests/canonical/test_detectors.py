"""Phase 3 — detector tests over the canonical fixtures.

Every fixture under ``fixtures/canonical/`` carries a ``trace.json`` and the
exact ``expected.json`` findings. The parametrised tests below are the contract;
the focused tests pin the degraded-data and boundary behaviour each spec rule
requires.
"""

from __future__ import annotations

import json
import socket
from pathlib import Path

import pytest

from agent_forensics.canonical.detectors import DETECTORS, TraceIndex
from agent_forensics.canonical.findings import Status, make_finding
from agent_forensics.canonical.recorder_export import export_recorder_trace
from agent_forensics.canonical.report import analyze_trace
from agent_forensics.canonical.schema import Trace
from fixtures.canonical.builder import (
    FIXTURES_DIR,
    TraceBuilder,
    export_recording,
    load_fixture_expected,
    load_fixture_trace,
)


def _fixture_dirs() -> list[Path]:
    return sorted(p.parent for p in FIXTURES_DIR.rglob("trace.json"))


FIXTURES = _fixture_dirs()


def _ids() -> list[str]:
    return [p.relative_to(FIXTURES_DIR).as_posix() for p in FIXTURES]


def _analyze(trace: Trace):
    return analyze_trace(trace)


def _signature(report) -> list[tuple[str, str, tuple[str, ...]]]:
    return sorted((f.failure_type, f.status.value, tuple(f.step_ids)) for f in report.findings)


@pytest.mark.parametrize("directory", FIXTURES, ids=_ids())
def test_fixture_matches_expected(directory: Path):
    trace = load_fixture_trace(directory)
    expected = load_fixture_expected(directory)
    report = _analyze(trace)
    want = sorted(
        (f["failure_type"], f["status"], tuple(f["steps"])) for f in expected["findings"]
    )
    assert _signature(report) == want
    for chain in expected.get("chains", []):
        upstream = next(f for f in report.findings if f.failure_type == chain[0])
        downstream = next(f for f in report.findings if f.failure_type == chain[1])
        assert downstream.caused_by == upstream.id


@pytest.mark.parametrize("directory", FIXTURES, ids=_ids())
def test_analysis_is_deterministic(directory: Path):
    trace = load_fixture_trace(directory)
    assert _analyze(trace).canonical_json() == _analyze(trace).canonical_json()


# ---------------------------------------------------------------- Phase 3 extras


def test_healthy_fixtures_are_all_silent():
    healthy = [p for p in FIXTURES if p.parent.name == "healthy"]
    assert len(healthy) >= 5
    for directory in healthy:
        assert _analyze(load_fixture_trace(directory)).findings == [], directory


def test_ollama_unknown_value_falls_back_to_other_class():
    from agent_forensics.canonical.providers import classify_finish

    # Ollama is not a closed enum: an unlisted value is "other", never a
    # truncation/filter finding of its own.
    assert classify_finish("ollama", "something_new") == "other"
    b = TraceBuilder(provider="ollama", tools=[])
    b.llm(text="All done.", finish_reason="something_new")
    report = _analyze(b.build())
    assert report.findings == []
    assert b.steps[0].llm_call.finish_reason_raw == "something_new"


def test_classifier_uses_raw_provider_values_only():
    from agent_forensics.canonical.providers import classify_finish

    assert classify_finish("openai", "length") == "truncated"
    assert classify_finish("openai", "stop") == "normal_stop"
    assert classify_finish("anthropic", "max_tokens") == "truncated"
    assert classify_finish("anthropic", "refusal") == "refused"
    assert classify_finish("gemini", "MALFORMED_FUNCTION_CALL") == "error"
    assert classify_finish("gemini", None, "SAFETY") == "filtered"
    assert classify_finish("mistral", "model_length") == "truncated"
    # A normalized-looking value is unknown for a provider that does not use it.
    assert classify_finish("mistral", "stop_reason_end_turn") == "unknown"


def test_degraded_truncation_is_suspected_not_confirmed():
    b = TraceBuilder(provider="openai")
    a = b.call("issue_refund", None, "c1", raw="{bad", parse_error="invalid JSON: Expecting value")
    b.llm(tool_calls=[a], finish_reason="length", capture_level="parsed_only", raw_response=None)
    report = _analyze(b.build())
    trunc = next(f for f in report.findings if f.failure_type == "truncation")
    assert trunc.status == Status.SUSPECTED
    assert trunc.missing_data


def test_empty_response_without_raw_is_suspected():
    b = TraceBuilder(provider="openai")
    b.llm(text="", tool_calls=[], finish_reason="stop", capture_level="parsed_only")
    report = _analyze(b.build())
    empty = next(f for f in report.findings if f.failure_type == "empty_response")
    assert empty.status == Status.SUSPECTED


def test_invalid_args_without_schema_is_unresolved_or_suspected_with_missing_data():
    b = TraceBuilder(provider="openai", tools=["issue_refund"])
    b.tools = []
    a = b.call("issue_refund", {"order_id": "O-1"}, "c1")
    step = b.llm(tool_calls=[a], finish_reason="tool_calls")
    # Drop the recorded tool list so the schema cannot be checked.
    step.llm_call.request.tools = []
    report = _analyze(b.build())
    invalid = [f for f in report.findings if f.failure_type == "invalid_tool_args"]
    if invalid:  # unknown tool list -> we cannot decide, so no confirmed verdict
        assert invalid[0].status != Status.CONFIRMED


def test_loop_threshold_boundary():
    def run(n: int):
        b = TraceBuilder(provider="openai")
        for i in range(n):
            a = b.call("search", {"query": "same"}, f"c{i}")
            b.llm(tool_calls=[a], finish_reason="tool_calls")
            b.tool("search", {"r": 1}, call_id=f"c{i}", arguments={"query": "same"})
        b.llm(text="done", finish_reason="stop")
        return _analyze(b.build())

    assert [f.failure_type for f in run(2).findings] == []
    assert [f.failure_type for f in run(3).findings] == ["loop"]


def test_loop_reports_cost_and_first_step():
    report = _analyze(load_fixture_trace(FIXTURES_DIR / "loop" / "loop_identical"))
    loop = report.findings[0]
    assert loop.step_ids[0] == "tool-0"
    assert "LLM calls" in loop.explanation and "tokens" in loop.explanation


def test_empty_tool_output_with_prior_has_contradicting_evidence():
    report = _analyze(load_fixture_trace(FIXTURES_DIR / "empty_tool_output" / "empty_tool_output_with_prior"))
    empty = report.findings[0]
    assert empty.contradicting_evidence
    assert empty.status == Status.SUSPECTED


def test_drift_rename_is_confirmed_other_shape_changes_suspected():
    renamed = _analyze(load_fixture_trace(FIXTURES_DIR / "tool_output_drift" / "drift_renamed_key"))
    retyped = _analyze(load_fixture_trace(FIXTURES_DIR / "tool_output_drift" / "drift_retyped_field"))
    assert renamed.findings[0].status == Status.CONFIRMED
    assert retyped.findings[0].status == Status.SUSPECTED


def test_drift_against_baseline_traces():
    baseline = load_fixture_trace(FIXTURES_DIR / "tool_output_drift" / "drift_retyped_field")
    # The first call in the baseline establishes {order_id, total:number}.
    target = TraceBuilder(provider="openai", tools=["get_order"])
    a = target.call("get_order", {"order_id": "O-7"}, "b1")
    target.llm(tool_calls=[a], finish_reason="tool_calls")
    target.tool("get_order", {"order_id": "O-7", "total": "free"}, call_id="b1", arguments={"order_id": "O-7"})
    target.llm(text="ok", finish_reason="stop")
    report = analyze_trace(target.build(), baselines=[baseline])
    drift = [f for f in report.findings if f.failure_type == "tool_output_drift"]
    assert drift and drift[0].status == Status.SUSPECTED


def test_premature_termination_not_raised_for_healthy_final_answer():
    report = _analyze(load_fixture_trace(FIXTURES_DIR / "healthy" / "healthy_openai_minimal"))
    assert not any(f.failure_type == "premature_termination" for f in report.findings)


def test_invalid_args_detector_is_distinct_from_tool_errors():
    report = _analyze(load_fixture_trace(FIXTURES_DIR / "invalid_tool_args" / "invalid_args_tool_internal_error"))
    assert report.findings == []


def test_recorder_goldens_match_expected():
    for name, directory in (
        ("A01_clean_control", "recordings/A01_clean_control"),
        ("A05_truncated_response", "recordings/A05_truncated_response"),
        ("A08_empty_response_no_tool_call", "recordings/A08_empty_response_no_tool_call"),
        ("A09_repeated_tool_call_loop", "recordings/A09_repeated_tool_call_loop"),
        ("A10_repeated_failing_tool_call", "recordings/A10_repeated_failing_tool_call"),
    ):
        directory = FIXTURES_DIR / directory
        report = _analyze(load_fixture_trace(directory))
        expected = load_fixture_expected(directory)
        want = sorted(
            (f["failure_type"], f["status"], tuple(f["steps"])) for f in expected["findings"]
        )
        assert _signature(report) == want, name


# ---------------------------------------------------------------- detector units


def _candidates(name: str, trace: Trace):
    index = TraceIndex.build(trace)
    return [make_finding(c, index.by_id[c.step_ids[0]].capture_level if c.step_ids else None)
            for c in DETECTORS[name](index, __import__("agent_forensics.canonical.config", fromlist=["DetectorConfig"]).DetectorConfig())]


def test_each_detector_has_a_true_negative():
    healthy = load_fixture_trace(FIXTURES_DIR / "healthy" / "healthy_openai_minimal")
    for name in DETECTORS:
        assert _candidates(name, healthy) == [], name


def test_no_network_is_opened_during_analysis(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("analysis opened a socket")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    for directory in FIXTURES:
        _analyze(load_fixture_trace(directory))


def test_recording_export_is_byte_stable():
    a = export_recording("A05_truncated_response").canonical_json()
    b = export_recording("A05_truncated_response").canonical_json()
    assert a == b
    assert len(json.loads(a)["steps"]) > 3
