"""Phase 1 — canonical trace format, validation and the recorder exporter."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent_forensics.canonical.recorder_export import export_recorder_trace
from agent_forensics.canonical.schema import (
    TRACE_SCHEMA_VERSION,
    Trace,
    validate_trace,
)

RECORDINGS = Path(__file__).resolve().parents[2] / "fixtures" / "recordings"
RECORDED = sorted(p.name for p in RECORDINGS.iterdir() if (p / "run.json").exists())


def _load(name: str) -> dict:
    return json.loads((RECORDINGS / name / "run.json").read_text(encoding="utf-8"))


def _round_trip(name: str) -> Trace:
    trace = export_recorder_trace(_load(name))
    text = trace.canonical_json()
    data = json.loads(text)
    assert validate_trace(data) == []
    again = Trace.model_validate(data)
    # Canonical JSON is byte-identical on a second pass: deterministic output.
    assert again.canonical_json() == text
    return again


@pytest.mark.parametrize("name", RECORDED)
def test_round_trip_validate_every_recording(name):
    trace = _round_trip(name)
    assert trace.trace_schema_version == TRACE_SCHEMA_VERSION
    assert trace.source == "recorder"
    assert trace.framework == "langgraph"
    assert trace.steps, "a recording must export at least one step"


def test_export_is_deterministic():
    a = export_recorder_trace(_load("A08_empty_response_no_tool_call")).canonical_json()
    b = export_recorder_trace(_load("A08_empty_response_no_tool_call")).canonical_json()
    assert a == b


def test_a08_export_preserves_raw_response_and_finish_reason():
    trace = _round_trip("A08_empty_response_no_tool_call")
    first = trace.steps[0]
    assert first.type == "llm_call"
    assert first.capture_level == "raw"
    assert first.llm_call.finish_reason_raw == "stop"
    assert first.llm_call.raw_response is not None
    assert first.llm_call.raw_response["additional_kwargs"]["reasoning_content"].startswith(
        "to=functions.get_refund_policy"
    )
    assert first.llm_call.parsed_output.text == ""
    assert first.llm_call.parsed_output.tool_calls == []
    assert first.llm_call.usage.output_tokens == 428


def test_a05_export_keeps_unparsable_tool_arguments():
    trace = _round_trip("A05_truncated_response")
    truncated = next(
        s
        for s in trace.steps
        if s.llm_call and s.llm_call.finish_reason_raw == "length"
    )
    (call,) = truncated.llm_call.parsed_output.tool_calls
    assert call.name == "issue_refund"
    assert call.parse_error is not None
    assert call.raw_arguments.startswith('{"order_id": "O-9001", "amount": 12')


def test_state_steps_hash_state_in_langgraph_order():
    trace = _round_trip("A09_repeated_tool_call_loop")
    states = [s for s in trace.steps if s.type == "state_transition"]
    assert len(states) > 1
    # state-0 in the recorder history is the newest checkpoint; the canonical
    # order starts at the oldest one, so the first transition has no before hash.
    assert states[0].state_transition.state_before_hash is None
    for prev, cur in zip(states, states[1:]):
        assert prev.state_transition.state_after_hash == cur.state_transition.state_before_hash
        assert cur.state_transition.changed_keys, "every later transition changed a key"


def test_validate_reports_precise_paths():
    data = {
        "trace_schema_version": "9",
        "run_id": "r1",
        "steps": [
            {"step_id": "s1", "index": 5, "type": "llm_call", "capture_level": "bogus"},
            {"step_id": "s1", "index": 1, "type": "tool_call", "parent_id": "nope"},
        ],
    }
    errors = validate_trace(data)
    paths = {e.path for e in errors}
    assert "trace_schema_version" in paths
    assert "steps.0.capture_level" in paths
    assert "steps.1.index" in paths
    assert "steps.1.step_id" in paths
    assert "steps.1.parent_id" in paths


def test_validate_rejects_non_object():
    errors = validate_trace(["not", "a", "trace"])
    assert len(errors) == 1 and errors[0].path == "<root>"


def test_exported_trace_validates_after_json_round_trip():
    trace = export_recorder_trace(_load("A01_clean_control"))
    assert validate_trace(json.loads(trace.canonical_json())) == []
