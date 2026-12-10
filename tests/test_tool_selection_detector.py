"""Wrong-tool-selection detector (failure class 2).

Each rule has a must-fire case and a must-not-fire case. Every emitted evidence
item is finalized by the detector, so a bad reference would raise here.
"""

from __future__ import annotations

from datetime import datetime, timezone
from uuid import uuid4

from agent_forensics.analysis import ToolSelectionConfig
from agent_forensics.analysis.tool_selection import (
    _locate_record,
    detect_wrong_tool_selection,
)
from agent_forensics.events import LLMCall, WorkflowTrace

START = datetime(2024, 1, 1, tzinfo=timezone.utc)


def _schema(**props):
    return {
        "type": "object",
        "properties": props,
        "required": [k for k in props],
    }


def _call(*, tool_calls=None, bound_tools=None, run_id=None):
    msg = {
        "content": "",
        "tool_calls": tool_calls or [],
        "additional_kwargs": {},
        "response_metadata": {},
        "usage_metadata": {},
    }
    return LLMCall(
        model_name="gpt-4o",
        provider="openai",
        run_id=run_id or uuid4(),
        start_time=START,
        end_time=START,
        prompts=[],
        responses={
            "generations": [
                [{"generation_info": {"finish_reason": "tool_calls"}, "message": msg}]
            ]
        },
        bound_tools=bound_tools or [],
    )


def _trace(calls):
    return WorkflowTrace(run_id=uuid4(), start_time=START, llm_calls=calls)


def _by_rule(bundle, rule_id):
    return [f for f in bundle.findings if f.rule_id == rule_id]


WEATHER = {"name": "get_weather", "args_schema": _schema(location={"type": "string"})}
LOOKUP = {"name": "lookup", "args_schema": _schema(q={"type": "string"})}


# ---- rule 1: tool_args_violate_schema --------------------------------


def test_missing_required_argument_is_confirmed():
    call = _call(
        tool_calls=[{"name": "get_weather", "args": {}, "id": "c1"}],
        bound_tools=[WEATHER],
    )
    b = detect_wrong_tool_selection(_trace([call]))
    hits = _by_rule(b, "tool_selection.tool_args_violate_schema")
    assert len(hits) == 1
    assert hits[0].status.value == "CONFIRMED"
    assert "missing required argument" in hits[0].detail


def test_wrong_argument_type_is_confirmed():
    call = _call(
        tool_calls=[
            {"name": "get_weather", "args": {"location": 42}, "id": "c1"}
        ],
        bound_tools=[WEATHER],
    )
    b = detect_wrong_tool_selection(_trace([call]))
    hits = _by_rule(b, "tool_selection.tool_args_violate_schema")
    assert len(hits) == 1
    assert "location" in hits[0].detail


def test_valid_arguments_produce_no_schema_finding():
    call = _call(
        tool_calls=[
            {"name": "get_weather", "args": {"location": "Paris"}, "id": "c1"}
        ],
        bound_tools=[WEATHER],
    )
    b = detect_wrong_tool_selection(_trace([call]))
    assert _by_rule(b, "tool_selection.tool_args_violate_schema") == []
    assert any(
        r.rule_id == "tool_selection.tool_args_violate_schema" for r in b.ruled_out
    )


def test_unknown_key_not_flagged_by_default():
    call = _call(
        tool_calls=[
            {
                "name": "get_weather",
                "args": {"location": "Paris", "extra": 1},
                "id": "c1",
            }
        ],
        bound_tools=[WEATHER],
    )
    b = detect_wrong_tool_selection(_trace([call]))
    assert _by_rule(b, "tool_selection.tool_args_violate_schema") == []


def test_unknown_key_flagged_when_schema_forbids_it():
    schema = {
        "name": "get_weather",
        "args_schema": {
            "type": "object",
            "properties": {"location": {"type": "string"}},
            "required": ["location"],
            "additionalProperties": False,
        },
    }
    call = _call(
        tool_calls=[
            {
                "name": "get_weather",
                "args": {"location": "Paris", "extra": 1},
                "id": "c1",
            }
        ],
        bound_tools=[schema],
    )
    b = detect_wrong_tool_selection(_trace([call]))
    hits = _by_rule(b, "tool_selection.tool_args_violate_schema")
    assert len(hits) == 1
    assert "not allowed" in hits[0].detail


def test_no_bound_schema_no_finding():
    """Without a recorded schema there is nothing to violate: no false alarm."""
    call = _call(tool_calls=[{"name": "get_weather", "args": {}, "id": "c1"}])
    b = detect_wrong_tool_selection(_trace([call]))
    assert _by_rule(b, "tool_selection.tool_args_violate_schema") == []


# ---- rule 2: tool_mismatch_vs_baseline -------------------------------


def test_different_tool_than_baseline_is_suspected():
    baseline = _trace(
        [_call(tool_calls=[{"name": "lookup", "args": {"q": "x"}, "id": "b1"}],
               bound_tools=[LOOKUP, WEATHER])]
    )
    failing = _trace(
        [_call(tool_calls=[{"name": "get_weather", "args": {"location": "Paris"},
                            "id": "f1"}], bound_tools=[LOOKUP, WEATHER])]
    )
    b = detect_wrong_tool_selection(failing, baselines=[baseline])
    hits = _by_rule(b, "tool_selection.tool_mismatch_vs_baseline")
    assert len(hits) == 1
    assert hits[0].status.value == "SUSPECTED"
    assert "get_weather" in hits[0].detail
    assert "lookup" in hits[0].detail
    # the baseline choice is kept as contradicting evidence
    assert hits[0].contradicting_evidence
    assert hits[0].contradicting_evidence[0].baseline_run_id == str(baseline.run_id)


def test_same_tool_as_baseline_no_finding():
    baseline = _trace(
        [_call(tool_calls=[{"name": "lookup", "args": {"q": "x"}, "id": "b1"}])]
    )
    failing = _trace(
        [_call(tool_calls=[{"name": "lookup", "args": {"q": "y"}, "id": "f1"}])]
    )
    b = detect_wrong_tool_selection(failing, baselines=[baseline])
    assert _by_rule(b, "tool_selection.tool_mismatch_vs_baseline") == []


def test_no_baseline_no_mismatch():
    failing = _trace(
        [_call(tool_calls=[{"name": "get_weather", "args": {}, "id": "f1"}])]
    )
    b = detect_wrong_tool_selection(failing, baselines=[])
    assert _by_rule(b, "tool_selection.tool_mismatch_vs_baseline") == []


def test_baselines_disagree_no_mismatch():
    b1 = _trace([_call(tool_calls=[{"name": "lookup", "args": {"q": "x"}, "id": "b1"}])])
    b2 = _trace(
        [_call(tool_calls=[{"name": "get_weather", "args": {"location": "P"},
                            "id": "b2"}])]
    )
    failing = _trace(
        [_call(tool_calls=[{"name": "lookup", "args": {"q": "z"}, "id": "f1"}])]
    )
    b = detect_wrong_tool_selection(failing, baselines=[b1, b2])
    # baseline picks disagree, so there is no established baseline choice
    assert _by_rule(b, "tool_selection.tool_mismatch_vs_baseline") == []


# ---- determinism -----------------------------------------------------


def test_deterministic_repeat():
    call = _call(
        tool_calls=[{"name": "get_weather", "args": {}, "id": "c1"}],
        bound_tools=[WEATHER],
    )
    t = _trace([call])
    a = detect_wrong_tool_selection(t)
    b = detect_wrong_tool_selection(t)
    assert [(f.rule_id, f.status) for f in a.findings] == [
        (f.rule_id, f.status) for f in b.findings
    ]


# ---- edge/coverage branches -------------------------------------------


def test_locate_record_missing_step_returns_none():
    assert _locate_record(_trace([_call(tool_calls=[])]), "nope") is None


def test_args_not_an_object_is_a_violation():
    call = _call(
        tool_calls=[{"name": "get_weather", "args": ["Paris"], "id": "c1"}],
        bound_tools=[WEATHER],
    )
    b = detect_wrong_tool_selection(_trace([call]))
    hits = _by_rule(b, "tool_selection.tool_args_violate_schema")
    assert len(hits) == 1
    assert "must be of type 'object'" in hits[0].detail


def test_nameless_tool_call_is_skipped():
    call = _call(
        tool_calls=[
            {"name": "", "args": {}, "id": "c0"},
            {"name": "get_weather", "args": {}, "id": "c1"},
        ],
        bound_tools=[WEATHER],
    )
    b = detect_wrong_tool_selection(_trace([call]))
    # only the named call is evaluated, and it violates (missing location)
    assert len(_by_rule(b, "tool_selection.tool_args_violate_schema")) == 1


def test_baseline_with_fewer_calls_does_not_match():
    # Failing has 2 calls; baseline only 1. The extra failing call has no
    # baseline counterpart, so no mismatch is reported for it.
    baseline = _trace(
        [_call(tool_calls=[{"name": "lookup", "args": {"q": "x"}, "id": "b1"}])]
    )
    failing = _trace(
        [
            _call(tool_calls=[{"name": "lookup", "args": {"q": "y"}, "id": "f1"}]),
            _call(tool_calls=[{"name": "get_weather", "args": {"location": "P"},
                                "id": "f2"}]),
        ]
    )
    b = detect_wrong_tool_selection(failing, baselines=[baseline])
    assert _by_rule(b, "tool_selection.tool_mismatch_vs_baseline") == []
