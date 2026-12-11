"""Tests for the trace step finder."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from uuid import uuid4

from agent_forensics.events import ErrorRecord, NodeExecution, ToolCall, WorkflowTrace
from agent_forensics.trace_search import find_step, render_text

T = datetime(2024, 1, 1, tzinfo=timezone.utc)


def _node(name, off, input=None, output=None):
    return NodeExecution(
        name=name, run_id=uuid4(),
        start_time=T + timedelta(seconds=off),
        end_time=T + timedelta(seconds=off),
        input=input, output=output,
    )


def _tool(name, off, status="success", raw=None, input=None, errors=None):
    return ToolCall(
        tool_name=name, tool_call_id=uuid4().hex, run_id=uuid4(),
        start_time=T + timedelta(seconds=off),
        end_time=T + timedelta(seconds=off + 1),
        status=status, raw_tool_output=raw, input=input, errors=errors or [],
    )


def _trace(title, tools=(), nodes=None):
    return WorkflowTrace(
        run_id=uuid4(), start_time=T, end_time=T,
        nodes=nodes if nodes is not None else [_node("agent", 1), _node("finalize", 9)],
        tool_calls=list(tools),
    )


def test_present_tool_with_neighbors():
    tr = _trace("t", tools=[_tool("issue_refund", 5, raw={"refund_id": "RF-1"})])
    r = find_step(tr, "issue_refund")
    assert r.present
    assert len(r.matches) == 1
    m = r.matches[0]
    assert m.kind == "tool" and m.status == "success"
    assert "RF-1" in m.raw_output
    # neighbors present
    assert r.before[m.index] and r.after[m.index]


def test_present_node():
    tr = _trace("t", nodes=[_node("retrieve", 1), _node("finalize", 5)])
    r = find_step(tr, "retrieve")
    assert r.present and r.matches[0].kind == "node"


def test_case_insensitive_substring_fallback():
    tr = _trace("t", tools=[_tool("issue_refund", 5)])
    r = find_step(tr, "refund")
    assert r.present and r.matches[0].name == "issue_refund"


def test_absent_returns_suggestions():
    tr = _trace("t", tools=[_tool("issue_refund", 5), _tool("lookup_customer", 3)])
    r = find_step(tr, "issue_reund")  # typo
    assert not r.present
    assert r.suggestions
    assert any("issue_refund" in s for s in r.suggestions)
    assert "ABSENT" in render_text(r)


def test_multiple_matches():
    tr = _trace(
        "t",
        tools=[_tool("lookup_customer", 2), _tool("lookup_customer", 6)],
    )
    r = find_step(tr, "lookup_customer")
    assert r.present
    assert len(r.matches) == 2


def test_truncates_long_output():
    big = "x" * 2000
    tr = _trace("t", tools=[_tool("big_tool", 1, raw=big)])
    r = find_step(tr, "big_tool")
    assert len(r.matches[0].raw_output) <= 500


def test_error_recorded():
    err = ErrorRecord(
        error_type="TimeoutError", error_message="timed out",
        event_type="on_tool_error", component_kind="tool",
        run_id=uuid4(), error_time=T,
    )
    tr = _trace("t", tools=[_tool("api_tool", 1, status="failed", errors=[err])])
    r = find_step(tr, "api_tool")
    assert r.matches[0].status == "failed"
    assert "TimeoutError" in r.matches[0].error


def test_none_trace_absent():
    r = find_step(None, "x")
    assert not r.present
