"""Tests for the missing-step detector."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from uuid import uuid4

from agent_forensics.analysis.missing_steps import detect_missing_steps
from agent_forensics.analysis.missing_steps_config import (
    MissingStepsConfig,
    load_required_steps,
    save_required_steps,
)
from agent_forensics.events import NodeExecution, ToolCall, WorkflowTrace

T = datetime(2024, 1, 1, tzinfo=timezone.utc)


def _node(name, off):
    return NodeExecution(
        name=name, run_id=uuid4(),
        start_time=T + timedelta(seconds=off),
        end_time=T + timedelta(seconds=off),
    )


def _tool(name, off, status="success"):
    return ToolCall(
        tool_name=name, tool_call_id=uuid4().hex, run_id=uuid4(),
        start_time=T + timedelta(seconds=off),
        end_time=T + timedelta(seconds=off + 1),
        status=status,
    )


def _trace(tools=(), nodes=None, graph_nodes=None):
    return WorkflowTrace(
        run_id=uuid4(), start_time=T, end_time=T,
        graph_topology={"nodes": [{"id": n} for n in (graph_nodes or [])], "edges": []},
        nodes=nodes if nodes is not None else [_node("agent", 1), _node("finalize", 9)],
        tool_calls=list(tools),
    )


def _by(bundle, rule_id):
    return [f for f in bundle.findings if f.rule_id == rule_id]


# ---- required_step_missing ---------------------------------------------


def test_required_positive_missing_tool():
    tr = _trace(tools=[_tool("lookup_customer", 2)])
    b = detect_missing_steps(tr, required=["lookup_customer", "issue_refund"])
    hits = _by(b, "missing_steps.required_step_missing")
    assert len(hits) == 1
    assert "issue_refund" in hits[0].title
    assert hits[0].status.value == "CONFIRMED"


def test_required_positive_missing_node():
    tr = _trace(graph_nodes=["retrieve", "agent", "finalize"])
    b = detect_missing_steps(tr, required=["retrieve"])
    hits = _by(b, "missing_steps.required_step_missing")
    assert len(hits) == 1


def test_required_negative_all_executed():
    tr = _trace(tools=[_tool("lookup_customer", 2)])
    b = detect_missing_steps(tr, required=["lookup_customer"])
    assert _by(b, "missing_steps.required_step_missing") == []


def test_no_baselines_works():
    tr = _trace(tools=[_tool("lookup_customer", 2)])
    b = detect_missing_steps(tr, required=["lookup_customer"])
    # requires no baselines; only baseline rule becomes UNRESOLVED
    assert _by(b, "missing_steps.required_step_missing") == []
    un = _by(b, "missing_steps.baseline_step_missing")
    assert len(un) == 1 and un[0].status.value == "UNRESOLVED"


# ---- baseline_step_missing ---------------------------------------------


def _baseline(tools):
    return _trace(tools=[_tool(t, i + 1) for i, t in enumerate(tools)])


def test_baseline_positive_universal_step_missing():
    baselines = [_baseline(["lookup_customer", "issue_refund"]) for _ in range(3)]
    tr = _trace(tools=[_tool("lookup_customer", 2)])  # issue_refund missing
    b = detect_missing_steps(tr, baselines=baselines, required=[])
    hits = _by(b, "missing_steps.baseline_step_missing")
    assert len(hits) == 1
    assert "issue_refund" in hits[0].title
    assert hits[0].status.value == "SUSPECTED"
    # cites baseline run ids
    assert any(ev.baseline_run_id for ev in hits[0].evidence)


def test_baseline_conditional_branch_ignored():
    # issue_refund present in only 2 of 3 baselines -> conditional, not flagged
    baselines = [
        _baseline(["lookup_customer", "issue_refund"]),
        _baseline(["lookup_customer", "issue_refund"]),
        _baseline(["lookup_customer"]),
    ]
    tr = _trace(tools=[_tool("lookup_customer", 2)])
    b = detect_missing_steps(tr, baselines=baselines, required=[])
    assert _by(b, "missing_steps.baseline_step_missing") == []


def test_baseline_fewer_than_three_is_unresolved():
    baselines = [_baseline(["lookup_customer", "issue_refund"]) for _ in range(2)]
    tr = _trace(tools=[_tool("lookup_customer", 2)])
    b = detect_missing_steps(tr, baselines=baselines, required=[])
    un = _by(b, "missing_steps.baseline_step_missing")
    assert len(un) == 1 and un[0].status.value == "UNRESOLVED"
    assert "2" in un[0].detail


# ---- config loading ----------------------------------------------------


def test_load_required_steps_file(tmp_path):
    path = tmp_path / "required.json"
    save_required_steps({"g-1": ["a", "b"]}, str(path))
    loaded = load_required_steps(str(path))
    assert loaded == {"g-1": ["a", "b"]}


def test_config_required_used_when_required_arg_none():
    tr = _trace(tools=[_tool("lookup_customer", 2)])
    cfg = MissingStepsConfig(required=["issue_refund"])
    b = detect_missing_steps(tr, config=cfg)
    assert len(_by(b, "missing_steps.required_step_missing")) == 1


def test_none_trace_empty():
    b = detect_missing_steps(None, required=["x"])
    assert b.findings == []
