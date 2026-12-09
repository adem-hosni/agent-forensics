from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import pytest

from agent_forensics.cases import (
    CaseExportConfig,
    RecordedToolError,
    RecordedToolMismatch,
    RecordedToolStub,
    ToolRecord,
    canonical_args_hash,
    export_case,
    validate_case,
)
from agent_forensics.cases.assertions import (
    assertions_from_findings,
    user_assertions_from_flags,
)
from agent_forensics.cases.harness import run_decision_case
from agent_forensics.events import LLMCall, ToolCall, WorkflowTrace
from agent_forensics.report.engine import build_report
from agent_forensics.storage import SqlAlchemyStore

BASE = datetime(2024, 1, 1, tzinfo=timezone.utc)


def _node(name="agent", run_id=None):
    from agent_forensics.events import NodeExecution

    return NodeExecution(
        name=name,
        run_id=run_id or uuid4(),
        start_time=BASE,
        end_time=BASE + timedelta(milliseconds=50),
    )


def _llm(node_run_id=None, messages=None, run_id=None):
    msgs = messages or [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "hi"},
    ]
    return LLMCall(
        model_name="gpt-4o",
        provider="openai",
        llm_config={"model_name": "gpt-4o", "temperature": 0.0},
        temperature=0.0,
        max_tokens=512,
        run_id=run_id or uuid4(),
        parent_run_id=node_run_id,
        start_time=BASE,
        end_time=BASE + timedelta(milliseconds=10),
        prompts={"messages": msgs},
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


def _tool(name="get_weather", input_=None, output=None, error=False):
    tid = uuid4()
    tc = ToolCall(
        tool_name=name,
        tool_call_id=f"tc-{tid}",
        run_id=tid,
        parent_run_id=None,
        start_time=BASE,
        end_time=BASE,
        status="failed" if error else "success",
        input=input_ or {"location": "Paris"},
        raw_output=output if output is not None else {"temp": 72},
        output_type="json",
        tool_metadata={"name": name, "description": "d", "args_schema": {}},
    )
    return tc


def _trace(
    nodes=None, llm_calls=None, tool_calls=None, completed=False, had_error=False
):
    return WorkflowTrace(
        run_id=uuid4(),
        start_time=BASE,
        end_time=BASE,
        input={"messages": [{"role": "user", "content": "hi"}]},
        final_output={"messages": [{"role": "ai", "content": "ok"}]},
        completed=completed,
        failed=not completed,
        had_error=had_error,
        nodes=nodes or [],
        llm_calls=llm_calls or [],
        tool_calls=tool_calls or [],
        graph_topology={"nodes": [{"id": "agent"}], "edges": []},
    )


@pytest.fixture()
def store():
    return SqlAlchemyStore("sqlite://")


@pytest.fixture()
def failing_run(store):
    node = _node()
    llm = _llm(node.run_id)
    tr = _trace(nodes=[node], llm_calls=[llm], had_error=True)
    store.save_trace(tr)
    return tr


# ---- round-trip --------------------------------------------------


def test_export_validate_load(store, failing_run, tmp_path):
    rep = build_report(failing_run.run_id, store, baseline=[])
    cfg = CaseExportConfig(scrub_enabled=False)
    case_dir = export_case(
        failing_run.run_id,
        store,
        rep,
        config=cfg,
        mode="decision",
        out_dir=str(tmp_path),
        no_scrub_confirm=True,
    )
    assert (case_dir / "case.json").exists()
    assert (case_dir / "source_report.json").exists()
    assert any(case_dir.glob("test_*.py"))
    ok, errs = validate_case(case_dir)
    assert ok, errs


def test_byte_identical_reexport(store, failing_run, tmp_path):
    rep = build_report(failing_run.run_id, store, baseline=[])
    cfg = CaseExportConfig(scrub_enabled=False)
    d1 = export_case(
        failing_run.run_id,
        store,
        rep,
        config=cfg,
        mode="decision",
        out_dir=str(tmp_path / "a"),
        no_scrub_confirm=True,
    )
    d2 = export_case(
        failing_run.run_id,
        store,
        rep,
        config=cfg,
        mode="decision",
        out_dir=str(tmp_path / "b"),
        no_scrub_confirm=True,
    )
    assert (d1 / "case.json").read_bytes() == (d2 / "case.json").read_bytes()


# ---- scrubbing ---------------------------------------------------


def test_scrubbing_placeholder_consistent_and_no_leak(store, tmp_path):
    node = _node()
    llm = _llm(
        node.run_id,
        messages=[
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "email me at alice@example.com"},
        ],
    )
    tr = _trace(nodes=[node], llm_calls=[llm], had_error=True)
    store.save_trace(tr)
    rep = build_report(tr.run_id, store, baseline=[])
    case_dir = export_case(
        tr.run_id,
        store,
        rep,
        mode="decision",
        out_dir=str(tmp_path),
    )
    case_json = (case_dir / "case.json").read_text()
    assert "alice@example.com" not in case_json
    assert "[REDACTED_" in case_json


# ---- stub ------------------------------------------------------


def test_stub_matches_by_args_hash_and_order():
    t1 = ToolRecord(
        tool_name="get",
        args_hash=canonical_args_hash({"a": 1}),
        args={"a": 1},
        call_index=0,
        output="one",
    )
    t2 = ToolRecord(
        tool_name="get",
        args_hash=canonical_args_hash({"a": 2}),
        args={"a": 2},
        call_index=1,
        output="two",
    )
    stub = RecordedToolStub([t1, t2])
    assert stub("get", {"a": 2}) == "two"
    assert stub("get", {"a": 1}) == "one"


def test_stub_order_fallback():
    t = ToolRecord(
        tool_name="get",
        args_hash=canonical_args_hash({"x": 1}),
        args={"x": 1},
        call_index=0,
        output="v",
    )
    stub = RecordedToolStub([t])
    assert stub("get", {"x": 999}) == "v"


def test_stub_mismatch_raises():
    stub = RecordedToolStub([])
    with pytest.raises(RecordedToolMismatch):
        stub("nope", {})


def test_stub_recorded_error_replays():
    t = ToolRecord(
        tool_name="get",
        args_hash=canonical_args_hash({}),
        args={},
        call_index=0,
        output=None,
        is_error=True,
    )
    stub = RecordedToolStub([t])
    with pytest.raises(RecordedToolError):
        stub("get", {})


# ---- assertion generation --------------------------------------


def _f(rule_id, **kw):
    from agent_forensics.analysis.findings import Finding, FindingStatus

    return Finding(
        rule_id=rule_id,
        title=f"t {rule_id}",
        status=FindingStatus.CONFIRMED,
        step_ids=kw.get("step_ids", ["s1"]),
        field_paths=kw.get("field_paths", ["p"]),
        evidence=kw.get("evidence", []),
        contradicting_evidence=[],
        how_to_verify="v",
    )


def test_assertions_from_each_rule_family():
    cases = [
        ("llm_response.empty_response", "response_not_empty"),
        ("llm_response.truncated_by_length", "finish_reason_not_length"),
        ("llm_response.blocked_response", "finish_reason_not_filtered"),
        ("llm_response.invalid_or_partial_json", "tool_args_parse_as_json"),
        ("llm_response.finish_reason_mismatch", "finish_reason_consistent"),
        ("context_checks.missing_system_prompt", "prompt_has_system"),
        ("context_checks.truncation_marker", "prompt_no_truncation_marker"),
        ("context_checks.orphan_tool_result", "prompt_no_orphan_tool"),
    ]
    for rule, expect_kind in cases:
        out = assertions_from_findings([_f(rule)])
        assert out and out[0]["kind"] == expect_kind, rule


def test_user_assertions_from_flags():
    out = user_assertions_from_flags(
        expect_contains=["Paris"],
        expect_tool=["get_weather"],
        expect_no_tool_call=True,
    )
    kinds = {a["kind"] for a in out}
    assert kinds == {
        "response_contains",
        "response_calls_tool",
        "response_no_tool_call",
    }


# ---- harness ----------------------------------------------------


def test_generated_test_passes_and_fails(store, tmp_path):
    """Build a case from a run whose recorded response is itself anomalous,
    then replay it with (a) a fixed adapter that should pass and (b) a
    faulty adapter that should fail. This mirrors the fault-injection
    integration the spec asks for."""
    node = _node()
    bad_llm = LLMCall(
        model_name="gpt-4o",
        provider="openai",
        llm_config={"model_name": "gpt-4o", "temperature": 0.0},
        temperature=0.0,
        max_tokens=512,
        run_id=uuid4(),
        parent_run_id=node.run_id,
        start_time=BASE,
        end_time=BASE + timedelta(milliseconds=10),
        prompts={
            "messages": [
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "hi"},
            ]
        },
        # The recorded response is the failure: empty + truncated.
        responses={
            "generations": [
                [
                    {
                        "message": {"content": ""},
                        "generation_info": {"finish_reason": "length"},
                    }
                ]
            ]
        },
        token_usage={"input_tokens": 10, "output_tokens": 0, "total_tokens": 10},
        generation_info={"finish_reason": "length"},
    )
    tr = _trace(nodes=[node], llm_calls=[bad_llm], had_error=True)
    store.save_trace(tr)

    rep = build_report(tr.run_id, store, baseline=[])

    # Sanity: the fixture must produce CONFIRMED findings for assertion
    # generation to run. If this fails, the fixture itself is broken.
    hard = list(rep.confirmed_findings) + [
        f for h in rep.suspected_hypotheses for f in h.linked_findings
    ]
    assert hard, (
        "fixture must produce CONFIRMED or SUSPECTED findings; "
        f"unresolved={[f.rule_id for f in rep.unresolved_findings]}"
    )

    case_dir = export_case(
        tr.run_id,
        store,
        rep,
        config=CaseExportConfig(scrub_enabled=False),
        mode="decision",
        out_dir=str(tmp_path),
        no_scrub_confirm=True,
    )

    case = json.loads((case_dir / "case.json").read_text())
    assert len(case["assertions"]) >= 2, (
        f"expected >=2 generated assertions, got {case['assertions']}"
    )
    
    def good_adapter(messages, tools, params):
        return {"content": "ok", "tool_calls": [], "finish_reason": "stop"}

    def bad_adapter(messages, tools, params):
        return {"content": "", "tool_calls": [], "finish_reason": "length"}

    good = run_decision_case(case_dir, good_adapter)
    assert good.passed, good.failures

    bad = run_decision_case(case_dir, bad_adapter)
    assert not bad.passed
    joined = "\n".join(bad.failures).lower()
    assert (
        "visible text" in joined
        or "no tool_calls" in joined
        or "empty" in joined
        or "length" in joined
        or "truncat" in joined
    ), bad.failures


# ---- determinism -------------------------------------------------


def test_case_id_excludes_timestamps(store, failing_run, tmp_path):
    rep = build_report(failing_run.run_id, store, baseline=[])
    d1 = export_case(
        failing_run.run_id,
        store,
        rep,
        config=CaseExportConfig(scrub_enabled=False),
        mode="decision",
        out_dir=str(tmp_path / "a"),
        no_scrub_confirm=True,
    )
    d2 = export_case(
        failing_run.run_id,
        store,
        rep,
        config=CaseExportConfig(scrub_enabled=False),
        mode="decision",
        out_dir=str(tmp_path / "b"),
        no_scrub_confirm=True,
    )
    assert d1.name == d2.name
