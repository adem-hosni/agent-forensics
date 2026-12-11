"""Final-answer behavioural detector (classes 1 and 5, bounded)."""

from __future__ import annotations

from datetime import datetime, timezone
from uuid import uuid4

from agent_forensics.analysis import BehavioralConfig
from agent_forensics.analysis.behavioral import (
    _answer_text,
    _indexed_path,
    detect_final_answer_issues,
)
from agent_forensics.events import LLMCall, ToolCall, WorkflowTrace

START = datetime(2024, 1, 1, tzinfo=timezone.utc)


def _llm(content="", tool_calls=None, run_id=None):
    msg = {
        "content": content,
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
            "generations": [[{"generation_info": {}, "message": msg}]],
        },
    )


def _tool(name="issue_refund", parsed=None, run_id=None):
    return ToolCall(
        tool_name=name,
        run_id=run_id or uuid4(),
        start_time=START,
        end_time=START,
        parsed_output=parsed,
    )


def _trace(llm_calls=None, tool_calls=None, *, completed=True, failed=False):
    return WorkflowTrace(
        run_id=uuid4(),
        start_time=START,
        completed=completed,
        failed=failed,
        llm_calls=llm_calls or [],
        tool_calls=tool_calls or [],
    )


def _by_rule(bundle, rule_id):
    return [f for f in bundle.findings if f.rule_id == rule_id]


# ---- rule 1: final_answer_unusable -------------------------------------


def test_placeholder_answer_is_confirmed_unusable():
    t = _trace(llm_calls=[_llm(content="[no answer]")])
    b = detect_final_answer_issues(t)
    hits = _by_rule(b, "behavioral.final_answer_unusable")
    assert len(hits) == 1
    assert hits[0].status.value == "CONFIRMED"


def test_empty_answer_is_confirmed_unusable():
    t = _trace(llm_calls=[_llm(content="   ")])
    b = detect_final_answer_issues(t)
    assert len(_by_rule(b, "behavioral.final_answer_unusable")) == 1


def test_no_terminal_answer_message_is_confirmed_unusable():
    # Every model message still wants a tool: no final answer was ever produced.
    t = _trace(
        llm_calls=[
            _llm(content="", tool_calls=[{"name": "lookup", "args": {}, "id": "c1"}])
        ]
    )
    b = detect_final_answer_issues(t)
    assert len(_by_rule(b, "behavioral.final_answer_unusable")) == 1


def test_usable_answer_no_unusable_finding():
    t = _trace(llm_calls=[_llm(content="Your refund was issued.")])
    b = detect_final_answer_issues(t)
    assert _by_rule(b, "behavioral.final_answer_unusable") == []
    assert any(
        r.rule_id == "behavioral.final_answer_unusable" for r in b.ruled_out
    )


def test_failed_run_does_not_report_unusable():
    """A failed run is a different fault; final-answer checks must not fire."""
    t = _trace(llm_calls=[_llm(content="")], completed=False, failed=True)
    b = detect_final_answer_issues(t)
    assert _by_rule(b, "behavioral.final_answer_unusable") == []


# ---- rule 2: final_answer_contradicts_tool_status ----------------------


def test_contradicting_status_is_suspected():
    tool = _tool(parsed={"status": "issued", "refund_id": "RF-1"})
    t = _trace(
        llm_calls=[_llm(content="I could not issue the refund; it was declined.")],
        tool_calls=[tool],
    )
    b = detect_final_answer_issues(t)
    hits = _by_rule(b, "behavioral.final_answer_contradicts_tool_status")
    assert len(hits) == 1
    assert hits[0].status.value == "SUSPECTED"
    assert "issued" in hits[0].detail
    # both the answer and the tool record are cited
    rules = {ev.step_id for ev in hits[0].evidence}
    assert str(tool.run_id) in rules


def test_paused_answer_contradicts_issued_status():
    """Regression: "paused" is an opposite of "issued" and must be flagged."""
    tool = _tool(parsed={"status": "issued", "order_id": "A-1"})
    t = _trace(
        llm_calls=[_llm(content="Your order A-1 is paused.")],
        tool_calls=[tool],
    )
    b = detect_final_answer_issues(t)
    hits = _by_rule(b, "behavioral.final_answer_contradicts_tool_status")
    assert len(hits) == 1
    assert "paused" in hits[0].detail


def test_consistent_answer_no_contradiction():
    tool = _tool(parsed={"status": "fulfilled"})
    t = _trace(
        llm_calls=[_llm(content="Your orders are fulfilled.")],
        tool_calls=[tool],
    )
    b = detect_final_answer_issues(t)
    assert _by_rule(b, "behavioral.final_answer_contradicts_tool_status") == []


def test_answer_stating_value_not_flagged():
    """If the answer states the value itself, an extra word must not trip it."""
    tool = _tool(parsed={"status": "issued"})
    t = _trace(
        llm_calls=[_llm(content="The refund was issued, not declined.")],
        tool_calls=[tool],
    )
    b = detect_final_answer_issues(t)
    assert _by_rule(b, "behavioral.final_answer_contradicts_tool_status") == []


def test_non_decision_fields_ignored():
    tool = _tool(parsed={"title": "Refund policy", "text": "failed attempts"})
    t = _trace(
        llm_calls=[_llm(content="The refund failed.")],
        tool_calls=[tool],
    )
    b = detect_final_answer_issues(t)
    assert _by_rule(b, "behavioral.final_answer_contradicts_tool_status") == []


def test_unknown_status_value_not_flagged():
    tool = _tool(parsed={"status": "processing"})
    t = _trace(
        llm_calls=[_llm(content="Your refund failed.")],
        tool_calls=[tool],
    )
    b = detect_final_answer_issues(t)
    assert _by_rule(b, "behavioral.final_answer_contradicts_tool_status") == []


# ---- determinism -------------------------------------------------------


def test_deterministic_repeat():
    tool = _tool(parsed={"status": "issued"})
    t = _trace(
        llm_calls=[_llm(content="The refund was declined.")],
        tool_calls=[tool],
    )
    a = detect_final_answer_issues(t)
    b = detect_final_answer_issues(t)
    assert [(f.rule_id, f.status) for f in a.findings] == [
        (f.rule_id, f.status) for f in b.findings
    ]


# ---- coverage of the healthy reference trajectory ----------------------


def test_healthy_reference_run_is_clean():
    """The reference agent's healthy answer is consistent with its tool output,
    so the detector must not fire (the faultlab clean-run control)."""
    from agent_forensics.analysis.extract import (
        get_primary_message,
        get_tool_calls,
        get_visible_text,
    )
    from agent_forensics.faultlab.runner import _run_one
    from agent_forensics.storage import SqlAlchemyStore

    store = SqlAlchemyStore("sqlite://")
    rid, _ctx, err = _run_one(store=store, seed=1)
    assert err is None
    trace = store.load(rid)

    bundle = detect_final_answer_issues(trace, config=BehavioralConfig())
    assert bundle.findings == []

    # and the answer really is the terminal, non-tool message
    last = trace.llm_calls[-1]
    assert not get_tool_calls(get_primary_message(last))
    assert get_visible_text(get_primary_message(last)).strip()


# ---- edge/coverage branches -------------------------------------------


def test_none_trace_returns_empty_bundle():
    b = detect_final_answer_issues(None)
    assert b.findings == [] and b.ruled_out == []


def test_answer_text_none_call_is_empty():
    assert _answer_text(_trace([]), None) == ""


def test_indexed_path_falls_back_when_step_missing():
    assert _indexed_path(_trace([]), "nope", "llm_calls", "responses") == (
        "llm_calls[0].responses"
    )


def test_call_with_no_message_yields_unusable():
    # An LLMCall whose responses carry no message is not a terminal answer.
    empty = LLMCall(model_name="m", provider="p", run_id=uuid4(),
                    start_time=START, end_time=START, responses={})
    b = detect_final_answer_issues(_trace(llm_calls=[empty]))
    assert len(_by_rule(b, "behavioral.final_answer_unusable")) == 1


def test_duplicate_status_fact_reported_once():
    t1 = _tool(parsed={"status": "issued"})
    t2 = _tool(parsed={"status": "issued"})
    t = _trace(
        llm_calls=[_llm(content="The refund was declined.")],
        tool_calls=[t1, t2],
    )
    b = detect_final_answer_issues(t)
    assert len(_by_rule(b, "behavioral.final_answer_contradicts_tool_status")) == 1


def test_facts_skips_non_dict_items():
    tool = _tool(parsed=["ignore-me", {"status": "issued"}])
    t = _trace(
        llm_calls=[_llm(content="The refund was declined.")],
        tool_calls=[tool],
    )
    b = detect_final_answer_issues(t)
    assert len(_by_rule(b, "behavioral.final_answer_contradicts_tool_status")) == 1
