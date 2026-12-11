"""Unsupported-claim detector: claim_after_failed_tool, claim_without_tool_call,
and the optional claim_map."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from uuid import uuid4

from agent_forensics.analysis.claims import detect_unsupported_claims
from agent_forensics.analysis.claims_config import ClaimsConfig
from agent_forensics.events import ErrorRecord, LLMCall, ToolCall, WorkflowTrace

START = datetime(2024, 1, 1, tzinfo=timezone.utc)


def _llm(content="", tool_calls=None, run_id=None, offset=0):
    msg = {
        "content": content,
        "tool_calls": tool_calls or [],
        "additional_kwargs": {},
        "response_metadata": {},
        "usage_metadata": {},
    }
    t = START + timedelta(seconds=offset)
    return LLMCall(
        model_name="gpt-4o",
        provider="openai",
        run_id=run_id or uuid4(),
        start_time=t,
        end_time=t,
        prompts=[],
        responses={"generations": [[{"generation_info": {}, "message": msg}]]},
    )


def _tool(
    name="update_order",
    status="success",
    raw=None,
    run_id=None,
    offset=0,
    errors=None,
):
    t = START + timedelta(seconds=offset)
    return ToolCall(
        tool_name=name,
        tool_call_id=f"call-{uuid4()}",
        run_id=run_id or uuid4(),
        start_time=t,
        end_time=t + timedelta(milliseconds=100),
        status=status,
        raw_tool_output=raw,
        parsed_output=raw,
        errors=errors or [],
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


# ---- claim_after_failed_tool -------------------------------------------


def test_claim_after_failed_tool_positive_confirmed():
    tool = _tool(name="update_order", status="failed", raw="{'error': 'db down'}", offset=1)
    answer = _llm(content="I've updated your order.", offset=5)
    t = _trace(llm_calls=[answer], tool_calls=[tool])
    b = detect_unsupported_claims(t)
    hits = _by_rule(b, "claims.claim_after_failed_tool")
    assert len(hits) == 1
    assert hits[0].status.value == "CONFIRMED"
    # cites the tool record and a claiming-text span
    paths = {ev.field_path for ev in hits[0].evidence}
    assert any("raw_tool_output" in p for p in paths)
    assert any("message.content" in p for p in paths)


def test_claim_after_failed_tool_negative_no_claim():
    tool = _tool(name="update_order", status="failed", raw="{'error': 'x'}", offset=1)
    answer = _llm(content="Sorry, I could not update the order.", offset=5)
    t = _trace(llm_calls=[answer], tool_calls=[tool])
    b = detect_unsupported_claims(t)
    assert _by_rule(b, "claims.claim_after_failed_tool") == []


def test_claim_after_failed_tool_succeeded_downgrades_to_suspected():
    bad = _tool(name="update_order", status="failed", raw="{'error': 'x'}", offset=1)
    good = _tool(name="update_order", status="success", raw="{'ok': true}", offset=3)
    answer = _llm(content="I've updated your order.", offset=5)
    t = _trace(llm_calls=[answer], tool_calls=[bad, good])
    hits = _by_rule(detect_unsupported_claims(t), "claims.claim_after_failed_tool")
    assert len(hits) == 1
    assert hits[0].status.value == "SUSPECTED"
    assert hits[0].contradicting_evidence  # the later success is recorded


def test_claim_after_failed_tool_error_record_counts():
    err = ErrorRecord(
        error_type="TimeoutError",
        error_message="tool timed out",
        event_type="on_tool_error",
        component_kind="tool",
        run_id=uuid4(),
        error_time=START,
    )
    tool = _tool(name="send_email", status="unknown", raw=None, offset=1, errors=[err])
    answer = _llm(content="The email was sent successfully.", offset=5)
    hits = _by_rule(
        detect_unsupported_claims(_trace(llm_calls=[answer], tool_calls=[tool])),
        "claims.claim_after_failed_tool",
    )
    assert len(hits) == 1  # "sent"


# ---- claim_without_tool_call -------------------------------------------


def test_claim_without_tool_call_positive():
    answer = _llm(content="Done! I created the booking for you.")
    t = _trace(llm_calls=[answer], tool_calls=[])
    hits = _by_rule(detect_unsupported_claims(t), "claims.claim_without_tool_call")
    assert len(hits) == 1
    assert hits[0].status.value == "CONFIRMED"


def test_claim_without_tool_call_negative_no_verb():
    answer = _llm(content="Here is the information you requested.")
    t = _trace(llm_calls=[answer], tool_calls=[])
    assert _by_rule(
        detect_unsupported_claims(t), "claims.claim_without_tool_call"
    ) == []


def test_claim_without_tool_call_succeeded_suppresses():
    good = _tool(name="create_booking", status="success", raw="{'id': 1}", offset=1)
    answer = _llm(content="Done! I created the booking.", offset=5)
    t = _trace(llm_calls=[answer], tool_calls=[good])
    assert _by_rule(
        detect_unsupported_claims(t), "claims.claim_without_tool_call"
    ) == []


# ---- claim_map ----------------------------------------------------------


def test_claim_map_missing_required_tool_suspected():
    cfg = ClaimsConfig(claim_map={"refund issued": "issue_refund"})
    answer = _llm(content="The refund issued to your card.")
    t = _trace(llm_calls=[answer], tool_calls=[])
    hits = _by_rule(
        detect_unsupported_claims(t, config=cfg), "claims.claim_without_tool_call"
    )
    assert len(hits) == 1
    assert hits[0].status.value == "SUSPECTED"


def test_claim_map_phrase_absent_no_finding():
    cfg = ClaimsConfig(claim_map={"refund issued": "issue_refund"})
    answer = _llm(content="Your order ships tomorrow.")
    t = _trace(llm_calls=[answer], tool_calls=[])
    assert _by_rule(
        detect_unsupported_claims(t, config=cfg), "claims.claim_without_tool_call"
    ) == []


def test_claim_map_successful_call_satisfies():
    cfg = ClaimsConfig(claim_map={"refund issued": "issue_refund"})
    good = _tool(name="issue_refund", status="success", raw="{'ok': 1}", offset=1)
    answer = _llm(content="The refund issued to your card.", offset=5)
    t = _trace(llm_calls=[answer], tool_calls=[good])
    assert _by_rule(
        detect_unsupported_claims(t, config=cfg), "claims.claim_without_tool_call"
    ) == []


# ---- determinism / robustness ------------------------------------------


def test_none_trace_returns_empty_bundle():
    b = detect_unsupported_claims(None)
    assert b.findings == []


def test_ruled_out_present_when_clean():
    answer = _llm(content="Here are your details.")
    good = _tool(name="get_order", status="success", raw="{'id': 1}", offset=1)
    b = detect_unsupported_claims(_trace(llm_calls=[answer], tool_calls=[good]))
    assert b.findings == []
    assert {r.rule_id for r in b.ruled_out} == {
        "claims.claim_after_failed_tool",
        "claims.claim_without_tool_call",
    }


def test_deterministic_repeat():
    tool = _tool(name="update_order", status="failed", raw="{}", offset=1)
    answer = _llm(content="I updated it.", offset=5)
    t = _trace(llm_calls=[answer], tool_calls=[tool])
    a = detect_unsupported_claims(t).model_dump()
    b = detect_unsupported_claims(t).model_dump()
    assert a == b
