"""Tests for context_checks.state_prompt_divergence (A03 stale context)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from uuid import uuid4

from agent_forensics.analysis import ContextChecksConfig
from agent_forensics.analysis.context_checks import detect_context_issues
from agent_forensics.events import LLMCall, StateSnapshot, WorkflowTrace

RUN = uuid4()
T0 = datetime(2024, 1, 1, tzinfo=timezone.utc)


def _call(system: str, *, run_id=None, order=0):
    msg = {"type": "system", "role": "system", "content": system}
    return LLMCall(
        model_name="m",
        run_id=run_id or uuid4(),
        start_time=T0 + timedelta(seconds=order),
        end_time=T0 + timedelta(seconds=order, milliseconds=100),
        prompts={"messages": [msg]},
        responses={
            "generations": [
                [{"generation_info": {}, "message": {"content": "ok", "tool_calls": []}}]
            ]
        },
    )


def _trace(calls, state_values, final_state=None):
    # state_history is newest-first.
    history = [
        StateSnapshot(values=v, step=i, created_at=T0)
        for i, v in enumerate(state_values)
    ]
    return WorkflowTrace(
        run_id=RUN,
        start_time=T0,
        llm_calls=calls,
        state_history=history,
        final_state=final_state if final_state is not None else (state_values[0] if state_values else None),
    )


def _hits(bundle, key="max_refund_rate"):
    return [
        f
        for f in bundle.findings
        if f.rule_id == f"context_checks.state_prompt_divergence.{key}"
    ]


def test_stale_value_in_prompt_vs_state_fires():
    call = _call("Current refund policy: max_refund_rate: 1.0 | flash drives: refundable")
    trace = _trace(
        [call],
        state_values=[
            {"refund_policy": {"max_refund_rate": 0.5, "flash_drives": "NON-refundable"}},
            {"refund_policy": {"max_refund_rate": 1.0, "flash_drives": "refundable"}},
        ],
    )
    hits = _hits(detect_context_issues(trace))
    assert len(hits) == 1
    f = hits[0]
    assert f.status.value == "SUSPECTED"  # in the decision prompt
    assert "1.0" in f.detail and "0.5" in f.detail
    assert any("refund_policy.max_refund_rate" in (ev.locator or "") for ev in f.evidence)


def test_matching_value_no_finding():
    call = _call("Current refund policy: max_refund_rate: 0.5 | flash drives: NON-refundable")
    trace = _trace(
        [call],
        state_values=[{"refund_policy": {"max_refund_rate": 0.5, "flash_drives": "NON-refundable"}}],
    )
    assert _hits(detect_context_issues(trace)) == []


def test_no_state_recorded_no_finding():
    call = _call("Current refund policy: max_refund_rate: 1.0")
    trace = _trace([call], state_values=[])
    trace.final_state = None
    assert _hits(detect_context_issues(trace)) == []


def test_disabled_config_no_finding():
    call = _call("Current refund policy: max_refund_rate: 1.0")
    trace = _trace([call], state_values=[{"refund_policy": {"max_refund_rate": 0.5}}])
    cfg = ContextChecksConfig(state_divergence_enabled=False)
    assert _hits(detect_context_issues(trace, config=cfg)) == []
