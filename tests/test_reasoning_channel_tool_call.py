"""Tests for R20 ``reasoning_channel_tool_call`` and its fake-model spec.

R20 is deterministic and needs no network. The cases cover:

* the real shape (call stuck in ``reasoning_content``, empty parsed message);
* the configurable field list (``reasoning`` vs ``reasoning_content``);
* the false-positive guards: a parsed tool call present, a clean text answer,
  and a call name that is not a declared tool (UNRESOLVED, not SUSPECTED).
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from uuid import uuid4

from agent_forensics.analysis import AnomalyConfig
from agent_forensics.analysis.llm_response import detect_llm_response_anomalies
from agent_forensics.events import LLMCall, WorkflowTrace

RUN = uuid4()
T0 = datetime(2024, 1, 1, tzinfo=timezone.utc)

BOUND_TOOLS = [
    {"name": "get_order", "description": "Look up an order."},
    {"name": "get_refund_policy", "description": "Return the refund policy."},
]

CALL_STRING = 'to=functions.get_refund_policy {"policy_id": "standard"}'


def _call(
    *,
    content="",
    tool_calls=None,
    additional_kwargs=None,
    bound_tools=None,
    finish_reason="stop",
):
    msg = {
        "content": content,
        "tool_calls": tool_calls or [],
        "additional_kwargs": additional_kwargs or {},
        "response_metadata": {},
        "usage_metadata": {},
    }
    gen = {"finish_reason": finish_reason} if finish_reason else {}
    return LLMCall(
        model_name="reasoning-model",
        run_id=uuid4(),
        parent_run_id=None,
        start_time=T0,
        end_time=T0 + timedelta(milliseconds=100),
        prompts={"messages": []},
        responses={"generations": [[{"generation_info": gen, "message": msg}]]},
        token_usage={"output_tokens": 428},
        generation_info=gen,
        bound_tools=BOUND_TOOLS if bound_tools is None else bound_tools,
    )


def _trace(call):
    return WorkflowTrace(run_id=RUN, start_time=T0, llm_calls=[call])


def _by(bundle, rule_id):
    return [f for f in bundle.findings if f.rule_id == rule_id]


# ---- the real failure ------------------------------------------------------
def test_r20_call_in_reasoning_content_is_suspected():
    call = _call(additional_kwargs={"reasoning_content": CALL_STRING})
    hits = _by(detect_llm_response_anomalies(_trace(call)), "reasoning_channel_tool_call")
    assert len(hits) == 1
    f = hits[0]
    assert f.status.value == "SUSPECTED"
    # Evidence names the reasoning field and resolves to the recorded string.
    assert any(
        ev.field_path.endswith("additional_kwargs.reasoning_content")
        for ev in f.evidence
    )
    assert "get_refund_policy" in f.detail


def test_r20_reasoning_field_is_configurable():
    call = _call(additional_kwargs={"reasoning": CALL_STRING})
    # Default config includes "reasoning".
    hits = _by(detect_llm_response_anomalies(_trace(call)), "reasoning_channel_tool_call")
    assert len(hits) == 1
    # A config that omits "reasoning" does not fire on that field.
    cfg = AnomalyConfig(reasoning_call_fields=["reasoning_content"])
    hits2 = _by(
        detect_llm_response_anomalies(_trace(call), config=cfg),
        "reasoning_channel_tool_call",
    )
    assert hits2 == []


# ---- false-positive guards -------------------------------------------------
def test_r20_no_finding_when_parsed_tool_call_present():
    call = _call(
        additional_kwargs={"reasoning_content": CALL_STRING},
        tool_calls=[{"name": "get_refund_policy", "args": {}, "id": "c1"}],
    )
    assert _by(
        detect_llm_response_anomalies(_trace(call)), "reasoning_channel_tool_call"
    ) == []


def test_r20_no_finding_when_reasoning_names_other_tool_and_call_is_parsed():
    # A well-behaved reasoning model: it reasons "to=functions.get_order ..."
    # but the actual parsed call is the (different) required tool.
    call = _call(
        additional_kwargs={"reasoning_content": 'to=functions.get_order {"order_id": "O-1"}'},
        tool_calls=[{"name": "get_refund_policy", "args": {}, "id": "c1"}],
    )
    assert _by(
        detect_llm_response_anomalies(_trace(call)), "reasoning_channel_tool_call"
    ) == []


def test_r20_no_finding_when_reasoning_has_no_call_shape():
    call = _call(additional_kwargs={"reasoning_content": "The user wants the policy."})
    assert _by(
        detect_llm_response_anomalies(_trace(call)), "reasoning_channel_tool_call"
    ) == []


def test_r20_no_finding_without_reasoning_extra():
    call = _call(content="Refunds are capped at the order total.")
    assert _by(
        detect_llm_response_anomalies(_trace(call)), "reasoning_channel_tool_call"
    ) == []


def test_r20_unknown_tool_is_unresolved_not_suspected():
    call = _call(
        additional_kwargs={
            "reasoning_content": 'to=functions.delete_everything {"confirm": true}'
        }
    )
    hits = _by(detect_llm_response_anomalies(_trace(call)), "reasoning_channel_tool_call")
    assert len(hits) == 1
    assert hits[0].status.value == "UNRESOLVED"
    assert "not in bound_tools" in hits[0].detail


# ---- the fake-model spec ---------------------------------------------------
def test_fake_model_reasoning_spec_shape():
    from fixtures.fake_model import ScriptedChatModel

    model = ScriptedChatModel(
        script=[
            {
                "kind": "reasoning_channel_tool_call",
                "tool_name": "get_refund_policy",
                "reasoning_content": CALL_STRING,
                "content": "",
            }
        ],
        finish_reasons=["stop"],
    )
    msg = model.invoke([])
    assert msg.content == ""
    assert msg.tool_calls == []
    assert msg.additional_kwargs["reasoning_content"] == CALL_STRING


def test_fake_model_reasoning_spec_builds_call_string_from_arguments():
    from fixtures.fake_model import ScriptedChatModel

    model = ScriptedChatModel(
        script=[
            {
                "kind": "reasoning_channel_tool_call",
                "tool_name": "get_refund_policy",
                "arguments": {"policy_id": "standard"},
            }
        ]
    )
    msg = model.invoke([])
    assert "to=functions.get_refund_policy" in msg.additional_kwargs["reasoning_content"]
    assert '"policy_id": "standard"' in msg.additional_kwargs["reasoning_content"]
