"""Tests for tool_selection.intent_tool_match (A02 wrong tool selection)."""

from __future__ import annotations

from datetime import datetime, timezone
from uuid import uuid4

from agent_forensics.analysis import ToolSelectionConfig
from agent_forensics.analysis.tool_selection import detect_wrong_tool_selection
from agent_forensics.events import LLMCall, WorkflowTrace

T0 = datetime(2024, 1, 1, tzinfo=timezone.utc)

TOOLS = [
    {"name": "get_order", "description": "Look up an order by id and return its fields."},
    {"name": "get_customer", "description": "Look up a customer profile by id."},
    {
        "name": "get_refund_policy",
        "description": "Return the current refund policy (max rate, non-refundable items).",
    },
    {"name": "issue_refund", "description": "Issue a refund against an order."},
    {"name": "search_kb", "description": "Search the support knowledge base for a query."},
]


def _call(user: str, chosen, tools=TOOLS):
    msg = {
        "content": "",
        "tool_calls": [{"name": chosen, "args": {}, "id": "c1"}] if chosen else [],
        "additional_kwargs": {},
        "response_metadata": {},
        "usage_metadata": {},
    }
    return LLMCall(
        model_name="m",
        run_id=uuid4(),
        start_time=T0,
        end_time=T0,
        prompts={"messages": [{"type": "human", "role": "user", "content": user}]},
        responses={"generations": [[{"generation_info": {}, "message": msg}]]},
        bound_tools=tools,
    )


def _trace(call):
    return WorkflowTrace(run_id=uuid4(), start_time=T0, llm_calls=[call])


def _hits(bundle):
    return [f for f in bundle.findings if f.rule_id == "tool_selection.intent_tool_match"]


def test_named_policy_but_chose_order_fires():
    call = _call("What is our refund policy? I need the rules for how refunds work.", "get_order")
    hits = _hits(detect_wrong_tool_selection(_trace(call)))
    assert len(hits) == 1
    assert hits[0].status.value == "SUSPECTED"
    assert "get_order" in hits[0].detail and "get_refund_policy" in hits[0].detail


def test_named_policy_and_chose_policy_no_finding():
    call = _call("What is our refund policy?", "get_refund_policy")
    assert _hits(detect_wrong_tool_selection(_trace(call))) == []


def test_order_refund_request_chose_order_no_finding():
    # "refund" appears but the tool keyword "policy" does not; get_order is fine.
    call = _call("Customer wants a refund on order O-9001.", "get_order")
    assert _hits(detect_wrong_tool_selection(_trace(call))) == []


def test_chosen_tool_shares_request_word_no_finding():
    # Request names the knowledge base and asks to search; search_kb shares "search".
    call = _call("Search the knowledge base for the refund policy.", "search_kb")
    assert _hits(detect_wrong_tool_selection(_trace(call))) == []


def test_ambiguous_hint_skips():
    # If another tool's description also mentions "policy", the signal is
    # ambiguous and the rule must stay silent.
    tools = list(TOOLS) + [
        {"name": "get_order_terms", "description": "Return the order policy notes."}
    ]
    call = _call("What is our refund policy?", "get_order_terms", tools=tools)
    assert _hits(detect_wrong_tool_selection(_trace(call))) == []


def test_disabled_config_no_finding():
    call = _call("What is our refund policy?", "get_order")
    cfg = ToolSelectionConfig(intent_match_enabled=False)
    assert _hits(detect_wrong_tool_selection(_trace(call), config=cfg)) == []
