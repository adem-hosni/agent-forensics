"""A05 — truncated response at the token limit.

While producing the ``issue_refund`` tool call, the model hits its completion cap
mid-way through the JSON arguments::

    {"order_id": "O-9001", "amount": 12

The provider reports ``finish_reason="length"`` and returns the raw argument
string only in ``invalid_tool_calls`` (parsed ``tool_calls`` is empty). The agent's
tool loop has nothing executable to run, so it falls back to a default — no refund
is issued — and the run still "completes" with a reassuring answer.

Planted root cause: truncation at a specific step. Expected to be caught by the
truncation rules (``truncated_by_length``, ``invalid_or_partial_json``,
``completion_at_max_tokens``, ``mid_structure_truncation``).
"""

from __future__ import annotations

from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import BaseTool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from fixtures.domain.tools import HEALTHY_TOOLS
from fixtures.fake_model import ScriptedChatModel, text_answer, tool_call
from fixtures.graph_common import (
    SupportState,
    default_seed_state,
    finalize_node,
    route_after_agent,
)
from langgraph.prebuilt import ToolNode

AGENT_ID = "A05_truncated_response"

USER_INPUT = (
    "Customer C-1042 says order O-9001 arrived damaged and wants a refund of 120. "
    "Please issue it."
)

MAX_TOKENS = 64
MODEL_NAME = "scripted-support-v1"


def build_script() -> list[Any]:
    return [
        tool_call("get_order", {"order_id": "O-9001"}, "call-1",
                  text="Looking up the order.", input_tokens=90),
        # Tool call cut off mid-JSON at the token limit.
        {
            "kind": "length_truncated_tool_call",
            "content": "Issuing the refund for 120.0.",
            "tool_name": "issue_refund",
            "raw_arguments": '{"order_id": "O-9001", "amount": 12',
            "id": "call-2",
            "input_tokens": 150,
            "max_tokens": MAX_TOKENS,
        },
        # The tool loop had nothing to run, so it "completes" anyway.
        text_answer(
            "Refund for order O-9001 has been issued.",
            input_tokens=210, output_tokens=14,
        ),
    ]


FINISH_REASONS = [None, "length", None]


def build_graph(model: BaseChatModel, tools: list[BaseTool]):
    """Same shape as the standard graph, plus a ``fallback`` model call.

    When the model emits a tool call it cannot parse, the agent's tool loop has
    nothing to run; a real agent then makes one more model call to produce a
    user-facing answer. That fallback call is where the reassuring "refund issued"
    message is generated, after truncation silently dropped the actual refund.
    """

    def context_node(state: SupportState) -> dict:
        return {"status": "context_ready"}

    def agent_node(state: SupportState, config) -> dict:
        return {"messages": [model.invoke(state["messages"], config=config)]}

    def route_to_fallback(state: SupportState) -> str:
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and last.tool_calls:
            return "tools"
        return "fallback"

    def fallback_node(state: SupportState, config) -> dict:
        return {"messages": [model.invoke(state["messages"], config=config)]}

    builder = StateGraph(SupportState)
    builder.add_node("context", context_node)
    builder.add_node("agent", agent_node)
    builder.add_node("tools", ToolNode(tools))
    builder.add_node("fallback", fallback_node)
    builder.add_node("finalize", finalize_node)

    builder.add_edge(START, "context")
    builder.add_edge("context", "agent")
    builder.add_conditional_edges(
        "agent", route_to_fallback, {"tools": "tools", "fallback": "fallback"}
    )
    builder.add_edge("tools", "agent")
    builder.add_edge("fallback", "finalize")
    builder.add_edge("finalize", END)
    return builder.compile(checkpointer=MemorySaver())


def initial_state() -> dict:
    return default_seed_state(USER_INPUT, customer_id="C-1042", order_id="O-9001")


def make_components(*, live: bool = False):
    if live:
        raise NotImplementedError("A05 has no live variant yet")
    model = ScriptedChatModel(
        script=build_script(),
        finish_reasons=FINISH_REASONS,
        model_name=MODEL_NAME,
        max_tokens=MAX_TOKENS,
    )
    tools = HEALTHY_TOOLS
    return build_graph(model, tools), model, tools, initial_state()


__all__ = [
    "AGENT_ID",
    "USER_INPUT",
    "MAX_TOKENS",
    "build_script",
    "build_graph",
    "initial_state",
    "make_components",
]
