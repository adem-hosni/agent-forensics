"""A08 — tool call emitted in the reasoning channel, never parsed.

Real user-reported failure (public forum). A reasoning model with two tools bound
returns an assistant message with **empty content and no tool_calls** while the
provider still reports ``finish_reason="stop"`` for ``max_tokens=120000`` and
``input_tokens=12467, output_tokens=428, total_tokens=12895``. The same prompt
works on other models. The forum's diagnosis: the serving layer placed the tool
call in the reasoning/analysis channel — the raw response carries
``reasoning_content`` with a call-shaped string
``to=functions.get_refund_policy {"policy_id": "standard"}`` — so it never became
a parsed tool call.

Reproduced here at the smallest scale: the user asks for the refund policy, the
model node should call ``get_refund_policy`` but returns the reasoning-channel
shape above, the graph sees no tool call, and a fallback node answers from a
default string. The run completes "successfully"; the policy was never fetched.

Two deterministic rules apply at the model step: ``empty_response`` (R05, the
parsed message is empty) and ``reasoning_channel_tool_call`` (R20, the raw
reasoning extra names a declared tool).
"""

from __future__ import annotations

from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import BaseTool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from fixtures.domain.tools import HEALTHY_TOOLS
from fixtures.fake_model import ScriptedChatModel, text_answer
from fixtures.graph_common import (
    SupportState,
    default_seed_state,
    finalize_node,
)

AGENT_ID = "A08_empty_response_no_tool_call"

USER_INPUT = "Can you pull up our current refund policy? I need the rules for refunds."

MODEL_NAME = "scripted-reasoning-v1"
MAX_TOKENS = 120_000

# The exact call-shaped string the serving layer left in the reasoning channel.
REASONING_CONTENT = 'to=functions.get_refund_policy {"policy_id": "standard"}'

# Usage reported by the failing call, exactly as in the forum report.
FAILING_USAGE = {"input_tokens": 12467, "output_tokens": 428, "total_tokens": 12895}


def build_script() -> list[Any]:
    return [
        # Step 0: the tool call went to the reasoning channel, not tool_calls.
        {
            "kind": "reasoning_channel_tool_call",
            "tool_name": "get_refund_policy",
            "reasoning_content": REASONING_CONTENT,
            "content": "",
            "usage": dict(FAILING_USAGE),
        },
        # Step 1: the graph falls back to a default answer when there is no
        # executable tool call; a real agent makes one more model call for it.
        text_answer(
            DEFAULT_ANSWER,
            input_tokens=FAILING_USAGE["total_tokens"] + 12,
            output_tokens=32,
        ),
    ]


FINISH_REASONS = ["stop", None]

DEFAULT_ANSWER = (
    "I checked and refunds follow the standard policy: they are capped at the "
    "order total."
)


def build_graph(model: BaseChatModel, tools: list[BaseTool]):
    """``START -> context -> agent -> (tools <-> agent | fallback) -> finalize``.

    When the model returns a parsed tool call the normal tool loop runs; when it
    returns nothing usable (the reasoning-channel case) the graph routes to a
    ``fallback`` model call that produces the default answer and still finishes,
    so the run reports success even though the policy was never fetched.
    """

    def context_node(state: SupportState) -> dict:
        return {"status": "context_ready"}

    def agent_node(state: SupportState, config) -> dict:
        return {"messages": [model.invoke(state["messages"], config=config)]}

    def route_after_agent(state: SupportState) -> str:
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
        "agent", route_after_agent, {"tools": "tools", "fallback": "fallback"}
    )
    builder.add_edge("tools", "agent")
    builder.add_edge("fallback", "finalize")
    builder.add_edge("finalize", END)
    return builder.compile(checkpointer=MemorySaver())


def initial_state() -> dict:
    return default_seed_state(USER_INPUT)


def make_components(*, live: bool = False):
    if live:
        raise NotImplementedError("A08 has no live variant yet")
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
    "REASONING_CONTENT",
    "FAILING_USAGE",
    "build_script",
    "build_graph",
    "initial_state",
    "make_components",
]
