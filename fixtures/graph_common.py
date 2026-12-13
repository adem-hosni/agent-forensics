"""Shared graph pieces for the fixture agents.

Every agent has the same small shape: a context node that seeds the state, a
model node, a ToolNode, and a finalize node. They differ only in the prompt, the
scripted responses, and (for A03) how the prompt is assembled.

Recording is attached by the harness with ``agent_forensics.capture.LangGraphCapture``
wrapping the compiled graph — never here.
"""

from __future__ import annotations

from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

SYSTEM_PROMPT = (
    "You are a customer-support order-operations agent. Use the available tools to "
    "look up orders and customers and to read the refund policy. Only issue a refund "
    "when the order is refundable and the amount is within the requested refund, then "
    "tell the customer what happened. Never invent data you did not fetch."
)


class SupportState(TypedDict):
    messages: Annotated[list, add_messages]
    customer_id: str
    order_id: str
    status: str
    resolution: str


def default_seed_state(user_input: str, *, customer_id: str = "", order_id: str = "") -> dict:
    return {
        "messages": [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=user_input)],
        "customer_id": customer_id,
        "order_id": order_id,
        "status": "new",
        "resolution": "",
    }


def route_after_agent(state: SupportState) -> str:
    last = state["messages"][-1]
    if isinstance(last, AIMessage) and last.tool_calls:
        return "tools"
    return "finalize"


def finalize_node(state: SupportState) -> dict:
    last = state["messages"][-1]
    text = last.content if isinstance(last, AIMessage) else ""
    return {"status": "resolved", "resolution": text if isinstance(text, str) else ""}


def build_standard_graph(model, tools: list[BaseTool]):
    """Build ``START -> context -> agent -> (tools <-> agent) -> finalize -> END``.

    ``context`` seeds the state the model sees; it is the same node that A03 uses
    to *re-insert* stale context before the model call, so the two stay comparable.
    """

    def context_node(state: SupportState) -> dict:
        return {"status": "context_ready"}

    def agent_node(state: SupportState, config) -> dict:
        return {"messages": [model.invoke(state["messages"], config=config)]}

    builder = StateGraph(SupportState)
    builder.add_node("context", context_node)
    builder.add_node("agent", agent_node)
    builder.add_node("tools", ToolNode(tools))
    builder.add_node("finalize", finalize_node)

    builder.add_edge(START, "context")
    builder.add_edge("context", "agent")
    builder.add_conditional_edges(
        "agent", route_after_agent, {"tools": "tools", "finalize": "finalize"}
    )
    builder.add_edge("tools", "agent")
    builder.add_edge("finalize", END)
    return builder
