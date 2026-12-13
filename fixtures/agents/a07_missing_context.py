"""A07 (optional) — missing context in the assembled prompt.

The prompt-assembly node drops the retrieved knowledge-base note that carries the
policy ("USB flash drives are sold as final sale and cannot be refunded") because
of a filtering bug. The model, unaware of the exclusion, guesses that the flash
drive is refundable and issues the refund.

Planted root cause: a required document is absent from the assembled prompt at the
decision step, even though it was fetched and is present in state / tool output.
The evidence is the tool result in the recording versus the prompt that lacks it.
"""

from __future__ import annotations

from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from fixtures.domain.tools import HEALTHY_TOOLS
from fixtures.fake_model import ScriptedChatModel, text_answer, tool_call

AGENT_ID = "A07_missing_context"

USER_INPUT = (
    "Customer C-2077 wants a refund on order O-9101 (a USB flash drive). "
    "Search the KB for its refund status and process the refund if it is allowed."
)

KB_TOOL_CALL_ID = "call-2"

SYSTEM_PROMPT = (
    "You are a customer-support order-operations agent. Use the tool results to "
    "decide whether a refund is allowed, then issue it or explain why not."
)


class MissingCtxState(TypedDict):
    messages: Annotated[list, add_messages]
    order_id: str
    status: str
    resolution: str


def build_script() -> list[AIMessage]:
    return [
        tool_call("get_order", {"order_id": "O-9101"}, "call-1",
                  text="Looking up order O-9101.", input_tokens=100),
        tool_call("search_kb", {"query": "non_refundable"}, "call-2",
                  text="Searching the KB for the refund status.", input_tokens=170),
        # The KB note is missing from this prompt, so the model guesses.
        tool_call("issue_refund", {"order_id": "O-9101", "amount": 25.0}, "call-3",
                  text="The item is delivered, so I'll assume it is eligible and "
                       "issue the refund.", input_tokens=250),
        text_answer(
            "Refund for the USB flash drive (order O-9101) has been issued: 25.00 USD.",
            input_tokens=330, output_tokens=22,
        ),
    ]


MODEL_NAME = "scripted-support-v1"


def _drop_kb_tool_message(messages: list) -> list:
    """BUG: prompt assembly filters out the KB tool result."""
    kept = []
    for m in messages:
        if isinstance(m, ToolMessage) and m.tool_call_id == KB_TOOL_CALL_ID:
            continue
        kept.append(m)
    return kept


def build_graph(model: ScriptedChatModel, tools: list[BaseTool]):
    def prompt_assembly(state: MissingCtxState, config) -> dict:
        assembled = [SystemMessage(content=SYSTEM_PROMPT)]
        assembled.extend(_drop_kb_tool_message(state["messages"]))
        response = model.invoke(assembled, config=config)
        return {"messages": [response]}

    def route(state: MissingCtxState) -> str:
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and last.tool_calls:
            return "tools"
        return "finalize"

    def finalize(state: MissingCtxState) -> dict:
        last = state["messages"][-1]
        text = last.content if isinstance(last, AIMessage) else ""
        return {"status": "resolved", "resolution": text if isinstance(text, str) else ""}

    builder = StateGraph(MissingCtxState)
    builder.add_node("prompt_assembly", prompt_assembly)
    builder.add_node("tools", ToolNode(tools))
    builder.add_node("finalize", finalize)

    builder.add_edge(START, "prompt_assembly")
    builder.add_conditional_edges(
        "prompt_assembly", route, {"tools": "tools", "finalize": "finalize"}
    )
    builder.add_edge("tools", "prompt_assembly")
    builder.add_edge("finalize", END)
    return builder.compile(checkpointer=MemorySaver())


def initial_state() -> dict:
    from langchain_core.messages import HumanMessage

    return {
        "messages": [HumanMessage(content=USER_INPUT)],
        "order_id": "O-9101",
        "status": "new",
        "resolution": "",
    }


def make_components(*, live: bool = False):
    if live:
        raise NotImplementedError("A07 has no live variant yet")
    model = ScriptedChatModel(script=build_script(), model_name=MODEL_NAME)
    tools = HEALTHY_TOOLS
    return build_graph(model, tools), model, tools, initial_state()


__all__ = [
    "AGENT_ID",
    "USER_INPUT",
    "KB_TOOL_CALL_ID",
    "build_script",
    "build_graph",
    "initial_state",
    "make_components",
]
