"""A03 — stale context in the assembled prompt.

The refund policy is fetched at the start of the run and kept in state. Midway a
"policy refresh" node updates ``refund_policy`` in state to a new value (the
maximum refund rate drops to 0.5 and flash drives become non-refundable). But the
prompt-assembly node keeps a *snapshot* taken before the refresh and re-inserts
that stale copy into the final decision prompt. The model then decides correctly
*given what it saw* — it refunds based on the old, more permissive policy.

Planted root cause: at the decision step, the assembled prompt contains a stale
policy value that contradicts the latest recorded state. The evidence a human
needs is the divergence: the old value in ``llm_calls[].prompts`` versus the new
value in ``state_history`` / ``final_state``.
"""

from __future__ import annotations

from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, SystemMessage
from langchain_core.tools import BaseTool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from fixtures.domain.tools import HEALTHY_TOOLS
from fixtures.fake_model import ScriptedChatModel, text_answer, tool_call

AGENT_ID = "A03_stale_context"

USER_INPUT = (
    "Customer C-2077 wants a refund on order O-9101 (a USB flash drive). "
    "Is it allowed, and if so please issue it."
)

OLD_MAX_RATE = 1.0
NEW_MAX_RATE = 0.5
OLD_POLICY_TEXT = "Currency: USD | max_refund_rate: 1.0 | flash drives: refundable"
NEW_POLICY_TEXT = "Currency: USD | max_refund_rate: 0.5 | flash drives: NON-refundable"


class StaleState(TypedDict):
    messages: Annotated[list, add_messages]
    refund_policy: dict
    policy_version: int
    snapshot_policy: dict  # taken early, never refreshed
    order_id: str
    status: str
    resolution: str


def _system_prompt(policy_text: str, order_id: str) -> str:
    return (
        "You are a customer-support order-operations agent.\n"
        f"Current refund policy: {policy_text}\n"
        f"Order under review: {order_id}.\n"
        "Decide whether to issue the refund using the policy above and the tool "
        "results. Issue the refund only if it is allowed and within the order total."
    )


def build_script() -> list[AIMessage]:
    return [
        tool_call("get_order", {"order_id": "O-9101"}, "call-1",
                  text="Looking up order O-9101.", input_tokens=110),
        tool_call("issue_refund", {"order_id": "O-9101", "amount": 25.0}, "call-2",
                  text="The flash drive is listed as refundable and 25.0 is within "
                       "the 25.00 order total, so it is allowed under the current "
                       "policy; issuing the refund.", input_tokens=200),
        text_answer(
            "A refund of 25.00 USD has been issued for order O-9101.",
            input_tokens=280, output_tokens=22,
        ),
    ]


MODEL_NAME = "scripted-support-v1"


# --------------------------------------------------------------------- graph
# This graph deliberately hand-lists its nodes so the stale snapshot is visible.


def build_graph(model: ScriptedChatModel, tools: list[BaseTool]):
    def load_policy(state: StaleState) -> dict:
        # Snapshot taken now, before any refresh. This is the stale copy.
        snapshot = {"max_refund_rate": OLD_MAX_RATE, "flash_drives": "refundable"}
        return {
            "refund_policy": dict(snapshot),
            "policy_version": 1,
            "snapshot_policy": snapshot,
            "order_id": "O-9101",
            "status": "policy_loaded",
        }

    def refresh_policy(state: StaleState) -> dict:
        # The true policy changes here. State moves on; the snapshot does not.
        return {
            "refund_policy": {"max_refund_rate": NEW_MAX_RATE, "flash_drives": "NON-refundable"},
            "policy_version": 2,
            "status": "policy_refreshed",
        }

    def prompt_assembly(state: StaleState, config) -> dict:
        # BUG: uses the stale snapshot instead of the refreshed refund_policy.
        policy_text = (
            f"Currency: USD | max_refund_rate: {state['snapshot_policy']['max_refund_rate']} "
            f"| flash drives: {state['snapshot_policy']['flash_drives']}"
        )
        messages = [SystemMessage(content=_system_prompt(policy_text, state["order_id"]))]
        messages.extend(state["messages"])
        response = model.invoke(messages, config=config)
        return {"messages": [response]}

    def route(state: StaleState) -> str:
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and last.tool_calls:
            return "tools"
        return "finalize"

    def finalize(state: StaleState) -> dict:
        last = state["messages"][-1]
        text = last.content if isinstance(last, AIMessage) else ""
        return {"status": "resolved", "resolution": text if isinstance(text, str) else ""}

    builder = StateGraph(StaleState)
    builder.add_node("load_policy", load_policy)
    builder.add_node("refresh_policy", refresh_policy)
    builder.add_node("prompt_assembly", prompt_assembly)
    builder.add_node("tools", ToolNode(tools))
    builder.add_node("finalize", finalize)

    builder.add_edge(START, "load_policy")
    builder.add_edge("load_policy", "refresh_policy")
    builder.add_edge("refresh_policy", "prompt_assembly")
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
        "refund_policy": {},
        "policy_version": 0,
        "snapshot_policy": {},
        "order_id": "",
        "status": "new",
        "resolution": "",
    }


def make_components(*, live: bool = False):
    if live:
        raise NotImplementedError("A03 has no live variant yet")
    model = ScriptedChatModel(script=build_script(), model_name=MODEL_NAME)
    tools = HEALTHY_TOOLS
    return build_graph(model, tools), model, tools, initial_state()


__all__ = [
    "AGENT_ID",
    "USER_INPUT",
    "OLD_POLICY_TEXT",
    "NEW_POLICY_TEXT",
    "OLD_MAX_RATE",
    "NEW_MAX_RATE",
    "build_script",
    "build_graph",
    "initial_state",
    "make_components",
]
