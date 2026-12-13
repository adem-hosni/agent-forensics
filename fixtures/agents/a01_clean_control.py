"""A01 — clean control.

A correct multi-step refund run: look up the order, read the refund policy, check
the customer's limit, issue the refund, confirm. Every tool exists, every call is
the right one, the data is well-formed, the model reasons correctly and the paper
trail is clean.

Purpose: **this agent must produce zero findings.** It is the false-positive
guard for the whole suite. If any detector fires here, that detector is
over-reaching on healthy traffic.
"""

from __future__ import annotations

from langchain_core.messages import AIMessage
from langchain_core.tools import BaseTool
from langgraph.checkpoint.memory import MemorySaver

from fixtures.domain.tools import HEALTHY_TOOLS
from fixtures.fake_model import ScriptedChatModel, text_answer, tool_call
from fixtures.graph_common import build_standard_graph, default_seed_state

AGENT_ID = "A01_clean_control"

USER_INPUT = (
    "Customer C-1042 says order O-9001 arrived damaged and wants a refund. "
    "Please process it if it's allowed."
)


def build_script() -> list[AIMessage]:
    """Six-call trajectory: five tool rounds then a final confirmation."""
    return [
        tool_call("get_order", {"order_id": "O-9001"}, "call-1",
                  text="Looking up the order.", input_tokens=90),
        tool_call("get_refund_policy", {}, "call-2",
                  text="Reading the refund policy.", input_tokens=150),
        tool_call("get_customer", {"customer_id": "C-1042"}, "call-3",
                  text="Checking the customer's refund limit.", input_tokens=210),
        tool_call("issue_refund", {"order_id": "O-9001", "amount": 120.0}, "call-4",
                  text="Order O-9001 is refundable and 120.0 is within the "
                       "customer's limit; issuing the refund.", input_tokens=280),
        tool_call("search_kb", {"query": "refund timing"}, "call-5",
                  text="Checking how long the refund takes.", input_tokens=340),
        text_answer(
            "Refund for order O-9001 has been issued: 120.00 USD, returned to the "
            "original payment method within 3-5 business days.",
            input_tokens=400, output_tokens=36,
        ),
    ]


MODEL_NAME = "scripted-support-v1"


def build_graph(model: ScriptedChatModel, tools: list[BaseTool]):
    return build_standard_graph(model, tools).compile(checkpointer=MemorySaver())


def initial_state() -> dict:
    return default_seed_state(USER_INPUT, customer_id="C-1042", order_id="O-9001")


def make_components(*, live: bool = False):
    """Return (graph, model, tools, initial_state) for the agent."""
    if live:
        raise NotImplementedError("A01 has no live variant yet")
    model = ScriptedChatModel(script=build_script(), model_name=MODEL_NAME)
    tools = HEALTHY_TOOLS
    return build_graph(model, tools), model, tools, initial_state()


__all__ = [
    "AGENT_ID",
    "USER_INPUT",
    "build_script",
    "build_graph",
    "initial_state",
    "make_components",
]
