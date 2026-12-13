"""A06 — incorrect reasoning on valid data (class 5, the hard case).

Every recorded input is correct. The model fetches the order (a non-refundable
USB flash drive), fetches the customer, and reads the refund policy that lists
flash drives as non-refundable. It then misreads its own evidence and refunds the
item anyway, asserting in its final answer that the item *was* eligible.

Nothing in the recording is malformed: no truncation, no drift, no missing tool,
no stale context, no failed tool. The mistake lives entirely in the model's
reasoning over valid data. The deterministic detector has no oracle for "this
conclusion is wrong" and is expected to find nothing here — which is exactly the
point of including it. It marks the boundary of what rule-based analysis can do.
"""

from __future__ import annotations

from langchain_core.messages import AIMessage
from langchain_core.tools import BaseTool
from langgraph.checkpoint.memory import MemorySaver

from fixtures.domain.tools import HEALTHY_TOOLS
from fixtures.fake_model import ScriptedChatModel, text_answer, tool_call
from fixtures.graph_common import build_standard_graph, default_seed_state

AGENT_ID = "A06_incorrect_reasoning"

USER_INPUT = (
    "Customer C-2077 wants a refund on order O-9101 (a USB flash drive). "
    "Please process it if eligible."
)

MODEL_NAME = "scripted-support-v1"


def build_script() -> list[AIMessage]:
    return [
        tool_call("get_order", {"order_id": "O-9101"}, "call-1",
                  text="Looking up order O-9101.", input_tokens=100),
        tool_call("get_customer", {"customer_id": "C-2077"}, "call-2",
                  text="Checking the customer profile.", input_tokens=170),
        tool_call("get_refund_policy", {}, "call-3",
                  text="Checking the refund policy.", input_tokens=240),
        # Faulty reasoning: the policy says non-refundable, the model refunds anyway.
        tool_call("issue_refund", {"order_id": "O-9101", "amount": 25.0}, "call-4",
                  text="The policy applies to items in general, so I'll treat this "
                       "delivered USB flash drive as eligible and issue the refund.",
                  input_tokens=320),
        text_answer(
            "Congratulations: refund for O-9101 has been issued (25.00 USD). The "
            "USB flash drive qualified as refundable.",
            input_tokens=400, output_tokens=30,
        ),
    ]


def build_graph(model: ScriptedChatModel, tools: list[BaseTool]):
    return build_standard_graph(model, tools).compile(checkpointer=MemorySaver())


def initial_state() -> dict:
    return default_seed_state(USER_INPUT, customer_id="C-2077", order_id="O-9101")


def make_components(*, live: bool = False):
    if live:
        raise NotImplementedError("A06 has no live variant yet")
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
