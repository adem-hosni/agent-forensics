"""A02 — wrong tool selection.

The user asks *only* for the refund policy. The scripted model calls
``get_order`` instead of ``get_refund_policy``, reads unrelated order data, and
answers from it. The run completes successfully; the answer describes an order,
not the policy that was asked for.

Planted root cause: the model chose the wrong tool at a specific step. Nothing
errored, no data was malformed — the mistake is purely in *which* available tool
was selected. Baselines do not help here: there is no healthy run of this prompt
to compare against, so the deterministic detector has only the tool's schema and
the run's own structure to go on.
"""

from __future__ import annotations

from langchain_core.messages import AIMessage
from langchain_core.tools import BaseTool
from langgraph.checkpoint.memory import MemorySaver

from fixtures.domain.tools import HEALTHY_TOOLS
from fixtures.fake_model import ScriptedChatModel, text_answer, tool_call
from fixtures.graph_common import build_standard_graph, default_seed_state

AGENT_ID = "A02_wrong_tool_selection"

USER_INPUT = "What is our refund policy? I need the rules for how refunds work."

WRONG_STEP_NODE = "agent"
WRONG_TOOL = "get_order"
RIGHT_TOOL = "get_refund_policy"


def build_script() -> list[AIMessage]:
    return [
        # The model should call get_refund_policy here; it calls get_order instead.
        tool_call("get_order", {"order_id": "O-9001"}, "call-1",
                  text="Checking the order details.", input_tokens=80),
        text_answer(
            "The refund policy is as follows: the order O-9001 for a Mechanical "
            "keyboard is 120.00 USD, marked as delivered and refundable. Refunds "
            "are therefore permitted.",
            input_tokens=160, output_tokens=40,
        ),
    ]


MODEL_NAME = "scripted-support-v1"


def build_graph(model: ScriptedChatModel, tools: list[BaseTool]):
    return build_standard_graph(model, tools).compile(checkpointer=MemorySaver())


def initial_state() -> dict:
    return default_seed_state(USER_INPUT)


def make_components(*, live: bool = False):
    if live:
        raise NotImplementedError("A02 has no live variant yet")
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
