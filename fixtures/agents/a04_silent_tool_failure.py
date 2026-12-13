"""A04 — silent tool output drift (class 4).

Baselines were recorded while ``get_order`` returned the flat contract::

    {"order_id": ..., "total": 120.0, "currency": "USD", ...}

Then the backend ships a change. ``get_order`` now returns::

    {"order": {"id": ..., "amount": {"value": 120.0, "currency": "USD"}}}

No exception, HTTP 200, the tool reports success. The scripted model, trained on
the old contract, looks for a flat ``total`` it can no longer find and issues the
refund for 0.0 instead of 120.0. The run completes; the customer gets the wrong
amount.

Planted root cause: tool output format drift at a specific ``get_order`` call.
The evidence is the structural signatures of the baseline outputs versus the
failing one. This agent needs baselines, so the harness records a healthy baseline
run first and passes it to the detector set.
"""

from __future__ import annotations

from langchain_core.messages import AIMessage
from langchain_core.tools import BaseTool
from langgraph.checkpoint.memory import MemorySaver

from fixtures.domain.tools import HEALTHY_TOOLS, make_get_order
from fixtures.fake_model import ScriptedChatModel, text_answer, tool_call
from fixtures.graph_common import build_standard_graph, default_seed_state

AGENT_ID = "A04_silent_tool_failure"

USER_INPUT = (
    "Customer C-1042 says order O-9001 arrived damaged and wants a refund. "
    "Please issue it."
)

MODEL_NAME = "scripted-support-v1"


def build_script(*, refund_amount: float) -> list[AIMessage]:
    """The (buggy) model script.

    The final ``issue_refund`` amount is what the model read from the tool
    output it saw. With the healthy flat contract that is 120.0; with the nested
    regressed payload the model fails to find ``total`` and defaults to 0.0.
    """
    return [
        tool_call("get_order", {"order_id": "O-9001"}, "call-1",
                  text="Looking up the order.", input_tokens=90),
        tool_call("issue_refund", {"order_id": "O-9001", "amount": refund_amount},
                  "call-2",
                  text="Issuing the refund for the order total.", input_tokens=150),
        text_answer(
            f"Refund issued for order O-9001 in the amount of {refund_amount:.2f} USD.",
            input_tokens=230, output_tokens=20,
        ),
    ]


def build_graph(model: ScriptedChatModel, tools: list[BaseTool]):
    return build_standard_graph(model, tools).compile(checkpointer=MemorySaver())


def initial_state() -> dict:
    return default_seed_state(USER_INPUT, customer_id="C-1042", order_id="O-9001")


def _healthy_components():
    model = ScriptedChatModel(
        script=build_script(refund_amount=120.0), model_name=MODEL_NAME
    )
    tools = HEALTHY_TOOLS
    return build_graph(model, tools), model, tools, initial_state()


def record_baselines() -> list["object"]:
    """Record healthy runs (flat ``get_order`` shape) for drift comparison.

    Three runs so ``tool_drift`` can learn a structural profile of ``get_order``
    (it needs at least ``min_calls_structural`` baseline calls per tool). Each
    baseline uses the *same* graph shape as the faulty run.
    """
    from agent_forensics import LangGraphCapture

    traces = []
    for i in range(3):
        graph, model, tools, state = _healthy_components()
        thread_id = f"fixture-{AGENT_ID}-healthy-{i}"
        config = {"configurable": {"thread_id": thread_id}}
        capture = LangGraphCapture(
            graph, checkpointer_config=config, bound_tools=tools
        )
        traces.append(capture.invoke(state, config=config))
    return traces


def make_components(*, live: bool = False):
    if live:
        raise NotImplementedError("A04 has no live variant yet")
    # The regressed backend: get_order returns the nested shape. The model still
    # expects a flat total, so it falls back to a 0.0 refund.
    tools = [make_get_order(regressed=True), *HEALTHY_TOOLS[1:]]
    model = ScriptedChatModel(
        script=build_script(refund_amount=0.0), model_name=MODEL_NAME
    )
    return build_graph(model, tools), model, tools, initial_state()


__all__ = [
    "AGENT_ID",
    "USER_INPUT",
    "build_script",
    "build_graph",
    "initial_state",
    "make_components",
    "record_baselines",
]
