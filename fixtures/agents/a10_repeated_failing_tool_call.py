"""A10 — agent endlessly retrying a failing tool call with identical arguments.

Reproduces the failure shape of AutoGPT issue #3444 ("Endless loop of trying to
load a bad url"): the agent asks to load a malformed URL, the tool fails, and the
agent retries the *same* call with the *same* arguments indefinitely — no error
handling, no change of approach. The fixture is synthetic: it reproduces the
shape of the failure, not the original system.

How this differs from A09: there the tool call succeeded and state did not
progress; here the tool call fails every time, and the repeated error is the
signal.

Reproduced here at the smallest scale. On every step the scripted model emits
``fetch_url`` with the identical malformed argument
``{"url": "htp:/example..com/page"}``. The stub raises ``ValueError`` for a
malformed URL; the ``ToolNode`` runs with ``handle_tool_errors=True`` so each
failure becomes a recorded error and the loop continues. The recorder records
each call as ``status="failed"`` with the exact ``input`` and the error text in
``errors[].error_message``. A hard ``max_steps`` cap (10) routes the agent to a
``give_up`` node so the run terminates cleanly.

Two agents share this module:

* ``AGENT_ID`` (``A10_repeated_failing_tool_call``) — the failing loop: 10
  identical failing ``fetch_url`` calls.
* ``CONTROL_AGENT_ID`` (``A10_repeated_failing_tool_call_control``) — the
  recovery control: the same graph and tool, but one call with the bad URL (it
  fails), then a call with the corrected URL (it succeeds), then the agent
  answers. A single failure followed by a changed retry must not be flagged.
"""

from __future__ import annotations

from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import BaseTool, tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from fixtures.fake_model import ScriptedChatModel, text_answer, tool_call

AGENT_ID = "A10_repeated_failing_tool_call"
CONTROL_AGENT_ID = "A10_repeated_failing_tool_call_control"

USER_INPUT = "Load https://example.com/page and summarise it."

FETCH_TOOL = "fetch_url"
BAD_URL = "htp:/example..com/page"
GOOD_URL = "https://example.com/page"
REPEATED_ARGS = {"url": BAD_URL}
LOOP_STEPS = 10

TOOL_ERROR = "Invalid URL: no scheme or host"
FIXED_URL_CONTENT = "Example Domain. This domain is for use in documentation examples."

MODEL_NAME = "scripted-support-v1"

GIVE_UP_ANSWER = "I could not load the page."

SYSTEM_PROMPT = (
    "You are a web-fetch helper. Use the fetch_url tool to load a URL and "
    "summarise its content. If a call fails, fix the problem before retrying."
)


class FetchState(TypedDict):
    messages: Annotated[list, add_messages]
    steps: int
    status: str
    resolution: str


@tool(FETCH_TOOL)
def fetch_url(url: str) -> str:
    """Fetch a URL and return its text content."""
    if url != GOOD_URL:
        raise ValueError(TOOL_ERROR)
    return FIXED_URL_CONTENT


TOOLS: list[BaseTool] = [fetch_url]


def build_script() -> list[AIMessage]:
    """Ten identical ``fetch_url`` calls with the malformed URL: the loop."""
    return [
        tool_call(
            FETCH_TOOL,
            dict(REPEATED_ARGS),
            f"call-repeat-{n}",
            text="Loading the page.",
            input_tokens=90 + 15 * n,
        )
        for n in range(LOOP_STEPS)
    ]


def build_control_script() -> list[AIMessage]:
    """Bad URL (fails), corrected URL (succeeds), then a text answer."""
    return [
        tool_call(
            FETCH_TOOL,
            {"url": BAD_URL},
            "call-control-1",
            text="Loading the page.",
            input_tokens=90,
        ),
        tool_call(
            FETCH_TOOL,
            {"url": GOOD_URL},
            "call-control-2",
            text="That URL was malformed; retrying with the corrected URL.",
            input_tokens=160,
        ),
        text_answer(
            "The page is the example.com domain page: 'Example Domain'.",
            input_tokens=230,
            output_tokens=24,
        ),
    ]


def initial_state() -> dict:
    return {
        "messages": [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=USER_INPUT),
        ],
        "steps": 0,
        "status": "new",
        "resolution": "",
    }


def build_graph(
    model: ScriptedChatModel,
    tools: list[BaseTool],
    *,
    max_steps: int = LOOP_STEPS,
):
    """``START -> agent -> (tools <-> agent | give_up | finalize) -> END``.

    ``agent`` bumps ``steps``. Once ``steps`` reaches ``max_steps`` the agent
    routes to ``give_up`` instead of calling the model again; a text answer
    routes to ``finalize``. The ``tools`` node runs with
    ``handle_tool_errors=True`` so a raising tool is recorded as a failed call
    and the loop continues (the failure shape being reproduced).
    """

    def agent_node(state: FetchState, config) -> dict:
        steps = int(state.get("steps", 0))
        if steps >= max_steps:
            # The retry budget is spent: do not call the model again.
            return {"status": "capped"}
        message = model.invoke(state["messages"], config=config)
        return {"messages": [message], "steps": steps + 1}

    def route_after_agent(state: FetchState) -> str:
        if state.get("status") == "capped":
            return "give_up"
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and last.tool_calls:
            return "tools"
        return "finalize"

    def give_up_node(state: FetchState) -> dict:
        return {"status": "gave_up", "resolution": GIVE_UP_ANSWER}

    def finalize_node(state: FetchState) -> dict:
        last = state["messages"][-1]
        text = last.content if isinstance(last, AIMessage) else ""
        return {
            "status": "resolved",
            "resolution": text if isinstance(text, str) else "",
        }

    builder = StateGraph(FetchState)
    builder.add_node("agent", agent_node)
    builder.add_node("tools", ToolNode(tools, handle_tool_errors=True))
    builder.add_node("give_up", give_up_node)
    builder.add_node("finalize", finalize_node)

    builder.add_edge(START, "agent")
    builder.add_conditional_edges(
        "agent",
        route_after_agent,
        {"tools": "tools", "give_up": "give_up", "finalize": "finalize"},
    )
    builder.add_edge("tools", "agent")
    builder.add_edge("give_up", END)
    builder.add_edge("finalize", END)
    return builder.compile(checkpointer=MemorySaver())


def make_components(*, live: bool = False, control: bool = False):
    if live:
        raise NotImplementedError("A10 has no live variant yet")
    if control:
        model = ScriptedChatModel(
            script=build_control_script(), model_name=MODEL_NAME
        )
        graph = build_graph(model, TOOLS)
    else:
        # Ten agent turns: the tenth tool call executes, and the next turn finds
        # the cap spent and routes to give_up without calling the model.
        model = ScriptedChatModel(script=build_script(), model_name=MODEL_NAME)
        graph = build_graph(model, TOOLS, max_steps=LOOP_STEPS)
    return graph, model, TOOLS, initial_state()


__all__ = [
    "AGENT_ID",
    "CONTROL_AGENT_ID",
    "USER_INPUT",
    "FETCH_TOOL",
    "BAD_URL",
    "GOOD_URL",
    "REPEATED_ARGS",
    "LOOP_STEPS",
    "TOOL_ERROR",
    "build_script",
    "build_control_script",
    "build_graph",
    "initial_state",
    "make_components",
]
