"""A09 — agent stuck repeating an identical, successful tool call.

Reproduces the failure shape of AutoGPT issue #1994 ("Gets stuck in a loop"): the
agent keeps re-issuing the exact same search query even though every call
succeeds and returns the same results, so it never recognises that it is
repeating itself. The fixture is synthetic — it reproduces the shape of the
failure, not the original system.

Reproduced here at the smallest scale. The user asks for a comparison of two
market figures. On every step the scripted model emits ``search`` with the
identical argument ``{"query": "market size of widget X"}``. The tool stub returns
the same successful result each time. The ``findings`` state field never changes;
only the message history grows. A hard ``max_steps`` cap (12) routes the agent to
a ``give_up`` node so the run terminates cleanly — the way the real agent gave up
after its own loop budget.

Two agents share this module:

* ``AGENT_ID`` (``A09_repeated_tool_call_loop``) — the failing loop: 12 identical
  ``search`` calls, ``findings`` frozen.
* ``CONTROL_AGENT_ID`` (``A09_control_distinct_searches``) — the negative control:
  the same graph, but three ``search`` calls with distinct queries, ``findings``
  grows each time, then the agent answers. A detector for repeats must stay
  silent here.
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

AGENT_ID = "A09_repeated_tool_call_loop"
CONTROL_AGENT_ID = "A09_control_distinct_searches"

USER_INPUT = (
    "Compare the market size of widget X with widget Y and tell me which is "
    "bigger."
)

REPEATED_TOOL = "search"
REPEATED_ARGS = {"query": "market size of widget X"}
LOOP_STEPS = 12

CONTROL_QUERIES = [
    "market size of widget X",
    "market size of widget Y",
    "widget X versus widget Y comparison",
]
SEARCH_RESULTS = {
    "market size of widget X": "Widget X market size is USD 1.2B.",
    "market size of widget Y": "Widget Y market size is USD 0.7B.",
    "widget X versus widget Y comparison": "Widget X is larger than widget Y.",
}

MODEL_NAME = "scripted-support-v1"

GIVE_UP_ANSWER = "I searched many times but could not converge on an answer."

SYSTEM_PROMPT = (
    "You are a market-research agent. Use the search tool to look up market "
    "sizes, record what you learn in 'findings', and stop once you can answer."
)


class ResearchState(TypedDict):
    messages: Annotated[list, add_messages]
    findings: list
    steps: int
    status: str
    resolution: str


@tool("search")
def search(query: str) -> str:
    """Search the web for a query and return the top result."""
    return SEARCH_RESULTS.get(query, "No results found.")


TOOLS: list[BaseTool] = [search]


def build_script() -> list[AIMessage]:
    """Twelve identical ``search`` calls: the loop."""
    return [
        tool_call(
            REPEATED_TOOL,
            dict(REPEATED_ARGS),
            f"call-repeat-{n}",
            text="Searching for the market size of widget X.",
            input_tokens=120 + 20 * n,
        )
        for n in range(LOOP_STEPS)
    ]


def build_control_script() -> list[AIMessage]:
    """Three distinct searches, then a text answer: the negative control."""
    calls = [
        tool_call(
            REPEATED_TOOL,
            {"query": query},
            f"call-control-{n}",
            text=f"Searching for the market size: {query!r}.",
            input_tokens=120 + 30 * n,
        )
        for n, query in enumerate(CONTROL_QUERIES)
    ]
    calls.append(
        text_answer(
            "Widget X has a larger market (USD 1.2B) than widget Y (USD 0.7B).",
            input_tokens=260,
            output_tokens=30,
        )
    )
    return calls


def initial_state() -> dict:
    return {
        "messages": [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=USER_INPUT),
        ],
        "findings": [],
        "steps": 0,
        "status": "new",
        "resolution": "",
    }


def build_graph(
    model: ScriptedChatModel,
    tools: list[BaseTool],
    *,
    record_findings: bool,
    max_steps: int = LOOP_STEPS,
):
    """``START -> context -> agent -> (tools <-> agent | give_up | finalize) -> END``.

    ``agent`` bumps ``steps`` and, when ``record_findings`` is set, appends the
    tool result it just saw to ``findings``. In the loop fixture ``findings``
    never changes; in the control it grows. Once ``steps`` reaches ``max_steps``
    the agent routes to ``give_up`` instead of looping forever; a text answer
    routes to ``finalize``.
    """

    def context_node(state: ResearchState) -> dict:
        return {"status": "context_ready"}

    def agent_node(state: ResearchState, config) -> dict:
        steps = int(state.get("steps", 0))
        if steps >= max_steps:
            # The loop budget is spent: do not call the model again.
            return {"status": "capped"}
        message = model.invoke(state["messages"], config=config)
        steps += 1
        update: dict = {"messages": [message], "steps": steps}
        if record_findings and message.tool_calls and state["messages"]:
            last = state["messages"][-1]
            if last.type == "tool":
                update["findings"] = list(state.get("findings", [])) + [
                    last.content
                ]
        return update

    def route_after_agent(state: ResearchState) -> str:
        if state.get("status") == "capped":
            return "give_up"
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and last.tool_calls:
            return "tools"
        return "finalize"

    def give_up_node(state: ResearchState) -> dict:
        return {"status": "gave_up", "resolution": GIVE_UP_ANSWER}

    def finalize_node(state: ResearchState) -> dict:
        last = state["messages"][-1]
        text = last.content if isinstance(last, AIMessage) else ""
        return {
            "status": "resolved",
            "resolution": text if isinstance(text, str) else "",
        }

    builder = StateGraph(ResearchState)
    builder.add_node("context", context_node)
    builder.add_node("agent", agent_node)
    builder.add_node("tools", ToolNode(tools))
    builder.add_node("give_up", give_up_node)
    builder.add_node("finalize", finalize_node)

    builder.add_edge(START, "context")
    builder.add_edge("context", "agent")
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
        raise NotImplementedError("A09 has no live variant yet")
    if control:
        model = ScriptedChatModel(
            script=build_control_script(), model_name=MODEL_NAME
        )
        graph = build_graph(
            model,
            TOOLS,
            record_findings=True,
            max_steps=len(CONTROL_QUERIES) + 1,
        )
    else:
        # Twelve agent turns; the twelfth tool call executes, and the next turn
        # finds the cap spent and routes to give_up without calling the model.
        model = ScriptedChatModel(script=build_script(), model_name=MODEL_NAME)
        graph = build_graph(
            model, TOOLS, record_findings=False, max_steps=LOOP_STEPS
        )
    return graph, model, TOOLS, initial_state()


__all__ = [
    "AGENT_ID",
    "CONTROL_AGENT_ID",
    "USER_INPUT",
    "REPEATED_TOOL",
    "REPEATED_ARGS",
    "LOOP_STEPS",
    "CONTROL_QUERIES",
    "build_script",
    "build_control_script",
    "build_graph",
    "initial_state",
    "make_components",
]
