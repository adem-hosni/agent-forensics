from __future__ import annotations

import pytest
from langchain_core.language_models.fake_chat_models import (
    FakeMessagesListChatModel,
)
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

from agent_forensics import LangGraphCapture


@tool
def get_weather(location: str) -> str:
    """Return the weather for a location."""
    return f"72F and sunny in {location}"


@tool
def get_air_quality(location: str) -> str:
    """Return the AQI for a location."""
    return f"AQI: 32, category: Good for {location}"


def _build(scripted, tools, router=None):
    """Build agent↔tools graph. router overrides the default route fn."""
    model = FakeMessagesListChatModel(responses=scripted, name="mock-llm")

    def agent_node(state: MessagesState, config: RunnableConfig):
        return {"messages": [model.invoke(state["messages"], config=config)]}

    def route_after_agent(state: MessagesState):
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and last.tool_calls:
            return "tools"
        return END

    router = router or route_after_agent

    builder = StateGraph(MessagesState)
    builder.add_node("agent", agent_node)
    builder.add_node("tools", ToolNode(tools))
    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", router, {"tools": "tools", END: END})
    builder.add_edge("tools", "agent")
    return builder.compile(checkpointer=MemorySaver())


async def _run(graph, thread_id, text):
    capture = LangGraphCapture(
        graph,
        checkpointer_config={"configurable": {"thread_id": thread_id}},
    )
    return await capture.ainvoke(
        {"messages": [HumanMessage(content=text)]},
        config={"configurable": {"thread_id": thread_id}},
    )


def _nodes_named(trace, name):
    return [n for n in trace.nodes if n.name == name]


def _router_nodes(trace):
    """Router nodes are those whose output is a scalar routing decision."""
    return [
        n for n in trace.nodes
        if n.parent_run_id is not None
        and isinstance(n.output, str)
    ]


# ─────────────────────────────────────────────────────────────
# Test A — agent followed by routing
# ─────────────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_agent_followed_by_routing():
    scripted = [
        AIMessage(
            content="",
            tool_calls=[
                {"name": "get_weather", "args": {"location": "Paris"}, "id": "c1"}
            ],
        ),
        AIMessage(content="done"),
    ]
    trace = await _run(
        _build(scripted, [get_weather]), "attr-A", "weather in paris"
    )
    assert trace.had_error is False

    agents = _nodes_named(trace, "agent")
    routers = _router_nodes(trace)
    assert len(agents) >= 1
    assert len(routers) >= 1

    # Agent's first execution appended the AI message with tool_calls
    first_agent = agents[0]
    msgs_update = first_agent.state_updates.get("messages")
    assert msgs_update is not None
    assert msgs_update["operation"] == "append"
    assert msgs_update["count"] == 1
    assert msgs_update["items"][0]["type"] == "ai"

    # Router's first execution: output="tools", state_updates={}
    first_router = routers[0]
    assert first_router.output == "tools"
    assert first_router.state_updates == {}

    # Regression: the AI message must NOT appear in the router's update
    assert "messages" not in first_router.state_updates


# ─────────────────────────────────────────────────────────────
# Test B — tool node followed by agent
# ─────────────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_tool_node_followed_by_agent():
    scripted = [
        AIMessage(
            content="",
            tool_calls=[
                {"name": "get_weather", "args": {"location": "Paris"}, "id": "c1"}
            ],
        ),
        AIMessage(content="final answer"),
    ]
    trace = await _run(
        _build(scripted, [get_weather]), "attr-B", "weather in paris"
    )
    assert trace.had_error is False

    tools_nodes = _nodes_named(trace, "tools")
    assert len(tools_nodes) == 1
    tool_node = tools_nodes[0]
    assert "messages" in tool_node.state_updates
    assert tool_node.state_updates["messages"]["operation"] == "append"
    assert tool_node.state_updates["messages"]["items"][0]["type"] == "tool"

    # Second agent node must report its own final AI message
    agents = _nodes_named(trace, "agent")
    assert len(agents) == 2
    second_agent = agents[1]
    assert "messages" in second_agent.state_updates
    assert second_agent.state_updates["messages"]["items"][0]["type"] == "ai"

    # No cross-attribution: tools node's updates don't show up on the router
    for r in _router_nodes(trace):
        assert r.state_updates == {}


# ─────────────────────────────────────────────────────────────
# Test C — final routing decision to END
# ─────────────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_final_routing_to_end():
    scripted = [
        AIMessage(
            content="",
            tool_calls=[
                {"name": "get_weather", "args": {"location": "Paris"}, "id": "c1"}
            ],
        ),
        AIMessage(content="Paris is 72F and sunny"),
    ]
    trace = await _run(
        _build(scripted, [get_weather]), "attr-C", "weather in paris"
    )
    assert trace.had_error is False

    routers = _router_nodes(trace)
    assert len(routers) == 2
    final_router = routers[-1]
    assert final_router.output in ("__end__", END)
    assert final_router.state_updates == {}

    # Final AI message attributed to agent, not router
    final_agent = _nodes_named(trace, "agent")[-1]
    assert "messages" in final_agent.state_updates
    assert (
        final_agent.state_updates["messages"]["items"][0]["content_preview"]
        .startswith("Paris is 72F")
    )


# ─────────────────────────────────────────────────────────────
# Test D — routing raises an exception
# ─────────────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_routing_raises_exception():
    scripted = [
        AIMessage(
            content="",
            tool_calls=[
                {"name": "get_weather", "args": {"location": "Paris"}, "id": "c1"}
            ],
        ),
        AIMessage(content="ok"),
    ]

    def angry_router(state: MessagesState):
        raise RuntimeError("routing exploded")

    graph = _build(scripted, [get_weather], router=angry_router)
    # The recorder now propagates the graph exception by default; this test
    # inspects the recorded trace of a failed run, so capture without raising.
    capture = LangGraphCapture(
        graph,
        checkpointer_config={"configurable": {"thread_id": "attr-D"}},
        raise_on_error=False,
    )
    trace = await capture.ainvoke(
        {"messages": [HumanMessage(content="weather in paris")]},
        config={"configurable": {"thread_id": "attr-D"}},
    )

    assert trace.had_error is True
    assert len(trace.errors) >= 1
    err = trace.errors[0]
    assert "RuntimeError" in err.error_type or "routing exploded" in err.error_message

    # Agent's state_updates remain intact, not copied onto the router.
    # LangGraph emits no on_chain_end for the agent when the router raises,
    # so the recorder must recover the node output from on_chain_stream.
    agents = _nodes_named(trace, "agent")
    assert agents[0].output is not None
    assert agents[0].state_updates.get("messages", {}).get("operation") == "append"

    # No router node should report the agent's AI message as its own update
    for n in trace.nodes:
        if isinstance(n.output, str) and n.output in ("tools", "__end__"):
            assert n.state_updates == {}


# ─────────────────────────────────────────────────────────────
# Test E — multiple consecutive routing decisions
# ─────────────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_multiple_routing_decisions():
    scripted = [
        AIMessage(
            content="",
            tool_calls=[
                {"name": "get_weather", "args": {"location": "Paris"}, "id": "c1"},
                {"name": "get_air_quality", "args": {"location": "Paris"}, "id": "c2"},
            ],
        ),
        AIMessage(content="all done"),
    ]
    trace = await _run(
        _build(scripted, [get_weather, get_air_quality]),
        "attr-E",
        "weather and air quality in paris",
    )
    assert trace.had_error is False

    routers = _router_nodes(trace)
    assert len(routers) >= 2, f"expected at least 2 routers, got {len(routers)}"

    # No router should have any state updates — each is a pure decision.
    for r in routers:
        assert r.state_updates == {}, (
            f"router {r.name} output={r.output} has state_updates={r.state_updates}"
        )

    # Tool node still owns its two ToolMessage appends
    tools_node = _nodes_named(trace, "tools")[0]
    assert tools_node.state_updates["messages"]["count"] == 2
    types = [it["type"] for it in tools_node.state_updates["messages"]["items"]]
    assert types == ["tool", "tool"]