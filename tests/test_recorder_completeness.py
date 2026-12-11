"""Recorder completeness: raw events, tool I/O, state capture, bound tools."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from uuid import uuid4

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
from agent_forensics.analysis import AnomalyConfig, detect_llm_response_anomalies
from agent_forensics.events import LLMCall, WorkflowTrace
from agent_forensics.storage import SqlAlchemyStore
from agent_forensics.storage.store import SCHEMA_VERSION

BASE = datetime(2026, 1, 1, tzinfo=timezone.utc)


@tool
def lookup(q: str) -> str:
    """Look up a record and return JSON."""
    return '{"id": "C-1", "items": [1, 2]}'


def _build(responses, tools=(), *, checkpointer=True):
    model = FakeMessagesListChatModel(responses=responses, name="mock-llm")

    def agent_node(state: MessagesState, config: RunnableConfig):
        return {"messages": [model.invoke(state["messages"], config=config)]}

    def route(state: MessagesState):
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and last.tool_calls:
            return "tools"
        return END

    builder = StateGraph(MessagesState)
    builder.add_node("agent", agent_node)
    if tools:
        builder.add_node("tools", ToolNode(tools))
        builder.add_edge(START, "agent")
        builder.add_conditional_edges("agent", route, {"tools": "tools", END: END})
        builder.add_edge("tools", "agent")
    else:
        builder.add_edge(START, "agent")
        builder.add_edge("agent", END)
    return builder.compile(checkpointer=MemorySaver() if checkpointer else None)


def _script(tool_name="lookup", final="done"):
    return [
        AIMessage(
            content="",
            tool_calls=[{"name": tool_name, "args": {"q": "C-1"}, "id": "c1"}],
        ),
        AIMessage(content=final),
    ]


async def _run(graph, text="hi", *, thread="t1", checkpointer=True, capture_kwargs=None):
    cfg = {"configurable": {"thread_id": thread}}
    capture = LangGraphCapture(
        graph,
        checkpointer_config=cfg if checkpointer else None,
        **(capture_kwargs or {}),
    )
    return await capture.ainvoke({"messages": [HumanMessage(content=text)]}, config=cfg)


# ------------------------------------------------------------------ raw events


@pytest.mark.asyncio
async def test_raw_events_are_persisted_and_round_trip():
    graph = _build([AIMessage(content="ok")])
    trace = await _run(graph)

    assert trace.raw_events, "no raw events captured"
    kinds = {e.get("event") for e in trace.raw_events}
    assert {"on_chain_start", "on_chat_model_start"} <= kinds or "on_llm_start" in kinds
    # Raw payload keeps the exact event name and run id.
    first = trace.raw_events[0]
    assert "event" in first and "run_id" in first

    store = SqlAlchemyStore("sqlite://")
    store.save_trace(trace)
    loaded = store.load(trace.run_id)
    assert len(loaded.raw_events) == len(trace.raw_events)
    assert loaded.raw_events[0]["event"] == first["event"]


# ------------------------------------------------------------------ tool output


@pytest.mark.asyncio
async def test_tool_output_captured_raw_and_parsed():
    graph = _build(_script(), [lookup])
    trace = await _run(graph, thread="tool-io")

    call = trace.tool_calls[0]
    assert call.raw_tool_output == '{"id": "C-1", "items": [1, 2]}'
    assert call.parsed_output == {"id": "C-1", "items": [1, 2]}
    assert call.raw_output == call.parsed_output

    store = SqlAlchemyStore("sqlite://")
    store.save_trace(trace)
    loaded = store.load(trace.run_id).tool_calls[0]
    assert loaded.raw_tool_output == call.raw_tool_output
    assert loaded.parsed_output == call.parsed_output


# ------------------------------------------------------------------ state


@pytest.mark.asyncio
async def test_state_message_bodies_are_not_truncated():
    long_text = "x" * 400
    graph = _build([AIMessage(content=long_text)])
    trace = await _run(graph, thread="state-full")

    assert trace.state_capture_status == "ok"
    agent = next(n for n in trace.nodes if n.name == "agent")
    item = agent.state_updates["messages"]["items"][0]
    assert item["content"] == long_text
    assert len(item["content_preview"]) <= 120


@pytest.mark.asyncio
async def test_state_capture_flag_without_checkpointer():
    graph = _build([AIMessage(content="ok")], checkpointer=False)
    trace = await _run(graph, checkpointer=False, thread="no-ckpt")
    assert trace.state_capture_status == "no_checkpointer"
    assert trace.state_capture_error is None


@pytest.mark.asyncio
async def test_state_capture_failure_is_flagged(monkeypatch):
    graph = _build([AIMessage(content="ok")])

    async def boom(_config):
        raise RuntimeError("history unavailable")
        yield  # pragma: no cover

    monkeypatch.setattr(graph, "aget_state_history", boom)
    trace = await _run(graph, thread="state-fail")
    assert trace.state_capture_status == "failed"
    assert "history unavailable" in (trace.state_capture_error or "")


# ------------------------------------------------------------------ bound tools


@pytest.mark.asyncio
async def test_bound_tools_discovered_from_tool_node():
    graph = _build(_script(), [lookup])
    trace = await _run(graph, thread="bound-discover")
    call = trace.llm_calls[0]
    assert call.bound_tools_source == "graph_tool_node"
    assert {t["name"] for t in call.bound_tools} == {"lookup"}


@pytest.mark.asyncio
async def test_bound_tools_can_be_supplied_explicitly():
    graph = _build([AIMessage(content="ok")])
    explicit = [{"name": "get_weather", "description": "w"}]
    trace = await _run(graph, capture_kwargs={"bound_tools": explicit})
    call = trace.llm_calls[0]
    assert call.bound_tools_source == "explicit"
    assert call.bound_tools == explicit


def _tool_call(**kwargs):
    msg = {
        "content": "",
        "tool_calls": kwargs.get("tool_calls", []),
        "additional_kwargs": {},
        "response_metadata": {},
        "usage_metadata": {},
    }
    return LLMCall(
        model_name="gpt-4o",
        provider="openai",
        run_id=uuid4(),
        start_time=BASE,
        end_time=BASE,
        prompts=[],
        responses={
            "generations": [
                [{"generation_info": {"finish_reason": "tool_calls"}, "message": msg}]
            ]
        },
        bound_tools=kwargs.get("bound_tools", []),
    )


def _by_rule(bundle, rule_id):
    return [f for f in bundle.findings if f.rule_id == rule_id]


def test_unknown_tool_confirmed_when_bound_list_recorded():
    call = _tool_call(
        bound_tools=[{"name": "get_weather"}],
        tool_calls=[{"name": "delete_account", "args": {}, "id": "c1"}],
    )
    trace = WorkflowTrace(run_id=uuid4(), start_time=BASE, llm_calls=[call])
    fs = _by_rule(detect_llm_response_anomalies(trace), "unknown_tool_call")
    assert len(fs) == 1
    assert fs[0].status.value == "CONFIRMED"


def test_unknown_tool_must_not_fire_for_bound_tool():
    call = _tool_call(
        bound_tools=[{"name": "get_weather"}],
        tool_calls=[{"name": "get_weather", "args": {}, "id": "c1"}],
    )
    trace = WorkflowTrace(run_id=uuid4(), start_time=BASE, llm_calls=[call])
    assert _by_rule(detect_llm_response_anomalies(trace), "unknown_tool_call") == []


def test_unknown_tool_unresolved_without_bound_list():
    call = _tool_call(tool_calls=[{"name": "x", "args": {}, "id": "c1"}])
    trace = WorkflowTrace(run_id=uuid4(), start_time=BASE, llm_calls=[call])
    fs = _by_rule(detect_llm_response_anomalies(trace), "unknown_tool_call")
    assert len(fs) == 1 and fs[0].status.value == "UNRESOLVED"


# ------------------------------------------------------------------ migration


def test_schema_v1_database_is_migrated():
    from sqlalchemy import create_engine, inspect, text

    engine = create_engine("sqlite://")
    with engine.begin() as conn:
        conn.execute(
            text(
                "CREATE TABLE schema_meta ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "version VARCHAR(32) NOT NULL, migrated_at DATETIME NOT NULL)"
            )
        )
        conn.execute(
            text(
                "INSERT INTO schema_meta (version, migrated_at) "
                "VALUES ('1', '2026-01-01 00:00:00')"
            )
        )
        conn.execute(
            text(
                "CREATE TABLE workflow_runs ("
                "id CHAR(32) PRIMARY KEY, graph_id VARCHAR(64), input JSON, "
                "final_state JSON, final_output JSON, output JSON, "
                "graph_topology JSON, started_at DATETIME NOT NULL, "
                "finished_at DATETIME, completed BOOLEAN NOT NULL, "
                "failed BOOLEAN NOT NULL, had_error BOOLEAN NOT NULL, "
                "created_at DATETIME NOT NULL)"
            )
        )

    SqlAlchemyStore(engine)  # bootstrap + migrate
    columns = {c["name"] for c in inspect(engine).get_columns("workflow_runs")}
    assert "state_capture_status" in columns
    assert "state_capture_error" in columns
    # Schema 3 columns are added to a pre-existing v1 table as well.
    assert "thread_id" in columns
    assert "incomplete" in columns
    with engine.connect() as conn:
        version = conn.execute(text("SELECT version FROM schema_meta")).scalar()
    assert version == SCHEMA_VERSION == "3"
