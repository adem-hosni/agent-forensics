"""Regression tests for audit fixes: deep snapshot, redaction, dedup, raise
semantics, gap detection, seq/thread_id, retry reason, image/none."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from uuid import uuid4

import pytest
from langchain_core.language_models.base import BaseLanguageModel
from langchain_core.language_models.fake_chat_models import (
    FakeMessagesListChatModel,
)
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

from agent_forensics import LangGraphCapture
from agent_forensics.events import WorkflowTrace
from agent_forensics.processor import EventProcessor
from agent_forensics.storage import SqlAlchemyStore
from agent_forensics.utils import capture_value, redact_value, truncate_value


def _proc():
    trace = WorkflowTrace(run_id=uuid4(), start_time=datetime.now(timezone.utc))
    return trace, EventProcessor(trace)


# ---------------------------------------------------------------- deep copy
def test_node_input_is_snapshotted_not_referenced():
    trace, proc = _proc()
    live = {"k": "ORIG"}
    proc.process_event(
        {
            "event": "on_chain_start",
            "run_id": uuid4(),
            "parent_ids": [],
            "name": "node",
            "data": {"input": live},
            "metadata": {},
            "tags": [],
        }
    )
    live["k"] = "MUTATED"
    assert trace.nodes[0].input == {"k": "ORIG"}


def test_tool_input_is_snapshotted_not_referenced():
    trace, proc = _proc()
    live = {"order_id": "A"}
    proc.process_event(
        {
            "event": "on_tool_start",
            "run_id": uuid4(),
            "parent_ids": [],
            "name": "t",
            "data": {"input": live, "serialized": {"name": "t"}},
            "metadata": {},
            "tags": [],
        }
    )
    live["order_id"] = "B"
    assert trace.tool_calls[0].input == {"order_id": "A"}


# ---------------------------------------------------------------- redaction
def test_capture_value_redacts_secret_keys_and_inline_pairs():
    val, red, _tr = capture_value(
        {"api_key": "sk-123", "note": "Authorization: Bearer abc.def", "x": 1},
        redact=True,
    )
    assert red is True
    assert val["api_key"] == "[REDACTED]"
    assert "abc.def" not in val["note"]
    assert val["x"] == 1


def test_redact_off_keeps_value():
    val, red, _tr = capture_value({"api_key": "sk-123"}, redact=False)
    assert red is False
    assert val["api_key"] == "sk-123"


def test_recorder_redacts_prompts_but_keeps_raw_events():
    class M(FakeMessagesListChatModel):
        pass

    model = FakeMessagesListChatModel(responses=[AIMessage(content="ok")], name="m")

    def agent(state, config: RunnableConfig):
        return {"messages": [model.invoke(state["messages"], config=config)]}

    b = StateGraph(MessagesState)
    b.add_node("agent", agent)
    b.add_edge(START, "agent")
    b.add_edge("agent", END)
    graph = b.compile(checkpointer=MemorySaver())

    import anyio

    async def run():
        cap = LangGraphCapture(graph, redact=True)
        cfg = {"configurable": {"thread_id": "redact-1"}}
        return await cap.ainvoke(
            {"messages": [("system", "api_key=sk-SECRET123"), ("user", "hi")]},
            config=cfg,
        )

    trace = anyio.run(run)
    assert trace.redacted is True
    assert "sk-SECRET123" not in json.dumps(trace.llm_calls[0].prompts)
    # raw events remain the source of truth
    assert "sk-SECRET123" in json.dumps(trace.raw_events)


# ---------------------------------------------------------------- truncation
def test_truncate_value_flags_and_records_size():
    big = "x" * 1000
    val, truncated = truncate_value({"payload": big}, 100)
    assert truncated is True
    assert val["__truncated__"] is True
    assert val["original_size_chars"] > 100


# ---------------------------------------------------------------- dedup
def test_duplicate_event_not_double_counted():
    trace, proc = _proc()
    ev = {
        "event": "on_chain_start",
        "run_id": uuid4(),
        "parent_ids": [],
        "name": "n2",
        "data": {"input": 1},
        "metadata": {},
        "tags": [],
    }
    proc.process_event(ev)
    proc.process_event(ev)
    assert sum(1 for n in trace.nodes if n.name == "n2") == 1
    # raw events still record both deliveries? no — deduped before append
    assert sum(1 for e in trace.raw_events if e.get("name") == "n2") == 1


def test_stream_chunks_are_not_deduped():
    trace, proc = _proc()
    rid = uuid4()
    for _ in range(3):
        proc.process_event(
            {
                "event": "on_chain_stream",
                "run_id": rid,
                "parent_ids": [],
                "name": "n",
                "data": {"chunk": {"k": 1}},
                "metadata": {},
                "tags": [],
            }
        )
    assert sum(1 for e in trace.raw_events if e.get("event") == "on_chain_stream") == 3


# ---------------------------------------------------------------- seq
def test_seq_is_strictly_monotonic_across_records():
    trace, proc = _proc()
    base = dict(parent_ids=[], metadata={}, tags=[])
    proc.process_event({**base, "event": "on_chain_start", "run_id": uuid4(),
                        "name": "a", "data": {"input": 1}})
    proc.process_event({**base, "event": "on_tool_start", "run_id": uuid4(),
                        "name": "t", "data": {"input": {}, "serialized": {"name": "t"}}})
    seqs = [trace.nodes[0].seq, trace.tool_calls[0].seq]
    assert seqs == sorted(seqs) and len(set(seqs)) == 2


# ---------------------------------------------------------------- raise semantics
def _raising_graph():
    @tool
    def boom(x: str) -> str:
        """boom."""
        return x

    def node(state):
        raise RuntimeError("boom-in-node")

    b = StateGraph(MessagesState)
    b.add_node("n", node)
    b.add_edge(START, "n")
    b.add_edge("n", END)
    return b.compile(checkpointer=MemorySaver())


def test_default_raise_on_error_propagates():
    import anyio

    async def run():
        cap = LangGraphCapture(_raising_graph())
        await cap.ainvoke(
            {"messages": [("user", "q")]},
            config={"configurable": {"thread_id": "raise-1"}},
        )

    with pytest.raises(RuntimeError, match="boom-in-node"):
        anyio.run(run)


def test_partial_capture_flags_incomplete_and_calls_on_partial():
    import anyio

    seen = {}

    async def run():
        cap = LangGraphCapture(
            _raising_graph(),
            raise_on_error=False,
            on_partial=lambda t: seen.setdefault("trace", t),
        )
        return await cap.ainvoke({"messages": [("user", "q")]})

    trace = anyio.run(run)
    assert trace.incomplete is True
    assert trace.gap_reason
    assert seen.get("trace") is trace


# ---------------------------------------------------------------- round trip
def test_new_fields_round_trip_through_store():
    trace = WorkflowTrace(
        run_id=uuid4(),
        thread_id="t-1",
        start_time=datetime.now(timezone.utc),
        incomplete=True,
        gap_reason="x",
        redacted=True,
        truncated=False,
    )
    store = SqlAlchemyStore("sqlite://")
    store.save_trace(trace)
    loaded = store.load(trace.run_id)
    assert loaded.thread_id == "t-1"
    assert loaded.incomplete is True
    assert loaded.gap_reason == "x"
    assert loaded.redacted is True
    assert loaded.truncated is False


# ---------------------------------------------------------------- streaming / astream
def _streaming_graph():
    from langchain_core.language_models import BaseChatModel
    from langchain_core.messages import AIMessageChunk
    from langchain_core.outputs import (
        ChatGeneration,
        ChatGenerationChunk,
        ChatResult,
    )

    class S(BaseChatModel):
        @property
        def _llm_type(self):
            return "s"

        def _generate(self, m, stop=None, run_manager=None, **kw):
            return ChatResult(
                generations=[ChatGeneration(message=AIMessage(content="hello world"))]
            )

        async def _astream(self, m, stop=None, run_manager=None, **kw):
            for tok in ["hello ", "world"]:
                ch = ChatGenerationChunk(message=AIMessageChunk(content=tok))
                if run_manager:
                    run_manager.on_llm_new_token(tok, chunk=ch)
                yield ch

    model = S()
    g = StateGraph(MessagesState)

    async def node(st):
        return {"messages": [await model.ainvoke(st["messages"])]}

    g.add_node("n", node)
    g.add_edge(START, "n")
    g.add_edge("n", END)
    return g.compile(checkpointer=MemorySaver())


def test_astream_records_and_yields():
    import anyio

    async def run():
        cap = LangGraphCapture(_streaming_graph(), checkpointer_config={
            "configurable": {"thread_id": "astream-1"}
        })
        kinds = []
        async for evt, name, data in cap.astream(
            {"messages": [("user", "hi")]},
            config={"configurable": {"thread_id": "astream-1"}},
        ):
            kinds.append(evt)
        return cap.trace, kinds

    trace, kinds = anyio.run(run)
    assert "on_chat_model_stream" in kinds
    assert trace.llm_calls  # recorded
    call = trace.llm_calls[0]
    assert call.streamed_text == "hello world"
    assert call.stream_chunk_count >= 2
    assert call.streamed_equals_response is True


def test_http_status_captured_from_tool_output():
    from langchain_core.messages import ToolMessage

    trace, proc = _proc()
    rid = uuid4()
    proc.process_event(
        {"event": "on_tool_start", "run_id": rid, "parent_ids": [], "name": "api",
         "data": {"input": {}, "serialized": {"name": "api"}}, "metadata": {}, "tags": []}
    )
    proc.process_event(
        {"event": "on_tool_end", "run_id": rid, "parent_ids": [], "name": "api",
         "data": {"output": ToolMessage(content='{"status_code": 429, "error": "rate limited"}',
                                         tool_call_id="c1")},
         "metadata": {}, "tags": []}
    )
    assert trace.tool_calls[0].http_status == 429


# ---------------------------------------------------------------- interrupt / resume
def test_interrupt_captured_and_round_trips():
    import anyio
    from typing import TypedDict
    from langgraph.graph import START, END
    from langgraph.types import interrupt

    class S(TypedDict):
        value: str

    def ask(state):
        ans = interrupt({"q": "approve?", "amount": 42})
        return {"value": ans}

    g = StateGraph(S)
    g.add_node("ask", ask)
    g.add_edge(START, "ask")
    g.add_edge("ask", END)
    comp = g.compile(checkpointer=MemorySaver())
    cfg = {"configurable": {"thread_id": "int-test"}}

    async def run():
        cap = LangGraphCapture(comp, checkpointer_config=cfg)
        return await cap.ainvoke({"value": "x"}, config=cfg)

    trace = anyio.run(run)
    assert len(trace.interrupts) == 1
    assert trace.interrupts[0].value == {"q": "approve?", "amount": 42}

    store = SqlAlchemyStore("sqlite://")
    store.save_trace(trace)
    loaded = store.load(trace.run_id)
    assert loaded.interrupts[0].value == {"q": "approve?", "amount": 42}


def test_resumed_run_records_checkpoint():
    import anyio
    from typing import TypedDict
    from langgraph.graph import START, END
    from langgraph.types import interrupt, Command

    class S(TypedDict):
        value: str

    def ask(state):
        ans = interrupt({"q": "approve?"})
        return {"value": ans}

    g = StateGraph(S)
    g.add_node("ask", ask)
    g.add_edge(START, "ask")
    g.add_edge("ask", END)
    comp = g.compile(checkpointer=MemorySaver())
    cfg = {"configurable": {"thread_id": "resume-test"}}

    async def run():
        cap1 = LangGraphCapture(comp, checkpointer_config=cfg)
        await cap1.ainvoke({"value": "x"}, config=cfg)
        cap2 = LangGraphCapture(comp, checkpointer_config=cfg)
        return await cap2.ainvoke(Command(resume="yes"), config=cfg)

    trace2 = anyio.run(run)
    assert trace2.resumed_from_checkpoint is not None


# ---------------------------------------------------------------- perf sanity (5.9)
def test_save_load_300_steps_under_ceiling():
    """Guards against a quadratic regression in save/load. Generous ceiling."""
    import time

    from langchain_core.language_models import BaseChatModel
    from langgraph.graph import StateGraph, MessagesState, START, END
    from langgraph.checkpoint.memory import MemorySaver
    from pydantic import PrivateAttr

    class Loop(BaseChatModel):
        n: int = 300
        _idx: int = PrivateAttr(default=0)

        @property
        def _llm_type(self):
            return "loop"

        def _generate(self, m, stop=None, run_manager=None, **kw):
            self._idx += 1
            return ChatResult(
                generations=[ChatGeneration(message=AIMessage(content=f"s{self._idx}"))]
            )

    model = Loop()
    g = StateGraph(MessagesState)

    def node(s):
        return {"messages": [model.invoke(s["messages"])]}

    def router(s):
        return "again" if model._idx < 300 else END

    g.add_node("step", node)
    g.add_edge(START, "step")
    g.add_conditional_edges("step", router, {"again": "step", END: END})
    graph = g.compile(checkpointer=MemorySaver())

    import anyio

    async def run():
        cfg = {"configurable": {"thread_id": "perf"}, "recursion_limit": 5000}
        return await LangGraphCapture(graph, checkpointer_config=cfg).ainvoke(
            {"messages": [("user", "q")]}, config=cfg
        )

    trace = anyio.run(run)
    assert len(trace.llm_calls) == 300
    store = SqlAlchemyStore("sqlite://")
    t0 = time.perf_counter()
    store.save_trace(trace)
    loaded = store.load(trace.run_id)
    elapsed = time.perf_counter() - t0
    assert len(loaded.llm_calls) == 300
    # Well above observed (~5 s); catches an O(n^2) allocation blow-up.
    assert elapsed < 60, f"save+load took {elapsed:.1f}s"


# ---------------------------------------------------------------- framework boundary (2.8)
def test_downstream_modules_do_not_import_langgraph():
    """Detectors, storage, report and the neutral model must stay framework-free."""
    import importlib
    import pkgutil

    import agent_forensics

    offenders = []
    for mod in pkgutil.walk_packages(agent_forensics.__path__, "agent_forensics."):
        name = mod.name
        if name.endswith("capture") or ".processor" in name or ".faultlab." in name:
            continue  # adapter-side / benchmark fixtures are allowed to know the framework
        if name.endswith(".workflow"):
            continue  # demo LangGraph used for manual capture tests
        m = importlib.import_module(name)
        src = getattr(m, "__file__", "") or ""
        try:
            with open(src, "r", encoding="utf-8") as fh:
                text = fh.read()
        except OSError:
            continue
        if "import langgraph" in text or "from langgraph" in text:
            offenders.append(name)
    assert offenders == []
