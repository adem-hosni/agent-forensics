from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone

import pytest

from agent_forensics.events import (
    ErrorRecord,
    LLMCall,
    NodeExecution,
    StateSnapshot,
    ToolCall,
    WorkflowTrace,
)
from agent_forensics.storage import SqlAlchemyStore
from agent_forensics.storage.ids import compute_graph_id

BASE = datetime(2024, 1, 1, tzinfo=timezone.utc)


@pytest.fixture()
def store():
    return SqlAlchemyStore("sqlite://")  # in-memory, StaticPool


def _make_trace(*, run_id=None, started_at=BASE, successful=True) -> WorkflowTrace:
    rid = run_id or uuid.uuid4()
    node = NodeExecution(
        name="agent",
        run_id=uuid.uuid4(),
        parent_run_id=None,
        start_time=started_at,
        end_time=started_at + timedelta(milliseconds=100),
        input={"messages": []},
        output={"messages": [{"type": "ai", "content": "hi"}]},
        state_updates={"messages": {"operation": "append", "count": 1}},
        metadata={"langgraph_step": 1},
        tags=["prod"],
    )
    tool = ToolCall(
        tool_name="get_weather",
        tool_call_id="tc-1",
        run_id=uuid.uuid4(),
        parent_run_id=node.run_id,
        start_time=started_at,
        end_time=started_at + timedelta(milliseconds=50),
        duration_ms=50,
        status="success",
        input={"location": "Paris"},
        raw_output={"temperature": 72},
        output_type="json",
        tool_metadata={"name": "get_weather"},
    )
    llm = LLMCall(
        model_name="gpt-4o",
        provider="openai",
        llm_config={"model_name": "gpt-4o", "temperature": 0.0},
        temperature=0.0,
        max_tokens=512,
        run_id=uuid.uuid4(),
        parent_run_id=node.run_id,
        start_time=started_at,
        end_time=started_at + timedelta(milliseconds=80),
        prompts={"messages": [{"role": "user", "content": "weather?"}]},
        responses={"generations": [[{"message": {"content": "72F"}}]]},
        token_usage={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
        generation_info={"finish_reason": "stop"},
    )
    snap = StateSnapshot(
        step=1,
        source="loop",
        values={"messages": []},
        next_nodes=["tools"],
        checkpoint_id="ckpt-1",
        timestamp=started_at,
        retrieved_at=started_at,
    )
    err = ErrorRecord(
        error_type="ValueError",
        error_message="boom",
        event_type="on_tool_error",
        category="tool_execution",
        run_id=tool.run_id,
        parent_run_id=node.run_id,
        component_name=tool.tool_name,
        component_kind="tool",
        start_time=tool.start_time,
        error_time=started_at + timedelta(milliseconds=51),
        input=tool.input,
        metadata={"langgraph_step": 1},
        tags=[],
        extra={},
    )
    tool.errors.append(err)

    return WorkflowTrace(
        run_id=rid,
        start_time=started_at,
        end_time=started_at + timedelta(milliseconds=200),
        input={"messages": []},
        final_state={"messages": [{"type": "ai", "content": "72F"}]},
        final_output={"messages": [{"type": "ai", "content": "72F"}]},
        output={"messages": [{"type": "ai", "content": "72F"}]},
        nodes=[node],
        tool_calls=[tool],
        llm_calls=[llm],
        state_history=[snap],
        graph_topology={
            "nodes": [{"id": "agent"}, {"id": "tools"}],
            "edges": [{"source": "agent", "target": "tools"}],
        },
        errors=[err],
        had_error=not successful,
        completed=successful,
        failed=not successful,
    )


# --- roundtrip -------------------------------------------------------


def test_save_load_roundtrip(store):
    trace = _make_trace()
    store.save_trace(trace)
    loaded = store.load(trace.run_id)
    assert loaded.model_dump(mode="json") == trace.model_dump(mode="json")


def test_save_load_with_error(store):
    trace = _make_trace(successful=False)
    store.save_trace(trace)
    loaded = store.load(trace.run_id)
    assert len(loaded.errors) == 1
    assert loaded.tool_calls[0].errors[0].error_type == "ValueError"


def test_save_trace_with_langchain_message_objects(store):
    """Raw message objects must survive the JSON boundary unchanged."""
    from langchain_core.messages import AIMessage

    trace = _make_trace()
    trace.input = {"messages": [AIMessage(content="hello")]}
    trace.final_output = {"messages": [AIMessage(content="done")]}
    trace.nodes[0].output = {"messages": [AIMessage(content="done")]}

    store.save_trace(trace)
    loaded = store.load(trace.run_id)

    assert loaded.input["messages"][0]["content"] == "hello"
    assert loaded.final_output["messages"][0]["content"] == "done"
    assert loaded.nodes[0].output["messages"][0]["content"] == "done"


def test_duplicate_save_raises_without_replace(store):
    trace = _make_trace()
    store.save_trace(trace)
    with pytest.raises(ValueError):
        store.save_trace(trace)
    store.save_trace(trace, replace=True)  # no raise


# --- listing ---------------------------------------------------------


def test_list_runs_filters_by_graph(store):
    t1 = _make_trace()
    t2 = _make_trace()
    # Give t2 a different graph topology
    t2 = t2.model_copy(
        update={
            "graph_topology": {"nodes": [{"id": "other"}], "edges": []},
            "run_id": uuid.uuid4(),
        }
    )
    store.save_many([t1, t2])
    gid = compute_graph_id(t1.graph_topology)
    assert gid is not None
    only_t1 = store.list_runs(graph_id=gid)
    assert {r.run_id for r in only_t1} == {t1.run_id}


def test_list_runs_only_successful(store):
    good = _make_trace(successful=True)
    bad = _make_trace(successful=False, started_at=BASE + timedelta(seconds=10))
    store.save_many([good, bad])
    runs = store.list_runs(only_successful=True)
    assert {r.run_id for r in runs} == {good.run_id}


def test_list_successful_baselines_k(store):
    runs = [_make_trace(started_at=BASE + timedelta(seconds=i)) for i in range(5)]
    failing = _make_trace(started_at=BASE + timedelta(seconds=100), successful=False)
    store.save_many(runs + [failing])
    baselines = store.list_successful_baselines(failing.run_id, k=3)
    assert len(baselines) == 3
    # Newest three successes (indices 4, 3, 2)
    expected = {runs[4].run_id, runs[3].run_id, runs[2].run_id}
    assert {b.run_id for b in baselines} == expected


# --- delete ----------------------------------------------------------


def test_delete_cascades(store):
    trace = _make_trace()
    store.save_trace(trace)
    with store.session() as s:
        from agent_forensics.storage.models import (
            ErrorRecord,
            LlmCall,
            NodeExecution,
            ToolCall,
            WorkflowRun,
        )
        from sqlalchemy import select, func

        assert s.scalar(select(func.count()).select_from(WorkflowRun)) == 1
        assert s.scalar(select(func.count()).select_from(NodeExecution)) == 1
        assert s.scalar(select(func.count()).select_from(ToolCall)) == 1
        assert s.scalar(select(func.count()).select_from(LlmCall)) == 1
        assert s.scalar(select(func.count()).select_from(ErrorRecord)) == 1
    assert store.delete(trace.run_id) is True
    with store.session() as s:
        from agent_forensics.storage.models import WorkflowRun

        assert s.get(WorkflowRun, trace.run_id) is None


# --- detector integration -------------------------------------------


def test_config_diff_with_store(store):
    from agent_forensics.analysis.config_diff import diff_config_fingerprints

    base = _make_trace(started_at=BASE + timedelta(seconds=1))
    store.save_trace(base)
    failing = _make_trace(started_at=BASE + timedelta(seconds=10), successful=False)
    store.save_trace(failing)

    bundle = diff_config_fingerprints(
        failing.run_id,
        [],
        store=store,
    )
    # No crash, produced findings (probably UNRESOLVEDs for missing fields,
    # but should not raise KeyError / AttributeError)
    assert bundle.findings


def test_tool_drift_with_store(store):
    from agent_forensics.analysis.tool_drift import detect_tool_output_drift
    from agent_forensics.analysis.tool_profiles import learn_tool_profiles

    for i in range(5):
        t = _make_trace(started_at=BASE + timedelta(seconds=i))
        store.save_trace(t)
    profiles = learn_tool_profiles(store)
    assert "get_weather" in profiles

    failing = _make_trace(started_at=BASE + timedelta(seconds=100), successful=False)
    store.save_trace(failing)
    bundle = detect_tool_output_drift(failing, profiles)
    # Sanity — at minimum a summary or findings exist
    assert isinstance(bundle.findings, list)
    assert isinstance(bundle.ruled_out, list)


# --- determinism -----------------------------------------------------


def test_determinism_of_repeated_save_load(store):
    trace = _make_trace()
    store.save_trace(trace)
    a = store.load(trace.run_id).model_dump(mode="json")
    b = store.load(trace.run_id).model_dump(mode="json")
    assert a == b
