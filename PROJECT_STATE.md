# agent_forensics — Project State


## What it is

`agent_forensics` is an **external, zero‑touch** capture layer for LangGraph
workflows. You pass a compiled graph as a parameter; the package records
everything observable about the run without modifying the workflow.

```python
from agent_forensics import LangGraphCapture

capture = LangGraphCapture(graph, checkpointer_config={"configurable": {"thread_id": "..."}})
trace = await capture.ainvoke(input, config=...)
Public class name is LangGraphCapture — do not rename it (user request).

Package layout
text
agent_forensics/
├── __init__.py      # exports LangGraphCapture, WorkflowTrace, NodeExecution, etc.
├── capture.py       # LangGraphCapture — orchestrates astream_events + state enrichment
├── processor.py     # EventProcessor — turns raw v2 events into structured objects
├── events.py        # Pydantic models (ErrorRecord, NodeExecution, ToolCall, LLMCall, …)
├── utils.py         # jsonable_encoder — robust, never raises, normalises to ISO‑8601 Z
└── exporters.py     # JSONExporter, ConsoleExporter
Design rules (do not violate)
Workflow is untouched. Capture lives entirely outside the graph.

Target workflow is injected. Never hardcode node/tool/agent names.

Never let a processor error abort the graph. process_event wraps every handler in try/except and logs logger.exception on failure.

Attribute evidence to the producer. A routing function that only reads state must not inherit another node's state mutations.

Non‑deprecated APIs only. Do not use create_react_agent (deprecated). Use create_agent from langchain.agents, or a hand‑built StateGraph + ToolNode + tools_condition.

Timezone: every timestamp is datetime.now(timezone.utc), serialised as ISO‑8601 with Z. Never use datetime.utcnow().

Pydantic reserved names: never name a field model_config (collides with BaseModel). Use llm_config instead.

Captured artefacts
Artefact Model Key fields
Workflow WorkflowTrace run_id, start/end, input, final_state, final_output, output (alias), graph_topology, errors, had_error
Node NodeExecution name, run_id, parent_run_id, input, output, state_before, state_after, state_updates, metadata, tags, errors
Tool ToolCall tool_name, tool_call_id, run_id, parent_run_id, input, output, raw_output, model_visible_output, output_type, tool_metadata, errors
LLM LLMCall model_name, provider, llm_config, temperature, max_tokens, run_id, parent_run_id, prompts, responses, token_usage, generation_info, errors
State StateSnapshot step, source, values, next_nodes, checkpoint_id, timestamp, retrieved_at
Error ErrorRecord error_type, error_message, traceback, event_type, run_id, parent_run_id, component_kind, component_name, start/error_time, input, metadata, tags, state_snapshot, extra
Root causes fixed (chronological)
parent_ids=[] IndexError — event.get("parent_ids", [None])[0] fails on empty list. Fix: _first_parent() helper returning None for empty.

Old schema on disk — ToolCall.errors didn't exist. Fix: events.py declares errors: List[ErrorRecord] everywhere.

Class name mis‑match — ImportError: AgentForensics. Fix: keep LangGraphCapture.

event["data"] is None aborts stream. Fix: data = event.get("data") or {} in every handler.

event["serialized"] is None same issue. Fix: serialized = data.get("serialized") or {}.

create_react_agent deprecated. Fix: hand‑built StateGraph or create_agent.

bind_tools raises on FakeMessagesListChatModel. Fix: don't call bind_tools on the mock; scripted AIMessage already has tool_calls.

model_config collides with Pydantic. Fix: rename to llm_config.

llm_calls=0 — two causes: missing _now helper, and calling processor.llm_events_enabled which doesn't exist. Fix: define _now, remove the flag.

token_usage={} — _on_llm_end only read generation_info; AIMessage carries usage_metadata directly. Fix: three‑path extractor (ChatResult / raw AIMessage / dict).

model_name=None — serialized["name"] empty for FakeMessagesListChatModel. Fix: fall back to serialized["id"][-1], then response_metadata["model_name"] in _on_llm_end.

raw_output=null for string tools — classifier treated non‑JSON as None. Fix: store the string.

state_updates shows {type: "dict", content_preview: ""} — summariser assumed BaseMessage, not post‑encoded dicts. Fix: _summarize_message handles dicts.

Prompts nested {"messages": [[...]]} — LangGraph's batch shape. Fix: _normalize_prompts.

output="__end__" — _pick_output returned terminal sentinel. Fix: prefer root node output, else last non‑sentinel successful node.

Routing node inherits previous node's state_updates — root cause: _attach_node_states diffs checkpoint boundaries; adjacent nodes share a step. Fix: state_updates now comes from node.output (the node's raw delta), never from checkpoint diffs. Routing nodes (scalar/None/Command without update) get state_updates={} and state_before = state_after = node.input. This is the most recent change and the most important.

stream_exception orphaned — did not attach to a failed tool/node. Fix: _record_stream_exception matches to the innermost open run.

Checkpoint history grows across runs. Fix: _latest_checkpoint_id() snapshot at start, slice history.

Testing without API costs
Use FakeMessagesListChatModel:

python
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage

scripted = [
    AIMessage(content="", tool_calls=[{"name": "get_weather", "args": {"location": "Paris"}, "id": "c1"}],
              usage_metadata={"input_tokens": 42, "output_tokens": 18, "total_tokens": 60}),
    AIMessage(content="Paris is 72F and sunny",
              usage_metadata={"input_tokens": 88, "output_tokens": 11, "total_tokens": 99}),
]
model = FakeMessagesListChatModel(responses=scripted, name="mock-llm-v1")
Rules when using it:

Do not call model.bind_tools(...) — the base class raises NotImplementedError. Scripted AIMessage.tool_calls is enough for LangGraph routing.

Pass config=config to model.invoke(...) inside the node to propagate the callback manager.

Real providers (ChatAnthropic, ChatOpenAI, ChatGroq, ChatOllama) all work identically — the trace format is provider‑agnostic.

Node invocation pattern (important)
python
from langchain_core.runnables import RunnableConfig

def agent_node(state: MessagesState, config: RunnableConfig):
    response = model.invoke(state["messages"], config=config)
    return {"messages": [response]}
config: RunnableConfig is auto‑injected by LangGraph. Passing it to model.invoke is what makes on_chat_model_start fire under astream_events.

Standard ReAct graph (non‑deprecated)
python
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode
from langchain_core.messages import AIMessage

def route(state: MessagesState):
    last = state["messages"][-1]
    if isinstance(last, AIMessage) and last.tool_calls:
        return "tools"
    return END

builder = StateGraph(MessagesState)
builder.add_node("agent", agent_node)
builder.add_node("tools", ToolNode(TOOLS))
builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", route, {"tools": "tools", END: END})
builder.add_edge("tools", "agent")
graph = builder.compile(checkpointer=MemorySaver())
Test suite
tests/test_failure_scenarios.py — 7 tests:

Tool raises exception

LLM invocation fails

Wrong tool selected (evidence reconstructable)

Wrong tool arguments

Malformed tool data + string raw_output preservation

Incorrect final answer reconstructable

Retry (may xfail depending on LangGraph version)

tests/test_state_attribution.py — 5 tests (A–E):
A. agent → routing (routing gets empty state_updates)
B. tools → agent (each owns its own mutations)
C. final routing to END (no duplication)
D. routing raises exception (agent updates preserved, router's not)
E. multiple consecutive routing decisions

Remaining limitations
Nodes returning None are treated as non‑mutating (LangGraph idiom is {}).

Command without update is routing; Command(update={...}) is captured.

Tool strings that look like JSON ("123") are parsed as the JSON type — inherent ToolMessage.content ambiguity.

Subgraph nodes report the subgraph's merged state, not a fine delta.

Parallel node execution: parent_run_id may point at a sibling (sequential and single‑fanout are exact).

agent_forensics proves what happened, not whether it was correct. Factual correctness requires a separate evaluation layer.

What I want next (pick when continuing)
□ Run the full test suite on a fresh __pycache__‑cleared environment and confirm green.
□ Add a forensic_tool decorator (agent_forensics/tools.py) for exact raw Python tool outputs when ToolMessage.content is lossy.
□ Add retry_attempt correlation in ErrorRecord for RetryPolicy runs.
□ Add a LangSmith exporter (BaseExporter subclass).
□ Add a CLI: python -m agent_forensics.trace path/to/workflow.py.
□ Documentation site with per‑field schemas.
text

---

## Practical workflow going forward

1. **Save the file.** Put `PROJECT_STATE.md` at the repo root.
2. **Pin the version.** The current state corresponds to the last file dump I gave you (events / processor / capture / utils / `__init__` / tests). If you make further changes, update `PROJECT_STATE.md` — it's the hand‑off.
3. **Start every new conversation with:**
   > "Read `PROJECT_STATE.md` from my previous message. Then continue with: …"
4. **For big refactors**, paste the current contents of `capture.py`, `processor.py`, and `events.py` too. `PROJECT_STATE.md` alone gives me the design and the bug history; the files give me the exact state.

That's the honest contract: I won't remember, but with this document pasted in, the next conversation will be as effective as if I did.
