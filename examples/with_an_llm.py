"""
example_workflow.py
~~~~~~~~~~~~~~~~~~~
A complete LangGraph workflow built with the non-deprecated v1 API,
instrumented externally by agent_forensics.

Run:
    pip install agent-forensics langgraph langchain langchain-anthropic
    python example_workflow.py
"""

import asyncio
import json
import os

from langchain.agents import create_agent  # ✅ v1 replacement for create_react_agent
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver

# ════════════════════════════════════════════════════════════════════
# 1.  DEFINE THE TOOLS  (pure workflow code — no capture logic)
# ════════════════════════════════════════════════════════════════════


@tool
def get_weather(location: str) -> str:
    """Get the current weather for a given location."""
    return f"72°F and sunny in {location}"


@tool
def search_web(query: str) -> str:
    """Search the web for recent information."""
    return f"Top result for '{query}': LangGraph 1.x is the latest stable release."


TOOLS = [get_weather, search_web]

# ════════════════════════════════════════════════════════════════════
# 2.  BUILD AND COMPILE THE GRAPH  (non-deprecated API)
# ════════════════════════════════════════════════════════════════════

model = ChatAnthropic(
    model="claude-3-7-sonnet-latest",
    temperature=0,
    api_key=os.environ.get("ANTHROPIC_API_KEY"),
)

memory = MemorySaver()

# create_agent returns a compiled LangGraph graph.
graph = create_agent(
    model,
    tools=TOOLS,
    system_prompt="You are a helpful assistant that uses tools when needed.",
    checkpointer=memory,
)

# ════════════════════════════════════════════════════════════════════
# 3.  WRAP WITH agent_forensics  (external instrumentation)
# ════════════════════════════════════════════════════════════════════

from agent_forensics import AgentForensics, JSONExporter, ConsoleExporter  # 🔁 renamed

THREAD_ID = "demo-run-001"

capture = AgentForensics(
    graph,
    checkpointer_config={"configurable": {"thread_id": THREAD_ID}},
)

# ════════════════════════════════════════════════════════════════════
# 4.  RUN THE WORKFLOW THROUGH THE CAPTURE WRAPPER
# ════════════════════════════════════════════════════════════════════


async def main() -> None:
    user_input = {
        "messages": [
            HumanMessage(
                content=(
                    "What is the weather in Paris? "
                    "Also search for the latest LangGraph version."
                )
            )
        ]
    }

    config = {"configurable": {"thread_id": THREAD_ID}}

    # ---- 4a. Invoke with capture -----------------------------------
    trace = await capture.ainvoke(user_input, config=config)

    # ---- 4b. Inspect the structured trace ---------------------------
    print("=" * 72)
    print(f"Workflow trace: {trace.run_id}")
    print(f"  start : {trace.start_time}")
    print(f"  end   : {trace.end_time}")
    print(f"  nodes : {len(trace.nodes)}")
    print(f"  tools : {len(trace.tool_calls)}")
    print(f"  LLMs  : {len(trace.llm_calls)}")
    print(f"  state checkpoints: {len(trace.state_history)}")
    print("=" * 72)

    # ── Nodes ──────────────────────────────────────────────────────
    for node in trace.nodes:
        print(f"\n[NODE] {node.name}  ({node.run_id})")
        print(f"       parent_run_id : {node.parent_run_id}")
        print(f"       start → end   : {node.start_time} → {node.end_time}")
        print(f"       tags          : {node.tags}")
        if node.metadata:
            print(f"       metadata keys : {list(node.metadata.keys())}")
        if node.state_updates:
            print(f"       state_updates : {node.state_updates}")
        if node.error:
            print(f"       ERROR         : {node.error}")

    # ── Tool calls ─────────────────────────────────────────────────
    for tool in trace.tool_calls:
        print(f"\n[TOOL] {tool.tool_name}")
        print(f"       tool_call_id  : {tool.tool_call_id}")
        print(f"       run_id        : {tool.run_id}")
        print(f"       parent_run_id : {tool.parent_run_id}")
        print(f"       input         : {tool.input}")
        print(f"       output        : {tool.output}")
        print(f"       tool_metadata : {json.dumps(tool.tool_metadata, default=str)}")
        print(f"       duration      : {tool.start_time} → {tool.end_time}")

    # ── LLM calls ──────────────────────────────────────────────────
    for llm in trace.llm_calls:
        print(f"\n[LLM] {llm.model_name or 'unknown-model'}")
        print(f"      run_id        : {llm.run_id}")
        print(f"      parent_run_id : {llm.parent_run_id}")
        print(f"      token_usage   : {llm.token_usage}")
        print(f"      duration      : {llm.start_time} → {llm.end_time}")
        prompt_preview = str(llm.prompts)[:200]
        response_preview = str(llm.responses)[:200]
        print(f"      prompt (preview)   : {prompt_preview}…")
        print(f"      response (preview) : {response_preview}…")

    # ── State history ──────────────────────────────────────────────
    for i, snap in enumerate(trace.state_history):
        print(f"\n[STATE checkpoint {i}] step={snap.step}  source={snap.source}")
        print(f"       next nodes : {snap.next_nodes}")
        print(f"       checkpoint : {snap.checkpoint_id}")
        msgs = snap.values.get("messages", [])
        print(
            f"       messages   : {[(m.__class__.__name__, str(m.content)[:60]) for m in msgs]}"
        )

    # ── Graph topology ─────────────────────────────────────────────
    print("\n[GRAPH TOPOLOGY]")
    print(json.dumps(trace.graph_topology, indent=2, default=str)[:1200])

    # ── Final output ───────────────────────────────────────────────
    print("\n[FINAL OUTPUT]")
    print(trace.output)

    # ── Export -----------------------------------------------------
    JSONExporter("trace.json").export(trace)
    ConsoleExporter().export(trace)
    print("\nTrace written to trace.json")


if __name__ == "__main__":
    asyncio.run(main())
