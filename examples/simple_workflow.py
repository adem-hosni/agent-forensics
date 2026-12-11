import asyncio
import json

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

from agent_forensics import LangGraphCapture


@tool
def divide(a: float, b: float) -> float:
    """Divide a by b."""
    if b == 0:
        raise ZeroDivisionError("division by zero is not allowed")
    return a / b


@tool
def always_fails(message: str) -> str:
    """A tool that always raises."""
    raise RuntimeError(f"intentional tool failure: {message}")


TOOLS = [divide, always_fails]


def plan_node(state: MessagesState):
    text = state["messages"][-1].content
    if "zero" in text:
        raise ValueError("plan_node received forbidden input containing 'zero'")
    return {
        "messages": [
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "divide", "args": {"a": 10, "b": 0}, "id": "call_div_1"},
                ],
            )
        ]
    }


def finalize_node(state: MessagesState):
    tool_msgs = [m for m in state["messages"] if isinstance(m, ToolMessage)]
    return {"messages": [AIMessage(content=f"results: {len(tool_msgs)} tool calls")]}


builder = StateGraph(MessagesState)
builder.add_node("plan", plan_node)
builder.add_node("tools", ToolNode(TOOLS))
builder.add_node("finalize", finalize_node)
builder.add_edge(START, "plan")
builder.add_edge("plan", "tools")
builder.add_edge("tools", "finalize")
builder.add_edge("finalize", END)

graph = builder.compile(checkpointer=MemorySaver())

THREAD_ID = "error-demo-001"
capture = LangGraphCapture(
    graph,
    checkpointer_config={"configurable": {"thread_id": THREAD_ID}},
)


async def main():
    user_input = {"messages": [HumanMessage(content="please divide 10 by 0")]}
    config = {"configurable": {"thread_id": THREAD_ID}}

    trace = await capture.ainvoke(user_input, config=config)

    print(f"had_error: {trace.had_error}")
    print(f"errors captured: {len(trace.errors)}")

    for err in trace.errors:
        print("\n" + "=" * 72)
        print(f"[ERROR] {err.error_type}: {err.error_message}")
        print(f"  event_type      : {err.event_type}")
        print(f"  component       : {err.component_kind} / {err.component_name}")
        print(f"  run_id          : {err.run_id}")
        print(f"  parent_run_id   : {err.parent_run_id}")
        print(f"  start_time      : {err.start_time}")
        print(f"  error_time      : {err.error_time}")
        print(f"  tags            : {err.tags}")
        print(f"  metadata keys   : {list(err.metadata.keys())}")
        print(f"  input           : {err.input}")
        print(
            f"  state_snapshot  : {json.dumps(err.state_snapshot, default=str)[:300]}"
        )
        if err.traceback:
            print("  traceback:")
            for line in err.traceback.strip().splitlines():
                print(f"    {line}")
        if err.extra:
            print(f"  extra           : {json.dumps(err.extra, default=str)[:300]}")

    with open("trace_with_errors.json", "w", encoding="utf-8") as fh:
        json.dump(capture.to_dict(), fh, indent=2, default=str)
    print(
        f"Workflow run {trace.run_id}\n"
        f"  nodes: {len(trace.nodes)}  tools: {len(trace.tool_calls)}  "
        f"llm calls: {len(trace.llm_calls)}  errors: {len(trace.errors)}"
    )


if __name__ == "__main__":
    asyncio.run(main())
