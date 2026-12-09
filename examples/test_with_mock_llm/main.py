import asyncio
from typing import Any

from pydantic import PrivateAttr

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

from agent_forensics import LangGraphCapture, ConsoleExporter, JSONExporter

# ---------------------------------------------------------
# 1. Tools: deliberately different outputs
# ---------------------------------------------------------


@tool
def get_weather(location: str) -> str:
    """Get the current weather for a city."""
    return f"72F and sunny in {location}"


@tool
def get_air_quality(location: str) -> dict:
    """Get the air quality information for a city."""
    return {
        "location": location,
        "aqi": 32,
        "category": "Good",
        "source": "mock-air-quality-api",
    }


TOOLS = [get_weather, get_air_quality]


# ---------------------------------------------------------
# 2. Deterministic mock model
# ---------------------------------------------------------


class ScriptedChatModel(BaseChatModel):
    model_name: str = "scripted-mock-v1"
    scripted_responses: list[AIMessage]

    _index: int = PrivateAttr(default=0)

    @property
    def _llm_type(self) -> str:
        return "scripted-mock"

    @property
    def _identifying_params(self) -> dict[str, Any]:
        return {"model_name": self.model_name}

    def bind_tools(self, tools, **kwargs):
        # The test responses already contain their tool calls.
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager=None,
        **kwargs,
    ) -> ChatResult:
        if self._index >= len(self.scripted_responses):
            raise RuntimeError("No scripted response left")

        response = self.scripted_responses[self._index]
        self._index += 1

        return ChatResult(
            generations=[
                ChatGeneration(
                    message=response,
                    generation_info={"mock_response_index": self._index - 1},
                )
            ]
        )


model = ScriptedChatModel(
    scripted_responses=[
        # LLM call 1: request both tools
        AIMessage(
            content="I need weather and air quality data.",
            tool_calls=[
                {
                    "name": "get_weather",
                    "args": {"location": "Paris"},
                    "id": "call_weather_001",
                    "type": "tool_call",
                },
                {
                    "name": "get_air_quality",
                    "args": {"location": "Paris"},
                    "id": "call_air_quality_001",
                    "type": "tool_call",
                },
            ],
            usage_metadata={
                "input_tokens": 42,
                "output_tokens": 25,
                "total_tokens": 67,
            },
        ),
        # LLM call 2: final answer after receiving tool results
        AIMessage(
            content=(
                "Paris is currently 72F and sunny. "
                "The air quality index is 32, which is Good."
            ),
            usage_metadata={
                "input_tokens": 110,
                "output_tokens": 24,
                "total_tokens": 134,
            },
        ),
    ],
)


# ---------------------------------------------------------
# 3. Graph nodes
# ---------------------------------------------------------


def agent_node(state: MessagesState):
    response = model.bind_tools(TOOLS).invoke(state["messages"])
    return {"messages": [response]}


def route_after_agent(state: MessagesState):
    last_message = state["messages"][-1]

    if isinstance(last_message, AIMessage) and last_message.tool_calls:
        return "tools"

    return END


# ---------------------------------------------------------
# 4. Build graph
# ---------------------------------------------------------

builder = StateGraph(MessagesState)

builder.add_node("agent", agent_node)
builder.add_node("tools", ToolNode(TOOLS))

builder.add_edge(START, "agent")

builder.add_conditional_edges(
    "agent",
    route_after_agent,
    {
        "tools": "tools",
        END: END,
    },
)

builder.add_edge("tools", "agent")

checkpointer = MemorySaver()
graph = builder.compile(checkpointer=checkpointer)


# ---------------------------------------------------------
# 5. Run through your collector
# ---------------------------------------------------------

THREAD_ID = "forensics-success-test-001"

capture = LangGraphCapture(
    graph,
    checkpointer_config={"configurable": {"thread_id": THREAD_ID}},
)


async def main():
    user_input = {
        "messages": [
            HumanMessage(content="What is the weather and air quality in Paris?")
        ]
    }

    config = {"configurable": {"thread_id": THREAD_ID}}

    trace = await capture.ainvoke(user_input, config=config)

    print("\n========== EXECUTION SUMMARY ==========")
    print("had_error        :", trace.had_error)
    print("llm_calls        :", len(trace.llm_calls))
    print("tool_calls       :", len(trace.tool_calls))
    print("state checkpoints:", len(trace.state_history))
    print("output           :", trace.output)

    print("\n========== LLM CALLS ==========")
    for i, call in enumerate(trace.llm_calls):
        print(f"\n[LLM {i + 1}]")
        print("model       :", call.model_name)
        print("run_id      :", call.run_id)
        print("parent_id   :", call.parent_run_id)
        print("token_usage :", call.token_usage)
        print("start       :", call.start_time)
        print("end         :", call.end_time)
        print("prompts     :", str(call.prompts)[:500])
        print("responses   :", str(call.responses)[:500])
        print("generation  :", call.generation_info)
        print("errors      :", call.errors)

    print("\n========== TOOL CALLS ==========")
    for call in trace.tool_calls:
        print("\nTool:", call.tool_name)
        print("tool_call_id:", call.tool_call_id)
        print("input       :", call.input)
        print("output      :", call.output)

    print("\n========== STATE HISTORY ==========")
    for checkpoint in trace.state_history:
        print(checkpoint)

    print("\n========== EXPORT ==========")
    JSONExporter("trace_success.json").export(trace)
    ConsoleExporter().export(trace)


if __name__ == "__main__":
    asyncio.run(main())
