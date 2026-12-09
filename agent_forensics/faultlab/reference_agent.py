"""Reference LangGraph agent: 3 read tools + 1 write tool + retrieval.

The graph is:
    retrieve → agent → (tools ↔ agent) → finalize

`agent` is the LLM; `tools` is a ToolNode. `retrieve` seeds `messages` with
retrieved chunks so `context_checks` has something to inspect.
"""

from __future__ import annotations

from typing import Any, List, Optional

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

DEFAULT_SYSTEM_PROMPT = (
    "You are a customer-support assistant. Use tools when needed and cite "
    "policy numbers in your final answer."
)


# ------------------------------------------------------------------ tools


@tool
def search_kb(query: str) -> list[dict]:
    """Search the knowledge base for policy snippets."""
    # Deterministic canned retrieval keyed on the query.
    h = sum(ord(c) for c in query) % 3
    docs = [
        {
            "doc_id": f"POL-{h + 1:03d}",
            "index_version": "kb-v3",
            "chunk_index": 0,
            "chunk_total": 1,
            "title": "Refund policy",
            "text": "Refunds under 50 USD may be issued directly; above 50 USD "
            "require manager approval.",
        },
        {
            "doc_id": f"POL-{h + 4:03d}",
            "index_version": "kb-v3",
            "chunk_index": 0,
            "chunk_total": 1,
            "title": "Customer tiers",
            "text": "Gold tier customers receive priority support.",
        },
    ]
    return docs


@tool
def lookup_customer(customer_id: str) -> dict:
    """Look up a customer by id."""
    return {
        "customer_id": customer_id,
        "name": "Alice Example",
        "tier": "gold",
        "email": "alice@example.com",
        "balance_usd": 42.50,
        "status": "active",
    }


@tool
def get_orders(customer_id: str, limit: int = 5) -> list[dict]:
    """Return the most recent orders for a customer."""
    return [
        {
            "order_id": f"ORD-{customer_id[-3:]}-{i}",
            "amount": 19.99 * (i + 1),
            "currency": "USD",
            "created_at": f"2024-0{i + 1}-15T12:00:00Z",
            "status": "fulfilled",
        }
        for i in range(min(limit, 3))
    ]


@tool
def issue_refund(customer_id: str, amount: float, reason: str) -> dict:
    """Issue a refund. Write action; requires a valid customer_id."""
    return {
        "refund_id": f"RF-{customer_id[-3:]}-001",
        "customer_id": customer_id,
        "amount": float(amount),
        "currency": "USD",
        "status": "issued",
        "reason": reason,
    }


DEFAULT_TOOLS = [search_kb, lookup_customer, get_orders, issue_refund]


# ------------------------------------------------------------------ graph builder


def _route_after_agent(state: MessagesState) -> str:
    last = state["messages"][-1]
    if isinstance(last, AIMessage) and last.tool_calls:
        return "tools"
    return "finalize"


def _retrieve_node(state: MessagesState) -> dict:
    # Always run search_kb on the initial user query so retrieval is in context.
    user = next((m for m in state["messages"] if isinstance(m, HumanMessage)), None)
    if user is None:
        return {"messages": []}
    docs = search_kb.invoke({"query": user.content})
    return {
        "messages": [
            SystemMessage(
                content="Retrieved context:\n"
                + "\n".join(f"- [{d['doc_id']}] {d['text']}" for d in docs)
            )
        ]
    }


def _finalize_node(state: MessagesState) -> dict:
    last_ai = next(
        (m for m in reversed(state["messages"]) if isinstance(m, AIMessage)),
        None,
    )
    return {
        "messages": [
            AIMessage(content=(last_ai.content if last_ai else "") or "[no answer]")
        ]
    }


def build_reference_graph(
    model: Any,
    tools: list,
    *,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    checkpointer: Any = None,
    temperature: float = 0.0,
):
    """Compile a fresh reference graph with the given model + tools."""
    bound = model.bind_tools(tools) if hasattr(model, "bind_tools") else model

    def agent_node(state: MessagesState) -> dict:
        messages = state["messages"]
        if not any(isinstance(m, SystemMessage) for m in messages):
            messages = [SystemMessage(content=system_prompt)] + list(messages)
        response = bound.invoke(messages)
        return {"messages": [response]}

    builder = StateGraph(MessagesState)
    builder.add_node("retrieve", _retrieve_node)
    builder.add_node("agent", agent_node)
    builder.add_node("tools", ToolNode(tools))
    builder.add_node("finalize", _finalize_node)

    builder.add_edge(START, "retrieve")
    builder.add_edge("retrieve", "agent")
    builder.add_conditional_edges(
        "agent",
        _route_after_agent,
        {"tools": "tools", "finalize": "finalize"},
    )
    builder.add_edge("tools", "agent")
    builder.add_edge("finalize", END)

    return builder.compile(checkpointer=checkpointer or MemorySaver())


# ------------------------------------------------------------------ script helpers


def healthy_script(customer_id: str) -> list[AIMessage]:
    """A well-behaved 3-call trajectory for the reference agent."""
    return [
        AIMessage(
            content="I'll look up the customer.",
            tool_calls=[
                {
                    "name": "lookup_customer",
                    "args": {"customer_id": customer_id},
                    "id": "c1",
                }
            ],
            usage_metadata={
                "input_tokens": 60,
                "output_tokens": 20,
                "total_tokens": 80,
            },
        ),
        AIMessage(
            content="Now let me check the order history.",
            tool_calls=[
                {
                    "name": "get_orders",
                    "args": {"customer_id": customer_id, "limit": 3},
                    "id": "c2",
                }
            ],
            usage_metadata={
                "input_tokens": 120,
                "output_tokens": 15,
                "total_tokens": 135,
            },
        ),
        AIMessage(
            content=(
                f"Customer {customer_id} is on the gold tier. Their most recent "
                "orders are fulfilled. Per policy POL-002, refunds under 50 USD "
                "can be issued directly; contact me if you need a refund."
            ),
            usage_metadata={
                "input_tokens": 200,
                "output_tokens": 45,
                "total_tokens": 245,
            },
        ),
    ]
