"""A non-trivial LangGraph agent recorded end-to-end into SQLite.

Scenario: a support agent resolves a refund request with four tools and a
multi-step tool loop. One healthy run is recorded, then one run reproduces a
silent regression (the model returns an empty final answer). Both traces go
through capture -> SQLAlchemy -> detectors -> ranked report.

Deterministic: scripted model, no network or API keys.

    python examples/complex_support_agent.py
"""

from __future__ import annotations

import operator
import re
import sys
from pathlib import Path

# Make the example runnable without installing the package.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from typing import Annotated, TypedDict

from agent_forensics import LangGraphCapture
from agent_forensics.analysis import detect_llm_response_anomalies
from agent_forensics.faultlab.fake_model import ScriptedChatModel
from agent_forensics.faultlab.injectors import InjectedModel
from agent_forensics.report import ReportConfig, build_report
from agent_forensics.storage import SqlAlchemyStore, compute_graph_id


# --------------------------------------------------------------------- tools
# Deterministic stand-ins for real backends.


CUSTOMERS = {
    "C-1042": {"name": "Ada Lovelace", "tier": "gold", "region": "EU"},
    "C-2077": {"name": "Grace Hopper", "tier": "silver", "region": "US"},
}

ORDERS = {
    "C-1042": [
        {"order_id": "O-9001", "item": "Mechanical keyboard", "amount": 89.00,
         "status": "delivered", "damaged": True},
        {"order_id": "O-9002", "item": "USB-C cable", "amount": 12.50,
         "status": "delivered", "damaged": False},
    ],
    "C-2077": [
        {"order_id": "O-9101", "item": "Monitor arm", "amount": 45.00,
         "status": "delivered", "damaged": False},
    ],
}


@tool
def lookup_customer(customer_id: str) -> dict:
    """Look up a customer profile by id."""
    profile = CUSTOMERS.get(customer_id)
    if profile is None:
        return {"error": "customer_not_found", "customer_id": customer_id}
    return {"customer_id": customer_id, **profile}


@tool
def list_orders(customer_id: str) -> dict:
    """List a customer's orders."""
    return {"customer_id": customer_id, "orders": ORDERS.get(customer_id, [])}


@tool
def refund_policy(tier: str, amount: float) -> dict:
    """Check whether a refund is allowed for a tier and amount."""
    limit = 50.0 if tier == "silver" else 200.0
    return {
        "tier": tier,
        "amount": amount,
        "limit": limit,
        "requires_manager": amount > limit,
    }


@tool
def issue_refund(order_id: str, amount: float, reason: str) -> dict:
    """Issue a refund for one order."""
    return {
        "order_id": order_id,
        "amount": amount,
        "reason": reason,
        "status": "refunded",
        "eta_days": 3,
    }


TOOLS = [lookup_customer, list_orders, refund_policy, issue_refund]


# --------------------------------------------------------------------- state


class SupportState(TypedDict):
    messages: Annotated[list, add_messages]
    customer_id: str
    findings: Annotated[list[str], operator.add]
    status: str
    resolution: str


# --------------------------------------------------------------------- model scripts


def healthy_script() -> list[AIMessage]:
    """Four tool rounds followed by a final answer."""
    return [
        AIMessage(
            content="Looking up the customer profile.",
            tool_calls=[{
                "name": "lookup_customer",
                "args": {"customer_id": "C-1042"},
                "id": "call-1",
            }],
            usage_metadata={"input_tokens": 80, "output_tokens": 18, "total_tokens": 98},
        ),
        AIMessage(
            content="Checking the customer's orders.",
            tool_calls=[{
                "name": "list_orders",
                "args": {"customer_id": "C-1042"},
                "id": "call-2",
            }],
            usage_metadata={"input_tokens": 160, "output_tokens": 20, "total_tokens": 180},
        ),
        AIMessage(
            content="Checking whether EU gold tier allows this refund.",
            tool_calls=[{
                "name": "refund_policy",
                "args": {"tier": "gold", "amount": 89.0},
                "id": "call-3",
            }],
            usage_metadata={"input_tokens": 240, "output_tokens": 22, "total_tokens": 262},
        ),
        AIMessage(
            content="The policy allows it. Issuing the refund.",
            tool_calls=[{
                "name": "issue_refund",
                "args": {
                    "order_id": "O-9001",
                    "amount": 89.0,
                    "reason": "item arrived damaged",
                },
                "id": "call-4",
            }],
            usage_metadata={"input_tokens": 320, "output_tokens": 28, "total_tokens": 348},
        ),
        AIMessage(
            content=(
                "Refund O-9001 for 89.00 USD has been issued for the damaged "
                "mechanical keyboard. It should appear within 3 business days."
            ),
            usage_metadata={"input_tokens": 400, "output_tokens": 34, "total_tokens": 434},
        ),
    ]


def blank_final_answer(msg: AIMessage) -> AIMessage:
    """Regression: blank terminal text, leave tool-calling turns untouched."""
    has_calls = bool(getattr(msg, "tool_calls", None))
    content = msg.content if isinstance(msg.content, str) else ""
    if has_calls or not content.strip():
        return msg
    return AIMessage(content="", tool_calls=[], usage_metadata=msg.usage_metadata)


# --------------------------------------------------------------------- graph


def triage(state: SupportState) -> dict:
    text = state["messages"][-1].content if state["messages"] else ""
    match = re.search(r"C-\d{4}", text)
    customer_id = match.group(0) if match else ""
    return {
        "customer_id": customer_id,
        "status": "triaged",
        "findings": [f"classified refund request for {customer_id or 'unknown'}"],
    }


def verify(state: SupportState) -> dict:
    tool_results = [m for m in state["messages"] if isinstance(m, ToolMessage)]
    errors = [
        m.content for m in tool_results
        if isinstance(m.content, dict) and "error" in m.content
    ]
    return {
        "status": "verified" if not errors else "needs_attention",
        "findings": [
            f"verified {len(tool_results)} tool result(s)"
            + (f"; {len(errors)} error(s)" if errors else "")
        ],
    }


def finalize(state: SupportState) -> dict:
    last = state["messages"][-1]
    resolution = last.content if isinstance(last, AIMessage) else ""
    return {
        "status": "resolved",
        "resolution": resolution if isinstance(resolution, str) else str(resolution),
    }


def route_after_agent(state: SupportState) -> str:
    last = state["messages"][-1]
    if isinstance(last, AIMessage) and last.tool_calls:
        return "tools"
    return "verify"


def build_graph(model):
    def agent_node(state: SupportState, config) -> dict:
        response = model.invoke(state["messages"], config=config)
        return {"messages": [response]}

    builder = StateGraph(SupportState)
    builder.add_node("triage", triage)
    builder.add_node("agent", agent_node)
    builder.add_node("tools", ToolNode(TOOLS))
    builder.add_node("verify", verify)
    builder.add_node("finalize", finalize)

    builder.add_edge(START, "triage")
    builder.add_edge("triage", "agent")
    builder.add_conditional_edges(
        "agent", route_after_agent, {"tools": "tools", "verify": "verify"}
    )
    builder.add_edge("tools", "agent")
    builder.add_edge("verify", "finalize")
    builder.add_edge("finalize", END)

    return builder.compile(checkpointer=MemorySaver())


# --------------------------------------------------------------------- run


async def run_agent(model, thread_id: str):
    graph = build_graph(model)
    capture = LangGraphCapture(
        graph,
        checkpointer_config={"configurable": {"thread_id": thread_id}},
    )
    return await capture.ainvoke(
        {
            "messages": [
                HumanMessage(
                    content=(
                        "Customer C-1042 says their mechanical keyboard arrived "
                        "damaged and wants a refund."
                    )
                )
            ],
            "customer_id": "",
            "findings": [],
            "status": "new",
            "resolution": "",
        },
        config={"configurable": {"thread_id": thread_id}},
    )


def banner(title: str) -> None:
    print()
    print("=" * 78)
    print(f"  {title}")
    print("=" * 78)
    print()


def final_text(trace) -> str:
    """Read the terminal assistant text from a live or persisted trace."""
    messages = (trace.final_output or {}).get("messages") or []
    if not messages:
        return ""
    last = messages[-1]
    if isinstance(last, dict):
        return last.get("content", "")
    return getattr(last, "content", "")


async def main() -> None:
    import shutil

    demo_dir = Path(__file__).resolve().parent / "_complex_demo"
    if demo_dir.exists():
        shutil.rmtree(demo_dir)
    demo_dir.mkdir(parents=True)

    db_path = demo_dir / "agent_forensics.db"
    store = SqlAlchemyStore(f"sqlite:///{db_path.as_posix()}")

    banner("1. Healthy run — complex graph, four tools, five model calls")
    healthy = await run_agent(
        ScriptedChatModel(responses=healthy_script(), model_name="scripted-gold-v1"),
        thread_id="complex-healthy",
    )
    store.save_trace(healthy)

    print(f"  run_id       : {healthy.run_id}")
    print(f"  completed    : {healthy.completed}")
    print(f"  nodes        : {len(healthy.nodes)}")
    print(f"  tool_calls   : {len(healthy.tool_calls)}")
    print(f"  llm_calls    : {len(healthy.llm_calls)}")
    print(f"  state steps  : {len(healthy.state_history)}")
    print(f"  final answer : {final_text(healthy)!r}")

    banner("2. Reload the same run from SQLite")
    loaded = store.load(healthy.run_id)
    assert loaded.run_id == healthy.run_id
    assert loaded.completed and not loaded.failed and not loaded.had_error
    assert len(loaded.tool_calls) == 4
    assert len(loaded.llm_calls) == 5
    assert final_text(loaded).startswith("Refund O-9001")
    print(f"  reloaded     : {loaded.run_id}")
    print(f"  graph_id     : {compute_graph_id(loaded.graph_topology)}")
    print("  round-trip assertions passed")

    banner("3. Detectors on the healthy run (no confirmed findings)")
    bundle = detect_llm_response_anomalies(loaded)
    statuses = {}
    for finding in bundle.findings:
        statuses[finding.status.value] = statuses.get(finding.status.value, 0) + 1
    print(f"  findings     : {len(bundle.findings)} {statuses}")
    print(f"  ruled_out    : {len(bundle.ruled_out)}")
    assert statuses.get("CONFIRMED", 0) == 0

    banner("4. Faulty run — silent empty final answer")
    faulty_model = InjectedModel(
        base=ScriptedChatModel(
            responses=healthy_script(), model_name="scripted-gold-v1"
        ),
        prompt_hooks=[],
        response_hooks=[blank_final_answer],
    )
    faulty = await run_agent(faulty_model, thread_id="complex-faulty")
    store.save_trace(faulty)

    print(f"  run_id       : {faulty.run_id}")
    print(f"  completed    : {faulty.completed}  had_error: {faulty.had_error}")
    print(f"  final answer : {final_text(faulty)!r}")

    banner("5. Ranked report with the healthy run as baseline")
    report = build_report(
        faulty.run_id,
        store,
        config=ReportConfig(),
        baseline=[healthy.run_id],
    )
    print(f"  coverage     : {report.coverage.coverage_percent:.0f}% decisive "
          f"({report.coverage.found_count} found, "
          f"{report.coverage.clean_count} clean, "
          f"{report.coverage.total_count} total)")
    for row in report.coverage.rows:
        print(f"    {row.detector:16s} {row.status:10s} {row.detail}")
    print()
    print(f"  hypotheses   : {len(report.hypotheses)}")
    if report.hypotheses:
        top = report.hypotheses[0]
        print(f"    rank 1     : {top.title}")
        print(f"    category   : {top.category}")
        print(f"    status     : {top.status.value}")
        print(f"    why ranked : {top.rank_reason}")
    assert report.hypotheses, "report produced no hypotheses for the faulty run"

    linked_rules = {
        finding.rule_id
        for hypothesis in report.hypotheses
        for finding in hypothesis.linked_findings
    }
    assert "empty_response" in linked_rules, "empty-response finding missing from report"
    print("  empty_response finding is linked into the ranked report")

    top_rules = {f.rule_id for f in report.hypotheses[0].linked_findings}
    assert "empty_response" in top_rules, (
        "rank 1 hypothesis should be the injected empty-response fault, "
        f"got {report.hypotheses[0].title!r}"
    )
    print("  rank 1 hypothesis is anchored on the empty_response finding")

    banner("6. Database contents")
    runs = store.list_runs()
    print(f"  runs in DB   : {len(runs)}")
    for r in runs:
        print(f"    {r.run_id}  nodes={len(r.nodes)}  tools={len(r.tool_calls)}  "
              f"llms={len(r.llm_calls)}")
    stats = store.stats()
    print(f"  table stats  : {stats}")

    banner("Done")
    print(f"  database     : {db_path}")
    print("  healthy run  :", healthy.run_id)
    print("  faulty run   :", faulty.run_id)
    print("  both traces were captured, persisted, reloaded, and analyzed.")


if __name__ == "__main__":
    import asyncio

    asyncio.run(main())
