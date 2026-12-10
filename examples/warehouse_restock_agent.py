"""A real-world warehouse restock agent, run end-to-end through the whole
forensics pipeline with a fake (scripted) LLM. No network, no API keys.

Scenario
--------
An autonomous inventory agent handles "expedite a restock" tickets:

    triage -> agent -> (tools <-> agent) -> audit -> finalize

Tools: `check_stock`, `get_supplier`, `place_purchase_order`, `notify_ops`.

Days 1..N run fine and become the baseline. Then a supplier backend is
upgraded and `check_stock` starts returning

    {"sku": ..., "on_hand": ...}            # healthy
    {"sku": ..., "quantity": ..., "unit": "cases"}   # regressed

The run still completes, the tool raises no error, and the agent happily
places an order for `quantity` while the contract promised `on_hand`. This is
failure class 4 (silent tool failure), invisible to error-only monitoring.

The pipeline exercised here
---------------------------
  1. capture (LangGraphCapture)  -> WorkflowTrace
  2. persist (SqlAlchemyStore)   -> SQLite
  3. reload                       -> round-trip assertions
  4. detect + rank               -> build_report vs the baselines
  5. freeze a regression case    -> export_case / run_decision_case

Run it:

    .venv/Scripts/python.exe examples/warehouse_restock_agent.py
"""

from __future__ import annotations

import asyncio
import shutil
import sys
from pathlib import Path
from typing import Annotated, TypedDict

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from agent_forensics import LangGraphCapture
from agent_forensics.cases import CaseExportConfig, export_case, validate_case
from agent_forensics.cases.harness import run_full_run_case
from agent_forensics.faultlab.fake_model import ScriptedChatModel
from agent_forensics.report import ReportConfig, build_report
from agent_forensics.storage import SqlAlchemyStore

SKU = "SKU-7781"


# ------------------------------------------------------------------ backends
# Deterministic stand-ins for the real warehouse services.


def _check_stock_healthy(sku: str) -> dict:
    return {"sku": sku, "on_hand": 4, "warehouse": "AMS-2"}


def _check_stock_regressed(sku: str) -> dict:
    # Supplier backend upgrade: renamed field, changed unit semantics.
    return {"sku": sku, "quantity": 4, "unit": "cases"}


def make_check_stock(regressed: bool):
    backend = _check_stock_regressed if regressed else _check_stock_healthy

    @tool
    def check_stock(sku: str) -> dict:
        """Return current on-hand stock for a SKU."""
        return backend(sku)

    return check_stock


@tool
def get_supplier(sku: str) -> dict:
    """Return the preferred supplier and lead time for a SKU."""
    return {"sku": sku, "supplier": "Acme Components", "lead_time_days": 5}


@tool
def place_purchase_order(sku: str, quantity: int, supplier: str) -> dict:
    """Place a restock purchase order. Write action."""
    return {
        "po_id": f"PO-{sku[-4:]}-{quantity:03d}",
        "sku": sku,
        "quantity": quantity,
        "supplier": supplier,
        "status": "submitted",
    }


@tool
def notify_ops(ticket_id: str, message: str) -> dict:
    """Send a status note to the on-call ops channel."""
    return {"ticket_id": ticket_id, "delivered": True, "message": message}


# ------------------------------------------------------------------ state


class RestockState(TypedDict):
    messages: Annotated[list, add_messages]
    ticket_id: str
    sku: str
    status: str
    summary: str


# ------------------------------------------------------------------ model script


def restock_script() -> list[AIMessage]:
    """Six-call trajectory: four tool rounds then a spoken summary."""
    return [
        AIMessage(
            content="Checking current stock before ordering.",
            tool_calls=[{"name": "check_stock", "args": {"sku": SKU}, "id": "r1"}],
            usage_metadata={"input_tokens": 70, "output_tokens": 16, "total_tokens": 86},
        ),
        AIMessage(
            content="Choosing the preferred supplier.",
            tool_calls=[{"name": "get_supplier", "args": {"sku": SKU}, "id": "r2"}],
            usage_metadata={"input_tokens": 140, "output_tokens": 16, "total_tokens": 156},
        ),
        AIMessage(
            content="Placing a purchase order for the shortfall.",
            tool_calls=[{
                "name": "place_purchase_order",
                "args": {"sku": SKU, "quantity": 12, "supplier": "Acme Components"},
                "id": "r3",
            }],
            usage_metadata={"input_tokens": 220, "output_tokens": 30, "total_tokens": 250},
        ),
        AIMessage(
            content="Notifying the on-call ops channel.",
            tool_calls=[{
                "name": "notify_ops",
                "args": {"ticket_id": "TCK-5510", "message": "Restock PO submitted for SKU-7781."},
                "id": "r4",
            }],
            usage_metadata={"input_tokens": 300, "output_tokens": 24, "total_tokens": 324},
        ),
        AIMessage(
            content=(
                "Restock handled for SKU-7781: ordered 12 units from Acme "
                "Components (5-day lead time); ops notified on TCK-5510."
            ),
            usage_metadata={"input_tokens": 360, "output_tokens": 40, "total_tokens": 400},
        ),
    ]


# ------------------------------------------------------------------ graph


def triage(state: RestockState) -> dict:
    text = state["messages"][-1].content if state["messages"] else ""
    return {"status": "triaged", "sku": SKU if SKU in str(text) else ""}


def audit(state: RestockState) -> dict:
    tool_results = [m for m in state["messages"] if isinstance(m, ToolMessage)]
    return {"status": "audited", "summary": f"ran {len(tool_results)} tool call(s)"}


def finalize(state: RestockState) -> dict:
    last = state["messages"][-1]
    text = last.content if isinstance(last, AIMessage) else ""
    return {"status": "closed", "summary": text if isinstance(text, str) else str(text)}


def route_after_agent(state: RestockState) -> str:
    last = state["messages"][-1]
    if isinstance(last, AIMessage) and last.tool_calls:
        return "tools"
    return "audit"


def build_graph(model, tools):
    def agent_node(state: RestockState, config) -> dict:
        return {"messages": [model.invoke(state["messages"], config=config)]}

    b = StateGraph(RestockState)
    b.add_node("triage", triage)
    b.add_node("agent", agent_node)
    b.add_node("tools", ToolNode(tools))
    b.add_node("audit", audit)
    b.add_node("finalize", finalize)

    b.add_edge(START, "triage")
    b.add_edge("triage", "agent")
    b.add_conditional_edges("agent", route_after_agent, {"tools": "tools", "audit": "audit"})
    b.add_edge("tools", "agent")
    b.add_edge("audit", "finalize")
    b.add_edge("finalize", END)
    return b.compile(checkpointer=MemorySaver())


# ------------------------------------------------------------------ run helpers


async def run_once(store, check_stock_tool, thread_id: str):
    tools = [check_stock_tool, get_supplier, place_purchase_order, notify_ops]
    model = ScriptedChatModel(responses=restock_script(), model_name="restock-planner-v2")
    graph = build_graph(model, tools)
    capture = LangGraphCapture(
        graph,
        checkpointer_config={"configurable": {"thread_id": thread_id}},
        bound_tools=tools,
    )
    trace = await capture.ainvoke(
        {
            "messages": [
                HumanMessage(content=f"Ticket TCK-5510: expedite a restock for {SKU}.")
            ],
            "ticket_id": "TCK-5510",
            "sku": "",
            "status": "open",
            "summary": "",
        },
        config={"configurable": {"thread_id": thread_id}},
    )
    store.save_trace(trace)
    return trace


def banner(title: str) -> None:
    print()
    print("=" * 78)
    print(f"  {title}")
    print("=" * 78)


def final_text(trace) -> str:
    out = trace.final_output or {}
    return out.get("summary") or ""


# ------------------------------------------------------------------ main


async def main() -> None:
    demo_dir = Path(__file__).resolve().parent / "_warehouse_demo"
    if demo_dir.exists():
        shutil.rmtree(demo_dir)
    demo_dir.mkdir(parents=True)

    db_path = demo_dir / "warehouse.db"
    store = SqlAlchemyStore(f"sqlite:///{db_path.as_posix()}")

    healthy_tool = make_check_stock(regressed=False)

    banner("1. Healthy runs become the baseline")
    baseline_ids: list[str] = []
    for i in range(3):
        t = await run_once(store, healthy_tool, thread_id=f"wh-healthy-{i}")
        baseline_ids.append(str(t.run_id))
        print(f"  run {i}: {t.run_id}  nodes={len(t.nodes)} tools={len(t.tool_calls)} "
              f"llms={len(t.llm_calls)}")
    print(f"  stock output : {healthy_tool.invoke({'sku': SKU})}")

    banner("2. The regression ships (silent tool drift)")
    regressed_tool = make_check_stock(regressed=True)  # the backend lies quietly
    faulty = await run_once(store, regressed_tool, thread_id="wh-faulty")
    print(f"  run_id       : {faulty.run_id}")
    print(f"  completed    : {faulty.completed}  failed={faulty.failed}  "
          f"had_error={faulty.had_error}")
    print(f"  stock output : {regressed_tool.invoke({'sku': SKU})}")
    print(f"  final answer : {final_text(faulty)!r}")
    print("  The run succeeds. Nothing raised. The contract silently changed.")

    banner("3. Reload from SQLite (round-trip)")
    loaded = store.load(faulty.run_id)
    assert loaded.run_id == faulty.run_id
    assert len(loaded.tool_calls) == len(faulty.tool_calls)
    assert len(loaded.llm_calls) == len(faulty.llm_calls)
    print(f"  reloaded     : {loaded.run_id}  tools={len(loaded.tool_calls)}")

    banner("4. Ranked report against the baselines")
    report = build_report(
        faulty.run_id,
        store,
        config=ReportConfig(),
        baseline=baseline_ids,
    )
    cov = report.coverage
    print(f"  coverage     : {cov.coverage_percent:.0f}% decisive "
          f"({cov.found_count} found, {cov.clean_count} clean, {cov.total_count} total)")
    for row in cov.rows:
        print(f"    {row.detector:16s} {row.status:10s} {row.detail}")
    print()
    print(f"  hypotheses   : {len(report.hypotheses)} "
          f"(confirmed={len(report.confirmed_hypotheses)}, "
          f"suspected={len(report.suspected_hypotheses)})")
    for h in report.hypotheses[:3]:
        print(f"    rank {h.rank}: [{h.status.value}] {h.title}")
        print(f"             category={h.category}  why: {h.rank_reason}")

    linked = {
        f.rule_id for h in report.hypotheses for f in h.linked_findings
    }
    top = report.hypotheses[0] if report.hypotheses else None
    assert top is not None, "report produced no hypotheses"
    assert any(r.startswith("tool_drift") for r in linked), (
        f"expected a tool_drift finding in the report, got {sorted(linked)}"
    )
    print()
    print("  -> tool_drift finding is linked into the ranked report; "
          f"rules present: {sorted(r for r in linked if r.startswith('tool_drift'))}")

    banner("5. Freeze the failure as a replayable regression case")
    case_dir = export_case(
        faulty.run_id,
        store,
        report,
        config=CaseExportConfig(scrub_enabled=False),
        mode="full-run",
        out_dir=str(demo_dir / "cases"),
        no_scrub_confirm=True,
    )
    ok, errors = validate_case(case_dir)
    print(f"  case dir     : {case_dir}")
    print(f"  validate     : {'ok' if ok else errors}")

    banner("6. Replay the frozen run")
    healthy_rerun = await run_once(store, healthy_tool, thread_id="wh-replay")
    regressed_rerun = await run_once(store, regressed_tool, thread_id="wh-replay-regressed")

    def good_adapter(initial_input, config, tool_stub):
        # Replays the healthy tool backend: no drift, no finding.
        return healthy_rerun

    def bad_adapter(initial_input, config, tool_stub):
        # Replays with the regressed tool backend still in place.
        return regressed_rerun

    good = run_full_run_case(case_dir, good_adapter)
    bad = run_full_run_case(case_dir, bad_adapter)
    print(f"  harness (good backend) : {'PASS' if good.passed else 'FAIL'}")
    print(f"  harness (bad backend)  : {'PASS' if bad.passed else 'FAIL'}")

    # The full-run harness evaluates response-level assertions only; the
    # decisive check for this fault is the profile drift itself, so assert it
    # directly on the replayed traces.
    from agent_forensics.analysis.tool_drift import detect_tool_output_drift
    from agent_forensics.analysis.tool_profiles import learn_tool_profiles

    profiles = learn_tool_profiles([store.load(i) for i in baseline_ids])
    profile_bundle = detect_tool_output_drift(regressed_rerun, profiles)
    drift_rules = {
        f.rule_id for f in profile_bundle.findings
        if f.status.value in ("CONFIRMED", "SUSPECTED")
    }
    print(f"  drift on replay(bad)   : {sorted(drift_rules)}")
    assert drift_rules, "replayed regressed run produced no tool_drift finding"
    healthy_bundle = detect_tool_output_drift(healthy_rerun, profiles)
    healthy_hard = [
        f for f in healthy_bundle.findings
        if f.status.value in ("CONFIRMED", "SUSPECTED")
    ]
    assert not healthy_hard, (
        f"replayed healthy run unexpectedly produced hard drift findings: "
        f"{[(f.rule_id, f.status.value) for f in healthy_hard]}"
    )
    print("  -> regressed replay flags drift; healthy replay is clean")

    banner("7. Database contents")
    stats = store.stats()
    print(f"  stats        : {stats}")

    banner("Done")
    print(f"  database     : {db_path}")
    print(f"  baselines    : {', '.join(baseline_ids)}")
    print(f"  faulty run   : {faulty.run_id}")
    print("  Full pipeline exercised: capture -> persist -> reload -> "
          "detect/rank -> case.")


if __name__ == "__main__":
    asyncio.run(main())
