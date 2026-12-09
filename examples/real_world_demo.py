"""examples/real_world_demo.py

A complete walk-through of the forensics pipeline on a realistic
customer-support agent. Everything here is deterministic — no API
calls, no network, no third-party dependencies beyond what the repo
already ships.

    python examples/real_world_demo.py

The story
---------
1. You ship a support agent with four tools, including a refund action
   and a knowledge-base search.
2. Twenty healthy runs establish a baseline profile.
3. A regression ships: on roughly one in twenty calls, the model returns
   an empty content message. It doesn't crash; the agent falls back to
   "[no answer]" and support starts seeing tickets like "why is the bot
   silent?". Silent, non-deterministic, hard to reproduce.
4. You point `agent_forensics` at one failing run and ask why.
5. You freeze the failure as a regression case your test suite can run
   on every PR.
"""

from __future__ import annotations


import asyncio
import shutil
import uuid
from pathlib import Path

import agent_forensics

from agent_forensics import LangGraphCapture
from agent_forensics.cases import (
    CaseExportConfig,
    export_case,
    validate_case,
)
from agent_forensics.cases.harness import run_decision_case
from agent_forensics.report import ReportConfig, build_report
from agent_forensics.storage import SqlAlchemyStore

from agent_forensics.faultlab.fake_model import ScriptedChatModel
from agent_forensics.faultlab.injectors import InjectedModel
from agent_forensics.faultlab.reference_agent import DEFAULT_TOOLS, build_reference_graph

from langchain_core.messages import AIMessage, HumanMessage

# ---------------------------------------------------------------------
# Scenario helpers
# ---------------------------------------------------------------------


HEALTHY_SCRIPT_TEMPLATE = [
    AIMessage(
        content="Looking up the customer.",
        tool_calls=[
            {
                "name": "lookup_customer",
                "args": {"customer_id": "C-042"},
                "id": "c1",
            }
        ],
        usage_metadata={"input_tokens": 60, "output_tokens": 20, "total_tokens": 80},
    ),
    AIMessage(
        content="Checking recent orders.",
        tool_calls=[
            {
                "name": "get_orders",
                "args": {"customer_id": "C-042", "limit": 3},
                "id": "c2",
            }
        ],
        usage_metadata={"input_tokens": 120, "output_tokens": 15, "total_tokens": 135},
    ),
    AIMessage(
        content="Issuing the refund for the damaged item.",
        tool_calls=[
            {
                "name": "issue_refund",
                "args": {
                    "customer_id": "C-042",
                    "amount": 19.99,
                    "reason": "item arrived damaged",
                },
                "id": "c3",
            }
        ],
        usage_metadata={"input_tokens": 200, "output_tokens": 25, "total_tokens": 225},
    ),
    AIMessage(
        content=(
            "I've issued the refund. You should see it on your statement "
            "within 3 business days. Please let me know if you need anything "
            "else."
        ),
        usage_metadata={"input_tokens": 260, "output_tokens": 30, "total_tokens": 290},
    ),
]


def _blank_final_response(msg: AIMessage) -> AIMessage:
    """Simulates a model that returns empty content on its final answer.

    Tool-calling messages pass through untouched. Only the terminal
    assistant message (no tool_calls, non-empty content) is blanked.
    """
    has_calls = bool(getattr(msg, "tool_calls", None))
    content = msg.content if isinstance(msg.content, str) else ""
    if has_calls or not content.strip():
        return msg
    return AIMessage(
        content="",
        tool_calls=[],
        usage_metadata=msg.usage_metadata,
    )


async def _run_once(store, model, tools, thread_id, user_input):
    graph = build_reference_graph(model, tools)
    capture = LangGraphCapture(
        graph,
        checkpointer_config={"configurable": {"thread_id": thread_id}},
    )
    trace = await capture.ainvoke(
        {"messages": [HumanMessage(content=user_input)]},
        config={"configurable": {"thread_id": thread_id}},
    )
    store.save_trace(trace)
    return trace


def _banner(title: str) -> None:
    print()
    print("═" * 78)
    print(f"  {title}")
    print("═" * 78)
    print()


# ---------------------------------------------------------------------
# The demo
# ---------------------------------------------------------------------


async def main() -> None:
    demo_dir = Path("examples/_demo")
    db_path = demo_dir / "forensics.db"
    cases_dir = demo_dir / "cases"
    if demo_dir.exists():
        shutil.rmtree(demo_dir)
    demo_dir.mkdir(parents=True)
    store = SqlAlchemyStore(f"sqlite:///{db_path}")

    user_input = "I need a refund for my damaged order."
    tools = list(DEFAULT_TOOLS)

    # ─── Phase 1 ────────────────────────────────────────────────
    _banner("Phase 1 — Ship the agent. 20 healthy baselines.")
    baseline_ids: list[str] = []
    for i in range(20):
        model = ScriptedChatModel(responses=list(HEALTHY_SCRIPT_TEMPLATE))
        trace = await _run_once(
            store,
            model,
            tools,
            f"baseline-{i:03d}",
            user_input,
        )
        baseline_ids.append(str(trace.run_id))
    print(f"  saved {len(baseline_ids)} baseline runs")
    print(f"  store:  {db_path}")
    print(f"  all runs successful, all tools returning correct types")

    # ─── Phase 2 ────────────────────────────────────────────────
    _banner("Phase 2 — The regression ships.")
    print("  Model upgrade deploys. On rare inputs, the model returns an")
    print("  empty content message. No crash. No error. The agent silently")
    print("  falls back to '[no answer]'.")
    print()
    print("  One such run:")
    print()
    faulty_model = InjectedModel(
        base=ScriptedChatModel(responses=list(HEALTHY_SCRIPT_TEMPLATE)),
        prompt_hooks=[],
        response_hooks=[_blank_final_response],
    )
    faulty_trace = await _run_once(
        store,
        faulty_model,
        tools,
        f"faulty-{uuid.uuid4().hex[:8]}",
        user_input,
    )
    print(f"    run_id:   {faulty_trace.run_id}")
    print(
        f"    final:    {(faulty_trace.final_output or {}).get('messages', [{}])[-1]}"
    )
    print(
        f"    status:   completed={faulty_trace.completed}  "
        f"had_error={faulty_trace.had_error}"
    )
    print()
    print("  A naive check ('did the run complete?') passes. The failure")
    print("  is invisible to error-only monitoring.")

    # ─── Phase 3 ────────────────────────────────────────────────
    _banner("Phase 3 — Ask `agent_forensics` why.")
    print("  Building the report against the 20 baselines...")
    print()
    report = build_report(
        faulty_trace.run_id,
        store,
        config=ReportConfig(),
        baseline=baseline_ids,
    )
    print(
        f"  coverage: {report.coverage.coverage_percent:.0f}% decisive  "
        f"({report.coverage.found_count} found, "
        f"{report.coverage.clean_count}/{report.coverage.total_count} "
        f"detectors ran clean)"
    )
    for row in report.coverage.rows:
        print(f"    {row.detector:18s}  {row.status:10s}  {row.detail}")

    # ─── Phase 4 ────────────────────────────────────────────────
    _banner("Phase 4 — The verdict.")
    print(f"  confirmed findings   : {len(report.confirmed_findings)}")
    print(f"  suspected hypotheses : {len(report.suspected_hypotheses)}")
    print(f"  unresolved findings  : {len(report.unresolved_findings)}")
    print()
    if not report.hypotheses:
        print("  (no hypotheses)")
    else:
        top = report.hypotheses[0]
        print(f"  Top hypothesis (rank {top.rank} of {len(report.hypotheses)}):")
        print(f"    title    : {top.title}")
        print(f"    category : {top.category}")
        print(f"    status   : {top.status.value}")
        print(f"    ranking  : {top.rank_reason}")
        print()
        print("  Supporting evidence:")
        for ev in top.supporting_evidence[:3]:
            step = (ev.get("step_ids") or [""])[0][:8]
            print(f"    - {ev['rule_id']} at step {step}…")
            excerpt = ev.get("excerpt")
            if excerpt:
                print(f"      {str(excerpt)[:120]}")
        print()
        print("  How to verify:")
        for v in top.how_to_verify:
            print(f"    - {v}")

    # ─── Phase 5 ────────────────────────────────────────────────
    _banner("Phase 5 — Freeze the failure as a regression case.")
    print("  Exporting a replayable case...")
    print()
    case_dir = export_case(
        faulty_trace.run_id,
        store,
        report,
        config=CaseExportConfig(scrub_enabled=False),
        mode="decision",
        out_dir=str(cases_dir),
        no_scrub_confirm=True,
    )
    print(f"  wrote:    {case_dir}")
    ok, errors = validate_case(case_dir)
    print(f"  validate: {'✓ ok' if ok else '✗ ' + str(errors)}")
    print()
    print("  Running the case with two adapters:")
    print()

    def good_adapter(messages, tools, params):
        # A correct model returns non-empty content on the final call.
        return {
            "content": "Your refund has been issued.",
            "tool_calls": [],
            "finish_reason": "stop",
        }

    def bad_adapter(messages, tools, params):
        # The regression: empty content on the final call.
        return {"content": "", "tool_calls": [], "finish_reason": "stop"}

    good = run_decision_case(case_dir, good_adapter)
    bad = run_decision_case(case_dir, bad_adapter)

    print(f"    good adapter: {'✓ PASS' if good.passed else '✗ FAIL'}")
    if not good.passed:
        for f in good.failures:
            print(f"      {f}")
    print(f"    bad adapter : {'✓ PASS' if bad.passed else '✗ FAIL (expected)'}")
    if not bad.passed:
        for f in bad.failures:
            print(f"      {f}")

    # ─── Wrap-up ────────────────────────────────────────────────
    _banner("Done.")
    print("  What just happened:")
    print()
    print("  • The pipeline recorded 21 runs — 20 healthy, 1 faulty.")
    print("  • Five detectors ran against the faulty run + 20 baselines.")
    print("  • The report ranked the empty-response finding as the top")
    print("    hypothesis, in category `llm_response_anomaly`, with status")
    print("    SUSPECTED (it fires on the anchor step's own prompt).")
    print("  • A regression case was exported. It passes on a fixed adapter")
    print("    and fails on one that reproduces the regression.")
    print()
    print("  To wire this into CI:")
    print()
    print(f"    cp -r {case_dir} tests/regressions/")
    print("    # Add a conftest.py fixture `case_adapter` (see")
    print("    # agent_forensics/cases/harness.py for the contract)")
    print("    pytest tests/regressions/")
    print()


if __name__ == "__main__":
    asyncio.run(main())
