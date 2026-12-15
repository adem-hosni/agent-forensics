"""Generate ``fixtures/canonical/<name>/{trace,expected}.json`` deterministically.

Run with ``python -m fixtures.canonical.generate``. Every expected file lists
the exact findings (failure type, status, steps) the canonical detectors must
produce for the trace, so the fixtures double as the regression contract.
"""

# ruff: noqa: E501
from __future__ import annotations

import json
from pathlib import Path

from agent_forensics.canonical.recorder_export import export_recorder_trace
from agent_forensics.canonical.schema import LLMStreamInfo, Message

from .builder import FIXTURES_DIR, TraceBuilder, export_recording


def _empty_expected() -> dict:
    return {"findings": []}


def _expect(failure_type: str, status: str, steps: list[str]) -> dict:
    return {"failure_type": failure_type, "status": status, "steps": steps}


# ------------------------------------------------------------------ fixtures


def healthy_minimal() -> TraceBuilder:
    b = TraceBuilder(provider="openai")
    a = b.call("get_order", {"order_id": "O-1"}, "call_a")
    b.llm(tool_calls=[a], finish_reason="tool_calls")
    b.tool("get_order", {"order_id": "O-1", "total": 120.0, "status": "delivered"}, call_id="call_a", arguments={"order_id": "O-1"})
    b.llm(text="Order O-1 was delivered; it totals 120.0 USD.", finish_reason="stop")
    return b


def healthy_anthropic_tool_use() -> TraceBuilder:
    b = TraceBuilder(provider="anthropic")
    a = b.call("search", {"query": "refund policy"}, "toolu_01")
    b.llm(tool_calls=[a], finish_reason="tool_use")
    b.tool("search", {"results": ["Refunds are capped at the order total."]}, call_id="toolu_01", arguments={"query": "refund policy"})
    b.llm(text="Refunds are capped at the order total.", finish_reason="end_turn")
    b.state(None, "h0", [])
    return b


def healthy_gemini_text() -> TraceBuilder:
    b = TraceBuilder(provider="gemini")
    b.llm(text="The capital of France is Paris.", finish_reason="STOP")
    b.llm(text="Anything else?", finish_reason="STOP")
    return b


def healthy_mistral() -> TraceBuilder:
    b = TraceBuilder(provider="mistral")
    b.llm(text="Here is the summary you asked for.", finish_reason="stop", usage=(120, 40))
    return b


def healthy_ollama_long() -> TraceBuilder:
    b = TraceBuilder(provider="ollama", tools=[])
    for i in range(1, 9):
        b.llm(text=f"Step {i}: considered the last answer and refined it.", finish_reason="stop", usage=(200 + i, 30))
    return b


def empty_a08() -> TraceBuilder:
    # Same shape as the committed A08 recording, rebuilt canonically so the
    # fixture file is readable: empty parsed message, finish_reason "stop".
    b = TraceBuilder(provider="openai", tools=["get_order", "get_refund_policy"])
    b.llm(text="", tool_calls=[], finish_reason="stop", usage=(12467, 428))
    b.llm(text="I checked and refunds follow the standard policy.", finish_reason="stop")
    return b


def blocked_gemini() -> TraceBuilder:
    b = TraceBuilder(provider="gemini", tools=[])
    b.llm(text="", tool_calls=[], finish_reason=None, block_reason="SAFETY")
    return b


def refusal_anthropic() -> TraceBuilder:
    b = TraceBuilder(provider="anthropic", tools=[])
    b.llm(text="", tool_calls=[], finish_reason="refusal")
    return b


def trunc_openai() -> TraceBuilder:
    b = TraceBuilder(provider="openai")
    a = b.call("issue_refund", None, "call_t1", raw='{"order_id": "O-9001", "amount": 12', parse_error="invalid JSON: Expecting ',' delimiter")
    b.llm(text="Issuing the refund.", tool_calls=[a], finish_reason="length")
    b.llm(text="I could not complete the refund.", finish_reason="stop")
    return b


def trunc_anthropic() -> TraceBuilder:
    b = TraceBuilder(provider="anthropic")
    a = b.call("issue_refund", None, "toolu_t2", raw='{"order_id": "O-9001", "amount"', parse_error="invalid JSON: Expecting value")
    b.llm(text="", tool_calls=[a], finish_reason="max_tokens")
    return b


def trunc_gemini() -> TraceBuilder:
    b = TraceBuilder(provider="gemini")
    a = b.call("issue_refund", None, None, raw='{"order_id": "O-9001", "amo', parse_error="invalid JSON: Unterminated string")
    b.llm(text="", tool_calls=[a], finish_reason="MAX_TOKENS")
    return b


def silent_partial_call() -> TraceBuilder:
    b = TraceBuilder(provider="openai")
    text = "Refunding 120 now."
    stream = LLMStreamInfo(events_seen=7, ended_cleanly=False, open_tool_blocks_at_end=1)
    a = b.call("issue_refund", None, "call_s1", raw='{"order_id": "O-9001", "amount": 12', parse_error="invalid JSON: Expecting ',' delimiter")
    b.llm(text=text, tool_calls=[a], finish_reason="tool_calls", stream=stream)
    b.tool("issue_refund", {"refund_id": "RF-1", "amount": 12.0, "status": "issued"}, call_id="call_s1", arguments={"order_id": "O-9001", "amount": 12.0})
    b.llm(text="Done.", finish_reason="stop")
    return b


def invalid_unparsable() -> TraceBuilder:
    b = TraceBuilder(provider="openai")
    a = b.call("issue_refund", None, "call_u1", raw='{"order_id": O-9001}', parse_error="invalid JSON: Expecting value")
    b.llm(text="", tool_calls=[a], finish_reason="tool_calls")
    return b


def invalid_schema() -> TraceBuilder:
    b = TraceBuilder(provider="openai")
    a = b.call("issue_refund", {"order_id": "O-9001", "amount": "one hundred"}, "call_v1")
    b.llm(text="", tool_calls=[a], finish_reason="tool_calls")
    b.tool("issue_refund", {"error": "validation failed"}, call_id="call_v1", arguments={"order_id": "O-9001", "amount": "one hundred"}, error="ToolException: amount must be a number")
    b.llm(text="The refund failed.", finish_reason="stop")
    return b


def invalid_unregistered() -> TraceBuilder:
    b = TraceBuilder(provider="openai", tools=["get_order", "search"])
    a = b.call("delete_customer", {"customer_id": "C-1"}, "call_w1")
    b.llm(text="", tool_calls=[a], finish_reason="tool_calls")
    return b


def invalid_missing_call_id() -> TraceBuilder:
    b = TraceBuilder(provider="gemini")
    a = b.call("get_order", {"order_id": "O-1"}, None)
    b.llm(text="", tool_calls=[a], finish_reason="STOP")
    b.tool("get_order", {"order_id": "O-1", "total": 10.0}, call_id=None, arguments={"order_id": "O-1"})
    b.llm(text="Order O-1 totals 10.0.", finish_reason="STOP")
    return b


def tool_internal_error() -> TraceBuilder:
    b = TraceBuilder(provider="openai")
    a = b.call("get_order", {"order_id": "O-404"}, "call_e1")
    b.llm(tool_calls=[a], finish_reason="tool_calls")
    b.tool("get_order", "Error: order O-404 not found", call_id="call_e1", arguments={"order_id": "O-404"}, error="NotFoundError: order O-404 not found")
    b.llm(text="Order O-404 was not found.", finish_reason="stop")
    return b


def loop_identical() -> TraceBuilder:
    b = TraceBuilder(provider="openai")
    for i in range(4):
        a = b.call("search", {"query": "market size widget X"}, f"call_l{i}")
        b.llm(tool_calls=[a], finish_reason="tool_calls")
        b.tool("search", {"results": ["Widget X is 1.2B."]}, call_id=f"call_l{i}", arguments={"query": "market size widget X"})
        b.state("frozen" if i else None, "frozen", [])
    b.llm(text="Widget X is 1.2B.", finish_reason="stop")
    return b


def loop_near_identical() -> TraceBuilder:
    b = TraceBuilder(provider="openai")
    queries = ["market size of widget X", "market size of widget X?", "market size of widget X!", "market size of widget  X"]
    for i, q in enumerate(queries):
        a = b.call("search", {"query": q}, f"call_n{i}")
        b.llm(tool_calls=[a], finish_reason="tool_calls")
        b.tool("search", {"results": []}, call_id=f"call_n{i}", arguments={"query": q})
    b.llm(text="No results.", finish_reason="stop")
    return b


def loop_recursion_limit() -> TraceBuilder:
    b = TraceBuilder(provider="openai")
    for i in range(6):
        a = b.call("search", {"query": "loop forever"}, f"call_r{i}")
        b.llm(tool_calls=[a], finish_reason="tool_calls", usage=(100, 10))
        b.tool("search", {"results": ["same"]}, call_id=f"call_r{i}", arguments={"query": "loop forever"})
    b.error("GraphRecursionError", "Recursion limit of 25 reached without hitting a stop condition.")
    b.recursion_error = "GraphRecursionError: Recursion limit of 25 reached without hitting a stop condition."
    return b


def loop_state_changes() -> TraceBuilder:
    b = TraceBuilder(provider="openai")
    for i in range(4):
        a = b.call("search", {"query": "market size"}, f"call_c{i}")
        b.llm(tool_calls=[a], finish_reason="tool_calls")
        b.tool("search", {"results": [f"page {i}"]}, call_id=f"call_c{i}", arguments={"query": "market size"})
        b.state(f"s{i - 1}" if i else None, f"s{i}", [f"k{i}"])
    b.llm(text="Done.", finish_reason="stop")
    return b


def drift_renamed() -> TraceBuilder:
    b = TraceBuilder(provider="openai", tools=["get_order"])
    a = b.call("get_order", {"order_id": "O-1"}, "call_d0")
    b.llm(tool_calls=[a], finish_reason="tool_calls")
    b.tool("get_order", {"order_id": "O-1", "state": "delivered"}, call_id="call_d0", arguments={"order_id": "O-1"})
    a = b.call("get_order", {"order_id": "O-2"}, "call_d1")
    b.llm(tool_calls=[a], finish_reason="tool_calls")
    b.tool("get_order", {"order_id": "O-2", "status": "delivered"}, call_id="call_d1", arguments={"order_id": "O-2"})
    b.llm(text="Orders are delivered.", finish_reason="stop")
    return b


def drift_retyped() -> TraceBuilder:
    b = TraceBuilder(provider="openai", tools=["get_order"])
    a = b.call("get_order", {"order_id": "O-1"}, "call_t0")
    b.llm(tool_calls=[a], finish_reason="tool_calls")
    b.tool("get_order", {"order_id": "O-1", "total": 120.0}, call_id="call_t0", arguments={"order_id": "O-1"})
    a = b.call("get_order", {"order_id": "O-2"}, "call_t1")
    b.llm(tool_calls=[a], finish_reason="tool_calls")
    b.tool("get_order", {"order_id": "O-2", "total": "120.00"}, call_id="call_t1", arguments={"order_id": "O-2"})
    b.llm(text="Orders totalled correctly.", finish_reason="stop")
    return b


def drift_additive() -> TraceBuilder:
    b = TraceBuilder(provider="openai", tools=["get_order"])
    a = b.call("get_order", {"order_id": "O-1"}, "call_a0")
    b.llm(tool_calls=[a], finish_reason="tool_calls")
    b.tool("get_order", {"order_id": "O-1"}, call_id="call_a0", arguments={"order_id": "O-1"})
    a = b.call("get_order", {"order_id": "O-2"}, "call_a1")
    b.llm(tool_calls=[a], finish_reason="tool_calls")
    b.tool("get_order", {"order_id": "O-2", "tracking": "TRK-1"}, call_id="call_a1", arguments={"order_id": "O-2"})
    b.llm(text="Order shipped.", finish_reason="stop")
    return b


def empty_output_no_prior() -> TraceBuilder:
    b = TraceBuilder(provider="openai", tools=["get_order"])
    a = b.call("get_order", {"order_id": "O-9"}, "call_e0")
    b.llm(tool_calls=[a], finish_reason="tool_calls")
    b.tool("get_order", {}, call_id="call_e0", arguments={"order_id": "O-9"})
    b.llm(text="The order has no details.", finish_reason="stop")
    return b


def empty_output_with_prior() -> TraceBuilder:
    b = TraceBuilder(provider="openai", tools=["get_order"])
    a = b.call("get_order", {"order_id": "O-1"}, "call_p0")
    b.llm(tool_calls=[a], finish_reason="tool_calls")
    b.tool("get_order", {"order_id": "O-1"}, call_id="call_p0", arguments={"order_id": "O-1"})
    a = b.call("get_order", {"order_id": "O-1"}, "call_p1")
    b.llm(tool_calls=[a], finish_reason="tool_calls")
    b.tool("get_order", [], call_id="call_p1", arguments={"order_id": "O-1"})
    b.llm(text="The order details are missing.", finish_reason="stop")
    return b


def premature_empty_final() -> TraceBuilder:
    b = TraceBuilder(provider="openai")
    b.llm(text="Looking into it.", finish_reason="stop")
    b.llm(text="", tool_calls=[], finish_reason="stop")
    return b


def premature_truncated_final() -> TraceBuilder:
    b = TraceBuilder(provider="anthropic")
    b.llm(text="Looking into it.", finish_reason="end_turn")
    b.llm(text="", tool_calls=[], finish_reason="max_tokens")
    return b


def chain_truncation_invalid_args() -> TraceBuilder:
    b = TraceBuilder(provider="openai")
    a = b.call("issue_refund", None, "call_x1", raw='{"order_id": "O-9001", "amount": 12', parse_error="invalid JSON: Expecting ',' delimiter")
    b.llm(text="Issuing the refund.", tool_calls=[a], finish_reason="length")
    b.llm(text="I could not complete the refund.", finish_reason="stop")
    return b


def chain_empty_output_loop() -> TraceBuilder:
    b = TraceBuilder(provider="openai")
    for i in range(4):
        a = b.call("search", {"query": "policy"}, f"call_y{i}")
        b.llm(tool_calls=[a], finish_reason="tool_calls")
        b.tool("search", {}, call_id=f"call_y{i}", arguments={"query": "policy"})
        b.state("z" if i else None, "z", [])
    b.llm(text="No policy found.", finish_reason="stop")
    return b


def chain_drift_loop() -> TraceBuilder:
    b = TraceBuilder(provider="openai", tools=["search"])
    a = b.call("search", {"query": "rates"}, "call_z0")
    b.llm(tool_calls=[a], finish_reason="tool_calls")
    b.tool("search", {"results": ["3.1"], "count": 1}, call_id="call_z0", arguments={"query": "rates"})
    for i in range(1, 5):
        a = b.call("search", {"query": "rates"}, f"call_z{i}")
        b.llm(tool_calls=[a], finish_reason="tool_calls")
        b.tool("search", {"hits": [], "total": 0}, call_id=f"call_z{i}", arguments={"query": "rates"})
        b.state("q" if i > 1 else None, "q", [])
    b.llm(text="Rates unchanged.", finish_reason="stop")
    return b


FIXTURES: dict[str, tuple[str, object, dict]] = {
    # name: (group, built trace, expected)
    "healthy_openai_minimal": ("healthy", healthy_minimal(), _empty_expected()),
    "healthy_anthropic_tool_use": ("healthy", healthy_anthropic_tool_use(), _empty_expected()),
    "healthy_gemini_text": ("healthy", healthy_gemini_text(), _empty_expected()),
    "healthy_mistral": ("healthy", healthy_mistral(), _empty_expected()),
    "healthy_ollama_long": ("healthy", healthy_ollama_long(), _empty_expected()),
    "empty_response_a08": ("empty_response", empty_a08(),
                           {"findings": [_expect("empty_response", "confirmed", ["call-0"])]}),
    "empty_response_gemini_blocked": ("empty_response", blocked_gemini(),
                                      {"findings": [_expect("empty_response", "confirmed", ["call-0"]),
                                                    _expect("premature_termination", "suspected", ["call-0"])]}),
    "empty_response_anthropic_refusal": ("empty_response", refusal_anthropic(),
                                         {"findings": [_expect("empty_response", "confirmed", ["call-0"]),
                                                       _expect("premature_termination", "suspected", ["call-0"])]}),
    "truncation_openai": ("truncation", trunc_openai(),
                          {"findings": [_expect("truncation", "confirmed", ["call-0"]),
                                        _expect("invalid_tool_args", "confirmed", ["call-0"])]}),
    "truncation_anthropic": ("truncation", trunc_anthropic(),
                             {"findings": [_expect("truncation", "confirmed", ["call-0"]),
                                           _expect("invalid_tool_args", "confirmed", ["call-0"]),
                                           _expect("premature_termination", "suspected", ["call-0"])]}),
    "truncation_gemini": ("truncation", trunc_gemini(),
                          {"findings": [_expect("truncation", "confirmed", ["call-0"]),
                                        _expect("invalid_tool_args", "confirmed", ["call-0"]),
                                        _expect("premature_termination", "suspected", ["call-0"])]}),
    "truncation_silent_partial_call": ("truncation", silent_partial_call(),
                                       {"findings": [_expect("truncation", "confirmed", ["call-0", "tool-0"]),
                                                     _expect("invalid_tool_args", "confirmed", ["call-0"])]}),
    "invalid_args_unparsable": ("invalid_tool_args", invalid_unparsable(),
                                {"findings": [_expect("invalid_tool_args", "confirmed", ["call-0"]),
                                              _expect("truncation", "confirmed", ["call-0"])]}),
    "invalid_args_schema_violation": ("invalid_tool_args", invalid_schema(),
                                      {"findings": [_expect("invalid_tool_args", "confirmed", ["call-0"])]}),
    "invalid_args_unregistered_tool": ("invalid_tool_args", invalid_unregistered(),
                                       {"findings": [_expect("invalid_tool_args", "confirmed", ["call-0"])]}),
    "invalid_args_missing_call_id": ("invalid_tool_args", invalid_missing_call_id(),
                                     {"findings": [_expect("invalid_tool_args", "confirmed", ["tool-0", "call-0"])]}),
    "invalid_args_tool_internal_error": ("invalid_tool_args", tool_internal_error(), _empty_expected()),
    "loop_identical": ("loop", loop_identical(), {"findings": [_expect("loop", "suspected", ["tool-0", "tool-1", "tool-2", "tool-3"])]}),
    "loop_near_identical": ("loop", loop_near_identical(), {"findings": [_expect("loop", "suspected", ["tool-0", "tool-1", "tool-2", "tool-3"])]}),
    "loop_recursion_limit": ("loop", loop_recursion_limit(),
                             {"findings": [_expect("loop", "suspected", ["tool-0", "tool-1", "tool-2", "tool-3", "tool-4", "tool-5"])]}),
    "loop_state_changes": ("loop", loop_state_changes(), _empty_expected()),
    "drift_renamed_key": ("tool_output_drift", drift_renamed(),
                          {"findings": [_expect("tool_output_drift", "confirmed", ["tool-1"])]}),
    "drift_retyped_field": ("tool_output_drift", drift_retyped(),
                            {"findings": [_expect("tool_output_drift", "suspected", ["tool-1"])]}),
    "drift_additive_change": ("tool_output_drift", drift_additive(),
                              {"findings": [_expect("tool_output_drift", "suspected", ["tool-1"])]}),
    "empty_tool_output_no_prior": ("empty_tool_output", empty_output_no_prior(),
                                   {"findings": [_expect("empty_tool_output", "suspected", ["tool-0", "call-1"])]}),
    "empty_tool_output_with_prior": ("empty_tool_output", empty_output_with_prior(),
                                     {"findings": [_expect("empty_tool_output", "suspected", ["tool-1", "call-2"])]}),
    "premature_termination_empty_final": ("premature_termination", premature_empty_final(),
                                          {"findings": [_expect("premature_termination", "suspected", ["call-1"]),
                                                    _expect("empty_response", "confirmed", ["call-1"])]}),
    "premature_termination_truncated_final": ("premature_termination", premature_truncated_final(),
                                              {"findings": [_expect("premature_termination", "suspected", ["call-1"]),
                                                          _expect("truncation", "confirmed", ["call-1"]),
                                                          _expect("empty_response", "confirmed", ["call-1"])]}),
    "chain_truncation_invalid_args": ("causal_chains", chain_truncation_invalid_args(),
                                      {"findings": [_expect("truncation", "confirmed", ["call-0"]),
                                                    _expect("invalid_tool_args", "confirmed", ["call-0"])],
                                       "chains": [["truncation", "invalid_tool_args"]]}),
    "chain_empty_output_loop": ("causal_chains", chain_empty_output_loop(),
                                {"findings": [_expect("loop", "suspected", ["tool-0", "tool-1", "tool-2", "tool-3"])]}),
    "chain_drift_loop": ("causal_chains", chain_drift_loop(),
                         {"findings": [_expect("loop", "suspected", ["tool-0", "tool-1", "tool-2", "tool-3", "tool-4"])]}),
}

# Recorder goldens that the canonical detectors must handle (exported, not
# hand-authored). They live in fixtures/canonical/recordings/<name>/.
RECORDINGS: dict[str, dict] = {
    "A01_clean_control": _empty_expected(),
    "A05_truncated_response": {
        "findings": [_expect("truncation", "confirmed", ["call-1"]),
                     _expect("invalid_tool_args", "confirmed", ["call-1"])],
        "chains": [["truncation", "invalid_tool_args"]],
    },
    "A08_empty_response_no_tool_call": {
        "findings": [_expect("empty_response", "confirmed", ["call-0"])]
    },
    "A09_repeated_tool_call_loop": {
        "findings": [_expect("loop", "suspected", ["tool-0", "tool-1", "tool-2", "tool-3", "tool-4", "tool-5", "tool-6", "tool-7", "tool-8", "tool-9", "tool-10", "tool-11"])]
    },
    "A09_repeated_tool_call_loop_control": _empty_expected(),
    "A10_repeated_failing_tool_call": {
        "findings": [_expect("loop", "suspected", ["tool-0", "tool-1", "tool-2", "tool-3", "tool-4", "tool-5", "tool-6", "tool-7", "tool-8", "tool-9"])]
    },
    "A10_repeated_failing_tool_call_control": _empty_expected(),
}


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def main() -> int:
    for name, (group, builder, expected) in FIXTURES.items():
        trace = builder if builder.__class__.__name__ == 'Trace' else builder.build()
        payload = json.loads(trace.canonical_json())
        _write(FIXTURES_DIR / group / name / "trace.json", payload)
        _write(FIXTURES_DIR / group / name / "expected.json", expected)
    for name, expected in RECORDINGS.items():
        trace = export_recording(name)
        payload = json.loads(trace.canonical_json())
        _write(FIXTURES_DIR / "recordings" / name / "trace.json", payload)
        _write(FIXTURES_DIR / "recordings" / name / "expected.json", expected)
    print(f"wrote {len(FIXTURES) + len(RECORDINGS)} canonical fixtures under {FIXTURES_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
