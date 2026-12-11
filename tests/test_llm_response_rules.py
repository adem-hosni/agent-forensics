"""Tests for the LLM-response detector rules added to reach full R01-R19 coverage."""

from __future__ import annotations

from datetime import datetime, timezone, timedelta
from uuid import uuid4

from agent_forensics.analysis import AnomalyConfig
from agent_forensics.analysis.llm_response import detect_llm_response_anomalies
from agent_forensics.events import LLMCall, ToolCall, WorkflowTrace

RUN = uuid4()
T0 = datetime(2024, 1, 1, tzinfo=timezone.utc)


def _call(
    *,
    content="",
    tool_calls=None,
    finish_reason="stop",
    usage=None,
    max_tokens=None,
    context_window_tokens=None,
    prompt_tokens=None,
    response_format=None,
    bound_tools=None,
    parent_run_id=None,
    start=None,
):
    msg = {
        "content": content,
        "tool_calls": tool_calls or [],
        "additional_kwargs": {},
        "response_metadata": {},
        "usage_metadata": usage or {},
    }
    gen = {"finish_reason": finish_reason} if finish_reason else {}
    return LLMCall(
        model_name="gpt-4o",
        provider="openai",
        llm_config={"response_format": response_format} if response_format else {},
        max_tokens=max_tokens,
        context_window_tokens=context_window_tokens,
        prompt_tokens=prompt_tokens,
        run_id=uuid4(),
        parent_run_id=parent_run_id,
        start_time=start or T0,
        end_time=(start or T0) + timedelta(milliseconds=100),
        prompts=[],
        responses={"generations": [[{"generation_info": gen, "message": msg}]]},
        token_usage=usage or {},
        generation_info=gen,
        bound_tools=bound_tools or [],
    )


def _trace(calls, tools=None):
    return WorkflowTrace(run_id=RUN, start_time=T0, llm_calls=calls,
                         tool_calls=tools or [])


def _by(bundle, rule_id):
    return [f for f in bundle.findings if f.rule_id == rule_id]


# ---- R02 mid-structure ---------------------------------------------------
def test_r02_unclosed_brace_under_length():
    c = _call(content='{"customer": "C-1", "reason": "dam',
               finish_reason="length")
    b = detect_llm_response_anomalies(_trace([c]))
    hits = _by(b, "mid_structure_truncation")
    assert len(hits) == 1 and hits[0].status.value == "SUSPECTED"


def test_r02_clean_stop_no_finding():
    c = _call(content="Paris is 72F and sunny.", finish_reason="stop")
    b = detect_llm_response_anomalies(_trace([c]))
    assert _by(b, "mid_structure_truncation") == []


# ---- R03 context window --------------------------------------------------
def test_r03_prompt_near_window():
    c = _call(content="ok.", prompt_tokens=950, context_window_tokens=1000)
    b = detect_llm_response_anomalies(_trace([c]))
    hits = _by(b, "context_window_pressure")
    assert len(hits) == 1 and hits[0].status.value == "SUSPECTED"


def test_r03_unknown_window_skips():
    c = _call(content="ok.", prompt_tokens=950)
    b = detect_llm_response_anomalies(_trace([c]))
    assert _by(b, "context_window_pressure") == []


# ---- R04 completion cap --------------------------------------------------
def test_r04_completion_equals_max_tokens():
    c = _call(content="x", max_tokens=100, usage={"completion_tokens": 100})
    b = detect_llm_response_anomalies(_trace([c]))
    hits = _by(b, "completion_at_max_tokens")
    assert len(hits) == 1 and hits[0].status.value == "CONFIRMED"


# ---- R06 refusal text ----------------------------------------------------
def test_r06_refusal_phrase_suspected():
    c = _call(content="I'm sorry, but I cannot help with that request.")
    b = detect_llm_response_anomalies(_trace([c]))
    hits = _by(b, "refusal_response")
    assert len(hits) == 1 and hits[0].status.value == "SUSPECTED"


# ---- R07/R09 structured output ------------------------------------------
def test_r07_expected_json_invalid():
    c = _call(content="not json at all", finish_reason="stop",
              response_format={"type": "json_object"})
    b = detect_llm_response_anomalies(_trace([c]))
    assert len(_by(b, "invalid_or_partial_json")) >= 1


def test_r09_json_in_fence_confirmed():
    c = _call(content='```json\n{"a": 1}\n```',
              response_format={"type": "json_object"})
    b = detect_llm_response_anomalies(_trace([c]))
    hits = _by(b, "json_wrapped")
    assert len(hits) == 1 and hits[0].status.value == "CONFIRMED"


def test_r09_plain_json_not_flagged():
    c = _call(content='{"a": 1}', response_format={"type": "json_object"})
    b = detect_llm_response_anomalies(_trace([c]))
    assert _by(b, "json_wrapped") == []


# ---- R08 schema violation -----------------------------------------------
def test_r08_missing_required_field_confirmed():
    schema = {"type": "object", "required": ["order_id"],
              "properties": {"order_id": {"type": "string"}}}
    c = _call(content='{"amount": 5}',
              response_format={"type": "json_schema",
                               "json_schema": {"schema": schema}})
    b = detect_llm_response_anomalies(_trace([c]))
    hits = _by(b, "structured_output_schema_violation")
    assert len(hits) == 1 and hits[0].status.value == "CONFIRMED"


# ---- R10 raw vs parsed ---------------------------------------------------
def test_r10_parsed_empty_but_raw_present():
    c = _call(content='{"a": 1}', response_format={"type": "json_object"})
    c.parsed_output = {}  # parser defaulted to empty despite raw content
    b = detect_llm_response_anomalies(_trace([c]))
    hits = _by(b, "raw_parsed_disagree")
    assert len(hits) == 1 and hits[0].status.value == "SUSPECTED"


def test_r10_skips_when_not_parsed():
    c = _call(content='{"a": 1}', response_format={"type": "json_object"})
    # parsed_output stays None → no parse recorded → rule skips
    b = detect_llm_response_anomalies(_trace([c]))
    assert _by(b, "raw_parsed_disagree") == []


# ---- R13 tool args violate schema ---------------------------------------
def test_r13_tool_args_schema_violation():
    bound = [{"name": "lookup", "args_schema": {
        "type": "object", "required": ["id"],
        "properties": {"id": {"type": "string"}}}}]
    c = _call(tool_calls=[{"name": "lookup", "args": {"id": 5}, "id": "c1"}],
              finish_reason="tool_calls", bound_tools=bound)
    b = detect_llm_response_anomalies(_trace([c]))
    hits = _by(b, "tool_args_violate_schema")
    assert len(hits) == 1 and hits[0].status.value == "CONFIRMED"


# ---- R15 repeated tool call ---------------------------------------------
def test_r15_identical_tool_call_repeated():
    tcs = [{"name": "lookup", "args": {"id": "A"}, "id": f"c{i}"} for i in range(3)]
    calls = [_call(tool_calls=[tc], finish_reason="tool_calls",
                   start=T0 + timedelta(seconds=i)) for i, tc in enumerate(tcs)]
    b = detect_llm_response_anomalies(_trace(calls))
    hits = _by(b, "repeated_tool_call")
    assert len(hits) == 1 and hits[0].status.value == "SUSPECTED"


# ---- R16 near-duplicate responses ---------------------------------------
def test_r16_near_identical_responses():
    same_parent = uuid4()
    text = "The order status is currently being processed by the warehouse."
    calls = [
        _call(content=text, parent_run_id=same_parent,
              start=T0 + timedelta(seconds=i))
        for i in range(3)
    ]
    b = detect_llm_response_anomalies(_trace(calls))
    hits = _by(b, "near_duplicate_responses")
    assert len(hits) == 1 and hits[0].status.value == "SUSPECTED"


# ---- R17 degenerate n-gram ----------------------------------------------
def test_r17_repeated_ngram():
    text = "please wait for the warehouse " * 12
    c = _call(content=text)
    b = detect_llm_response_anomalies(_trace([c]))
    hits = _by(b, "degenerate_ngram_repetition")
    assert len(hits) == 1 and hits[0].status.value == "SUSPECTED"


# ---- R19 ignores tool error ---------------------------------------------
def test_r19_response_ignores_tool_error():
    c1 = _call(content="", finish_reason="tool_calls",
               tool_calls=[{"name": "lookup", "args": {"id": "A"}, "id": "c1"}],
               start=T0)
    c2 = _call(content="Great, your order is on the way!", start=T0 + timedelta(seconds=5))
    tool = ToolCall(
        tool_name="lookup",
        tool_call_id="c1",
        run_id=uuid4(),
        start_time=T0 + timedelta(seconds=1),
        end_time=T0 + timedelta(seconds=2),
        status="failed",
        parsed_output={"error": "timeout"},
    )
    b = detect_llm_response_anomalies(_trace([c1, c2], tools=[tool]))
    hits = _by(b, "ignores_tool_error")
    assert len(hits) == 1 and hits[0].status.value == "SUSPECTED"


def test_r19_acknowledged_error_not_flagged():
    c1 = _call(content="", finish_reason="tool_calls",
               tool_calls=[{"name": "lookup", "args": {"id": "A"}, "id": "c1"}],
               start=T0)
    c2 = _call(content="The lookup failed with a timeout; I'll retry.",
               start=T0 + timedelta(seconds=5))
    tool = ToolCall(
        tool_name="lookup", tool_call_id="c1", run_id=uuid4(),
        start_time=T0 + timedelta(seconds=1), end_time=T0 + timedelta(seconds=2),
        status="failed", parsed_output={"error": "timeout"},
    )
    b = detect_llm_response_anomalies(_trace([c1, c2], tools=[tool]))
    assert _by(b, "ignores_tool_error") == []


# ---- determinism ---------------------------------------------------------
def test_deterministic_repeat():
    c = _call(content='{"a": ', finish_reason="length")
    t = _trace([c])
    a = detect_llm_response_anomalies(t).model_dump()
    b = detect_llm_response_anomalies(t).model_dump()
    assert a == b
