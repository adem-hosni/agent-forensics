from __future__ import annotations

from datetime import datetime, timezone
from uuid import UUID, uuid4

from agent_forensics.analysis import AnomalyConfig
from agent_forensics.analysis.llm_response import detect_llm_response_anomalies
from agent_forensics.events import LLMCall, WorkflowTrace

RUN = uuid4()
START = datetime(2024, 1, 1, tzinfo=timezone.utc)


def _call(
    *,
    provider="openai",
    model_name="gpt-4o",
    content="",
    tool_calls=None,
    finish_reason="stop",
    raw_arguments=None,
    usage=None,
    max_tokens=None,
    response_format=None,
    errors=None,
    run_id=None,
    parent_run_id=None,
):
    msg = {
        "content": content,
        "tool_calls": tool_calls or [],
        "additional_kwargs": {},
        "response_metadata": {},
        "usage_metadata": usage or {},
    }
    if raw_arguments is not None:
        msg["additional_kwargs"]["tool_calls"] = [
            {"function": {"arguments": raw_arguments}}
        ]
    gen_info = {"finish_reason": finish_reason} if finish_reason else {}
    return LLMCall(
        model_name=model_name,
        provider=provider,
        llm_config={"response_format": response_format} if response_format else {},
        max_tokens=max_tokens,
        run_id=run_id or uuid4(),
        parent_run_id=parent_run_id,
        start_time=START,
        end_time=START,
        prompts=[],
        responses={
            "generations": [[{"generation_info": gen_info, "message": msg}]],
        },
        token_usage=usage or {},
        generation_info=gen_info,
        errors=errors or [],
    )


def _trace(calls):
    return WorkflowTrace(run_id=RUN, start_time=START, llm_calls=calls)


def _by_rule(bundle, rule_id):
    return [f for f in bundle.findings if f.rule_id == rule_id]


# rule 1
def test_rule_empty_response_confirmed():
    t = _trace([_call(content="", tool_calls=[], finish_reason="stop")])
    b = detect_llm_response_anomalies(t)
    assert len(_by_rule(b, "empty_response")) == 1
    assert _by_rule(b, "empty_response")[0].status.value in ("CONFIRMED", "SUSPECTED")


# rule 1 false-positive guard
def test_rule_empty_response_tool_call_only_no_finding():
    t = _trace(
        [
            _call(
                content="",
                tool_calls=[
                    {"name": "get_weather", "args": {"location": "Paris"}, "id": "c1"}
                ],
                finish_reason="tool_calls",
            )
        ]
    )
    b = detect_llm_response_anomalies(t)
    assert _by_rule(b, "empty_response") == []


# normal stop produces no CONFIRMED/SUSPECTED
def test_clean_stop_no_findings():
    t = _trace([_call(content="Paris is 72F and sunny.", finish_reason="stop")])
    b = detect_llm_response_anomalies(t)
    hard = [f for f in b.findings if f.status.value in ("CONFIRMED", "SUSPECTED")]
    assert hard == []
    # every rule should have produced a RULED_OUT summary
    assert {f.rule_id for f in b.ruled_out} == {
        "empty_response",
        "truncated_by_length",
        "blocked_response",
        "reasoning_budget_exhausted",
        "invalid_or_partial_json",
        "finish_reason_mismatch",
        "unknown_tool_call",
        "degenerate_output",
        "empty_or_missing_generations",
        "mid_structure_truncation",
        "context_window_pressure",
        "completion_at_max_tokens",
        "refusal_response",
        "json_wrapped",
        "structured_output_schema_violation",
        "raw_parsed_disagree",
        "degenerate_ngram_repetition",
        "tool_args_violate_schema",
        "reasoning_channel_tool_call",
        "repeated_tool_call",
        "near_duplicate_responses",
        "ignores_tool_error",
    }


# rule 2 — OpenAI
def test_rule_truncated_openai():
    t = _trace([_call(content="Partial answer that got cut", finish_reason="length")])
    fs = _by_rule(detect_llm_response_anomalies(t), "truncated_by_length")
    assert len(fs) == 1 and fs[0].status.value in ("CONFIRMED", "SUSPECTED")


# rule 2 — Anthropic
def test_rule_truncated_anthropic_max_tokens():
    t = _trace(
        [
            _call(
                provider="anthropic",
                model_name="claude-3-7-sonnet",
                content="partial",
                finish_reason="max_tokens",
            )
        ]
    )
    fs = _by_rule(detect_llm_response_anomalies(t), "truncated_by_length")
    assert len(fs) == 1


# rule 3 — Gemini
def test_rule_blocked_gemini_safety():
    t = _trace(
        [
            _call(
                provider="google",
                model_name="gemini-1.5",
                content="",
                finish_reason="SAFETY",
            )
        ]
    )
    fs = _by_rule(detect_llm_response_anomalies(t), "blocked_response")
    assert len(fs) == 1


# rule 6 — mismatch
def test_rule_finish_reason_mismatch_tool_calls_but_none():
    t = _trace([_call(content="", finish_reason="tool_calls")])
    fs = _by_rule(detect_llm_response_anomalies(t), "finish_reason_mismatch")
    assert len(fs) == 1


def test_rule_finish_reason_mismatch_stop_but_tool_calls():
    t = _trace(
        [
            _call(
                content="hi",
                tool_calls=[{"name": "x", "args": {}, "id": "c1"}],
                finish_reason="stop",
            )
        ]
    )
    fs = _by_rule(detect_llm_response_anomalies(t), "finish_reason_mismatch")
    assert len(fs) == 1


def test_rule_finish_reason_missing_unresolved():
    t = _trace([_call(content="hello", finish_reason=None)])
    fs = _by_rule(detect_llm_response_anomalies(t), "finish_reason_mismatch")
    assert len(fs) == 1 and fs[0].status.value == "UNRESOLVED"


# rule 7 — structural UNRESOLVED
def test_rule_unknown_tool_unresolved():
    t = _trace(
        [
            _call(
                content="",
                finish_reason="tool_calls",
                tool_calls=[{"name": "mystery", "args": {}, "id": "c1"}],
            )
        ]
    )
    fs = _by_rule(detect_llm_response_anomalies(t), "unknown_tool_call")
    assert len(fs) == 1 and fs[0].status.value == "UNRESOLVED"
    assert "bound tool list" in fs[0].detail


# rule 5 — invalid JSON
def test_rule_invalid_json_args():
    t = _trace(
        [
            _call(
                content="",
                finish_reason="tool_calls",
                tool_calls=[{"name": "x", "args": {}, "id": "c1"}],
                raw_arguments='{"location": "Paris"',
            )  # missing closing brace
        ]
    )
    fs = _by_rule(detect_llm_response_anomalies(t), "invalid_or_partial_json")
    assert len(fs) == 1


# rule 4 — reasoning
def test_rule_reasoning_budget_exhausted():
    usage = {"input_tokens": 10, "output_tokens": 1000, "total_tokens": 1010}
    # inject reasoning details into message.usage_metadata so the extractor finds it
    call = _call(content="", finish_reason="length", usage=usage, max_tokens=1000)
    call.responses["generations"][0][0]["message"]["usage_metadata"][
        "output_token_details"
    ] = {"reasoning": 980}
    t = _trace([call])
    fs = _by_rule(detect_llm_response_anomalies(t), "reasoning_budget_exhausted")
    assert len(fs) == 1


def test_rule_reasoning_budget_unresolved_when_missing():
    # Reasoning-exhaustion scenario (no visible text), but reasoning metadata
    # is absent → required field is missing → UNRESOLVED.
    t = _trace([_call(content="", finish_reason="stop")])
    fs = _by_rule(detect_llm_response_anomalies(t), "reasoning_budget_exhausted")
    assert len(fs) == 1 and fs[0].status.value == "UNRESOLVED"


# rule 8 — repeated signature
def test_rule_degenerate_consecutive():
    sig = dict(
        content="same answer",
        finish_reason="stop",
        tool_calls=[{"name": "t", "args": {"a": 1}, "id": "c"}],
    )
    calls = [_call(**sig) for _ in range(3)]
    t = _trace(calls)
    fs = _by_rule(detect_llm_response_anomalies(t), "degenerate_output")
    assert len(fs) >= 3


# rule 9 — empty generations
def test_rule_empty_generations():
    call = _call(content="x", finish_reason="stop")
    call.responses = {"generations": []}
    fs = _by_rule(
        detect_llm_response_anomalies(_trace([call])), "empty_or_missing_generations"
    )
    assert len(fs) == 1


def test_rule_empty_generations_from_provider_error():
    from agent_forensics.events import ErrorRecord

    err = ErrorRecord(
        error_type="RateLimitError",
        error_message="slow down",
        event_type="on_llm_error",
        run_id=uuid4(),
        component_kind="llm",
    )
    call = _call(content="", finish_reason="stop", errors=[err])
    fs = _by_rule(
        detect_llm_response_anomalies(_trace([call])), "empty_or_missing_generations"
    )
    assert len(fs) == 1


# normalizer
def test_normalize_combined_conflict_is_unrecognized():
    from agent_forensics.analysis.finish_reasons import normalize

    # 'end_turn' exists only in Anthropic → unique across tables, ok
    assert normalize(None, "end_turn") == ("stop", True)
    # a totally unknown value
    assert normalize(None, "mystery_reason") == (None, False)
