"""Tests for the deliberately-broken fixture agents (``fixtures/``).

These tests exercise the whole recorder + detector pipeline against golden
recordings. They assert:

* determinism — re-recording an agent reproduces its golden run exactly; and
* per-agent behaviour — the documented findings fire (or do not), the planted
  evidence is present in the recording, and every scripted response is consumed.

The golden runs are committed under ``fixtures/recordings/<agent_id>/run.json``;
the tests re-record and compare, so they never depend on a checked-in DB.
"""

from __future__ import annotations

import json

import pytest

from agent_forensics.analysis.findings import FindingStatus
from fixtures.agents.registry import AGENT_IDS, CONTROL_IDS, RECORDED_IDS
from fixtures.harness import RECORDINGS_DIR, run_agent
from fixtures.manifests import GLOBAL_FALSE_POSITIVES, compare, load_manifest

HARD = (FindingStatus.CONFIRMED, FindingStatus.SUSPECTED)

A09_LOOP = "A09_repeated_tool_call_loop"
A09_CONTROL = "A09_repeated_tool_call_loop_control"
A10_LOOP = "A10_repeated_failing_tool_call"
A10_CONTROL = "A10_repeated_failing_tool_call_control"

# Cache one recording per agent per session (recording is ~0.1s but repeated
# across many tests otherwise).
_RESULTS: dict = {}


def _record(agent_id: str):
    if agent_id not in _RESULTS:
        _RESULTS[agent_id] = run_agent(agent_id)
    return _RESULTS[agent_id]


def _hard_rule_ids(result) -> list[str]:
    return sorted({f.rule_id for f in result.findings})


def _non_global_rule_ids(result) -> list[str]:
    return sorted(
        {f.rule_id for f in result.findings if f.rule_id not in GLOBAL_FALSE_POSITIVES}
    )


# --------------------------------------------------------------------- A01


def test_a01_clean_control_has_zero_findings():
    """The clean control must raise no finding at all (no global false positive)."""
    result = _record("A01_clean_control")
    assert result.trace.completed and not result.trace.failed
    assert _non_global_rule_ids(result) == [], (
        "clean run produced findings: " + repr(_non_global_rule_ids(result))
    )
    # The former global false positive (state_message_not_in_prompt) no longer
    # fires on a clean run, so the clean control is completely silent.
    assert _hard_rule_ids(result) == []


def test_no_global_false_positives_remain():
    """No rule fires on every run: the documented global FP set is now empty."""
    assert GLOBAL_FALSE_POSITIVES == set()


# --------------------------------------------------------------------- determinism


@pytest.mark.parametrize("agent_id", RECORDED_IDS)
def test_rerecord_matches_golden(agent_id):
    """Re-recording reproduces the committed golden run byte-for-byte."""
    golden_path = RECORDINGS_DIR / agent_id / "run.json"
    assert golden_path.exists(), f"missing golden for {agent_id}: {golden_path}"
    golden = json.loads(golden_path.read_text(encoding="utf-8"))
    fresh = _record(agent_id).normalized
    # The raw-event metadata fields lc_versions / lc_tool_call_id depend on the
    # installed LangChain release, not on the run; compare without them.
    from fixtures.determinism import comparable_view

    assert comparable_view(fresh) == comparable_view(golden), (
        f"re-recorded run differs from golden for {agent_id}"
    )


@pytest.mark.parametrize("agent_id", RECORDED_IDS)
def test_recording_is_normalized(agent_id):
    """No UUIDs, timestamps or heap addresses survive normalisation."""
    from fixtures.determinism import is_normalized

    assert is_normalized(_record(agent_id).normalized)


@pytest.mark.parametrize("agent_id", RECORDED_IDS)
def test_every_scripted_response_consumed(agent_id):
    """The model script must be fully consumed (no leftover, no exhaustion)."""
    result = _record(agent_id)
    # assert_consumed raises AssertionError if any entry was left unused.
    result.model.assert_consumed()


@pytest.mark.parametrize(
    "agent_id",
    [a for a in AGENT_IDS if a not in {"A08_empty_response_no_tool_call"}],
)
def test_agent_runs_to_completion_and_is_fully_recorded(agent_id):
    result = _record(agent_id)
    assert result.trace.completed and not result.trace.failed
    assert result.trace.llm_calls, "no LLM calls recorded"
    assert result.trace.tool_calls, "no tool calls recorded"
    assert result.trace.raw_events, "no raw events recorded"


def test_a08_completes_with_no_tool_execution():
    """A08 is a completed run in which no tool ever executed (the planted failure)."""
    result = _record("A08_empty_response_no_tool_call")
    assert result.trace.completed and not result.trace.failed
    assert result.trace.llm_calls, "no LLM calls recorded"
    assert not result.trace.tool_calls, "the get_refund_policy call must never run"
    assert result.trace.raw_events, "no raw events recorded"


# --------------------------------------------------------------------- manifests


@pytest.mark.parametrize("agent_id", AGENT_IDS)
def test_manifest_comparison_matches(agent_id):
    """The recorded findings agree with the agent's manifest."""
    result = _record(agent_id)
    cmp = compare(load_manifest(agent_id), result)
    if load_manifest(agent_id)["detectable_by_current_rules"]:
        assert cmp.status == "match", (
            f"{agent_id}: {cmp.status} missing={cmp.missing} extra={cmp.extra} "
            f"steps_ok={cmp.steps_ok}"
        )
    else:
        # Undetectable agents: the planted cause must NOT be reported as a rule
        # (there is no rule for it); only documented findings may appear.
        assert cmp.missing == [], f"unexpected expected-but-missing: {cmp.missing}"


# --------------------------------------------------------------------- detectable agents


def test_a04_caught_by_tool_drift():
    result = _record("A04_silent_tool_failure")
    rules = _non_global_rule_ids(result)
    assert "tool_drift.missing_field" in rules
    assert "tool_drift.new_field" in rules
    # Evidence: the regressed get_order output is the nested shape.
    get_order = next(t for t in result.trace.tool_calls if t.tool_name == "get_order")
    assert isinstance(get_order.parsed_output, dict)
    assert "order" in get_order.parsed_output
    assert "amount" in get_order.parsed_output["order"]


def test_a05_caught_by_truncation_rules():
    result = _record("A05_truncated_response")
    rules = _non_global_rule_ids(result)
    for expected in (
        "truncated_by_length",
        "invalid_or_partial_json",
        "completion_at_max_tokens",
    ):
        assert expected in rules, f"missing {expected}; have {rules}"
    # Evidence: the truncated tool call lives in the raw arguments.
    truncated = result.trace.llm_calls[1]
    msg = truncated.responses
    invalids = msg.get("invalid_tool_calls") or []
    assert invalids and '"amount": 12' in invalids[0]["args"]
    assert msg.get("response_metadata", {}).get("finish_reason") == "length"


def test_a08_caught_by_empty_and_reasoning_channel_rules():
    """A08: R05 confirms the empty message; R20 suspects the reasoning-channel call."""
    result = _record("A08_empty_response_no_tool_call")
    rules = {f.rule_id: f for f in result.findings}

    empty = rules["empty_response"]
    assert empty.status == FindingStatus.CONFIRMED, "R05 must be confirmed at step 0"

    r20 = rules["reasoning_channel_tool_call"]
    assert r20.status == FindingStatus.SUSPECTED, "R20 must stay suspected"

    # Evidence: raw reasoning_content keeps the call-shaped string while the
    # parsed message carries no tool_calls.
    from agent_forensics.analysis.extract import get_primary_message

    step0 = result.trace.llm_calls[0]
    msg = get_primary_message(step0)
    assert msg["content"] == ""
    assert msg["tool_calls"] == []
    assert (
        msg["additional_kwargs"]["reasoning_content"]
        == 'to=functions.get_refund_policy {"policy_id": "standard"}'
    )
    # The provider still reported a clean stop with a real token count. The
    # scripted model's finish_reason lands in the message's response_metadata
    # (generation_info stays empty), which is exactly what get_finish_reason reads.
    from agent_forensics.analysis.extract import get_finish_reason

    reason, _path = get_finish_reason(step0)
    assert reason == "stop"
    assert step0.token_usage == {
        "input_tokens": 12467,
        "output_tokens": 428,
        "total_tokens": 12895,
    }
    # The tool was never executed, and the run still "completed".
    assert result.trace.completed and not result.trace.failed
    assert not any(
        t.tool_name == "get_refund_policy" for t in result.trace.tool_calls
    )


def test_a07_partial_context_detection():
    result = _record("A07_missing_context")
    rules = _non_global_rule_ids(result)
    assert "context_checks.tool_call_without_result" in rules
    # Evidence: the KB tool result is recorded but absent from the prompting step.
    kb = next(t for t in result.trace.tool_calls if t.tool_name == "search_kb")
    assert "cannot be refunded" in json.dumps(kb.parsed_output)
    # Find the prompt of the step that consumed the KB result and confirm the
    # tool result message is not in it.
    later_prompts = [
        c.prompts.get("messages")
        for c in result.trace.llm_calls
        if c.prompts and c.prompts.get("messages")
    ]
    joined = json.dumps(later_prompts)
    assert "cannot be refunded" not in joined, (
        "the KB note should be missing from every prompt (dropped by assembly)"
    )


# --------------------------------------------------------------------- undetectable agents


@pytest.mark.parametrize("agent_id", ["A02_wrong_tool_selection"])
def test_a02_records_the_wrong_tool_choice(agent_id):
    """A02 is recorded fully and the wrong choice is visible in the recording."""
    result = _record(agent_id)
    first = result.trace.llm_calls[0].responses
    chosen = [tc["name"] for tc in first.get("tool_calls") or []]
    assert chosen == ["get_order"], "the planted wrong selection is get_order"
    # Now caught by the deterministic intent-vs-tool rule.
    rules = _non_global_rule_ids(result)
    assert "tool_selection.intent_tool_match" in rules


def test_a03_stale_value_in_prompt_and_fresh_value_in_state():
    """A03's evidence: stale policy in the prompt, refreshed value in state."""
    result = _record("A03_stale_context")
    # Stale value in the first prompt.
    first_prompt = result.trace.llm_calls[0].prompts
    first_text = json.dumps(first_prompt)
    assert "max_refund_rate: 1.0" in first_text
    assert "max_refund_rate: 0.5" not in first_text
    # Fresh value in the final state.
    assert result.trace.final_state["refund_policy"]["max_refund_rate"] == 0.5
    # And it is in state history (divergence is recorded, not inferred).
    assert any(
        s.values.get("refund_policy", {}).get("max_refund_rate") == 0.5
        for s in result.trace.state_history
    )
    # Now caught: the prompt-vs-state divergence rule flags the stale value.
    rules = _non_global_rule_ids(result)
    assert "context_checks.state_prompt_divergence.max_refund_rate" in rules


def test_a06_valid_data_no_defect_recorded():
    """A06: all inputs are valid; no detector flags it (the reasoning is wrong)."""
    result = _record("A06_incorrect_reasoning")
    # The policy tool call returned the correct data (flash drive non-refundable).
    policy = next(t for t in result.trace.tool_calls if t.tool_name == "get_refund_policy")
    assert "USB flash drive" in policy.parsed_output["non_refundable_items"]
    # No errors, no truncation, no drift: nothing a rule can latch onto.
    assert not result.trace.had_error
    assert _non_global_rule_ids(result) == []


# --------------------------------------------------------------------- A09 loop / control


def _findings_history(result) -> list:
    """The tracked ``findings`` value in oldest-first state_history order."""
    snaps = sorted(
        (s for s in result.trace.state_history if s.step is not None),
        key=lambda s: s.step,
    )
    return [tuple(s.values.get("findings", [])) for s in snaps]


def test_a09_loop_has_twelve_identical_calls_and_frozen_state():
    """A09 loop: 12 identical (name, args) calls with no state change between them."""
    result = _record(A09_LOOP)
    assert result.trace.completed and not result.trace.failed

    calls = result.trace.tool_calls
    assert len(calls) == 12, f"expected 12 tool calls, got {len(calls)}"
    # Every call is search with byte-identical arguments.
    assert {c.tool_name for c in calls} == {"search"}
    args = [json.dumps(c.input, sort_keys=True) for c in calls]
    assert len(set(args)) == 1, f"expected identical args, got {set(args)}"
    assert json.loads(args[0]) == {"query": "market size of widget X"}
    # Each call succeeded, and each returned the same result.
    assert all(c.status == "success" for c in calls), "every call must succeed"
    results = {json.dumps(c.parsed_output, sort_keys=True) for c in calls}
    assert len(results) == 1, "the stub must return the same result every time"

    # The tracked state field never changed: 'findings' was empty at every step.
    history = _findings_history(result)
    assert history, "state history must be recorded"
    assert all(f == () for f in history), f"findings changed: {history}"
    assert result.trace.final_state["findings"] == []
    # The run terminated via the step cap, not a recursion error.
    assert result.trace.final_state["status"] == "gave_up"

    # The planted cause is caught deterministically (R15), as SUSPECTED.
    repeated = [f for f in result.findings if f.rule_id == "repeated_tool_call"]
    assert repeated, f"repeated_tool_call must fire; have {_non_global_rule_ids(result)}"
    assert repeated[0].status == FindingStatus.SUSPECTED


def test_a09_control_has_distinct_calls_and_changing_state():
    """A09 control: 3 calls with distinct args and state changing between them."""
    result = _record(A09_CONTROL)
    assert result.trace.completed and not result.trace.failed

    calls = result.trace.tool_calls
    assert len(calls) == 3, f"expected 3 tool calls, got {len(calls)}"
    assert {c.tool_name for c in calls} == {"search"}
    args = [json.dumps(c.input, sort_keys=True) for c in calls]
    assert len(set(args)) == 3, f"expected distinct args, got {args}"

    # The tracked state field changed between calls: it grew by one each step.
    history = _findings_history(result)
    non_empty = [f for f in history if f]
    assert non_empty, "findings must be recorded in state history"
    lengths = sorted({len(f) for f in non_empty})
    assert lengths == [1, 2], f"findings must grow 1 -> 2, got {lengths}"
    assert list(non_empty[-1]) == [
        "Widget X market size is USD 1.2B.",
        "Widget Y market size is USD 0.7B.",
    ]

    # The negative control must not look like a loop: no repeated-call finding.
    assert "repeated_tool_call" not in _non_global_rule_ids(result)


def test_a09_control_manifest_matches():
    """The control's recorded findings agree with its manifest (expected none)."""
    result = _record(A09_CONTROL)
    manifest = load_manifest(A09_CONTROL)
    assert manifest["expected_failure"] == "none"
    cmp = compare(manifest, result)
    assert cmp.status == "match", (
        f"{cmp.status} missing={cmp.missing} extra={cmp.extra}"
    )


# --------------------------------------------------------------------- A10 failing-call loop / recovery control


def _tool_error_text(call) -> list[str]:
    return [e.error_message for e in call.errors]


def test_a10_loop_has_ten_identical_failing_calls():
    """A10 loop: 10 identical (name, args) calls, every one failing identically."""
    result = _record(A10_LOOP)
    assert result.trace.completed and not result.trace.failed

    calls = result.trace.tool_calls
    assert len(calls) == 10, f"expected 10 tool calls, got {len(calls)}"
    # Every call is fetch_url with byte-identical arguments.
    assert {c.tool_name for c in calls} == {"fetch_url"}
    args = [json.dumps(c.input, sort_keys=True) for c in calls]
    assert len(set(args)) == 1, f"expected identical args, got {set(args)}"
    assert json.loads(args[0]) == {"url": "htp:/example..com/page"}
    # No call succeeds; every call failed with the identical error text.
    assert all(c.status == "failed" for c in calls), "every call must fail"
    errors = [tuple(_tool_error_text(c)) for c in calls]
    assert len(set(errors)) == 1, f"expected identical errors, got {set(errors)}"
    assert errors[0] == ("Invalid URL: no scheme or host",)
    # The run terminated via the step cap, not a recursion error.
    assert result.trace.final_state["status"] == "gave_up"

    # The repeated failing call is flagged (R15), as SUSPECTED.
    repeated = [f for f in result.findings if f.rule_id == "repeated_tool_call"]
    assert repeated, f"repeated_tool_call must fire; have {_non_global_rule_ids(result)}"
    assert repeated[0].status == FindingStatus.SUSPECTED


def test_a10_control_recovers_from_a_single_failure():
    """A10 control: 2 calls, different args, first errors, second succeeds."""
    result = _record(A10_CONTROL)
    assert result.trace.completed and not result.trace.failed

    calls = result.trace.tool_calls
    assert len(calls) == 2, f"expected 2 tool calls, got {len(calls)}"
    assert {c.tool_name for c in calls} == {"fetch_url"}
    args = [json.dumps(c.input, sort_keys=True) for c in calls]
    assert len(set(args)) == 2, f"expected distinct args, got {args}"

    first, second = calls
    assert first.status == "failed"
    assert _tool_error_text(first) == ["Invalid URL: no scheme or host"]
    assert second.status == "success"
    assert json.loads(args[1]) == {"url": "https://example.com/page"}

    # A single failure followed by a changed, successful retry is not a loop.
    assert "repeated_tool_call" not in _non_global_rule_ids(result)


def test_a10_control_manifest_matches():
    """The control's recorded findings agree with its manifest (expected none)."""
    result = _record(A10_CONTROL)
    manifest = load_manifest(A10_CONTROL)
    assert manifest["expected_failure"] == "none"
    cmp = compare(manifest, result)
    assert cmp.status == "match", (
        f"{cmp.status} missing={cmp.missing} extra={cmp.extra}"
    )
