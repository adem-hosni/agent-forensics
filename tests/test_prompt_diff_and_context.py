from __future__ import annotations

from datetime import datetime, timezone, timedelta
from uuid import uuid4

from agent_forensics.analysis.context_checks import detect_context_issues
from agent_forensics.analysis.context_config import (
    ContextChecksConfig,
    PromptDiffConfig,
)
from agent_forensics.analysis.prompt_diff import diff_assembled_prompts
from agent_forensics.analysis.findings import FindingStatus
from agent_forensics.events import LLMCall, NodeExecution, ToolCall, WorkflowTrace

BASE = datetime(2024, 1, 1, tzinfo=timezone.utc)


def _node(name: str, run_id=None):
    return NodeExecution(
        name=name,
        run_id=run_id or uuid4(),
        parent_run_id=None,
        start_time=BASE,
        end_time=BASE,
    )


def _call(
    *,
    node_run_id=None,
    messages=None,
    model_name="gpt-4o",
    usage=None,
    run_id=None,
    started_at=None,
):
    return LLMCall(
        model_name=model_name,
        provider="openai",
        llm_config={},
        run_id=run_id or uuid4(),
        parent_run_id=node_run_id,
        start_time=started_at or BASE,
        end_time=started_at or BASE,
        prompts={"messages": messages or []},
        responses={
            "generations": [
                [
                    {
                        "message": {"content": "ok"},
                        "generation_info": {"finish_reason": "stop"},
                    }
                ]
            ]
        },
        token_usage=usage or {},
        generation_info={"finish_reason": "stop"},
    )


def _trace(
    *,
    llm_calls,
    nodes=None,
    tool_calls=None,
    errors=None,
    final_state=None,
    completed=True,
    had_error=False,
):
    return WorkflowTrace(
        run_id=uuid4(),
        start_time=BASE,
        end_time=BASE,
        completed=completed,
        failed=not completed,
        had_error=had_error,
        nodes=nodes or [],
        llm_calls=llm_calls,
        tool_calls=tool_calls or [],
        errors=errors or [],
        final_state=final_state,
        graph_topology={"nodes": [{"id": "agent"}], "edges": []},
    )


def _by_rule(bundle, rid):
    return [f for f in bundle.findings if f.rule_id == rid]


# --- prompt_diff -----------------------------------------------------


def test_prompt_diff_identical_segments_ruled_out():
    node = _node("agent")
    msgs = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "hi"},
    ]
    a = _trace(llm_calls=[_call(node_run_id=node.run_id, messages=msgs)], nodes=[node])
    b = _trace(llm_calls=[_call(node_run_id=node.run_id, messages=msgs)], nodes=[node])
    bundle = diff_assembled_prompts(a, b)
    assert _by_rule(bundle, "prompt_diff.segment_added") == []
    assert _by_rule(bundle, "prompt_diff.segment_removed") == []
    assert _by_rule(bundle, "prompt_diff.segment_changed") == []
    # No CONFIRMED finding may exist for a zero-delta comparison.
    assert _by_rule(bundle, "prompt_diff.segment_counts") == []
    assert not [
        f
        for f in bundle.findings
        if f.status in (FindingStatus.CONFIRMED, FindingStatus.SUSPECTED)
    ]
    assert bundle.ruled_out


def test_prompt_diff_added_segment():
    node = _node("agent")
    a = _trace(
        llm_calls=[
            _call(
                node_run_id=node.run_id,
                messages=[
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "hi"},
                    {"role": "user", "content": "extra context"},
                ],
            )
        ],
        nodes=[node],
    )
    b = _trace(
        llm_calls=[
            _call(
                node_run_id=node.run_id,
                messages=[
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "hi"},
                ],
            )
        ],
        nodes=[node],
    )
    fs = _by_rule(diff_assembled_prompts(a, b), "prompt_diff.segment_added")
    assert len(fs) == 1


def test_prompt_diff_changed_segment():
    node = _node("agent")
    a = _trace(
        llm_calls=[
            _call(
                node_run_id=node.run_id,
                messages=[
                    {"role": "system", "content": "You are aggressive."},
                    {"role": "user", "content": "hi"},
                ],
            )
        ],
        nodes=[node],
    )
    b = _trace(
        llm_calls=[
            _call(
                node_run_id=node.run_id,
                messages=[
                    {"role": "system", "content": "You are helpful."},
                    {"role": "user", "content": "hi"},
                ],
            )
        ],
        nodes=[node],
    )
    fs = _by_rule(diff_assembled_prompts(a, b), "prompt_diff.segment_changed")
    assert len(fs) == 1


def test_prompt_diff_call_count_mismatch():
    node = _node("agent")
    msgs = [{"role": "user", "content": "hi"}]
    a = _trace(
        llm_calls=[
            _call(node_run_id=node.run_id, messages=msgs),
            _call(node_run_id=node.run_id, messages=msgs),
        ],
        nodes=[node],
    )
    b = _trace(llm_calls=[_call(node_run_id=node.run_id, messages=msgs)], nodes=[node])
    fs = _by_rule(diff_assembled_prompts(a, b), "prompt_diff.call_count_mismatch")
    assert len(fs) == 1


def test_prompt_diff_volatile_not_triggered():
    node = _node("agent")
    a = _trace(
        llm_calls=[
            _call(
                node_run_id=node.run_id,
                messages=[
                    {
                        "role": "user",
                        "content": "uuid 11111111-1111-1111-1111-111111111111",
                    },
                ],
            )
        ],
        nodes=[node],
    )
    b = _trace(
        llm_calls=[
            _call(
                node_run_id=node.run_id,
                messages=[
                    {
                        "role": "user",
                        "content": "uuid 22222222-2222-2222-2222-222222222222",
                    },
                ],
            )
        ],
        nodes=[node],
    )
    bundle = diff_assembled_prompts(a, b)
    assert _by_rule(bundle, "prompt_diff.segment_changed") == []


# --- context_checks --------------------------------------------------


def test_context_missing_system_prompt():
    node = _node("agent")
    trace = _trace(
        llm_calls=[
            _call(
                node_run_id=node.run_id,
                messages=[
                    {"role": "user", "content": "hi"},
                ],
            )
        ],
        nodes=[node],
        completed=False,
        had_error=True,
    )
    fs = _by_rule(detect_context_issues(trace), "context_checks.missing_system_prompt")
    assert len(fs) == 1


def test_context_truncation_marker():
    node = _node("agent")
    trace = _trace(
        llm_calls=[
            _call(
                node_run_id=node.run_id,
                messages=[
                    {"role": "system", "content": "s"},
                    {
                        "role": "tool",
                        "content": "lots of data ... [truncated]",
                        "tool_call_id": "tc1",
                    },
                ],
            )
        ],
        nodes=[node],
        completed=False,
        had_error=True,
    )
    fs = _by_rule(detect_context_issues(trace), "context_checks.truncation_marker")
    assert len(fs) == 1


def test_context_orphan_tool_result():
    node = _node("agent")
    trace = _trace(
        llm_calls=[
            _call(
                node_run_id=node.run_id,
                messages=[
                    {"role": "system", "content": "s"},
                    {"role": "tool", "content": "result", "tool_call_id": "ghost"},
                ],
            )
        ],
        nodes=[node],
        completed=False,
        had_error=True,
    )
    fs = _by_rule(detect_context_issues(trace), "context_checks.orphan_tool_result")
    assert len(fs) == 1


def test_context_state_message_not_in_prompt_fires_when_result_dropped():
    """A tool result that existed before the prompt but is absent from it is flagged.

    Mirrors A07: the KB tool result sits mid-history; the prompt contains the
    messages before and after it, so it was clearly available yet was dropped.
    """
    node = _node("agent")
    prompt_msgs = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "do the thing"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "tc1", "name": "kb", "args": {}}]},
        # tool result for tc1 is missing here (assembly bug)
        {"role": "assistant", "content": "", "tool_calls": [{"id": "tc2", "name": "act", "args": {}}]},
    ]
    trace = _trace(
        llm_calls=[_call(node_run_id=node.run_id, messages=prompt_msgs)],
        nodes=[node],
        final_state={
            "messages": [
                {"type": "system", "content": "s"},
                {"type": "human", "content": "do the thing"},
                {"type": "ai", "content": "", "tool_calls": [{"id": "tc1", "name": "kb", "args": {}}]},
                {"type": "tool", "content": "KB: not refundable", "tool_call_id": "tc1"},
                {"type": "ai", "content": "", "tool_calls": [{"id": "tc2", "name": "act", "args": {}}]},
            ]
        },
    )
    fs = _by_rule(
        detect_context_issues(trace), "context_checks.state_message_not_in_prompt"
    )
    assert len(fs) == 1


def test_context_state_message_not_in_prompt_silent_on_complete_history():
    """No finding when every pre-prompt message made it into the prompt.

    The full history (including the assistant answer produced after the prompt)
    lands in final_state; messages generated after the prompt must not be counted
    as "missing" — this is the regression guard for the old global false positive.
    """
    node = _node("agent")
    history = [
        {"type": "system", "content": "s"},
        {"type": "human", "content": "do the thing"},
        {"type": "ai", "content": "", "tool_calls": [{"id": "tc1", "name": "kb", "args": {}}]},
        {"type": "tool", "content": "KB: not refundable", "tool_call_id": "tc1"},
    ]
    # The prompt carries exactly those four messages (system + 3 history); the
    # final answer is appended afterwards and must not be required in the prompt.
    prompt_msgs = [
        dict(m) if m["type"] != "ai" else {"role": "assistant", "content": "", "tool_calls": m["tool_calls"]}
        for m in history
    ]
    trace = _trace(
        llm_calls=[_call(node_run_id=node.run_id, messages=prompt_msgs)],
        nodes=[node],
        final_state={
            "messages": history + [{"type": "ai", "content": "done"}]
        },
    )
    assert _by_rule(
        detect_context_issues(trace), "context_checks.state_message_not_in_prompt"
    ) == []


def test_context_state_message_not_in_prompt_silent_when_system_injected():
    """No finding when assembly injects a system message not in the history.

    A03/A07 prepend a system message during assembly; the prompt then has one
    more message than the history it was built from. The rule must not treat the
    extra history message as dropped.
    """
    node = _node("agent")
    history = [
        {"type": "human", "content": "do the thing"},
        {"type": "ai", "content": "", "tool_calls": [{"id": "tc1", "name": "kb", "args": {}}]},
        {"type": "tool", "content": "KB: not refundable", "tool_call_id": "tc1"},
    ]
    prompt_msgs = [
        {"role": "system", "content": "injected system"},
        {"role": "user", "content": "do the thing"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "tc1", "name": "kb", "args": {}}]},
        {"role": "tool", "content": "KB: not refundable", "tool_call_id": "tc1"},
    ]
    trace = _trace(
        llm_calls=[_call(node_run_id=node.run_id, messages=prompt_msgs)],
        nodes=[node],
        final_state={"messages": history + [{"type": "ai", "content": "done"}]},
    )
    assert _by_rule(
        detect_context_issues(trace), "context_checks.state_message_not_in_prompt"
    ) == []


def test_context_token_budget_known_model():
    node = _node("agent")
    # ~200k chars → ~50k tokens; gpt-4o window=128000, ratio ~0.39 < 0.85.
    big = "x" * 20_000
    trace = _trace(
        llm_calls=[
            _call(
                node_run_id=node.run_id,
                messages=[
                    {"role": "system", "content": "s"},
                    {"role": "user", "content": big},
                ],
                model_name="gpt-4o",
            )
        ],
        nodes=[node],
        completed=False,
        had_error=True,
    )
    bundle = detect_context_issues(trace)
    assert _by_rule(bundle, "context_checks.token_budget_total") == []


def test_context_token_budget_over_threshold():
    node = _node("agent")
    # ~500k chars → ~125k tokens; gpt-4o 128k → ~0.976 > 0.85.
    big = "x" * 500_000
    trace = _trace(
        llm_calls=[
            _call(
                node_run_id=node.run_id,
                messages=[
                    {"role": "user", "content": big},
                ],
                model_name="gpt-4o",
            )
        ],
        nodes=[node],
        completed=False,
        had_error=True,
    )
    fs = _by_rule(detect_context_issues(trace), "context_checks.token_budget_total")
    assert len(fs) == 1


def test_context_token_budget_unknown_model_unresolved():
    node = _node("agent")
    trace = _trace(
        llm_calls=[
            _call(
                node_run_id=node.run_id,
                messages=[
                    {"role": "user", "content": "hi"},
                ],
                model_name="some-unknown-model",
            )
        ],
        nodes=[node],
        completed=False,
        had_error=True,
    )
    fs = _by_rule(detect_context_issues(trace), "context_checks.token_budget")
    assert len(fs) == 1 and fs[0].status.value == "UNRESOLVED"


def test_context_duplicate_segment():
    node = _node("agent")
    payload = "the same long message repeated in the prompt " * 2
    trace = _trace(
        llm_calls=[
            _call(
                node_run_id=node.run_id,
                messages=[
                    {"role": "system", "content": "s"},
                    {"role": "user", "content": payload},
                    {"role": "user", "content": payload},
                ],
            )
        ],
        nodes=[node],
        completed=False,
        had_error=True,
    )
    fs = _by_rule(detect_context_issues(trace), "context_checks.duplicate_segment")
    assert len(fs) == 1


def test_context_contradictory_value():
    node = _node("agent")
    trace = _trace(
        llm_calls=[
            _call(
                node_run_id=node.run_id,
                messages=[
                    {"role": "system", "content": "s"},
                    {"role": "user", "content": "amount: 100"},
                    {"role": "tool", "content": "amount: 500", "tool_call_id": "tc1"},
                ],
            )
        ],
        nodes=[node],
        completed=False,
        had_error=True,
    )
    fs = _by_rule(
        detect_context_issues(trace), "context_checks.contradictory_value.amount"
    )
    assert len(fs) == 1


def test_context_partial_chunk_always_unresolved():
    node = _node("agent")
    trace = _trace(
        llm_calls=[
            _call(
                node_run_id=node.run_id,
                messages=[
                    {"role": "user", "content": "hi"},
                ],
            )
        ],
        nodes=[node],
        completed=False,
        had_error=True,
    )
    fs = _by_rule(detect_context_issues(trace), "context_checks.partial_chunk")
    assert len(fs) == 1 and fs[0].status.value == "UNRESOLVED"


def test_context_ungrounded_argument():
    node = _node("agent")
    # Model calls a tool with an argument value never seen prior.
    tool = ToolCall(
        tool_name="get_weather",
        tool_call_id="tc1",
        run_id=uuid4(),
        parent_run_id=node.run_id,
        start_time=BASE,
        end_time=BASE,
        input={"location": "Atlantis-is-real-42"},
        raw_output="sunny",
    )
    trace = _trace(
        nodes=[node],
        llm_calls=[
            _call(
                node_run_id=node.run_id,
                messages=[
                    {"role": "system", "content": "s"},
                    {"role": "user", "content": "weather?"},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "tc1",
                                "name": "get_weather",
                                "args": {"location": "Atlantis-is-real-42"},
                            }
                        ],
                    },
                ],
            )
        ],
        tool_calls=[tool],
        completed=False,
        had_error=True,
    )
    fs = _by_rule(detect_context_issues(trace), "context_checks.ungrounded_argument")
    assert len(fs) == 1


def test_context_determinism():
    node = _node("agent")
    trace = _trace(
        llm_calls=[
            _call(
                node_run_id=node.run_id,
                messages=[
                    {"role": "user", "content": "hi"},
                ],
            )
        ],
        nodes=[node],
        completed=False,
        had_error=True,
    )
    a = detect_context_issues(trace).model_dump(mode="json")
    b = detect_context_issues(trace).model_dump(mode="json")
    assert a == b
