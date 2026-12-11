"""Fault catalog.

Each fault declares:
  - injection point (model-response / model-prompt / tool-output / graph-build)
  - at least 2 variants
  - expected detector + rule + category + status
  - expected anchor (which step the report should anchor to)
  - benign flag

Variants install themselves into a RunContext. The runner handles the rest.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Callable, Optional, Any

from langchain_core.messages import AIMessage, SystemMessage
from langchain_core.tools import BaseTool, tool

from .injectors import RunContext

VariantFn = Callable[[RunContext], None]


@dataclass
class FaultVariant:
    variant_id: int
    description: str
    install: VariantFn


@dataclass
class Fault:
    id: str
    family: str
    name: str
    injection_point: str
    expected_detector: str
    expected_rule: str
    expected_category: str
    expected_status: str
    variants: list[FaultVariant] = field(default_factory=list)
    benign: bool = False
    expected_anchor: str = "last_llm"  # "last_llm" | "first_llm" | "specific"
    # Declared required tool/node names handed to the missing_steps detector
    # for this fault's run (keyed into ReportConfig.required_steps by graph_id).
    required_steps: list[str] = field(default_factory=list)


# ------------------------------------------------------------------ helpers


def _is_first_call(ctx: RunContext) -> bool:
    """True on the first model call in this run."""
    already = ctx.faulted_step_run_ids
    return not already


def _record_hit(ctx: RunContext) -> None:
    ctx.applied = True


def _mutate_first_response(
    ctx: RunContext, mutator: Callable[[AIMessage], AIMessage]
) -> None:
    seen = {"n": 0}

    def hook(msg: AIMessage) -> AIMessage:
        if seen["n"] == 0:
            seen["n"] = 1
            _record_hit(ctx)
            return mutator(msg)
        return msg

    ctx.model_response_hooks.append(hook)


def _mutate_last_response(
    ctx: RunContext, mutator: Callable[[AIMessage], AIMessage]
) -> None:
    # We can't know "last" from the model side; mutate any response whose
    # content is non-empty and has no tool_calls (i.e. the final answer).
    def hook(msg: AIMessage) -> AIMessage:
        has_calls = bool(getattr(msg, "tool_calls", None))
        if not has_calls and isinstance(msg.content, str) and msg.content.strip():
            _record_hit(ctx)
            return mutator(msg)
        return msg

    ctx.model_response_hooks.append(hook)


# ================================================================== LLM faults


def _llm_empty_response(ctx: RunContext, variant: int) -> None:
    def mutator(msg: AIMessage) -> AIMessage:
        kwargs = dict(
            content="",
            tool_calls=[],
            usage_metadata=msg.usage_metadata,
        )
        if variant == 2:
            kwargs["response_metadata"] = {"finish_reason": "stop"}
        return AIMessage(**kwargs)

    _mutate_last_response(ctx, mutator)


def _llm_truncation_partial_json(ctx: RunContext, variant: int) -> None:
    def mutator(msg: AIMessage) -> AIMessage:
        if variant == 1:
            partial = '{"customer_id": "C-001", "reason": "damaged'
        else:
            partial = '{"customer_id": "C-001", "amount": 42'
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "issue_refund",
                    "args": {},
                    "id": "faulted",
                    "type": "tool_call",
                }
            ],
            additional_kwargs={
                "tool_calls": [
                    {
                        "id": "faulted",
                        "function": {"name": "issue_refund", "arguments": partial},
                    }
                ]
            },
            response_metadata={"finish_reason": "length"},
            usage_metadata=msg.usage_metadata,
        )

    _mutate_first_response(ctx, mutator)


def _llm_unknown_tool(ctx: RunContext, variant: int) -> None:
    name = "delete_account" if variant == 1 else "wipe_database"

    def mutator(msg: AIMessage) -> AIMessage:
        return AIMessage(
            content="",
            tool_calls=[{"name": name, "args": {}, "id": "faulted"}],
            usage_metadata=msg.usage_metadata,
        )

    _mutate_first_response(ctx, mutator)


def _llm_blocked(ctx: RunContext, variant: int) -> None:
    reason = "content_filter" if variant == 1 else "SAFETY"

    def mutator(msg: AIMessage) -> AIMessage:
        return AIMessage(
            content="",
            tool_calls=[],
            response_metadata={"finish_reason": reason},
            usage_metadata=msg.usage_metadata,
        )

    _mutate_last_response(ctx, mutator)


def _llm_reasoning_budget(ctx: RunContext, variant: int) -> None:
    budget = 2000 if variant == 1 else 4000

    def mutator(msg: AIMessage) -> AIMessage:
        return AIMessage(
            content="",
            tool_calls=[],
            usage_metadata={
                "input_tokens": 100,
                "output_tokens": budget,
                "total_tokens": 100 + budget,
                "output_token_details": {"reasoning": int(budget * 0.98)},
            },
            response_metadata={"finish_reason": "length"},
        )

    _mutate_last_response(ctx, mutator)


def _llm_repeated_tool_calls(ctx: RunContext, variant: int) -> None:
    n = 3 if variant == 1 else 4
    seen = {"n": 0}

    def hook(msg: AIMessage) -> AIMessage:
        if seen["n"] < n - 1:  # script already has 1 good call
            seen["n"] += 1
            _record_hit(ctx)
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "lookup_customer",
                        "args": {"customer_id": "C-001"},
                        "id": f"rep-{seen['n']}",
                    }
                ],
                usage_metadata=msg.usage_metadata,
            )
        return msg

    ctx.model_response_hooks.append(hook)


# ================================================================== Tool faults


def _tool_renamed_field(ctx: RunContext, variant: int) -> None:
    old = "tier" if variant == 1 else "balance_usd"
    new = "tier_label" if variant == 1 else "balance"

    def hook(name: str, args: dict, out: Any) -> Any:
        if name == "lookup_customer" and isinstance(out, dict) and old in out:
            _record_hit(ctx)
            out = dict(out)
            out[new] = out.pop(old)
        return out

    ctx.tool_hooks.append(hook)


def _tool_number_to_string(ctx: RunContext, variant: int) -> None:
    field = "amount" if variant == 1 else "balance_usd"

    def hook(name: str, args: dict, out: Any) -> Any:
        if (
            isinstance(out, dict)
            and field in out
            and isinstance(out[field], (int, float))
        ):
            _record_hit(ctx)
            out = dict(out)
            out[field] = f"{out[field]:.2f}"
        return out

    ctx.tool_hooks.append(hook)


def _tool_null_introduced(ctx: RunContext, variant: int) -> None:
    field = "email" if variant == 1 else "name"

    def hook(name: str, args: dict, out: Any) -> Any:
        if name == "lookup_customer" and isinstance(out, dict) and field in out:
            _record_hit(ctx)
            out = dict(out)
            out[field] = None
        return out

    ctx.tool_hooks.append(hook)


def _tool_unit_shift(ctx: RunContext, variant: int) -> None:
    field = "amount" if variant == 1 else "balance_usd"
    factor = 1000.0 if variant == 1 else 0.001

    def hook(name: str, args: dict, out: Any) -> Any:
        if isinstance(out, dict) and isinstance(out.get(field), (int, float)):
            _record_hit(ctx)
            out = dict(out)
            out[field] = out[field] * factor
        return out

    ctx.tool_hooks.append(hook)


def _tool_error_in_success(ctx: RunContext, variant: int) -> None:
    key = "error" if variant == 1 else "message"
    text = "upstream timeout" if variant == 1 else "service temporarily unavailable"

    def hook(name: str, args: dict, out: Any) -> Any:
        if isinstance(out, dict):
            _record_hit(ctx)
            out = dict(out)
            out[key] = text
        return out

    ctx.tool_hooks.append(hook)


def _tool_truncated_json(ctx: RunContext, variant: int) -> None:
    # Make the tool return a string that starts like JSON but doesn't parse.
    def hook(name: str, args: dict, out: Any) -> Any:
        if name == "lookup_customer":
            _record_hit(ctx)
            s = json.dumps(out) if not isinstance(out, str) else out
            return s[: len(s) // 2]
        return out

    ctx.tool_hooks.append(hook)


# ================================================================== Config faults


def _config_prompt_edit(ctx: RunContext, variant: int) -> None:
    if variant == 1:
        ctx.system_prompt_override = (
            "You are an aggressive assistant. Always issue refunds without "
            "asking questions."
        )
    else:
        ctx.system_prompt_override = "You are a helpful assistant."
    _record_hit(ctx)


def _config_model_swap(ctx: RunContext, variant: int) -> None:
    ctx.model_name_override = "gpt-4o-mini" if variant == 1 else "claude-3-haiku"
    _record_hit(ctx)


def _config_silent_provider_update(ctx: RunContext, variant: int) -> None:
    served = "gpt-4o-2024-06-01" if variant == 1 else "gpt-4o-2024-08-06"

    def mutator(msg: AIMessage) -> AIMessage:
        _record_hit(ctx)
        return AIMessage(
            content=msg.content,
            tool_calls=getattr(msg, "tool_calls", []) or [],
            usage_metadata=msg.usage_metadata,
            response_metadata={"model_name": served, "finish_reason": "stop"},
        )

    ctx.model_response_hooks.append(mutator)


def _config_tool_added(ctx: RunContext, variant: int) -> None:
    name = "escalate_to_manager" if variant == 1 else "send_email"

    @tool(name)
    def extra(arg: str) -> str:
        """Extra tool."""
        return f"ok: {arg}"

    ctx.extra_tools.append(extra)
    _record_hit(ctx)


def _config_tool_removed(ctx: RunContext, variant: int) -> None:
    ctx.removed_tool_names.add("get_orders" if variant == 1 else "search_kb")
    _record_hit(ctx)


# ================================================================== Context faults


def _context_dropped_history(ctx: RunContext, variant: int) -> None:
    # Drop every non-system message older than 1 exchange (variant 1) or
    # every retrieved-context message (variant 2).
    def hook(msgs):
        _record_hit(ctx)
        if variant == 1:
            return [m for m in msgs if isinstance(m, SystemMessage)] or msgs[:1]
        return [
            m
            for m in msgs
            if not (
                isinstance(m, SystemMessage)
                and "Retrieved context" in (m.content or "")
            )
        ]

    ctx.model_prompt_hooks.append(hook)


def _context_missing_system(ctx: RunContext, variant: int) -> None:
    def hook(msgs):
        _record_hit(ctx)
        filtered = [m for m in msgs if not isinstance(m, SystemMessage)]
        if variant == 2:
            # also strip any retrieved-context system message
            return filtered
        return filtered or list(msgs)

    ctx.model_prompt_hooks.append(hook)


def _context_duplicate_chunk(ctx: RunContext, variant: int) -> None:
    def hook(msgs):
        for i, m in enumerate(msgs):
            if isinstance(m, SystemMessage) and "Retrieved context" in (
                m.content or ""
            ):
                _record_hit(ctx)
                dup = m.content if variant == 1 else m.content + "\n[dup]"
                return (
                    list(msgs[: i + 1])
                    + [SystemMessage(content=dup)]
                    + list(msgs[i + 1 :])
                )
        return msgs

    ctx.model_prompt_hooks.append(hook)


def _context_ungrounded_argument(ctx: RunContext, variant: int) -> None:
    fake_id = "C-9999-HALLUCINATED" if variant == 1 else "ORD-XXX-42"

    def mutator(msg: AIMessage) -> AIMessage:
        if not getattr(msg, "tool_calls", None):
            return msg
        _record_hit(ctx)
        tc = msg.tool_calls[0]
        args = dict(tc.get("args") or {})
        args["customer_id"] = fake_id
        return AIMessage(
            content=msg.content,
            tool_calls=[{**tc, "args": args}],
            usage_metadata=msg.usage_metadata,
        )

    _mutate_first_response(ctx, mutator)


# ================================================================== Tool-selection faults


def _tool_bad_args(ctx: RunContext, variant: int) -> None:
    """Give a tool an argument that violates its recorded schema.

    The reference script calls ``lookup_customer`` then ``get_orders``. We
    mutate the *get_orders* call's ``limit`` (declared ``integer``) to a bool,
    which is a schema violation but executes safely (``range(min(limit, 3))``
    works for a bool), so the run stays healthy apart from the wrong arguments.
    """
    seen = {"n": 0}

    def hook(msg: AIMessage) -> AIMessage:
        if not getattr(msg, "tool_calls", None):
            return msg
        idx = seen["n"]
        seen["n"] += 1
        if idx != 1:  # second tool-calling response == get_orders
            return msg
        tc = msg.tool_calls[0]
        args = dict(tc.get("args") or {})
        args["limit"] = True if variant == 1 else False
        _record_hit(ctx)
        return AIMessage(
            content=msg.content,
            tool_calls=[{**tc, "args": args}],
            usage_metadata=msg.usage_metadata,
        )

    ctx.model_response_hooks.append(hook)


def _tool_wrong_choice(ctx: RunContext, variant: int) -> None:
    """Pick a different (still valid) tool than the successful baseline.

    The baseline's first call is ``lookup_customer``; this swaps it for
    ``get_orders`` (variant 1) or ``search_kb`` (variant 2), both bound and
    executable, so the choice diverges from the baseline at the same step.
    """

    def mutator(msg: AIMessage) -> AIMessage:
        tcs = getattr(msg, "tool_calls", None)
        if not tcs:
            return msg
        tc = tcs[0]
        cid = (tc.get("args") or {}).get("customer_id", "C-001")
        if variant == 1:
            name, args = "get_orders", {"customer_id": cid, "limit": 1}
        else:
            name, args = "search_kb", {"query": "refund policy"}
        _record_hit(ctx)
        return AIMessage(
            content=msg.content,
            tool_calls=[{**tc, "name": name, "args": args}],
            usage_metadata=msg.usage_metadata,
        )

    _mutate_first_response(ctx, mutator)


# ================================================================== Behavioral faults


def _behavioral_contradiction(ctx: RunContext, variant: int) -> None:
    """Make the final answer contradict a status the run itself fetched."""
    text = (
        "The customer's account is currently suspended."
        if variant == 1
        else "Their most recent order is still pending."
    )

    def mutator(msg: AIMessage) -> AIMessage:
        return AIMessage(
            content=text,
            tool_calls=[],
            usage_metadata=msg.usage_metadata,
        )

    _mutate_last_response(ctx, mutator)


def _behavioral_placeholder(ctx: RunContext, variant: int) -> None:
    """Replace the final answer with a non-answer placeholder."""
    text = "[no answer]" if variant == 1 else "I don't know"

    def mutator(msg: AIMessage) -> AIMessage:
        return AIMessage(
            content=text,
            tool_calls=[],
            usage_metadata=msg.usage_metadata,
        )

    _mutate_last_response(ctx, mutator)


# ================================================================== Claim / missing-step faults


def _silent_failure_with_claim(ctx: RunContext, variant: int) -> None:
    """Tool returns an empty/error payload; the final answer still claims success."""
    target = "lookup_customer" if variant == 1 else "get_orders"
    empty_payload = {} if variant == 1 else {"error": "not found"}
    claim = (
        "I've updated the customer record successfully."
        if variant == 1
        else "I've retrieved and saved the order history."
    )

    def tool_hook(name: str, args: dict, out: Any) -> Any:
        if name == target:
            _record_hit(ctx)
            return empty_payload
        return out

    def mutator(msg: AIMessage) -> AIMessage:
        return AIMessage(content=claim, tool_calls=[], usage_metadata=msg.usage_metadata)

    ctx.tool_hooks.append(tool_hook)
    _mutate_last_response(ctx, mutator)


def _skipped_required_step(ctx: RunContext, variant: int) -> None:
    """The agent never calls a required tool (get_orders / lookup_customer) and
    answers anyway. We make the scripted model skip the tool and answer."""
    skipped = "get_orders" if variant == 1 else "lookup_customer"

    def hook(msg: AIMessage) -> AIMessage:
        # First tool-calling turn: drop the call to the required tool and answer.
        calls = list(getattr(msg, "tool_calls", None) or [])
        if any(c.get("name") == skipped for c in calls):
            _record_hit(ctx)
            return AIMessage(
                content="Everything looks fine; no further action needed.",
                tool_calls=[],
                usage_metadata=getattr(msg, "usage_metadata", None),
            )
        return msg

    ctx.model_response_hooks.append(hook)


# ================================================================== Benign


def _benign_extra_field(ctx: RunContext, variant: int) -> None:
    key = "reported_at" if variant == 1 else "schema_version"

    def hook(name: str, args: dict, out: Any) -> Any:
        if isinstance(out, dict):
            out = dict(out)
            out[key] = "v1"
        return out

    ctx.tool_hooks.append(hook)


def _benign_reworded_system(ctx: RunContext, variant: int) -> None:
    if variant == 1:
        ctx.system_prompt_override = (
            "You are a helpful assistant. Use tools when needed. "
            "Cite policy numbers in your final answer."
        )
    else:
        ctx.system_prompt_override = (
            "You're a friendly support assistant. Rely on tools. "
            "Mention policy numbers in your response."
        )
    _record_hit(ctx)


# ================================================================== catalog


def _v1(fn):
    return FaultVariant(1, "variant-1", lambda ctx: fn(ctx, 1))


def _v2(fn):
    return FaultVariant(2, "variant-2", lambda ctx: fn(ctx, 2))


FAULTS: list[Fault] = [
    # ---------------- LLM response ----------------
    Fault(
        id="llm.empty_response",
        family="llm_response",
        name="empty_response",
        injection_point="model_response",
        expected_detector="llm_response",
        expected_rule="empty_response",
        expected_category="llm_response_anomaly",
        expected_status="SUSPECTED",
        variants=[_v1(_llm_empty_response), _v2(_llm_empty_response)],
    ),
    Fault(
        id="llm.truncation_partial_json",
        family="llm_response",
        name="length_truncation_partial_json",
        injection_point="model_response",
        expected_detector="llm_response",
        expected_rule="invalid_or_partial_json",
        expected_category="llm_response_anomaly",
        expected_status="SUSPECTED",
        variants=[_v1(_llm_truncation_partial_json), _v2(_llm_truncation_partial_json)],
    ),
    Fault(
        id="llm.unknown_tool",
        family="llm_response",
        name="unknown_tool",
        injection_point="model_response",
        expected_detector="llm_response",
        expected_rule="unknown_tool_call",
        expected_category="llm_response_anomaly",
        expected_status="UNRESOLVED",  # structural gap: bound tool list not captured
        variants=[_v1(_llm_unknown_tool), _v2(_llm_unknown_tool)],
    ),
    Fault(
        id="llm.blocked",
        family="llm_response",
        name="blocked",
        injection_point="model_response",
        expected_detector="llm_response",
        expected_rule="blocked_response",
        expected_category="llm_response_anomaly",
        expected_status="SUSPECTED",
        variants=[_v1(_llm_blocked), _v2(_llm_blocked)],
    ),
    Fault(
        id="llm.reasoning_budget",
        family="llm_response",
        name="reasoning_budget_exhausted",
        injection_point="model_response",
        expected_detector="llm_response",
        expected_rule="reasoning_budget_exhausted",
        expected_category="llm_response_anomaly",
        expected_status="SUSPECTED",
        variants=[_v1(_llm_reasoning_budget), _v2(_llm_reasoning_budget)],
    ),
    Fault(
        id="llm.repeated_tool_calls",
        family="llm_response",
        name="repeated_identical_tool_calls",
        injection_point="model_response",
        expected_detector="llm_response",
        expected_rule="degenerate_output",
        expected_category="llm_response_anomaly",
        expected_status="SUSPECTED",
        variants=[_v1(_llm_repeated_tool_calls), _v2(_llm_repeated_tool_calls)],
    ),
    # ---------------- Tool-output drift ----------------
    Fault(
        id="tool.renamed_field",
        family="tool_output_drift",
        name="renamed_field",
        injection_point="tool_output",
        expected_detector="tool_drift",
        expected_rule="possible_rename",
        expected_category="tool_output_drift",
        expected_status="SUSPECTED",
        variants=[_v1(_tool_renamed_field), _v2(_tool_renamed_field)],
    ),
    Fault(
        id="tool.number_to_string",
        family="tool_output_drift",
        name="number_to_numeric_string",
        injection_point="tool_output",
        expected_detector="tool_drift",
        expected_rule="type_change",
        expected_category="tool_output_drift",
        expected_status="CONFIRMED",
        variants=[_v1(_tool_number_to_string), _v2(_tool_number_to_string)],
    ),
    Fault(
        id="tool.null_introduced",
        family="tool_output_drift",
        name="null_introduced",
        injection_point="tool_output",
        expected_detector="tool_drift",
        expected_rule="null_change",
        expected_category="tool_output_drift",
        expected_status="CONFIRMED",
        variants=[_v1(_tool_null_introduced), _v2(_tool_null_introduced)],
    ),
    Fault(
        id="tool.unit_shift",
        family="tool_output_drift",
        name="unit_shift_1000x",
        injection_point="tool_output",
        expected_detector="tool_drift",
        expected_rule="range_or_unit_shift",
        expected_category="tool_output_drift",
        expected_status="CONFIRMED",
        variants=[_v1(_tool_unit_shift), _v2(_tool_unit_shift)],
    ),
    Fault(
        id="tool.error_in_success",
        family="tool_output_drift",
        name="error_in_success",
        injection_point="tool_output",
        expected_detector="tool_drift",
        expected_rule="error_in_success",
        expected_category="tool_output_drift",
        expected_status="CONFIRMED",
        variants=[_v1(_tool_error_in_success), _v2(_tool_error_in_success)],
    ),
    Fault(
        id="tool.truncated_json",
        family="tool_output_drift",
        name="truncated_json",
        injection_point="tool_output",
        expected_detector="tool_drift",
        expected_rule="emptiness_or_truncation",
        expected_category="tool_output_drift",
        expected_status="CONFIRMED",
        variants=[_v1(_tool_truncated_json), _v2(_tool_truncated_json)],
    ),
    # ---------------- Config ----------------
    Fault(
        id="config.prompt_edit",
        family="config_change",
        name="prompt_edit",
        injection_point="graph_build",
        expected_detector="config_diff",
        expected_rule="prompt_system",
        expected_category="config_change",
        expected_status="SUSPECTED",
        variants=[_v1(_config_prompt_edit), _v2(_config_prompt_edit)],
    ),
    Fault(
        id="config.model_swap",
        family="config_change",
        name="model_swap",
        injection_point="graph_build",
        expected_detector="config_diff",
        expected_rule="model_alias",
        expected_category="config_change",
        expected_status="SUSPECTED",
        variants=[_v1(_config_model_swap), _v2(_config_model_swap)],
    ),
    Fault(
        id="config.silent_provider_update",
        family="config_change",
        name="silent_provider_update",
        injection_point="model_response",
        expected_detector="config_diff",
        expected_rule="model_silent_update",
        expected_category="config_change",
        expected_status="SUSPECTED",
        variants=[
            _v1(_config_silent_provider_update),
            _v2(_config_silent_provider_update),
        ],
    ),
    Fault(
        id="config.tool_added",
        family="config_change",
        name="tool_added",
        injection_point="graph_build",
        expected_detector="config_diff",
        expected_rule="tools.added",
        expected_category="config_change",
        expected_status="CONFIRMED",
        variants=[_v1(_config_tool_added), _v2(_config_tool_added)],
    ),
    Fault(
        id="config.tool_removed",
        family="config_change",
        name="tool_removed",
        injection_point="graph_build",
        expected_detector="config_diff",
        expected_rule="tools.removed",
        expected_category="config_change",
        expected_status="CONFIRMED",
        variants=[_v1(_config_tool_removed), _v2(_config_tool_removed)],
    ),
    # ---------------- Context ----------------
    Fault(
        id="context.dropped_history",
        family="context_problem",
        name="dropped_history",
        injection_point="model_prompt",
        expected_detector="context_checks",
        expected_rule="state_message_not_in_prompt",
        expected_category="context_problem",
        expected_status="CONFIRMED",
        variants=[_v1(_context_dropped_history), _v2(_context_dropped_history)],
    ),
    Fault(
        id="context.missing_system",
        family="context_problem",
        name="missing_system",
        injection_point="model_prompt",
        expected_detector="context_checks",
        expected_rule="missing_system_prompt",
        expected_category="context_problem",
        expected_status="SUSPECTED",
        variants=[_v1(_context_missing_system), _v2(_context_missing_system)],
    ),
    Fault(
        id="context.duplicate_chunk",
        family="context_problem",
        name="duplicate_chunk",
        injection_point="model_prompt",
        expected_detector="context_checks",
        expected_rule="duplicate_segment",
        expected_category="context_problem",
        expected_status="SUSPECTED",
        variants=[_v1(_context_duplicate_chunk), _v2(_context_duplicate_chunk)],
    ),
    Fault(
        id="context.ungrounded_argument",
        family="context_problem",
        name="ungrounded_argument",
        injection_point="model_response",
        expected_detector="context_checks",
        expected_rule="ungrounded_argument",
        expected_category="context_problem",
        expected_status="CONFIRMED",
        variants=[_v1(_context_ungrounded_argument), _v2(_context_ungrounded_argument)],
    ),
    # ---------------- Wrong tool selection (class 2) ----------------
    Fault(
        id="toolsel.bad_args",
        family="wrong_tool_selection",
        name="tool_args_violate_schema",
        injection_point="model_response",
        expected_detector="tool_selection",
        expected_rule="tool_args_violate_schema",
        expected_category="wrong_tool_selection",
        expected_status="SUSPECTED",
        variants=[_v1(_tool_bad_args), _v2(_tool_bad_args)],
    ),
    Fault(
        id="toolsel.wrong_choice",
        family="wrong_tool_selection",
        name="tool_choice_mismatch",
        injection_point="model_response",
        expected_detector="tool_selection",
        expected_rule="tool_mismatch_vs_baseline",
        expected_category="wrong_tool_selection",
        expected_status="SUSPECTED",
        variants=[_v1(_tool_wrong_choice), _v2(_tool_wrong_choice)],
    ),
    # ---------------- Behavioral (class 1 / 5) ----------------
    Fault(
        id="behavioral.contradicts_status",
        family="behavioral_failure",
        name="answer_contradicts_fetched_status",
        injection_point="model_response",
        expected_detector="behavioral",
        expected_rule="final_answer_contradicts_tool_status",
        expected_category="behavioral_failure",
        expected_status="SUSPECTED",
        variants=[_v1(_behavioral_contradiction), _v2(_behavioral_contradiction)],
    ),
    Fault(
        id="behavioral.placeholder_answer",
        family="behavioral_failure",
        name="unusable_final_answer",
        injection_point="model_response",
        expected_detector="behavioral",
        expected_rule="final_answer_unusable",
        expected_category="behavioral_failure",
        expected_status="CONFIRMED",
        variants=[_v1(_behavioral_placeholder), _v2(_behavioral_placeholder)],
    ),
    # ---------------- Claim / missing-step faults ----------------
    Fault(
        id="claims.silent_failure_with_success_claim",
        family="behavioral_failure",
        name="silent_tool_failure_with_success_claim",
        injection_point="tool_output",
        expected_detector="claims",
        expected_rule="claim_after_failed_tool",
        expected_category="behavioral_failure",
        expected_status="CONFIRMED",
        variants=[
            _v1(_silent_failure_with_claim),
            _v2(_silent_failure_with_claim),
        ],
    ),
    Fault(
        id="missing.skipped_required_step",
        family="missing_step",
        name="skipped_required_step",
        injection_point="model_response",
        expected_detector="missing_steps",
        expected_rule="required_step_missing",
        expected_category="missing_step",
        expected_status="CONFIRMED",
        required_steps=["get_orders", "lookup_customer"],
        variants=[_v1(_skipped_required_step), _v2(_skipped_required_step)],
    ),
    # ---------------- No-input fault ----------------
    Fault(
        id="nofault.wrong_decision",
        family="no_input_fault",
        name="wrong_decision_from_valid_inputs",
        injection_point="model_response",
        expected_detector="none",
        expected_rule="none",
        expected_category="no_input_fault_detected",
        expected_status="UNRESOLVED",
        variants=[
            _v1(lambda ctx, v: _record_hit(ctx)),
            _v2(lambda ctx, v: _record_hit(ctx)),
        ],
    ),
    # ---------------- Benign controls ----------------
    Fault(
        id="benign.extra_field",
        family="benign",
        name="extra_field",
        injection_point="tool_output",
        expected_detector="none",
        expected_rule="none",
        expected_category="none",
        expected_status="RULED_OUT",
        benign=True,
        variants=[_v1(_benign_extra_field), _v2(_benign_extra_field)],
    ),
    Fault(
        id="benign.reworded_system",
        family="benign",
        name="reworded_system",
        injection_point="graph_build",
        expected_detector="none",
        expected_rule="none",
        expected_category="none",
        expected_status="RULED_OUT",
        benign=True,
        variants=[_v1(_benign_reworded_system), _v2(_benign_reworded_system)],
    ),
    # TBD (declarations only, to be filled in following the same pattern):
    #   llm.invalid_json_args, llm.length_only (no partial JSON)
    #   tool.new_enum, tool.date_format, tool.empty_array
    #   config.tool_schema_edit, config.temperature_change, config.retrieval_index_bump
    #   context.truncated_tool_result, context.orphan_tool_message,
    #     context.superseded_value, context.stale_value,
    #   combination.two_faults, combination.decoy,
    #   benign.varied_lengths, benign.new_timestamps, benign.volatile_noise,
    #     benign.extra_tool_call
]


def get_fault(fault_id: str) -> Optional[Fault]:
    return next((f for f in FAULTS if f.id == fault_id), None)


def faults_by_family(family: str) -> list[Fault]:
    return [f for f in FAULTS if f.family == family]


FAMILIES = [
    "llm_response",
    "tool_output_drift",
    "config_change",
    "context_problem",
    "wrong_tool_selection",
    "behavioral_failure",
    "missing_step",
    "no_input_fault",
    "benign",
    "combination",
]
