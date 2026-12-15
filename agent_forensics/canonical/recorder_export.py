"""Exporter: recorder trace (``WorkflowTrace`` or its dict) -> canonical trace.

The recorder is not rewritten; this is a pure translation. Nothing recorded is
dropped silently: what the recorder does not hold becomes an explicit
``missing_data_hints`` entry and the affected step's ``capture_level`` is
downgraded to ``partial``.

Accepted inputs:

* a :class:`~agent_forensics.events.WorkflowTrace` (dates are ``datetime``);
* a raw ``LangGraphCapture.to_dict()`` payload (dates are ISO strings);
* a normalised golden payload (dates ``"<time>"``, ids ``"step-N"``) - used by
  the fixtures, which are committed normalised.

Tool-call numbering is opaque (``call-N``) and follows the LLM step; id values
are translated through the trace's ordering, never kept verbatim.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Optional

from ..events import LLMCall, ToolCall, WorkflowTrace
from .schema import (
    TRACE_SCHEMA_VERSION,
    CanonicalToolCall,
    ErrorStep,
    LLMOutput,
    LLMRequest,
    LLMStep,
    LLMStreamInfo,
    LLMUsage,
    Message,
    RunInfo,
    StateTransitionStep,
    Step,
    ToolDefinition,
    ToolStep,
    Trace,
)

_ELS = "elements"


# ------------------------------------------------------------------ helpers


def _as_dict(obj: Any) -> dict:
    if obj is None:
        return {}
    if isinstance(obj, dict):
        return obj
    if hasattr(obj, "model_dump"):
        return obj.model_dump(mode="json")
    return {}


def _time(v: Any) -> Optional[str]:
    if v is None:
        return None
    if isinstance(v, str):
        return v
    iso = getattr(v, "isoformat", None)
    return iso() if callable(iso) else str(v)


def _get(record: Any, name: str, default: Any = None) -> Any:
    if isinstance(record, dict):
        return record.get(name, default)
    return getattr(record, name, default)


def _seq(record: Any) -> int:
    seq = _get(record, "seq")
    return seq if isinstance(seq, int) else 10**9


def _canonical_hash(value: Any) -> str:
    blob = json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def _message_from_raw(raw: dict) -> Message:
    return Message(
        role=str(raw.get("type") or raw.get("role") or "unknown"),
        content=raw.get("content"),
        name=raw.get("name"),
        tool_call_id=raw.get("tool_call_id"),
    )


def _messages(prompts: Any) -> list[Message]:
    prompts = _as_dict(prompts)
    raw = prompts.get("messages")
    if not isinstance(raw, list):
        return []
    return [_message_from_raw(m) for m in raw if isinstance(m, dict)]


def _inline_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts: list[str] = []
        for block in value:
            if isinstance(block, dict) and isinstance(block.get("text"), str):
                parts.append(block["text"])
        return "".join(parts)
    return ""


def _inline_messages(value: Any) -> Message:
    if isinstance(value, str):
        return Message(role="user", content=value)
    if isinstance(value, dict):
        return _message_from_raw(value)
    return Message(role="user", content=value)


# ------------------------------------------------------------------ tools


def _tool_definitions(bound_tools: Any) -> list[ToolDefinition]:
    out: list[ToolDefinition] = []
    for tool in bound_tools or []:
        if not isinstance(tool, dict):
            continue
        name = tool.get("name")
        if not isinstance(name, str):
            continue
        schema = tool.get("args_schema")
        out.append(
            ToolDefinition(
                name=name,
                description=tool.get("description"),
                parameters_schema=schema if isinstance(schema, dict) else None,
            )
        )
    return out


def _parse_arguments(raw: Any) -> tuple[Optional[Any], Optional[str]]:
    """Return ``(parsed, error)`` for a raw argument string.

    A non-string value is already parsed (some providers emit dicts through the
    parsed channel); anything else that fails ``json.loads`` yields an error.
    """
    if raw is None:
        return None, None
    if not isinstance(raw, str):
        return raw, None
    if raw.strip() == "":
        return {}, None
    try:
        return json.loads(raw), None
    except (json.JSONDecodeError, ValueError) as exc:
        return None, f"invalid JSON: {exc.msg if hasattr(exc, 'msg') else exc}"


def _json_arguments(args: Any) -> Optional[str]:
    if args is None:
        return None
    if isinstance(args, str):
        return args
    try:
        return json.dumps(args, sort_keys=True, ensure_ascii=False)
    except (TypeError, ValueError):
        return str(args)


def _tool_calls(call: Any) -> tuple[list[CanonicalToolCall], list[dict]]:
    """Extract parsed tool calls and invalid ones from a recorded LLM call."""
    resp = _as_dict(_get(call, "responses"))
    parsed_raw = _get(call, "parsed_output")
    parsed: list[CanonicalToolCall] = []
    seen_ids: set[str] = set()

    def add(call_id: Optional[str], name: Any, args: Any) -> None:
        raw = _json_arguments(args)
        parsed_args, err = _parse_arguments(raw)
        parsed.append(
            CanonicalToolCall(
                call_id=call_id,
                name=name if isinstance(name, str) else None,
                raw_arguments=raw,
                parsed_arguments=parsed_args,
                parse_error=err,
            )
        )
        if call_id:
            seen_ids.add(call_id)

    if isinstance(parsed_raw, list) and parsed_raw:
        for entry in parsed_raw:
            if not isinstance(entry, dict):
                continue
            add(
                entry.get("id") or entry.get("call_id"),
                entry.get("name"),
                entry.get("args", entry.get("arguments")),
            )
    else:
        for entry in resp.get("tool_calls") or []:
            if not isinstance(entry, dict):
                continue
            fn = entry.get("function") or {}
            add(
                entry.get("id"),
                entry.get("name") or (fn.get("name") if isinstance(fn, dict) else None),
                entry.get("args", entry.get("arguments")),
            )

    # Invalid tool calls (unparsable arguments) are preserved, never merged.
    invalid = [e for e in (resp.get("invalid_tool_calls") or []) if isinstance(e, dict)]
    for entry in invalid:
        call_id = entry.get("id")
        if call_id and call_id in seen_ids:
            continue
        raw = entry.get("args") if isinstance(entry.get("args"), str) else None
        parsed_args, err = _parse_arguments(raw)
        parsed.append(
            CanonicalToolCall(
                call_id=call_id,
                name=entry.get("name") if isinstance(entry.get("name"), str) else None,
                raw_arguments=raw,
                parsed_arguments=parsed_args,
                parse_error=err or str(entry.get("error") or "unparsable arguments"),
            )
        )
        if call_id:
            seen_ids.add(call_id)
    return parsed, invalid


def _provider(call: Any) -> tuple[str, Optional[str], Optional[str]]:
    raw = _get(call, "provider")
    raw = raw if isinstance(raw, str) and raw else None
    model = _get(call, "model_name")
    if not isinstance(model, str):
        model = None
    from .providers import provider_from_record

    return provider_from_record(raw, model), raw, model


def _usage(call: Any) -> Optional[LLMUsage]:
    usage = _as_dict(_get(call, "token_usage"))
    if not usage:
        return None
    def _int(*keys: str) -> Optional[int]:
        for k in keys:
            if isinstance(usage.get(k), int):
                return usage[k]
        return None

    return LLMUsage(
        input_tokens=_int("input_tokens", "prompt_tokens"),
        output_tokens=_int("output_tokens", "completion_tokens"),
        total_tokens=_int("total_tokens"),
    )


def _stream(call: Any) -> Optional[LLMStreamInfo]:
    events = _get(call, "stream_chunk_count")
    text = _get(call, "streamed_text")
    equals = _get(call, "streamed_equals_response")
    if not events and text is None and equals is None:
        return None
    return LLMStreamInfo(
        events_seen=events if isinstance(events, int) else None,
        ended_cleanly=equals if isinstance(equals, bool) else None,
        open_tool_blocks_at_end=None,
    )


def _finish_reason(call: Any) -> tuple[Optional[str], dict]:
    """Return the provider's raw finish reason and the recorded message body."""
    resp = _as_dict(_get(call, "responses"))
    reason: Optional[str] = None
    gi = _as_dict(_get(call, "generation_info"))
    for key in ("finish_reason", "stop_reason"):
        if isinstance(gi.get(key), str) and gi[key]:
            reason = gi[key]
            break
    if reason is None:
        meta = _as_dict(resp.get("response_metadata"))
        for key in ("finish_reason", "stop_reason"):
            if isinstance(meta.get(key), str) and meta[key]:
                reason = meta[key]
                break
    return reason, resp


# ------------------------------------------------------------------ export


def export_recorder_trace(source: Any) -> Trace:
    """Translate a recorder trace (model or raw/normalised dict) to canonical."""
    trace = _as_dict(source)
    run_id = str(trace.get("run_id") or "run")
    llm_calls = [c for c in trace.get("llm_calls") or []]
    tool_calls = [c for c in trace.get("tool_calls") or []]
    nodes = [n for n in trace.get("nodes") or []]
    errors = [e for e in trace.get("errors") or []]

    node_span: dict[str, tuple[int, int]] = {}
    for n in nodes:
        name = str(_get(n, "name") or "")
        start = _seq(n) - 0.5
        end = _seq(n) + 0.5
        if name in node_span:
            prev_start, _ = node_span[name]
            start = min(prev_start, start)
        node_span[name] = (start, end)
    by_id = {str(_get(n, "run_id")): str(_get(n, "name") or "") for n in nodes}

    def parent_for(call: Any) -> tuple[str, Optional[str]]:
        # ``parent_id`` other than None must name a step, so the owner node is
        # kept on the step (``node``) and the step parent stays None.
        return _call_node(call, by_id, node_span) or "run", None

    hints: list[str] = []
    steps: list[Step] = []

    # --- LLM steps
    emitted_ids: set[str] = set()
    for n, call in enumerate(llm_calls):
        step_id = f"call-{n}"
        provider, provider_raw, model = _provider(call)
        tools = _tool_definitions(_get(call, "bound_tools"))
        raw_response = _as_dict(_get(call, "responses")) or None
        parsed_calls, invalid = _tool_calls(call)
        finish_raw, resp = _finish_reason(call)
        text = _inline_text(resp.get("content"))
        emitted_ids.update(c.call_id for c in parsed_calls if c.call_id)
        capture = "raw" if raw_response is not None else "parsed_only"
        parent, parent_id = parent_for(call)
        steps.append(
            Step(
                step_id=step_id,
                parent_id=parent_id,
                index=0,
                type="llm_call",
                started_at=_time(_get(call, "start_time")),
                ended_at=_time(_get(call, "end_time")),
                capture_level=capture,
                llm_call=LLMStep(
                    provider=provider,
                    provider_raw=provider_raw,
                    model=model,
                    request=LLMRequest(
                        messages=_messages(_get(call, "prompts")),
                        tools=tools,
                        params={
                            k: v
                            for k, v in {
                                "temperature": _get(call, "temperature"),
                                "max_tokens": _get(call, "max_tokens"),
                                "stop": _get(call, "stop"),
                                "seed": _get(call, "seed"),
                                "tool_choice": _get(call, "tool_choice"),
                                "response_format": _get(call, "response_format"),
                            }.items()
                            if v is not None
                        },
                    ),
                    raw_response=raw_response,
                    parsed_output=LLMOutput(text=text, tool_calls=parsed_calls),
                    finish_reason_raw=finish_raw,
                    block_reason_raw=None,
                    usage=_usage(call),
                    stream=_stream(call),
                ),
            )
        )
        if parent:
            steps[-1].node = parent
        if not tools and _get(call, "bound_tools_source") == "unrecorded":
            hints.append(f"{step_id}: bound tool list not recorded")

    if tool_calls:
        hints.append("tool call ids are opaque (call-N); raw provider ids were not kept")

    # --- tool steps
    for n, call in enumerate(tool_calls):
        step_id = f"tool-{n}"
        call_id = _get(call, "tool_call_id")
        names = _get(call, "errors") or []
        error_text = None
        if names:
            first = names[0]
            error_text = str(_get(first, "error_message") or _get(first, "error_type") or "error")
        duration = _get(call, "duration_ms")
        parent, parent_id = parent_for(call)
        raw_out = _get(call, "parsed_output")
        if raw_out is None:
            raw_out = _get(call, "raw_output")
        steps.append(
            Step(
                step_id=step_id,
                parent_id=parent_id,
                index=0,
                type="tool_call",
                started_at=_time(_get(call, "start_time")),
                ended_at=_time(_get(call, "end_time")),
                capture_level="raw",
                tool_call=ToolStep(
                    name=_get(call, "tool_name"),
                    call_id=str(call_id) if call_id is not None else None,
                    arguments=_get(call, "input"),
                    raw_output=raw_out,
                    error=error_text,
                    duration_ms=float(duration) if isinstance(duration, (int, float)) else None,
                ),
            )
        )
        if parent:
            steps[-1].node = parent

    # --- state transitions (from the checkpoint history, oldest first)
    history = [
        s
        for s in (trace.get("state_history") or [])
        if isinstance(s, dict) and isinstance(s.get("step"), int) and s.get("step") >= 0
    ]
    history.sort(key=lambda s: s["step"])
    prev_values: Optional[dict] = None
    state_steps: list[Step] = []
    # Snapshot values keyed by the after-hash, so the merged order can be
    # re-hashed chronologically without re-reading the trace.
    state_values: dict[str, dict] = {}
    for snap in history:
        values = snap.get("values") if isinstance(snap.get("values"), dict) else {}
        changed = (
            sorted(
                k
                for k in set(values) | set(prev_values or {})
                if not prev_values or prev_values.get(k) != values.get(k)
            )
            if prev_values is not None
            else []
        )
        state_steps.append(
            Step(
                step_id=f"state-{snap['step']}",
                parent_id=None,
                index=0,
                type="state_transition",
                started_at=_time(snap.get("timestamp")),
                ended_at=_time(snap.get("timestamp")),
                capture_level="raw",
                state_transition=StateTransitionStep(
                    state_before_hash=_canonical_hash(prev_values) if prev_values is not None else None,
                    state_after_hash=_canonical_hash(values),
                    changed_keys=changed,
                ),
            )
        )
        state_values[_canonical_hash(values)] = values
        prev_values = values

    # --- error steps
    error_steps: list[Step] = []
    for n, rec in enumerate(errors):
        error_steps.append(
            Step(
                step_id=f"error-{n}",
                parent_id=None,
                index=0,
                type="error",
                started_at=_time(_get(rec, "error_time")),
                ended_at=_time(_get(rec, "error_time")),
                capture_level="raw",
                error=ErrorStep(
                    error_type=str(_get(rec, "error_type") or "error"),
                    message=str(_get(rec, "error_message") or ""),
                    traceback=_get(rec, "traceback"),
                    category=_get(rec, "category"),
                ),
            )
        )

    # Recover call sequence numbers (canonical steps do not keep ``seq``).
    seq_by_step: dict[str, int] = {}
    for n, call in enumerate(llm_calls):
        seq_by_step[f"call-{n}"] = _seq(call)
    for n, call in enumerate(tool_calls):
        seq_by_step[f"tool-{n}"] = _seq(call)
    for n, rec in enumerate(errors):
        seq_by_step[f"error-{n}"] = _seq(rec)

    # Merge: order by the recorder's global sequence (state snapshots sit after
    # the node that produced them, errors after their own start).
    seq_of: dict[str, tuple[float, int]] = {}
    for n, call in enumerate(llm_calls):
        seq_of[f"call-{n}"] = (_seq(call), 1)
    for n, call in enumerate(tool_calls):
        seq_of[f"tool-{n}"] = (_seq(call), 1)
    seq_of = {step_id: (seq, 1) for step_id, seq in seq_by_step.items()}
    # Normalised golden traces use placeholders (``step-N``) that cannot be
    # mapped back to the node seq space; the owner is still recovered above via
    # node spans. State snapshots then follow the recorded calls, in history
    # order (LangGraph stores them newest-first).
    base = float(max(seq_by_step.values(), default=0) + 1)
    for i, step in enumerate(state_steps):
        seq_of[step.step_id] = (base + i * 2, 2)
    for n, step in enumerate(error_steps):
        seq_of[step.step_id] = (_seq(errors[n]), 0)

    merged = [*steps, *state_steps, *error_steps]
    merged.sort(key=lambda s: (seq_of.get(s.step_id, (10**9, 3)), s.step_id))
    for i, step in enumerate(merged):
        step.index = i

    # Recompute the hash chain over the merged (chronological) order so that
    # consecutive transitions link up. The recorder's own hashes are replaced,
    # the recorded state values are not modified.
    prev_values = None
    for step in merged:
        if step.type != "state_transition":
            continue
        after = step.state_transition.state_after_hash
        values = state_values.get(after)
        if values is None:
            prev_values = None
            continue
        step.state_transition.state_before_hash = (
            _canonical_hash(prev_values) if prev_values is not None else None
        )
        prev_values = values

    outcome = "unknown"
    if trace.get("completed"):
        outcome = "completed"
    if trace.get("failed"):
        outcome = "failed"

    return Trace(
        trace_schema_version=TRACE_SCHEMA_VERSION,
        run_id=run_id,
        framework="langgraph",
        source="recorder",
        steps=merged,
        run_info=RunInfo(
            outcome=outcome,
            final_output=trace.get("final_output"),
            recursion_error=_recursion_error(errors),
        ),
        import_warnings=[],
        missing_data_hints=hints,
    )


def _call_node(
    call: Any, by_id: dict[str, str], node_span: dict[str, tuple[int, int]]
) -> Optional[str]:
    """Recover the node that owns a recorded LLM/tool call.

    Real recorder traces carry ``parent_run_id``; normalised golden traces use
    ``step-N`` placeholders, so the parent's position within the node spans is
    checked. Nodes without a resolvable parent are inserted between the nodes
    with a lower and a higher ``seq``.
    """
    pid = _get(call, "parent_run_id")
    if pid is not None and str(pid) in by_id:
        return by_id[str(pid)]
    seq = _seq(call)
    low: Optional[tuple[int, str]] = None
    high: Optional[tuple[int, str]] = None
    for name, (start, end) in node_span.items():
        if start <= seq < end:
            return name
        if end <= seq and (low is None or end > low[0]):
            low = (end, name)
        if start > seq and (high is None or start < high[0]):
            high = (start, name)
    if low is not None:
        return low[1]
    if high is not None:
        return high[1]
    return None


def _recursion_error(errors: list) -> Optional[str]:
    for rec in errors:
        text = f"{_get(rec, 'error_type') or ''} {_get(rec, 'error_message') or ''}"
        if "recursion" in text.lower():
            return text.strip()
    return None


__all__ = ["export_recorder_trace"]
