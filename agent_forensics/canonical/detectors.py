"""Deterministic detectors over the canonical trace.

Each detector is a function ``detect_xxx(trace, index, config) -> list[Candidate]``
where ``index`` is the precomputed :class:`TraceIndex`. A detector emits evidence
only; :func:`agent_forensics.canonical.findings.make_finding` turns it into a
finding and :func:`derive_status` decides the status. No LLM calls, no network.

Every detector must leave healthy data silent: a run without the anomaly emits
nothing, not an UNRESOLVED note.
"""

from __future__ import annotations

import difflib
import json
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from .config import DetectorConfig
from .findings import Candidate, EvidenceItem, Severity, excerpt
from .providers import classify_finish
from .schema import (
    CanonicalToolCall,
    LLMStep,
    Step,
    ToolStep,
    Trace,
)


# ------------------------------------------------------------------ index


@dataclass
class TraceIndex:
    trace: Trace
    steps: list[Step]
    by_id: dict[str, Step] = field(default_factory=dict)
    order: dict[str, int] = field(default_factory=dict)

    @classmethod
    def build(cls, trace: Trace) -> "TraceIndex":
        steps = trace.ordered()
        return cls(
            trace=trace,
            steps=steps,
            by_id={s.step_id: s for s in steps},
            order={s.step_id: s.index for s in steps},
        )

    def position(self, step: Step) -> int:
        return self.order.get(step.step_id, 10**9)

    def of_type(self, kind: str) -> list[Step]:
        return [s for s in self.steps if s.type == kind]

    def evidence(self, step: Step, field_path: str, value: Any) -> EvidenceItem:
        return EvidenceItem(step_id=step.step_id, field_path=field_path, excerpt=excerpt(value))

    def evidence_at(
        self, step_id: str, field_path: str, value: Any
    ) -> EvidenceItem:
        """Evidence for a step that may live in another run (a baseline)."""
        return EvidenceItem(step_id=step_id, field_path=field_path, excerpt=excerpt(value))

    def missing_level(self, step: Step) -> str:
        return step.capture_level

    def finish(self, llm: LLMStep) -> tuple[str, bool]:
        """Return (internal class, known). ``known`` is False for unknown values."""
        cls = classify_finish(llm.provider, llm.finish_reason_raw, llm.block_reason_raw)
        return cls, cls != "unknown"

    def has_tool_calls(self, llm: LLMStep) -> bool:
        return bool(llm.parsed_output.tool_calls)

    def executed(self, llm_step: Step) -> list[Step]:
        """Tool steps after (and at the same node as) an LLM step, before the
        next LLM step, whose call_id was emitted by that LLM step."""
        llm = llm_step.llm_call
        if llm is None:
            return []
        call_ids = {c.call_id for c in llm.parsed_output.tool_calls if c.call_id}
        out: list[Step] = []
        start = self.position(llm_step)
        for step in self.steps:
            if self.position(step) <= start:
                continue
            if step.type == "llm_call":
                break
            if step.type == "tool_call" and step.tool_call is not None:
                if step.tool_call.call_id in call_ids:
                    out.append(step)
        return out

    def next_llm(self, step: Step) -> Optional[Step]:
        pos = self.position(step)
        for other in self.steps:
            if other.type == "llm_call" and self.position(other) > pos:
                return other
        return None


# ------------------------------------------------------------------ helpers


def _is_empty_text(text: Any) -> bool:
    return not (isinstance(text, str) and text.strip())


def _is_empty_output(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip() == ""
    if isinstance(value, (list, tuple, dict)):
        return len(value) == 0
    return False


def _tool_error(step: Step) -> Optional[str]:
    if step.type != "tool_call" or step.tool_call is None:
        return None
    return step.tool_call.error


def _tool_call_item(step: Step, call: CanonicalToolCall, field_path: str) -> EvidenceItem:
    return EvidenceItem(
        step_id=step.step_id,
        field_path=field_path,
        excerpt=excerpt(
            {
                "name": call.name,
                "raw_arguments": call.raw_arguments,
                "parse_error": call.parse_error,
            }
        ),
    )


def _call_matches(step: Step, call_id: Optional[str], name: Optional[str]) -> bool:
    if step.type != "tool_call" or step.tool_call is None:
        return False
    if call_id and step.tool_call.call_id:
        return step.tool_call.call_id == call_id
    return bool(name) and step.tool_call.name == name


def _llm_steps(index: TraceIndex) -> list[Step]:
    return [s for s in index.steps if s.type == "llm_call" and s.llm_call is not None]


def _tool_steps(index: TraceIndex) -> list[Step]:
    return [s for s in index.steps if s.type == "tool_call" and s.tool_call is not None]


def _state_after(index: TraceIndex, position: int) -> Optional[str]:
    """Hash of the state after the last transition at or before ``position``."""
    best: Optional[str] = None
    for step in index.steps:
        if step.type != "state_transition" or step.state_transition is None:
            continue
        if index.position(step) > position:
            continue
        if step.state_transition.state_after_hash:
            best = step.state_transition.state_after_hash
    return best


def _empty_llm_steps(index: TraceIndex) -> list[Step]:
    return [
        s
        for s in _llm_steps(index)
        if _is_empty_text(s.llm_call.parsed_output.text) and not s.llm_call.parsed_output.tool_calls
    ]


# ------------------------------------------------------------------ 1. empty_response


def detect_empty_response(index: TraceIndex, config: DetectorConfig) -> list[Candidate]:
    out: list[Candidate] = []
    for step in _empty_llm_steps(index):
        llm = step.llm_call
        cls, known = index.finish(llm)
        if cls == "filtered":
            subtype = "blocked"
        elif cls == "refused":
            subtype = "refused"
        else:
            subtype = "silent_empty"

        evidence = [index.evidence(step, "llm_call.parsed_output", llm.parsed_output.model_dump())]
        if llm.finish_reason_raw is not None:
            evidence.append(
                index.evidence(step, "llm_call.finish_reason_raw", llm.finish_reason_raw)
            )
        if llm.block_reason_raw is not None:
            evidence.append(
                index.evidence(step, "llm_call.block_reason_raw", llm.block_reason_raw)
            )
        if llm.raw_response is not None:
            evidence.append(index.evidence(step, "llm_call.raw_response", llm.raw_response))

        missing: list[str] = []
        if llm.raw_response is None:
            missing.append(f"{step.step_id}.llm_call.raw_response")
        severity = Severity.HIGH if subtype in ("blocked", "refused") else Severity.MEDIUM

        reason_text = (
            f"finish_reason={llm.finish_reason_raw!r}"
            if llm.finish_reason_raw is not None
            else "no finish_reason recorded"
        )
        if llm.block_reason_raw:
            reason_text += f", blockReason={llm.block_reason_raw!r}"
        elif not known:
            reason_text += " (provider value not in the known set)"

        out.append(
            Candidate(
                detector="empty_response",
                failure_type="empty_response",
                title=f"Empty model response ({subtype})",
                explanation=(
                    f"LLM step {step.step_id} produced no text and no tool calls; "
                    f"{reason_text}."
                ),
                severity=severity,
                evidence=evidence,
                missing_data=missing,
                step_ids=[step.step_id],
            )
        )
    return out


# ------------------------------------------------------------------ 2. truncation


def _truncated_llm(step: Step, index: TraceIndex) -> bool:
    llm = step.llm_call
    if llm is None:
        return False
    cls, _ = index.finish(llm)
    if cls == "truncated":
        return True
    if llm.stream is not None and (llm.stream.open_tool_blocks_at_end or 0) > 0:
        return True
    return False


def detect_truncation(index: TraceIndex, config: DetectorConfig) -> list[Candidate]:
    out: list[Candidate] = []
    for step in _llm_steps(index):
        llm = step.llm_call
        cls, known = index.finish(llm)
        bad_calls = [c for c in llm.parsed_output.tool_calls if c.parse_error]
        truncated = _truncated_llm(step, index)
        open_blocks = bool(llm.stream and (llm.stream.open_tool_blocks_at_end or 0) > 0)
        if not (truncated or bad_calls):
            continue

        evidence: list[EvidenceItem] = []
        if llm.finish_reason_raw is not None:
            evidence.append(
                index.evidence(step, "llm_call.finish_reason_raw", llm.finish_reason_raw)
            )
        for i, call in enumerate(llm.parsed_output.tool_calls):
            if call.parse_error:
                evidence.append(_tool_call_item(step, call, f"llm_call.parsed_output.tool_calls[{i}]"))
        if open_blocks:
            evidence.append(
                index.evidence(step, "llm_call.stream", llm.stream.model_dump())
            )
        if llm.raw_response is not None:
            evidence.append(index.evidence(step, "llm_call.raw_response", llm.raw_response))

        # A truncated step whose tool call still ran: cite both steps.
        executed = index.executed(step)
        silent_partial = bool(bad_calls) and bool(executed)
        for tool_step in executed:
            evidence.append(
                index.evidence(
                    tool_step, "tool_call.arguments", tool_step.tool_call.arguments
                )
            )

        missing: list[str] = []
        if llm.raw_response is None:
            missing.append(f"{step.step_id}.llm_call.raw_response")
        if llm.finish_reason_raw is None:
            missing.append(f"{step.step_id}.llm_call.finish_reason_raw")

        if silent_partial:
            title = "Truncated tool call was executed (silent partial call)"
            explanation = (
                f"LLM step {step.step_id} emitted a tool call with unparsable "
                f"arguments and the tool still ran ({', '.join(s.step_id for s in executed)})."
            )
            severity = Severity.HIGH
        else:
            title = "Model output truncated"
            why = (
                f"finish_reason={llm.finish_reason_raw!r}"
                if cls == "truncated"
                else "an open tool block remained at stream end"
                if open_blocks
                else "unparsable tool-call arguments"
            )
            explanation = f"LLM step {step.step_id} was cut off ({why})."
            severity = Severity.HIGH if bad_calls else Severity.MEDIUM
        if not known and llm.finish_reason_raw is not None and not open_blocks:
            severity = Severity.MEDIUM

        step_ids = [step.step_id, *[s.step_id for s in executed]]
        out.append(
            Candidate(
                detector="truncation",
                failure_type="truncation",
                title=title,
                explanation=explanation,
                severity=severity,
                evidence=evidence,
                missing_data=missing,
                step_ids=step_ids,
                heuristic=open_blocks and not truncated,
            )
        )
    return out


# ------------------------------------------------------------------ 3. invalid_tool_args


def _schema_for(step: Step, name: Optional[str]) -> Optional[dict]:
    if step.llm_call is None or not name:
        return None
    for tool in step.llm_call.request.tools:
        if tool.name == name and tool.parameters_schema:
            return tool.parameters_schema
    return None


_SCHEMA_VALIDATOR = None


def _schema_validator():
    global _SCHEMA_VALIDATOR
    if _SCHEMA_VALIDATOR is None:
        try:
            import jsonschema
        except ImportError as exc:  # pragma: no cover - declared dependency
            raise RuntimeError(
                "jsonschema is required for schema validation; "
                "install it (see NOTES.md)"
            ) from exc
        _SCHEMA_VALIDATOR = jsonschema
    return _SCHEMA_VALIDATOR


def _schema_errors(schema: dict, args: Any) -> list[str]:
    jsonschema = _schema_validator()
    validator_cls = jsonschema.validators.validator_for(schema)
    validator = validator_cls(schema)
    errors = sorted(validator.iter_errors(args), key=lambda e: list(e.absolute_path))
    return [f"{'/'.join(str(p) for p in e.absolute_path) or '<root>'}: {e.message}" for e in errors]


def detect_invalid_tool_args(index: TraceIndex, config: DetectorConfig) -> list[Candidate]:
    out: list[Candidate] = []
    for step in _llm_steps(index):
        llm = step.llm_call
        cls, _ = index.finish(llm)
        malformed_finish = llm.finish_reason_raw == "MALFORMED_FUNCTION_CALL" or (
            cls == "error" and llm.provider == "gemini"
        )
        for i, call in enumerate(llm.parsed_output.tool_calls):
            path = f"llm_call.parsed_output.tool_calls[{i}]"
            evidence = [_tool_call_item(step, call, path)]
            missing: list[str] = []
            cause: Optional[str] = None
            explanation = ""
            if call.parse_error:
                cause = "unparsable_json"
                explanation = (
                    f"LLM step {step.step_id} emitted tool call {call.name!r} whose "
                    f"raw arguments are not valid JSON."
                )
            elif malformed_finish:
                cause = "provider_malformed_tool_call"
                explanation = (
                    f"LLM step {step.step_id} reported {llm.finish_reason_raw!r}: the "
                    "provider rejected the emitted function call."
                )
            elif not call.name:
                # No tool name: nothing can be matched against the request.
                continue
            else:
                in_request = any(t.name == call.name for t in llm.request.tools)
                if not llm.request.tools:
                    missing.append(f"{step.step_id}.llm_call.request.tools")
                elif not in_request:
                    cause = "unregistered_tool"
                    explanation = (
                        f"LLM step {step.step_id} called {call.name!r}, which is not "
                        "among the tools offered in the request."
                    )
                elif call.parsed_arguments is not None:
                    schema = _schema_for(step, call.name)
                    if schema is None:
                        missing.append(
                            f"{step.step_id}.llm_call.request.tools[{call.name}].parameters_schema"
                        )
                    else:
                        errors = _schema_errors(schema, call.parsed_arguments)
                        if errors:
                            cause = "schema_violation"
                            explanation = (
                                f"LLM step {step.step_id} called {call.name!r} with "
                                f"arguments that violate its schema ({errors[0]})."
                            )

            if cause is None:
                continue
            out.append(
                Candidate(
                    detector="invalid_tool_args",
                    failure_type="invalid_tool_args",
                    title=f"Invalid tool arguments ({cause})",
                    explanation=explanation,
                    severity=Severity.HIGH if cause != "unregistered_tool" else Severity.MEDIUM,
                    evidence=evidence,
                    missing_data=missing,
                    step_ids=[step.step_id],
                )
            )

        # A tool call that executed without a call_id (Gemini-style) or a tool
        # step whose name was unregistered is reported on the tool step.
        if malformed_finish and not llm.parsed_output.tool_calls:
            out.append(
                Candidate(
                    detector="invalid_tool_args",
                    failure_type="invalid_tool_args",
                    title="Invalid tool arguments (provider_malformed_tool_call)",
                    explanation=(
                        f"LLM step {step.step_id} reported {llm.finish_reason_raw!r} "
                        "without producing a usable tool call."
                    ),
                    severity=Severity.HIGH,
                    evidence=[
                        index.evidence(
                            step, "llm_call.finish_reason_raw", llm.finish_reason_raw
                        )
                    ],
                    step_ids=[step.step_id],
                )
            )

    for step in _tool_steps(index):
        tool = step.tool_call
        if tool.error:
            # A tool-internal exception with valid arguments is not this detector.
            continue
        producer = _producer_of(index, step)
        if producer is None:
            continue
        if tool.call_id is None:
            out.append(
                Candidate(
                    detector="invalid_tool_args",
                    failure_type="invalid_tool_args",
                    title="Invalid tool arguments (missing_call_id)",
                    explanation=(
                        f"Tool step {step.step_id} ({tool.name!r}) has no call_id, so "
                        "its result cannot be linked to the model's tool call."
                    ),
                    severity=Severity.MEDIUM,
                    evidence=[
                        index.evidence(step, "tool_call.call_id", tool.call_id),
                        index.evidence(step, "tool_call.name", tool.name),
                    ],
                    step_ids=[step.step_id, producer.step_id],
                )
            )
        offered = [t.name for t in producer.llm_call.request.tools]
        if offered and tool.name not in offered:
            args_valid = tool.arguments is not None
            out.append(
                Candidate(
                    detector="invalid_tool_args",
                    failure_type="invalid_tool_args",
                    title="Invalid tool arguments (unregistered_tool)",
                    explanation=(
                        f"Tool step {step.step_id} ran {tool.name!r}, which was not "
                        "offered in the request's tool list."
                    ),
                    severity=Severity.MEDIUM,
                    evidence=[
                        index.evidence(step, "tool_call.name", tool.name),
                        index.evidence(
                            producer, "llm_call.request.tools", offered
                        ),
                    ],
                    missing_data=[] if args_valid else [f"{step.step_id}.tool_call.arguments"],
                    step_ids=[step.step_id, producer.step_id],
                )
            )
    return out


def _producer_of(index: TraceIndex, tool_step: Step) -> Optional[Step]:
    """The LLM step whose tool call produced ``tool_step`` (nearest before)."""
    pos = index.position(tool_step)
    best: Optional[Step] = None
    call_id = tool_step.tool_call.call_id if tool_step.tool_call else None
    for step in index.steps:
        if step.type != "llm_call" or index.position(step) >= pos:
            continue
        if call_id and any(
            c.call_id == call_id for c in step.llm_call.parsed_output.tool_calls
        ):
            best = step
    if best is not None:
        return best
    # Fall back to the nearest LLM step (imported traces often lose call ids).
    for step in reversed(index.steps):
        if step.type == "llm_call" and index.position(step) < pos:
            return step
    return None


# ------------------------------------------------------------------ 4. loop


def _normalized(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except (ValueError, TypeError):
            return value
    return value


def _same_keys(a: Any, b: Any) -> bool:
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a) == set(b)
    return True


def _near_identical(a: Any, b: Any, ratio: float) -> bool:
    if isinstance(a, str) and isinstance(b, str):
        return difflib.SequenceMatcher(None, a, b).ratio() >= ratio
    return a == b


def _args_equivalent(a: Any, b: Any, ratio: float) -> bool:
    a, b = _normalized(a), _normalized(b)
    if a == b:
        return True
    if not _same_keys(a, b):
        return False
    if not isinstance(a, dict) or not isinstance(b, dict):
        return _near_identical(a, b, ratio)
    if set(a) != set(b):
        return False
    for key in a:
        x, y = a[key], b[key]
        if type(x) is not type(y):
            return False
        if not _near_identical(x, y, ratio):
            return False
    return True


def _output_signature(step: Step) -> str:
    tool = step.tool_call
    return json.dumps(
        [tool.error, tool.raw_output], sort_keys=True, ensure_ascii=False, default=str
    )


def detect_loop(index: TraceIndex, config: DetectorConfig) -> list[Candidate]:
    tools = _tool_steps(index)
    out: list[Candidate] = []
    used: set[str] = set()

    def group_is_loop(group: list[Step]) -> Optional[list[Step]]:
        if len(group) < config.loop_threshold:
            return None
        # No progress: the state hash is unchanged between repeats, or every
        # output/error is identical.
        hashes = [_state_after(index, index.position(s) - 1) for s in group]
        frozen = len({h for h in hashes if h is not None}) <= 1 and any(h is not None for h in hashes)
        signatures = {_output_signature(s) for s in group}
        if frozen or len(signatures) == 1:
            return group
        return None

    i = 0
    while i < len(tools):
        anchor = tools[i]
        name = anchor.tool_call.name
        group = [anchor]
        j = i + 1
        while j < len(tools) and tools[j].tool_call.name == name:
            if _args_equivalent(anchor.tool_call.arguments, tools[j].tool_call.arguments, config.loop_near_identical_ratio):
                group.append(tools[j])
                j += 1
            else:
                break
        confirmed_group = group_is_loop(group)
        if confirmed_group:
            out.append(_loop_candidate(index, confirmed_group, config))
            used.update(s.step_id for s in confirmed_group)
            i = j
            continue
        i += 1
    return out


def _loop_candidate(index: TraceIndex, group: list[Step], config: DetectorConfig) -> Candidate:
    name = group[0].tool_call.name
    start = index.position(group[0])
    end = index.position(group[-1])
    llm_calls = 0
    tokens = 0
    for step in index.steps:
        pos = index.position(step)
        if step.type == "llm_call" and start <= pos <= end and step.llm_call:
            llm_calls += 1
            if step.llm_call.usage and isinstance(step.llm_call.usage.total_tokens, int):
                tokens += step.llm_call.usage.total_tokens
    evidence = [
        index.evidence(
            s,
            "tool_call.arguments",
            {"name": s.tool_call.name, "arguments": s.tool_call.arguments},
        )
        for s in group
    ]
    return Candidate(
        detector="loop",
        failure_type="loop",
        title=f"Tool loop ({name} x{len(group)})",
        explanation=(
            f"{len(group)} consecutive calls to {name!r} with equivalent arguments "
            f"and no progress, from {group[0].step_id}; {llm_calls} LLM calls and "
            f"{tokens} tokens were spent inside the loop."
        ),
        severity=Severity.HIGH,
        evidence=evidence,
        step_ids=[s.step_id for s in group],
        heuristic=True,
    )


def loop_spans(index: TraceIndex, config: DetectorConfig) -> list[tuple[int, int]]:
    """Position ranges (start LLM step, last looped tool step) of detected loops."""
    spans: list[tuple[int, int]] = []
    for cand in detect_loop(index, config):
        if not cand.step_ids:
            continue
        first_tool = index.by_id.get(cand.step_ids[0])
        last_tool = index.by_id.get(cand.step_ids[-1])
        if first_tool is None or last_tool is None:
            continue
        start_pos = 0
        for step in index.steps:
            if step.type == "llm_call" and index.position(step) < index.position(first_tool):
                start_pos = index.position(step)
        spans.append((start_pos, index.position(last_tool)))
    return spans


def detect_recursion_limit(index: TraceIndex, config: DetectorConfig) -> list[Candidate]:
    out: list[Candidate] = []
    message = index.trace.run_info.recursion_error
    for step in index.steps:
        if step.type == "error" and step.error is not None:
            text = f"{step.error.error_type} {step.error.message}"
            if "recursion" in text.lower():
                message = text
                evidence = [
                    index.evidence(step, "error.message", step.error.message),
                    index.evidence(step, "error.error_type", step.error.error_type),
                ]
                repeated = _last_repeated_tool_pattern(index, config)
                if repeated:
                    evidence.append(repeated)
                step_ids = [step.step_id] + (
                    [repeated.step_id] if repeated is not None else []
                )
                out.append(
                    Candidate(
                        detector="loop",
                        failure_type="loop",
                        title="Run stopped by the recursion limit",
                        explanation=(
                            "The graph ended with a recursion-limit error"
                            + ("; the last tool calls repeated." if repeated else ".")
                        ),
                        severity=Severity.HIGH,
                        evidence=evidence,
                        missing_data=[] if repeated else ["repeated tool-call pattern"],
                        step_ids=step_ids,
                        heuristic=True,
                    )
                )
                break
    if not out and message:
        last = _llm_steps(index)
        step_ids = [last[-1].step_id] if last else []
        evidence = []
        if last:
            evidence.append(index.evidence(last[-1], "run_info.recursion_error", message))
        out.append(
            Candidate(
                detector="loop",
                failure_type="loop",
                title="Run stopped by the recursion limit",
                explanation="The recorded run info names a recursion-limit error.",
                severity=Severity.HIGH,
                evidence=evidence,
                missing_data=[] if evidence else ["recursion-limit error record"],
                step_ids=step_ids,
                heuristic=True,
            )
        )
    return out


def _last_repeated_tool_pattern(index: TraceIndex, config: DetectorConfig) -> Optional[EvidenceItem]:
    tools = _tool_steps(index)
    for back in (config.loop_threshold, 2):
        if len(tools) >= back:
            tail = tools[-back:]
            if len({t.tool_call.name for t in tail}) == 1 and all(
                _args_equivalent(tail[0].tool_call.arguments, t.tool_call.arguments, config.loop_near_identical_ratio)
                for t in tail
            ):
                return index.evidence(
                    tail[-1],
                    "tool_call.arguments",
                    {"name": tail[-1].tool_call.name, "arguments": tail[-1].tool_call.arguments},
                )
    return None


# ------------------------------------------------------------------ 5. tool_output_drift


_TYPE_NAMES = {
    type(None): "null",
    bool: "bool",
    int: "number",
    float: "number",
    str: "string",
}


def _type_name(value: Any) -> str:
    if isinstance(value, dict):
        return "object"
    if isinstance(value, list):
        return "array"
    return _TYPE_NAMES.get(type(value), type(value).__name__)


def infer_schema(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return {"type": "object", "fields": {k: infer_schema(v) for k, v in sorted(value.items())}}
    if isinstance(value, list):
        return {"type": "array", "items": infer_schema(value[0]) if value else None}
    return {"type": _type_name(value)}


def schema_diff(schema: dict[str, Any], value: Any) -> dict[str, list[str]]:
    """Return removed/added/retyped/renamed paths for one output value."""
    removed: list[str] = []
    added: list[str] = []
    retyped: list[str] = []

    def walk(node: dict[str, Any], val: Any, path: str) -> None:
        expected = node.get("type")
        seen = _type_name(val)
        if expected == "number" and seen == "number":
            pass
        elif expected and expected != seen:
            retyped.append(path or "<root>")
            return
        if node.get("type") == "object" and isinstance(val, dict):
            for key in sorted(node["fields"]):
                child = f"{path}.{key}" if path else key
                if key not in val:
                    removed.append(child)
                else:
                    walk(node["fields"][key], val[key], child)
            for key in sorted(val):
                if key not in node["fields"]:
                    added.append(f"{path}.{key}" if path else key)
        if node.get("type") == "array" and isinstance(val, list) and node.get("items") and val:
            walk(node["items"], val[0], f"{path}[0]")

    walk(schema, value, "")
    return {"removed": removed, "added": added, "retyped": retyped}


def _successful_output(step: Step) -> bool:
    tool = step.tool_call
    return tool.error is None and not _is_empty_output(tool.raw_output)


def _schema_from_baseline(trace: Trace, tool_name: str) -> Optional[dict[str, Any]]:
    for step in trace.ordered():
        if step.type == "tool_call" and step.tool_call and step.tool_call.name == tool_name:
            if _successful_output(step):
                return infer_schema(step.tool_call.raw_output)
    return None


def _baseline_output(trace: Trace, tool_name: str) -> Optional[tuple[str, Any]]:
    for step in trace.ordered():
        if step.type == "tool_call" and step.tool_call and step.tool_call.name == tool_name:
            if _successful_output(step):
                return step.step_id, step.tool_call.raw_output
    return None


def detect_tool_output_drift(
    index: TraceIndex,
    config: DetectorConfig,
    baselines: Optional[list[Trace]] = None,
) -> list[Candidate]:
    out: list[Candidate] = []
    # Reference schemas: learned from the run's first successful outputs, or
    # from the optional ``--baseline`` traces of earlier runs.
    schemas: dict[str, dict[str, Any]] = {}
    first_step: dict[str, Step] = {}
    baseline_ref: dict[str, tuple[str, Any]] = {}
    if baselines:
        names = {s.tool_call.name for s in _tool_steps(index) if s.tool_call}
        for name in sorted(n for n in names if n):
            for base in baselines:
                found = _baseline_output(base, name)
                if found is not None:
                    baseline_ref[name] = found
                    schemas[name] = infer_schema(found[1])
                    break

    # A repeated loop of the same call returns the same shape from the second
    # call on: that is a loop signal, not output drift, so skipped calls are
    # not compared against the pre-loop reference shape.
    loop_members = {
        sid for cand in detect_loop(index, config) for sid in cand.step_ids
    }
    for step in _tool_steps(index):
        tool = step.tool_call
        name = tool.name
        if not name or tool.error is not None or _is_empty_output(tool.raw_output):
            continue
        if step.step_id in loop_members:
            continue
        if name not in schemas:
            schemas[name] = infer_schema(tool.raw_output)
            first_step[name] = step
            continue
        diff = schema_diff(schemas[name], tool.raw_output)
        if not (diff["removed"] or diff["added"] or diff["retyped"]):
            continue
        if name in baseline_ref:
            ref_step_id, ref_output = baseline_ref[name]
        else:
            ref_step_id, ref_output = first_step[name].step_id, first_step[name].tool_call.raw_output
        is_rename = (
            len(diff["removed"]) == 1 and len(diff["added"]) == 1 and not diff["retyped"]
        )
        renamed = is_rename and _args_equivalent_type_check(
            schemas[name], tool.raw_output, diff["removed"][0], diff["added"][0]
        )
        kind = "renamed_key" if renamed else (
            "retyped" if diff["retyped"] else "shape_changed"
        )
        evidence = [
            index.evidence_at(ref_step_id, "tool_call.raw_output", ref_output),
            index.evidence(step, "tool_call.raw_output", tool.raw_output),
        ]
        out.append(
            Candidate(
                detector="tool_output_drift",
                failure_type="tool_output_drift",
                title=f"Tool output drift ({name}: {kind})",
                explanation=(
                    f"Tool {name!r} output at {step.step_id} changed shape versus "
                    f"{ref_step_id}: removed={diff['removed']}, "
                    f"added={diff['added']}, retyped={diff['retyped']}."
                ),
                severity=Severity.HIGH if renamed else Severity.MEDIUM,
                evidence=evidence,
                step_ids=[step.step_id],
                heuristic=not renamed,
            )
        )
        # Adopt the new shape so one change is reported once, not per call.
        schemas[name] = infer_schema(tool.raw_output)
        if name not in baseline_ref:
            first_step[name] = step
    return out


def _args_equivalent_type_check(
    schema: dict[str, Any], value: Any, removed: str, added: str
) -> bool:
    """True when a removed key and an added key carry the same value type."""
    def find(node: dict[str, Any], val: Any, path: str) -> Optional[dict[str, Any]]:
        if path == "":
            return node
        head, _, rest = path.partition(".")
        fields = node.get("fields", {})
        if head not in fields or not isinstance(val, dict):
            return None
        return find(fields[head], val.get(head), rest)

    rem_parent = removed.rsplit(".", 1)[0] if "." in removed else ""
    add_parent = added.rsplit(".", 1)[0] if "." in added else ""
    if rem_parent != add_parent:
        return False
    node = find(schema, value, rem_parent) if rem_parent else schema
    if node is None:
        return False
    rem_key = removed.rsplit(".", 1)[-1]
    add_key = added.rsplit(".", 1)[-1]
    rem_schema = node.get("fields", {}).get(rem_key)
    if rem_schema is None:
        return False
    return rem_schema.get("type") == _type_name(value.get(add_key))


# ------------------------------------------------------------------ 6. empty_tool_output


def detect_empty_tool_output(index: TraceIndex, config: DetectorConfig) -> list[Candidate]:
    out: list[Candidate] = []
    tools = _tool_steps(index)
    looped_tool_steps = {
        sid for cand in detect_loop(index, config) for sid in cand.step_ids
    }
    for i, step in enumerate(tools):
        tool = step.tool_call
        if tool.error is not None or not _is_empty_output(tool.raw_output):
            continue
        nxt = index.next_llm(step)
        if nxt is None:
            continue
        if step.step_id in looped_tool_steps:
            # The loop detector already reports the repeated empty calls.
            continue
        # The model proceeded without signalling a failure on the empty result.
        # An explicit retry of the same tool with the same (or equivalent)
        # arguments is a retry signal, so the output is not silently accepted.
        if _retries_same_call(index, step, tools[i + 1 :], config):
            continue

        contradicting: list[EvidenceItem] = []
        non_empty_before: Optional[Step] = None
        for earlier in tools[:i]:
            if earlier.tool_call.name == tool.name and not _is_empty_output(earlier.tool_call.raw_output):
                non_empty_before = earlier
        if non_empty_before is not None:
            contradicting.append(
                index.evidence(
                    non_empty_before,
                    "tool_call.raw_output",
                    non_empty_before.tool_call.raw_output,
                )
            )
        out.append(
            Candidate(
                detector="empty_tool_output",
                failure_type="empty_tool_output",
                title=f"Empty tool output ({tool.name})",
                explanation=(
                    f"Tool {tool.name!r} at {step.step_id} returned an empty result and "
                    f"the model proceeded at {nxt.step_id} without an error or retry."
                    + (
                        f" The same tool returned non-empty output earlier at "
                        f"{non_empty_before.step_id}."
                        if non_empty_before is not None
                        else ""
                    )
                ),
                severity=Severity.MEDIUM,
                evidence=[
                    index.evidence(step, "tool_call.raw_output", tool.raw_output),
                    index.evidence(nxt, "llm_call.parsed_output", nxt.llm_call.parsed_output.model_dump()),
                ],
                contradicting_evidence=contradicting,
                missing_data=[],
                step_ids=[step.step_id, nxt.step_id],
                heuristic=True,
            )
        )
    return out


def _retries_same_call(
    index: TraceIndex, step: Step, later: list[Step], config: DetectorConfig
) -> bool:
    nxt = index.next_llm(step)
    if nxt is None:
        return False
    limit = index.position(nxt)
    for other in later:
        if index.position(other) > limit:
            break
        if other.tool_call.name != step.tool_call.name:
            return False
        if not _args_equivalent(
            step.tool_call.arguments,
            other.tool_call.arguments,
            config.loop_near_identical_ratio,
        ):
            return False
        return True
    return False


# ------------------------------------------------------------------ 7. premature_termination


def detect_premature_termination(index: TraceIndex, config: DetectorConfig) -> list[Candidate]:
    llm_steps = _llm_steps(index)
    if not llm_steps:
        return []
    last = llm_steps[-1]
    # A later tool/state/error/LLM step means the LLM step was not the end.
    if any(
        index.position(s) > index.position(last) and s.type in ("tool_call", "llm_call")
        for s in index.steps
    ):
        return []
    llm = last.llm_call
    # The stop reason must be a recorded, recognised provider value: an empty
    # final answer with no usable stop reason cannot be called premature.
    cls, known = index.finish(llm)
    if not known:
        return []
    if not _is_empty_text(llm.parsed_output.text):
        return []
    if cls == "tool_stop":
        return []
    evidence = [index.evidence(last, "llm_call.parsed_output", llm.parsed_output.model_dump())]
    if llm.finish_reason_raw is not None:
        evidence.append(index.evidence(last, "llm_call.finish_reason_raw", llm.finish_reason_raw))
    if llm.block_reason_raw is not None:
        evidence.append(
            index.evidence(last, "llm_call.block_reason_raw", llm.block_reason_raw)
        )
    if llm.parsed_output.tool_calls:
        trigger = "no final text was produced although tool calls were emitted"
    elif cls == "normal_stop":
        trigger = "the final response stopped normally but carries no text"
    else:
        trigger = f"the final response is empty and was cut short (finish class {cls})"
    missing = []
    if index.trace.run_info.outcome in (None, "unknown"):
        missing.append("run_info.outcome")
    return [
        Candidate(
            detector="premature_termination",
            failure_type="premature_termination",
            title="Run ended without a final answer",
            explanation=f"The run ends at LLM step {last.step_id}: {trigger}.",
            severity=Severity.MEDIUM,
            evidence=evidence,
            missing_data=missing,
            step_ids=[last.step_id],
            heuristic=True,
        )
    ]


# ------------------------------------------------------------------ registry


DetectorFn = Callable[..., list[Candidate]]

DETECTORS: dict[str, DetectorFn] = {
    "empty_response": detect_empty_response,
    "truncation": detect_truncation,
    "invalid_tool_args": detect_invalid_tool_args,
    "loop": detect_loop,
    "tool_output_drift": detect_tool_output_drift,
    "empty_tool_output": detect_empty_tool_output,
    "premature_termination": detect_premature_termination,
}


__all__ = [
    "DETECTORS",
    "TraceIndex",
    "detect_empty_response",
    "detect_empty_tool_output",
    "detect_invalid_tool_args",
    "detect_loop",
    "detect_premature_termination",
    "detect_recursion_limit",
    "detect_tool_output_drift",
    "detect_truncation",
    "infer_schema",
    "schema_diff",
]
