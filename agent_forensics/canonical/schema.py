"""Canonical trace format (schema version 1).

Framework-neutral, provider-neutral, versioned record of one agent run. Every
detector in :mod:`agent_forensics.canonical.detectors` reads this model only; it
never touches the recorder's objects or a framework type.

Design rules (see ``PLAN.md``):

* Every field a detector needs is optional. Missing data downgrades a finding,
  it never crashes analysis.
* ``capture_level`` states how complete the data behind a step is:
  ``raw`` (the provider body as received), ``parsed_only`` (only parsed fields
  are known, e.g. an imported OTel span) or ``partial`` (a raw body exists but
  part of it was lost, e.g. streaming callbacks).
* ``finish_reason_raw`` is the provider's own value, never a normalized one.
* Output is deterministic: the model holds no timestamps created at analysis
  time and no random ids.

Serialization is canonical JSON (sorted keys, fixed separators) so the same
trace always produces byte-identical text.
"""

from __future__ import annotations

import json
from enum import Enum
from typing import Any, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, model_validator

TRACE_SCHEMA_VERSION = "1"

CaptureLevel = Literal["raw", "parsed_only", "partial"]
StepType = Literal["llm_call", "tool_call", "state_transition", "error"]
Framework = Literal["langgraph", "other"]
Source = Literal["recorder", "otel", "openinference"]
Provider = Literal["openai", "anthropic", "gemini", "mistral", "ollama", "other"]


class CanonicalModel(BaseModel):
    """Base for canonical records: extra keys are preserved, never guessed."""

    model_config = ConfigDict(extra="allow")


class ToolDefinition(CanonicalModel):
    """One tool offered to the model (name plus its JSON schema)."""

    name: str
    description: Optional[str] = None
    parameters_schema: Optional[dict[str, Any]] = None


class Message(CanonicalModel):
    role: str
    content: Any = None
    name: Optional[str] = None
    tool_call_id: Optional[str] = None
    tool_calls: list["CanonicalToolCall"] = Field(default_factory=list)


class LLMRequest(CanonicalModel):
    messages: list[Message] = Field(default_factory=list)
    tools: list[ToolDefinition] = Field(default_factory=list)
    params: dict[str, Any] = Field(default_factory=dict)


class CanonicalToolCall(CanonicalModel):
    """One tool call as emitted by the model (inside an LLM step output).

    ``raw_arguments`` is the provider string exactly as emitted;
    ``parsed_arguments`` is the JSON parse or ``None``; ``parse_error`` is the
    parse failure message when the arguments were not valid JSON.
    """

    call_id: Optional[str] = None
    name: Optional[str] = None
    raw_arguments: Optional[str] = None
    parsed_arguments: Optional[Any] = None
    parse_error: Optional[str] = None


class LLMOutput(CanonicalModel):
    text: str = ""
    tool_calls: list[CanonicalToolCall] = Field(default_factory=list)


class LLMStreamInfo(CanonicalModel):
    events_seen: Optional[int] = None
    ended_cleanly: Optional[bool] = None
    open_tool_blocks_at_end: Optional[int] = None


class LLMUsage(CanonicalModel):
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    total_tokens: Optional[int] = None


class LLMStep(CanonicalModel):
    provider: Provider = "other"
    provider_raw: Optional[str] = None
    model: Optional[str] = None
    request: LLMRequest = Field(default_factory=LLMRequest)
    raw_response: Optional[dict[str, Any]] = None
    parsed_output: LLMOutput = Field(default_factory=LLMOutput)
    finish_reason_raw: Optional[str] = None
    block_reason_raw: Optional[str] = None
    usage: Optional[LLMUsage] = None
    stream: Optional[LLMStreamInfo] = None


class ToolStep(CanonicalModel):
    name: Optional[str] = None
    call_id: Optional[str] = None
    arguments: Optional[Any] = None
    raw_output: Optional[Any] = None
    error: Optional[str] = None
    duration_ms: Optional[float] = None


class StateTransitionStep(CanonicalModel):
    state_before_hash: Optional[str] = None
    state_after_hash: Optional[str] = None
    changed_keys: list[str] = Field(default_factory=list)
    node: Optional[str] = None


class ErrorStep(CanonicalModel):
    error_type: str
    message: str = ""
    traceback: Optional[str] = None
    category: Optional[str] = None


class Step(CanonicalModel):
    """One ordered step. ``type`` selects which payload field is set."""

    step_id: str
    parent_id: Optional[str] = None
    index: int
    type: StepType
    started_at: Optional[str] = None
    ended_at: Optional[str] = None
    capture_level: CaptureLevel = "partial"
    llm_call: Optional[LLMStep] = None
    tool_call: Optional[ToolStep] = None
    state_transition: Optional[StateTransitionStep] = None
    error: Optional[ErrorStep] = None

    def payload(self) -> Optional[CanonicalModel]:
        return getattr(self, self.type, None)


class RunInfo(CanonicalModel):
    """Optional run-level facts used by run-shaped detectors."""

    outcome: Optional[Literal["completed", "failed", "unknown"]] = None
    final_output: Optional[Any] = None
    recursion_error: Optional[str] = None


class Trace(CanonicalModel):
    trace_schema_version: str = TRACE_SCHEMA_VERSION
    run_id: str
    framework: Framework = "other"
    source: Source = "recorder"
    steps: list[Step] = Field(default_factory=list)
    run_info: RunInfo = Field(default_factory=RunInfo)
    import_warnings: list[str] = Field(default_factory=list)
    missing_data_hints: list[str] = Field(default_factory=list)

    def step_by_id(self, step_id: str) -> Optional[Step]:
        for step in self.steps:
            if step.step_id == step_id:
                return step
        return None

    def ordered(self) -> list[Step]:
        return sorted(self.steps, key=lambda s: (s.index, s.step_id))

    def canonical_json(self) -> str:
        """Deterministic JSON text: sorted keys, fixed separators, no NaN."""
        return json.dumps(
            self.model_dump(mode="json"),
            sort_keys=True,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ) + "\n"


LLMStep.model_rebuild()
Message.model_rebuild()


# ----------------------------------------------------------------- validation


class ValidationErrorItem(BaseModel):
    path: str
    message: str


def _leaf_errors(exc: Exception) -> list[ValidationErrorItem]:
    """Flatten a pydantic ValidationError into precise path-based items."""
    items: list[ValidationErrorItem] = []
    errors = getattr(exc, "errors", None)
    if errors is None:
        return [ValidationErrorItem(path="", message=str(exc))]
    for err in errors():
        loc = ".".join(str(p) for p in err.get("loc", ()))
        items.append(
            ValidationErrorItem(path=loc or "<root>", message=err.get("msg", "error"))
        )
    return items


def _unique_step_ids(trace: Trace) -> list[ValidationErrorItem]:
    seen: set[str] = set()
    out: list[ValidationErrorItem] = []
    for i, step in enumerate(trace.steps):
        if step.step_id in seen:
            out.append(
                ValidationErrorItem(
                    path=f"steps.{i}.step_id",
                    message=f"duplicate step_id {step.step_id!r}",
                )
            )
        seen.add(step.step_id)
    return out


def _index_order(trace: Trace) -> list[ValidationErrorItem]:
    out: list[ValidationErrorItem] = []
    last = None
    for i, step in enumerate(trace.steps):
        if last is not None and step.index <= last:
            out.append(
                ValidationErrorItem(
                    path=f"steps.{i}.index",
                    message=f"index {step.index} is not greater than {last} "
                    "(steps must be listed in increasing index order)",
                )
            )
        last = step.index
    return out


def _dangling_parents(trace: Trace) -> list[ValidationErrorItem]:
    ids = {s.step_id for s in trace.steps}
    return _dangling_parent_ids(ids, [s.parent_id for s in trace.steps])


def _dangling_parent_ids(
    ids: set[str], parents: list[Optional[str]]
) -> list[ValidationErrorItem]:
    out: list[ValidationErrorItem] = []
    for i, parent in enumerate(parents):
        if parent is not None and parent not in ids:
            out.append(
                ValidationErrorItem(
                    path=f"steps.{i}.parent_id",
                    message=f"parent_id {parent!r} names no step",
                )
            )
    return out


def validate_trace(data: Any) -> list[ValidationErrorItem]:
    """Validate raw data as a canonical trace; return path-based errors.

    Returns an empty list when the trace is valid. Never raises for malformed
    input: a non-object input yields a single ``<root>`` error.
    """
    if not isinstance(data, dict):
        return [ValidationErrorItem(path="<root>", message="trace must be a JSON object")]
    errors: list[ValidationErrorItem] = []
    version = data.get("trace_schema_version")
    if version != TRACE_SCHEMA_VERSION:
        errors.append(
            ValidationErrorItem(
                path="trace_schema_version",
                message=f"expected {TRACE_SCHEMA_VERSION!r}, got {version!r}",
            )
        )
        # Keep validating the remaining fields so the caller sees every problem.
    try:
        trace = Trace.model_validate(data)
    except Exception as exc:  # pydantic ValidationError or a malformed payload
        errors += _leaf_errors(exc)
        try:
            trace = Trace.model_construct(**{**data, "steps": []})
        except Exception:
            return errors
        return errors + _structural_errors(data) + _raw_dangling_parents(data)
    return errors + _unique_step_ids(trace) + _index_order(trace) + _dangling_parents(trace)


def _raw_dangling_parents(data: dict) -> list[ValidationErrorItem]:
    raw_steps = data.get("steps") if isinstance(data.get("steps"), list) else []
    ids = {
        s.get("step_id")
        for s in raw_steps
        if isinstance(s, dict) and isinstance(s.get("step_id"), str)
    }
    parents = [
        s.get("parent_id") if isinstance(s, dict) else None for s in raw_steps
    ]
    return _dangling_parent_ids(ids, parents)


def _structural_errors(data: dict) -> list[ValidationErrorItem]:
    """Structural step checks that survive a partially invalid payload."""
    raw_steps = data.get("steps")
    if not isinstance(raw_steps, list):
        return [ValidationErrorItem(path="steps", message="must be a list")]
    out: list[ValidationErrorItem] = []
    seen: set[str] = set()
    last: Optional[int] = None
    for i, step in enumerate(raw_steps):
        if not isinstance(step, dict):
            out.append(ValidationErrorItem(path=f"steps.{i}", message="must be an object"))
            continue
        sid = step.get("step_id")
        if isinstance(sid, str):
            if sid in seen:
                out.append(
                    ValidationErrorItem(
                        path=f"steps.{i}.step_id", message=f"duplicate step_id {sid!r}"
                    )
                )
            seen.add(sid)
        index = step.get("index")
        if isinstance(index, int) and not isinstance(index, bool):
            if last is not None and index <= last:
                out.append(
                    ValidationErrorItem(
                        path=f"steps.{i}.index",
                        message=f"index {index} is not greater than {last} "
                        "(steps must be listed in increasing index order)",
                    )
                )
            last = index
    return out


def load_trace(path: str) -> Trace:
    """Load and validate a canonical trace file; raise on invalid input."""
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    errors = validate_trace(data)
    if errors:
        rendered = "; ".join(f"{e.path}: {e.message}" for e in errors)
        raise ValueError(f"invalid canonical trace {path!r}: {rendered}")
    return Trace.model_validate(data)


__all__ = [
    "TRACE_SCHEMA_VERSION",
    "CanonicalToolCall",
    "CaptureLevel",
    "ErrorStep",
    "LLMOutput",
    "LLMRequest",
    "LLMStep",
    "LLMStreamInfo",
    "LLMUsage",
    "Message",
    "RunInfo",
    "StateTransitionStep",
    "Step",
    "StepType",
    "ToolDefinition",
    "ToolStep",
    "Trace",
    "ValidationErrorItem",
    "load_trace",
    "validate_trace",
]

# ``Union`` is imported for re-export by importers that type a step payload.
_Payload = Union[LLMStep, ToolStep, StateTransitionStep, ErrorStep]
