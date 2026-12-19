from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from uuid import UUID, uuid4

from pydantic import BaseModel, Field, model_validator


def _now() -> datetime:
    return datetime.now(timezone.utc)


class ErrorRecord(BaseModel):
    error_id: UUID = Field(default_factory=uuid4)
    error_type: str
    error_message: str
    traceback: Optional[str] = None
    event_type: str
    category: str = (
        "unknown"  # NEW: tool_execution | timeout | serialization | validation | cancelled | unknown
    )
    run_id: UUID
    parent_run_id: Optional[UUID] = None
    component_name: Optional[str] = None
    component_kind: str
    start_time: Optional[datetime] = None
    error_time: datetime = Field(default_factory=_now)
    input: Any = None
    metadata: Dict[str, Any] = Field(default_factory=dict)
    tags: List[str] = Field(default_factory=list)
    state_snapshot: Optional[Dict[str, Any]] = None
    retry_attempt: Optional[int] = None
    extra: Dict[str, Any] = Field(default_factory=dict)


class StateSnapshot(BaseModel):
    step: Optional[int] = None
    source: Optional[str] = None
    values: Dict[str, Any] = Field(default_factory=dict)
    next_nodes: List[str] = Field(default_factory=list)
    checkpoint_id: Optional[str] = None
    timestamp: Optional[datetime] = None
    retrieved_at: datetime = Field(default_factory=_now)


class InterruptRecord(BaseModel):
    """One ``interrupt()`` raised by the graph during the run (1.10)."""

    interrupt_id: Optional[str] = None
    value: Any = None
    node_name: Optional[str] = None
    run_id: Optional[UUID] = None
    checkpoint_id: Optional[str] = None
    step: Optional[int] = None
    captured_at: datetime = Field(default_factory=_now)


class NodeExecution(BaseModel):
    name: str
    run_id: UUID
    parent_run_id: Optional[UUID] = None
    seq: Optional[int] = None  # strictly monotonic per run, assigned at capture
    start_time: datetime
    end_time: Optional[datetime] = None
    input: Any = None
    output: Any = None
    state_before: Optional[Dict[str, Any]] = None
    state_after: Optional[Dict[str, Any]] = None
    state_updates: Dict[str, Any] = Field(default_factory=dict)
    metadata: Dict[str, Any] = Field(default_factory=dict)
    tags: List[str] = Field(default_factory=list)
    errors: List[ErrorRecord] = Field(default_factory=list)
    redacted: bool = False  # input/output passed through redaction
    truncated: bool = False  # input/output exceeds the capture size cap


class ToolCall(BaseModel):
    tool_name: str
    tool_call_id: Optional[str] = None
    run_id: UUID
    parent_run_id: Optional[UUID] = None
    seq: Optional[int] = None  # strictly monotonic per run, assigned at capture
    start_time: datetime
    end_time: Optional[datetime] = None
    duration_ms: Optional[int] = None  # NEW
    status: str = "unknown"  # NEW: success | failed | empty | unknown
    attempt: int = 1  # NEW: 1-indexed retry attempt
    attempts_reason: Optional[str] = None  # why the retry attempt happened
    input: Any = None
    output: Any = None
    raw_output: Optional[Any] = None
    raw_tool_output: Optional[Any] = None  # exact return value before parsing
    parsed_output: Optional[Any] = None  # structured parse of raw_output
    model_visible_output: Optional[Any] = None
    output_type: Optional[str] = None
    tool_metadata: Dict[str, Any] = Field(default_factory=dict)
    errors: List[ErrorRecord] = Field(default_factory=list)
    redacted: bool = False  # input/output passed through redaction
    truncated: bool = False  # input/output exceeds the capture size cap
    http_status: Optional[int] = None  # if the tool wraps an API call

    @model_validator(mode="after")
    def _default_parsed_output(self) -> "ToolCall":
        # Old traces (schema 1) carry only raw_output; it was already parsed.
        if self.parsed_output is None and self.raw_output is not None:
            self.parsed_output = self.raw_output
        return self


class LLMCall(BaseModel):
    model_name: Optional[str] = None
    provider: Optional[str] = None
    seq: Optional[int] = None  # strictly monotonic per run, assigned at capture
    llm_config: Dict[str, Any] = Field(default_factory=dict)
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    stop: Optional[Any] = None  # stop sequences, if the provider exposes them
    seed: Optional[int] = None
    tool_choice: Optional[Any] = None
    response_format: Optional[Any] = None
    run_id: UUID
    parent_run_id: Optional[UUID] = None
    start_time: datetime
    end_time: Optional[datetime] = None
    prompts: Any = None
    responses: Any = None
    bound_tools: List[Dict[str, Any]] = Field(default_factory=list)
    bound_tools_source: str = "unrecorded"  # explicit | graph_tool_node | unrecorded
    token_usage: Dict[str, int] = Field(default_factory=dict)
    generation_info: Dict[str, Any] = Field(default_factory=dict)
    parsed_output: Optional[Any] = None  # structured parse of the response, if recorded
    errors: List[ErrorRecord] = Field(default_factory=list)
    redacted: bool = False  # prompts/responses passed through redaction
    truncated: bool = False  # prompts/responses exceeds the capture size cap
    # Context-window facts (1.15). ``None`` when the provider does not expose
    # them; a set value lets the context detector compare usage against a limit.
    context_window_tokens: Optional[int] = None
    prompt_tokens: Optional[int] = None
    trimmed: bool = False  # a message list was trimmed/summarized before send
    trimmed_detail: Optional[str] = None
    # Streaming (1.17): the assembled text from on_*_stream chunks, and whether
    # it equals the final response content.
    streamed_text: Optional[str] = None
    stream_chunk_count: int = 0
    streamed_equals_response: Optional[bool] = None


class WorkflowTrace(BaseModel):
    run_id: UUID
    thread_id: Optional[str] = None  # LangGraph thread id, if supplied in config
    start_time: datetime
    end_time: Optional[datetime] = None
    input: Any = None
    final_state: Optional[Dict[str, Any]] = None
    final_output: Optional[Any] = None
    output: Optional[Any] = None
    nodes: List[NodeExecution] = Field(default_factory=list)
    tool_calls: List[ToolCall] = Field(default_factory=list)
    llm_calls: List[LLMCall] = Field(default_factory=list)
    state_history: List[StateSnapshot] = Field(default_factory=list)
    interrupts: List[InterruptRecord] = Field(default_factory=list)
    resumed_from_checkpoint: Optional[str] = None  # checkpoint id this run resumed
    graph_topology: Dict[str, Any] = Field(default_factory=dict)
    errors: List[ErrorRecord] = Field(default_factory=list)
    raw_events: List[Dict[str, Any]] = Field(default_factory=list)
    state_capture_status: str = "unknown"  # ok | no_checkpointer | failed | unknown
    state_capture_error: Optional[str] = None
    had_error: bool = False  # any error was recorded anywhere
    completed: bool = False  # NEW: graph ran to completion
    failed: bool = False  # NEW: graph terminated with an exception
    incomplete: bool = False  # capture detected gaps (start without end, etc.)
    gap_reason: Optional[str] = None  # human-readable summary of the first gap
    redacted: bool = False  # any record in this run was redacted
    truncated: bool = False  # any record in this run was truncated
