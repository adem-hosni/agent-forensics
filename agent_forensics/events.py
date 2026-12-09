from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from uuid import UUID, uuid4

from pydantic import BaseModel, Field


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


class NodeExecution(BaseModel):
    name: str
    run_id: UUID
    parent_run_id: Optional[UUID] = None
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


class ToolCall(BaseModel):
    tool_name: str
    tool_call_id: Optional[str] = None
    run_id: UUID
    parent_run_id: Optional[UUID] = None
    start_time: datetime
    end_time: Optional[datetime] = None
    duration_ms: Optional[int] = None  # NEW
    status: str = "unknown"  # NEW: success | failed | empty | unknown
    attempt: int = 1  # NEW: 1-indexed retry attempt
    input: Any = None
    output: Any = None
    raw_output: Optional[Any] = None
    model_visible_output: Optional[Any] = None
    output_type: Optional[str] = None
    tool_metadata: Dict[str, Any] = Field(default_factory=dict)
    errors: List[ErrorRecord] = Field(default_factory=list)


class LLMCall(BaseModel):
    model_name: Optional[str] = None
    provider: Optional[str] = None
    llm_config: Dict[str, Any] = Field(default_factory=dict)
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    run_id: UUID
    parent_run_id: Optional[UUID] = None
    start_time: datetime
    end_time: Optional[datetime] = None
    prompts: Any = None
    responses: Any = None
    token_usage: Dict[str, int] = Field(default_factory=dict)
    generation_info: Dict[str, Any] = Field(default_factory=dict)
    errors: List[ErrorRecord] = Field(default_factory=list)


class WorkflowTrace(BaseModel):
    run_id: UUID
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
    graph_topology: Dict[str, Any] = Field(default_factory=dict)
    errors: List[ErrorRecord] = Field(default_factory=list)
    had_error: bool = False  # any error was recorded anywhere
    completed: bool = False  # NEW: graph ran to completion
    failed: bool = False  # NEW: graph terminated with an exception
