"""SQLAlchemy ORM models for recorded LangGraph runs.

Design notes:
  - Table names are plural snake_case.
  - PK column is always `id` (== the Pydantic run_id / error_id).
  - Sub-models carry `ordinal` for lossless reconstruction order.
  - Errors live once in `error_records`, with nullable FKs back to the
    specific component (node_execution / tool_call / llm_call).
  - The reserved `metadata` attribute is exposed as `metadata_json`
    (Python) while the SQL column is `metadata` — matches the Pydantic field.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, Optional

from sqlalchemy import (
    Boolean,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

from .types import JSONType, UTCDateTime, UUIDType


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    """Shared Declarative base."""


class SchemaMeta(Base):
    __tablename__ = "schema_meta"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    version: Mapped[str] = mapped_column(String(32), nullable=False)
    migrated_at: Mapped[datetime] = mapped_column(
        UTCDateTime, nullable=False, default=_utc_now
    )


class WorkflowRun(Base):
    """One recorded WorkflowTrace."""

    __tablename__ = "workflow_runs"

    id: Mapped[uuid.UUID] = mapped_column(UUIDType, primary_key=True)
    graph_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    thread_id: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)

    input: Mapped[Optional[Any]] = mapped_column(JSONType, nullable=True)
    final_state: Mapped[Optional[Any]] = mapped_column(JSONType, nullable=True)
    final_output: Mapped[Optional[Any]] = mapped_column(JSONType, nullable=True)
    output: Mapped[Optional[Any]] = mapped_column(JSONType, nullable=True)
    graph_topology: Mapped[dict] = mapped_column(JSONType, nullable=False, default=dict)
    interrupts: Mapped[list] = mapped_column(JSONType, nullable=False, default=list)
    resumed_from_checkpoint: Mapped[Optional[str]] = mapped_column(
        String(255), nullable=True
    )

    started_at: Mapped[datetime] = mapped_column(UTCDateTime, nullable=False)
    finished_at: Mapped[Optional[datetime]] = mapped_column(UTCDateTime, nullable=True)

    completed: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    failed: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    had_error: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    incomplete: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    gap_reason: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    redacted: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    truncated: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    state_capture_status: Mapped[Optional[str]] = mapped_column(
        String(32), nullable=True, default="unknown"
    )
    state_capture_error: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    created_at: Mapped[datetime] = mapped_column(
        UTCDateTime, nullable=False, default=_utc_now
    )

    node_executions: Mapped[list["NodeExecution"]] = relationship(
        back_populates="workflow_run",
        cascade="all, delete-orphan",
        order_by="NodeExecution.ordinal",
    )
    tool_calls: Mapped[list["ToolCall"]] = relationship(
        back_populates="workflow_run",
        cascade="all, delete-orphan",
        order_by="ToolCall.ordinal",
    )
    llm_calls: Mapped[list["LlmCall"]] = relationship(
        back_populates="workflow_run",
        cascade="all, delete-orphan",
        order_by="LlmCall.ordinal",
    )
    state_snapshots: Mapped[list["StateSnapshot"]] = relationship(
        back_populates="workflow_run",
        cascade="all, delete-orphan",
        order_by="StateSnapshot.ordinal",
    )
    error_records: Mapped[list["ErrorRecord"]] = relationship(
        back_populates="workflow_run",
        cascade="all, delete-orphan",
        order_by="ErrorRecord.ordinal",
        foreign_keys="ErrorRecord.workflow_run_id",
    )
    raw_events: Mapped[list["RawEvent"]] = relationship(
        back_populates="workflow_run",
        cascade="all, delete-orphan",
        order_by="RawEvent.ordinal",
    )

    __table_args__ = (
        Index("ix_workflow_runs_graph_started", "graph_id", "started_at"),
        Index("ix_workflow_runs_thread", "thread_id", "started_at"),
        Index(
            "ix_workflow_runs_status",
            "completed",
            "failed",
            "had_error",
        ),
    )


class NodeExecution(Base):
    __tablename__ = "node_executions"

    id: Mapped[uuid.UUID] = mapped_column(UUIDType, primary_key=True)
    workflow_run_id: Mapped[uuid.UUID] = mapped_column(
        UUIDType,
        ForeignKey(
            "workflow_runs.id",
            ondelete="CASCADE",
            name="fk_node_executions_workflow_run_id",
        ),
        nullable=False,
    )
    parent_run_id: Mapped[Optional[uuid.UUID]] = mapped_column(UUIDType, nullable=True)
    ordinal: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    seq: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)

    node_name: Mapped[str] = mapped_column(String(255), nullable=False)

    started_at: Mapped[datetime] = mapped_column(UTCDateTime, nullable=False)
    finished_at: Mapped[Optional[datetime]] = mapped_column(UTCDateTime, nullable=True)

    input: Mapped[Optional[Any]] = mapped_column(JSONType, nullable=True)
    output: Mapped[Optional[Any]] = mapped_column(JSONType, nullable=True)
    state_before: Mapped[Optional[Any]] = mapped_column(JSONType, nullable=True)
    state_after: Mapped[Optional[Any]] = mapped_column(JSONType, nullable=True)
    state_updates: Mapped[dict] = mapped_column(JSONType, nullable=False, default=dict)
    metadata_json: Mapped[dict] = mapped_column(
        "metadata", JSONType, nullable=False, default=dict
    )
    tags: Mapped[list] = mapped_column(JSONType, nullable=False, default=list)
    redacted: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    truncated: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)

    created_at: Mapped[datetime] = mapped_column(
        UTCDateTime, nullable=False, default=_utc_now
    )

    workflow_run: Mapped[WorkflowRun] = relationship(back_populates="node_executions")
    error_records: Mapped[list["ErrorRecord"]] = relationship(
        back_populates="node_execution",
        foreign_keys="ErrorRecord.node_execution_id",
    )

    __table_args__ = (
        Index("ix_node_executions_name_started", "node_name", "started_at"),
        Index("ix_node_executions_run_ordinal", "workflow_run_id", "ordinal"),
    )


class ToolCall(Base):
    __tablename__ = "tool_calls"

    id: Mapped[uuid.UUID] = mapped_column(UUIDType, primary_key=True)
    workflow_run_id: Mapped[uuid.UUID] = mapped_column(
        UUIDType,
        ForeignKey(
            "workflow_runs.id",
            ondelete="CASCADE",
            name="fk_tool_calls_workflow_run_id",
        ),
        nullable=False,
    )
    parent_run_id: Mapped[Optional[uuid.UUID]] = mapped_column(UUIDType, nullable=True)
    ordinal: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    seq: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)

    tool_name: Mapped[str] = mapped_column(String(255), nullable=False)
    tool_call_id: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="unknown")
    attempt: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    attempts_reason: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    started_at: Mapped[datetime] = mapped_column(UTCDateTime, nullable=False)
    finished_at: Mapped[Optional[datetime]] = mapped_column(UTCDateTime, nullable=True)
    duration_ms: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)

    input: Mapped[Optional[Any]] = mapped_column(JSONType, nullable=True)
    output: Mapped[Optional[Any]] = mapped_column(JSONType, nullable=True)
    raw_output: Mapped[Optional[Any]] = mapped_column(JSONType, nullable=True)
    raw_tool_output: Mapped[Optional[Any]] = mapped_column(JSONType, nullable=True)
    parsed_output: Mapped[Optional[Any]] = mapped_column(JSONType, nullable=True)
    model_visible_output: Mapped[Optional[Any]] = mapped_column(JSONType, nullable=True)
    output_type: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    tool_metadata: Mapped[dict] = mapped_column(JSONType, nullable=False, default=dict)
    redacted: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    truncated: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    http_status: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)

    created_at: Mapped[datetime] = mapped_column(
        UTCDateTime, nullable=False, default=_utc_now
    )

    workflow_run: Mapped[WorkflowRun] = relationship(back_populates="tool_calls")
    error_records: Mapped[list["ErrorRecord"]] = relationship(
        back_populates="tool_call",
        foreign_keys="ErrorRecord.tool_call_id",
    )

    __table_args__ = (
        Index("ix_tool_calls_name_started", "tool_name", "started_at"),
        Index("ix_tool_calls_call_id", "tool_call_id"),
        Index("ix_tool_calls_run_ordinal", "workflow_run_id", "ordinal"),
    )


class LlmCall(Base):
    __tablename__ = "llm_calls"

    id: Mapped[uuid.UUID] = mapped_column(UUIDType, primary_key=True)
    workflow_run_id: Mapped[uuid.UUID] = mapped_column(
        UUIDType,
        ForeignKey(
            "workflow_runs.id",
            ondelete="CASCADE",
            name="fk_llm_calls_workflow_run_id",
        ),
        nullable=False,
    )
    parent_run_id: Mapped[Optional[uuid.UUID]] = mapped_column(UUIDType, nullable=True)
    ordinal: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    seq: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)

    model_name: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    provider: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    llm_config: Mapped[dict] = mapped_column(JSONType, nullable=False, default=dict)
    temperature: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    max_tokens: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    stop: Mapped[Optional[Any]] = mapped_column(JSONType, nullable=True)
    seed: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    tool_choice: Mapped[Optional[Any]] = mapped_column(JSONType, nullable=True)
    response_format: Mapped[Optional[Any]] = mapped_column(JSONType, nullable=True)

    started_at: Mapped[datetime] = mapped_column(UTCDateTime, nullable=False)
    finished_at: Mapped[Optional[datetime]] = mapped_column(UTCDateTime, nullable=True)

    prompts: Mapped[Optional[Any]] = mapped_column(JSONType, nullable=True)
    responses: Mapped[Optional[Any]] = mapped_column(JSONType, nullable=True)
    bound_tools: Mapped[Optional[list]] = mapped_column(JSONType, nullable=True)
    bound_tools_source: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    token_usage: Mapped[dict] = mapped_column(JSONType, nullable=False, default=dict)
    generation_info: Mapped[dict] = mapped_column(
        JSONType, nullable=False, default=dict
    )
    parsed_output: Mapped[Optional[Any]] = mapped_column(JSONType, nullable=True)
    redacted: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    truncated: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    context_window_tokens: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    prompt_tokens: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    trimmed: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    trimmed_detail: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    streamed_text: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    stream_chunk_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    streamed_equals_response: Mapped[Optional[bool]] = mapped_column(
        Boolean, nullable=True
    )

    created_at: Mapped[datetime] = mapped_column(
        UTCDateTime, nullable=False, default=_utc_now
    )

    workflow_run: Mapped[WorkflowRun] = relationship(back_populates="llm_calls")
    error_records: Mapped[list["ErrorRecord"]] = relationship(
        back_populates="llm_call",
        foreign_keys="ErrorRecord.llm_call_id",
    )

    __table_args__ = (
        Index("ix_llm_calls_model_started", "model_name", "started_at"),
        Index("ix_llm_calls_run_ordinal", "workflow_run_id", "ordinal"),
    )


class StateSnapshot(Base):
    __tablename__ = "state_snapshots"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    workflow_run_id: Mapped[uuid.UUID] = mapped_column(
        UUIDType,
        ForeignKey(
            "workflow_runs.id",
            ondelete="CASCADE",
            name="fk_state_snapshots_workflow_run_id",
        ),
        nullable=False,
    )
    ordinal: Mapped[int] = mapped_column(Integer, nullable=False, default=0)

    step: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    source: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    values: Mapped[dict] = mapped_column(JSONType, nullable=False, default=dict)
    next_nodes: Mapped[list] = mapped_column(JSONType, nullable=False, default=list)
    checkpoint_id: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    checkpoint_at: Mapped[Optional[datetime]] = mapped_column(
        UTCDateTime, nullable=True
    )
    retrieved_at: Mapped[datetime] = mapped_column(UTCDateTime, nullable=False)

    workflow_run: Mapped[WorkflowRun] = relationship(back_populates="state_snapshots")

    __table_args__ = (
        Index("ix_state_snapshots_workflow_step", "workflow_run_id", "step"),
    )


class ErrorRecord(Base):
    __tablename__ = "error_records"

    id: Mapped[uuid.UUID] = mapped_column(UUIDType, primary_key=True)
    workflow_run_id: Mapped[uuid.UUID] = mapped_column(
        UUIDType,
        ForeignKey(
            "workflow_runs.id",
            ondelete="CASCADE",
            name="fk_error_records_workflow_run_id",
        ),
        nullable=False,
    )
    node_execution_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUIDType,
        ForeignKey(
            "node_executions.id",
            ondelete="CASCADE",
            name="fk_error_records_node_execution_id",
        ),
        nullable=True,
    )
    tool_call_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUIDType,
        ForeignKey(
            "tool_calls.id",
            ondelete="CASCADE",
            name="fk_error_records_tool_call_id",
        ),
        nullable=True,
    )
    llm_call_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUIDType,
        ForeignKey(
            "llm_calls.id",
            ondelete="CASCADE",
            name="fk_error_records_llm_call_id",
        ),
        nullable=True,
    )
    ordinal: Mapped[int] = mapped_column(Integer, nullable=False, default=0)

    # The Pydantic ErrorRecord.run_id — the run_id of the *component* that
    # raised, not the workflow. No FK: could point at any child table.
    run_id: Mapped[uuid.UUID] = mapped_column(UUIDType, nullable=False)
    parent_run_id: Mapped[Optional[uuid.UUID]] = mapped_column(UUIDType, nullable=True)

    error_type: Mapped[str] = mapped_column(String(255), nullable=False)
    error_message: Mapped[str] = mapped_column(Text, nullable=False)
    traceback: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    event_type: Mapped[str] = mapped_column(String(64), nullable=False)
    category: Mapped[str] = mapped_column(String(32), nullable=False, default="unknown")

    component_name: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    component_kind: Mapped[str] = mapped_column(String(32), nullable=False)

    started_at: Mapped[Optional[datetime]] = mapped_column(UTCDateTime, nullable=True)
    occurred_at: Mapped[datetime] = mapped_column(UTCDateTime, nullable=False)

    input: Mapped[Optional[Any]] = mapped_column(JSONType, nullable=True)
    metadata_json: Mapped[dict] = mapped_column(
        "metadata", JSONType, nullable=False, default=dict
    )
    tags: Mapped[list] = mapped_column(JSONType, nullable=False, default=list)
    state_snapshot: Mapped[Optional[Any]] = mapped_column(JSONType, nullable=True)
    retry_attempt: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    extra: Mapped[dict] = mapped_column(JSONType, nullable=False, default=dict)

    created_at: Mapped[datetime] = mapped_column(
        UTCDateTime, nullable=False, default=_utc_now
    )

    workflow_run: Mapped[WorkflowRun] = relationship(
        back_populates="error_records",
        foreign_keys=[workflow_run_id],
    )
    node_execution: Mapped[Optional[NodeExecution]] = relationship(
        back_populates="error_records",
        foreign_keys=[node_execution_id],
    )
    tool_call: Mapped[Optional[ToolCall]] = relationship(
        back_populates="error_records",
        foreign_keys=[tool_call_id],
    )
    llm_call: Mapped[Optional[LlmCall]] = relationship(
        back_populates="error_records",
        foreign_keys=[llm_call_id],
    )

    __table_args__ = (
        Index(
            "ix_error_records_workflow_occurred",
            "workflow_run_id",
            "occurred_at",
        ),
        Index("ix_error_records_component", "component_kind", "component_name"),
    )


class RawEvent(Base):
    """One raw callback event payload, untruncated.

    Stored separately from the derived records so the raw stream stays the
    source of truth (AGENTS.md section 4).
    """

    __tablename__ = "raw_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    workflow_run_id: Mapped[uuid.UUID] = mapped_column(
        UUIDType,
        ForeignKey(
            "workflow_runs.id",
            ondelete="CASCADE",
            name="fk_raw_events_workflow_run_id",
        ),
        nullable=False,
    )
    ordinal: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    event_type: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    payload: Mapped[dict] = mapped_column(JSONType, nullable=False, default=dict)

    workflow_run: Mapped[WorkflowRun] = relationship(back_populates="raw_events")

    __table_args__ = (
        Index("ix_raw_events_run_ordinal", "workflow_run_id", "ordinal"),
    )
