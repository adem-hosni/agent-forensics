"""SqlAlchemyStore: save/load/list WorkflowTrace objects."""

from __future__ import annotations

import sqlite3
import uuid
from contextlib import contextmanager
from typing import Iterable, Iterator, Optional, Union

from sqlalchemy import create_engine, event, func, inspect, select, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, selectinload, sessionmaker
from sqlalchemy.pool import StaticPool

from ..events import (
    ErrorRecord as ErrorRecordModel,
    InterruptRecord as InterruptRecordModel,
    LLMCall as LLMCallModel,
    NodeExecution as NodeExecutionModel,
    StateSnapshot as StateSnapshotModel,
    ToolCall as ToolCallModel,
    WorkflowTrace,
)
from ..utils import as_json_native, jsonable_encoder
from .ids import compute_graph_id
from .models import (
    Base,
    ErrorRecord,
    LlmCall,
    NodeExecution,
    RawEvent,
    SchemaMeta,
    StateSnapshot,
    ToolCall,
    WorkflowRun,
)

SCHEMA_VERSION = "4"

_MIGRATIONS = {
    "workflow_runs": {
        "state_capture_status": "VARCHAR(32)",
        "state_capture_error": "TEXT",
        "thread_id": "VARCHAR(255)",
        "incomplete": "BOOLEAN NOT NULL DEFAULT 0",
        "gap_reason": "TEXT",
        "redacted": "BOOLEAN NOT NULL DEFAULT 0",
        "truncated": "BOOLEAN NOT NULL DEFAULT 0",
        "interrupts": "JSON",
        "resumed_from_checkpoint": "VARCHAR(255)",
    },
    "node_executions": {
        "seq": "INTEGER",
        "redacted": "BOOLEAN NOT NULL DEFAULT 0",
        "truncated": "BOOLEAN NOT NULL DEFAULT 0",
    },
    "tool_calls": {
        "raw_tool_output": "JSON",
        "parsed_output": "JSON",
        "seq": "INTEGER",
        "attempts_reason": "TEXT",
        "redacted": "BOOLEAN NOT NULL DEFAULT 0",
        "truncated": "BOOLEAN NOT NULL DEFAULT 0",
        "http_status": "INTEGER",
    },
    "llm_calls": {
        "bound_tools": "JSON",
        "bound_tools_source": "VARCHAR(32)",
        "seq": "INTEGER",
        "stop": "JSON",
        "seed": "INTEGER",
        "tool_choice": "JSON",
        "response_format": "JSON",
        "redacted": "BOOLEAN NOT NULL DEFAULT 0",
        "truncated": "BOOLEAN NOT NULL DEFAULT 0",
        "context_window_tokens": "INTEGER",
        "prompt_tokens": "INTEGER",
        "trimmed": "BOOLEAN NOT NULL DEFAULT 0",
        "trimmed_detail": "TEXT",
        "streamed_text": "TEXT",
        "stream_chunk_count": "INTEGER NOT NULL DEFAULT 0",
        "streamed_equals_response": "BOOLEAN",
        "parsed_output": "JSON",
    },
}

# Enable SQLite FK enforcement (off by default in SQLite).
@event.listens_for(Engine, "connect")
def _sqlite_enable_fk(dbapi_conn, _rec):  # pragma: no cover
    if isinstance(dbapi_conn, sqlite3.Connection):
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA foreign_keys=ON")
        cur.close()


def _to_db_id(value: Union[uuid.UUID, str]) -> uuid.UUID:
    return value if isinstance(value, uuid.UUID) else uuid.UUID(str(value))


def _make_engine(url: str) -> Engine:
    if url in ("sqlite://", "sqlite:///:memory:"):
        return create_engine(
            url,
            future=True,
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
    if url.startswith("sqlite:///") and not url.startswith("sqlite:////"):
        # Relative path — pass through; SQLAlchemy resolves against CWD.
        return create_engine(url, future=True)
    return create_engine(url, future=True)


class SqlAlchemyStore:
    """Persist and retrieve recorded runs.

    Typical usage::

        store = SqlAlchemyStore("sqlite:///forensics.db")
        store.save_trace(trace)
        loaded = store.load(trace.run_id)
        store.list_runs(graph_id=..., only_successful=True, limit=50)

    The public interface the detectors rely on:
      - ``load(run_id)`` -> WorkflowTrace
      - ``list_runs(...)`` -> list[WorkflowTrace]
    """

    def __init__(
        self,
        url_or_engine: Union[str, Engine],
        *,
        create_tables: bool = True,
    ):
        if isinstance(url_or_engine, Engine):
            self.engine = url_or_engine
        else:
            self.engine = _make_engine(str(url_or_engine))
        self._session_factory = sessionmaker(
            self.engine, expire_on_commit=False, future=True
        )
        if create_tables:
            self._bootstrap()

    # ------------------------------------------------------------------ setup

    def _bootstrap(self) -> None:
        Base.metadata.create_all(self.engine)
        with self._session_factory() as session:
            existing = session.scalar(
                select(SchemaMeta).order_by(SchemaMeta.id).limit(1)
            )
            if existing is None:
                session.add(SchemaMeta(version=SCHEMA_VERSION))
                session.commit()
                return
            version = existing.version
        if version != SCHEMA_VERSION:
            self._migrate(version)

    def _migrate(self, from_version: str) -> None:
        """Additive migration for existing databases (no framework).

        Schema 2 adds raw events, parsed/raw tool output, bound tools and the
        state-capture flags. Schema 3 adds thread_id, the per-run sequence,
        redaction/truncation flags, extra LLM params, gap/incomplete flags and
        the (workflow_run_id, ordinal) child indexes. All new columns are
        nullable or have a default, so old rows load with explicit defaults.
        """
        inspector = inspect(self.engine)
        present = set(inspector.get_table_names())
        with self.engine.begin() as conn:
            for table, columns in _MIGRATIONS.items():
                if table not in present:
                    continue
                existing = {c["name"] for c in inspector.get_columns(table)}
                for name, ddl in columns.items():
                    if name not in existing:
                        conn.execute(
                            text(f"ALTER TABLE {table} ADD COLUMN {name} {ddl}")
                        )
        # Base.metadata.create_all (already run) does not add indexes to tables
        # that already exist, so create any missing ones explicitly. Tables that
        # never existed are skipped.
        for table in Base.metadata.sorted_tables:
            if table.name not in present:
                continue
            existing_idx = {ix["name"] for ix in inspector.get_indexes(table.name)}
            for index in table.indexes:
                if index.name not in existing_idx:
                    try:
                        index.create(bind=self.engine)
                    except Exception:  # pragma: no cover - index race/no-op
                        pass
        with self._session_factory() as session:
            meta = session.scalar(select(SchemaMeta).order_by(SchemaMeta.id).limit(1))
            if meta is not None:
                meta.version = SCHEMA_VERSION
                session.commit()

    @contextmanager
    def session(self) -> Iterator[Session]:
        session = self._session_factory()
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    # ------------------------------------------------------------------ write

    def save_trace(self, trace: WorkflowTrace, *, replace: bool = False) -> None:
        with self.session() as session:
            existing = session.get(WorkflowRun, trace.run_id)
            if existing is not None:
                if not replace:
                    raise ValueError(
                        f"WorkflowRun {trace.run_id} already exists; "
                        "pass replace=True to overwrite."
                    )
                session.delete(existing)
                session.flush()

            session.add(self._to_orm_run(trace))
            # session.commit() runs in the context manager

    def save_many(
        self, traces: Iterable[WorkflowTrace], *, replace: bool = False
    ) -> None:
        for t in traces:
            self.save_trace(t, replace=replace)

    def delete(self, run_id: Union[uuid.UUID, str]) -> bool:
        rid = _to_db_id(run_id)
        with self.session() as session:
            row = session.get(WorkflowRun, rid)
            if row is None:
                return False
            session.delete(row)
            return True

    # ------------------------------------------------------------------ read

    def load(self, run_id: Union[uuid.UUID, str]) -> WorkflowTrace:
        rid = _to_db_id(run_id)
        with self._session_factory() as session:
            # Eager-load every child collection in one round of IN queries
            # instead of per-relationship lazy loads (N+1 on large runs).
            row = session.get(
                WorkflowRun,
                rid,
                options=[
                    selectinload(WorkflowRun.node_executions),
                    selectinload(WorkflowRun.tool_calls),
                    selectinload(WorkflowRun.llm_calls),
                    selectinload(WorkflowRun.state_snapshots),
                    selectinload(WorkflowRun.error_records),
                    selectinload(WorkflowRun.raw_events),
                ],
            )
            if row is None:
                raise KeyError(f"WorkflowRun {run_id} not found")
            return self._to_pydantic_trace(row, session)

    def list_runs(
        self,
        *,
        graph_id: Optional[str] = None,
        only_successful: bool = False,
        limit: Optional[int] = None,
        before: Optional[object] = None,  # datetime
    ) -> list[WorkflowTrace]:
        with self._session_factory() as session:
            stmt = select(WorkflowRun).order_by(WorkflowRun.started_at.asc())
            if graph_id is not None:
                stmt = stmt.where(WorkflowRun.graph_id == graph_id)
            if only_successful:
                stmt = stmt.where(
                    WorkflowRun.completed.is_(True),
                    WorkflowRun.failed.is_(False),
                    WorkflowRun.had_error.is_(False),
                )
            if before is not None:
                stmt = stmt.where(WorkflowRun.started_at < before)
            if limit is not None:
                stmt = stmt.limit(limit)
            rows = session.scalars(stmt).all()
            return [self._to_pydantic_trace(r, session) for r in rows]

    def list_successful_baselines(
        self, failing_run_id: Union[uuid.UUID, str], *, k: int = 5
    ) -> list[WorkflowTrace]:
        """The K most recent successful runs of the same graph, before the failing run."""
        rid = _to_db_id(failing_run_id)
        with self._session_factory() as session:
            failing = session.get(WorkflowRun, rid)
            if failing is None:
                return []
            if failing.graph_id is None:
                return []
            stmt = (
                select(WorkflowRun)
                .where(
                    WorkflowRun.graph_id == failing.graph_id,
                    WorkflowRun.id != failing.id,
                    WorkflowRun.started_at < failing.started_at,
                    WorkflowRun.completed.is_(True),
                    WorkflowRun.failed.is_(False),
                    WorkflowRun.had_error.is_(False),
                )
                .order_by(WorkflowRun.started_at.desc())
                .limit(k)
            )
            rows = session.scalars(stmt).all()
            return [self._to_pydantic_trace(r, session) for r in rows]

    # ------------------------------------------------------------------ stats

    def stats(self) -> dict:
        with self._session_factory() as session:
            total = session.scalar(select(func.count()).select_from(WorkflowRun))
            successful = session.scalar(
                select(func.count())
                .select_from(WorkflowRun)
                .where(
                    WorkflowRun.completed.is_(True),
                    WorkflowRun.failed.is_(False),
                    WorkflowRun.had_error.is_(False),
                )
            )
            graphs = session.scalar(
                select(func.count(func.distinct(WorkflowRun.graph_id)))
            )
            return {
                "runs_total": int(total or 0),
                "runs_successful": int(successful or 0),
                "graphs": int(graphs or 0),
            }

    # ------------------------------------------------------------------ converters

    def _to_orm_run(self, trace: WorkflowTrace) -> WorkflowRun:
        run_row = WorkflowRun(
            id=trace.run_id,
            graph_id=compute_graph_id(trace.graph_topology),
            thread_id=trace.thread_id,
            input=as_json_native(trace.input),
            final_state=as_json_native(trace.final_state),
            final_output=as_json_native(trace.final_output),
            output=as_json_native(trace.output),
            graph_topology=as_json_native(trace.graph_topology or {}),
            interrupts=as_json_native(trace.interrupts or []),
            resumed_from_checkpoint=trace.resumed_from_checkpoint,
            started_at=trace.start_time,
            finished_at=trace.end_time,
            completed=trace.completed,
            failed=trace.failed,
            had_error=trace.had_error,
            incomplete=trace.incomplete,
            gap_reason=trace.gap_reason,
            redacted=trace.redacted,
            truncated=trace.truncated,
            state_capture_status=trace.state_capture_status,
            state_capture_error=trace.state_capture_error,
        )

        for i, n in enumerate(trace.nodes):
            run_row.node_executions.append(
                NodeExecution(
                    id=n.run_id,
                    workflow_run_id=trace.run_id,
                    parent_run_id=n.parent_run_id,
                    ordinal=i,
                    seq=n.seq,
                    node_name=n.name,
                    started_at=n.start_time,
                    finished_at=n.end_time,
                    input=as_json_native(n.input),
                    output=as_json_native(n.output),
                    state_before=as_json_native(n.state_before),
                    state_after=as_json_native(n.state_after),
                    state_updates=as_json_native(n.state_updates or {}),
                    metadata_json=as_json_native(n.metadata or {}),
                    tags=as_json_native(n.tags or []),
                    redacted=n.redacted,
                    truncated=n.truncated,
                )
            )

        for i, t in enumerate(trace.tool_calls):
            run_row.tool_calls.append(
                ToolCall(
                    id=t.run_id,
                    workflow_run_id=trace.run_id,
                    parent_run_id=t.parent_run_id,
                    ordinal=i,
                    seq=t.seq,
                    tool_name=t.tool_name,
                    tool_call_id=t.tool_call_id,
                    status=t.status,
                    attempt=t.attempt,
                    attempts_reason=t.attempts_reason,
                    started_at=t.start_time,
                    finished_at=t.end_time,
                    duration_ms=t.duration_ms,
                    input=as_json_native(t.input),
                    output=as_json_native(t.output),
                    raw_output=as_json_native(t.raw_output),
                    raw_tool_output=as_json_native(t.raw_tool_output),
                    parsed_output=as_json_native(t.parsed_output),
                    model_visible_output=as_json_native(t.model_visible_output),
                    output_type=t.output_type,
                    tool_metadata=as_json_native(t.tool_metadata or {}),
                    redacted=t.redacted,
                    truncated=t.truncated,
                    http_status=t.http_status,
                )
            )

        for i, c in enumerate(trace.llm_calls):
            run_row.llm_calls.append(
                LlmCall(
                    id=c.run_id,
                    workflow_run_id=trace.run_id,
                    parent_run_id=c.parent_run_id,
                    ordinal=i,
                    seq=c.seq,
                    model_name=c.model_name,
                    provider=c.provider,
                    llm_config=as_json_native(c.llm_config or {}),
                    temperature=c.temperature,
                    max_tokens=c.max_tokens,
                    stop=as_json_native(c.stop),
                    seed=c.seed,
                    tool_choice=as_json_native(c.tool_choice),
                    response_format=as_json_native(c.response_format),
                    started_at=c.start_time,
                    finished_at=c.end_time,
                    prompts=as_json_native(c.prompts),
                    responses=as_json_native(c.responses),
                    bound_tools=as_json_native(c.bound_tools or []),
                    bound_tools_source=c.bound_tools_source,
                    token_usage=as_json_native(c.token_usage or {}),
                    generation_info=as_json_native(c.generation_info or {}),
                    redacted=c.redacted,
                    truncated=c.truncated,
                    context_window_tokens=c.context_window_tokens,
                    prompt_tokens=c.prompt_tokens,
                    trimmed=c.trimmed,
                    trimmed_detail=c.trimmed_detail,
                    streamed_text=c.streamed_text,
                    stream_chunk_count=c.stream_chunk_count,
                    streamed_equals_response=c.streamed_equals_response,
                    parsed_output=as_json_native(c.parsed_output),
                )
            )

        for i, s in enumerate(trace.state_history):
            run_row.state_snapshots.append(
                StateSnapshot(
                    workflow_run_id=trace.run_id,
                    ordinal=i,
                    step=s.step,
                    source=s.source,
                    values=as_json_native(s.values or {}),
                    next_nodes=as_json_native(s.next_nodes or []),
                    checkpoint_id=s.checkpoint_id,
                    checkpoint_at=s.timestamp,
                    retrieved_at=s.retrieved_at,
                )
            )

        for i, raw_event in enumerate(trace.raw_events):
            run_row.raw_events.append(
                RawEvent(
                    workflow_run_id=trace.run_id,
                    ordinal=i,
                    event_type=(raw_event or {}).get("event"),
                    payload=as_json_native(raw_event or {}),
                )
            )

        # Collect all unique ErrorRecords from trace + every component.
        errors_by_id: dict[uuid.UUID, ErrorRecordModel] = {}
        for err in trace.errors:
            errors_by_id.setdefault(err.error_id, err)
        for n in trace.nodes:
            for err in n.errors:
                errors_by_id.setdefault(err.error_id, err)
        for t in trace.tool_calls:
            for err in t.errors:
                errors_by_id.setdefault(err.error_id, err)
        for c in trace.llm_calls:
            for err in c.errors:
                errors_by_id.setdefault(err.error_id, err)

        node_ids = {n.run_id for n in trace.nodes}
        tool_ids = {t.run_id for t in trace.tool_calls}
        llm_ids = {c.run_id for c in trace.llm_calls}

        for i, (err_id, err) in enumerate(sorted(errors_by_id.items())):
            node_fk = (
                err.run_id
                if err.component_kind == "node" and err.run_id in node_ids
                else None
            )
            tool_fk = (
                err.run_id
                if err.component_kind == "tool" and err.run_id in tool_ids
                else None
            )
            llm_fk = (
                err.run_id
                if err.component_kind == "llm" and err.run_id in llm_ids
                else None
            )
            run_row.error_records.append(
                ErrorRecord(
                    id=err.error_id,
                    workflow_run_id=trace.run_id,
                    node_execution_id=node_fk,
                    tool_call_id=tool_fk,
                    llm_call_id=llm_fk,
                    ordinal=i,
                    run_id=err.run_id,
                    parent_run_id=err.parent_run_id,
                    error_type=err.error_type,
                    error_message=err.error_message,
                    traceback=err.traceback,
                    event_type=err.event_type,
                    category=err.category,
                    component_name=err.component_name,
                    component_kind=err.component_kind,
                    started_at=err.start_time,
                    occurred_at=err.error_time,
                    input=as_json_native(err.input),
                    metadata_json=as_json_native(err.metadata or {}),
                    tags=as_json_native(err.tags or []),
                    state_snapshot=as_json_native(err.state_snapshot),
                    retry_attempt=err.retry_attempt,
                    extra=as_json_native(err.extra or {}),
                )
            )

        return run_row

    def _to_pydantic_trace(
        self, row: WorkflowRun, session: Session
    ) -> WorkflowTrace:
        nodes = [self._to_pydantic_node(n) for n in row.node_executions]
        tools = [self._to_pydantic_tool(t) for t in row.tool_calls]
        llms = [self._to_pydantic_llm(c) for c in row.llm_calls]
        snaps = [self._to_pydantic_snapshot(s) for s in row.state_snapshots]

        errors: list[ErrorRecordModel] = []
        nodes_by_id = {n.run_id: n for n in nodes}
        tools_by_id = {t.run_id: t for t in tools}
        llms_by_id = {c.run_id: c for c in llms}
        for e in row.error_records:
            pyd = self._to_pydantic_error(e)
            errors.append(pyd)
            if e.node_execution_id and e.node_execution_id in nodes_by_id:
                nodes_by_id[e.node_execution_id].errors.append(pyd)
            if e.tool_call_id and e.tool_call_id in tools_by_id:
                tools_by_id[e.tool_call_id].errors.append(pyd)
            if e.llm_call_id and e.llm_call_id in llms_by_id:
                llms_by_id[e.llm_call_id].errors.append(pyd)

        return WorkflowTrace(
            run_id=row.id,
            thread_id=row.thread_id,
            start_time=row.started_at,
            end_time=row.finished_at,
            input=row.input,
            final_state=row.final_state,
            final_output=row.final_output,
            output=row.output,
            nodes=nodes,
            tool_calls=tools,
            llm_calls=llms,
            state_history=snaps,
            interrupts=[InterruptRecordModel.model_validate(i) for i in (row.interrupts or [])],
            resumed_from_checkpoint=row.resumed_from_checkpoint,
            graph_topology=row.graph_topology or {},
            errors=errors,
            raw_events=[dict(e.payload or {}) for e in row.raw_events],
            state_capture_status=row.state_capture_status or "unknown",
            state_capture_error=row.state_capture_error,
            had_error=row.had_error,
            completed=row.completed,
            failed=row.failed,
            incomplete=bool(row.incomplete),
            gap_reason=row.gap_reason,
            redacted=bool(row.redacted),
            truncated=bool(row.truncated),
        )

    def _to_pydantic_node(self, row: NodeExecution) -> NodeExecutionModel:
        return NodeExecutionModel(
            name=row.node_name,
            run_id=row.id,
            parent_run_id=row.parent_run_id,
            seq=row.seq,
            start_time=row.started_at,
            end_time=row.finished_at,
            input=row.input,
            output=row.output,
            state_before=row.state_before,
            state_after=row.state_after,
            state_updates=row.state_updates or {},
            metadata=row.metadata_json or {},
            tags=row.tags or [],
            errors=[],
            redacted=bool(row.redacted),
            truncated=bool(row.truncated),
        )

    def _to_pydantic_tool(self, row: ToolCall) -> ToolCallModel:
        return ToolCallModel(
            tool_name=row.tool_name,
            tool_call_id=row.tool_call_id,
            run_id=row.id,
            parent_run_id=row.parent_run_id,
            seq=row.seq,
            start_time=row.started_at,
            end_time=row.finished_at,
            duration_ms=row.duration_ms,
            status=row.status,
            attempt=row.attempt,
            attempts_reason=row.attempts_reason,
            input=row.input,
            output=row.output,
            raw_output=row.raw_output,
            raw_tool_output=row.raw_tool_output,
            parsed_output=row.parsed_output,
            model_visible_output=row.model_visible_output,
            output_type=row.output_type,
            tool_metadata=row.tool_metadata or {},
            errors=[],
            redacted=bool(row.redacted),
            truncated=bool(row.truncated),
            http_status=row.http_status,
        )

    def _to_pydantic_llm(self, row: LlmCall) -> LLMCallModel:
        return LLMCallModel(
            model_name=row.model_name,
            provider=row.provider,
            seq=row.seq,
            llm_config=row.llm_config or {},
            temperature=row.temperature,
            max_tokens=row.max_tokens,
            stop=row.stop,
            seed=row.seed,
            tool_choice=row.tool_choice,
            response_format=row.response_format,
            run_id=row.id,
            parent_run_id=row.parent_run_id,
            start_time=row.started_at,
            end_time=row.finished_at,
            prompts=row.prompts,
            responses=row.responses,
            bound_tools=row.bound_tools or [],
            bound_tools_source=row.bound_tools_source or "unrecorded",
            token_usage=row.token_usage or {},
            generation_info=row.generation_info or {},
            errors=[],
            redacted=bool(row.redacted),
            truncated=bool(row.truncated),
            context_window_tokens=row.context_window_tokens,
            prompt_tokens=row.prompt_tokens,
            trimmed=bool(row.trimmed),
            trimmed_detail=row.trimmed_detail,
            streamed_text=row.streamed_text,
            stream_chunk_count=row.stream_chunk_count or 0,
            streamed_equals_response=row.streamed_equals_response,
            parsed_output=row.parsed_output,
        )

    def _to_pydantic_snapshot(self, row: StateSnapshot) -> StateSnapshotModel:
        return StateSnapshotModel(
            step=row.step,
            source=row.source,
            values=row.values or {},
            next_nodes=row.next_nodes or [],
            checkpoint_id=row.checkpoint_id,
            timestamp=row.checkpoint_at,
            retrieved_at=row.retrieved_at,
        )

    def _to_pydantic_error(self, row: ErrorRecord) -> ErrorRecordModel:
        return ErrorRecordModel(
            error_id=row.id,
            error_type=row.error_type,
            error_message=row.error_message,
            traceback=row.traceback,
            event_type=row.event_type,
            category=row.category,
            run_id=row.run_id,
            parent_run_id=row.parent_run_id,
            component_name=row.component_name,
            component_kind=row.component_kind,
            start_time=row.started_at,
            error_time=row.occurred_at,
            input=row.input,
            metadata=row.metadata_json or {},
            tags=row.tags or [],
            state_snapshot=row.state_snapshot,
            retry_attempt=row.retry_attempt,
            extra=row.extra or {},
        )