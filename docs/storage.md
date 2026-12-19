# Storage (legacy pipeline)

Runs recorded by the LangGraph recorder are persisted in a relational schema via
SQLAlchemy 2.0 (`pip install "agent-forensics[store]"`). The canonical path does
not touch this store.

```python
from agent_forensics.storage import SqlAlchemyStore

store = SqlAlchemyStore("sqlite:///forensics.db")   # or postgresql://...
store.save_trace(trace)
loaded     = store.load(trace.run_id)
baselines  = store.list_successful_baselines(trace.run_id, k=5)
```

| Table | Purpose |
| --- | --- |
| `workflow_runs` | One row per `WorkflowTrace` |
| `node_executions` | Node runs |
| `tool_calls` | Tool runs |
| `llm_calls` | LLM runs |
| `state_snapshots` | Checkpoint history |
| `error_records` | All errors (attached via nullable component FKs) |
| `raw_events` | Raw callback payloads |
| `schema_meta` | Schema version |

Every table has UTC `created_at`; every child table has an `ON DELETE CASCADE`
`workflow_run_id` FK and an `ordinal` for lossless reconstruction. `graph_id` is a
derived topology hash, indexed for baseline lookup. Timezones are always UTC
(tz-aware on SQLite too) and UUIDs are native on Postgres, `VARCHAR(36)` elsewhere.

## Store API (`agent_forensics/storage/store.py`)

| Method | Behaviour |
| --- | --- |
| `save_trace(trace, *, replace=False)` | Insert one `WorkflowTrace` (or replace by run id) |
| `save_many(traces, *, replace=False)` | Insert several |
| `load(run_id) -> WorkflowTrace` | Eager-loads every child collection (`selectinload`) and reconstructs the trace |
| `delete(run_id)` | Deletes a run (cascades to children) |
| `list_runs(*, graph_id=None, only_successful=False, limit=None, before=None)` | List runs |
| `list_successful_baselines(failing_run_id, *, k=5)` | The K most recent successful runs of the same `graph_id` before the failing run |
| `stats()` | Row counts |

## Schema details (`agent_forensics/storage/models.py`, `types.py`, `ids.py`)

- SQLAlchemy 2.0 declarative tables; the reserved `metadata` attribute is
  exposed as `metadata_json` in Python and `metadata` in SQL.
- `UTCDateTime` (always tz-aware UTC on read/write), `UUIDType` (native UUID on
  Postgres, `VARCHAR(36)` elsewhere), `JSONType` (SQLAlchemy JSON; plain
  `json.dumps`, so values must already be JSON-serializable).
- `storage/ids.py: compute_graph_id(topology)` returns the first 16 hex chars
  of SHA-256 over canonical JSON of the graph topology.
- `SCHEMA_VERSION = "4"`. No migration framework (no Alembic): `_bootstrap` runs
  additive `ALTER TABLE` statements from earlier versions for the newer
  raw-event, tool, bound-tool and state-flag columns. New columns are nullable,
  so rows written by older versions load with explicit defaults.
- `raw_events` stores every raw callback payload untruncated, in callback order.

## Capture options that bound what is stored

`LangGraphCapture(..., redact=True)` scrubs secret-looking values (API keys,
tokens, `Authorization: Bearer ...`) from the normalized records at capture time
(the raw event stream under `raw_events` is preserved); `max_payload_chars=N`
caps oversized payloads with a `truncated` flag; `raise_on_error=True` (default)
re-raises the graph's exception after recording it, `raise_on_error=False`
returns the partial trace.

Performance numbers for capture/save/load/report at 100/300/500 steps and the
O(N²) storage growth of chat runs are in
[architecture.md](architecture.md#performance-and-scaling-measured).
