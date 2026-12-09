# agent_forensics — Codebase Understanding

Written 2026-12-09 after a full read of the repository. This is a fresh map of
the code as it exists on disk, not a summary of `PROJECT_STATE.md` (which only
covers the original capture layer and is stale relative to the current tree).

## 1. What this project is

`agent_forensics` is an external, zero-touch forensic recorder for LangGraph
agents, plus an offline root-cause analysis pipeline built on top of the
recorded traces.

Two halves:

1. **Capture** — wrap a compiled LangGraph graph without editing it; record
   every node, tool call, LLM call, state snapshot, and error into one
   `WorkflowTrace`.
2. **Analysis** — persist traces in SQLAlchemy, run five deterministic
   detectors against a failing run and successful baselines, rank hypotheses
   in a report, and freeze failures into replayable regression cases.

The explicit philosophy: **prove what happened, not whether it was correct.**
Findings are evidence (`CONFIRMED`) or hypotheses (`SUSPECTED`), never a causal
claim. Factual correctness would need a separate evaluation layer.

## 2. Layout (actual)

```
agent_forensics/
├── __init__.py            # LangGraphCapture, trace models, exporters
├── __main__.py            # python -m agent_forensics -> cli.main
├── capture.py             # LangGraphCapture: astream_events v2 + enrichment
├── processor.py           # EventProcessor: raw events -> structured objects
├── events.py              # Pydantic models (trace + all child records)
├── exporters.py           # BaseExporter, JSONExporter, ConsoleExporter
├── utils.py               # jsonable_encoder (never raises, UTC ISO-8601 Z)
├── tools.py               # forensic_tool decorator -> true raw outputs
├── workflow.py            # demo LangGraph (feedback loop), not library code
├── cli.py                 # python -m agent_forensics <command>
├── storage/               # SQLAlchemy 2.0 persistence
│   ├── models.py          # ORM tables
│   ├── store.py           # SqlAlchemyStore save/load/list/baselines
│   ├── types.py           # UTCDateTime, UUIDType, JSONType
│   └── ids.py             # compute_graph_id (topology hash)
├── analysis/              # five pure detectors + shared Finding model
│   ├── findings.py        # Finding, Evidence, FindingBundle, FindingStatus
│   ├── extract.py         # safe accessors over LLMCall fields
│   ├── llm_response.py    # malformed/empty/blocked/degenerate responses
│   ├── config_diff.py     # failing run vs successful baselines config
│   ├── tool_drift.py      # tool output shape/type/range drift
│   ├── tool_profiles.py   # learn/persist per-tool output profiles
│   ├── prompt_diff.py     # assembled-prompt segment diff vs baseline
│   ├── context_checks.py  # context-quality checks on the failing run alone
│   ├── segments.py        # role-based prompt segmentation
│   ├── finish_reasons.py  # provider finish_reason normalization
│   ├── config.py          # AnomalyConfig
│   ├── config_diff_config.py, tool_drift_config.py, context_config.py
│   └── *_cli.py, diff_cli.py  # standalone detector CLIs
├── report/                # ranking engine
│   ├── model.py           # Report, Hypothesis, CoverageMatrix, RankTuple
│   ├── engine.py          # build_report: invoke, link, rank
│   ├── builders.py        # anchor, linking rules, rank tuple, coverage
│   ├── render.py          # Markdown + JSON rendering
│   ├── config.py          # ReportConfig
│   ├── cli.py             # run_report_command
│   └── report_schema.json
├── cases/                 # regression-case export & replay
│   ├── exporter.py        # export_case -> case directory
│   ├── harness.py         # runtime: synthesize trace + assertions
│   ├── assertions.py      # finding -> assertion mapping + user flags
│   ├── adapter.py         # RecordedToolStub, canonical_args_hash
│   ├── scrubbing.py       # stable placeholders [REDACTED_<8hex>]
│   ├── validation.py, config.py, cli.py
│   └── __init__.py        # CaseExportConfig, export_case, validate_case, load_case
├── faultlab/              # synthetic fault injection benchmark
│   ├── faults.py          # fault catalog (24 faults, 2 variants each)
│   ├── injectors.py       # RunContext + InjectedModel hooks
│   ├── fake_model.py      # ScriptedChatModel
│   ├── reference_agent.py # deterministic ReAct reference graph
│   ├── runner.py          # baselines + faulty + clean runs -> results
│   ├── metrics.py         # detection rate, FP, Wilson CI, gate
│   ├── storage.py         # ResultStore (JSON results)
│   ├── report.py, cli.py
└── analysis/…              # see above
```

`examples/` contains:
- `simple_workflow.py`, `with_an_llm.py` — capture basics.
- `test_with_mock_llm/` — `FakeMessagesListChatModel` scripting.
- `real_world_demo.py` — end-to-end story: 20 healthy baselines, one silent
  empty-response regression, report, exported case, pass/fail adapters.

## 3. Data flow

```
compiled LangGraph
      │ astream_events(version="v2")
      ▼
EventProcessor ──► WorkflowTrace (Pydantic)
      │                 ├─ nodes[] NodeExecution
      │                 ├─ tool_calls[] ToolCall
      │                 ├─ llm_calls[] LLMCall
      │                 ├─ state_history[] StateSnapshot
      │                 └─ errors[] ErrorRecord
      ▼
capture enrichment:
  - checkpoint history sliced at pre-run checkpoint
  - node state_before/after from step snapshots
  - state_updates derived ONLY from node.output
  - tool_call_id/attempt/model_visible_output backfilled from final_state
  - graph_topology via graph.get_graph().to_json()
      ▼
JSON trace  ──►  SqlAlchemyStore  ──►  SQLite/Postgres
      ▼
detectors (pure functions) ──► FindingBundle(findings, ruled_out)
      ▼
build_report ──► link findings ──► hypotheses ──► rank ──► Report
      ▼
markdown/json report, exit code, regression case export
```

## 4. Core models (`events.py`)

- `WorkflowTrace`: `run_id`, start/end, `input`, `final_state`, `final_output`
  (alias `output`), `nodes`, `tool_calls`, `llm_calls`, `state_history`,
  `graph_topology`, `errors`, `had_error`, `completed`, `failed`.
- `NodeExecution`: name, run_id, parent_run_id, times, input/output,
  state_before/after, `state_updates`, metadata, tags, errors.
- `ToolCall`: tool_name, tool_call_id, run_id, parent, times, `duration_ms`,
  `status` (success|failed|empty|unknown), `attempt`, input, output,
  `raw_output`, `model_visible_output`, `output_type`, `tool_metadata`, errors.
- `LLMCall`: model_name, provider, `llm_config` (never `model_config`),
  temperature, max_tokens, times, prompts, responses, `token_usage`,
  `generation_info`, errors.
- `StateSnapshot`: step, source, values, next_nodes, checkpoint_id, timestamp,
  retrieved_at.
- `ErrorRecord`: error_type/message/traceback, event_type, category, component
  kind/name, run/parent ids, start/error time, input, metadata, tags, state
  snapshot, `retry_attempt`, extra.

Design rules encoded in code and docs:
- Capture never mutates the workflow; errors in processing never abort the graph.
- Times are UTC (`datetime.now(timezone.utc)`), serialized ISO-8601 `Z`.
- Evidence is attributed to the producer: routing nodes (non-mutating output)
  get `state_updates={}` and `state_before=state_after=input`.

## 5. Capture details (`capture.py`, `processor.py`)

- `LangGraphCapture(graph, checkpointer_config=…, raise_on_error=False)`.
- `ainvoke()` (and `invoke()` via anyio) builds a trace, streams events,
  records a stream exception against the innermost open tool/LLM/node, closes
  the stream, then enriches.
- `completed = root node exists && root ended && no root errors`;
  `failed = not completed`.
- Checkpoint history is fetched and sliced at `pre_run_ckpt` so runs do not
  inherit previous runs on the same thread.
- `_attach_node_states` only trusts `node.output` as the mutation delta; it
  never diffs checkpoints. This is the key fix for routing nodes inheriting a
  previous node's updates.
- `_enrich_tool_records` backfills `tool_call_id` (unambiguous name+args match),
  assigns 1-indexed `attempt` per call id, and copies the model-visible
  `ToolMessage` (including error status) from `final_state.messages`.
- `processor.py` wraps every handler in try/except and logs; normalizes batch
  prompt shape `{"messages": [[…]]}`; extracts token usage from ChatResult,
  raw AIMessage `usage_metadata`, or dict; falls back for model name.
- Known limits: subgraph nodes report merged state; parallel fanout parent ids
  may point at a sibling; nodes returning `None` are treated as non-mutating;
  JSON-looking tool strings are ambiguous.

## 6. Storage (`storage/`)

SQLAlchemy 2.0 ORM, SQLite by default, Postgres compatible.

Tables: `workflow_runs`, `node_executions`, `tool_calls`, `llm_calls`,
`state_snapshots`, `error_records`, `schema_meta` (version "1").

- PK `id` equals the Pydantic run_id/error_id; snapshots auto-increment.
- Every child has `workflow_run_id` FK with `ON DELETE CASCADE`, plus `ordinal`.
- `graph_id` = SHA-256 of `graph_topology` (16 hex), indexed for baseline lookup.
- `UTCDateTime` always stores and returns tz-aware UTC; `UUIDType` native on
  Postgres, `VARCHAR(36)` elsewhere.
- `metadata` field is `metadata_json` in Python, `metadata` in SQL.
- `SqlAlchemyStore`: `save_trace(replace=)`, `save_many`, `load`, `delete`,
  `list_runs(graph_id, only_successful, limit)`,
  `list_successful_baselines(run_id, k)` (same graph_id, completed, not failed,
  not had_error, ordered by start time), `stats`.
- No Alembic yet; migrations are a future concern.

## 7. Detectors (`analysis/`)

Shared result model: `Finding(rule_id, title, status, step_ids, field_paths,
evidence, contradicting_evidence, how_to_verify, detail)`; statuses
CONFIRMED / SUSPECTED / UNRESOLVED / RULED_OUT. `FindingBundle(findings,
ruled_out)`.

1. **`llm_response`** — inspects the model's own output: empty response,
   truncation (`finish_reason=length`, partial/invalid JSON), blocked/content
   filter, reasoning-budget exhaustion, finish-reason mismatch, unknown tool
   call, degenerate/repeated output, missing generations. Uses
   `finish_reasons.normalize()` and emits UNRESOLVED for unknown providers.
2. **`config_diff`** — failing run vs successful baselines: system prompt hash,
   model alias, served model id (`model_silent_update`), params
   (temperature/top_p/top_k/max_tokens/seed/reasoning_effort/response_format/stop),
   tool schemas, graph nodes/edges. Compares only tools actually called;
   bound-tool list and retrieval are UNRESOLVED data gaps.
3. **`tool_drift`** — learns per-tool output profiles from baselines; rules:
   shape_change, missing_field, new_field, type_change, null_change,
   enum_violation, possible_rename, range_or_unit_shift, format_change,
   emptiness_or_truncation, error_in_success, parse_loss. Volatile paths are
   ignored, strings redacted, multi-shape baselines tolerated. CONFIRMED
   findings escalate to SUSPECTED if the offending value appears downstream in
   a prompt, later tool args, or state.
4. **`prompt_diff`** — segments assembled prompts by role (system/user/
   assistant/tool_result), reclassifies retrieval-looking tool results,
   hashes normalized segments, and diffs added/removed/changed/reordered
   segments vs one baseline, with token/char shares.
5. **`context_checks`** — failing run alone: missing system prompt, truncation
   markers, orphan tool result / tool call without result, state message not in
   prompt, token budget/share, superseded/contradictory values, duplicate
   segments, ungrounded tool arguments. Several rules are deliberately
   UNRESOLVED because the recorder does not capture the data (message ids,
   timestamps, retrieval metadata, chunk metadata).

`DETECTORS` registry in `analysis/__init__.py` maps names to callables.

## 8. Report engine (`report/`)

`build_report(run_id, store, config, anchor, baseline, note)`:

1. Load failing trace; default baselines = up to `default_baseline_k` (5)
   successful runs of the same graph.
2. Resolve anchor: explicit LLM call id, else last LLM call ending before the
   earliest error, else the last LLM call.
3. Run all five detectors independently; a detector crash becomes `not_run`
   and is logged, never fatal.
4. Build a coverage matrix (found / clean / data_gap / not_run).
5. Link findings into hypotheses by shared step id, field path, tool name,
   prompt segment id, or truncation+invalid-JSON on the same step.
6. Rank hypotheses by
   `(has_confirmed_in_anchor, min_steps_to_anchor, consumed_downstream,
   contradicting_count, novelty, severity_class, category, rule_id, step_id)`
   — lower is earlier; stable sort; every hypothesis prints its rank tuple.
7. Status: CONFIRMED fact in data; SUSPECTED when a confirmed finding bears on
   the anchor/downstream; UNRESOLVED for data gaps or judgment cases; RULED_OUT
   for clean checks.
8. Elimination hypothesis `no_input_fault_detected` only when coverage ≥ 80%
   and no confirmed/suspected finding.
9. `content_hash` = SHA-256 over the report with `generated_at` and
   `content_hash` blanked, so identical inputs ⇒ identical hash/Markdown.

CLI: `python -m agent_forensics report <run_id> --store … [--format md|json]
[--step] [--baseline] [--note] [--out] [--fail-on none|confirmed|suspected]`.
Exit 1 per `--fail-on`, exit 2 on analysis error.

## 9. Regression cases (`cases/`)

- Modes: `decision` freezes one LLM call (messages, tools, params, original
  response; adapter `call_model(messages, tools, params) -> dict`); `full-run`
  freezes initial input, tool outputs, final output (adapter
  `run_graph(initial_input, config, tool_stub) -> WorkflowTrace`).
- Case directory: `case.json`, `source_report.json`, `tool_outputs.jsonl`,
  `profiles/<tool>.json`, generated `test_<case_id>.py`.
- `case_id = sha256(mode|source_run_id|step_id|canonical frozen inputs)[:16]`;
  excludes timestamps, so re-export is byte-identical.
- `RecordedToolStub` matches `(tool_name, args_hash)` first, then tool name in
  call order, raises on mismatch; never calls live tools.
- Scrubbing on by default; stable `[REDACTED_<8hex>]` placeholders let
  exact-match assertions survive; mapping file must be written outside the
  case directory.
- Recorder gap: `bound_tools_complete=false` because capture does not persist
  the bound tool list per LLM call (only invoked tools).

## 10. Faultlab (`faultlab/`)

A self-benchmark: deterministic fault injection into a reference ReAct agent,
then measure whether the analysis pipeline detects the injected fault.

- 24 faults, each with 2 variants, grouped into families: `llm_response` (6),
  `tool_output_drift` (6), `config_change` (5), `context_problem` (4),
  `no_input_fault` (1), `benign` (2); `combination` is declared but empty.
- Each fault declares expected detector/rule/category/status/anchor/benign.
- `RunContext` hooks mutate model responses, prompts, tool outputs, or graph
  building; `ScriptedChatModel` supplies deterministic responses.
- Runner creates baseline runs, faulty runs, and clean controls; computes
  per-fault detection rate, top-1/top-3 category accuracy, false positives,
  Wilson 95% intervals, and a pass/fail gate.
- CLI: `python -m agent_forensics.faultlab.cli list|run|report`, e.g.
  `run --family llm_response --seed 1,2,3 --gate`.
- Results saved as JSON under `faultlab/results/` (default).

## 11. CLI surface

`python -m agent_forensics` commands:
`ingest`, `list`, `show`, `delete`, `analyze`, `report`, `prompt-diff`,
`profiles`, `diff`, `case`.

Detector-specific CLIs also exist (`analysis/cli.py`, `diff_cli.py`,
`prompt_diff_cli.py`, `tool_drift_cli.py`, `faultlab/cli.py`, `cases/cli.py`).

Typical lifecycle:
```
python -m agent_forensics ingest trace.json --store sqlite:///forensics.db
python -m agent_forensics list --store sqlite:///forensics.db --only-successful
python -m agent_forensics analyze --store … --run <id> --detectors tool_drift,config_diff --auto-baselines 5
python -m agent_forensics report <id> --store … --format md --out report.md
python -m agent_forensics case export <id> --store … --report report.json --out cases/
```

## 12. Verified state (2026-12-09)

Created `.venv` with `uv` (Python 3.13) and installed:
`langgraph`, `langchain-core`, `sqlalchemy`, `pydantic`, `pytest`, `pytest-asyncio`.

Test run: **107 passed, 1 failed, 1 collection error** (115 tests total).

- `tests/test_faultfab.py` fails collection:
  `ModuleNotFoundError: No module named 'faultlab'`. It imports `faultlab.*`
  while the package is `agent_forensics.faultlab`. Running pytest from inside
  `agent_forensics/` or adding that directory to `PYTHONPATH` would satisfy it,
  but that breaks normal repo-root execution. This is a real packaging/test
  inconsistency.
- `tests/test_state_attribution.py::test_routing_raises_exception` fails:
  the `agent` node's `state_updates` is `{}` instead of an append, in a graph
  whose router raises. Likely LangGraph-version behavior change in emitted
  node output/events; needs investigation before claiming green.

Other gaps:
- `pyproject.toml` declares **no dependencies** and no pytest config, despite
  runtime imports of langgraph/langchain-core/sqlalchemy/pydantic and
  `pytest.mark.asyncio` tests. `requires-python = ">=3.13"`.
- `PROJECT_STATE.md` documents only the original five capture modules; it does
  not mention storage, analysis, report, cases, faultlab, or the CLI. Treat it
  as capture-layer history, not current architecture.
- Capture limitation: bound tool list per LLM call is not recorded, so
  "chosen tool ∈ bound list" assertions are UNRESOLVED by design.

## 13. Design invariants worth preserving

- The graph is never modified; capture is external.
- Never hardcode node/tool/agent names; everything comes from the target trace.
- A processor error must never abort the graph.
- State updates are attributed to the node that returned them, never inferred
  from adjacent checkpoint deltas.
- Use UTC-aware timestamps only; ISO-8601 `Z` on the wire.
- Pydantic: use `llm_config`, never `model_config`.
- Findings are evidence, not verdicts: `CONFIRMED` is not a causal claim.
- Deterministic analysis: sorted findings, stable ranking, hash-stable reports
  and case ids.
- Privacy: truncate excerpts and redact secrets in profiles/excerpts.
- Non-deprecated LangGraph/LangChain APIs only (`create_agent`, StateGraph +
  ToolNode + tools_condition; not `create_react_agent`).

## 14. Suggested starting points for future work

- Fix the `faultlab` import/test layout (either move tests under a package
  path, add a shim, or update imports to `agent_forensics.faultlab`).
- Investigate the state-attribution failure against the installed LangGraph
  version; pin supported versions in `pyproject.toml`.
- Add real dependencies and pytest config (asyncio mode, test paths).
- Refresh `PROJECT_STATE.md` or fold it into this document.
- Extend faultlab's declared-but-empty faults (combination, enum, date format,
  schema edits, etc.).
- Optional roadmap from PROJECT_STATE: LangSmith exporter, trace CLI, docs
  site, retry correlation, `forensic_tool` adoption.
