# Architecture — agent_forensics

Detailed companion to section 10 of `AGENTS.md`. Everything below was read from
the code on disk (2026-12-09; launch-prep updates marked "launch-prep").
Paths are relative to the repository root.

## Two analysis paths

The package ships two independent analysis paths. They share nothing but the
`pydantic` dependency: `agent_forensics/canonical/` does not import
`agent_forensics.analysis`, `agent_forensics.report`, `agent_forensics.storage`
or the LangGraph recorder. Neither path calls an LLM or the network.

| | Canonical path (the front door) | Legacy stored-run pipeline |
| --- | --- | --- |
| CLI | `agent-forensics` console script, `python -m agent_forensics.canonical` | `python -m agent_forensics` (`agent_forensics/cli.py`) |
| Commands | `analyze`, `import otel\|openinference`, `validate`, `redact` | `ingest`, `list`, `show`, `delete`, `analyze`, `report`, `prompt-diff`, `profiles`, `diff`, `case` |
| Input | canonical trace `trace_schema_version: "1"` (`canonical/schema.py`), a raw recorder `run.json` exported on the fly, or OTel GenAI / OpenInference spans (`canonical/importers/`) | `WorkflowTrace` recorded by `LangGraphCapture`, stored in SQLAlchemy |
| Detectors | 7 in `canonical/detectors.py: DETECTORS` — `empty_response`, `truncation`, `invalid_tool_args`, `loop`, `tool_output_drift`, `empty_tool_output`, `premature_termination` (+ `detect_recursion_limit` emitted as `loop`) | 9 in `analysis/__init__.py: DETECTORS` — `llm_response`, `config_diff`, `tool_drift`, `prompt_diff`, `context_checks`, `tool_selection`, `behavioral`, `claims`, `missing_steps` |
| Finding | `canonical/findings.py: Finding` — `failure_type`, lowercase status, `severity`, `caused_by`, deterministic id `failure_type:<10 hex>` | `analysis/findings.py: Finding` — `rule_id`, uppercase status (+ `RULED_OUT`), evidence resolved by `analysis/refs.py` |
| Status | one function: `canonical/findings.py: derive_status` | per-rule in each detector, then `report/engine.py: _hypothesis_status` |
| Ranking | `canonical/findings.py: link_causal_chains` + `rank_findings`; top-level `root_causes` are chain roots | `report/builders.py` + `report/engine.py` with an explicit `RankTuple`, coverage matrix and elimination hypothesis |
| Report | `canonical/report.py` — text / markdown / JSON, `report_schema_version: "canonical-1"` | `report/render.py` — markdown / JSON, schema `2.0.0`, `content_hash` |
| Baselines | `--baseline DIR` of canonical traces, used by `tool_output_drift` | successful runs in the store (`list_successful_baselines`) |
| Optional deps | none beyond `pydantic` + `jsonschema` | `langgraph`, `langchain-core`, `sqlalchemy` (`[langgraph]`, `[store]` extras) |
| Docs | [README](../README.md), [detectors.md](detectors.md), [report-format.md](report-format.md) | [legacy-pipeline.md](legacy-pipeline.md), [storage.md](storage.md), [regression-cases.md](regression-cases.md) |

What overlaps and must not be confused:

- **"seven detectors"** is the canonical count; the legacy registry holds nine.
- `tool_drift` (legacy, profile-based, 12 rules) and `tool_output_drift`
  (canonical, schema diff against the first successful output or a baseline
  trace) are different detectors with similar names.
- `llm_response` (legacy rules R01–R20) overlaps canonical `empty_response` and
  `truncation`; the canonical rules are narrower and step-scoped.
- `analyze` exists in both CLIs with different arguments: `python -m
  agent_forensics analyze --store DB --run ID` (legacy, JSON on stdout) vs
  `agent-forensics analyze trace.json --format text|md|json` (canonical).
- The legacy status vocabulary includes `RULED_OUT`; the canonical status
  vocabulary is exactly `confirmed` / `suspected` / `unresolved`.

Which to use: canonical for traces you can describe in v1 (LangGraph recorder
export, OTel, OpenInference) and for anything that must run without LangGraph or
SQLAlchemy; legacy when you need store-backed baselines, the legacy detectors
listed above, replayable regression cases, or the faultlab benchmark.

The rest of this document describes the **legacy stored-run pipeline** (capture,
storage, `analysis/`, `report/`, `cases/`, `faultlab/`) and the shared capture
layer. The canonical modules are described in [detectors.md](detectors.md) and in
the module docstrings of `agent_forensics/canonical/`.

## Layering

```
LangGraph graph
   │  astream_events(version="v2")
   ▼
capture + processor  (agent_forensics/capture.py, processor.py)
   ▼  WorkflowTrace (Pydantic)
storage              (agent_forensics/storage/)
   ▼
detectors            (agent_forensics/analysis/)
   ▼  FindingBundle
ranking + report     (agent_forensics/report/)
   ▼  Report (markdown / JSON)
regression cases     (agent_forensics/cases/)
fault benchmark      (agent_forensics/faultlab/)
```

Framework coupling is supposed to stop at capture. In practice
`capture.py` imports `langgraph.graph.state.CompiledStateGraph` and
`langgraph.types.Command`; `faultlab/` imports LangChain/LangGraph directly.
`analysis/`, `report/`, and `storage/` operate on the internal `events.py`
models only (verified by imports).

## Capture layer

### `agent_forensics/capture.py`

`LangGraphCapture(graph, checkpointer_config=None, raise_on_error=False)`.

- `ainvoke(input, config=None, **kwargs) -> WorkflowTrace`:
  1. Creates `WorkflowTrace` with a fresh UUID and encodes the input.
  2. Records the latest checkpoint id before the run.
  3. Streams `graph.astream_events(..., version="v2")` into `EventProcessor`.
  4. On a stream exception, attaches an `ErrorRecord` to the innermost open
     tool / LLM / node (`_record_stream_exception`).
  5. When a checkpointer is configured, slices `aget_state_history` at the
     pre-run checkpoint, stores `StateSnapshot`s, final state, and node
     `state_before` / `state_after`.
  6. Stores `graph_topology` via `graph.get_graph().to_json()`.
  7. Enriches tool records, picks `final_output`, sets `completed` / `failed`.
- `invoke(...)` runs the async path through `anyio.run`.
- `to_dict()` / `export_json(path)` serialize with `jsonable_encoder`.

Enrichment (`_enrich_tool_records`):
- backfills `tool_call_id` from `final_state.messages` when a `(name, args)`
  pair maps to exactly one call id;
- assigns 1-indexed `attempt` numbers per tool call id;
- copies the model-visible `ToolMessage` (including an error status) from
  final state when the callback did not supply it.

Raw data and tool values:
- every raw callback payload is appended to `trace.raw_events` (encoded,
  untruncated) before derivation, and persisted in the `raw_events` table;
- `ToolCall.raw_tool_output` keeps the exact string returned before parsing,
  `parsed_output` keeps the JSON parse, `raw_output` mirrors the parse;
- the tool list bound to the model is recorded on every LLM call. It is
  supplied explicitly (`LangGraphCapture(bound_tools=...)`) or discovered from
  the graph's ToolNode (`bound_tools_source="graph_tool_node"`); the callback
  API does not expose `bind_tools` arguments.

State capture:
- `state_capture_status` is `ok`, `no_checkpointer`, or `failed`;
  `state_capture_error` carries the exception text. State is never silently
  absent without a flag.

State attribution (`_attach_node_states`):
- `state_updates` comes only from `node.output` (a dict or a `Command.update`),
  never from checkpoint diffs;
- non-mutating / routing nodes get `state_updates={}` and
  `state_before = state_after = node.input`.

### `agent_forensics/processor.py`

`EventProcessor(trace)` maps raw v2 events to models:
`_on_chain_start/end/error`, `_on_tool_start/end/error`,
`_on_llm_start/end/error`, plus `set_state_history`.

Behavior:
- every handler is wrapped by `process_event`; failures are logged and do not
  abort the graph;
- missing `data` / `serialized` are normalized to `{}`;
- prompts are normalized from LangGraph batch shape `{"messages": [[...]]}`;
- token usage is read from `ChatResult`, `AIMessage.usage_metadata`, or a dict;
- model name falls back from `serialized["name"]` to `serialized["id"][-1]`
  and to `response_metadata["model_name"]`;
- every raw event is appended to `trace.raw_events` before processing;
- tool outputs are classified into `output_type`, exact `raw_tool_output`,
  `parsed_output` and `raw_output`; JSON-looking strings are parsed.

## Storage

### `agent_forensics/storage/models.py`

SQLAlchemy 2.0 declarative tables:

| Table | Row meaning | Key |
| --- | --- | --- |
| `workflow_runs` | one `WorkflowTrace` | `id` = trace.run_id |
| `node_executions` | one node run | `id` = node.run_id |
| `tool_calls` | one tool run | `id` = tool.run_id |
| `llm_calls` | one LLM run | `id` = llm.run_id |
| `state_snapshots` | checkpoint history | auto-increment |
| `error_records` | all errors | `id` = error_id |
| `raw_events` | raw callback payloads | auto-increment |
| `schema_meta` | schema version | auto-increment |

Child rows carry `workflow_run_id` FK (`ON DELETE CASCADE`) and `ordinal`.
The reserved `metadata` attribute is exposed as `metadata_json` in Python and
`metadata` in SQL.

### `agent_forensics/storage/store.py`

`SqlAlchemyStore(url)`:

- `save_trace(trace, *, replace=False)`, `save_many(...)`, `delete(run_id)`
- `load(run_id) -> WorkflowTrace`
- `list_runs(graph_id=None, only_successful=False, limit=None)`
- `list_successful_baselines(run_id, k)` — same `graph_id`, completed, not
  failed, not `had_error`, ordered by start time
- `stats()`

`SCHEMA_VERSION = "4"` (see `storage/store.py`). No Alembic; `_bootstrap` runs additive
`ALTER TABLE` migrations from earlier versions for the newer raw-event, tool,
bound-tool and state-flag columns. New columns are nullable, so older rows load
with explicit defaults.

### `agent_forensics/storage/types.py`

`UTCDateTime` (always tz-aware UTC on read/write), `UUIDType` (native UUID on
Postgres, `VARCHAR(36)` elsewhere), `JSONType` (SQLAlchemy JSON; plain
`json.dumps`, so values must already be JSON-serializable).

`storage/ids.py:compute_graph_id(topology)` returns the first 16 hex chars of
SHA-256 over canonical JSON of the graph topology.

## Detectors

All return `FindingBundle(findings, ruled_out)` defined in
`agent_forensics/analysis/findings.py`. Every finding carries `rule_id`,
`status`, `step_ids`, `field_paths`, `evidence`, `contradicting_evidence`,
`how_to_verify`, and `detail`.

### `analysis/llm_response.py`

`detect_llm_response_anomalies(trace, store=None, config=None)`.

Rules observed in the file: `empty_response`, `truncated_by_length`,
`blocked_response`, `finish_reason_mismatch`, `reasoning_budget_exhausted`,
`invalid_or_partial_json`, `unknown_tool_call`, `degenerate_output`,
`empty_or_missing_generations`. Unknown provider finish reasons become
UNRESOLVED; a CONFIRMED rule is upgraded to SUSPECTED when its value is
consumed downstream.

### `analysis/config_diff.py`

`diff_config_fingerprints(failing_run, baseline_runs=None, store=None,
config=None)`.

Compares the failing run with successful baselines on: system prompt hash,
requested model alias, served model id (`model_silent_update` when the alias
stays the same), model parameters, called tool schemas, graph nodes, and graph
edges. Unchanged components are summarized as `config_diff.ruled_out`.

### `analysis/tool_drift.py` + `tool_profiles.py`

`learn_tool_profiles(source, graph=None, config=None)` builds per-tool
profiles from successful runs; `save_profiles` / `load_profiles` persist them.

`detect_tool_output_drift(failing_run, profiles, store=None, config=None,
baseline_runs=None)` implements: `shape_change`, `missing_field`, `new_field`,
`type_change`, `null_change`, `enum_violation`, `possible_rename`,
`range_or_unit_shift`, `format_change`, `emptiness_or_truncation`,
`error_in_success`, `parse_loss`. Data-insufficiency rules emit
`no_profile` / `insufficient_baseline`.

### `analysis/prompt_diff.py`

`diff_assembled_prompts(failing_run, baseline_run=None, store=None,
config=None, node=None)`.

Segments both prompts (`analysis/segments.py`), aligns LLM calls, and emits
`segment_added`, `segment_removed`, `segment_changed`,
`segments_reordered`, `segment_counts`, `call_count_mismatch`,
`no_paired_calls`, `low_provenance`, and `ruled_out`. `segment_counts` is
quantitative context only: it is emitted solely when a structural diff was
detected, so an identical pair yields no CONFIRMED finding.

### `analysis/context_checks.py`

`detect_context_issues(run, store=None, config=None, step=None)`.

Rules in the file include: `missing_system_prompt`, `truncation_marker`,
`orphan_tool_result`, `tool_call_without_result`,
`state_message_not_in_prompt`, `duplicate_segment`, `token_budget`,
`token_budget_total`, `supersession_marker`, `ungrounded_argument`, plus
explicitly UNRESOLVED `message_id_gaps`, `stale_timestamp`,
`retrieval_staleness`, `partial_chunk` because the data is not recorded.

`analysis/extract.py` provides defensive accessors over `LLMCall`.
`analysis/finish_reasons.py` normalizes provider-specific values to
`stop | length | tool_calls | content_filter`.

### `analysis/tool_selection.py`

`detect_wrong_tool_selection(trace, baselines=None, store=None, config=None)` —
failure class 2 (wrong tool selection). Reads the model's `tool_calls` from each
LLM response and the per-call `bound_tools` (name + `args_schema`) from the
recorder. Rules:

- `tool_args_violate_schema` (CONFIRMED): the arguments for a tool with a
  recorded schema break it — missing required key, wrong declared type, or an
  unknown key when `additionalProperties: false` (or `flag_unknown_keys`).
- `tool_mismatch_vs_baseline` (SUSPECTED): at the same call position, the
  successful baseline(s) agree on a different tool than the failing run. The
  baseline choice is attached as contradicting evidence pointing at the
  baseline run; disagreement across baselines suppresses the finding.

A cheap schema/one-baseline check only — no LLM call. `analysis/tool_selection_config.py`
holds `ToolSelectionConfig`.

### `analysis/behavioral.py`

`detect_final_answer_issues(trace, store=None, config=None)` — bounded failure
classes 1 and 5. It does not judge correctness (that needs an oracle), only what
the recorded data demonstrates:

- `final_answer_unusable` (CONFIRMED): a run that reported success produced no
  terminal (tool-call-free) assistant message, or a placeholder one. Read from
  the last tool-free LLM response; skipped for failed runs.
- `final_answer_contradicts_tool_status` (SUSPECTED): a tool in the same run
  returned a decision-like field (`status`/`state`/`result`/`outcome`/...) with
  a value from a closed vocabulary (`issued`, `fulfilled`, `active`, ...), and
  the final answer asserts an explicit opposite without restating the value.
  The answer and the tool record are both cited as evidence.

A fluent but wrong answer is left `UNRESOLVED` by design. `analysis/behavioral_config.py`
holds `BehavioralConfig`.

## Ranking and report

### `agent_forensics/report/engine.py`

`build_report(run_id, store, config=None, anchor=None, baseline=None,
note=None) -> Report`.

1. Load the failing trace and up to `ReportConfig.default_baseline_k` (5)
   successful baselines unless explicit ids/traces are supplied.
2. Resolve the anchor (`report/builders.py:resolve_anchor`): explicit LLM id,
   else the last LLM call ending before the earliest error, else the last call.
3. Invoke every detector independently; a crash becomes `not_run`.
4. Build a coverage matrix (`report/builders.py:build_coverage`):
   `coverage_percent` is the share of detectors that reached a decision
   (a clean verdict or a hard finding); `clean_percent` is the share that
   came back clean, and only that share counts toward elimination.
5. Link findings into hypotheses (`link_findings`) using shared step id,
   field path, tool name, prompt segment id, or
   truncation + invalid JSON on the same step. Within a group the lead
   finding (title, category, evidence order) is chosen by detector severity,
   then status, then rule id — see `order_group`.
6. Rank by the tuple in `RankTuple`: `has_confirmed_in_anchor`,
   `min_steps_to_anchor`, `consumed_downstream`, `contradicting_count`,
   `novelty`, `severity_class`, then `(category, rule_id, step_id)`.
7. Emit `no_input_fault_detected` only when `clean_percent` ≥
   `ReportConfig.coverage_threshold` (0.8) and no hard finding exists.
8. `content_hash` hashes the report with `generated_at` and `content_hash`
   blanked, so identical inputs produce identical hashes.

Output via `report/render.py`: `render_markdown`, `render_json`,
`validate_json`; CLI in `report/cli.py`.

## Regression cases

- `cases/exporter.py:export_case(...)` freezes a `decision` step or a
  `full-run` into a case directory with `case.json`, `source_report.json`,
  `tool_outputs.jsonl`, `profiles/`, and a generated pytest.
- `case_id` = first 16 hex of SHA-256 over
  `mode | source_run_id | step_id | canonical frozen inputs`; no timestamps.
- `cases/adapter.py:RecordedToolStub` replays recorded outputs by
  `(tool_name, args_hash)` then by tool name in call order; never calls a live
  tool.
- `cases/scrubbing.py` replaces secrets with stable
  `[REDACTED_<8-hex>]` placeholders.
- `cases/harness.py` runs `run_decision_case` / `run_full_run_case` and
  evaluates assertions.
- `cases/validation.py:validate_case(dir)` checks the directory contract.

Recorded gap: the bound tool list per LLM call is captured only when the graph
uses a ToolNode or `LangGraphCapture(bound_tools=...)` was supplied; when it
is incomplete `case.json.bound_tools_complete` is `false` and "chosen tool ∈
bound list" assertions degrade to UNRESOLVED.

## Faultlab

- `faultlab/faults.py` declares 28 faults × 2 variants across
  `llm_response` (6), `tool_output_drift` (6), `config_change` (5),
  `context_problem` (4), `wrong_tool_selection` (2), `behavioral_failure` (2),
  `no_input_fault` (1), `benign` (2); `combination` is declared but empty.
- `faultlab/injectors.py:RunContext` + `InjectedModel` apply response/prompt
  hooks; `fake_model.py:ScriptedChatModel` is deterministic.
- `faultlab/runner.py:run_plan` creates baselines, faulty runs, and clean
  controls, then analyzes each run.
- `faultlab/metrics.py` computes per-fault detection, top-1/top-3 category
  accuracy, false positives, Wilson intervals, and a gate.
- `faultlab/storage.py:ResultStore` writes JSON results;
  `faultlab/report.py` renders markdown/JSON.

## Entry points and verified commands

Python: 3.13 (`.python-version`). A local `.venv` exists; commands below were
run with `.venv/Scripts/python.exe`. (launch-prep: re-verified on the
`launch-prep` branch after the launch edits.)

```
# main CLI (verified: exit 0)
python -m agent_forensics --help

# fault catalog (verified: exit 0)
python -m agent_forensics.faultlab.cli list

# tests (verified: 814 passed)
python -m pytest -q

# standalone detector CLIs (verified to start)
python -m agent_forensics.analysis.tool_drift_cli --help
python -m agent_forensics.analysis.prompt_diff_cli --help

# demo (verified: exits 0; bad adapter fails as intended)
PYTHONPATH=. python examples/real_world_demo.py
```

Lint: `ruff` is configured in `pyproject.toml` (`python -m ruff check .`, rules
`E9` and `F`, `F401` ignored) and listed in the `dev` extra.

## Known gaps and open questions

Canonical-path gaps (the front door) are tracked as issue drafts in
[good-first-issues.md](good-first-issues.md); open list below.

(launch-prep: items 1-5 of the original list were re-checked on the
`launch-prep` branch. `tests/test_faultfab.py` collects and passes,
`test_routing_raises_exception` passes, dependencies are declared in
`pyproject.toml`, `schema_meta.version` is now `"4"` with an additive
`_bootstrap` migration, and the bound tool list is recorded per LLM call. The
items below are what is still true.)

1. No migration framework; `_bootstrap` performs additive `ALTER TABLE`
   upgrades from v1 (see `storage/store.py`).
2. The bound tool list is discovered from the graph's ToolNode or supplied with
   `LangGraphCapture(bound_tools=...)`; the callback API itself does not expose
   `bind_tools` arguments, so a graph that binds tools outside a ToolNode needs
   the explicit argument. Legacy regression-case assertions degrade to
   UNRESOLVED when the recorded list is incomplete.
3. Several detector rules are intentionally UNRESOLVED because the recorder
   does not persist the required data (message ids, fact timestamps, retrieval
   metadata, chunk metadata).
4. `faultlab` has declared-but-unimplemented faults (`combination.*`,
   additional benign controls) listed as TODO comments in `faults.py`.
5. The legacy `context_checks.state_message_not_in_prompt` and
   `config_diff.tools.removed.*` false positives documented in
   `GAP_REPORT.md` §3 are still present (not changed by launch-prep).

## Performance and scaling (measured)

Measured on this repo's venv (Python 3.13, SQLite), synthetic graph of N
sequential LLM steps where each step appends one message to a growing
`MessagesState`. Numbers are single-run wall clock, indicative only.

| Steps | capture | save | load | report | raw_events |
| --- | --- | --- | --- | --- | --- |
| 100 | ~0.7 s (1.3x over raw astream) | <0.5 s | <0.5 s | ~0.5 s | 802 |
| 300 | ~9 s | ~2.5 s | ~2 s | ~2 s | 2.4k |
| 500 | ~27 s | ~16 s | ~15 s | ~18 s | 4k |

The cost is dominated by data volume, not algorithm: a chat run re-sends the
whole growing message list on every model call, so total captured bytes are
O(N^2) for N turns (at 200 turns the raw events alone are ~35 MB). Save/load
time tracks that volume (JSON encode/decode), not a quadratic scan:

- `jsonable_encoder`/`as_json_native` skip re-allocating already-native
  payloads (alloc, not walk, was the previous hot spot).
- `SqlAlchemyStore.load` eager-loads all child collections with `selectinload`
  (one round of IN queries) instead of per-relationship lazy loads.

For very long runs the lever is storage policy (payload caps / external blobs),
not more code micro-optimisation; `max_payload_chars` bounds a single oversized
payload, and `redacted`/`truncated` flags record any lossy capture.
