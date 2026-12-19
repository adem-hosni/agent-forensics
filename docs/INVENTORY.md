# Codebase Inventory

Read-only audit of `agent_forensics`. Every claim cites a file and, where
relevant, a function/line. "Unverified" is used when a behavior was not
exercised. Test status was checked against the `tests/` suite (227 tests pass in
this repo, but individual rule coverage varies and is stated per item).

Agent_forensics hasn't been modified for this audit.

---

## 1. Module map (top-level package / module)

One line each: purpose + main entry point.

**Top-level modules (`agent_forensics/*.py`)**

| Module | Purpose | Main entry point(s) |
| --- | --- | --- |
| `capture.py` (607) | Wraps a compiled LangGraph graph, streams `astream_events(v2)`, builds a `WorkflowTrace` | `LangGraphCapture.ainvoke`, `.astream`, `.invoke`, `.to_dict` |
| `processor.py` (754) | Turns raw callback event dicts into `NodeExecution`/`ToolCall`/`LLMCall`/`ErrorRecord` | `EventProcessor.process_event` |
| `events.py` (175) | Pydantic trace data models | `WorkflowTrace`, `NodeExecution`, `ToolCall`, `LLMCall`, `StateSnapshot`, `InterruptRecord`, `ErrorRecord` |
| *(removed)* `exporters.py` | deleted in cleanup (was unused) | — |
| `utils.py` (206) | `jsonable_encoder`, redaction, truncation, `as_json_native` | `jsonable_encoder`, `capture_value`, `redact_value`, `truncate_value` |
| *(removed)* `adapter.py` | deleted in cleanup (`Recorder` Protocol never used) | — |
| `cli.py` (353) | Top-level `python -m agent_forensics` dispatch | `main`; `_cmd_ingest/list/show/delete/analyze/report/prompt-diff/profiles/diff/case` |
| `trace_search.py` | Find a named node/tool step in a trace + suggestions | `find_step`, `render_text` |
| `__main__.py` (6) | Module entry shim | `main()` |
| *(removed)* `workflow.py` | deleted in cleanup (no importer) | — |
| `__init__.py` (26) | Package exports | `LangGraphCapture`, `Recorder`, models |

**`storage/`**

| Module | Purpose | Entry point |
| --- | --- | --- |
| `store.py` (714) | SQLAlchemy persistence; save/load/list/delete/baselines | `SqlAlchemyStore` (`save_trace`, `load`, `list_runs`, `delete`, `list_successful_baselines`) |
| `models.py` (464) | ORM tables | `WorkflowRun`, `NodeExecution`, `ToolCall`, `LlmCall`, `StateSnapshot`, `ErrorRecord`, `RawEvent`, `SchemaMeta` |
| `types.py` (66) | `UTCDateTime`, `UUIDType`, `JSONType` | used by models |
| `ids.py` (31) | `compute_graph_id` (topology hash) | `compute_graph_id` |

**`analysis/`** (detectors; all registered in `analysis/__init__.py` `DETECTORS`)

| Module | Purpose | Entry point |
| --- | --- | --- |
| `llm_response.py` (1470) | R01–R19 response anomalies | `detect_llm_response_anomalies` |
| `config_diff.py` (1263) | Failing config vs baselines | `diff_config_fingerprints` |
| `tool_drift.py` (1300) | Tool-output shape/format/emptiness drift | `detect_tool_output_drift` |
| `context_checks.py` (962) | Context-quality checks | `detect_context_issues` |
| `prompt_diff.py` (444) | Assembled-prompt segment diff vs baseline | `diff_assembled_prompts` |
| `tool_selection.py` (332) | Wrong tool selection (class 2) | `detect_wrong_tool_selection` |
| `behavioral.py` (312) | Bounded final-answer checks | `detect_final_answer_issues` |
| `claims.py` | Unsupported completion claims vs tool activity | `detect_unsupported_claims` |
| `missing_steps.py` | Missing required / baseline steps (class: missing_step) | `detect_missing_steps` |
| `extract.py`, `finish_reasons.py`, `segments.py`, `tool_profiles.py`, `findings.py`, `refs.py`, `protocol.py`, `claims_config.py`, `missing_steps_config.py`, `*_config.py` | Support | — |
| `diff_cli.py`, `tool_drift_cli.py`, `prompt_diff_cli.py` | Standalone detector CLIs | `main` |

**`report/`**

| Module | Purpose | Entry point |
| --- | --- | --- |
| `engine.py` (420) | Runs all detectors, links/ranks into hypotheses | `build_report` |
| `builders.py` (553) | Anchoring, linking, ranking, coverage, `category_of`/`detector_of` | used by engine |
| `model.py` (101) | `Report`, `Hypothesis`, `CoverageMatrix`, `Elimination` | — |
| `render.py` (223) | Markdown/JSON render + `validate_json` | `render_markdown`, `render_json` |
| `cli.py` (52) | `report` subcommand | `run_report_command` |

**`cases/`** (regression cases)

| Module | Purpose | Entry point |
| --- | --- | --- |
| `exporter.py` (308) | Freeze a run into a replayable case dir | `export_case` |
| `harness.py` (494) | Execute a case with a user adapter | `run_decision_case`, `run_full_run_case` |
| `adapter.py` (122) | `RecordedToolStub`, arg hashing (distinct from top-level `adapter.py`) | — |
| `assertions.py` (346) | Finding/user assertions | — |
| `scrubbing.py`, `config.py`, `validation.py`, `cli.py` | Support | — |

**`faultlab/`** (synthetic fault benchmark)

| Module | Purpose | Entry point |
| --- | --- | --- |
| `faults.py` (910) | 28 faults × 2 variants | `FAULTS` registry |
| `runner.py` (312) | Baselines + faulty runs end-to-end | `run_plan`, `run_scenario` |
| `injectors.py` (149) | `RunContext`, `InjectedModel` | — |
| `fake_model.py` (45) | `ScriptedChatModel` | — |
| `reference_agent.py` (223) | Deterministic ReAct reference graph | `build_reference_graph` |
| `metrics.py` (232) | Detection rate, FP, Wilson CI, gate | — |
| `report.py` (118), `storage.py` (31), `cli.py` (162) | Reporting/storage/CLI | `list/run/report` |

**Entry points (verified via `cli.py`):**
`python -m agent_forensics {ingest,list,show,delete,analyze,report,prompt-diff,profiles,diff,case}`.

---

## 2. Capture layer — data fields, where captured, where stored

Format: **field** — captured in (file/function) → stored in (ORM table.column).

| Field | Captured (file · function) | Stored (table.column) |
| --- | --- | --- |
| Full assembled prompt (all messages/roles/content) | `processor.py` · `EventProcessor._on_llm_start` (`_normalize_prompts`) | `llm_calls.prompts` |
| Model name | `processor.py` · `_extract_model_info` (generation_info) | `llm_calls.model_name` |
| Provider | `processor.py` · `_extract_model_info` | `llm_calls.provider` |
| temperature / max_tokens | `_extract_model_info` | `llm_calls.temperature` / `llm_calls.max_tokens` |
| stop / seed / tool_choice / response_format | `_extract_model_info` (if exposed by model) | `llm_calls.stop/seed/tool_choice/response_format` |
| context window tokens | `_extract_model_info` | `llm_calls.context_window_tokens` |
| Bound tool list (schemas) | `capture.py` · `_resolve_bound_tools` (ToolNode introspection) | `llm_calls.bound_tools`, `llm_calls.bound_tools_source` |
| Raw LLM response (LangChain-normalized object) | `processor.py` · `EventProcessor._on_llm_end` | `llm_calls.responses` |
| finish_reason | `_on_llm_end` (generation_info/response_metadata) | `llm_calls.generation_info` |
| Token usage (prompt/completion/total) | `_on_llm_end` | `llm_calls.token_usage`, `llm_calls.prompt_tokens` |
| Streaming chunks / assembled text / equality | `_on_llm_stream`, `_on_llm_end` | `llm_calls.streamed_text`, `stream_chunk_count`, `streamed_equals_response` |
| Structured parse of response | (field exists; populated only if recorder parses) | `llm_calls.parsed_output` |
| Tool name | `processor.py` · `EventProcessor._on_tool_start` | `tool_calls.tool_name` |
| Tool call id / parent run / seq | `_on_tool_start` | `tool_calls.tool_call_id`, `parent_run_id`, `seq` |
| Tool inputs (snapshot) | `_on_tool_start` (`_capture`) | `tool_calls.input` |
| Tool raw output (exact string) | `_on_tool_end` `_classify_tool_output` | `tool_calls.raw_tool_output` |
| Tool parsed output | `_on_tool_end` (JSON parse) | `tool_calls.parsed_output` |
| Tool model-visible output | `_on_tool_end` / `capture._enrich_tool_records` | `tool_calls.model_visible_output` |
| Tool status (success/failed/empty) | `_classify_tool_output` | `tool_calls.status` |
| Tool HTTP status | `_classify_tool_output` (from payload) | `tool_calls.http_status` |
| Tool duration | `_on_tool_end` | `tool_calls.duration_ms` |
| Tool retry attempt / reason | `capture._enrich_tool_records` | `tool_calls.attempt`, `attempts_reason` |
| State before / after (per node) | `capture.py` · `_enrich_state` / `_attach_node_states` | `node_executions.state_before/state_after` |
| State diff (inferred) | `capture.py` · `_state_updates_from_output` | `node_executions.state_updates` |
| Checkpoint history snapshots | `capture.py` · `_enrich_state` (`aget_state_history`) | `state_snapshots.*` |
| Final state / final output | `capture.py` · `_finalize`, `_pick_output` | `workflow_runs.final_state`, `final_output`, `output` |
| Graph topology | `capture.py` · `_finalize` (`get_graph().to_json`) | `workflow_runs.graph_topology` |
| Interrupts | `processor.py` · `_on_chain_stream` → `_capture_interrupts` | `workflow_runs.interrupts` |
| Resumed-from checkpoint | `capture.py` · `_enrich_state` | `workflow_runs.resumed_from_checkpoint` |
| Exceptions (type/message/traceback/where) | `processor.py` · `_build_error_record` via `_on_tool_error/_on_chain_error/_on_llm_error`; `capture._record_stream_exception` | `error_records.*` |
| Raw callback events (untruncated) | `processor.py` · `EventProcessor.process_event` | `raw_events.payload` |
| Timings (start/end per op) | `_on_*` handlers (`_now()`); `capture._finalize` | `*.start_time`, `*.end_time`, `workflow_runs.started_at/finished_at` |
| Run status flags (completed/failed/had_error/incomplete/gap_reason) | `capture.py` · `_finalize`, `_detect_gaps` | `workflow_runs.completed/failed/had_error/incomplete/gap_reason` |
| thread_id | `capture.py` · `_thread_id` | `workflow_runs.thread_id` |
| redacted / truncated flags | `processor.py` · `_capture` | `*.redacted`, `*.truncated` |

**Not captured (gaps):** provider HTTP wire bytes/headers (only LangChain's
`responses` object); per-message structured timestamps; retrieval metadata;
token count vs context-window is captured only if the model exposes it
(`context_window_tokens` may be None); messages caught-and-swallowed inside a
user node produce no event.

---

## 3. Detectors / analysis — status and evidence

All seven are registered in `analysis/__init__.py` `DETECTORS` and invoked by
`report/engine.py` `_invoke_detectors` and by `cli.py` `_cmd_analyze`.

| Component | Status | Evidence |
| --- | --- | --- |
| `analysis/llm_response.py` (`detect_llm_response_anomalies`) | **working** | 21 rules in `_RULES`/`_RUN_RULES`; tests `test_llm_response_detector.py`, `test_llm_response_rules.py`; called by engine + CLI |
| `analysis/config_diff.py` (`diff_config_fingerprints`) | **working** (with deliberate UNRESOLVED rows) | test `test_config_diff_detector.py`; engine `plan["config_diff"]` |
| `analysis/tool_drift.py` (`detect_tool_output_drift`) | **working** | test `test_tool_drift_detector.py`; engine `plan["tool_drift"]` |
| `analysis/context_checks.py` (`detect_context_issues`) | **partial** | runs (test `test_prompt_diff_and_context.py`); the stale-context rule is largely UNRESOLVED (`context_checks.stale_timestamp`/`retrieval_staleness` hardcoded UNRESOLVED, `_rule_stale_context:435`); only a `key:value` heuristic (`superseded_value`) is real |
| `analysis/prompt_diff.py` (`diff_assembled_prompts`) | **working** | test `test_prompt_diff_and_context.py`; engine `plan["prompt_diff"]` |
| `analysis/tool_selection.py` (`detect_wrong_tool_selection`) | **working** (narrow: schema + baseline mismatch) | test `test_tool_selection_detector.py` |
| `analysis/behavioral.py` (`detect_final_answer_issues`) | **partial** | 2 rules (`final_answer_unusable`, `final_answer_contradicts_tool_status`); test `test_behavioral_detector.py`; only bounded keyword contradiction, not general claim-check (see §4a) |
| `analysis/claims.py` (`detect_unsupported_claims`) | **working** | rules `claim_after_failed_tool`, `claim_without_tool_call` (+ `claim_map`); tests `test_claims_detector.py`; called by engine + faultlab |
| `analysis/missing_steps.py` (`detect_missing_steps`) | **working** | rules `required_step_missing` (CONFIRMED), `baseline_step_missing` (SUSPECTED / UNRESOLVED <3 baselines); tests `test_missing_steps_detector.py`; called by engine |
| `agent_forensics/trace_search.py` (`find_step`) | **working** | tests `test_trace_search.py`; CLI `show --find` |
| `analysis/refs.py` / `extract.py` / `segments.py` / `tool_profiles.py` / `finish_reasons.py` / `protocol.py` | **working** (support) | imported by detectors |
| `analysis/diff_cli.py`, `tool_drift_cli.py`, `prompt_diff_cli.py` | **working** (standalone CLIs) | each parsed as `python -m ...; --help` documented; `diff_cli` referenced by `cli.py diff` |
| `report/engine.py` `build_report` | **working** | tests `test_report_engine.py` |
| `cases/*` (export/replay) | **working** | tests `test_cases_exporter.py`, `test_case_full_run_drift.py`, `test_replay_fixtures.py` |
| `faultlab/*` | **working** (benchmark) | test `test_faultfab.py`; CLI runs |
| `exporters.py` (`JSONExporter`/`ConsoleExporter`) | **removed** | deleted in cleanup (was dead) |
| `adapter.py` (`Recorder`) | **dead** (as a contract) | only re-exported; never used as a type/`isinstance` |
| `workflow.py` | **removed** | deleted in cleanup (was dead) |
| `analysis/protocol.py` `run_detector` | **working** | used by `report/engine.py` |

No `stub` (NotImplementedError) bodies found except the CLI `--live` flag
marked "(Not implemented)" (`cases/cli.py:147`).

**Unverified:** ~~running faultlab surfaced a pre-existing `EvidenceResolutionError`~~
— fixed. `config_diff` evidence used `llm_config.model_name` (absent when the
record's `llm_config` omits it); it now cites `llm_calls[].model_name`, which
always exists. A regression test (`test_model_alias_evidence_resolves_without_llm_config_model`)
covers it. Residual faultlab harness errors (`tool.number_to_string`,
`tool.unit_shift` v1) are pre-existing fault-script mismatches and were not
modified.

---

## 4. Capability checklist

| Item | Verdict | Where |
| --- | --- | --- |
| a. Claim-vs-tool-result check (agent says it did X; matching successful tool call?) | **EXISTS** | `analysis/claims.py` `detect_unsupported_claims`: `claim_after_failed_tool` (a failed/empty tool + a later completion claim, CONFIRMED unless a later successful same-tool call remediates it → SUSPECTED) and `claim_without_tool_call` (claim with zero successful tool calls, CONFIRMED), plus optional `claim_map`. Deterministic, no LLM. `analysis/behavioral.py` `_rule_contradicts_status` remains a narrower keyword-based status check. |
| b. Empty/zero-result tool output detection | **EXISTS** | `analysis/tool_drift.py` `_rule_emptiness_or_truncation` (`tool_drift.emptiness_or_truncation`); CONFIRMED when empty and baselines non-empty. Note: needs baseline profiles to fire (UNRESOLVED otherwise, e.g. when `parsed_output` is None). |
| c. Swallowed tool error (error occurred, run continued) | **PARTIAL** | Closest is `analysis/llm_response.py` `_rule_ignores_tool_error` → `ignores_tool_error`: flags when the **next LLM response** contains no error-acknowledgement token. It keys off tool `status`/error payload and next-response text; it does not directly assert "error record exists AND run `completed`". No dedicated "tool errored but execution continued silently" rule. |
| d. Missing required step detection | **EXISTS** | `analysis/missing_steps.py` `detect_missing_steps`. `required_step_missing` (CONFIRMED) flags a user-declared tool/node (`required`, or a graph-id-keyed file via `load_required_steps`) with zero executions; `baseline_step_missing` (SUSPECTED, needs ≥3 baselines and a step present in *all* of them; conditional branches ignored; UNRESOLVED below 3). Category `missing_step`. |
| e. Failure-class tagging | **EXISTS** | `report/builders.py` `category_of` maps rule ids → `tool_output_drift` / `config_change` / `llm_response_anomaly` / `wrong_tool_selection` / `behavioral_failure` / `missing_step` / `context_problem` / `no_input_fault_detected`; `faults.py` sets `expected_category`. |
| f. Stale-context detection | **PARTIAL** | `analysis/context_checks.py` `_rule_stale_context`: superseded-value heuristic is real (SUSPECTED); structured-timestamp and retrieval-staleness checks are hardcoded **UNRESOLVED** because timestamps/retrieval metadata aren't recorded. |
| g. Replay/regression of saved failures | **EXISTS** | `cases/exporter.py` `export_case` + `cases/harness.py` `run_decision_case`/`run_full_run_case`; tests `test_cases_exporter.py`, `test_case_full_run_drift.py`, `test_replay_fixtures.py`. Replays a saved case through a user-supplied adapter, not the original model. |
| h. Search of the trace for a named missing step | **EXISTS** | `agent_forensics/trace_search.py` `find_step(trace, name)`: exact then case-insensitive substring match over node and tool names; returns present/absent, every match (id, status, start time, error, input/raw output truncated to 500 chars) with 2 events before/after, and top-3 edit-distance suggestions for absent steps. CLI: `python -m agent_forensics show <run_id> --find <name>`. |

---

## 5. Dead code — modules/functions/tables with no references

Verified by searching imports/uses across `agent_forensics/`, `examples/`, `tests/`.

- **`agent_forensics/workflow.py` (123 lines)** — defines a demo LangGraph
  (`ComplexState`, `StateGraph`, `START`, `END`) but **no module, test, or
  example imports it**. Dead.
- **`agent_forensics/adapter.py` (46 lines)** — `Recorder` Protocol and
  `NEUTRAL_RECORD_ROOTS`; `Recorder` is only re-exported from `__init__.py`
  (line 1) and listed in `__all__`; never used as a type, base, or in
  `isinstance`. `NEUTRAL_RECORD_ROOTS` unreferenced. Effectively dead (kept as
  documentation of the boundary).
- **`agent_forensics/exporters.py` (43 lines)** — `JSONExporter`,
  `ConsoleExporter`, `BaseExporter`; exported in `__init__.py` but **never
  instantiated**. Trace export is actually done by `LangGraphCapture.to_dict`/
  `JSONExporter`-equivalent code inline. Dead as a used path.
- **`utils.truncate_value` / `as_json_native`** — used (`as_json_native` in
  `store.py`, `truncate_value` via `capture_value`); not dead.
- **`analysis/protocol.py` `DETECTOR_KWARGS`** (line 32) and **`adapter.py`
  `NEUTRAL_RECORD_ROOTS`** (line 38) — defined once, never referenced anywhere
  (confirmed by search across `agent_forensics/`, `tests/`, `examples/`).
  `run_detector` itself is used by `report/engine.py`.
- **Tables:** all ORM tables in `storage/models.py` are written by
  `_to_orm_run` and read by `_to_pydantic_trace`; no orphan tables found.
  `error_records.retry_attempt` column exists but is only populated for tool
  retries (`capture._enrich_tool_records`), never for LLM/graph retries.
- **`analysis/diff_cli.py` (42)** — `cli.py diff` delegates to it (used);
  `tool_drift_cli` / `prompt_diff_cli` are standalone, not wired into the main
  CLI (independent entry points, not dead but not part of `python -m
  agent_forensics`).
- **`report/config.py` `anchor_lookup_timeout_s`** — defined (line 33) with the
  inline comment "reserved; unused"; never referenced (confirmed by search).

---

## 6. Cut candidates (unrelated to root-cause analysis of failed runs)

| File / area | Lines | Why it's a cut candidate |
| --- | --- | --- |
| `agent_forensics/faultlab/` (whole package: `faults.py` 910, `runner.py` 312, `injectors.py` 149, `fake_model.py` 45, `reference_agent.py` 223, `metrics.py` 232, `report.py` 118, `storage.py` 31, `cli.py` 162) | ~2182 | Synthetic benchmark harness: detection-rate/latency metrics, Wilson CI, "gate". This is a benchmark product, not core forensics. Kept for evaluation but is the largest unrelated surface. |
| `agent_forensics/faultlab/metrics.py` | 232 | Detection-rate / FP / CI / gate scoring — benchmark analytics, not forensics output. |
| `agent_forensics/workflow.py` | 123 | Demo graph, dead (see §5). |
| `agent_forensics/exporters.py` | 43 | Unused export wrappers (dead, §5). |
| `agent_forensics/adapter.py` | 46 | Boundary `Protocol` never used as a type; multi-framework placeholder. |
| `agent_forensics/analysis/protocol.py` | 55 | Detector-interface scaffolding; `run_detector` is used but the Protocol/`Detector`/`DETECTOR_KWARGS` are lightweight/partly unreferenced. |
| `examples/with_an_llm.py`, `examples/complex_support_agent.py` | (files) | Live/LLM demo scripts (API-key based); demo convenience, not regression fixtures. |

**No LLM-judge feature** exists in the codebase (verified: no judge module; the
class-1 "fluent wrong answer" gap is explicitly left UNRESOLVED). **No
dashboard / cost / latency view** ships in the package — the only latency
numbers are in `faultlab/metrics.py` and `docs/architecture.md`.

---

## 7. Top 5 risks

1. **Partial class-1 coverage presented alongside "working" detectors.**
   `behavioral` only checks answer-unusable + a fixed `_OPPOSITES` vocabulary
   (`behavioral.py:199`). A fluent-but-wrong answer passes clean. Tests exist,
   but they only cover the bounded cases; the report can read as "no fault"
   when the real fault is class 1. Risk: false confidence in clean runs.

2. **Stale-context is mostly UNRESOLVED, not detected.** `context_checks`
   emits hardcoded UNRESOLVED for `stale_timestamp` / `retrieval_staleness`
   (`context_checks.py:435+`) because timestamps/retrieval metadata aren't
   recorded. Only a `key:value` heuristic is real. A genuine stale-context
   failure can surface as "cannot be evaluated" — easy to misread as a gap in
   data rather than a missing capability.

3. **Evidence/baseline coupling and fragility.** `tool_drift` and `config_diff`
   depend on learned profiles/baselines; without them they degrade to
   UNRESOLVED (`tool_drift._rule_emptiness_or_truncation` returns UNRESOLVED when
   `parsed_output is None`). The `refs._walk_with_alias` flat/nested response
   alias was needed to avoid `EvidenceResolutionError` on bare-message traces —
   a fragile coupling between captured response shape and evidence paths.

4. **Data-volume scaling and payload re-encoding.** Chat runs store the growing
   message list each turn → O(N²) bytes (`docs/architecture.md`); save/load
   dominated by JSON encode/decode (500-step ≈ 16s save / 15s load observed).
   `jsonable_encoder`/`as_json_native` re-walk payloads. Fragile under large
   traces; no size cap or blob storage.

5. **Dead/duplicated surface and weak typed boundary.** `workflow.py` (dead),
   `exporters.py` (unused), top-level `adapter.py` `Recorder` (never used) vs
   `cases/adapter.py` (a different, used `adapter`) invite confusion. The
   framework boundary is by convention + one test; `processor.py` still imports
   `langchain_core.messages.ToolMessage`, so the LangChain dependency leaks past
   a strict adapter line. `llm_response` uses bare rule ids while other
   detectors namespace them (`builders.detector_of` special-cases this),
   reinforcing the risk of mis-mapped findings.
