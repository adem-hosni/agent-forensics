## Config Fingerprint Diff Detector

`agent_forensics.analysis.config_diff.diff_config_fingerprints(failing_run, baseline_runs, store, config)`
compares a failing run against successful baseline runs. Deterministic; sorted by
`(rule_id, step_id)`.

CLI:

    python -m agent_forensics analyze --trace failing.json \\
        --detectors config_diff --baseline b1.json,b2.json,b3.json

    python -m agent_forensics.analysis.diff_cli run_a.json run_b.json

"Success" for baselines means `completed and not had_error and not failed`. That is
**not** proof of a correct answer — it only means the run completed without a
recorded error.

### Components

| Component | Data needed | Status behaviour |
| --- | --- | --- |
| Prompt (system) | `llm_calls[].prompts.messages[role=system].content` | CONFIRMED when the system-prompt hash differs; UNRESOLVED when not recorded |
| Prompt (rendered conversation) | `llm_calls[].prompts.messages` (all roles) | Always UNRESOLVED — rendered text is noisy; a recorder change is proposed |
| Model alias (requested) | `llm_calls[].llm_config.model_name` | SUSPECTED on change; UNRESOLVED if absent |
| Model served | `responses...response_metadata.model_name` | SUSPECTED on change. Special rule `model_silent_update` when the alias stays the same but the served id changes |
| Model params | `llm_config.{temperature,top_p,top_k,max_tokens,seed,reasoning_effort,response_format,stop}` | CONFIRMED per changed key; UNRESOLVED per key missing from baselines |
| Tool schemas | `tool_calls[].tool_metadata.{description,args_schema}` | CONFIRMED on change; SUSPECTED if the changed tool was called in the failing run. Only tools *called* are compared — bound list is not recorded |
| Tool bound list / order | — | UNRESOLVED (not recorded) |
| Retrieval | — | UNRESOLVED (not recorded) |
| Graph nodes / edges | `graph_topology` | CONFIRMED on change |
| State schema hash | — | UNRESOLVED (not recorded) |
| Runtime versions / git id | — | UNRESOLVED (not recorded) |
| Feature flags / env | — | UNRESOLVED (not recorded) |

RULED_OUT: one summary lists every component compared and found identical.

### Thresholds

`ConfigDiffConfig` documents every default (`baseline_k=5`, `min_runs_for_temporal=10`,
`small_sample_threshold=5`, `max_diff_chars=2000`, empty `env_allowlist`,
`compare_rendered_prompts=False`).

## Tool-Output Drift Detector

Learns what each tool's output normally looks like from successful baseline runs,
then flags deviations in a failing run. Pure analysis; no LLM/network calls.

### CLI

    python -m agent_forensics.analysis.tool_drift_cli learn \\
        baseline_1.json baseline_2.json ... --out profiles.json
    python -m agent_forensics.analysis.tool_drift_cli show profiles.json api.get
    python -m agent_forensics.analysis.tool_drift_cli export profiles.json --out pinned.json
    python -m agent_forensics.analysis.tool_drift_cli import pinned.json --out profiles.json
    python -m agent_forensics analyze --trace failing.json \\
        --detectors tool_drift --profiles profiles.json --baseline b1.json,b2.json

### Rules

| Rule | Evidence needed | Status behaviour |
| --- | --- | --- |
| `shape_change` | `raw_output` / `output_type` | CONFIRMED when the failing signature (shape/format) is not in baseline. Silent if baseline has multiple shapes and the failing matches one. |
| `missing_field` | per-path baseline presence rate | CONFIRMED when presence ≥ `missing_field_presence` (0.95) and the path is absent. |
| `new_field` | per-path baseline presence rate | CONFIRMED when presence < `new_field_presence` (0.05) and the path appears. Low severity. |
| `type_change` | per-path type distribution | CONFIRMED when failing type rate < `type_change_threshold` (0.05). |
| `null_change` | per-path null rate | CONFIRMED when failing is null and baseline null rate < 0.05. |
| `enum_violation` | per-path enum (cardinality ≤ 20) | CONFIRMED when value not in stored set. No enum → no finding. |
| `possible_rename` | dropped required field + new field | SUSPECTED only; type-compatible and plausible values required. |
| `range_or_unit_shift` | baseline numeric median/q1/q3/IQR | CONFIRMED when value is an IQR outlier or matches a known unit factor. Requires ≥ `min_calls_statistical` (20) baseline values. |
| `format_change` | per-path string-format class | CONFIRMED when the failing string's format class differs. |
| `emptiness_or_truncation` | raw_output + per-path empty rate + length stats | CONFIRMED on empty where baseline non-empty, length outlier, truncated / unparseable JSON. |
| `error_in_success` | `error_keys` in baseline | CONFIRMED when error-like keys/text appear and baseline had none. |
| `parse_loss` | `tool.output.content` and `tool.raw_output` | CONFIRMED only when both parse and structurally disagree. Structural: the recorder stores `raw_output = json.loads(output.content)` so they usually agree → RULED_OUT today. |

UNRESOLVED is emitted for: no profile for the tool, baseline < `min_calls_structural`
(3), statistical rule below `min_calls_statistical` (20), missing `raw_output`.

RULED_OUT: one summary per tool with zero findings.

### Downstream escalation (CONFIRMED → SUSPECTED)

When a finding's evidence value (its `str()` form, length ≥ 4) appears in a later
LLM prompt, a later tool call's arguments, or a state snapshot after the failing
tool's end-time, the finding is upgraded to SUSPECTED. Exact-substring match;
documented limitation.

### Volatile fields, redaction, multi-shape

- Leaf names in `ignore_paths` (default: timestamps, request ids, cursors, nonces)
  are skipped.
- String values matching `redact_pattern` are stored as `[REDACTED]` in enum sets;
  no raw payloads are kept in profiles.
- A baseline with more than one signature is stored as multi-shape; the failing
  matching any stored signature is silent.

### Config

`ToolDriftConfig` documents every default. Override in code or via the CLI flags
`--min-calls-structural` / `--min-calls-statistical`.


## Storage (SQLAlchemy ORM)

Runs are persisted in a relational schema via SQLAlchemy 2.0. SQLite by default;
Postgres works out of the box.

    sqlite:///forensics.db         # file
    sqlite://                      # in-memory (tests)

### Quick start

    python -m agent_forensics ingest trace.json --store sqlite:///forensics.db
    python -m agent_forensics list --store sqlite:///forensics.db --only-successful
    python -m agent_forensics show <run_id> --store sqlite:///forensics.db
    python -m agent_forensics analyze \
        --store sqlite:///forensics.db --run <failing_id> \
        --detectors tool_drift --auto-baselines 5

    from agent_forensics.storage import SqlAlchemyStore
    store = SqlAlchemyStore("sqlite:///forensics.db")
    store.save_trace(trace)
    loaded = store.load(trace.run_id)
    successful = store.list_runs(only_successful=True, limit=50)
    baselines  = store.list_successful_baselines(trace.run_id, k=5)

### Schema

| Table | Purpose | PK |
| --- | --- | --- |
| `workflow_runs` | One row per `WorkflowTrace` | `id` = trace.run_id |
| `node_executions` | Node runs | `id` = node.run_id |
| `tool_calls` | Tool runs | `id` = tool.run_id |
| `llm_calls` | LLM runs | `id` = llm.run_id |
| `state_snapshots` | Checkpoint history | auto-increment `id` |
| `error_records` | All errors (attached via nullable component FKs) | `id` = error.error_id |
| `schema_meta` | `version` for future migrations | auto-increment |

- Every table has `created_at` (UTC, tz-aware).
- Every child table has `workflow_run_id` FK with `ON DELETE CASCADE`.
- Every child table has `ordinal` for lossless reconstruction order.
- `graph_id` on `workflow_runs` is a derived hash of `graph_topology`, indexed for baseline lookup.
- The reserved `metadata` attribute is exposed as `metadata_json` (Python) and `metadata` (SQL column).

### Timezone & UUID portability

`UTCDateTime` always stores UTC and always returns tz-aware UTC datetimes, even
on SQLite. `UUIDType` uses native UUID on Postgres and `VARCHAR(36)` elsewhere.

### Migrations

`schema_meta.version` is `"1"`. Future schema changes should add Alembic; not
included yet.

## Context Checks & Prompt Diff

Two detectors checking what the model actually saw:

### `prompt_diff` — assembled-prompt diff vs a healthy baseline

    python -m agent_forensics analyze --store sqlite:///forensics.db \\
        --run <failing_id> --detectors prompt_diff --auto-baselines 5 [--node agent]

    python -m agent_forensics.analysis.prompt_diff_cli failing.json baseline.json \\
        [--node <name>] [--out findings.json]

Segments every prompt by role (system/user/assistant/tool_result), reclassifies
tool results heuristically when they look like retrieval chunks or summaries, and
diffs segments between the two runs using normalized hashes. Reports added,
removed, changed, and reordered segments plus per-category token/char counts.

### `context_checks` — quality checks on the failing run alone

    python -m agent_forensics analyze --store sqlite:///forensics.db \\
        --run <failing_id> --detectors context_checks [--step <llm_run_id>]

| Rule | Data needed | Status behaviour |
| --- | --- | --- |
| `missing_system_prompt` | role scan | CONFIRMED (SUSPECTED if in decision step) |
| `truncation_marker` | prompt substrings | CONFIRMED |
| `orphan_tool_result` / `tool_call_without_result` | `tool_call_id` linking | CONFIRMED |
| `state_message_not_in_prompt` | `final_state.messages` content hash vs prompts | CONFIRMED |
| `message_id_gaps` | message id field | **UNRESOLVED** — no id field recorded |
| `token_budget_total` / `token_share_<cat>` | `token_usage` + chars/4 + context table | CONFIRMED; UNRESOLVED if model unknown |
| `stale_timestamp` | per-fact timestamps | **UNRESOLVED** — not recorded |
| `superseded_value.<key>` | `key: value` line heuristic | SUSPECTED |
| `retrieval_staleness` | retrieval metadata | **UNRESOLVED** — not recorded |
| `supersession_marker` | prompt substrings | CONFIRMED |
| `duplicate_segment` | normalized segment hash | CONFIRMED |
| `contradictory_value.<key>` | JSON paths + `key: value` lines | CONFIRMED (documented extraction limit) |
| `partial_chunk` | chunk index/total metadata | **UNRESOLVED** — not recorded |
| `ungrounded_argument` | tool-arg value vs prior context | CONFIRMED (exact substring) |

### Decision step

Chosen by `--step <llm_run_id>`, else the last LLM call before the earliest
recorded error, else the last LLM call. Findings about earlier calls are included
only if they don't duplicate a finding about the decision step; when the affected
segment is in the decision step's prompt (or within `decision_adjacency_calls`),
CONFIRMED escalates to SUSPECTED.

### Context windows

`ContextChecksConfig.context_windows` ships with common model names, marked
`context_window_verified=False`. Add or verify entries before relying on the
token-budget rules for a specific deployment.

### Privacy

Every excerpt is truncated to `max_evidence_chars` (prompt diff: 2000; context
checks: 400). Values matching `api[-_]?key|token|secret|password|authorization|
bearer|credential` are replaced with `[REDACTED]`.

## Report & Ranking Engine

Combines every detector's findings into one ranked report of root-cause hypotheses.

    python -m agent_forensics report <run_id> --store sqlite:///forensics.db \
        --format md --step <llm_run_id> --baseline b1,b2,b3 \
        --note "customer escalation" --out report.md \
        --fail-on suspected

### Report sections

1. **Top 3 hypotheses** — shown on the first screen.
2. **Coverage matrix** — detector × check: found / clean / data_gap / not_run. `coverage_percent` counts decisive detectors (found or clean); `clean_percent` counts only clean ones.
3. **Remaining hypotheses**.
4. **Confirmed findings** — flat list of verified facts.
5. **Suspected causes** — hypotheses that bear on the failure anchor.
6. **Unresolved** — missing-data and judgment-dependent cases.
7. **Ruled out** — checks that ran and came back clean.
8. **Data gaps** — what to capture next (grouped, each with a proposed recorder change).
9. **Elimination hypothesis** — `no_input_fault_detected` when `clean_percent` ≥ threshold and no confirmed finding exists.

### Status definitions

| Status | Meaning |
| --- | --- |
| `CONFIRMED` | A verified fact in the recorded data. **No causal claim.** |
| `SUSPECTED` | A hypothesis backed by a CONFIRMED finding whose value bears on the anchor step. |
| `UNRESOLVED` | Data gap or judgment-dependent case (including elimination hypothesis by design). |
| `RULED_OUT` | Check ran on sufficient data and came back clean. |

### Linking rules

Two findings are grouped into the same hypothesis when any of:

| Rule | What it links |
| --- | --- |
| `shared_step_id` | Both cite the same step id (LLM call, tool call, or node). |
| `shared_field_path` | Both cite the same field path (e.g. a JSON path). |
| `shared_tool_name` | Both concern the same tool (from `title` or `rule_id`). |
| `shared_segment_id` | Both cite the same prompt segment (`evidence[].step_id` containing `#`). |
| `truncation_plus_invalid_json` | `truncated_by_length` + `invalid_or_partial_json` on the same step. |

Unlinked findings become single-finding hypotheses.

### Ranking rules

Each hypothesis is scored on the tuple below (**lower = ranked earlier**), then stable-sorted:

1. `has_confirmed_in_anchor` — 0 if a linked CONFIRMED finding is in the anchor prompt.
2. `min_steps_to_anchor` — LLM-call index distance.
3. `consumed_downstream` — 0 if the affected value appears in a later prompt/tool input/state.
4. `contradicting_count` — total contradicting-evidence items.
5. `novelty` — 0 if no contradicting evidence (novel); 1 otherwise.
6. `severity_class` — from `ReportConfig.severity_classes` (llm_response=1, tool_drift=2, config_diff=2, context_checks=3, prompt_diff=3).
7. Tie-break: `(category, rule_id, step_id)`.

Every hypothesis prints its "why ranked here" tuple.

### Exit codes

| `--fail-on` | Exit 1 when |
| --- | --- |
| `none` | never |
| `confirmed` | any CONFIRMED finding |
| `suspected` | any CONFIRMED finding OR any SUSPECTED hypothesis |

Exit `2` = analysis error.

### Determinism

`Report.content_hash` is computed over the entire report with `generated_at` and `content_hash` excluded. Two reports built from identical inputs have identical `content_hash` and identical Markdown output for everything except the (excluded) timestamp line.

### JSON schema

The rendered JSON conforms to `agent_forensics/report/report_schema.json` (minimal subset). Regenerate the full schema with `Report.model_json_schema()`.

## Regression Cases

    python -m agent_forensics case export <run_id> \
        --store sqlite:///forensics.db --report report.json \
        --mode decision --out cases/ \
        --expect-contains "Paris" --expect-no-tool-call

    python -m agent_forensics case validate cases/<case_id>
    python -m agent_forensics case list cases/

Each case is a directory:

    <out_dir>/<case_id>/
    ├── case.json                # schema_version, case_id, mode, frozen inputs,
    │                            # bound_tools, model_params, assertions, scrub_report
    ├── source_report.json       # the Report the case came from
    ├── tool_outputs.jsonl       # full-run: recorded tool outputs by args hash
    ├── profiles/<tool>.json     # pinned tool-output profiles
    └── test_<case_id>.py        # generated pytest

`case_id` = sha256[mode | source_run_id | step_id | canonical frozen inputs](:16).
Re-exporting the same case is byte-identical. `case_id` never includes
timestamps.

### Modes

| Mode | What's frozen | Adapter signature |
| --- | --- | --- |
| `decision` | One LLM call: assembled messages, bound tools, model params, original response | `call_model(messages, tools, params) -> dict` |
| `full-run` | Initial input, tool outputs, final output | `run_graph(initial_input, config, tool_stub) -> WorkflowTrace` |

The adapter is supplied by the user via `conftest.py` (a `case_adapter` fixture)
or as a plain Python function imported by the test.

### Tool stub

`RecordedToolStub(records, strict=True)` matches tool calls by
`(tool_name, canonical_args_hash(args))` first, then falls back to `tool_name`
in call order, and raises `RecordedToolMismatch` when nothing matches. It never
calls a live tool. `wrap_langchain_tools(tools, stub)` wraps a LangChain tool
list so the graph gets stubbed results transparently.

### Scrubbing

On by default. Each configured pattern becomes a stable placeholder:
`[REDACTED_<8-hex>]` where `<8-hex>` is `sha256(category:raw)[:8]`. The same
raw value always maps to the same placeholder across the whole case, so
exact-match assertions like "tool argument appears in context" keep working.

To skip scrubbing, pass `--no-scrub --confirm-no-scrub` (prints a warning).
`--scrub-mapping <path>` writes a placeholder→raw map **outside** the case
directory; the CLI refuses to write inside it.

`case.json` carries a `scrub_report` of the form `{"secret": 2, "email": 1, ...}`.

### The recorder gap

`case.json.bound_tools_complete = false` today, because the capture layer does
not persist the bound tool list per LLM call — only tools that were *invoked*.
This degrades the "chosen tool is in bound list" assertion to UNRESOLVED.
Proposed recorder change (requires approval): add
`llm_config.tools: [{name, description, parameters}]` in `_extract_model_info`.
