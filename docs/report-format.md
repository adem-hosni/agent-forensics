# Report format

Two report formats exist, one per pipeline (see [architecture.md](architecture.md#two-analysis-paths)).

- **Canonical report** (`agent-forensics analyze`): `report_schema_version: "canonical-1"`,
  rendered as text (default), markdown or JSON by `agent_forensics/canonical/report.py`.
- **Legacy report** (`python -m agent_forensics report`): `schema_version: "2.0.0"`,
  rendered as markdown or JSON by `agent_forensics/report/render.py`, validated by
  `agent_forensics/report/report_schema.json`.

Both are deterministic: no timestamps or random ids in the canonical report; the
legacy report carries `generated_at` but its `content_hash` excludes it.

## Canonical report

Produced by `canonical/report.py: analyze_trace(trace, config, baselines)`.

JSON shape (`AnalysisReport`):

| Field | Meaning |
| --- | --- |
| `report_schema_version` | `"canonical-1"` |
| `run_id` | `trace.run_id`; the CLI replaces it with `trace-<sha256(run_id\|file path)[:8]>` so the same input prints the same title |
| `summary` | `{total, confirmed, suspected, unresolved}` counts of all findings |
| `root_causes` | ranked findings that no other finding blames (`caused_by`) — the root-cause hypotheses |
| `findings` | every finding, ranked (root first, then severity, status, step index, failure type, step id) |
| `confirmed`, `suspected`, `unresolved` | the same findings bucketed by status |
| `capture_quality` | `steps_by_level`, `parsed_only_steps`, `partial_steps`, `note`, `import_warnings`, `missing_data_hints` |

Finding shape: `id` (`failure_type:<10 hex>`), `detector`, `failure_type`,
`status` (`confirmed` / `suspected` / `unresolved`), `title`, `explanation`,
`evidence[]` and `contradicting_evidence[]` (`step_id`, `field_path`, `excerpt`
capped at 300 chars with `…[truncated]`), `missing_data[]`, `caused_by` (id of
the upstream root finding, if linked), `severity` (`high` / `medium` / `low`),
`step_ids[]`.

Text output sections (`render_text`): a header `run <id>`, a `findings: N total,
A confirmed, B suspected, C unresolved` line, `ROOT CAUSES` (`1. [status] title
(severity ..., id ...)`, explanation, `+ step field_path: excerpt` evidence
lines, `- ...` contradicting-evidence lines, `-> id [status] title` for
downstream children), `CONFIRMED`, `SUSPECTED`, `UNRESOLVED` (each `none` or
`- id [status] title`, with `missing: ...` under findings that have
`missing_data`), and `CAPTURE QUALITY` (`steps: raw=N`, `parsed_only: ...`,
`partial: ...`, `missing: ...` hints). A real example is
[sample-output.txt](sample-output.txt).

Markdown output sections (`render_markdown`): `# Root-cause report — run <id>`,
a summary line, `## Root-cause hypotheses` (numbered `###` blocks), `##
Confirmed`, `## Suspected`, `## Unresolved`, `## Capture quality`.

JSON output (`--format json`) is `AnalysisReport.canonical_json()`: sorted keys,
2-space indent, UTF-8, `allow_nan=False`, trailing newline. When a directory
holds several traces, JSON wraps them as `{"reports": [...]}`.

`--redact` rewrites secrets in the rendered text/markdown/JSON into stable
placeholders (`<EMAIL_1>`, `<OPENAI_KEY_1>`, ...) using
`canonical/redaction.py`; `DEFAULT_RULES` cover emails, JWTs, URL credentials,
bearer tokens, AWS/OpenAI/Anthropic/Google keys, long hex/base64 blobs and more.
`--redaction-config` adds regexes via `{"extra_patterns": [...]}`. The trace
file is never modified.

`agent-forensics redact <trace|dir> [-o OUT] [--redaction-config FILE]` writes a
redacted **copy of the trace** using the same rules: to stdout, to a file with
`-o FILE`, or one `<name>.trace.json` per trace into a directory with `-o DIR/`
(an existing directory or a trailing slash). The output stays a valid canonical
trace (same step ids; only string values change). It only knows generic
patterns — review the copy by hand for names, order ids and other domain data
before sharing it.

Exit codes (`canonical/__main__.py`): `0` analysed (even with findings) or
validated; `1` the trace is invalid (validate prints every path-based error), or
with `--strict` any finding was reported; `2` usage error or unreadable input.
A missing file, a non-JSON file, an invalid trace or a missing `--baseline`
directory never prints a Python traceback: `analyze`/`import`/`validate` print
a one-line message to stderr (`<path>: file not found`,
`<path>: not valid JSON (...)`); a bad baseline file is skipped with
`warning: baseline skipped: ...` and the analysis continues. `--version` prints
`agent-forensics <version>`; every `--help` ends with examples.

### Status definitions (canonical)

| Status | Meaning |
| --- | --- |
| `confirmed` | Evidence from a step whose `capture_level` is `raw`, by a non-heuristic rule, with no contradicting evidence. |
| `suspected` | Evidence from `parsed_only`/`partial` data, a heuristic rule, or contradicting evidence exists. |
| `unresolved` | An anomaly is visible but the data needed to decide was not recorded; `missing_data` lists exactly what is missing. |

The full rules are in [detectors.md](detectors.md#status-derivation-canonicalfindingspy-derive_status).

## Legacy report

Built by `report/engine.py: build_report(run_id, store, config, anchor,
baseline, note)` and rendered with `report/render.py`.

Sections in markdown order: header (`Run`, `Anchor step`, optional `Note`,
`Baselines`, `Coverage`, `Content hash`, `Generated at`), `Top 3 Hypotheses`,
`Coverage Matrix` (one row per detector: `found` / `clean` / `data_gap` /
`not_run`), `Remaining Hypotheses`, `Confirmed Findings`, `Confirmed Causes`,
`Suspected Causes`, `Unresolved`, `Ruled Out`, `Data Gaps — What to Capture
Next`, `Elimination Hypothesis`.

**Status definitions (legacy findings)**

| Status | Meaning |
| --- | --- |
| `CONFIRMED` | A verified fact in the recorded data. **No causal claim.** |
| `SUSPECTED` | A hypothesis backed by a CONFIRMED finding bearing on the anchor step. |
| `UNRESOLVED` | Data gap or judgment-dependent case. |
| `RULED_OUT` | Check ran on sufficient data and came back clean. |

Hypotheses are `CONFIRMED` only when a confirmed finding is neither in the anchor
prompt nor consumed downstream; otherwise they are `SUSPECTED` (or
`UNRESOLVED` without confirmed findings). The `UNRESOLVED` report bucket lists
unresolved **findings**, not hypotheses.

### Ranking tuple

Each hypothesis stores `rank_tuple` (`report/model.py: RankTuple`, lower is
better) and a human `rank_reason`:

| Field | Value |
| --- | --- |
| `has_confirmed_in_anchor` | `0` when any linked finding is in the anchor prompt |
| `min_steps_to_anchor` | fewest steps from a linked finding to the anchor LLM call (`999` when no anchor) |
| `consumed_downstream` | `0` when any linked finding's value was consumed downstream |
| `contradicting_count` | number of contradicting-evidence items across the group |
| `novelty` | `0` when there is no contradicting evidence, else `1` |
| `severity_class` | the most severe class in `ReportConfig.severity_classes` among the linked detectors |
| `tie_break_category`, `tie_break_rule_id`, `tie_break_step_id` | deterministic tie-breakers |

Hypotheses are sorted by that tuple (`builders.py: rank_sort_key`) and numbered
`rank` from 1. The markdown header prints the rank reason
(`anchor_confirmed=..., steps_to_anchor=..., consumed_downstream=...,
contradictions=..., novelty=..., severity=...`); the JSON carries the numeric
`rank_tuple`.

### `content_hash`

`engine.py: _content_hash` dumps the report with `generated_at=None` and
`content_hash=""` and hashes the JSON with SHA-256, keeping the first 16 hex
characters. Identical inputs therefore produce the same `content_hash`; the
markdown header prints it so reports are safe to diff in CI.

### JSON schema

`agent_forensics/report/report_schema.json` describes the schema-2.x `Report`:
required top-level keys `schema_version`, `run_id`, `anchor_step_id`,
`baseline_run_ids`, `coverage`, `hypotheses`, `confirmed_findings`,
`suspected_hypotheses`, `unresolved_findings`, `ruled_out_findings`,
`data_gaps`, `elimination`, `content_hash` (and `note`, `generated_at`,
`confirmed_hypotheses` are emitted by the model). Evidence references
carry `run_id` / `baseline_run_id` / `locator`; `report.render.validate_json`
upgrades schema-1.x reports by filling an empty evidence `run_id` with the
report's run id.

Report exit codes (`python -m agent_forensics report`): `0` clean, `1`
depending on `--fail-on none|confirmed|suspected`, `2` analysis error.
