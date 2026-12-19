# Detectors and rules

Two detector sets exist; this page covers both. The **canonical** detectors run
on `trace_schema_version: "1"` traces and are what the `agent-forensics` CLI
uses. The **legacy** detectors run on `WorkflowTrace` recordings stored in
SQLAlchemy and are used by `python -m agent_forensics report` / `analyze`. The
relationship is explained in [architecture.md](architecture.md#two-analysis-paths).

## Canonical detectors (7)

Registry: `agent_forensics/canonical/detectors.py: DETECTORS`. Each detector is a
pure function `detect_xxx(index, config) -> list[Candidate]`; it emits evidence
only. `canonical/findings.py: make_finding` turns a candidate into a `Finding`
and `derive_status` decides its status. No LLM calls, no network. A healthy run
emits nothing.

| Detector | `failure_type` | Fires when | Typical severity |
| --- | --- | --- | --- |
| `detect_empty_response` | `empty_response` | an LLM step produced no text and no tool calls. Subtype from the classified finish/block reason: `blocked` (filtered), `refused` (refusal), `silent_empty` (anything else). | high (`blocked`, `refused`) / medium (`silent_empty`) |
| `detect_truncation` | `truncation` | the finish reason classifies as truncated; or the stream ended with open tool blocks; or a tool call has a `parse_error`. Title becomes "Truncated tool call was executed (silent partial call)" when the unparsable call still ran (`executed` tool step with the same `call_id`). | high if unparsable args or silent partial call, else medium |
| `detect_invalid_tool_args` | `invalid_tool_args` | per emitted tool call: `parse_error` (`unparsable_json`); provider `MALFORMED_FUNCTION_CALL` / gemini error (`provider_malformed_tool_call`); tool not in `request.tools` (`unregistered_tool`, medium); `parsed_arguments` violating `parameters_schema` via `jsonschema` (`schema_violation`). Per tool step: missing `call_id` (`missing_call_id`, medium) or a tool name not offered in the producing request (`unregistered_tool`, medium). A tool-internal exception with valid args is not this detector. | high, medium for `unregistered_tool`/`missing_call_id` |
| `detect_loop` + `detect_recursion_limit` | `loop` | `N` (`--loop-threshold`, default 3) **consecutive** tool steps with the same name and arguments that are equal or near-equal (`difflib` ratio >= 0.9 per string leaf) **and** no progress: the state hash after each call is unchanged, or every output/error signature is identical. The recursion-limit rule fires on an `error` step whose text contains "recursion" (or `run_info.recursion_error`) when no loop was found, citing the last repeated tool pattern if present. The loop rule is heuristic. | high |
| `detect_tool_output_drift` | `tool_output_drift` | a non-error, non-empty tool output's inferred schema differs from the reference schema of that tool: keys removed, keys added, or a type changed. Reference = the first successful output of the tool in the `--baseline` traces when present, else the run's first successful output; the new shape is adopted after a finding so one change is reported once. Kind: `renamed_key` (exactly one removed + one added at the same parent with the same value type), `retyped`, else `shape_changed`. Loop members are skipped. | high for `renamed_key`, else medium |
| `detect_empty_tool_output` | `empty_tool_output` | a tool step with no error returned `[]`, `{}`, `""` or `null`, the model proceeded to the next LLM step without an explicit retry of the same call, and the step is not part of a detected loop. If the same tool returned non-empty output earlier in the run, that earlier output is attached as contradicting evidence. The rule is heuristic. | medium |
| `detect_premature_termination` | `premature_termination` | the last step is an LLM step with empty text, no tool/LLM step after it, a recognised finish-reason class that is not `tool_stop`, and (if tool calls were emitted) no final answer. `missing_data` gains `run_info.outcome` when the outcome is unknown. The rule is heuristic. | medium |

Shared helpers: `TraceIndex` (ordered steps, `executed(llm_step)` = tool steps
with the same `call_id` before the next LLM step, `next_llm`), `infer_schema`,
`schema_diff`. `DetectorConfig` (`canonical/config.py`):
`loop_threshold=3`, `loop_near_identical_ratio=0.9`,
`drift_baseline_max_schema_fields=200`, `output_import=True`,
`max_excerpt_chars=300`.

### Status derivation (`canonical/findings.py: derive_status`)

One function decides every canonical finding status:

1. no evidence -> `unresolved` (`missing_data` states what was not recorded; it
   is emitted only when the data cannot decide).
2. contradicting evidence -> `suspected`.
3. heuristic rule (`Candidate.heuristic=True`: loop, drift without rename/type
   change, empty tool output, premature termination, stream-block-only
   truncation) -> `suspected`.
4. the primary step's `capture_level` is not `raw` (i.e. `parsed_only` or
   `partial`) -> `suspected`.
5. otherwise -> `confirmed`.

`missing_data` is always listed, even on a confirmed finding (e.g. a confirmed
truncation that also lacks `raw_response`).

### Causal chains and ranking (`canonical/findings.py`)

- `truncation` at step N + `invalid_tool_args` at the same step -> the
  `invalid_tool_args` finding gets `caused_by = truncation.id`.
- `tool_output_drift` at step N + (`invalid_tool_args` or `loop`) after N -> the
  downstream finding gets `caused_by = drift.id`.
- `empty_tool_output` at step N + `loop` after N -> `caused_by = empty_output.id`
  (only when the empty step was not itself a loop member, which the loop
  detector excludes).
- `rank_findings` order: chain roots first, then severity (high < medium < low),
  then status (confirmed < suspected < unresolved), then step index, then
  `failure_type`, then primary step id. Non-root members of a chain rank after
  findings outside a chain.
- `AnalysisReport.root_causes` = findings that nobody blames; the text/markdown
  report prints them under `ROOT CAUSES` and lists children under `->`.

Finding ids are deterministic: `failure_type:<first 10 hex of sha256>` over the
finding's failure type, detector, step ids and evidence field paths — no
timestamps, no counters.

### Provider finish reasons

`canonical/provider_data.py` maps each provider's raw values (`length`,
`max_tokens`, `MAX_TOKENS`, `content_filter`, `refusal`, `MALFORMED_FUNCTION_CALL`,
Responses-API `incomplete_details`, ...) to internal classes: `normal_stop`,
`tool_stop`, `truncated`, `filtered`, `refused`, `error`, `unknown`. Every entry
is marked `verified: false`: the values were taken from the project spec and not
checked against provider docs. Unknown values become `unknown` and never confirm
a truncation.

## Legacy detectors (9)

Registry: `agent_forensics/analysis/__init__.py: DETECTORS`. Each returns
`FindingBundle(findings, ruled_out)`; findings carry `rule_id`, uppercase
`status` (adds `RULED_OUT`), `step_ids`, `field_paths`, evidence resolved by
`analysis/refs.py`, `how_to_verify`, `detail`. The legacy report kernel and
ranking are described in [report-format.md](report-format.md) and
[legacy-pipeline.md](legacy-pipeline.md).

| Detector | Failure class | What it checks |
| --- | --- | --- |
| `llm_response` | 1, 5 | Malformed, empty, blocked, truncated, or mismatched model output; rules R01–R20 (R20 `reasoning_channel_tool_call`: a call-shaped string in a reasoning extra naming a declared tool while `tool_calls == []`, SUSPECTED, UNRESOLVED if the tool is not bound) |
| `config_diff` | 3 | Config fingerprint vs baselines (model, params, tool schemas, graph, prompts) |
| `tool_drift` | 4 | Tool-output shape/type/enum/range/format changes vs learned profiles (12 rules) |
| `prompt_diff` | 3 | Assembled-prompt segment diff vs a healthy baseline |
| `context_checks` | 3 | Context quality on one run (system prompt, truncation, contradictions, grounding, state/prompt divergence) |
| `tool_selection` | 2 | Schema violations, baseline mismatch, `intent_tool_match` (request names one tool's object unambiguously, the model picked a tool sharing no content word) |
| `behavioral` | 1, 5 | Bounded final-answer checks (`final_answer_unusable`, `final_answer_contradicts_tool_status`) |
| `claims` | 1, 5 | Claims in the final answer not supported by recorded tool output |
| `missing_steps` | 4 | A declared required tool/node for the graph never ran |

A fluent-but-wrong answer stays `UNRESOLVED` in both detector sets — detecting
it needs an oracle (an opt-in LLM call), which is not enabled.

<details>
<summary><strong>tool_drift rules</strong></summary>

| Rule | Status behaviour |
| --- | --- |
| `shape_change` | CONFIRMED when the failing signature (shape/format) is not in baseline |
| `missing_field` | CONFIRMED when a ≥ 0.95-present baseline field is absent |
| `new_field` | CONFIRMED when a < 0.05-present baseline path appears (low severity) |
| `type_change` | CONFIRMED when the failing type rate is below threshold |
| `null_change` | CONFIRMED when a value becomes null where baseline was non-null |
| `enum_violation` | CONFIRMED when a value falls outside the stored enum set |
| `possible_rename` | SUSPECTED when a required field is dropped and a compatible new field appears |
| `range_or_unit_shift` | CONFIRMED on an IQR outlier or known unit-factor match (needs ≥ 20 baseline values) |
| `format_change` | CONFIRMED when a string's format class changes |
| `emptiness_or_truncation` | CONFIRMED on empty/truncated/unparseable output where baseline was non-empty |
| `error_in_success` | CONFIRMED when error-like keys appear and baseline had none |
| `parse_loss` | CONFIRMED only when parsed and raw outputs structurally disagree |

Volatile leaves (timestamps, request ids, cursors, nonces) are ignored;
secret-like values are stored as `[REDACTED]` in profiles — no raw payloads kept.
When a finding's value is later consumed downstream (a later prompt, tool input,
or state snapshot), a CONFIRMED finding is downgraded to SUSPECTED.

</details>

<details>
<summary><strong>config_diff components</strong></summary>

Compares the failing run to successful baselines. "Success" means
`completed and not had_error and not failed` — **not** proof of a correct answer.

| Component | Status behaviour |
| --- | --- |
| System prompt | CONFIRMED on hash change; UNRESOLVED if not recorded |
| Rendered conversation | Always UNRESOLVED (too noisy) |
| Model alias / served / params | SUSPECTED / CONFIRMED per key, with a `model_silent_update` rule |
| Tool schemas | CONFIRMED on change (only tools actually *called*) |
| Graph nodes / edges | CONFIRMED on change |
| Bound tool list, retrieval, state schema, runtime versions, env | UNRESOLVED (not recorded) |

</details>

<details>
<summary><strong>context_checks rules</strong></summary>

| Rule | Status behaviour |
| --- | --- |
| `missing_system_prompt` | CONFIRMED (SUSPECTED if in the decision step) |
| `truncation_marker` | CONFIRMED |
| `orphan_tool_result` / `tool_call_without_result` | CONFIRMED |
| `state_message_not_in_prompt` | CONFIRMED (SUSPECTED if in the decision step) |
| `state_prompt_divergence` | SUSPECTED at the decision prompt: an inline `key: value` disagrees with the newest recorded state value (`state_history` / `final_state`, shortest state path wins) |
| `token_budget_total` / `token_share_*` | CONFIRMED (UNRESOLVED if model unknown) |
| `superseded_value.*` | SUSPECTED |
| `supersession_marker` | CONFIRMED |
| `duplicate_segment` | CONFIRMED |
| `contradictory_value.*` | CONFIRMED (documented extraction limit) |
| `ungrounded_argument` | CONFIRMED (exact-substring) |
| `message_id_gaps`, `stale_timestamp`, `retrieval_staleness`, `partial_chunk` | **UNRESOLVED** — not recorded |

</details>

<details>
<summary><strong>prompt_diff and tool_selection rules</strong></summary>

`prompt_diff` emits `segment_added`, `segment_removed`, `segment_changed`,
`segments_reordered`, `segment_counts` (only when a structural diff was found),
`call_count_mismatch`, `no_paired_calls`, `low_provenance`, and `ruled_out`.

`tool_selection` emits `tool_args_violate_schema` (CONFIRMED),
`tool_mismatch_vs_baseline` (SUSPECTED; suppressed when baselines disagree) and
`intent_tool_match` (SUSPECTED; silent on ambiguous hints, on a plausibly
matching choice, and when the chosen tool is the signaled one).

`behavioral` emits `final_answer_unusable` (CONFIRMED) and
`final_answer_contradicts_tool_status` (SUSPECTED).

</details>

## False positives documented (not fixed)

`GAP_REPORT.md` §3 records two legacy-pipeline false positives that are still
present and are **not** changed:

- `context_checks.state_message_not_in_prompt` compares the decision prompt with
  `final_state.messages`, which includes the answer produced *after* that
  prompt, so it fires on every completed run and is demoted only by the anchor
  rule.
- `config_diff.tools.removed.*` treats a tool with no recorded description as
  absent whenever baselines have descriptions.

Both are listed as `known_false_positives` in the fixture manifests;
`fixtures/manifests.py::GLOBAL_FALSE_POSITIVES` (currently an empty set) is the
place for any future global exemption. See [good-first-issues.md](good-first-issues.md)
for issue drafts.
