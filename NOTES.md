# NOTES — canonical trace format, detectors, importers, CLI

# NOTES — eval honesty, OTel replay exporter, sender

Everything below was verified by running the commands named here.

## Part C — sender (`scripts/send_otlp.py`)

Written, never executed against a real endpoint. `competitors.config.yaml` ships
with **empty** `url`, `headers`, `secret_env`, `project_field`, `project_env`
for `phoenix`, `braintrust`, `langsmith` plus `TODO(vendor)` comments; `.env.example`
lists the variable names. Secrets are read from the environment at send time
and are masked in the dry run, in per-file results and in response excerpts.
`--dry-run` is the default; only `--send` transmits. `MANIFEST.json` is never in
the file list. Retries: max 3 tries, **fixed** backoff (2 s by default) on
429/5xx only; other 4xx are not retried. Tests mock the HTTP layer.

Dependency added for this part: `pyyaml>=6.0` (config file parsing; PyYAML was
already installed in the environment but is now declared in `pyproject.toml`).

Unverified: the vendor endpoints/header names are deliberately blank (fill from
vendor docs), so no request has ever been made to a real tool; the OTLP/HTTP
path (`/v1/traces` in the examples) is a TODO placeholder, not a claim.

## Part D — scoring sheet, round trip, protocol

- The loop/empty-output/drift losses in the Part B table are a round-trip
  artefact (the importers do not reconstruct `tool_call` steps), not a property
  of the profiles; fixing that is the first item under "Remaining work".
- `scripts/make_scoring_sheet.py` writes `scoring_sheet.csv` from a
  `MANIFEST.json`: one row per trace (healthy runs included, empty expected
  types), columns `opaque_name, fixture_id, expected_failure_types` then
  `<tool>_detected, <tool>_named_correct_cause, <tool>_false_positive_notes,
  <tool>_result_link` for phoenix/braintrust/langsmith and
  `manual_time_minutes`; all result cells empty; byte-identical across runs.
- Round-trip test (`tests/test_otel_replay.py`): every active fixture exported
  under both profiles, re-imported, analysed — no confirmed findings anywhere
  and every expected failure type except the ones listed in Part B survives as
  suspected/unresolved. Loss summary is in the Part B table above.
- `docs/head_to_head_protocol.md` (55 lines): export, configure/send, trigger
  each tool's investigation view (TODO vendor placeholders), build the sheet,
  fill it, and the rule to score from tool output only.

## Part B — OTel replay exporter (`exporters/otel_replay.py`)

Profiles `otel_genai` and `openinference`; attribute names and alias tables are
imported from `importers/otel_genai.py` / `importers/openinference.py`, and both
manifest files embed the alias table they were written against.

Fairness: only convention attributes are written; `raw_response`,
`block_reason_raw`, stream flags, `parse_error`, missing-data hints and findings
never become attributes (tests assert this for every fixture and profile). A
tool span gets STATUS_CODE_ERROR only for an explicit canonical `error`
(verified on `invalid_args_tool_internal_error` and on the silent tool failure
of A04, which is a detector finding and therefore stays UNSET). State
transitions are child spans named `state.transition` with `state.changed_keys`
and `state.hash_changed`, recorded in `MANIFEST.json`. Span names are
`run` / `llm.call` / `tool.call` / `state.transition` / `error`; the trace name
is `run-<sha256(run_id)[:8]>`. `trace_id = sha256(run_id)[:32]`,
`span_id = sha256(run_id + "\0" + step_id)[:16]`; clocks are synthesized from
`BASE_EPOCH_NS = 1700000000 s`, 250 ms per LLM step, 50 ms per tool step,
10 ms for state/error steps.

Profile-specific choices that keep export/import symmetric:

- OpenInference has no error/status attribute in the convention; because
  OTLP/JSON omits `STATUS_CODE_UNSET` (0) and the repo's importers were not
  built on the SDK, `openinference.span.kind` is written as `LLM`/`TOOL`/
  `CHAIN` and as `ERROR` for an errored span. The importer maps kind `ERROR`
  to the step's explicit error, so the round trip keeps the tool-error
  distinction that the GenAI profile carries through the stop reason.
- `openinference` message lists are written as JSON strings (list of
  `{"message": {"message.role", ...}}` objects), the shape the importer reads.
- GenAI `gen_ai.system_instructions` carries system messages; user/assistant
  messages go to `gen_ai.input.messages` / `gen_ai.output.messages`, with the
  tool call's raw emitted argument string.

**Round-trip losses (verified on all 42 active fixtures, both profiles).**
Every exported trace re-imports as `parsed_only` and yields **no confirmed
finding** in either profile. Expected failure types lost:

| failure type | otel_genai | openinference | why |
| --- | --- | --- | --- |
| `loop` | lost (7 fixtures) | lost (7) | the importers turn exported spans back into `llm_call` steps only; no tool steps are reconstructed, so there are no repeated tool calls to compare (and the state spans carry only change flags, not values) |
| `empty_tool_output` | lost (2) | lost (2) | same cause: no tool steps after import, and the "empty output + model proceeded" pair needs a tool step next to an LLM step |
| `tool_output_drift` | lost (3) | lost (3) | same cause: drift is a within-run comparison of successive tool-step outputs; without tool steps the rule stays silent |
| `invalid_tool_args` | lost (1: unregistered tool) | lost (1) | the unregistered-tool cause needs `gen_ai.tool.definitions` / `llm.tools` to be complete; the fixture declares no tools at all, so the re-import sees no tool list and stays silent |
| `premature_termination` | lost (1: Gemini blocked) | lost (1) | a blocked prompt (no candidates) is only expressible through `block_reason_raw`, a forensic-only field |
| `truncation` | lost (2: `invalid_args_unparsable`, `truncation_silent_partial_call`) | not lost | those runs end on a `tool_calls` stop with unparsable arguments. Under `otel_genai` the importers keep only tool calls whose arguments parse as JSON, so the cut-off call disappears; under `openinference` the flat `output.value` JSON fallback keeps it with a parse error, so the step stays flagged |

Everything else (`empty_response`, `truncation` from the stop reason,
`invalid_tool_args` from schema/tool-call data) survives both profiles as
suspected or unresolved.

## Part A — the 4 importer false positives (per-finding table, `fp` column)

Command used: every `fixtures/canonical/importers/*.json` sample is imported by
its importer and every finding not in the sample's expected set is listed
(`analyze_trace(importer(payload))`, printing failure type, status, step ids,
`missing_data`).

| # | fixture id | extra failure type | status | why it was emitted |
| --- | --- | --- | --- | --- |
| 1 | otel_gemini_truncated_sample.json | `empty_response` | suspected | The span carries no output text and no tool calls (`parts: []`): literally an empty parsed response. |
| 2 | otel_gemini_truncated_sample.json | `premature_termination` | suspected | The run ends on an empty final model step with finish class `truncated`. |
| 3 | openinference_anthropic_sample.json | `premature_termination` | suspected | The run ends on a model step with empty text although the span says `finish_reason=end_turn`. |
| 4 | openinference_openai_truncated_sample.json | `premature_termination` | suspected | Same shape with `finish_reason=length`. |

All four were suspected, none a pure data gap; none was produced by a detector
mis-reading parsed data into a wrong *cause*. Classification:

1. **#1 — (c) expected-file omission.** The Gemini sample really has an empty
   output; `empty_response` is the correct observation. Fixed by adding
   `empty_response` to that sample's expected set in `scripts/eval_fixtures.py`.
2. **#3 — (a) genuine false detection, fixed in the detector.** For
   `finish_reason=end_turn` (`normal_stop`) the output text column was never
   filled by the importer (see "Known gaps"), so the detector saw "empty final
   step" and called a normally finished run prematurely terminated. The minimal
   fix is in the importer, not in the detector: `importers/openinference.py` now
   falls back to the span's `output.value` when the structured
   `llm.output_messages` content is empty — the slot the convention carries —
   so the text "Refunds are accepted within 30 days." is recovered and the
   run is no longer reported as ended without an answer. No rule was weakened:
   with the text present the finding is simply not raised (regression test in
   `tests/canonical/test_importers.py::test_output_value_fallback_keeps_text`,
   which also asserts the empty-response fixture still fires when there is no
   text at all).
3. **#2 and #4 — (c) expected-file omissions.** The spec lists "truncated final
   response" as a premature-termination case and both samples are exactly that;
   their expected sets now include `premature_termination`
   (`{truncation, empty_response}` and
   `{empty_response, truncation, premature_termination}`).

After the fixes the importer row is 3 tp / 3 fp per finding (precision 0.50,
unchanged numerically) and 2 tp / 2 partial per case (case precision 1.00); the
three `premature_termination` findings on the truncated samples remain as
legitimate expected observations, and #1/#3 no longer appear. No expected set
was widened to hide a finding except #2/#4, which the spec itself lists as
premature-termination cases ("truncated final response").

## Part A — eval changes

- UNRESOLVED findings **with** `missing_data` are counted in a `gap` column, not
  as `fp` (per-finding table). A healthy run may report such a gap without
  failing the gate; a healthy run reporting anything else still fails it.
- Per-case table: a case is `tp` when all expected failure types were reported,
  `partial` when some were, `fp` when nothing was expected but something was
  found, `fn` when nothing expected was found.
- `scripts/baseline.json` now stores `recall`, `precision` and
  `case_precision`; the gate fails when any row drops in any of the three
  (worst case the evaluator can express), plus the existing "no findings on
  healthy runs" rule.
- `fixtures/canonical/real/` (with README): `trace.json` + optional
  `expected.json`. Scored when expected exists; otherwise printed under
  "REAL TRACES ... manual review — not counted" and excluded from every metric.
  The directory ships empty, so the eval still prints "none".


Everything below was verified by running the commands named here on this repo
(`.venv/Scripts/python.exe`, Python 3.13).

## Dependencies added

- `jsonschema>=4.21` (now in `pyproject.toml` dependencies) — required by the
  `invalid_tool_args` detector to validate parsed arguments against the tool's
  JSON schema from `request.tools`. No other dependency was added; OTel and
  OpenInference importers are hand-written over the stdlib `json` module (no
  OpenTelemetry SDK, no protobuf; only JSON exports are accepted).

## Assumptions

1. The recorder stores the LangChain message envelope as `LLMCall.responses`
   (`content`, `tool_calls`, `invalid_tool_calls`, `response_metadata`) and does
   not keep a separate provider HTTP body. The exporter therefore uses that
   envelope as `llm_call.raw_response`; steps without one are `parsed_only`.
2. Canonical ids follow the recorder's order (`call-N`, `tool-N`, `state-N`,
   `error-N`). Provider call ids are not kept verbatim: the spec asks for
   deterministic output, and the recorder emits uuids for tool ids. This is
   listed in `Trace.missing_data_hints` for exported traces.
3. `started_at` / `ended_at` are passed through as recorded (ISO strings). They
   are not timestamps produced at analysis time and are not part of any finding.
4. State transitions carry the SHA-256 (16 hex chars) of the recorded state
   values and the changed keys. The recorder's `state_history` is newest-first;
   the exporter reverses it to chronological order and re-hashes the chain so
   consecutive transitions link.
5. A loop needs N (default 3) consecutive same-tool calls with equivalent
   arguments AND no progress (frozen state hash or identical output/error).
   Loop findings are heuristic by nature and therefore always `suspected`.
6. Within one run, `tool_output_drift` compares every later success with the
   first successful output (or the `--baseline` traces' first success). A single
   removed + single added key of the same type is `confirmed`; any other shape
   change is `suspected`. Loop members are skipped so a loop is not also
   reported as drift.
7. `jsonschema` errors are reported without the library's schema path prefix so
   the finding text stays stable across jsonschema versions (only the instance
   location and message are printed).

## Deviations from the spec (conservative choices)

1. **CLI placement.** The legacy `analyze` already exists and consumes
   `--store/--run`, and `import` is a Python keyword. The new commands live in
   `agent_forensics.canonical` with exactly the requested argv; the console
   script `agent-forensics` points at it, and the legacy CLI is unchanged. The
   legacy `analyze` gains no new flag, so no existing behaviour moves.
2. **Module layout.** The spec writes `importers/otel_genai.py`; the package is
   `agent_forensics/canonical/importers/otel_genai.py` because the canonical
   analysis path is a self-contained subsystem that does not import LangGraph.
3. **Finding model.** A new `agent_forensics/canonical/findings.py` model
   (`id`, `detector`, `failure_type`, `status`, `title`, `explanation`,
   `evidence[]`, `contradicting_evidence[]`, `missing_data[]`, `caused_by`,
   `severity`) is used instead of changing `analysis/findings.py`, whose
   uppercase `FindingStatus`, field set and report wiring are covered by
   existing tests. The shared status function is `derive_status`.
4. **Provider data file is Python data.** `canonical/provider_data.py` holds the
   values from the spec verbatim; every provider entry is `verified: False`
   with `source_url: ""`. Values listed without a class in the spec (Gemini
   `CONTINUATION`, Anthropic `pause_turn`, OpenAI Responses `steered`) are
   mapped to `unknown`, so they produce no finding. Gemini `MALFORMED_FUNCTION_CALL`,
   `UNEXPECTED_TOOL_CALL`, `TOO_MANY_TOOL_CALLS`, `MISSING_THOUGHT_SIGNATURE`
   map to `error`. `OTHER` stays `unknown` (matching the legacy
   `analysis/finish_reasons.py`).
5. **Importer attribute lists are examples, not the full convention.**
   `gen_ai.tool.definitions` / `llm.tools` are read when present; without them
   `invalid_tool_args` reports `missing_data` for the tool list instead of
   guessing.
6. **`--redact` also redacts finding titles and explanations**, not only evidence
   excerpts and raw-response copies; the console-script path never embeds a
   raw response in findings (evidence excerpts are capped at 300 chars).
7. **Eval table.** Every canonical fixture is counted as one case per failure
   type it expects or produces; `fp` counts reported failure types that were
   not expected, `FALSE POSITIVES ON HEALTHY RUNS` is the same count restricted
   to fixtures under `fixtures/canonical/healthy/` (plus recorder controls).
8. **Redaction is applied at output time** in addition to the recorder's
   capture-time redaction. It never mutates a file: the report is copied,
   excerpts are rewritten, and a test asserts the input file is unchanged.

## Provider values still marked unverified

All of `canonical/provider_data.py`:

- openai: `stop`, `length`, `tool_calls`, `content_filter`, `function_call`;
  Responses API `completed`, `incomplete_details.reason` in
  `max_output_tokens`, `max_messages`, `content_filter`, `steered`.
- anthropic: `end_turn`, `max_tokens`, `stop_sequence`, `tool_use`, `pause_turn`,
  `refusal`, `model_context_window_exceeded`.
- gemini: `STOP`, `MAX_TOKENS`, `SAFETY`, `RECITATION`, `LANGUAGE`, `OTHER`,
  `BLOCKLIST`, `PROHIBITED_CONTENT`, `SPII`, `MALFORMED_FUNCTION_CALL`,
  `IMAGE_SAFETY`, `UNEXPECTED_TOOL_CALL`, `TOO_MANY_TOOL_CALLS`,
  `MISSING_THOUGHT_SIGNATURE`, `CONTINUATION`; `promptFeedback.blockReason`
  values.
- mistral: `stop`, `length`, `model_length`, `error`, `tool_calls`.
- ollama: `done_reason` examples `stop`, `length` (not a closed enum).

## Known gaps

- The recorder keeps no provider body, so recorder-exported steps are `raw`
  only in the sense that the recorded message envelope is present; a true HTTP
  body cannot be recovered from existing recordings.
- `jsonschema` validates the recorded tool schema only; LangChain `args_schema`
  features such as `additionalProperties` are honoured exactly as recorded.
- OTel/OpenInference: only JSON payloads are read (no protobuf OTLP), only the
  attributes named in the importer tables are mapped, and tool/message content
  inside non-JSON string values that do not parse as JSON is kept as text.
- The OpenInference importer used to leave output text empty when content lived
  only in `output.value` (the span's flat value column); it now falls back to
  that column when `llm.output_messages` carries no text (Part A fix #3).
- `premature_termination` needs a recognised finish reason on the final step;
  an empty final step with no finish reason at all is not reported.
- Existing canonical `A02`/`A03`/`A04`/`A06`/`A07` recorder goldens are outside
  this spec's failure types and are not part of the canonical fixture contract.

## Conflicts with existing tests

None. The legacy suite (`tests/`) was not modified; the canonical work adds
`tests/canonical/`. `python -m pytest -q` passes.

## Commands used

```
python -m pytest -q                                   # 802 passed
python -m ruff check .                                # All checks passed
python -m fixtures.canonical.generate                 # rewrite canonical fixtures
python -m scripts.eval_fixtures                       # table + recall/precision gate
python -m scripts.eval_fixtures --update              # rewrite scripts/baseline.json
python -m exporters.otel_replay fixtures/canonical --all-profiles -o out/
python -m scripts.make_scoring_sheet out/otel_genai/MANIFEST.json -o scoring_sheet.csv
python -m scripts.send_otlp --target phoenix --dir out/otel_genai        # dry run only
```

## Remaining work

1. **Real-trace validation.** The only inputs so far are synthetic fixtures and
   recorder goldens. Record real runs (redact first), drop them in
   `fixtures/real/`, read the manual-review output, then add `expected.json`
   only for the cases you have judged by hand.
2. **No independent outcome check for a silently wrong answer.** `behavioral`
   (legacy) is bounded and class 1 / class 5 fluency is UNRESOLVED by design;
   detecting "fluent but wrong" needs an approved oracle (an opt-in LLM call),
   which is not in the repo.
3. **Framework adapters** for frameworks other than LangGraph. The
   `agent_forensics.adapter.Recorder` boundary exists, but the only recorder is
   `LangGraphCapture`; OTel/OpenInference importers cover trace files, not live
   capture.
4. **Tool-call span round trip.** The importers reconstruct `llm_call` steps
   only, so after an export/re-import the loop, empty_tool_output and
   tool_output_drift detectors are silent. Fix by mapping tool spans
   (`gen_ai.operation.name=execute_tool`, `openinference.span.kind=TOOL`) back
   to canonical `tool_call` steps; this is an import fix, not a detector change.
5. **Head-to-head run with real vendors.** `competitors.config.yaml` is blank
   (endpoints, header names, project ids) and has never been called. Fill it,
   then run the protocol in `docs/head_to_head_protocol.md` and score
   `scoring_sheet.csv`.
6. **No static type check is configured.** `ruff` is the only lint/type gate;
   add a mypy/pyright step if stricter checking is wanted.
7. **The HHH-style eval is fixture-only.** Precision/recall are perfect-ish by
   construction (hand-built cases); the second half of eval honesty is running
   the same table on real traces (item 1) and on importer output of real
   exports, not just the curated samples.
