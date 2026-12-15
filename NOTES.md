# NOTES — canonical trace format, detectors, importers, CLI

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
- `premature_termination` needs a recognised finish reason on the final step;
  an empty final step with no finish reason at all is not reported.
- Existing canonical `A02`/`A03`/`A04`/`A06`/`A07` recorder goldens are outside
  this spec's failure types and are not part of the canonical fixture contract.

## Conflicts with existing tests

None. The legacy suite (`tests/`) was not modified; the canonical work adds
`tests/canonical/`. `python -m pytest -q` passes.

## Commands used

```
python -m pytest -q                                   # 529 passed
python -m ruff check .                                # All checks passed
python -m fixtures.canonical.generate                 # rewrite canonical fixtures
python -m scripts.eval_fixtures                       # table + baseline gate
```
