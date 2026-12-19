# Head-to-head replay for competitor tools

A fair comparison method between `agent-forensics` and observability tools:
export the same canonical traces as OTLP/JSON spans under either semantic
convention, hand them to another tool, and score what *that* tool can find.
The step-by-step scoring protocol is in
[head_to_head_protocol.md](head_to_head_protocol.md).

> These scripts live in the repository (`scripts/`, `exporters/`) and are run
> from a checkout; they are not part of the installed package. They need the
> core install; `scripts/send_otlp.py` also needs `pyyaml` (`[benchmark]`).

```bash
python -m exporters.otel_replay fixtures/canonical --all-profiles -o out/
#   out/otel_genai/*.otlp.json, out/openinference/*.otlp.json
#   out/<profile>/MANIFEST.json   (fixture ids + expected types; never send it)
#   out/export_report.md          (fields the convention cannot carry)

python -m scripts.send_otlp --target phoenix --dir out/otel_genai          # dry run
python -m scripts.send_otlp --target phoenix --dir out/otel_genai --send   # transmit

python -m scripts.make_scoring_sheet out/otel_genai/MANIFEST.json -o scoring_sheet.csv
```

Endpoints and header names live in `competitors.config.yaml` (empty, with TODOs)
and the secrets are read from environment variables (see `.env.example`).

## Scripts

| Script | What it does |
| --- | --- |
| `python -m scripts.eval_fixtures [--update] [--quiet] [--json]` | Evaluate the canonical detectors against `fixtures/canonical`; per-finding and per-case tables; writes/checks `scripts/baseline.json` |
| `python -m exporters.otel_replay <fixture-or-dir> --all-profiles -o out/` | OTLP/JSON replay export (`otel_genai`, `openinference`) + `MANIFEST.json` + `export_report.md` |
| `python -m scripts.send_otlp --target phoenix --dir out/otel_genai [--send]` | Dry-run (default) or send the export with endpoints from `competitors.config.yaml` |
| `python -m scripts.make_scoring_sheet out/otel_genai/MANIFEST.json -o scoring_sheet.csv [--profile P] [--since TEXT]` | Empty scoring sheet for the head-to-head (optional row filters) |

## OTel replay exporter (`exporters/otel_replay.py`)

Two profiles, each written against the attribute names and alias tables the
matching importer already reads, so export and import stay symmetric:

- `otel_genai` — OpenTelemetry GenAI conventions (`importers/otel_genai.py`)
- `openinference` — Arize OpenInference conventions (`importers/openinference.py`)

Fairness rules the exporter enforces:

- only fields the profile's convention carries are written; forensic-only fields
  (`raw_response`, `block_reason_raw`, stream flags, parse errors, missing-data
  hints, findings) never become an attribute;
- a convention slot that exists is filled from canonical data: finish reason,
  the raw emitted tool-argument string, tool output, an explicit error on a tool
  span (span status ERROR), token usage;
- state transitions have no convention slot: they become plain child spans with
  `state.changed_keys` / `state.hash_changed`, recorded in the manifest;
- neutral names only (`llm.call`, `tool.call`, `state.transition`) and an opaque
  `run-<first 8 hex of sha256(run_id)>` trace name, so a tool cannot read the
  answer from a label;
- one root span per run, child spans in step order, `parentSpanId` from the
  canonical `parent_id`;
- deterministic ids and timestamps: `trace_id = sha256(run_id)[:32]`,
  `span_id = sha256(span_key)[:16]`, clocks synthesized from fixed constants
  (`BASE_EPOCH_NS = 1700000000 s`, 250 ms per LLM step, 50 ms per tool step,
  10 ms per state/error step).

Profile-specific choices that keep export/import symmetric:

- OpenInference has no error/status attribute in the convention; because
  OTLP/JSON omits `STATUS_CODE_UNSET` (0) and the repository's importers were
  not built on the SDK, `openinference.span.kind` is written as `LLM`/`TOOL`/
  `CHAIN` and as `ERROR` for an errored span. The importer maps kind `ERROR` to
  the step's explicit error.
- OpenInference message lists are written as JSON strings (list of
  `{"message": {"message.role", ...}}` objects), the shape the importer reads.
- GenAI `gen_ai.system_instructions` carries system messages; user/assistant
  messages go to `gen_ai.input.messages` / `gen_ai.output.messages`, with the
  tool call's raw emitted argument string.
- A tool span gets `STATUS_CODE_ERROR` only for an explicit canonical `error`;
  a detector finding such as silent tool drift stays `UNSET`.

## Sender (`scripts/send_otlp.py`)

Written, never executed against a real endpoint by the repository.
`competitors.config.yaml` ships with **empty** `url`, `headers`, `secret_env`,
`project_field`, `project_env` for `phoenix`, `braintrust`, `langsmith` plus
`TODO(vendor)` comments; `.env.example` lists the variable names. Secrets are
read from the environment at send time and are masked in the dry run, in
per-file results and in response excerpts. `--dry-run` is the default; only
`--send` transmits. `MANIFEST.json` is never in the file list. Retries: max 3
tries, fixed backoff (2 s by default) on 429/5xx only; other 4xx are not retried.
Tests mock the HTTP layer.

Unverified: the vendor endpoints and header names are deliberately blank (fill
from vendor docs), so no request has ever been made to a real tool.

## Scoring sheet (`scripts/make_scoring_sheet.py`)

Writes `scoring_sheet.csv` from a `MANIFEST.json`: one row per trace (healthy
runs included, empty expected types). Columns: `opaque_name`, `fixture_id`,
`expected_failure_types`, then, per tool (phoenix, braintrust, langsmith),
`<tool>_detected` (yes / partial / no), `<tool>_named_correct_cause` (yes / no),
`<tool>_false_positive_notes`, `<tool>_result_link`, and `manual_time_minutes`.
Every result cell starts empty; rows are sorted and line endings fixed, so the
CSV is byte-identical across runs. Row filters `--profile` and `--since <text>`
never change the columns.

## Round-trip status (verified in `tests/test_otel_replay.py`)

Every active fixture exported under both profiles re-imports as `parsed_only`
and yields **no confirmed finding** in either profile. Tool-executing spans
(`gen_ai.operation.name=execute_tool`, `openinference.span.kind=TOOL` or
`ERROR` with a tool slot) re-import as canonical `tool_call` steps, so the
loop, `empty_tool_output`, drift and unregistered-tool causes survive the round
trip as suspected or unresolved. Re-run the evidence with:

```bash
python -m pytest -q tests/test_otel_replay.py tests/test_send_otlp.py tests/test_head_to_head.py
```
