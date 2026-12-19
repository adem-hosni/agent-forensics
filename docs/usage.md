# Using whyfailed

This is the practical guide: the day-one workflow, the three ways to get a
trace, the commands and every option. For what the detectors check, see
[detectors.md](detectors.md); for the report fields, see
[report-format.md](report-format.md); for how the package is put together, see
[architecture.md](architecture.md).

## Installation

```bash
pip install whyfailed                 # core: the CLI + 7 detectors (pydantic, jsonschema)
pip install "whyfailed[langgraph]"    # + LangGraphCapture (needs Python 3.11+)
pip install "whyfailed[store]"        # + SQLAlchemy (legacy stored-run pipeline)
pip install "whyfailed[test]"         # everything needed to run the test suite
```

The PyPI distribution, the CLI command and the import package are all named
`whyfailed`. The core install never pulls LangGraph, SQLAlchemy or any LLM SDK.

## What you need: a trace

`whyfailed` does not call your agent; it analyses a trace you already have.
There are three ways to get one, all of which end in the same canonical format
(`trace_schema_version: "1"`):

| You have | How to get the trace | Findings can be |
| --- | --- | --- |
| a LangGraph graph (Python) | `pip install "whyfailed[langgraph]"`, then `LangGraphCapture(graph).invoke(...)` and `export_json()` or `export_recorder_trace(...)` | `confirmed` (if the raw provider body was recorded) |
| OTel GenAI spans (JSON) / OpenInference spans (JSON) | `whyfailed import otel spans.json -o trace.json` or `whyfailed import openinference spans.json -o trace.json` | usually at most `suspected`: an imported LLM step is `parsed_only` unless the span also carries the raw provider body (`gen_ai.raw_response` / `raw.response` for OTel; `raw.response` for OpenInference) |
| a trace you built yourself | write a canonical trace JSON (schema below), or export one from a recorder `run.json` | `confirmed` only for steps you mark `capture_level: "raw"` |

A trace is a JSON object with `trace_schema_version: "1"`, a `run_id`, and an
ordered `steps` list. Every field a detector needs is optional: missing data
downgrades a finding to `suspected`/`unresolved`, never a crash. See
[canonical trace](trace-format.md) for every step type and field, with an
annotated minimal example.

## 30-second demo (the shipped examples)

```bash
pip install whyfailed
git clone https://github.com/adem-hosni/whyfailed.git && cd whyfailed
whyfailed analyze examples/refund_trace.json
```

`examples/refund_trace.json` is a LangGraph recorder trace where the model was
cut off at `max_tokens` in the middle of an `issue_refund` call and the agent
still completed. The output is the block at the top of the [README](../README.md)
and the full text in [sample-output.txt](sample-output.txt).

Try your own trace the same way: `whyfailed analyze trace.json`, then
`whyfailed analyze trace.json --format md` for a readable report,
`--format json -o report.json` for the machine-readable one, or `--strict` to
make any finding fail the command (exit `1`) in CI.

The second example shows the baseline flag: the same tool returns `state` on
the first call and `status` on the second.

```bash
whyfailed analyze examples/tool_drift_trace.json
#   findings: 0 total (the run's first output is its own reference)
whyfailed analyze examples/tool_drift_trace.json --baseline examples/baselines
#   findings: 1 total, 1 confirmed: tool_output_drift (get_order: renamed_key)
```

`examples/baselines/get_order_trace.json` is the known-good run to compare
against. `examples/generate_examples.py` regenerates both example traces from
the committed fixtures; nothing is hand-written.

## Path 1: LangGraph

Run your graph inside `LangGraphCapture` instead of calling it directly. The
capture records prompts, raw LLM responses, tool I/O, state history and
errors.

```python
# pip install "whyfailed[langgraph]"
from whyfailed import LangGraphCapture
from whyfailed.canonical import analyze_trace, export_recorder_trace, render_text

capture = LangGraphCapture(graph)                    # graph: any compiled LangGraph graph
trace = capture.invoke({"messages": [{"role": "user", "content": "issue a refund for O-1"}]})
report = analyze_trace(export_recorder_trace(trace))
print(render_text(report))
```

Or keep the recorder's JSON and analyse it later from the shell:

```python
capture = LangGraphCapture(graph)
capture.invoke({"messages": [{"role": "user", "content": "..."}]})
capture.export_json("run.json")
```

```bash
whyfailed analyze run.json      # a recorder JSON is exported and analysed on the fly
whyfailed redact run.json -o run.redacted.json
```

Options on `LangGraphCapture`: `checkpointer_config` (state history),
`raise_on_error=False` (return the partial trace instead of re-raising),
`redact=True` / `max_payload_chars=N` (scrub or cap payloads at capture time),
`bound_tools=[...]` (when tools are bound outside a ToolNode, so
`invalid_tool_args` can check "unregistered tool" and "schema violation"),
`on_partial=callback` (persist a partial trace when the run raises), and the
async `ainvoke` / `astream` variants. Full list:
[recorder options](legacy-pipeline.md#capture-and-persist-a-run).

Async graphs: `await capture.ainvoke(input, config=...)`.

## Path 2: OpenTelemetry and OpenInference

Export spans as JSON and import them; the importer produces a canonical trace
whose steps are marked `parsed_only`.

```bash
whyfailed import otel spans.json -o trace.json            # OTel GenAI conventions
whyfailed import openinference spans.json -o trace.json   # Arize OpenInference conventions
whyfailed analyze trace.json                               # --format text|md|json, --redact, ...
```

Real example on the shipped sample (`fixtures/canonical/importers/`):

```text
$ whyfailed import openinference fixtures/canonical/importers/openinference_openai_truncated_sample.json -o trace.json
$ whyfailed analyze trace.json
run trace-818a343a
findings: 1 total, 0 confirmed, 1 suspected, 0 unresolved

ROOT CAUSES
  1. [suspected] Model output truncated  (severity medium, id truncation:da11b4b79e)
     LLM step call-0 was cut off (finish_reason='length').
     + call-0 llm_call.finish_reason_raw: length
```

Imported spans do not contain the raw provider body, so findings on them are
`suspected`, never `confirmed` — that is the status rule, not an importer bug.
If you need `confirmed`, record the run with the LangGraph recorder or fill
`raw_response` yourself and set `capture_level: "raw"`.

## Path 3: Your own trace

When neither importer fits, build the canonical trace JSON directly (schema:
[trace-format.md](trace-format.md)) and validate it before analysing:

```bash
whyfailed validate trace.json
whyfailed analyze trace.json
```

`validate` prints every problem as `path: message` and exits `1` when the
trace is invalid. Fields you cannot record simply stay absent; leave
`capture_level` at its default (`partial`) or set `parsed_only` when you only
have parsed data.

## Python API (no shell)

```python
from whyfailed.canonical import analyze_trace, load_trace, render_text, render_markdown

trace = load_trace("trace.json")
report = analyze_trace(trace)                    # AnalysisReport
print(render_text(report))
print(render_markdown(report))
```

`analyze_trace` accepts `baselines=[...]` (list of `Trace`) and
`config=DetectorConfig(loop_threshold=3)`. The report is a Pydantic model:
`report.summary`, `report.root_causes`, `report.findings`, `report.confirmed`,
`report.suspected`, `report.unresolved`, `report.capture_quality`;
`report.canonical_json()` is the same JSON as `--format json`. Fields:
[report-format.md](report-format.md).

To turn a recorder trace into a canonical one without the CLI:

```python
from whyfailed.canonical import export_recorder_trace
canonical = export_recorder_trace(recorder_trace_or_dict)
```

## Command reference

`whyfailed --help` lists the commands; every subcommand's `--help` ends with
examples. Exit codes: `0` analysed or valid, `1` invalid trace (or `--strict`
and a finding), `2` usage error or unreadable input.

### `whyfailed analyze TARGET`

Runs the seven canonical detectors on a canonical `trace.json`, a recorder
`run.json`, or every `trace.json` under a directory.

| Option | Meaning |
| --- | --- |
| `--format text\|md\|json` | report format (default `text`) |
| `--baseline DIR` | directory of baseline traces to compare tool outputs against (used by `tool_output_drift`) |
| `--loop-threshold N` | identical consecutive tool calls that make a loop (default `3`) |
| `--strict` | exit `1` when any finding is reported (CI gate) |
| `-o FILE` / `--out FILE` | write the report to a file instead of stdout |
| `--redact` | replace secrets in the report with stable placeholders (`<EMAIL_1>`, ...) |
| `--redaction-config FILE` | JSON `{"extra_patterns": ["<regex>", ...]}` for your own patterns |

A directory with several traces and `--format json` produces
`{"reports": [...]}`. A bad `--baseline` path is skipped with a warning and
the analysis continues.

### `whyfailed import otel|openinference FILE [-o OUT]`

Convert OTel GenAI or OpenInference JSON spans into a canonical trace (stdout
or `-o`). Imported steps are `parsed_only`.

### `whyfailed validate FILE`

Validate a canonical trace; path-based errors; exit `1` on any error.

### `whyfailed redact TARGET [-o OUT] [--redaction-config FILE]`

Write a redacted copy of a trace (secrets -> placeholders, same rules as
`analyze --redact`: emails, JWTs, URL credentials, bearer tokens, AWS/OpenAI/
Anthropic/Google keys, long hex/base64 blobs, long digit runs). The input is
never modified. `-o FILE` writes one trace; `-o DIR/` (or a directory target)
writes one `<name>.trace.json` per trace. Only generic patterns are known —
review the copy for names, order ids and other domain data by hand before
sharing it.

```bash
whyfailed redact trace.json -o trace.redacted.json
whyfailed validate trace.redacted.json
```

### Reading a report

- `ROOT CAUSES` — the findings no other finding blames, ranked. Each has a
  status, severity, deterministic id, an explanation, and `+` evidence lines
  of the form `step field_path: excerpt` (e.g. `call-1 llm_call.finish_reason_raw: length`).
  `-` lines are contradicting evidence; `-> id [status] title` are downstream
  consequences of that root.
- `CONFIRMED` / `SUSPECTED` / `UNRESOLVED` — the same findings bucketed by
  status; `none` when empty. Unresolved findings print the exact
  `missing: ...` fields.
- `CAPTURE QUALITY` — how many steps are `raw`, `parsed_only`, `partial`, and
  run-level `missing: ...` hints (what the recorder did not keep).

Statuses in one line each: `confirmed` = evidence from a raw provider step, by
a non-heuristic rule, no contradicting evidence; `suspected` = parsed/partial
data, a heuristic rule, or contradicting evidence; `unresolved` = the data
needed to decide was not recorded. Rules: [detectors.md](detectors.md#status-derivation-canonicalfindingspy-derive_status).

## Using it in CI

`--strict` makes the analysis a gate: exit `1` as soon as any finding is
reported. `--format json -o report.json` keeps a machine-readable copy.

```bash
whyfailed analyze run.json --format json -o report.json --strict
```

## Extras and the legacy pipeline

The `[store]` extra and `python -m whyfailed.cli <ingest|list|show|analyze|report|
prompt-diff|profiles|diff|case>` are the older stored-run pipeline: SQLite
storage, baseline runs, nine more detectors, replayable regression cases and
the faultlab benchmark. Everything the README describes uses the canonical
`whyfailed` CLI; see [legacy-pipeline.md](legacy-pipeline.md) if you need
store-backed baselines, the extra detectors or the benchmark.

## Troubleshooting

| Symptom | Cause / fix |
| --- | --- |
| `ModuleNotFoundError: No module named 'whyfailed'` | you ran with a different Python than the one `pip install whyfailed` used; use `python -m pip install whyfailed` or the venv's interpreter |
| `ImportError: ... needs the 'langgraph' extra` | `pip install "whyfailed[langgraph]"` (Python 3.11+ for the recorder) |
| `...: not valid JSON (Expecting value line 1 column 1)` | the file is empty or not JSON; run `whyfailed validate trace.json` for schema errors |
| findings are all `suspected` on imported spans | expected: `parsed_only` steps cannot produce `confirmed` findings |
| `tool_output_drift` found nothing on one run | without `--baseline`, the run's first output is its own reference; pass `--baseline DIR` |
| a fluent but wrong answer is `unresolved` | by design: judging correctness needs an oracle (an opt-in LLM call) which whyfailed does not make |
