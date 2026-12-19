# Troubleshooting

## "whyfailed found nothing" / an empty or clean report

- `clean: 0 findings, 0 confirmed, 0 suspected, 0 unresolved ... This is not
  proof the answer was correct.` is the normal output for a healthy run. The
  detectors check the seven failure types in [detectors.md](detectors.md); a
  fluent but wrong answer is `unresolved` by design.
- Run `whyfailed explain <failure_type>` to see what would have fired, and check
  the `CAPTURE QUALITY` section of the report: `parsed_only` steps can never
  produce `confirmed` findings, and `missing: ...` hints list what the capture
  did not keep.
- `tool_output_drift` needs two outputs for the same tool (or a `--baseline`
  directory): on a run with one output per tool nothing is compared unless you
  pass `--baseline`.
- A loop is only detected when calls are **consecutive** (`--loop-threshold N`,
  default 3); an interleaved A,B,A,B pattern is not a loop.
- If a real failure is missed, open the "Failed to detect" issue with a
  redacted trace (see [CONTRIBUTING.md](../CONTRIBUTING.md)).

## "unrecognized format"

```
x.json: unrecognized format. Tried: canonical trace (trace_schema_version: "1"), LangGraph recorder
run.json (llm_calls), OTel GenAI spans (gen_ai.* attributes), OpenInference spans (llm.* attributes).
Supported formats: ... Run `whyfailed formats` for one example of each. (no known top-level keys ...)
```

- `whyfailed formats` lists the four formats with one example each.
- A canonical trace needs `"trace_schema_version": "1"` and a `steps` list; the
  simplest valid shape is in [trace-format.md](trace-format.md).
- An OTel export must be the OTLP JSON (`resourceSpans` ...) or a list/`spans`
  list of spans carrying `gen_ai.*` attributes; OpenInference likewise with
  `llm.*` attributes.
- `whyfailed validate trace.json` names the exact path of a schema error in a
  canonical trace; `whyfailed import otel|openinference spans.json -o trace.json`
  converts spans explicitly.
- The parenthetical at the end says what was seen (wrong top-level keys, a
  non-object JSON, a list without span attributes, ...).

## "not valid JSON" / "file not found"

One-line messages on stderr (`bad.json: not valid JSON (Expecting ',' delimiter
(line 1, column 12))`, `nope.json: file not found`) with exit code `2`; no
traceback is shown. Re-run the same command with `--debug` (any subcommand) to
see the Python traceback.

## "no saved runs under .whyfailed/runs/ yet"

`whyfailed last` reads `.whyfailed/runs/*.json` (the directory is relative to the
current working directory, or `--runs-dir DIR`, or the `WHYFAILED_RUNS_DIR`
environment variable). A run is saved by `whyfailed.watch(graph).invoke(...)`
(needs `pip install "whyfailed[langgraph]"`). Without that, run `whyfailed
<file>` on a trace directly.

## Async errors in notebooks / "cannot run the event loop"

`whyfailed.watch(graph).invoke(...)` is synchronous. Inside a running event loop
(a Jupyter cell, an `async def`, an asyncio test) a new loop cannot run: the
wrapper emits a `RuntimeWarning`, runs the graph **uncaptured** (no saved run)
and returns the graph's result. Use `await wrapped.ainvoke(...)` in async code.
The same applies to `LangGraphCapture.invoke` (it calls `anyio.run`).

## "This needs the langgraph extra"

The core install (`pip install whyfailed`) contains the CLI, the seven
detectors and the importers — no LangGraph, no SQLAlchemy. Accessing
`whyfailed.LangGraphCapture` or calling `watch(graph).invoke(...)` needs:

```bash
pip install "whyfailed[langgraph]"
```

`whyfailed[store]` adds SQLAlchemy for the legacy stored-run pipeline
(`python -m whyfailed.cli ...`), `whyfailed[all]` adds everything optional, and
`whyfailed[test]` adds the test tools. All of them are lazy: importing
`whyfailed` or running `analyze`/`demo`/`explain`/`formats`/`import` never
pulls an optional dependency.

## `ModuleNotFoundError: No module named 'whyfailed'`

You are running a different Python than the one `pip install whyfailed` used.
Use `python -m pip install whyfailed` with the same interpreter, or the venv's
`python`/`whyfailed`. `python -m whyfailed ...` behaves the same as the
`whyfailed` console script.

## Findings are all `suspected` on OTel / OpenInference imports

Imported LLM steps are `parsed_only` (no raw provider body), so the status rule
caps them at `suspected`. If the span carries the raw provider body
(`gen_ai.raw_response` / `raw.response` for OTel, `raw.response` for
OpenInference), the step is `raw` and findings can be `confirmed`. To get
`confirmed` reliably, record the run with `whyfailed.watch(graph)`.

## "Report exit codes" in the legacy pipeline

`python -m whyfailed.cli report --fail-on confirmed|suspected|none` returns 1
depending on `--fail-on`; the canonical CLI uses `--strict` (exit 1 on any
finding). See [cli.md](cli.md#exit-codes) and [legacy-pipeline.md](legacy-pipeline.md).

## Example report differs from `docs/sample-output.txt`

The run title is `trace-<sha256(run_id|path)[:8]>`: the same file at the same
path always prints the same title; a copied file or stdin (`<stdin>`) gets a
different digest. The findings themselves are identical.

## Colors are missing / ANSI codes in logs

Color is only on when stdout is a TTY. `NO_COLOR` (any non-empty value) and
`TERM=dumb` disable it; `--no-color` disables it always; `--color` forces it on
for a TTY or with `FORCE_COLOR=1`. Piped output is never colored.
