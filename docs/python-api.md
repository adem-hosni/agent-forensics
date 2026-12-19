# Python API

Two layers, both importable from the installed package.

- **Simple API** — `whyfailed.analyze`, `whyfailed.check`, `whyfailed.watch`, the
  `Report` object, `WhyFailedError`. Start here; it auto-detects the input
  format exactly like the CLI.
- **Advanced API** — the original module paths, unchanged: `whyfailed.canonical`
  (`load_trace`, `analyze_trace`, `render_text`, `render_markdown`,
  `export_recorder_trace`, `validate_trace`, the importers), `whyfailed.capture`
  (`LangGraphCapture`), `whyfailed.events` (`WorkflowTrace`), `whyfailed.analysis`,
  `whyfailed.report`, `whyfailed.storage`.

The package ships `py.typed`; the simple API is fully typed.

## `whyfailed.analyze(source, **options) -> Report`

`source` can be:

| Source | Example |
| --- | --- |
| a path (`str` or `Path`) to a trace file | `analyze("trace.json")`, `analyze(Path("runs/r.json"))` |
| `"-"` to read stdin | `analyze("-")` |
| a JSON string | `analyze(open("t.json").read())` |
| a `dict` or `list` | `analyze(json.loads(payload))` (canonical, recorder, OTel, OpenInference) |
| a canonical `Trace` | `analyze(load_trace("trace.json"))` |
| a recorder `WorkflowTrace` | `analyze(capture.trace)` |

The format is auto-detected; the same rules as the CLI:

| `report.detected_format` | recognised by |
| --- | --- |
| `canonical` | `trace_schema_version: "1"` + `steps` |
| `recorder` | `llm_calls` (no `trace_schema_version`) |
| `otel` | `resourceSpans` / `spans` with `gen_ai.*` attributes |
| `openinference` | spans with `llm.*` attributes |

Options (keyword-only):

| Option | Default | Meaning |
| --- | --- | --- |
| `baselines` | `None` | list of sources (any kind above) used as known-good runs for `tool_output_drift` |
| `baseline_dir` | `None` | directory of baseline traces (same role, loaded from disk) |
| `loop_threshold` | `3` | consecutive equivalent tool calls that make a loop |
| `config` | `None` | a `whyfailed.canonical.DetectorConfig` for every threshold (cannot be combined with `loop_threshold`) |
| `baselines_for` | `None` | alias of `baselines` |

```python
import whyfailed

report = whyfailed.analyze("trace.json")
report = whyfailed.analyze("run.json", baseline_dir="baselines/")
report = whyfailed.analyze("spans.json")              # OTel or OpenInference, auto-detected
```

Errors: `FileNotFoundError` (missing path), `ValueError` (`not valid JSON`,
`invalid canonical trace: <path: message>`, or the message of
`whyfailed.UnrecognizedFormatError` for an unknown format), `IsADirectoryError`
for a directory (use the CLI for directories), `TypeError` for an unsupported
source type.

## `Report`

A thin wrapper over `whyfailed.canonical.report.AnalysisReport` (available as
`report.analysis`).

| Member | Meaning |
| --- | --- |
| `.ok` | `True` when there are no findings at all |
| `.root_causes` | findings no other finding blames, ranked |
| `.confirmed` / `.suspected` / `.unresolved` | findings bucketed by status |
| `.findings` | every finding, ranked |
| `.summary` | `{"total", "confirmed", "suspected", "unresolved"}` |
| `.run_id`, `.detected_format`, `.capture_quality` | as named |
| `str(report)` | text report (no color), first line `run <id>`, second line the summary or clean line |
| `.to_text(color=None)` | text report; pass `color=False` explicitly |
| `.to_markdown()` | markdown report |
| `.to_json()` | canonical JSON (same as `--format json`) |
| `_repr_markdown_()` | Jupyter renders the markdown view |
| `.raise_if(level="confirmed")` | raises `WhyFailedError` (with `.report`) when a finding at `level` or a more certain one exists; returns the report otherwise |

Levels for `.raise_if` / `check(fail_on=...)`:

| `level` | fails when |
| --- | --- |
| `"confirmed"` (default; alias `"high"`, `"any"`) | any finding exists |
| `"suspected"` (alias `"medium"`) | a suspected or unresolved finding exists |
| `"unresolved"` (alias `"low"`) | an unresolved finding exists |

"confirmed" is the top of the confidence scale, so it is the strictest level:
a confirmed, suspected or unresolved finding all fail it. See
[report-format.md](report-format.md) for the status rules.

## `whyfailed.check(source, fail_on="confirmed", **options) -> Report`

`analyze` + `raise_if`, for tests and CI:

```python
import whyfailed

whyfailed.check("trace.json")                      # raises WhyFailedError on any finding
whyfailed.check("trace.json", fail_on="suspected") # only suspected/unresolved raise
whyfailed.check("trace.json", baseline_dir="baselines/")
```

## `whyfailed.watch(graph)` — LangGraph capture

Needs the `[langgraph]` extra: `pip install "whyfailed[langgraph]"`. Without it
the first `invoke`/`ainvoke` (or `whyfailed.LangGraphCapture` access) raises
`ImportError: This needs the langgraph extra: pip install 'whyfailed[langgraph]'`.

```python
import whyfailed

wrapped = whyfailed.watch(graph)                            # returns a WatchedGraph
result = wrapped.invoke({"messages": [{"role": "user", "content": "hi"}]})  # same result as graph.invoke
await_result = await wrapped.ainvoke({"messages": [...]})   # async graphs
report = wrapped.last_report()                               # analyze the latest saved run
```

- **Sync and async**: `wrapped.invoke(input, config=None, **kwargs)` and
  `wrapped.ainvoke(...)` return what `graph.invoke` / `graph.ainvoke` return
  (the untouched graph result, not a JSON-normalised copy) and re-raise the
  graph's exceptions after saving the partial run.
- **Runs are saved** to `.whyfailed/runs/<run_id>.json` (recorder JSON, read
  by `whyfailed last` and `whyfailed analyze`). `save=False` disables saving
  (the in-memory trace is still analysed by `last_report()`); `directory=` (alias
  `dir=`) changes the location; `WHYFAILED_RUNS_DIR` and `whyfailed last
  --runs-dir` do too.
- **Options**: `redact=True`, `max_payload_chars=N`, `raise_on_error=True`
  (default; `False` returns the trace as `graph.invoke` would not — `watch`
  always re-raises if the graph raises), `bound_tools=[...]`,
  `checkpointer_config={...}` are passed to `LangGraphCapture`.
- **Inside a running event loop** (Jupyter, asyncio): a sync `invoke()` cannot
  start a new loop, so it emits a `RuntimeWarning`, runs the graph **uncaptured**
  (no saved run), and returns the graph's result. Use `await wrapped.ainvoke(...)`
  there. This is detected via `asyncio.get_running_loop()`, never guessed.
- `wrapped.graph` is the original graph; other graph attributes pass through.
- `wrapped.last_report()` analyzes the file just saved; with `save=False` the
  in-memory trace; with nothing recorded yet it raises `LookupError`.

`wrapped` is a `whyfailed.WatchedGraph` instance; `whyfailed.watch` never
imports `langgraph` itself — the recorder module is imported on the first call.

## Advanced API

The lower-level functions are unchanged and live where they always did:

```python
from whyfailed.canonical import (       # analysis
    analyze_trace, load_trace, render_text, render_markdown,
    export_recorder_trace, validate_trace,
    DetectorConfig, Trace,
)
from whyfailed.canonical.importers.otel_genai import import_otel
from whyfailed.canonical.importers.openinference import import_openinference

trace = load_trace("trace.json")                         # Trace (raises on invalid)
report = analyze_trace(trace)                            # AnalysisReport
print(render_text(report))
print(render_text(report, color=False))
```

`analyze_trace(trace, config=None, baselines=None)` takes canonical `Trace`s
only; use `whyfailed.analyze` for auto-detection. `export_recorder_trace`
turns a recorder `WorkflowTrace` or dict into a canonical `Trace`. See
[usage.md](usage.md) and [trace-format.md](trace-format.md).

`whyfailed.capture.LangGraphCapture` is the recorder `watch()` wraps; it stays
importable as before (`from whyfailed import LangGraphCapture` remains a lazy
attribute with the install hint).

The stored-run pipeline lives in `whyfailed.analysis`, `whyfailed.report`,
`whyfailed.storage`, `whyfailed.cases`, `whyfailed.faultlab` and the legacy
CLI (`python -m whyfailed.cli`); see [legacy-pipeline.md](legacy-pipeline.md).
