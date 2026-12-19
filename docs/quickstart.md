# Quickstart

From nothing to a real report in 30 seconds. No trace yet? `whyfailed demo` runs
a bundled one.

```bash
pip install whyfailed
whyfailed demo
whyfailed your_trace.json
```

`whyfailed demo` runs the bundled truncated-tool-call sample and prints the
report (the same one at the top of the [README](../README.md)); the last line
tells you the next command. `whyfailed your_trace.json` auto-detects the format.

## The three ways to use it

### 1. CLI on a trace file

```bash
whyfailed trace.json                       # canonical, recorder run.json, OTel or OpenInference: auto-detected
cat spans.json | whyfailed -               # stdin
whyfailed traces/ --strict --format json -o report.json   # a directory; exit 1 on any finding
```

The detected format is printed to stderr (`detected: OpenInference spans`). An
explicit `whyfailed import otel|openinference spans.json -o trace.json` is still
available; see [cli.md](cli.md).

### 2. Python: `whyfailed.analyze("trace.json")` in a script or notebook

```python
import whyfailed

report = whyfailed.analyze("trace.json")
print(report)                    # the text report
report.to_markdown()             # or the markdown view (Jupyter shows it)
if not report.ok:
    print(report.root_causes[0].title)
```

`report.raise_if()` raises `WhyFailedError` on any finding; `whyfailed.check(path)`
does the same in one call for tests and CI. API details:
[python-api.md](python-api.md).

### 3. LangGraph: `whyfailed.watch(graph)` then `whyfailed last`

```python
import whyfailed

wrapped = whyfailed.watch(graph)                 # pip install "whyfailed[langgraph]"
result = wrapped.invoke({"messages": [{"role": "user", "content": "issue a refund for O-1"}]})
print(wrapped.last_report())                     # saved under .whyfailed/runs/
```

```bash
whyfailed last                                   # from the shell, same saved run
```

`wrapped.invoke` / `wrapped.ainvoke` return exactly what the graph returns and
re-raise the graph's exceptions; each run is saved to `.whyfailed/runs/<run_id>.json`.

## Check it in CI

```yaml
# .github/workflows/whyfailed.yml
- uses: actions/setup-python@v5
  with: { python-version: "3.12" }
- run: pip install whyfailed
- run: whyfailed traces/ --strict --format json -o whyfailed-report.json
```

(`--strict` exits `1` when any finding is reported; findings alone exit `0`.)
You can also assert in tests:

```python
import whyfailed
whyfailed.check("my_trace.json")                  # raises WhyFailedError on any finding
whyfailed.check("my_trace.json", fail_on="suspected")
```

## What next

- [usage.md](usage.md) — every path, the trace format summary, report walkthrough
- [python-api.md](python-api.md) — `analyze`, `Report`, `check`, `watch`, simple vs advanced API
- [cli.md](cli.md) — generated from `--help` (commands, flags, exit codes, auto-detection)
- [troubleshooting.md](troubleshooting.md) — empty report, unrecognized format, missing extras
- [detectors.md](detectors.md) — trigger conditions; or `whyfailed explain <name>` in the terminal
