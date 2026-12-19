# whyfailed

[![CI](https://github.com/adem-hosni/whyfailed/actions/workflows/ci.yml/badge.svg)](https://github.com/adem-hosni/whyfailed/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/whyfailed.svg)](https://pypi.org/project/whyfailed/)
[![Python versions](https://img.shields.io/pypi/pyversions/whyfailed.svg)](https://pypi.org/project/whyfailed/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**Your agent run succeeded. The answer was wrong. whyfailed tells you why.**

Debug failed AI agent runs. Deterministic root-cause analysis for LangGraph, OpenTelemetry and OpenInference traces. No LLM calls.

```
$ whyfailed demo
run trace-f6cbcb42
2 findings: 2 confirmed, 0 suspected, 0 unresolved

ROOT CAUSES
  1. [confirmed] Invalid tool arguments (unparsable_json)  (severity high, id invalid_tool_args:060c15cb1a)
     LLM step call-1 emitted tool call 'issue_refund' whose raw arguments are not valid JSON.
     + call-1 llm_call.parsed_output.tool_calls[0]: {"name": "issue_refund", "parse_error": "invalid JSON: Expecting ',' delimiter", "raw_arguments": "{\"order_id\": \"O-9001\", \"amount\": 12"}

CONFIRMED
  - truncation:0d3eb52607 [confirmed] Model output truncated
  - invalid_tool_args:060c15cb1a [confirmed] Invalid tool arguments (unparsable_json)

SUSPECTED
  none

UNRESOLVED
  none

CAPTURE QUALITY
  steps: raw=11
  missing: tool call ids are opaque (call-N); raw provider ids were not kept
Now try it on your own trace: whyfailed <file>
```

## Try it in 30 seconds

```bash
pip install whyfailed
whyfailed demo
whyfailed your_trace.json
```

`whyfailed demo` runs a sample trace bundled in the package: no checkout, no
input file. Its other samples: `whyfailed demo --list`. `whyfailed
your_trace.json` (or a directory, or `-` for stdin) auto-detects the format —
canonical trace, LangGraph recorder `run.json`, OTel GenAI spans, OpenInference
spans — and prints `detected: ...` to stderr. Offline, no API keys; the core
install pulls `pydantic` and `jsonschema` only. Windows: the same commands.

## Three ways to use it

**1. CLI on a trace file** ([cli.md](docs/cli.md), `whyfailed --help`; exit codes
0 clean, 1 invalid trace or `--strict` finding, 2 usage/unreadable input)

```bash
whyfailed trace.json                          # canonical, recorder JSON, OTel or OpenInference: auto-detected
whyfailed spans.json                          #   stderr: detected: OpenInference spans
cat trace.json | whyfailed -                  # stdin
whyfailed traces/ --strict --format json -o report.json
whyfailed explain truncation                  # what a detector checks and needs
```

**2. Python** ([python-api.md](docs/python-api.md))

```python
import whyfailed

report = whyfailed.analyze("trace.json")      # same auto-detection as the CLI
print(report)                                 # text report; report.to_markdown() in Jupyter
report.raise_if()                             # WhyFailedError on any finding
whyfailed.check("trace.json")                 # analyze + raise_if, for tests and CI
```

**3. LangGraph** ([docs/quickstart.md](docs/quickstart.md); `pip install "whyfailed[langgraph]"`)

```python
import whyfailed

wrapped = whyfailed.watch(graph)              # graph: any compiled LangGraph graph
result = wrapped.invoke({"messages": [{"role": "user", "content": "issue a refund for O-1"}]})
print(wrapped.last_report())                  # saved under .whyfailed/runs/<run_id>.json
```

```bash
whyfailed last                                # same saved run, from the shell
```

## In CI

```yaml
- uses: actions/setup-python@v5
  with: { python-version: "3.12" }
- run: pip install whyfailed
- run: whyfailed traces/ --strict --format json -o whyfailed-report.json
```

`--strict` exits `1` when any finding is reported, `0` when the run is clean.

## What it detects

| Detector | Fires on |
| --- | --- |
| `empty_response` | No text and no tool calls: blocked, refused, or silently empty (`finish_reason="stop"`, content `""`) |
| `truncation` | `finish_reason=length` / `max_tokens`, unparsable tool arguments, an open tool block at stream end, or a truncated tool call that still ran |
| `invalid_tool_args` | Unparsable JSON, schema violation against `request.tools`, unregistered tool, Gemini `MALFORMED_FUNCTION_CALL`, missing `call_id` |
| `loop` | 3 consecutive calls to the same tool with identical or near-identical arguments and no progress, or a recursion-limit error |
| `tool_output_drift` | A tool output changes key set or types versus the run's first successful output or a `--baseline` trace |
| `empty_tool_output` | A tool returned `[]`, `{}`, `""` or `null` and the model continued without an error or retry |
| `premature_termination` | The run ends on an empty, truncated or filtered model step with no final text |

`whyfailed explain <name>` prints what each one checks, when it fires, when it
does not and which data it needs; full rules: [docs/detectors.md](docs/detectors.md).

## How findings are graded

Every finding is `confirmed` (evidence from a raw provider step, no
contradicting evidence), `suspected` (parsed-only or partial capture, heuristic
rule, or contradicting evidence) or `unresolved` (the data needed to decide was
not recorded). Missing data is reported as `UNRESOLVED` with the exact missing
fields, never guessed. A clean run prints an explicit `clean: no findings ...`
line saying it is not proof the answer was correct.

## How it differs

Observability tools such as LangSmith, Langfuse and Braintrust show **what
happened** during a run: prompts, spans, timings, costs. whyfailed starts from
the same trace data and explains **why a run failed**, as evidence-linked
hypotheses with an explicit status. It runs after the fact, offline, on data you
already have, and is deterministic: the same trace prints the same report, byte
for byte. Every finding carries a stable reference to the step and field it came
from, so you can check it against the trace yourself.

## Evidence

`python -m scripts.eval_fixtures` scores the detectors against the committed
fixtures; CI fails on any regression against `scripts/baseline.json` or on any
finding for a healthy run.

| Failure type | Cases | TP | FP | FN | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `empty_response` | 3 | 5 | 0 | 0 | 1.00 | 1.00 |
| `truncation` | 4 | 10 | 0 | 0 | 1.00 | 1.00 |
| `invalid_tool_args` | 4 | 5 | 0 | 0 | 1.00 | 1.00 |
| `loop` | 3 | 3 | 0 | 0 | 1.00 | 1.00 |
| `tool_output_drift` | 3 | 3 | 0 | 0 | 1.00 | 1.00 |
| `empty_tool_output` | 2 | 2 | 0 | 0 | 1.00 | 1.00 |
| `premature_termination` | 2 | 5 | 0 | 0 | 1.00 | 1.00 |
| imported (parsed-only) spans | 4 | 2 | 2 | 0 | 0.50 | 1.00 |
| **overall (all cases)** | **42*** | **44** | **2** | **0** | **0.96** | **1.00** |
| healthy runs | 10 | 0 | 0 | 0 | — | — |

\* 42 cases = 38 fixture traces + 4 importer samples; 10 of the 42 are healthy
runs with zero findings. The fixture suite is small and partly synthetic
(hand-built traces plus a few exported recorder goldens), so treat the numbers
as a regression gate, not as a measure of accuracy on real traffic.

## Status and limitations

Early (`0.1.0`), API and trace schema may change. The capture helper is
LangGraph; analysis accepts canonical traces from LangGraph, OpenTelemetry and
OpenInference — other frameworks are just a trace converter away. A fluent but
wrong answer stays `UNRESOLVED` by design: judging it needs an oracle, which
would be an opt-in LLM call. Without `--baseline`, `tool_output_drift` only
compares a run against itself. `watch(graph).invoke()` inside a running event
loop runs the graph uncaptured (use `await wrapped.ainvoke(...)`).

Roadmap: more real-world traces under `fixtures/canonical/real/`; trace
importers for more exporters; an optional, explicitly-requested verification
pass; broader coverage of wrong-tool-selection and wrong-answer cases.

## Links

- [docs/](docs/index.md) — [quickstart](docs/quickstart.md) · [Python API](docs/python-api.md) · [CLI reference](docs/cli.md) · [troubleshooting](docs/troubleshooting.md) · [detectors](docs/detectors.md) · [report format](docs/report-format.md) · [legacy pipeline](docs/legacy-pipeline.md)
- [CONTRIBUTING.md](CONTRIBUTING.md) — setup, tests, adding a fixture or detector
- [CHANGELOG.md](CHANGELOG.md)
- [LICENSE](LICENSE) (MIT)
