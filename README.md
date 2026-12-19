# whyfailed

[![CI](https://github.com/adem-hosni/whyfailed/actions/workflows/ci.yml/badge.svg)](https://github.com/adem-hosni/whyfailed/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/whyfailed.svg)](https://pypi.org/project/whyfailed/)
[![Python versions](https://img.shields.io/pypi/pyversions/whyfailed.svg)](https://pypi.org/project/whyfailed/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**Your agent run succeeded. The answer was wrong. whyfailed tells you why.**

Debug failed AI agent runs. Deterministic root-cause analysis for LangGraph, OpenTelemetry and OpenInference traces. No LLM calls.

Offline. No API keys. Every finding links to the recorded step and field it came from. Missing data is reported UNRESOLVED, never guessed.

```
$ whyfailed analyze examples/refund_trace.json
run trace-342385a1
findings: 2 total, 2 confirmed, 0 suspected, 0 unresolved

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
```

The full transcript of that run is [docs/sample-output.txt](docs/sample-output.txt).

## Install and 30-second demo

```bash
pip install whyfailed
git clone https://github.com/adem-hosni/whyfailed.git && cd whyfailed   # to get examples/
whyfailed analyze examples/refund_trace.json
```

The install line is all you need for your own traces: `pip install whyfailed`
installs the `whyfailed` command (the PyPI distribution name, the CLI command
and the import package are all `whyfailed`). The core install pulls in
`pydantic` and `jsonschema` only — no LangGraph, no SQLAlchemy, no API keys.

Windows (PowerShell):

```powershell
pip install whyfailed
git clone https://github.com/adem-hosni/whyfailed.git; cd whyfailed
whyfailed analyze examples/refund_trace.json
```

Want to compare a run against known-good runs? A second example adds a baseline:

```bash
whyfailed analyze examples/tool_drift_trace.json --baseline examples/baselines
#   -> [confirmed] Tool output drift (get_order: renamed_key)
#      removed=['state'], added=['status']
```

For development, install the extras: `pip install -e ".[test]"` (or
`".[langgraph,store,test]"` for the stored-run pipeline).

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

Trigger conditions and the causal-chain rules are in [docs/detectors.md](docs/detectors.md).

## How findings are graded

Every finding is `confirmed` (evidence from a raw provider step, no
contradicting evidence), `suspected` (parsed-only or partial capture, heuristic
rule, or contradicting evidence) or `unresolved` (the data needed to decide was
not recorded). Missing data is reported as `UNRESOLVED` with the exact missing
fields, never guessed.

## Use it with

Not sure which path is yours? **You have a trace already** → `whyfailed analyze trace.json`.
**You have a LangGraph graph** → capture it (below). **You have OTel / OpenInference
spans** → import them (below). Everything end to end, with the trace schema,
command reference, report walkthrough and troubleshooting, is in
[docs/usage.md](docs/usage.md).

**LangGraph** — `pip install "whyfailed[langgraph]"`, run the graph inside
`LangGraphCapture` instead of calling it directly, then analyse:

```python
from whyfailed import LangGraphCapture
from whyfailed.canonical import analyze_trace, export_recorder_trace, render_text

capture = LangGraphCapture(graph)                    # graph: any compiled LangGraph graph
trace = capture.invoke({"messages": [{"role": "user", "content": "issue a refund for O-1"}]})
print(render_text(analyze_trace(export_recorder_trace(trace))))
```

Or write the recorder JSON and analyse it from the shell — `whyfailed analyze`
accepts a recorder `run.json` directly:

```python
capture.invoke({"messages": [{"role": "user", "content": "..."}]})
capture.export_json("run.json")
```

```bash
whyfailed analyze run.json
```

`export_recorder_trace` turns the recorded run (`WorkflowTrace`) into the
canonical trace the detectors read; `LangGraphCapture` has `invoke` and
`ainvoke`. The stored-run pipeline (`ingest`, `report`, baselines in SQLite)
needs the `[store]` extra — see [docs/legacy-pipeline.md](docs/legacy-pipeline.md).

**OpenTelemetry and OpenInference** — export spans as JSON, then import and
analyse. Unless the span carries the raw provider body, imported steps are
`parsed_only` and findings on them are `suspected`:

```bash
whyfailed import otel spans.json -o trace.json
whyfailed import openinference spans.json -o trace.json
whyfailed analyze trace.json
```

**Own trace / Python API** — `whyfailed validate trace.json` checks a
hand-built canonical trace; `from whyfailed.canonical import analyze_trace,
load_trace, render_text` returns the same report without the shell
(docs: [trace format](docs/trace-format.md), [command reference](docs/usage.md#command-reference)).

Before sharing a trace (an issue report, a fixture): `whyfailed redact
trace.json -o trace.redacted.json` writes a copy with emails, keys and tokens
replaced by stable placeholders; review it by hand for names and ids.

## How it differs

Observability tools such as LangSmith, Langfuse and Braintrust show **what
happened** during a run: prompts, spans, timings, costs. `whyfailed` starts
from the same trace data and explains **why a run failed**, as evidence-linked
hypotheses with an explicit status. It runs after the fact, offline, on data you
already have, and it is deterministic by default: the same trace prints the same
report, byte for byte. Every finding carries a stable reference to the step and
field it came from, so you can check it against the trace yourself.

## Evidence

`python -m scripts.eval_fixtures` scores the canonical detectors against the
committed fixtures; `tests/canonical` and CI fail on any regression against
`scripts/baseline.json` or on any finding for a healthy run.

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

Early (`0.1.0`, on PyPI as [`whyfailed`](https://pypi.org/project/whyfailed/)),
API and trace schema may change. The capture helper is
LangGraph; analysis accepts canonical traces from LangGraph, OpenTelemetry and
OpenInference — other frameworks are just a trace converter away. A fluent but
wrong answer stays `UNRESOLVED` by design: judging it needs an oracle, which
would be an opt-in LLM call. Without the `--baseline` flag, `tool_output_drift`
only compares a run against itself.

Roadmap: more real-world traces under `fixtures/canonical/real/`; trace
importers for more exporters; an optional, explicitly-requested verification
pass; broader coverage of wrong-tool-selection and wrong-answer cases.

Agent input/output examples live in `examples/` (`simple_workflow.py`,
`warehouse_restock_agent.py`, …). Everything else — the rule tables, the report
format, the legacy stored-run pipeline, the fault benchmark — is under
[docs/](docs/index.md).

## Links

- [docs/](docs/index.md) — detectors, report format, architecture, legacy pipeline, development
- [CONTRIBUTING.md](CONTRIBUTING.md) — setup, tests, adding a fixture or detector
- [CHANGELOG.md](CHANGELOG.md)
- [LICENSE](LICENSE) (MIT)
