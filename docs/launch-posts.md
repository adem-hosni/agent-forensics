# Launch post drafts

All outputs below are real: they were produced by running the commands in this
repository (`agent-forensics analyze examples/refund_trace.json` and
`agent-forensics analyze examples/tool_drift_trace.json --baseline examples/baselines`).
Numbers are from `python -m scripts.eval_fixtures`: 42 cases (38 fixture traces
plus 4 importer samples), 10 healthy runs, 0 findings on healthy runs. The
fixture set is small and partly synthetic; say so.

## (a) Show HN

**Title (78 characters):** `Show HN: agent-forensics – debug failed LangGraph agent runs without LLM calls`

**First comment:**

Debug failed AI agent runs. Deterministic root-cause analysis for LangGraph, OpenTelemetry and OpenInference traces. No LLM calls.

Hi HN,

I kept running into agent traces where the run completed, no error was raised,
and the answer was still wrong. The usual observability views show the prompt,
the tool call and the response; they do not tell you whether the model was cut
off, the tool silently changed its output shape, or the model looped on the
same call. I wrote `agent-forensics` to answer that question deterministically:
it reads a recorded trace and prints ranked root-cause findings, each one tied
to a specific step and field of the recorded data.

It makes no network calls and no LLM calls. That is a hard design constraint:
if the trace does not contain the data needed to decide, the finding is
reported as `unresolved` with the missing field names, never guessed.

Two real failures from the included fixtures:

1. A truncated tool call. The model hit `finish_reason=length` halfway through
   the JSON arguments of an `issue_refund` call and the agent completed anyway:

```
$ agent-forensics analyze examples/refund_trace.json
run trace-342385a1
findings: 2 total, 2 confirmed, 0 suspected, 0 unresolved

ROOT CAUSES
  1. [confirmed] Invalid tool arguments (unparsable_json)  (severity high, id invalid_tool_args:060c15cb1a)
     LLM step call-1 emitted tool call 'issue_refund' whose raw arguments are not valid JSON.
     + call-1 llm_call.parsed_output.tool_calls[0]: {"name": "issue_refund", "parse_error": "invalid JSON: Expecting ',' delimiter", "raw_arguments": "{\"order_id\": \"O-9001\", \"amount\": 12"}

CONFIRMED
  - truncation:0d3eb52607 [confirmed] Model output truncated
  - invalid_tool_args:060c15cb1a [confirmed] Invalid tool arguments (unparsable_json)
```

2. A silent tool-output change: the same tool returned a `state` key on the
first call and a `status` key on the second. Without a baseline the analysis
cannot know which shape is normal and says nothing; with a baseline directory it
is a confirmed drift:

```
$ agent-forensics analyze examples/tool_drift_trace.json --baseline examples/baselines
run trace-53629368
findings: 1 total, 1 confirmed, 0 suspected, 0 unresolved

ROOT CAUSES
  1. [confirmed] Tool output drift (get_order: renamed_key)  (severity high, id tool_output_drift:45c13f1cd4)
     Tool 'get_order' output at tool-1 changed shape versus tool-0: removed=['state'], added=['status'], retyped=[].
     + tool-0 tool_call.raw_output: {"order_id": "O-1", "state": "delivered"}
     + tool-1 tool_call.raw_output: {"order_id": "O-2", "status": "delivered"}
```

What it handles today: a canonical trace format (schema version 1) produced by
a LangGraph recorder, OpenTelemetry GenAI spans, or OpenInference spans; seven
deterministic detectors (`empty_response`, `truncation`, `invalid_tool_args`,
`loop`, `tool_output_drift`, `empty_tool_output`, `premature_termination`).
Findings are graded `confirmed` (raw provider data, no contradicting evidence),
`suspected` (parsed-only data or a heuristic rule) or `unresolved`. The same
trace always prints the same report, byte for byte, so it can be a CI gate
(`--strict` exits 1 on any finding).

Honest status: this is 0.1.0 and the API may change. The evaluation set is
small and partly synthetic: 42 cases (38 fixture traces plus 4 importer
samples), 10 of them healthy runs, with 0 findings on healthy runs, overall
precision 0.96 and recall 1.00. One row is weaker: 4 imported OTel/OpenInference
samples have recall 1.00 but precision 0.50 (2 unexpected findings) because
`parsed_only` spans carry less structure than recorder traces — an imported
Gemini `MAX_TOKENS` span with an empty assistant message is reported both as
`truncation` and as `empty_response` + `premature_termination`, all `suspected`.
It is a regression gate, not a claim about accuracy on real traffic. A fluent
but wrong answer stays `unresolved` by design: deciding it would need an oracle,
i.e. an opt-in LLM call, which the tool does not make.

Install is `pip install agent-forensics` (core needs only pydantic and
jsonschema; the LangGraph recorder is the `[langgraph]` extra). Repo:
https://github.com/adem-hosni/agent-forensics, docs in `docs/`, MIT license.

If you have a trace from a real failure where it found nothing, that is the
most useful feedback: the "Failed to detect" issue form asks for a redacted
trace (`agent-forensics redact trace.json -o trace.redacted.json` writes a copy
with keys/tokens/emails replaced; you still need to remove names and ids by
hand). I would like to add those as fixtures.

## (b) r/LangChain

**Title:** `I built a deterministic root-cause tool for LangGraph traces — it tells you why a completed run was wrong (open source)`

**Body:**

Sharing a small open-source tool I wrote after debugging too many LangGraph runs
that "succeeded" with a wrong answer. `agent-forensics` wraps a compiled graph,
records the run (`LangGraphCapture`), exports it to a JSON trace, and runs
deterministic checks over it — no API keys, no network, no extra LLM calls.

Example: a run where the model was cut off at the token limit while emitting an
`issue_refund` tool call. The graph still completed.

```
$ agent-forensics analyze examples/refund_trace.json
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

Usage from Python is short:

```python
from agent_forensics import LangGraphCapture          # pip install "agent-forensics[langgraph]"
from agent_forensics.canonical import analyze_trace, export_recorder_trace, render_text

trace = LangGraphCapture(graph).invoke({"messages": [{"role": "user", "content": "hi"}]})
print(render_text(analyze_trace(export_recorder_trace(trace))))
```

(or save the trace and run `agent-forensics analyze trace.json`).

What the detectors cover: empty/blocked/refused responses, truncation
(finish reason, unparsable tool arguments, a truncated call that still ran),
invalid tool arguments (JSON, JSON-schema against the tool definitions in the
request, unregistered tool), repeated identical tool-call loops, tool-output
schema drift (optionally against a `--baseline` directory), empty tool outputs
the model ignored, and runs that end without a final answer. Every finding
points at a `step_id` and a `field_path` in the trace and carries a status:
`confirmed`, `suspected` or `unresolved`.

It is not only LangGraph: `agent-forensics import otel spans.json` and
`agent-forensics import openinference spans.json` convert exported spans into
the same canonical trace format. Imported steps are `parsed_only`, so findings
on them are at most `suspected` — the raw provider body is what makes a finding
`confirmed`.

Status and caveats, honestly: version 0.1.0, API may change. The eval set is
small and synthetic (42 cases, 10 healthy runs, 0 findings on healthy runs,
overall precision 0.96 / recall 1.00, with a precision of 0.50 on the four
imported-span samples). A fluent-but-wrong answer is reported `unresolved` by
design. I tested on Windows and Linux with Python 3.11–3.13 (3.10 core only).

Repo (MIT): https://github.com/adem-hosni/agent-forensics

I would really like traces from real failures where it finds nothing or the
wrong cause. There is a "Failed to detect" issue form; it asks for a redacted
trace (`agent-forensics redact trace.json -o trace.redacted.json` replaces
emails/keys/tokens — remove names and ids by hand). Those become fixtures.

## (c) LangChain Forum

**Title:** `agent-forensics: deterministic root-cause findings for LangGraph traces (open source, 0.1.0)`

**Body:**

I released `agent-forensics`, a library and CLI that analyses a recorded agent
run after the fact and reports ranked root-cause findings for failures that
complete without an error.

- Recorder: `LangGraphCapture` wraps a compiled graph and records prompts, raw
  LLM responses, tool inputs/outputs, state history and errors.
- Analysis: a framework-neutral canonical trace (`trace_schema_version: "1"`)
  is read by seven deterministic detectors. Importers convert OpenTelemetry
  GenAI or OpenInference span exports to the same format.
- No network, no API keys, no LLM calls. Missing data is reported `unresolved`
  with the missing field names.

Seven detectors: `empty_response`, `truncation`, `invalid_tool_args`, `loop`,
`tool_output_drift`, `empty_tool_output`, `premature_termination`.

Real output on a fixture where a tool call was cut off at `max_tokens`:

```
$ agent-forensics analyze examples/refund_trace.json
run trace-342385a1
findings: 2 total, 2 confirmed, 0 suspected, 0 unresolved

ROOT CAUSES
  1. [confirmed] Invalid tool arguments (unparsable_json)  (severity high, id invalid_tool_args:060c15cb1a)
     LLM step call-1 emitted tool call 'issue_refund' whose raw arguments are not valid JSON.
     + call-1 llm_call.parsed_output.tool_calls[0]: {"name": "issue_refund", "parse_error": "invalid JSON: Expecting ',' delimiter", "raw_arguments": "{\"order_id\": \"O-9001\", \"amount\": 12"}

CONFIRMED
  - truncation:0d3eb52607 [confirmed] Model output truncated
  - invalid_tool_args:060c15cb1a [confirmed] Invalid tool arguments (unparsable_json)
```

And a silent tool-output drift that is only visible against a baseline:

```
$ agent-forensics analyze examples/tool_drift_trace.json --baseline examples/baselines
run trace-53629368
findings: 1 total, 1 confirmed, 0 suspected, 0 unresolved

ROOT CAUSES
  1. [confirmed] Tool output drift (get_order: renamed_key)  (severity high, id tool_output_drift:45c13f1cd4)
     Tool 'get_order' output at tool-1 changed shape versus tool-0: removed=['state'], added=['status'], retyped=[].
     + tool-0 tool_call.raw_output: {"order_id": "O-1", "state": "delivered"}
     + tool-1 tool_call.raw_output: {"order_id": "O-2", "status": "delivered"}
```

Install: `pip install agent-forensics` (core: pydantic + jsonschema) or `pip
install "agent-forensics[langgraph]"` for the recorder. Repo:
https://github.com/adem-hosni/agent-forensics — docs in `docs/` (detectors,
report format, legacy stored-run pipeline, development).

Status: early (0.1.0), API and trace schema may change. The evaluation set is
small: 42 cases including 10 healthy runs, 0 false positives on healthy runs,
overall precision 0.96 / recall 1.00 (precision 0.50 on 4 imported-span
samples). A fluent-but-wrong answer stays `unresolved` by design; that would
need an opt-in oracle.

Feedback I am looking for: traces from real LangGraph failures where the tool
found nothing or the wrong cause, and tool-call/finish-reason formats that the
recorder does not handle yet (e.g. a graph that binds tools outside a ToolNode).
There is a "Failed to detect" issue form for redacted traces
(`agent-forensics redact trace.json -o trace.redacted.json` writes a copy with
keys, tokens and emails replaced).
