# 30–45 second terminal demo

A recording script for `asciinema` or `vhs` (see `demo.tape` at the repo root).
Every command below was run on a fresh virtualenv with only the core install;
the expected output is the real output of the current code.

Goal of the demo: show (1) a real failed trace analysed in one command with a
confirmed root cause and its exact evidence, then (2) the same tool finding a
silent tool-output drift only when a baseline is supplied.

## Session (macOS / Linux)

```bash
# 1. setup: fresh venv, core install from the checkout (2 packages: pydantic, jsonschema)
git clone https://github.com/adem-hosni/agent-forensics.git
cd agent_forensics
python -m venv .venv && source .venv/bin/activate
pip install -q .

# 2. the 30-second moment: a truncated tool call
agent-forensics analyze examples/refund_trace.json

# 3. a silent tool-output drift: invisible without a baseline, confirmed with one
agent-forensics analyze examples/tool_drift_trace.json
agent-forensics analyze examples/tool_drift_trace.json --baseline examples/baselines

# 4. optionally show the machine-readable form
agent-forensics analyze examples/refund_trace.json --format md | head -20
```

### Expected output of step 2 (exact, from `docs/sample-output.txt`)

```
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

### Expected output of step 3

Without `--baseline`:

```
run trace-53629368
findings: 0 total, 0 confirmed, 0 suspected, 0 unresolved

ROOT CAUSES
  none
```

With `--baseline examples/baselines`:

```
run trace-53629368
findings: 1 total, 1 confirmed, 0 suspected, 0 unresolved

ROOT CAUSES
  1. [confirmed] Tool output drift (get_order: renamed_key)  (severity high, id tool_output_drift:45c13f1cd4)
     Tool 'get_order' output at tool-1 changed shape versus tool-0: removed=['state'], added=['status'], retyped=[].
     + tool-0 tool_call.raw_output: {"order_id": "O-1", "state": "delivered"}
     + tool-1 tool_call.raw_output: {"order_id": "O-2", "status": "delivered"}
```

(Sections `CONFIRMED` / `SUSPECTED` / `UNRESOLVED` / `CAPTURE QUALITY` follow as
in step 2.)

## Windows (PowerShell) variant

```powershell
git clone https://github.com/adem-hosni/agent-forensics.git; cd agent_forensics
py -m venv .venv; .venv\Scripts\Activate.ps1
pip install -q .
agent-forensics analyze examples/refund_trace.json
agent-forensics analyze examples/tool_drift_trace.json
agent-forensics analyze examples/tool_drift_trace.json --baseline examples/baselines
```

## Recording with asciinema

```bash
asciinema rec demo.cast -c "bash docs/demo.sh"   # scripted session, see below
# or record interactively with the commands above
asciinema upload demo.cast
```

A ready-to-run scripted session (bash / macOS / Linux) is `docs/demo.sh`:

```bash
bash docs/demo.sh
```

## Recording with vhs

`vhs demo.tape` (install from https://github.com/charmbracelet/vhs). `demo.tape`
at the repo root clones the repo into `/tmp/af-demo`, sets up a venv and types
the three commands with pauses; it writes `docs/demo.gif`. Nothing is recorded
by the repository itself — run it on your machine when you are ready to record.
