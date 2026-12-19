# agent-forensics

**Post-execution root-cause analysis for AI agents.**

`agent-forensics` explains *why* an agent run went wrong. It records a complete
execution trace, runs a suite of deterministic detectors over it, and produces a
ranked report of root-cause hypotheses — each one backed by resolvable evidence
from the recorded data.

It is not an observability dashboard. Tools like LangSmith, Langfuse, and
Braintrust show **what** happened during a run. `agent-forensics` exists to close
the gap between seeing what happened and understanding **why** the agent was wrong.

Everything is deterministic by default: no network calls, no API keys, no extra
LLM calls. A finding is only ever as strong as the recorded data behind it, and
missing data is reported as `UNRESOLVED` rather than guessed at.

> **Status:** early / phase 1. LangGraph only; other frameworks come later behind
> an adapter boundary. Analysis runs 100% on CPU. API may change.

---

## Table of contents

- [The problem](#the-problem)
- [How it works](#how-it-works)
- [Features](#features)
- [Install](#install)
- [Quickstart](#quickstart)
- [Canonical trace format and the `agent-forensics` CLI](#canonical-trace-format-and-the-agent-forensics-cli)
- [CLI reference](#cli-reference)
- [Detectors](#detectors)
- [The report](#the-report)
- [Regression cases](#regression-cases)
- [Storage](#storage)
- [Project layout](#project-layout)
- [Development](#development)
- [Limitations & roadmap](#limitations--roadmap)

---

## The problem

An agent run can finish "successfully" — no exceptions, a non-empty answer — and
still be wrong. The common failure classes:

| # | Failure class | Example |
| --- | --- | --- |
| 1 | Wrong answer despite success | Fluent, confident, incorrect output |
| 2 | Wrong tool selection | Picks an available but inappropriate tool |
| 3 | Context problems | Stale, missing, truncated, or contradictory prompt content |
| 4 | Silent tool failures | A tool's output format drifts; no error is raised |
| 5 | Incorrect reasoning on valid data | Inputs are right, the conclusion is not |

Error-only monitoring misses all of these. You need the raw execution — full
prompts, raw tool I/O, state transitions — plus logic that knows what a healthy
run looks like.

## How it works

```mermaid
flowchart LR
    A["LangGraph run<br/>(capture stream events)"] --> B["WorkflowTrace<br/>(in-memory model)"]
    B --> C[("SQLite / Postgres<br/>SQLAlchemy")]
    C --> D["7 detectors<br/>(deterministic)"]
    D --> E["Ranking layer"]
    E --> F["Ranked report<br/>(hypotheses + evidence)"]
    F -.-> G["opt-in: replayable<br/>regression case"]
```

1. **Capture** — wrap a compiled graph; stream `astream_events(v2)`, enrich from
   checkpoint history and final state.
2. **Persist** — store the trace in SQLAlchemy (SQLite by default, Postgres works).
3. **Detect** — seven small, independently testable detectors consume the trace
   (plus baselines) and emit evidence items.
4. **Rank** — a separate layer links evidence into hypotheses and ranks them.
5. **Freeze** — export a diagnosed failure as a replayable pytest regression case.

Raw captured data is the source of truth and is never mutated. Derived data is
stored separately and always traceable back to the raw record it came from.

## Features

- **Replayable, deterministic analysis.** No LLM calls in the core pipeline.
- **Evidence-linked findings.** Every finding references the run, step, and field
  it came from; unresolvable references raise instead of being silently dropped.
- **Honest statuses.** `CONFIRMED` / `SUSPECTED` / `UNRESOLVED` / `RULED_OUT`, with
  a strict rule that a suspected cause is never presented as confirmed.
- **Baseline comparison.** Config, tool output, and prompt-segment diffs against
  successful baseline runs.
- **Ranked hypotheses.** A transparent ranking tuple printed on every hypothesis.
- **Replayable regression cases.** Freeze a run into a case that fails on the
  regression and passes once it is fixed.
- **Benchmark.** A synthetic faultlab suite measuring detection rate, false
  positives, and coverage across known fault classes.

## Install

Requires Python 3.13+.

```bash
git clone <repo-url> && cd agent_forensics
python -m venv .venv
.venv/Scripts/activate          # Windows
# source .venv/bin/activate     # macOS / Linux
pip install -e ".[test]"
```

Dependencies: `langgraph`, `langchain-core`, `sqlalchemy`, `pydantic`, `anyio`,
`jsonschema` (tool-argument schema validation in the canonical detectors).

## Quickstart

Capture a run, persist it, and analyze it in one pass:

```python
import asyncio
from agent_forensics import LangGraphCapture
from agent_forensics.storage import SqlAlchemyStore
from agent_forensics.report import build_report


async def main(compiled_graph):
    capture = LangGraphCapture(
        compiled_graph,
        checkpointer_config={"configurable": {"thread_id": "run-1"}},
    )
    trace = await capture.ainvoke(
        {"messages": [{"role": "user", "content": "..."}]},
        config={"configurable": {"thread_id": "run-1"}},
    )

    store = SqlAlchemyStore("sqlite:///forensics.db")
    store.save_trace(trace)
    # Compare a failing run against its most recent successful baselines.
    report = build_report(
        trace.run_id, store,
        baseline=store.list_successful_baselines(trace.run_id, k=5),
    )
    top = report.hypotheses[0]
    print(top.title, top.status)


asyncio.run(main(compiled_graph))
```

Capture options: `LangGraphCapture(..., raise_on_error=True)` (default) re-raises
the graph's exception after recording it; pass `raise_on_error=False` to get the
partial `WorkflowTrace` back instead. `redact=True` scrubs secret-looking values
(API keys, tokens, `Authorization: Bearer ...`) from the normalized records at
capture time (the raw event stream under `raw_events` is preserved), and
`max_payload_chars=N` caps oversized payloads with a `truncated` flag.

Or drive everything from the CLI against a stored database:

```bash
python -m agent_forensics ingest trace.json --store sqlite:///forensics.db
python -m agent_forensics list   --store sqlite:///forensics.db --only-successful
python -m agent_forensics show   <run_id> --store sqlite:///forensics.db
python -m agent_forensics analyze --store sqlite:///forensics.db --run <failing_id> \
    --detectors tool_drift --auto-baselines 5
python -m agent_forensics report <failing_id> --store sqlite:///forensics.db --format md
```

A complete, runnable end-to-end example (fake LLM, no network) lives in
`examples/warehouse_restock_agent.py`:

```bash
python examples/warehouse_restock_agent.py
```

It records healthy baselines, injects a silent tool-drift regression, builds a
ranked report, and freezes the failure into a replayable regression case.

## Canonical trace format and the `agent-forensics` CLI

A second, framework-neutral analysis path lives in `agent_forensics/canonical`.
It reads a versioned **canonical trace** (`trace_schema_version: "1"`), never a
LangGraph type, and runs deterministic detectors that need no LLM call and no
network. This is the path the console script `agent-forensics` drives.

```
trace.json  (recorder export, OTel, or OpenInference)
     │
     ▼
agent-forensics analyze <file|dir> --format text|json|md [--redact]
     │
     ▼
root-cause hypotheses + confirmed / suspected / unresolved buckets
```

### Install

```bash
pip install -e ".[test]"            # also installs the `agent-forensics` script
# or run it without installing:
python -m agent_forensics.canonical --help
```

### Record and analyse

The recorder already writes a `WorkflowTrace` dict. The exporter turns it into a
canonical trace without touching the recorder:

```python
import json
from agent_forensics.canonical.recorder_export import export_recorder_trace
from agent_forensics.canonical.report import analyze_trace, render_markdown

trace = export_recorder_trace(json.load(open("run.json")))   # raw or normalised dict
report = analyze_trace(trace)
open("trace.json", "w").write(trace.canonical_json())
print(render_markdown(report))
```

`analyze` also accepts a raw recorder `run.json` directly and exports it on the
fly.

### Analyse, import, validate, redact

```bash
agent-forensics validate trace.json
agent-forensics analyze trace.json --format md
agent-forensics analyze fixtures/canonical -o report.json --format json     # whole directory
agent-forensics analyze trace.json --baseline baselines/ --loop-threshold 4
agent-forensics analyze trace.json --format md --redact                     # secrets -> <EMAIL_1>, ...
agent-forensics import otel spans.json -o trace.json
agent-forensics import openinference spans.json -o trace.json
```

Exit codes: `0` analysed, `1` invalid trace or (with `--strict`) any finding,
`2` usage error. Output is deterministic: the same input prints byte-identical
text, findings carry no timestamps and no random ids.

### Example report (a truncated refund tool call)

```
run trace-502137fb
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
```

### Detectors

| Failure type | Fires when |
| --- | --- |
| `empty_response` | no text and no tool calls; subtypes `blocked`, `refused`, `silent_empty` |
| `truncation` | finish reason in the truncated class, unparsable tool arguments, an open tool block at stream end, or a truncated tool call that still ran |
| `invalid_tool_args` | unparsable JSON, schema violation (`request.tools` via `jsonschema`), unregistered tool, Gemini `MALFORMED_FUNCTION_CALL`, missing `call_id` |
| `loop` | N same-tool calls (default 3) with identical/near-identical arguments and no progress, or a recursion-limit error |
| `tool_output_drift` | a tool output changes key set or types vs the run's (or `--baseline`'s) first successful output |
| `empty_tool_output` | a tool returned `[]`, `{}`, `""` or `null` and the model continued without an error or retry |
| `premature_termination` | the run ends on an empty/truncated/filtered model step with no final text |

Status rules live in one function (`canonical/findings.py:derive_status`):
`confirmed` needs evidence from a `raw` step and no contradicting evidence;
`parsed_only`/`partial` data, contradicting evidence, or a heuristic rule gives
`suspected`; missing data gives `unresolved` plus the exact `missing_data`
fields. Provider finish-reason values are read raw and classified through the
data file `canonical/provider_data.py` (every entry is marked `verified: false`).

### Head-to-head replay for competitor tools

Export the same traces as OTLP/JSON spans under either semantic convention,
then hand them to another tool and score what *it* can find:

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
and the secrets are read from environment variables (see `.env.example`). The
step-by-step procedure is in [`docs/head_to_head_protocol.md`](docs/head_to_head_protocol.md).

### Evaluation

```bash
python -m scripts.eval_fixtures        # per-failure-type precision/recall table
python -m scripts.eval_fixtures --update
```

The suite lives in `fixtures/canonical/` (`trace.json` + `expected.json` per
case, plus exported recorder goldens) and `fixtures/canonical/importers/`.
`tests/canonical/` fails if any healthy fixture produces a finding or if recall
or precision drops below `scripts/baseline.json`. Traces under
`fixtures/canonical/real/` are listed for manual review unless they carry an
`expected.json`.

`agent-forensics.canonical` is only the analysis side; the other `scripts/`
entry points drive the head-to-head flow:

| Script | What it does |
| --- | --- |
| `python -m scripts.eval_fixtures [--update] [--quiet] [--json]` | Per-finding and per-case eval tables; writes/checks `scripts/baseline.json` |
| `python -m exporters.otel_replay <fixture-or-dir> --all-profiles -o out/` | OTLP/JSON replay export (`otel_genai`, `openinference`) + `MANIFEST.json` + `export_report.md` |
| `python -m scripts.send_otlp --target phoenix --dir out/otel_genai [--send]` | Dry-run (default) or send the export with endpoints from `competitors.config.yaml` |
| `python -m scripts.make_scoring_sheet out/otel_genai/MANIFEST.json -o scoring_sheet.csv [--profile P] [--since TEXT]` | Empty scoring sheet for the head-to-head (optional row filters) |

## CLI reference

Entry point: `python -m agent_forensics <command>` (the legacy stored-run pipeline);
the canonical trace CLI is `agent-forensics` / `python -m agent_forensics.canonical`,
see [above](#canonical-trace-format-and-the-agent-forensics-cli).

| Command | Purpose |
| --- | --- |
| `ingest` | Store trace JSON files. |
| `list` | List recorded runs (`--only-successful`). |
| `show` | Show a single run. |
| `delete` | Delete a run. |
| `analyze` | Run one or more detectors (`--detectors`, `--baseline`, `--auto-baselines`, `--profiles`, `--step`). |
| `report` | Build a ranked root-cause report (`--format md\|json`, `--fail-on none\|confirmed\|suspected`). |
| `prompt-diff` | Compare assembled prompts between two runs. |
| `profiles` | Learn / show / export / import per-tool output profiles. |
| `diff` | Component-by-component table between two runs. |
| `case` | Regression-case export / validate / list. |

Report exit codes: `0` clean, `1` depending on `--fail-on`, `2` analysis error.

## Detectors

Seven deterministic detectors, each ships with tests (including at least one case
where it must **not** fire):

| Detector | Failure class | What it checks |
| --- | --- | --- |
| `llm_response` | 1, 5 | Malformed, empty, blocked, truncated, or mismatched model output |
| `config_diff` | 3 | Config fingerprint vs baselines (model, params, tool schemas, graph, prompts) |
| `tool_drift` | 4 | Tool-output shape/type/enum/range/format changes vs learned profiles |
| `prompt_diff` | 3 | Assembled-prompt segment diff vs a healthy baseline |
| `context_checks` | 3 | Context quality on a single run (system prompt, truncation, contradictions, grounding) |
| `tool_selection` | 2 | Wrong tool selection (schema violations, baseline mismatch) |
| `behavioral` | 1, 5 | Bounded final-answer checks (unusable answer, answer contradicts tool status) |

A fluent-but-wrong answer stays `UNRESOLVED` by design — detecting it needs an
oracle, which would require an opt-in LLM call.

<details>
<summary><strong>tool_drift rules</strong></summary>

| Rule | Status behaviour |
| --- | --- |
| `shape_change` | CONFIRMED when the failing signature (shape/format) is not in baseline |
| `missing_field` | CONFIRMED when a ≥ 0.95-present baseline field is absent |
| `new_field` | CONFIRMED when a < 0.05-present baseline path appears (low severity) |
| `type_change` | CONFIRMED when the failing type rate is below threshold |
| `null_change` | CONFIRMED when a value becomes null where baseline was non-null |
| `enum_violation` | CONFIRMED when a value falls outside the stored enum set |
| `possible_rename` | SUSPECTED when a required field is dropped and a compatible new field appears |
| `range_or_unit_shift` | CONFIRMED on an IQR outlier or known unit-factor match (needs ≥ 20 baseline values) |
| `format_change` | CONFIRMED when a string's format class changes |
| `emptiness_or_truncation` | CONFIRMED on empty/truncated/unparseable output where baseline was non-empty |
| `error_in_success` | CONFIRMED when error-like keys appear and baseline had none |
| `parse_loss` | CONFIRMED only when parsed and raw outputs structurally disagree |

Volatile leaves (timestamps, request ids, cursors, nonces) are ignored;
secret-like values are stored as `[REDACTED]` in profiles — no raw payloads kept.
When a finding's value is later consumed downstream (a later prompt, tool input,
or state snapshot), a CONFIRMED finding is downgraded to SUSPECTED.

</details>

<details>
<summary><strong>config_diff components</strong></summary>

Compares the failing run to successful baselines. "Success" means
`completed and not had_error and not failed` — **not** proof of a correct answer.

| Component | Status behaviour |
| --- | --- |
| System prompt | CONFIRMED on hash change; UNRESOLVED if not recorded |
| Rendered conversation | Always UNRESOLVED (too noisy) |
| Model alias / served / params | SUSPECTED / CONFIRMED per key, with a `model_silent_update` rule |
| Tool schemas | CONFIRMED on change (only tools actually *called*) |
| Graph nodes / edges | CONFIRMED on change |
| Bound tool list, retrieval, state schema, runtime versions, env | UNRESOLVED (not recorded) |

</details>

<details>
<summary><strong>context_checks rules</strong></summary>

| Rule | Status behaviour |
| --- | --- |
| `missing_system_prompt` | CONFIRMED (SUSPECTED if in the decision step) |
| `truncation_marker` | CONFIRMED |
| `orphan_tool_result` / `tool_call_without_result` | CONFIRMED |
| `state_message_not_in_prompt` | CONFIRMED |
| `token_budget_total` / `token_share_*` | CONFIRMED (UNRESOLVED if model unknown) |
| `superseded_value.*` | SUSPECTED |
| `supersession_marker` | CONFIRMED |
| `duplicate_segment` | CONFIRMED |
| `contradictory_value.*` | CONFIRMED (documented extraction limit) |
| `ungrounded_argument` | CONFIRMED (exact-substring) |
| `message_id_gaps`, `stale_timestamp`, `retrieval_staleness`, `partial_chunk` | **UNRESOLVED** — not recorded |

</details>

## The report

`build_report` combines every detector's findings into one ranked report.

```bash
python -m agent_forensics report <run_id> --store sqlite:///forensics.db \
    --format md --step <llm_run_id> --baseline b1,b2,b3 \
    --note "customer escalation" --out report.md --fail-on suspected
```

Report sections: top-3 hypotheses, coverage matrix, remaining hypotheses,
confirmed findings, suspected causes, unresolved, ruled out, data gaps, and an
elimination hypothesis (`no_input_fault_detected`) when every detector that could
run came back clean.

**Status definitions**

| Status | Meaning |
| --- | --- |
| `CONFIRMED` | A verified fact in the recorded data. **No causal claim.** |
| `SUSPECTED` | A hypothesis backed by a CONFIRMED finding bearing on the anchor step. |
| `UNRESOLVED` | Data gap or judgment-dependent case. |
| `RULED_OUT` | Check ran on sufficient data and came back clean. |

Each hypothesis is ranked by an explicit, printed tuple (confirmed-in-anchor,
distance to anchor, downstream consumption, contradiction count, novelty, severity).
`Report.content_hash` makes reports from identical inputs byte-stable, so they
are safe to diff in CI. JSON output conforms to
`agent_forensics/report/report_schema.json`.

## Regression cases

Freeze a diagnosed failure into a replayable pytest case:

```bash
python -m agent_forensics case export <run_id> \
    --store sqlite:///forensics.db --report report.json \
    --mode decision --out cases/ \
    --expect-contains "Paris" --expect-no-tool-call

python -m agent_forensics case validate cases/<case_id>
python -m agent_forensics case list cases/
```

```
<out_dir>/<case_id>/
├── case.json                # schema, frozen inputs, bound tools, params, assertions
├── source_report.json       # the Report the case came from
├── tool_outputs.jsonl       # full-run: recorded tool outputs by args hash
├── profiles/<tool>.json     # pinned tool-output profiles
└── test_<case_id>.py        # generated pytest
```

`case_id` is a hash of `(mode | source_run_id | step_id | canonical inputs)` — it
never includes timestamps, so re-exporting is byte-identical.

| Mode | What's frozen | Adapter signature |
| --- | --- | --- |
| `decision` | One LLM call: messages, bound tools, params, original response | `call_model(messages, tools, params) -> dict` |
| `full-run` | Initial input, tool outputs, final output | `run_graph(initial_input, config, tool_stub) -> WorkflowTrace` |

Supply the adapter via a `conftest.py` `case_adapter` fixture. `RecordedToolStub`
replays recorded tool outputs (matched by `(tool_name, args_hash)`, then by name)
and never calls a live tool. Scrubbing is on by default: each secret becomes a
stable `[REDACTED_<8-hex>]` placeholder so exact-match assertions keep working.

In `full-run` mode the harness re-evaluates the pinned `profiles/*.json`, so a
case fails on the very drift it was exported for.

## Storage

Runs are persisted in a relational schema via SQLAlchemy 2.0.

```python
from agent_forensics.storage import SqlAlchemyStore

store = SqlAlchemyStore("sqlite:///forensics.db")   # or postgresql://...
store.save_trace(trace)
loaded     = store.load(trace.run_id)
baselines  = store.list_successful_baselines(trace.run_id, k=5)
```

| Table | Purpose |
| --- | --- |
| `workflow_runs` | One row per `WorkflowTrace` |
| `node_executions` | Node runs |
| `tool_calls` | Tool runs |
| `llm_calls` | LLM runs |
| `state_snapshots` | Checkpoint history |
| `error_records` | All errors (attached via nullable component FKs) |
| `schema_meta` | Schema version |

Every table has UTC `created_at`; every child table has an `ON DELETE CASCADE`
`workflow_run_id` FK and an `ordinal` for lossless reconstruction. `graph_id` is a
derived topology hash, indexed for baseline lookup. Timezones are always UTC
(tz-aware on SQLite too) and UUIDs are native on Postgres, `VARCHAR(36)` elsewhere.

## Project layout

```
agent_forensics/
├── capture.py, processor.py, events.py   # record a run into a WorkflowTrace
├── storage/                              # SQLAlchemy persistence
├── analysis/                             # 7 deterministic detectors + configs
├── report/                               # evidence -> ranked hypotheses
├── cases/                                # replayable regression cases
└── faultlab/                             # synthetic fault benchmark
examples/                                 # runnable demos (fake LLMs, no network)
fixtures/                                 # deliberately-broken agents + gap analysis
tests/                                    # pytest suite
docs/architecture.md                      # detailed module/flow reference
docs/eval-report.md                       # repository audit against AGENTS.md
```

## Fixture agents — detector gap analysis

`fixtures/` contains a suite of small, deliberately-broken customer-support agents.
Each plants **exactly one** root cause that is known with certainty, shipped as a
recorded golden run under `fixtures/recordings/<agent_id>/run.json` plus a
`manifest.json` (in `fixtures/agents/manifests/`) describing the failure, the
expected correct/actual-wrong outcome, the expected detector findings, and whether
the current deterministic rules can find it.

The shared domain (orders, customers, refund policy, KB) lives in
`fixtures/domain/` (tools + `data.json`). Every agent runs offline with a scripted
fake model (`fixtures/fake_model.py`) — no API keys, no network, byte-identical
recordings apart from normalised ids/timestamps (`fixtures/determinism.py`).

| Agent | Failure class | Detectable today |
| --- | --- | --- |
| `A01_clean_control` | none (must yield zero findings) | control |
| `A02_wrong_tool_selection` | wrong tool (class 2) | no |
| `A03_stale_context` | context (class 3) | no |
| `A04_silent_tool_failure` | silent drift (class 4) | yes (`tool_drift`) |
| `A05_truncated_response` | truncation | yes (`llm_response`) |
| `A06_incorrect_reasoning` | incorrect reasoning (class 5) | no (by design) |
| `A07_missing_context` | context (class 3) | partial (`context_checks`) |

```bash
python -m fixtures.agents list           # list agents + ground truth
python -m fixtures.agents run all        # record every agent (write goldens)
python -m fixtures.agents run A04_silent_tool_failure
python -m fixtures.agents evaluate       # run + compare to manifests, exit != 0 on miss
```

`evaluate` exits non-zero if any agent whose manifest says
`detectable_by_current_rules: true` does not match its manifest. The full analysis
of what each detector finds, the proposed new detectors, and the two detector
false-positive bugs found are in [`GAP_REPORT.md`](GAP_REPORT.md).

### Adding a new agent

1. Create `fixtures/agents/aNN_short_name.py` exposing `AGENT_ID`, `USER_INPUT`,
   `make_components(*, live=False)` returning `(graph, model, tools, initial_state)`,
   and a `build_script()`. Reuse `fixtures.graph_common.build_standard_graph` unless
   the fault needs a custom node (as A03/A05/A07 do). If the cause needs baselines,
   expose `record_baselines()`.
2. Register the id in `fixtures/agents/registry.py`.
3. Add `fixtures/agents/manifests/<AGENT_ID>.json` with the ground truth and
   expected detector findings (any findings the detector legitimately produces as a
   consequence of, but not the cause of, the failure go under
   `known_false_positives`).
4. Run `python -m fixtures.agents run <AGENT_ID>` to write the golden, then
   `python -m fixtures.agents evaluate` and `python -m pytest tests/test_fixture_agents.py`.


Framework-specific code lives behind an adapter boundary; core analysis never
imports LangGraph types directly.

## Development

```bash
python -m pytest -q                              # full suite
python -m pytest -q --ignore=tests/test_faultfab.py
python -m agent_forensics.faultlab.cli list      # inspect the fault catalog
python examples/warehouse_restock_agent.py       # end-to-end pipeline demo
```

The current repository audit and known gaps are recorded in `docs/eval-report.md`.

## Limitations & roadmap

- **LangGraph only.** Other frameworks are future work (adapter boundary in place).
- **Fluent-but-wrong answers** stay `UNRESOLVED` by design; detecting them needs an
  opt-in LLM oracle (not enabled).
- **Wrong tool selection (class 2)** is partly covered (`tool_selection`); **behavioral
  wrongness (class 1)** is only partly covered (`behavioral`).
- Some rules are intentionally `UNRESOLVED` because the recorder does not yet
  persist message ids, fact timestamps, retrieval/chunk metadata, or the per-call
  bound tool list. These are listed as data gaps in every report with a proposed
  recorder change.
