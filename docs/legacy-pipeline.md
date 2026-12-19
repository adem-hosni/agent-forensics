# The legacy stored-run pipeline

> **Which path should I use?** For traces you can describe in the canonical
> format (LangGraph recordings, OTel GenAI, OpenInference) use the canonical
> CLI `agent-forensics` described in the [README](../README.md). The pipeline
> below is the original stored-run pipeline: it records LangGraph events into a
> SQLAlchemy database and runs nine detector modules against stored runs plus
> their baselines. It is still supported and tested, but it is **not** what the
> `agent-forensics` console script runs, and it needs the `[store]` and
> `[langgraph]` extras. Use it when you need one of these:
>
> - stateful post-mortems: `ingest` many runs into SQLite/Postgres and compare
>   a failing run with the successful baselines stored next to it;
> - the legacy detectors that have no canonical counterpart — `config_diff`
>   (config fingerprint vs baselines), `prompt_diff` (assembled prompt segment
>   diff), `context_checks` (system prompt, truncation markers, token budget,
>   contradictions, state/prompt divergence), `tool_selection`
>   (`intent_tool_match`), `behavioral` (final answer unusable / contradicts
>   tool status), `claims`, `missing_steps`;
> - replayable regression cases (`case`), the faultlab benchmark
>   (`python -m agent_forensics.faultlab.cli`), per-tool profiles (`profiles`),
>   `diff` and `prompt-diff`.
>
> The two pipelines share **no** detector code and use different finding
> models; see [Two analysis paths](architecture.md#two-analysis-paths) for the
> side-by-side comparison. The names differ on purpose and are not aliases:
> legacy `tool_drift` is a profile-based rule set, canonical `tool_output_drift`
> is a schema diff; legacy `llm_response` overlaps canonical `empty_response`
> and `truncation`.

Contents: [Pipeline](#pipeline) · [Install](#install) · [Capture and
persist](#capture-and-persist-a-run) · [CLI reference](#cli-reference) ·
[Detectors](#legacy-detectors) · [The legacy report](#the-legacy-report) ·
[Regression cases](#regression-cases) · [Storage](#storage) ·
[Faultlab](#faultlab)

---

## Pipeline

The original architecture. Everything in this section operates on a
`WorkflowTrace` recorded by `LangGraphCapture` and stored through
`SqlAlchemyStore`.

```mermaid
flowchart LR
    A["LangGraph run<br/>(capture stream events)"] --> B["WorkflowTrace<br/>(in-memory model)"]
    B --> C[("SQLite / Postgres<br/>SQLAlchemy")]
    C --> D["9 detectors<br/>(deterministic)"]
    D --> E["Ranking layer"]
    E --> F["Ranked report<br/>(hypotheses + evidence)"]
    F -.-> G["opt-in: replayable<br/>regression case"]
```

1. **Capture** — wrap a compiled graph; stream `astream_events(v2)`, enrich from
   checkpoint history and final state.
2. **Persist** — store the trace in SQLAlchemy (SQLite by default, Postgres works).
3. **Detect** — nine small, independently testable detectors consume the trace
   (plus baselines) and emit evidence items.
4. **Rank** — a separate layer links evidence into hypotheses and ranks them.
5. **Freeze** — export a diagnosed failure as a replayable pytest regression case.

Raw captured data is the source of truth and is never mutated. Derived data is
stored separately and always traceable back to the raw record it came from.

### Features of this pipeline

- **Replayable, deterministic analysis.** No LLM calls in the core pipeline.
- **Evidence-linked findings.** Every finding references the run, step, and field
  it came from; unresolvable references raise instead of being silently dropped.
- **Honest statuses.** `CONFIRMED` / `SUSPECTED` / `UNRESOLVED` / `RULED_OUT`, with
  a strict rule that a suspected cause is never presented as confirmed.
- **Baseline comparison.** Config, tool output, and prompt-segment diffs against
  successful baseline runs.
- **Ranked hypotheses.** A transparent ranking tuple stored on every hypothesis.
- **Replayable regression cases.** Freeze a run into a case that fails on the
  regression and passes once it is fixed.
- **Benchmark.** A synthetic faultlab suite measuring detection rate, false
  positives, and coverage across known fault classes.

## Install

From a checkout of the repository, with the extras for this pipeline:

```bash
python -m venv .venv
.venv/Scripts/activate          # Windows
# source .venv/bin/activate     # macOS / Linux
pip install -e ".[langgraph,store,test]"
```

What each extra pulls in: `langgraph` adds `langgraph` + `langchain-core`
(recorder, faultlab, fixtures); `store` adds `sqlalchemy` (persistence); the
core install (`pip install .`) only needs `pydantic` + `jsonschema` for the
canonical path.

## Capture and persist a run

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

## CLI reference

Entry point: `python -m agent_forensics <command>` (this pipeline). The
canonical trace CLI is `agent-forensics` / `python -m agent_forensics.canonical`;
see the [README](../README.md).

| Command | Purpose |
| --- | --- |
| `ingest` | Store trace JSON files. |
| `list` | List recorded runs (`--only-successful`). |
| `show` | Show a single run (`--find` searches for a named node/tool step). |
| `delete` | Delete a run (`--yes` required). |
| `analyze` | Run one or more detectors (`--detectors`, `--baseline`, `--auto-baselines`, `--profiles`, `--step`, `--node`, `--required-steps`, `--strict`). Defaults to `--detectors llm_response`. |
| `report` | Build a ranked root-cause report (`--format md\|json`, `--fail-on none\|confirmed\|suspected`). Runs every detector. |
| `prompt-diff` | Compare assembled prompts between two runs. |
| `profiles` | Learn / show / export / import per-tool output profiles. |
| `diff` | Component-by-component table between two runs. |
| `case` | Regression-case export / validate / list. |

Report exit codes: `0` clean, `1` depending on `--fail-on`, `2` analysis error.

## Legacy detectors

The registry is `agent_forensics/analysis/__init__.py: DETECTORS` — nine
deterministic detectors, each ships with tests (including at least one case
where it must **not** fire):

| Detector | Failure class | What it checks |
| --- | --- | --- |
| `llm_response` | 1, 5 | Malformed, empty, blocked, truncated, or mismatched model output (rules R01–R20, incl. `reasoning_channel_tool_call`) |
| `config_diff` | 3 | Config fingerprint vs baselines (model, params, tool schemas, graph, prompts) |
| `tool_drift` | 4 | Tool-output shape/type/enum/range/format changes vs learned profiles (12 rules) |
| `prompt_diff` | 3 | Assembled-prompt segment diff vs a healthy baseline |
| `context_checks` | 3 | Context quality on a single run (system prompt, truncation, contradictions, grounding, state/prompt divergence) |
| `tool_selection` | 2 | Wrong tool selection: schema violations, baseline mismatch, `intent_tool_match` |
| `behavioral` | 1, 5 | Bounded final-answer checks (unusable answer, answer contradicts tool status) |
| `claims` | 1, 5 | Unsupported claims in the final answer vs recorded tool outputs |
| `missing_steps` | 4 | A tool/node declared as required for the graph never ran |

These names are **not** the canonical detector names. Canonical equivalents and
the full canonical rules are in [docs/detectors.md](detectors.md).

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
| `state_message_not_in_prompt` | CONFIRMED (SUSPECTED if in the decision step) |
| `state_prompt_divergence` | SUSPECTED at the decision prompt: an inline `key: value` disagrees with the newest recorded state value |
| `token_budget_total` / `token_share_*` | CONFIRMED (UNRESOLVED if model unknown) |
| `superseded_value.*` | SUSPECTED |
| `supersession_marker` | CONFIRMED |
| `duplicate_segment` | CONFIRMED |
| `contradictory_value.*` | CONFIRMED (documented extraction limit) |
| `ungrounded_argument` | CONFIRMED (exact-substring) |
| `message_id_gaps`, `stale_timestamp`, `retrieval_staleness`, `partial_chunk` | **UNRESOLVED** — not recorded |

</details>

## The legacy report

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

Each hypothesis carries an explicit ranking tuple (confirmed-in-anchor,
distance to anchor, downstream consumption, contradiction count, novelty,
severity) stored in the JSON output (`rank_tuple`, `rank_reason`).
`Report.content_hash` makes reports from identical inputs byte-stable, so they
are safe to diff in CI. JSON output conforms to
`agent_forensics/report/report_schema.json`. Details of both report formats are
in [docs/report-format.md](report-format.md).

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

Runs are persisted in a relational schema via SQLAlchemy 2.0. More detail is in
[docs/storage.md](storage.md).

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
| `raw_events` | Raw callback payloads |
| `schema_meta` | Schema version |

Every table has UTC `created_at`; every child table has an `ON DELETE CASCADE`
`workflow_run_id` FK and an `ordinal` for lossless reconstruction. `graph_id` is a
derived topology hash, indexed for baseline lookup. Timezones are always UTC
(tz-aware on SQLite too) and UUIDs are native on Postgres, `VARCHAR(36)` elsewhere.

## Faultlab

`agent_forensics/faultlab` is the synthetic benchmark of this pipeline: 28 faults
x 2 variants plus controls, run through the LangGraph reference agent with a
deterministic scripted model, then analysed with the legacy detectors and report.

```bash
python -m agent_forensics.faultlab.cli list      # inspect the fault catalog
python -m agent_forensics.faultlab.cli run       # run baselines + faulty runs
python -m agent_forensics.faultlab.cli report    # detection rate, FP, Wilson CI
```

The canonical path has its own, smaller evaluation suite:
`python -m scripts.eval_fixtures`; see [docs/detectors.md](detectors.md) and the
[README](../README.md).
