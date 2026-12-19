# Regression cases (legacy pipeline)

Freeze a diagnosed failure into a replayable pytest case. This feature belongs
to the legacy stored-run pipeline (`pip install "agent-forensics[langgraph,store]"`).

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

Where it lives:

| Path | Responsibility |
| --- | --- |
| `agent_forensics/cases/exporter.py` | `export_case(...)` writes the case directory |
| `agent_forensics/cases/harness.py` | `run_decision_case`, `run_full_run_case` |
| `agent_forensics/cases/adapter.py` | `RecordedToolStub`, `canonical_args_hash`, `wrap_langchain_tools` |
| `agent_forensics/cases/assertions.py` | finding / user assertion evaluation |
| `agent_forensics/cases/scrubbing.py` | stable `[REDACTED_<8-hex>]` placeholders |
| `agent_forensics/cases/validation.py` | `validate_case(dir)` directory contract |
| `agent_forensics/cases/cli.py` | `case export \| validate \| list` |

Known limitation: the bound tool list per LLM call is captured only when the
graph uses a ToolNode or `LangGraphCapture(bound_tools=...)` was supplied; when
it is incomplete `case.json.bound_tools_complete` is `false` and "chosen tool ∈
bound list" assertions degrade to UNRESOLVED.

A runnable end-to-end example that records baselines, injects a silent
tool-drift regression, builds a report and freezes the failure into a case is
`examples/warehouse_restock_agent.py` (needs the `[langgraph,store]` extras).
