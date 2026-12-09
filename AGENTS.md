# AGENTS.md — AI Agent Forensics & Debugging Platform

## 1. What this project is

Post-execution forensic investigation for AI agents. It answers: "Why did the agent behave incorrectly?" after a run has finished.

It is not an observability dashboard. Existing tools (LangSmith, Langfuse, Braintrust) show what happened in an execution. This project closes the gap between seeing what happened and understanding why the agent was wrong.

## 2. Scope

- Phase 1: LangGraph only.
- Later: other agent frameworks.
- Framework-specific code must stay behind an adapter boundary. Core analysis logic must not import LangGraph types directly.

## 3. Failure classes the system must detect

1. Behavioral failures: the run completes successfully but the answer or action is wrong.
2. Wrong tool selection: the agent picked a tool that was available but inappropriate.
3. Context problems: the assembled prompt contained stale, missing, truncated, or contradictory content.
4. Silent tool failures: a tool's response format changed or degraded and no error was raised.
5. Incorrect reasoning on valid data: inputs were correct, the model's conclusion was not.

## 4. Data captured by the recorder (already built)

- Fully assembled prompts, exactly as sent to the model
- LLM requests and raw responses
- Tool selection, tool inputs, raw tool outputs
- State transitions and state diffs between steps
- Parsed outputs
- Errors and exceptions
- Execution timelines and relationships between operations

Rules:

- Raw captured data is the source of truth. Never mutate or discard it.
- Derived data (parsed, normalized, summarized) must be stored separately and traceable back to its raw source.

## 5. Design constraints

- Minimize extra LLM calls. The initial product is deterministic.
- Approved techniques: execution reconstruction, consistency checks, rule-based detection.
- Any feature that needs an LLM call must be optional, clearly isolated, and justified in a comment or doc.
- Prefer explainable logic. Every finding must be traceable to specific recorded data.

## 6. Output contract

The system outputs ranked root-cause hypotheses. Each hypothesis contains:

- A description of the suspected cause
- Supporting evidence (references to recorded data)
- Contradicting evidence (references to recorded data)
- A status, exactly one of:
  - `confirmed`: directly demonstrated by recorded data
  - `suspected`: consistent with the data but not demonstrated
  - `unresolved`: the data cannot determine the cause

Rules:

- Never present a suspected cause as confirmed.
- Never hide contradicting evidence.
- Reporting "unresolved" is a valid, credible outcome.

## 7. Architecture principles

- Detectors are small, deterministic, independently testable units.
- A detector consumes recorded execution data and emits evidence items. It does not emit final conclusions.
- A separate ranking layer turns evidence into hypotheses.
- Framework adapters translate framework-specific data into the internal execution model. Nothing downstream depends on the framework.
- Evidence items must carry stable references to the source record (run, step, and field).

## 8. Current status

- Done: execution data capture (recorder).
- Next: LLM-response-anomaly detector.
- Not started: other detectors, ranking layer, report output, additional framework adapters.

## 9. Conventions

- Language: Python.
- Every detector ships with tests using recorded fixtures, including at least one case where it must not fire.
- No silent failures in the analysis code. Surface errors explicitly.
- Do not add dependencies without stating why.
- Do not add LLM calls without explicit approval.

## 10. Codebase map (maintained by the agent)
<!-- Agent: populate and maintain this section. Rules below. -->

### Structure

```
agent_forensics/          # importable package
├── capture.py            # LangGraphCapture: stream events, enrich, build trace
├── processor.py          # raw event dicts -> Pydantic records
├── events.py             # all trace data models
├── exporters.py          # BaseExporter, JSONExporter, ConsoleExporter
├── utils.py              # jsonable_encoder (never raises, UTC ISO-8601)
├── tools.py              # forensic_tool decorator for exact raw outputs
├── cli.py, __main__.py   # python -m agent_forensics command dispatch
├── workflow.py           # demo LangGraph used for manual capture tests
├── storage/              # SQLAlchemy persistence
│   ├── models.py         # ORM tables
│   ├── store.py          # SqlAlchemyStore save/load/list/baselines
│   ├── types.py          # UTCDateTime, UUIDType, JSONType
│   └── ids.py            # compute_graph_id (topology hash)
├── analysis/             # deterministic detectors
│   ├── findings.py       # Finding, Evidence, FindingBundle, FindingStatus
│   ├── llm_response.py   # response-anomaly detector
│   ├── config_diff.py    # config fingerprint diff vs baselines
│   ├── tool_drift.py     # tool-output drift rules
│   ├── tool_profiles.py  # learn/save/load per-tool profiles
│   ├── prompt_diff.py    # assembled-prompt segment diff
│   ├── context_checks.py # context-quality checks
│   ├── segments.py       # shared prompt segmentation
│   └── *_config.py       # detector thresholds
├── report/               # evidence -> ranked hypotheses
│   ├── engine.py         # build_report orchestration
│   ├── builders.py       # anchor, linking, ranking, coverage
│   ├── model.py          # Report, Hypothesis, CoverageMatrix, RankTuple
│   ├── render.py         # markdown / JSON rendering
│   └── cli.py            # report subcommand
├── cases/                # replayable regression cases
│   ├── exporter.py       # export_case
│   ├── harness.py        # decision/full-run case execution
│   ├── adapter.py        # RecordedToolStub, arg hashing
│   ├── assertions.py     # finding/user assertions
│   ├── scrubbing.py      # stable redaction placeholders
│   └── validation.py     # case directory checks
└── faultlab/             # synthetic fault benchmark
    ├── faults.py         # 24 faults x 2 variants
    ├── injectors.py      # RunContext + InjectedModel
    ├── fake_model.py     # ScriptedChatModel
    ├── reference_agent.py# deterministic ReAct reference graph
    ├── runner.py         # baselines + faulty runs
    ├── metrics.py        # detection rate, FP, Wilson CI, gate
    └── cli.py            # list/run/report

examples/                 # capture demos (simple, LLM, mock LLM, end-to-end)
tests/                    # pytest suite for storage, detectors, report, cases, faultlab
docs/architecture.md      # detailed module/flow reference
pyproject.toml            # project metadata only (no deps or tool config)
README.md                 # detector/report/usage reference (partly stale)
PROJECT_STATE.md          # capture-layer history (stale for later layers)
trace_*.json              # recorded trace fixtures
```

### Key modules

| Path | Responsibility | Main public API | Depends on |
| --- | --- | --- | --- |
| `agent_forensics/capture.py` | Wrap a compiled graph and record it | `LangGraphCapture`, `.ainvoke`, `.invoke`, `.to_dict` | langgraph, events, processor, utils |
| `agent_forensics/processor.py` | Convert v2 callback events into records | `EventProcessor.process_event` | events |
| `agent_forensics/events.py` | Internal trace schema | `WorkflowTrace`, `NodeExecution`, `ToolCall`, `LLMCall`, `StateSnapshot`, `ErrorRecord` | pydantic |
| `agent_forensics/storage/store.py` | Persist and query runs | `SqlAlchemyStore.save_trace/load/list_runs/list_successful_baselines` | sqlalchemy, events, models |
| `agent_forensics/analysis/llm_response.py` | Detect malformed/empty/blocked model output | `detect_llm_response_anomalies` | events, findings, extract |
| `agent_forensics/analysis/config_diff.py` | Compare failing run config to baselines | `diff_config_fingerprints` | events, findings |
| `agent_forensics/analysis/tool_drift.py` | Flag tool-output shape/type/range changes | `detect_tool_output_drift` | events, findings, tool_profiles |
| `agent_forensics/analysis/prompt_diff.py` | Diff assembled prompt segments vs baseline | `diff_assembled_prompts` | events, findings, segments |
| `agent_forensics/analysis/context_checks.py` | Check context quality on one run | `detect_context_issues` | events, findings, segments |
| `agent_forensics/report/engine.py` | Rank evidence into hypotheses | `build_report` | analysis, events, builders |
| `agent_forensics/report/render.py` | Render the report | `render_markdown`, `render_json` | report.model |
| `agent_forensics/cases/exporter.py` | Freeze a run into a replayable case | `export_case` | report, storage, adapter |
| `agent_forensics/cases/harness.py` | Execute a case with a user adapter | `run_decision_case`, `run_full_run_case` | cases, analysis |
| `agent_forensics/faultlab/runner.py` | Run baselines/faults end-to-end | `run_plan`, `run_scenario` | capture, report, injectors |
| `agent_forensics/cli.py` | Top-level CLI dispatch | `main` | storage, report, cases |

### Data flow

1. `LangGraphCapture.ainvoke` (`capture.py`) streams `graph.astream_events(version="v2")`.
2. `EventProcessor` (`processor.py`) turns each event into `NodeExecution`,
   `ToolCall`, `LLMCall`, `StateSnapshot`, or `ErrorRecord` inside a
   `WorkflowTrace` (`events.py`).
3. `capture.py` enriches the trace from checkpoint history and final state,
   then sets `graph_topology`, `final_output`, `completed`, and `failed`.
4. `SqlAlchemyStore.save_trace` (`storage/store.py`) writes the trace to
   `workflow_runs` plus child tables (`storage/models.py`).
5. A detector in `analysis/` consumes the trace plus optional baselines and
   returns a `FindingBundle` (`analysis/findings.py`).
6. `build_report` (`report/engine.py`) runs all detectors, links findings via
   `report/builders.py`, ranks hypotheses, and returns a `Report`.
7. `report/render.py` emits markdown or JSON; `report/cli.py` handles exit codes.
8. `cases/exporter.py` freezes a diagnosed step into a replayable pytest case.

### Data models

| Model | File | Purpose |
| --- | --- | --- |
| `WorkflowTrace` | `agent_forensics/events.py` | One complete recorded run |
| `NodeExecution` | `agent_forensics/events.py` | One graph node execution |
| `ToolCall` | `agent_forensics/events.py` | One tool invocation and its outputs |
| `LLMCall` | `agent_forensics/events.py` | One model request/response |
| `StateSnapshot` | `agent_forensics/events.py` | One checkpoint state |
| `ErrorRecord` | `agent_forensics/events.py` | One captured error |
| `Finding`, `FindingBundle`, `FindingStatus` | `agent_forensics/analysis/findings.py` | Detector output |
| `Report`, `Hypothesis`, `RankTuple` | `agent_forensics/report/model.py` | Ranked output |
| ORM tables | `agent_forensics/storage/models.py` | Persistence schema |

### Entry points and commands

Verified with `.venv/Scripts/python.exe` (created with Python 3.13):

```
python -m agent_forensics --help                         # exit 0
python -m agent_forensics.faultlab.cli list              # exit 0
python -m agent_forensics.analysis.tool_drift_cli --help # exit 0
python -m agent_forensics.analysis.prompt_diff_cli --help# exit 0
python -m pytest -q                                      # exit 2 (faultlab import error)
python -m pytest -q --ignore=tests/test_faultfab.py      # exit 1: 107 passed, 1 failed
PYTHONPATH=. python examples/real_world_demo.py          # exit 1 (serialization bug)
```

- Run: `python -m agent_forensics <command>` (ingest, list, show, delete,
  analyze, report, prompt-diff, profiles, diff, case).
- Test: `python -m pytest -q --ignore=tests/test_faultfab.py`.
- Lint: not configured. `pyproject.toml` has no lint/test tool sections and no
  linter is installed; no lint command was verified.

### Known gaps and open questions

- `tests/test_faultfab.py` and `faultlab/runner.py` import top-level
  `faultlab`, but the package is `agent_forensics.faultlab`; the full pytest
  run fails collection and the faultlab CLI fails at run time.
- `test_state_attribution.py::test_routing_raises_exception` fails under the
  installed LangGraph version (`state_updates` is `{}`).
- `pyproject.toml` lists no runtime or test dependencies despite importing
  langgraph, langchain-core, sqlalchemy, and pydantic.
- `SqlAlchemyStore.save_trace` stores message objects without encoding;
  `examples/real_world_demo.py` fails with
  `TypeError: Object of type HumanMessage is not JSON serializable`.
- The bound tool list per LLM call is not recorded, so case assertions about
  tool availability and `llm.unknown_tool` stay UNRESOLVED.
- `README.md` references `python -m agent_forensics.analysis.cli`, which does
  not exist in the tree.
- Several detector rules deliberately emit UNRESOLVED because message ids,
  fact timestamps, retrieval metadata, and chunk metadata are not recorded.
- No migration framework; `schema_meta.version` is `"1"`.
- Declared-but-unimplemented faultlab faults are listed as TODO comments in
  `faultlab/faults.py`.

Deeper detail: `docs/architecture.md`.

## 11. Rules for maintaining this file

- Write only what you verified by reading the code. Do not infer or guess. If unsure, put it under "Known gaps and open questions."
- Use real file paths.
