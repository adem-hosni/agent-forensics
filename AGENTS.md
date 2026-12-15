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

- Done: the trace recorder (capture, processor, storage), nine deterministic
  detectors (`llm_response`, `config_diff`, `tool_drift`, `prompt_diff`,
  `context_checks`, `tool_selection`, `behavioral`, `claims`, `missing_steps`), the ranking/report
  layer, replayable regression cases, and the faultlab benchmark. Evidence references
  resolve to recorded records (`analysis/refs.py`), and a confirmed finding that
  was not consumed downstream yields a `CONFIRMED` hypothesis
  (`Report.confirmed_hypotheses`).
- `llm_response` implements the full R01–R20 response-anomaly rule set:
  truncation/limits (R01–R04), empty/refusal (R05–R06), structured output
  (R07–R10), tool calls (R11–R15), repetition (R16–R17), cross-call
  consistency (R18 drift via `tool_drift`, R19 ignores-tool-error) and R20
  `reasoning_channel_tool_call` (a call-shaped string in a configurable
  reasoning/analysis extra naming a declared tool while the parsed message has
  no tool_calls; SUSPECTED, UNRESOLVED if the tool is not in `bound_tools`).
  Per-call rules live in `_RULES`, within-run rules in `_RUN_RULES`; thresholds
  and the R20 field list / pattern in `AnomalyConfig` (`reasoning_call_fields`,
  `reasoning_call_pattern`).
- `tool_selection` adds `intent_tool_match` (class 2): the user request names
  one tool's object unambiguously (hint words in `intent_noun_hints` map to a
  bound tool and appear in no other tool's description) but the model chose a
  tool whose description shares no request content word — SUSPECTED. Stays
  silent on ambiguous hints, on a plausibly-matching choice, and when the chosen
  tool is the signaled one.
- `context_checks` adds `state_prompt_divergence` (class 3): an inline
  `key: value` in the prompt that disagrees with the newest recorded state value
  (`state_history` / `final_state`; shortest state path wins) — SUSPECTED at the
  decision prompt. Gated by `ContextChecksConfig.state_divergence_enabled`.
- Canonical path (`agent_forensics/canonical`, console script `agent-forensics`):
  versioned trace schema (`trace_schema_version: "1"`), recorder exporter, OTel
  GenAI / OpenInference importers, seven deterministic detectors, one shared
  status function, causal-chain linking, text/md/json reports, `--redact`.
  Tests: `tests/canonical` (186). Fixtures: `fixtures/canonical` (regenerate
  with `python -m fixtures.canonical.generate`); gate:
  `python -m scripts.eval_fixtures` (0 findings on healthy runs).
- Next: broaden class-1/class-5 coverage beyond the bounded final-answer checks
  (detecting a fluent but wrong answer needs an oracle, i.e. an opt-in LLM
  call; see `docs/eval-report.md`).
- Not started: framework adapters other than LangGraph. Behavioral wrongness
  (class 1) is only partly covered by `behavioral` (`final_answer_unusable`,
  `final_answer_contradicts_tool_status`); a fluent wrong answer stays
  `UNRESOLVED` by design (A06). Every fixture except A06 and A07 (partial) is now
  caught deterministically.

## 9. Conventions

- Language: Python.
- Every detector ships with tests using recorded fixtures, including at least one case where it must not fire.
- No silent failures in the analysis code. Surface errors explicitly.
- Do not add dependencies without stating why.
- Do not add LLM calls without explicit approval.
- Commit every change to the repository when the task or phase is complete,
  one commit per logical change. Never push.
- Commit at each step, not once at the end: stage and commit as you finish each
  step (fixture, rule, test, docs), so no commit becomes too big. Keep one commit
  per logical change even when a step is small.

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
├── cli.py, __main__.py   # python -m agent_forensics command dispatch
├── workflow.py           # demo LangGraph used for manual capture tests
├── storage/              # SQLAlchemy persistence
│   ├── models.py         # ORM tables
│   ├── store.py          # SqlAlchemyStore save/load/list/baselines
│   ├── types.py          # UTCDateTime, UUIDType, JSONType
│   └── ids.py            # compute_graph_id (topology hash)
├── analysis/             # deterministic detectors
│   ├── findings.py       # Finding, Evidence, FindingBundle, FindingStatus
│   ├── refs.py           # evidence indexing, finalize, resolve
│   ├── config.py         # AnomalyConfig (llm_response thresholds)
│   ├── extract.py        # safe accessors over LLMCall.responses
│   ├── finish_reasons.py # provider finish-reason normalization
│   ├── llm_response.py   # response-anomaly detector
│   ├── config_diff.py    # config fingerprint diff vs baselines
│   ├── tool_drift.py     # tool-output drift rules
│   ├── tool_profiles.py  # learn/save/load per-tool profiles
│   ├── prompt_diff.py    # assembled-prompt segment diff
│   ├── context_checks.py # context-quality checks
│   ├── tool_selection.py # wrong-tool-selection detector (class 2)
│   ├── tool_selection_config.py # ToolSelectionConfig thresholds
│   ├── behavioral.py     # bounded final-answer checks (classes 1 & 5)
│   ├── behavioral_config.py # BehavioralConfig thresholds
│   ├── segments.py       # shared prompt segmentation
│   ├── diff_cli.py       # config-diff CLI
│   ├── tool_drift_cli.py # tool-drift CLI
│   ├── prompt_diff_cli.py# prompt-diff CLI
│   └── *_config.py       # detector thresholds
├── report/               # evidence -> ranked hypotheses
│   ├── engine.py         # build_report orchestration
│   ├── builders.py       # anchor, linking, ranking, coverage
│   ├── model.py          # Report, Hypothesis, CoverageMatrix, RankTuple
│   ├── render.py         # markdown / JSON rendering
│   ├── config.py         # ReportConfig
│   └── cli.py            # report subcommand
├── canonical/            # framework-neutral canonical-trace analysis path
│   ├── schema.py         # v1 trace models + validate_trace (path-based errors)
│   ├── recorder_export.py# WorkflowTrace / dict -> canonical trace
│   ├── findings.py       # Finding/Candidate, derive_status, causal chains, ranking
│   ├── detectors.py      # empty_response, truncation, invalid_tool_args, loop,
│   │                     #   tool_output_drift, empty_tool_output, premature_termination
│   ├── provider_data.py  # raw finish-reason values per provider (unverified data)
│   ├── providers.py      # classify_finish, provider_from_model/record
│   ├── report.py         # analyze_trace + text/markdown render
│   ├── redaction.py      # --redact placeholders
│   ├── config.py         # DetectorConfig (loop threshold), RedactionConfig
│   ├── __main__.py       # agent-forensics CLI: analyze / import / validate
│   └── importers/        # otel_genai.py, openinference.py
├── cases/                # replayable regression cases
│   ├── exporter.py       # export_case
│   ├── harness.py        # decision/full-run case execution
│   ├── adapter.py        # RecordedToolStub, arg hashing
│   ├── assertions.py     # finding/user assertions
│   ├── scrubbing.py      # stable redaction placeholders
│   ├── config.py         # CaseExportConfig
│   └── validation.py     # case directory checks
└── faultlab/             # synthetic fault benchmark
    ├── faults.py         # 28 faults x 2 variants
    ├── injectors.py      # RunContext + InjectedModel
    ├── fake_model.py     # ScriptedChatModel
    ├── reference_agent.py# deterministic ReAct reference graph
    ├── runner.py         # baselines + faulty runs
    ├── metrics.py        # detection rate, FP, Wilson CI, gate
    ├── report.py         # benchmark report rendering
    ├── storage.py        # ResultStore for benchmark results
    └── cli.py            # list/run/report

examples/                 # capture demos (simple, LLM, mock LLM, end-to-end)
                          #   warehouse_restock_agent.py: full pipeline, fake LLM,
                          #   silent tool-drift regression (class 4)
fixtures/                 # deliberately-broken agents + detector gap analysis
├── domain/               # shared order/customer/refund/KB tools + data.json
├── fake_model.py         # scriptable ScriptedChatModel (truncation, invalid args)
├── determinism.py        # normalize UUIDs/timestamps/addresses for golden compare
├── detector_scan.py      # run all detectors on a trace (mirrors report engine)
├── harness.py            # run_agent / freeze_all (record + persist + scan)
├── manifests.py          # load manifests, manifest-vs-actual comparison
├── recordings/           # golden normalised runs per agent (run.json)
└── agents/               # A01..A10 modules, registry.py, __main__.py CLI, manifests/
tests/                    # pytest suite for storage, detectors, report, cases, faultlab
                          #   tests/canonical/: schema, findings, detectors, importers,
                          #   CLI/redaction, eval baseline
fixtures/canonical/       # canonical trace.json + expected.json per case, importers/,
                          #   recordings/ (exported recorder goldens); builder.py, generate.py
scripts/                  # eval_fixtures.py + baseline.json (recall/healthy gate)
                          #   test_fixture_agents.py: golden/determinism/coverage
GAP_REPORT.md             # what the detector finds vs misses in the fixture agents
docs/architecture.md      # detailed module/flow reference
conftest.py               # pytest collect-ignore for generated demo artifacts
pyproject.toml            # metadata, dependencies, pytest config
README.md                 # detector/report/usage reference (partly stale)
trace_*.json              # recorded trace fixtures
```

### Key modules

| Path | Responsibility | Main public API | Depends on |
| --- | --- | --- | --- |
| `agent_forensics/capture.py` | Wrap a compiled graph and record it | `LangGraphCapture`, `.ainvoke`, `.invoke`, `.to_dict` | langgraph, events, processor, utils |
| `agent_forensics/processor.py` | Convert v2 callback events into records | `EventProcessor.process_event` | events, utils, langchain-core |
| `agent_forensics/events.py` | Internal trace schema | `WorkflowTrace`, `NodeExecution`, `ToolCall`, `LLMCall`, `StateSnapshot`, `ErrorRecord` | pydantic |
| `agent_forensics/storage/store.py` | Persist and query runs | `SqlAlchemyStore.save_trace/load/list_runs/list_successful_baselines` | sqlalchemy, events, models |
| `agent_forensics/analysis/llm_response.py` | Detect malformed/empty/blocked model output | `detect_llm_response_anomalies` | events, findings, extract |
| `agent_forensics/analysis/findings.py` | Detector output models | `Finding`, `Evidence`, `FindingBundle`, `FindingStatus` | pydantic |
| `agent_forensics/analysis/refs.py` | Index, finalize and resolve evidence references | `finalize_findings`, `resolve_evidence`, `index_path` | events, findings |
| `agent_forensics/analysis/config_diff.py` | Compare failing run config to baselines | `diff_config_fingerprints` | events, findings |
| `agent_forensics/analysis/tool_drift.py` | Flag tool-output shape/type/range changes | `detect_tool_output_drift` | events, findings, tool_profiles |
| `agent_forensics/analysis/prompt_diff.py` | Diff assembled prompt segments vs baseline | `diff_assembled_prompts` | events, findings, segments |
| `agent_forensics/analysis/context_checks.py` | Check context quality on one run | `detect_context_issues` | events, findings, segments |
| `agent_forensics/analysis/tool_selection.py` | Detect wrong tool selection (class 2) | `detect_wrong_tool_selection` | events, extract, findings, refs, tool_selection_config |
| `agent_forensics/analysis/behavioral.py` | Bounded final-answer checks (classes 1 & 5) | `detect_final_answer_issues` | events, extract, findings, refs, behavioral_config |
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
   `WorkflowTrace` (`events.py`). When a superstep aborts, a completed node's
   output is recovered from the graph's `on_chain_stream` chunk, because
   LangGraph emits no `on_chain_end` for it.
3. `capture.py` enriches the trace from checkpoint history and final state,
   then sets `graph_topology`, `final_output`, `completed`, and `failed`.
4. `SqlAlchemyStore.save_trace` (`storage/store.py`) writes the trace to
   `workflow_runs` plus child tables (`storage/models.py`), including raw
   callback payloads in `raw_events`.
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
| `Evidence` | `agent_forensics/analysis/findings.py` | Resolvable reference to one recorded value |
| `Report`, `Hypothesis`, `RankTuple` | `agent_forensics/report/model.py` | Ranked output |
| ORM tables | `agent_forensics/storage/models.py` | Persistence schema |

### Entry points and commands

Verified with `.venv/Scripts/python.exe` (created with Python 3.13):

```
python -m agent_forensics --help                         # exit 0
python -m agent_forensics.faultlab.cli list              # exit 0
python -m agent_forensics.analysis.tool_drift_cli --help # exit 0
python -m agent_forensics.analysis.prompt_diff_cli --help# exit 0
python -m pytest -q                                      # exit 0: 804 passed
python -m pytest -q --ignore=tests/test_faultfab.py      # exit 0: 793 passed
python -m fixtures.agents evaluate                       # exit 0: 8 fixtures, all match
python -m fixtures.agents run all                        # exit 0: writes goldens
python -m ruff check .                                   # exit 0: All checks passed
PYTHONPATH=. python examples/real_world_demo.py          # exit 0
.venv/Scripts/python.exe examples/complex_support_agent.py  # exit 0 (capture -> report)
.venv/Scripts/python.exe examples/warehouse_restock_agent.py # exit 0 (full pipeline, fake LLM)
```

- Run: `python -m agent_forensics <command>` (ingest, list, show, delete,
  analyze, report, prompt-diff, profiles, diff, case).
- Test: `python -m pytest -q` (804 tests; `test_faultfab.py` is included).
- Coverage: `python -m pytest -q --cov=<target> --cov-report=term-missing`
  per target. `--cov=agent_forensics.analysis.tool_selection` and
  `--cov=agent_forensics.analysis.behavioral` reach 99–100%. Whole-suite
  coverage that touches the SQLite store currently crashes inside SQLAlchemy's
  C cache-key extension under coverage (`TypeError: 'InternalTraversal' object
  is not callable`) with SQLAlchemy 2.1.10 / Python 3.13; this is an external
  tooling incompatibility, not a test failure. Run non-DB targets with `--cov`;
  run the full suite without it.
- Lint: `python -m ruff check .` (ruff, configured in `pyproject.toml` as the
  `dev` extra). Rule set is correctness-focused (`E9`, `F`) with `F401` ignored;
  style/pyupgrade rules are intentionally off. `--output-format concise` lists
  violations. Install with `pip install ruff`. The gate was clean at the time of
  writing (10 pre-existing findings across store/metrics/claims/examples/fixtures
  fixed in the lint commit).

### Known gaps and open questions

- Evidence references carry `run_id` / `baseline_run_id` / indexed `field_path`
  and are validated by `analysis/refs.py`; any detector evidence that cannot
  resolve to a recorded value raises `EvidenceResolutionError`.
- Report schema is `2.0.0`; `report.render.validate_json` upgrades schema-1.x
  evidence by filling the report's run id.
- The bound tool list is captured per LLM call from the graph's ToolNode
  (`bound_tools_source="graph_tool_node"`), or from an explicit
  `LangGraphCapture(bound_tools=...)`; the callback API itself does not expose
  `bind_tools` arguments.
- `raw_events` stores every raw callback payload untruncated; tool
  `raw_tool_output` stores the exact string before parsing, and
  `parsed_output` stores the JSON parse. Parsed output is JSON-only (no
  schema-aware coercion).
- Several detector rules deliberately emit UNRESOLVED because message ids,
  fact timestamps, retrieval metadata, and chunk metadata are not recorded.
- `run_full_run_case` (`cases/harness.py`) evaluates the exporter's
  `no_drift_against_profile` assertions against the case's pinned
  `profiles/*.json`; hard drift findings fail the replay. It still only
  post-checks `llm_response` for decision-mode-style response assertions.
- Detector tests mostly build Pydantic models in code; only the top-level
  fixtures in `trace_*.json` are recorded traces.
- No migration framework; `schema_meta.version` is `"4"`. `_bootstrap` performs
  an additive `ALTER TABLE` migration from v1 (new columns are nullable; old
  rows load with explicit defaults).
- Accepted capture limits (not bugs, by design): a node calling an LLM/HTTP
  client directly (bypassing LangChain) emits no callbacks and is invisible
  except as a plain `on_chain_start/end`; an exception a user catches inside
  their own node produces no event and is not recorded. `capture.astream`
  streams events while recording; `raise_on_error` defaults to True and an
  `on_partial` sink can persist a partial trace on failure.
- Framework boundary: `agent_forensics/adapter.py` defines the `Recorder`
  Protocol; only `capture.py`/`processor.py` may import LangGraph/LangChain.
  A test asserts no downstream module imports langgraph.
- Performance scales with data volume, not algorithm sense: a chat run re-sends
  the growing message list each turn, so stored bytes are O(N^2) in turns.
  See `docs/architecture.md` for measured 100/300/500-step numbers.

Deeper detail: `docs/architecture.md`. The recorder-vs-four-requirements audit
(prompts, raw response incl. provider extras, state transitions, errors),
measured against the A08 recording, is in `docs/capture-audit.md`.

## 11. Rules for maintaining this file

- Write only what you verified by reading the code. Do not infer or guess. If unsure, put it under "Known gaps and open questions."
- Use real file paths.






