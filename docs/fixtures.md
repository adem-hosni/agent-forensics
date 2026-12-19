# Fixture agents and detector gap analysis

For the **legacy** lane (see [architecture.md](architecture.md#two-analysis-paths)):
`fixtures/` also contains a suite of small, deliberately-broken customer-support agents.
Each plants **exactly one** root cause that is known with certainty, shipped as a
recorded golden run under `fixtures/recordings/<agent_id>/run.json` plus a
`manifest.json` (in `fixtures/agents/manifests/`) describing the failure, the
expected correct/actual-wrong outcome, the expected detector findings, and whether
the current deterministic rules can find it.

The shared domain (orders, customers, refund policy, KB) lives in
`fixtures/domain/` (tools + `data.json`). Every agent runs offline with a scripted
fake model (`fixtures/fake_model.py`) — no API keys, no network, byte-identical
recordings apart from normalised ids/timestamps (`fixtures/determinism.py`).

These agents exercise the **legacy** detectors (`analysis/`). The canonical
fixture suite (`fixtures/canonical/`, evaluated by `python -m scripts.eval_fixtures`)
is a separate set of traces; see [detectors.md](detectors.md).

| Agent | Failure class | Detectable today (legacy pipeline) |
| --- | --- | --- |
| `A01_clean_control` | none (must yield zero findings) | control |
| `A02_wrong_tool_selection` | wrong tool (class 2) | yes (`tool_selection.intent_tool_match`) |
| `A03_stale_context` | context (class 3) | yes (`context_checks.state_prompt_divergence`) |
| `A04_silent_tool_failure` | silent drift (class 4) | yes (`tool_drift`) |
| `A05_truncated_response` | truncation | yes (`llm_response`) |
| `A06_incorrect_reasoning` | incorrect reasoning (class 5) | no (by design) |
| `A07_missing_context` | context (class 3) | partial (`context_checks`) |
| `A08_empty_response_no_tool_call` | empty response + tool call in the reasoning channel | yes (`empty_response`, `reasoning_channel_tool_call`) |
| `A09_repeated_tool_call_loop` | repeated identical tool call | yes (`llm_response` `repeated_tool_call`, `degenerate_output`, `context_checks.duplicate_segment`, `behavioral.final_answer_unusable`) |
| `A10_repeated_failing_tool_call` | repeated failing tool call | yes (`llm_response` `repeated_tool_call`, `ignores_tool_error`, `degenerate_output`, `context_checks.duplicate_segment`, `behavioral.final_answer_unusable`) |

`A09_repeated_tool_call_loop_control` and `A10_repeated_failing_tool_call_control`
are negative controls: same graph, no planted fault, must stay clean.

```bash
python -m fixtures.agents list           # list agents + ground truth
python -m fixtures.agents run all        # record every agent (write goldens)
python -m fixtures.agents run A04_silent_tool_failure
python -m fixtures.agents evaluate       # run + compare to manifests, exit != 0 on miss
```

`evaluate` exits non-zero if any agent whose manifest says
`detectable_by_current_rules: true` does not match its manifest.

## Gap analysis

The full analysis of what each detector finds, the proposed new detectors, and
the two detector false-positive bugs found lives in [GAP_REPORT.md](../GAP_REPORT.md).
`docs/eval-report.md` is an earlier read-only audit of the repository against
`AGENTS.md`; several findings in it have since been fixed (the test suite is
green, dependencies are declared, evidence references resolve via
`analysis/refs.py`), so read it as history rather than current status.
`docs/capture-audit.md` audits the recorder against the A08 dependency.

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

## Canonical fixtures (`fixtures/canonical/`)

- `fixtures/canonical/<group>/<name>/{trace.json,expected.json}` — hand-authored
  and recorder-exported canonical traces, regenerated deterministically with
  `python -m fixtures.canonical.generate`. Groups: `healthy`, `empty_response`,
  `truncation`, `invalid_tool_args`, `loop`, `tool_output_drift`,
  `empty_tool_output`, `premature_termination`, `causal_chains`, `recordings`,
  `importers`, `real`.
- `fixtures/canonical/importers/` — sample OTel GenAI and OpenInference span
  files (written as JSON, no network).
- `fixtures/canonical/real/<name>/trace.json` — real traces for manual review
  and, with an optional `expected.json`, for scoring; see
  `fixtures/canonical/real/README.md`. Write a redacted copy with
  `agent-forensics redact trace.json -o out.json`, review it for domain data,
  and never commit customer data.

### Adding a canonical fixture

1. Add a builder function to `fixtures/canonical/generate.py` (use
   `fixtures/canonical/builder.py: TraceBuilder`) and register it in `FIXTURES`
   with the exact expected findings (`failure_type`, `status`, `steps`).
2. Run `python -m fixtures.canonical.generate`.
3. Run `python -m scripts.eval_fixtures` and, only if the new fixture is meant
   to change the baseline, `python -m scripts.eval_fixtures --update`.
4. Run `python -m pytest -q tests/canonical`.
