# Good first issues

Drafts derived from real gaps in `GAP_REPORT.md`, `docs/eval-report.md`,
`docs/audit-notes.md`, `docs/fixtures.md` and code TODOs. Each is scoped for a
newcomer in under a day. The maintainer can create them with the `gh issue
create` commands in [LAUNCH_CHECKLIST.md](LAUNCH_CHECKLIST.md#68-when-to-create-these-issues).

---

## 1. Fix `config_diff.tools.removed.*` false positive for description-less tools

**Why**: `analysis/config_diff.py` stores `tool_descriptions[name] = None` for a
tool whose recorded metadata has no `description`, and the "removed" branch
tests `if f_desc is None and base_descs:` — so every description-less tool is
reported as "invoked in baselines only" whenever baselines exist (A04 surfaces
it; see `GAP_REPORT.md` §3).

**Scope**: treat "present without description" differently from "absent" (e.g.
test `name not in cfg_f.tool_descriptions`, or key the dict only for invoked
tools). Add a regression test with a description-less tool present in both runs.

**Acceptance criteria**
- A run whose tools lack descriptions and a baseline with described tools no
  longer emits `config_diff.tools.removed.*` for tools both runs called.
- `python -m pytest -q tests/test_config_diff_detector.py` passes with the new
  test; `python -m fixtures.agents evaluate` still matches every manifest.
- `GAP_REPORT.md` §3 updated to say it is fixed.

## 2. Fix `context_checks.state_message_not_in_prompt` firing on every run

**Why**: the rule compares the decision prompt with `final_state.messages`,
which contains the answer produced *after* that prompt, so it fires on every
completed run and is only demoted by the anchor rule (`GAP_REPORT.md` §3).

**Scope**: compare against the state snapshot taken *before* the decision step,
or exclude the run's own terminal answer. Keep one test that it still fires when
a real state message is missing from the prompt.

**Acceptance criteria**
- `python -m fixtures.agents evaluate` shows no `context_checks.state_message_not_in_prompt`
  on A01 and the controls.
- A new unit test: state message genuinely absent from the prompt -> finding
  present; healthy run -> absent.

## 3. Publish real (redacted) traces under `fixtures/canonical/real/`

**Why**: every canonical metric currently comes from hand-built or synthetic
traces. `fixtures/canonical/real/README.md` explains the flow; the directory
only has its README.

**Scope**: add 2–3 real traces exported from LangGraph, OTel or OpenInference
with an `expected.json` each (or none, for manual review), redacted with
`agent-forensics redact`.

**Acceptance criteria**
- `python -m scripts.eval_fixtures` lists the new traces under `REAL TRACES`;
  scored ones appear in the tables and pass the baseline.
- No personal data or secrets remain (`grep` for emails/keys is clean).

## 4. Raise the minimum Python version or document the 3.10 split in CI

**Why**: `pyproject.toml` says `requires-python = ">=3.10"`, but on 3.10
`langgraph 1.2` callbacks differ and the recorder/faultlab tests fail
(`docs/audit-notes.md`, "Minimum Python version, measured"). CI runs the full
suite on 3.10 today with `langgraph` gated off by markers.

**Scope**: either (a) bump `requires-python` to `>=3.11` and drop the markers,
or (b) add a small `test_requires_langgraph` helper that skips LangGraph-only
tests on 3.10 without the extra, and document the split in the README status
section.

**Acceptance criteria**
- `python -m pytest -q` is green on 3.10..3.13 as configured in
  `.github/workflows/ci.yml`.
- `docs/audit-notes.md` and `README.md` agree with `pyproject.toml`.

## 5. Add a must-not-fire test for a clean `context_checks` context

**Why**: `docs/eval-report.md` area 4 notes that `context_checks` has per-rule
tests but no test asserting that a clean context yields no hard findings.

**Scope**: build a minimal `WorkflowTrace` with a complete system prompt,
matching tool results and no contradictions; assert
`detect_context_issues(...).findings == []`.

**Acceptance criteria**
- `python -m pytest -q tests/test_prompt_diff_and_context.py` passes with the
  new test.
- The test fails if any `context_checks` rule starts firing on healthy input.

## 6. Extend `tool_selection.intent_tool_match` hint words with must-not-fire cases

**Why**: `tool_selection.intent_tool_match` (class 2) only recognises the
objects named in `ToolSelectionConfig.intent_noun_hints` (currently
`refund_policy` -> policy/policies and `kb` -> knowledge base/kb/article), so a
request that names a different object is missed (see `GAP_REPORT.md` §2 A02 and
`agent_forensics/analysis/tool_selection_config.py`).

**Scope**: add one signal with its request words to `intent_noun_hints`, plus
must-not-fire cases (ambiguous hint across two tools; chosen tool plausibly
matching the request).

**Acceptance criteria**
- New tests in `tests/test_tool_intent_match.py` cover the added words and the
  two must-not-fire cases.
- `python -m fixtures.agents evaluate` still matches (A02 caught, A01 clean).

## 7. `claims` detector: document every emitted rule id

**Why**: `docs/detectors.md` describes `claims` as "claims in the final answer
not supported by recorded tool output" without listing the rule ids or their
statuses, unlike the other legacy detectors.

**Scope**: read `agent_forensics/analysis/claims.py`, list every `rule_id` it
emits (trigger + status) in the legacy detector section of
`docs/detectors.md`, and add a must-not-fire test to
`tests/test_claims_detector.py` if a rule lacks one.

**Acceptance criteria**
- `docs/detectors.md` lists every rule id emitted by `analysis/claims.py`.
- `python -m pytest -q tests/test_claims_detector.py` and
  `python scripts/check_links.py` pass.

## 8. Import a Responses-API style OTel export: add a sample and a test

**Why**: `canonical/importers/otel_genai.py` documents `complete_statuses` /
`incomplete_reasons` (OpenAI Responses API) but `fixtures/canonical/importers/`
only has chat-style samples.

**Scope**: add a small hand-written OTLP JSON sample
(`otel_openai_responses_truncated_sample.json`) with an incomplete reason
`max_output_tokens`, register it in `IMPORT_SAMPLES` in `scripts/eval_fixtures.py`
with the expected failure type, and confirm the importer maps it.

**Acceptance criteria**
- The sample imports with `agent-forensics import otel ...` and analysis yields
  the expected `truncation` finding at most `suspected` (parsed_only).
- `python -m scripts.eval_fixtures` passes (baseline updated if intended).

## 9. Recorder: record the strict `bind_tools` tool list without an explicit argument

**Why**: `LangGraphCapture` discovers bound tools only from a ToolNode or an
explicit `bound_tools=...`; the callback API does not expose `bind_tools`
arguments (`AGENTS.md` §10 Known gaps, `docs/regression-cases.md`). When the
list is incomplete, case assertions degrade to UNRESOLVED.

**Scope**: research what `on_chat_model_start` metadata/serialized kwargs carry
in current langgraph/langchain-core; if the bound tool *names* are available,
record them and set `bound_tools_source` accordingly. If they are not, add a
clearer warning in the capture step.

**Acceptance criteria**
- A test graph that binds tools via `model.bind_tools([...])` records
  `bound_tools` (or the documented limitation is printed in a capture warning).
- `python -m pytest -q tests/test_recorder_completeness.py tests/test_state_attribution.py`
  passes with the new test.
- `docs/architecture.md` "Known gaps" and `docs/regression-cases.md` are updated.

## 10. Add a "loop with interleaved tools" negative/positive fixture

**Why**: `detect_loop` only groups *consecutive* identical tool steps; an
interleaved pattern A, B, A, B, A, B is not detected (`docs/audit-notes.md`,
oddity 3). Decide whether that is intended and pin it with a fixture.

**Scope**: add two canonical fixtures (interleaved identical calls; consecutive
identical calls) through `fixtures/canonical/generate.py`, document the
behaviour in `docs/detectors.md`, and — only if the maintainer agrees it is a
gap — open a follow-up for detection.

**Acceptance criteria**
- `python -m scripts.eval_fixtures` passes with the new fixtures.
- `docs/detectors.md` states the consecutive-only rule explicitly (it already
  says "consecutive"; link the fixture to it).
