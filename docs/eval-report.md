# Repository audit against AGENTS.md

Date: 2026-12-09
Repository: `C:\Users\hosni\OneDrive\Documentos\agent_forensics`
Commit audited: `1956cb1` (working tree clean at start)
Scope: read-only evaluation. No source file or `AGENTS.md` was modified.
Runtime: `.venv/Scripts/python.exe` (Python 3.13) for every command below.

---

## Summary table

| # | Area | Verdict | One-line reason |
|---|------|---------|-----------------|
| 1 | Recorder completeness | PARTIAL | Prompts, requests, responses, tool I/O and errors are captured, but parsed outputs are not stored, raw tool return values are not captured (`forensic_tool` is dead), and state diffs are truncated summaries. |
| 2 | Framework isolation | PASS | `analysis/`, `report/`, `storage/` import only `events.py`; LangGraph/LangChain imports are confined to `capture.py`, `processor.py`, `faultlab/` and examples. |
| 3 | Determinism and LLM usage | PASS | Zero real LLM calls outside the agent under test; the only chat models are deterministic scripted/injected fakes in `faultlab/`. |
| 4 | Detectors | PARTIAL | Five deterministic, tested detectors exist; no detector covers wrong tool selection, behavioral (right-format/wrong-answer) failures, or reasoning errors; `context_checks` has no detector-level must-not-fire test. |
| 5 | Evidence traceability | FAIL | `Evidence` has no run id, and two of three evidence refs produced by a real report (`run:<uuid>`, `<uuid>#0`) do not resolve to any recorded record. |
| 6 | Output contract | PARTIAL | Ranked hypotheses, supporting and contradicting evidence exist, but a hypothesis can never be `CONFIRMED`, and a confirmed finding can fall through to an `UNRESOLVED` hypothesis. |
| 7 | Code quality | PARTIAL | No bare `except:`, but broad catches swallow capture/analysis failures; `tools.py` is dead code; `pyproject.toml` declares no dependencies at all; demo output pollutes pytest. |
| 8 | AGENTS.md accuracy | FAIL | §8 says detectors/ranking/report were "not started"; `PROJECT_STATE.md` is listed but absent; two "known gaps" about `faultlab/runner.py` and `faults.py` are false. |
| 9 | Tests | PARTIAL | `pytest -q` exits 2 (collection error); ignoring that file: 111 passed, 1 failed. The 7 faultlab tests pass when the top-level import is shimmed. No coverage tooling installed. |

---

## 1. Recorder completeness — PARTIAL

Checked against `AGENTS.md` §4 and §7. Models live in `agent_forensics/events.py`; the capture path is `capture.py` → `processor.py`; persistence is `storage/models.py`.

| Required data | Verdict | Evidence |
|---|---|---|
| Fully assembled prompts | PASS | `processor.py:368-378` stores `data["input"]` into `LLMCall.prompts` (normalization at `processor.py:121-135`). `trace_success.json` has `llm_calls[0].prompts = {"messages": [...]}`. |
| LLM requests | PASS | `events.py:82-96` (`model_name`, `provider`, `llm_config`, `temperature`, `max_tokens`, `prompts`); extracted at `processor.py:83-118`. |
| Raw LLM responses | PASS (caveat) | `processor.py:390-391` stores `jsonable_encoder(data["output"])` with no lossy reduction. Caveat: this is the serialized LangChain result object, not the provider wire payload. |
| Tool selection | PASS | `ToolCall.tool_name` / `tool_call_id` at `events.py:63-79`; built at `processor.py:271-293`; called tool names are also present in the LLM response's `tool_calls`. |
| Tool inputs | PASS | `ToolCall.input` from `on_tool_start` (`processor.py:276, 287`). |
| Raw tool outputs | PARTIAL | `ToolCall.raw_output` is not the tool's true return value: it is `json.loads(ToolMessage.content)` (`processor.py:311-338`). The mechanism intended to capture true returns, `forensic_tool`/`pop_raw_output` in `tools.py:8-24`, is never imported or called anywhere (grep finds only its definition). |
| State transitions and diffs | PARTIAL | Works only when a checkpointer is configured: `capture.py:169-170` gates `_enrich_state`, which fills `state_before`/`state_after`/`state_updates`. Fixtures show it working (`trace_success.json`: 5/6 nodes have `state_before`). But the diffs are lossy: `_state_updates_from_output` records counts/keys and `value_preview` capped at 120 chars (`capture.py:58-95`), and `_summarize_message` truncates every message body to 120 chars (`capture.py:31-44`). Without a checkpointer `state_updates` is always `{}`. |
| Parsed outputs | FAIL | No parsed-output field exists in `events.py` or `storage/models.py`. Tool outputs are parsed only later, inside analysis (`tool_drift.py:932-962`), so the parsed representation is not stored with the trace. |
| Errors | PASS | `ErrorRecord` (`events.py:14-34`), built at `processor.py:138-176`, plus stream-level errors at `capture.py:273-317`; persisted in `error_records` (`storage/models.py:285-381`). |
| Execution timelines | PASS | `start_time`/`end_time`/`duration_ms` on nodes, tools, LLM calls (`events.py:51-52, 68-70, 90-91`). |
| Operation relationships | PASS | `parent_run_id` on every record; `_resolve_parent` at `processor.py:187-190`, fallback to callback `parent_ids` at `processor.py:29-31`. |

**Raw data never mutated or discarded — FAIL.**
The recorder never persists the raw callback event dicts; only the derived Pydantic records are kept. State-update payloads are summarized (truncated previews, counts) rather than stored (`capture.py:31-44, 63-95`). That directly conflicts with `AGENTS.md` §4: "Raw captured data is the source of truth. Never mutate or discard it."

**Derived data separate and traceable — PARTIAL.**
Reports and replay cases are stored separately from traces, which is correct. Traceability fails at the evidence level: see area 5 (and area 1's parsed-output gap). `compute_graph_id` is a derived column documented as such (`storage/ids.py:8-31`).

---

## 2. Framework isolation — PASS

Verified by import scan:

```
grep -rn "langgraph\|langchain" agent_forensics/ --include='*.py'
→ capture.py:11,18,67 · processor.py:10 ·
  faultlab/{fake_model,injectors,faults,reference_agent,runner}.py ·
  workflow.py:3 · cases/adapter.py (names only)
```

- `analysis/`, `report/`, `storage/` import only `..events` / internal modules. E.g. `analysis/llm_response.py:9`, `analysis/config_diff.py:13`, `report/engine.py:18`, `storage/store.py`. No LangGraph types enter the analysis layer.
- `analysis/config_diff.py:1052-1053` mentions `langgraph_version` as a *string key*, not an import.

Framework-specific code that does cross the boundary (none of it reaches analysis/report):

1. `processor.py:10` — imports `langchain_core.messages.ToolMessage`; `_on_tool_end` puts a live `ToolMessage` into the internal model (`processor.py:306-309`). At that instant `WorkflowTrace.tool_calls[].output` holds a framework object (`events.py:74` types it `Any`). It is encoded before storage, so downstream is neutral, but the internal model is not framework-free during capture.
2. `capture.py:11,18,67` — `CompiledStateGraph`, `langgraph.types.Command`, `RemoveMessage`. This is the adapter itself.
3. `faultlab/*` — imports LangChain/LangGraph directly (`faultlab/reference_agent.py:14-18`, `fake_model.py:7-9`, `injectors.py:12-15`). Acceptable: it is the benchmark, not core analysis, but it is not behind the documented adapter.
4. `cases/adapter.py:89` exposes `wrap_langchain_tools` but is duck-typed and imports nothing framework-specific — the name overstates the coupling.

Verdict: PASS for `AGENTS.md` §7's requirement ("Core analysis logic must not import LangGraph types"), with the capture-layer leaks above noted.

---

## 3. Determinism and LLM usage — PASS

- **Real LLM calls outside the agent under test: none.**
  `grep -rn "ChatOpenAI\|init_chat_model\|api_key\|completions\.\|requests\.(post|get)\|httpx"` over `agent_forensics/` returns nothing. The only provider reference outside the agent is `examples/with_an_llm.py:48` (`ANTHROPIC_API_KEY`), which is a usage example, not library code.
- `faultlab/fake_model.py:26` (`ScriptedChatModel._generate`) and `faultlab/injectors.py:40` (`InjectedModel._generate`) return pre-scripted `ChatGeneration`s; `injectors.py:50` delegates to the base only for injection bookkeeping. No network.
- **Detection logic is deterministic and rule-based.** All five detectors are pure functions over `WorkflowTrace`; each has an explicit determinism test: `test_config_diff_detector.py:250` (`test_deterministic_repeat`), `test_tool_drift_detector.py:552` (`test_determinism_repeated`), `test_prompt_diff_and_context.py:464` (`test_context_determinism`), plus byte-identical markdown (`test_report_engine.py:175`). `report/engine.py` hashes the report for stability (`_content_hash`, engine.py:276-286).
- No dependency on wall-clock during detection except `Report.generated_at`, which is excluded from the content hash (`engine.py:279-284`).

---

## 4. Detectors — PARTIAL

All detectors return `FindingBundle` (evidence + status + `how_to_verify`), not ranking decisions; the ranking layer is separate (`report/engine.py`). That satisfies `AGENTS.md` §7's "emits evidence items, not final conclusions."

| Detector | Path | Failure class targeted (§3) | Tests | Must-not-fire test |
|---|---|---|---|---|
| LLM response anomaly | `analysis/llm_response.py` | 1 / 4 proxy: empty, truncated, blocked, finish-reason mismatch, degenerate output, invalid args | 17 (`test_llm_response_detector.py`) | Yes: `test_rule_empty_response_tool_call_only_no_finding:77`, `test_clean_stop_no_findings:94` |
| Config diff | `analysis/config_diff.py` | 3 (assembled config/prompt/model/tool/retrieval drift vs baselines) | 15 (`test_config_diff_detector.py`) | Yes: `test_identical_config_no_hard_findings:110`, `test_volatile_fields_ignored:238` |
| Tool output drift | `analysis/tool_drift.py` | 4 (silent tool failures / degraded output shape) | 22 (`test_tool_drift_detector.py`) | Yes: `test_ruled_out_for_clean_tool:635`, `test_parse_loss_no_loss_baseline_case:422` |
| Prompt diff | `analysis/prompt_diff.py` | 3 (assembled prompt changed vs healthy baseline) | In `test_prompt_diff_and_context.py` | Yes: `test_prompt_diff_identical_segments_ruled_out:94` |
| Context checks | `analysis/context_checks.py` | 3 (missing system prompt, truncation, orphan tool result, budget, staleness, duplicates, contradiction) | In `test_prompt_diff_and_context.py` (10 tests) | PARTIAL: only per-rule, `test_context_token_budget_known_model:292` asserts one rule stays absent; no test asserts a clean context yields no hard findings. |

**Failure classes with no working detector (§3):**

- **Class 2 — wrong tool selection.** The rule exists (`llm_response.py:483-510`) but always returns `UNRESOLVED` because the bound tool list is not recorded (`llm_response.py:489, 504-507`). Confirmed by `test_rule_unknown_tool_unresolved:180`. This is a data-capture gap, not detection.
- **Class 1 — behavioral failure (run succeeds, answer/action wrong).** No detector. The report only offers an elimination hypothesis saying model reasoning is out of scope (`report/engine.py:229-233`).
- **Class 5 — incorrect reasoning on valid data.** No detector; explicitly excluded in the elimination text (`engine.py:232-233`).

Class 4 (silent tool failure) is covered by `tool_drift`; class 3 (context) is covered by `prompt_diff`, `context_checks` and `config_diff`.

---

## 5. Evidence traceability — FAIL

`AGENTS.md` §7 requires "stable references to the source record (run, step, and field)". `Evidence` is:

```
analysis/findings.py:16-19
class Evidence(BaseModel):
    step_id: str
    field_path: str
    excerpt: Any = None
```

No `run_id`. It assumes a single run, which breaks for baseline-referencing findings (prompt_diff compares two runs).

**References do not reliably resolve.** Empirical probe (two synthetic traces, baseline vs changed system prompt, `build_report` with the baseline):

```
finding config_diff.prompt_system   evidence.step_id='run:af62520f-…'      resolves=False
finding prompt_diff.segment_changed evidence.step_id='9f528a34-…-…(uuid)#0' resolves=False
finding prompt_diff.segment_counts  evidence.step_id='9f528a34-…'           resolves=True
```

Root causes in code:

- `config_diff.py:299, 352, 601, 1050` emit `step_id = f"run:{failing.run_id}"`. A `run:`-prefixed string is not a node/tool/LLM id. `builders._finding_start_time` compares `str(c.run_id) == step_id` (`builders.py:91-102`), so such a finding has no resolvable time, which in turn disables downstream-consumption checks (`builders.py:320-330`).
- `config_diff.py:337, 415, 516` emit synthetic ids `f"baselines:{n}"` — an aggregate count, not a record.
- `prompt_diff.py:208, 232, 256` emit `seg.id`, and `segments.py:184` defines `id=f"{call.run_id}#{i}"`. The `#i` suffix means the id matches no recorded object.
- `field_path` values are unindexed templates such as `"llm_calls[].raw_output.x"` (e.g. `llm_response.py:500`, `tool_drift` field paths). With multiple LLM calls or tool calls, the path does not identify which record.
- `Finding.step_ids` is usually the real `str(run_id)` (e.g. `llm_response.py:26-27`), so the *finding* is traceable even though its *evidence* often is not.

Verdict: FAIL. The contract is implemented in shape (`step_id`, `field_path`) but not in resolvability.

---

## 6. Output contract — PARTIAL

**Ranked hypotheses — PASS.** `Report.hypotheses` sorted by `RankTuple` (`report/engine.py:212-215`; `model.py:11-38`). Ranking is explainable via `rank_reason` (`engine.py:187`).

**Supporting and contradicting evidence — PASS, with truncation.** `Hypothesis.supporting_evidence` and `.contradicting_evidence` (`model.py:35-36`), populated at `engine.py:190-206`. Contradicting evidence is copied in full from every linked finding. Supporting evidence is capped by `cfg.max_hypothesis_evidence_items` and stores only `f.evidence[0].excerpt` per finding (`engine.py:190-197`), so additional supporting items are dropped from the hypothesis (they remain on the linked `Finding`).

**Statuses — PARTIAL.** `FindingStatus` defines `CONFIRMED`, `SUSPECTED`, `UNRESOLVED`, `RULED_OUT` (`findings.py:9-13`). The output contract's statuses exist. However:

```
report/engine.py:123-143
def _hypothesis_status(...):
    for f in findings:
        if f.status == FindingStatus.SUSPECTED: return SUSPECTED
        if f.status != CONFIRMED: continue
        if is_in_anchor(...): return SUSPECTED
        if is_consumed_downstream(...): return SUSPECTED
    return FindingStatus.UNRESOLVED
```

- No code path returns `CONFIRMED` for a hypothesis. A hypothesis backed by a confirmed finding is always either `SUSPECTED` (finding consumed downstream) or `UNRESOLVED` (not consumed). Probe output: `hypotheses: [('SUSPECTED', 1)]` even though three findings were `CONFIRMED`.
- Consequently a directly demonstrated cause can be reported at hypothesis level as `UNRESOLVED`, which conflicts with §6's definition of `confirmed` ("directly demonstrated by recorded data"). Confirmed findings are still listed separately in `Report.confirmed_findings` (`engine.py:353`) and rendered under "Confirmed Findings" (`render.py:112-121`).

**A suspected cause can never be labelled confirmed — PASS.** Two independent guards: detectors downgrade a confirmed finding to suspected when its output was consumed downstream (`llm_response.py:79-83`), and hypotheses can never be confirmed at all (`engine.py:123-143`). No test asserts this invariant, though (no `.status` assertion on hypotheses in `tests/test_report_engine.py`).

**Contradicting evidence never dropped — PASS.** `engine.py:198-206` copies every contradicting `Evidence` from every linked finding, and `render.py:42-48` prints the full list with no cap.

---

## 7. Code quality — PARTIAL

**Silent failures**

- No bare `except:` anywhere (`grep -rn "except:" agent_forensics` → empty).
- 30 `except Exception` handlers. Several are deliberate and documented (`utils.py`, "never raises"; `processor.py:199-207`, log-and-continue). Others hide real failures:
  - `capture.py:164-165` suppresses errors closing the stream; `capture.py:174-175, 179-180` log warnings and continue when final state / topology cannot be read; `capture.py:346-347` logs and continues when state history is unavailable. A trace can therefore be written looking complete while missing state capture, with no flag on the trace.
  - `report/builders.py:341-342, 347-348` — `except Exception: pass` around JSON serialization inside `is_consumed_downstream`; a serialization failure silently means "not consumed".
  - `cases/harness.py:429-435` — post-run detector failures are swallowed with `pass`, so a case can pass because the check crashed.
  - `storage/ids.py:25-26` — returns `None` on serialization failure with no log.
- Detector crashes are surfaced, not hidden: `engine.py:69-118` catches per detector and `build_coverage` marks the row `not_run` with detail `"detector raised"` (`builders.py:453-456`). That meets §9's "surface errors explicitly" only weakly (the exception text is logged, never stored in the report).

**Dependencies**

- `pyproject.toml` declares `dependencies = []` — no runtime or test dependencies at all. Direct imports that are therefore undeclared: `langgraph`, `langchain_core`, `sqlalchemy`, `pydantic`, `anyio` (`capture.py:407`, `faultlab/runner.py:132`), `pytest`/`pytest-asyncio` (tests). This violates §9 ("Do not add dependencies without stating why") by omission rather than commission.
- No unused third-party dependency is declared, because none are declared.

**Dead code / TODO**

- `agent_forensics/tools.py` (entire module: `forensic_tool`, `pop_raw_output`) is unreferenced. It is also the only mechanism for exact raw tool outputs, so this is functional dead code, not just cruft.
- `report/config.py:30` — `anchor_lookup_timeout_s` annotated `# reserved; unused`.
- `cases/exporter.py:157` — `# TODO: add explicit outcome assertions specific to this case.`
- `faultlab/faults.py:401` — `fake_id` constant for a hallucinated id (intentional fixture data, not a marker).

**Other**

- The documented demo `.venv/Scripts/python.exe examples/complex_support_agent.py` writes `examples/_demo/cases/.../test_*.py` into the repo; the next `pytest` run collects it and errors (observed: `ERROR examples/_demo/cases/77eff18e2a1554dc/test_….py`, "1 failed, 111 passed, 1 error"). I deleted the untracked `examples/_demo/` that this audit created.
- No linter configured (`pyproject.toml` has no tool sections; `pyflakes` not installed).

---

## 8. AGENTS.md accuracy — FAIL

### §8 Current status (AGENTS.md:71-75)

> Done: execution data capture (recorder). Next: LLM-response-anomaly detector. Not started: other detectors, ranking layer, report output, additional framework adapters.

Contradicted by the tree and by runnable commands:

- All five detectors exist and are exported in `analysis/__init__.py:13-19`.
- The ranking layer and report output exist (`report/engine.py`, `report/model.py`, `report/render.py`); `python -m agent_forensics --help` exits 0 with `analyze`, `report`, `prompt-diff`, `profiles`, `diff`, `case` subcommands (`cli.py:252-350`).
- `python -m agent_forensics.faultlab.cli list` exits 0.
- §8 is stale by several layers.

### §10 Codebase map

Paths that do not exist:

1. `PROJECT_STATE.md` (listed at `AGENTS.md:142`). `ls PROJECT_STATE.md` → "No such file or directory".

Claims that are wrong:

2. `AGENTS.md:220-222`: "`tests/test_faultfab.py` and `faultlab/runner.py` import top-level `faultlab` … the faultlab CLI fails at run time."
   - `tests/test_faultfab.py:9-13` does import top-level `faultlab`.
   - `faultlab/runner.py:17-20` uses relative imports (`from .fake_model import ...`) and imports fine.
   - `python -m agent_forensics.faultlab.cli list` exits 0 (verified), so "fails at run time" is false.
3. `AGENTS.md:234-235`: "Declared-but-unimplemented faultlab faults are listed as TODO comments in `faultlab/faults.py`." `grep -n "TODO\|not implemented\|NotImplemented" agent_forensics/faultlab/faults.py` → no matches. False.
4. §10 structure block omits real modules: `analysis/extract.py`, `analysis/finish_reasons.py`, `analysis/config.py`, `analysis/diff_cli.py`, `analysis/tool_drift_cli.py`, `analysis/prompt_diff_cli.py`, `cases/config.py`, `faultlab/report.py`, `faultlab/storage.py`. `extract.py` in particular is named as an `llm_response` dependency in the module table but absent from the tree.
5. `AGENTS.md:206-207` commands are accurate (verified: full pytest exit 2; ignore run exit 1 with 111 passed / 1 failed), as are the demo commands (`real_world_demo.py` exit 0, `complex_support_agent.py` exit 0), the CLI help exits, the missing `analysis/cli.py` README reference, `SCHEMA_VERSION = "1"` (`store.py:36`), the missing bound tool list (`llm_response.py:489`), and the empty dependency list (though §8 treats the last three as gaps, not as documentation errors).
6. `faultlab` catalog claim "24 faults x 2 variants" is accurate (verified programmatically: 24 faults, all with 2 variants).

Net: §8 is materially wrong; §10 contains one missing path and two false gap statements, plus an incomplete module inventory.

---

## 9. Tests — PARTIAL

Commands actually run (all from repo root):

```
.venv/Scripts/python.exe -m pytest -q
→ exit 2 · Interrupted: 1 error during collection
  ImportError: No module named 'faultlab' (tests/test_faultfab.py:9)

.venv/Scripts/python.exe -m pytest -q --ignore=tests/test_faultfab.py
→ exit 1 · 1 failed, 111 passed in 5.23s
  FAILED tests/test_state_attribution.py::test_routing_raises_exception
  (assert agents[0].state_updates.get("messages") == {"operation": "append"}; got {})

# same suite with a temporary sys.modules alias for the top-level `faultlab`
.venv/Scripts/python.exe -m pytest -q tests/test_faultfab.py
→ exit 0 · 7 passed, 4 warnings
```

- Collected when shimmed: 119 tests (112 main + 7 faultlab), 118 pass, 1 fails.
- The faultlab collection failure is purely an import-path bug; the tests themselves pass.
- The failing test is deterministic: it fails when run alone (`1 failed in 1.28s`) and matches `AGENTS.md:223-224`'s known gap.
- Coverage: **UNVERIFIED / not available** — `pytest-cov` is not installed (`ModuleNotFoundError: pytest_cov`). No `.coveragerc`, no coverage config in `pyproject.toml`.
- Test distribution: `test_tool_drift_detector.py` 22, `test_llm_response_detector.py` 17, `test_prompt_diff_and_context.py` 16, `test_config_diff_detector.py` 15, `test_report_engine.py` 15, `test_storage.py` 11, `test_cases_exporter.py` 11, `test_state_attribution.py` 5, `test_faultfab.py` 7.
- Modules with no direct tests: `exporters.py`, `utils.py`, `tools.py`, `cli.py`, `__main__.py`, `workflow.py`, `cases/cli.py`, `faultlab/cli.py`. `capture.py` and `processor.py` are exercised only indirectly through `test_state_attribution.py`; `report/render.py` is covered via `test_report_engine.py` (markdown/JSON round-trip).
- `AGENTS.md` §9 requires "recorded fixtures" for detector tests; most detector tests build Pydantic models in code rather than loading a recorded trace file. That is reasonable unit testing but is not fixture-replay as written.

---

## Critical gaps (ranked by severity)

1. **Evidence references do not resolve (area 5).** The product's core promise is "every finding traceable to recorded data". `Evidence` has no run id, and `run:<uuid>`, `baselines:N`, and `<uuid>#0` identifiers resolve to nothing. Demonstrated on a normal two-run report.
2. **Raw tool outputs are not captured, and parsed outputs are not stored (area 1).** `tools.py`'s `forensic_tool` is the intended raw-output capture and is dead code. `raw_output` is a JSON re-parse of the already-stringified `ToolMessage.content`. This undermines the silent-tool-failure detector, which compares against that re-parsed value (`tool_drift.py:932-962`).
3. **The status ladder is inverted at the top (area 6).** No hypothesis can be `CONFIRMED`, and a confirmed finding whose output was not consumed becomes an `UNRESOLVED` hypothesis (`engine.py:123-143`). Confirmed findings are only visible in the separate findings list.
4. **The test suite is red and does not collect (area 9).** `pytest -q` exits 2; the suite exits 1 otherwise. This contradicts the "runnable commands" bar in §10 and blocks CI gating.
5. **Core documented failure classes are undetectable (area 4).** Wrong tool selection (class 2) always returns `UNRESOLVED`; behavioral wrongness (class 1) and reasoning errors (class 5) have no detector. Three of the five classes in §3 are not actually detected.
6. **`AGENTS.md` §8/§10 misdescribe the project (area 8).** A new contributor reading §8 would conclude the analysis layer does not exist.

## Spec drift (code vs AGENTS.md)

| AGENTS.md says | Code says | Where |
|---|---|---|
| §4 recorder captures "parsed outputs" | No parsed field; parsing happens in analysis only | `events.py`, `tool_drift.py:932-962` |
| §4 "raw captured data … never mutate or discard" | Raw events are not retained; state updates and messages truncated to 120 chars | `capture.py:31-44, 63-95` |
| §7 evidence carries "(run, step, and field)" | `Evidence` has `step_id`, `field_path`, `excerpt`; no run | `findings.py:16-19` |
| §6 hypothesis status may be `confirmed` | Hypotheses are only `SUSPECTED` or `UNRESOLVED` | `engine.py:123-143` |
| §3 class 2 wrong tool selection must be detected | Rule always returns `UNRESOLVED` | `llm_response.py:483-510` |
| §8 "not started: other detectors, ranking layer, report output" | All exist and run | `analysis/__init__.py:13-19`, `report/` |
| §10 `PROJECT_STATE.md` exists | File absent | repo root |
| §10 `faultlab/runner.py` imports top-level `faultlab`; CLI fails at run time | Relative imports; CLI exits 0 | `faultlab/runner.py:17-20` |
| §10 faultlab TODOs for unimplemented faults | No TODO/NotImplemented in `faults.py` | `faultlab/faults.py` |
| §9 "no silent failures in the analysis code" | Detector errors marked `not_run` but exception text not stored; several `except: pass` in report/builders | `engine.py:69-118`, `builders.py:341,347` |

## Recommended next steps (priority order)

1. **Fix evidence traceability before adding detectors.** Add `run_id` to `Evidence`, replace `run:<uuid>` / `baselines:N` / `<uuid>#i` with real record ids (or add an explicit `baseline_run_id` + `segment_index`), index `field_path` (e.g. `llm_calls[2].responses...`), and add a test that every emitted evidence ref resolves against the trace.
2. **Close the recorder gap.** Wire `forensic_tool` into the capture path (or capture the tool's return value at `on_tool_end` before serialization), persist a structured `parsed_output` alongside `raw_output`, and stop truncating state-diff values to 120 chars.
3. **Repair the status model.** Decide whether confirmed hypotheses are allowed; if yes, stop downgrading a confirmed, non-consumed finding to `UNRESOLVED` and add an explicit "confirmed but not consumed" path. Add tests asserting hypothesis status transitions, including that a suspected cause is never reported as confirmed.
4. **Get the suite green and gated.** Fix `tests/test_faultfab.py` imports to `agent_forensics.faultlab.*`, fix or xfail `test_routing_raises_exception`, add `pytest-cov`, and make the documented demo write case artifacts outside the repo (or add `examples/_demo` to `.gitignore` and a `conftest` collect-ignore).
5. **Correct `AGENTS.md` §8/§10 and `pyproject.toml`.** Rewrite current status to match the five implemented detectors/report, delete `PROJECT_STATE.md`, remove the two false known gaps, and declare the actual dependencies (`langgraph`, `langchain-core`, `sqlalchemy`, `pydantic`, `anyio`, `pytest`, `pytest-asyncio`).

---

## Appendix: command log

| Command | Exit | Result |
|---|---|---|
| `python -m pytest -q` | 2 | collection error: `No module named 'faultlab'` |
| `python -m pytest -q --ignore=tests/test_faultfab.py` | 1 | 1 failed, 111 passed |
| `pytest -q tests/test_faultlab.py` (with import shim) | 0 | 7 passed |
| `pytest tests/test_state_attribution.py::test_routing_raises_exception` | 1 | deterministic failure |
| `python -m agent_forensics --help` | 0 | command list printed |
| `python -m agent_forensics.faultlab.cli list` | 0 | fault catalogue printed |
| `python -m agent_forensics.analysis.tool_drift_cli --help` | 0 | help printed |
| `python -m agent_forensics.analysis.prompt_diff_cli --help` | 0 | help printed |
| `PYTHONPATH=. python examples/real_world_demo.py` | 0 | demo completed |
| `python examples/complex_support_agent.py` | 0 | capture → persist → report completed |
| `python -c "import pytest_cov"` | 1 | not installed (coverage UNVERIFIED) |
