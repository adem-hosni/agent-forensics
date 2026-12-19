# Launch audit notes

Read-only audit made before the launch-prep edits (branch `launch-prep`).
Every statement about the code was checked against the files on disk; every
count comes from a command that was actually run, noted next to it.

Files read: `README.md`, `pyproject.toml`, `whyfailed/cli.py`,
`whyfailed/canonical/` (all modules), `whyfailed/analysis/__init__.py`
and detector headers, `whyfailed/report/`, `scripts/`, `docs/`,
`fixtures/canonical/`, `GAP_REPORT.md`, `docs/eval-report.md`.

## (a) README claims that are wrong or stale

| # | README location | Claim | What the code/repo actually shows |
| --- | --- | --- | --- |
| 1 | Install | "Requires Python 3.13+." | `pyproject.toml` says `requires-python = ">=3.13"` and `.python-version` is `3.13`, but nothing in the core/canonical code needs 3.13 (see "Minimum Python version" below). The floor was never measured; it is lowered in Task 6 after running the suite on 3.10-3.13. |
| 2 | Detectors | "Seven deterministic detectors" and a table of `llm_response, config_diff, tool_drift, prompt_diff, context_checks, tool_selection, behavioral` | `whyfailed/analysis/__init__.py` registers **nine** legacy detectors: those seven plus `claims` and `missing_steps` (both also run by `report/engine.py`). |
| 3 | Limitations | "LangGraph only." and "other frameworks are future work" | The canonical path (`whyfailed analyze/import`) reads a framework-neutral trace: LangGraph recorder export **and** OTel GenAI / OpenInference imports (`canonical/importers/`). Only the capture helper (`LangGraphCapture`) and the legacy stored-run pipeline are LangGraph-specific. |
| 4 | Install / clone | `git clone <repo-url> && cd whyfailed` | The literal placeholder `<repo-url>` and an invalid shell command. Real remote: `https://github.com/adem-hosni/whyfailed.git` (GitHub serves `https://github.com/adem-hosni/whyfailed` as the same repository). |
| 5 | Limitations | "the recorder does not yet persist ... the per-call bound tool list" | False. `capture.py` records `bound_tools` per LLM call (`bound_tools_source="graph_tool_node"` or explicit), `AGENTS.md` §10 says so, and `analysis/tool_selection.py` reads it. The legacy `cases/` gap is narrower (assertions degrade when the list is incomplete). |
| 6 | The report | "Each hypothesis is ranked by an explicit, printed tuple (...)" | The tuple is printed in JSON (`rank_tuple`, `rank_reason`). `report/render.py` markdown prints `content_hash`, `generated_at`, rank position and reason text, but not the six numbers. |
| 7 | Features | "`CONFIRMED` / `SUSPECTED` / `UNRESOLVED` / `RULED_OUT`" presented as report statuses | `RULED_OUT` exists only as a **finding** status inside `FindingBundle.ruled_out` (legacy detector). It is never a hypothesis status: `engine._hypothesis_status` returns CONFIRMED, SUSPECTED or UNRESOLVED, but the report buckets are `confirmed_findings`/`confirmed_hypotheses` (hypotheses with status CONFIRMED), `suspected_hypotheses` (hypotheses with status SUSPECTED), `unresolved_findings` (**findings** with status UNRESOLVED, not hypotheses) and `ruled_out_findings`. |
| 8 | Canonical example report | Example "Example report (a truncated refund tool call)" | The example is stale versus the current CLI: the same fixture prints different text today — `run trace-502137fb`, "findings: 2 total, 2 confirmed, 0 suspected, 0 unresolved", root cause `Invalid tool arguments (unparsable_json)` with `invalid_tool_args:060c15cb1a`, a `steps: raw=11` line **and** a `missing: tool call ids are opaque (call-N); raw provider ids were not kept` hint that the README omitted. `docs/sample-output.txt` is regenerated from the real command in Task 3. |
| 9 | Quickstart / CLI reference | `python -m whyfailed analyze --store ... --detectors tool_drift` | Works, but the legacy `analyze` default `--detectors` is `llm_response` only, and `report` runs every detector. Neither is stated. `report/render.py` `--format md|json` and `--fail-on` exist as documented. |
| 10 | Head-to-head | `python -m exporters.otel_replay ...`, `python -m scripts.send_otlp ...`, `python -m scripts.make_scoring_sheet ...` | These work only from a repository checkout (they are not part of the installed package `whyfailed`). Not wrong, but undocumented; moved to `docs/head-to-head-competitors.md` with that note. |
| 11 | Fixture agents | "The full analysis ... is in `GAP_REPORT.md`" and table "A01..A07" with "A02 no, A03 no" | `GAP_REPORT.md` and the manifests list **ten** agents (A01-A10); A02 (`tool_selection.intent_tool_match`), A03 (`context_checks.state_prompt_divergence`), A08, A09, A10 are now caught. The README table is stale. |
| 12 | Development | `python -m pytest -q --ignore=tests/test_faultfab.py` and `python -m pytest -q` (804 tests in AGENTS.md) | 814 tests pass now without any ignore (`test_faultfab.py` collects fine). |
| 13 | Features | "Benchmark. A synthetic faultlab suite ..." | Exists, but it is the legacy pipeline's benchmark (28 faults x 2 variants) and needs the LangGraph extras. Presented as a headline feature without that caveat. |
| 14 | Not in README but in AGENTS.md / architecture.md | `docs/architecture.md` says "tests (verified: exit 2, faultlab collection error)", "No linter is configured", "`tests/test_faultfab.py` ... fails at collection" | All three are older than the current tree: the full suite passes, ruff is configured in `pyproject.toml`, and the faultlab tests collect. `docs/architecture.md`'s "Known gaps" section is stale and should be updated to the verified state. |
| 15 | Packaging | `pyproject.toml` description = "Add your description here" | Placeholder metadata: no authors, license, classifiers, keywords or URLs. `langgraph`, `langchain-core`, `sqlalchemy` are hard dependencies even for the canonical path, which imports none of them. |
| 16 | Install / naming | PyPI name vs import name | PyPI distribution and console script are `whyfailed`; the import package is `whyfailed`; `python -m whyfailed` is the legacy CLI and `python -m whyfailed.canonical` is the canonical CLI. The README never says this in one place. |

## (b) The two pipelines: overlap and conflicts

Both live in the installed package and both call themselves the detector suite.

| Aspect | Legacy stored-run pipeline | Canonical pipeline |
| --- | --- | --- |
| Entry point | `python -m whyfailed <cmd>` (`whyfailed/cli.py`) | `whyfailed <cmd>` console script and `python -m whyfailed.canonical` (`canonical/__main__.py`) |
| Input | `WorkflowTrace` JSON recorded by `LangGraphCapture`; persisted in SQLAlchemy (`ingest/list/show/delete`) | `trace.json` with `trace_schema_version: "1"`; raw recorder `run.json` is exported on the fly; OTel / OpenInference spans via `import` |
| Optional deps | Needs `langgraph`, `langchain-core`, `sqlalchemy` | Needs only `pydantic` and `jsonschema` |
| Detector count | 9 in `analysis.DETECTORS` | 7 in `canonical.detectors.DETECTORS` |
| Detector names | `llm_response`, `config_diff`, `tool_drift`, `prompt_diff`, `context_checks`, `tool_selection`, `behavioral`, `claims`, `missing_steps` | `empty_response`, `truncation`, `invalid_tool_args`, `loop`, `tool_output_drift`, `empty_tool_output`, `premature_termination` (recursion-limit errors are emitted by `detect_recursion_limit` under the `loop` detector) |
| Finding model | `analysis.findings.Finding` (`FindingStatus` = CONFIRMED/SUSPECTED/UNRESOLVED/RULED_OUT, `rule_id`, evidence resolved by `analysis/refs.py`) | `canonical.findings.Finding` (`Status` = confirmed/suspected/unresolved, `failure_type`, `severity`, `id` = `failure_type:<10 hex>`, `caused_by`) |
| Ranking | `report/engine.py` -> `Report` with `RankTuple`, coverage matrix, elimination hypothesis | `canonical/report.py:analyze_trace` -> `AnalysisReport` with `root_causes` (causal-chain roots), ranked `findings`, three status buckets, capture quality |
| Reports | markdown / JSON, schema `2.0.0` (`report/report_schema.json`), `content_hash` | text / markdown / JSON, `report_schema_version: "canonical-1"` |
| Baselines | Successful runs in the store (`list_successful_baselines`), or explicit ids | `--baseline DIR` of canonical traces (used by `tool_output_drift` only) |
| Tools | SQLAlchemy store, regression cases (`case`), faultlab benchmark, prompt-diff, profiles, diff | `analyze`, `import`, `validate`, `--redact`, `--strict`, `--loop-threshold` |

Conflicts that a first-time reader trips over:

0. **`pip install .` fails on a clean checkout.** Setuptools auto-discovery
   refuses the flat layout: "Multiple top-level packages discovered in a
   flat-layout: ['fixtures', 'exporters', 'whyfailed']" (reproduced in a
   fresh venv). There is no `[build-system]` / `[tool.setuptools]` section in
   `pyproject.toml`, so the README install block could never have worked from
   scratch. Fixed in package commit "packaging: build-system, explicit package
   discovery" (`include = ["whyfailed*"]`). Same commit: the top-level
   `whyfailed/__init__.py` imported `capture.py` -> `langgraph`, so the
   canonical CLI could not even be imported without LangGraph; `LangGraphCapture`
   is now a lazy attribute with a clear `pip install '<dist>[langgraph]'`
   message (the extra; at audit time the distribution was called
   `whyfailed`, today it is `whyfailed`), and `python -m whyfailed` (legacy CLI) explains which extra
   it needs when run from a core-only install.
1. **Both say "seven detectors" with different names.** `tool_drift` (legacy,
   profile-based, 12 rules) vs `tool_output_drift` (canonical, schema diff vs
   the first successful output or `--baseline`). `llm_response` (legacy, R01-R20)
   overlaps canonical `empty_response` + `truncation`. There is no shared code
   between `analysis/` and `canonical/`: `canonical/` imports neither
   `whyfailed.analysis` nor `whyfailed.report` (grep over
   `canonical/` finds no `whyfailed` import).
2. **Two `analyze` commands with different flags.** `python -m whyfailed
   analyze --store DB --run ID` (legacy, JSON out) vs `whyfailed analyze
   trace.json --format text|md|json` (canonical). Same subcommand name, no
   shared options except the word `analyze`.
3. **Two finding vocabularies.** Legacy `rule_id` strings (`tool_drift.missing_field`)
   and uppercase `CONFIRMED`; canonical `failure_type` strings (`tool_output_drift`)
   and lowercase `confirmed`. The legacy `detector_of` maps bare rule ids to a
   detector name; the canonical report has no detector column — `failure_type`
   equals the detector name.
4. **Two status sets.** Legacy adds `RULED_OUT`; canonical has exactly three.
   The canonical status function is `canonical/findings.py:derive_status`; the
   legacy report derives hypothesis status in `report/engine.py:_hypothesis_status`
   with different rules (anchor/downstream demotion).
5. **Two "install" stories.** `pip install .` currently installs the LangGraph
   stack for everyone; the canonical CLI does not use it.
6. **Two baseline mechanisms.** Store-based successful baselines (legacy) vs a
   directory of trace files `--baseline` (canonical).

The launch decision: the canonical path (`whyfailed` CLI, seven
detectors, no LangGraph/SQLAlchemy requirement) is the front door in the README;
the stored-run pipeline is documented in `docs/legacy-pipeline.md` with the
mapping above. Code symbols are not renamed.

## (c) Minimum Python version

Not measured before Task 6 (the original `README.md` said 3.13 and
`pyproject.toml` said `>=3.13`). What was checked statically now:

- No core/canonical module uses `tomllib`, `ExceptionGroup`/`except*`,
  `typing.Self`, `StrEnum`, or `datetime.UTC`. `X | Y` annotations and
  `from __future__ import annotations` are used throughout (valid on 3.10).
- `pydantic>=2.14` and `sqlalchemy>=2.1` (as declared) may themselves impose a
  floor of their own; the answer is the Task 6 measurement, updated here when
  it is done.

## Minimum Python version, measured

Measured with `uv`-managed CPython 3.10.19, 3.11.14, 3.12.12 and the local
3.13.2, editable install of the package (`pip install -e ".[test]"` equivalent)
and `python -m pytest -q`:

| Python | Result | Notes |
| --- | --- | --- |
| 3.13.2 | 814 passed | project venv; also 814 passed in a fresh venv resolving langgraph 1.3.5 / langchain-core 1.9.5 / sqlalchemy 2.1.10 |
| 3.12.12 | 814 passed | fresh uv venv, same dependency versions as 3.13 |
| 3.11.14 | 814 passed | fresh uv venv, same dependency versions as 3.13 |
| 3.10.19 | 674 passed, 4 deselected, 24 failed | see below |

What the numbers mean:

- **No Python language feature requires > 3.10.** The code uses
  `from __future__ import annotations` and `X | Y` annotations throughout, all
  valid on 3.10; no `tomllib`, `ExceptionGroup`, `typing.Self`, `StrEnum` or
  `datetime.UTC`.
- **The dependencies do.** `langgraph>=1.3` and `sqlalchemy==2.1.x` declare
  `Requires-Python: >=3.11`. On 3.10 pip/uv can only resolve `langgraph 1.2.25` /
  `langchain-core 1.7.7` / `sqlalchemy 2.0.59`. With those:
  - `record_id = model.bind_tools(...)` callbacks differ: langgraph 1.2 does not
    emit `on_chat_model_stream` for a streaming graph, does not expose
    `get_config()` outside a runnable, and `LangGraphCapture` records **0 LLM
    calls** for the faultlab reference graph and for the fixture agents
    (11 golden tests fail on message ids and structure, the 4 faultlab
    "new detector" tests see no finding, `test_astream_records_and_yields`,
    `test_interrupt_captured_and_round_trips`, `test_resumed_run_records_checkpoint`,
    `test_save_load_300_steps_under_ceiling`, `test_healthy_reference_run_is_clean`
    fail). These are recorder/LangGraph-version differences, not 3.10 language
    problems — and they are why the `langgraph` extra is gated on
    `python_version >= '3.11'` in `pyproject.toml`.
  - Everything that does not import `langchain_core` passes on 3.10: 674 tests
    including all of `tests/canonical`, `tests/test_otel_replay.py` (round trip),
    `tests/test_send_otlp.py`, the legacy detector tests and storage tests.
  - The canonical CLI (`whyfailed analyze/import/validate`) and
    `python -m scripts.eval_fixtures` run on 3.10 (checked by hand).
  - 5 test modules import `langchain_core` at module level and fail collection
    on a 3.10 core-only install.

Decision: `requires-python = ">=3.10"` (the core analysis runs on 3.10; extras
that need newer interpreters say so with environment markers). The fastest way
to reopen the question is to raise the floor to `>=3.11`, which has a fully
green suite on every interpreter tested. `pyproject.toml` `[tool.ruff]
target-version` was lowered to `py310`.

Re-measured after the demo/CLI/API work (same interpreters, `pip install -e
".[test]"`): 3.13.2 and 3.11.14 pass the whole suite (935 tests); 3.12.12 passes
the whole suite too. On 3.10.19 the `[test]` extra resolves without langgraph
(the markers gate it off), 785 tests pass and 7 fail because they import
`langchain_core` (recorder replay and the faultlab "new detector" faults) —
the canonical CLI, demo, explain, formats, the Python API and their tests pass.
No language feature needs >3.10; nothing in `whyfailed/` changed for this.

Other packaging changes made in the same commit:

- `[build-system]` added (`setuptools>=77`) with explicit
  `[tool.setuptools.packages.find] include = ["whyfailed*"]`; without it
  `pip install .` failed on a clean checkout ("Multiple top-level packages
  discovered ... fixtures, exporters, whyfailed").
- `whyfailed/__init__.py` no longer imports `capture.py` (hence
  `langgraph`) at import time: `LangGraphCapture` is a lazy module attribute
  that raises `ImportError: ... needs the 'langgraph' extra` on a core-only
  install. `whyfailed/canonical/__init__.py` gained explicit exports.
- `python -m whyfailed` (legacy CLI) prints which extras are missing and
  exits 2 on a core-only install instead of a traceback.
- extras: `langgraph`, `store`, `benchmark` (pyyaml, for `scripts/send_otlp.py`),
  `test`, `dev`; mention of the `[store]` extra was restored for sqlalchemy.
- `pyproject.toml` metadata: description, license `MIT` (SPDX string + `LICENSE`
  file), authors from `git config`, classifiers, the nine keywords requested,
  project URLs built from the real remote (`https://github.com/adem-hosni/whyfailed`).
- `fixtures/determinism.py` gained `comparable_view()`: the golden `run.json`
  files were recorded with langchain-core 1.9.2, while a fresh 3.11/3.12 install
  resolves 1.9.5, which adds `lc_versions` and `lc_tool_call_id` to callback
  metadata. The golden comparison now ignores those two version-only metadata
  keys (in `raw_events` and in the copied record metadata); the committed
  goldens are unchanged and 3.11/3.12/3.13 all pass all 814 tests.
- `python -m build` + `twine check dist/*`: both pass (sdist + wheel).

## Bugs / oddities observed in detector or ranking code (not fixed)

Listed here so they are not lost; none was changed by the launch-prep work.

1. `canonical/report.py:89-90` computes `roots` twice (the second comprehension
   is a no-op filter over the first); behaviour is correct, the code is redundant.
   More materially, `roots` is `[f for f in ranked if f.id not in {caused_by}]`
   and `root_causes` is rendered as **one** root-cause hypothesis per root. When a
   root links to several downstream findings (e.g. `truncation` + `invalid_tool_args`
   + `premature_termination` on the same step), only the highest-ranked root is
   shown under "ROOT CAUSES" and the other roots appear only in the status
   buckets; the linked children are shown as `-> ...` lines. Verified on
   `fixtures/canonical/truncation/truncation_anthropic` (3 findings, 2 roots,
   1 root cause printed).
2. `canonical/findings.py:link_causal_chains` docstring says "empty_tool_output
   at N + loop starting at N+1 -> the empty output is root", but `detect_empty_tool_output`
   skips tool steps that are members of a detected loop (`looped_tool_steps`), so
   the `loop` branch that looks for `empty_outputs` can only fire when the loop
   detector did **not** include the empty step — verify before relying on that
   link. The `chain_empty_output_loop` fixture expects only a `loop` finding
   (no `empty_tool_output`), which still satisfies the fixture contract.
3. `canonical/detectors.py:detect_loop` groups only **consecutive** tool steps
   with the same name; an interleaved pattern (A, B, A, B, A, B) is not a loop.
4. `canonical/findings.py:derive_status` evaluates `missing_data` only when
   there is no evidence; a candidate with evidence plus a non-empty
   `missing_data` list is confirmed if the step is `raw`. This is intentional
   per the docstring ("UNRESOLVED plus the exact missing_data fields") but the
   README wording "missing data is reported UNRESOLVED" is too broad.
5. `analysis/context_checks.py:state_message_not_in_prompt` is documented in
   `GAP_REPORT.md` §3 as firing on every completed run (final answer cannot be
   in the prompt that produced it). Legacy-pipeline only.
6. `analysis/config_diff.py` reports `tools.removed.*` for description-less
   tools per `GAP_REPORT.md` §3. Legacy-pipeline only.
7. `analysis/__init__.py` registers 9 detectors while README/AGENTS.md both say
   "seven" (legacy). Documentation conflict, not a code defect.
