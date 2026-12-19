# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- **Zero-file first run**: `whyfailed demo` runs one of three sample traces
  bundled in the package (`truncated_tool_call`, `tool_output_drift`,
  `tool_loop`: `--list`, `<name>`, `--save`), no input file or checkout needed.
- **CLI that guesses right**: `whyfailed <path>` is shorthand for `analyze`;
  files, directories and `-` (stdin) auto-detect canonical traces, recorder
  `run.json`, OTel GenAI and OpenInference spans and print `detected: ...` to
  stderr. `whyfailed last` (`.whyfailed/runs/`), `whyfailed explain [failure_type]`,
  `whyfailed formats`, a short no-argument help screen, `--no-color`
  (respects `NO_COLOR` and non-TTY stdout), `--debug`, colored status labels
  and an explicit clean-run line.
- **Simple Python API**: `whyfailed.analyze(source, **options) -> Report`
  (path, JSON string, dict, `Trace` or `WorkflowTrace`; same auto-detection),
  `Report` (`.ok`, `.root_causes`, `.confirmed`, `.suspected`, `.unresolved`,
  `str()`, `.to_markdown()`, `.to_json()`, `_repr_markdown_()`, `.raise_if()`),
  `whyfailed.check(source, fail_on=...)`, `whyfailed.watch(graph)` (sync
  `invoke` / async `ainvoke` returning the graph's result, saving to
  `.whyfailed/runs/<run_id>.json`, `last_report()`), `py.typed`, one-line
  lazy-import errors (`This needs the langgraph extra: pip install 'whyfailed[langgraph]'`).
- `[all]` extra; `python -m whyfailed` now runs the canonical CLI (the legacy
  stored-run CLI is `python -m whyfailed.cli`).
- `scripts/gen_cli_docs.py` generates `docs/cli.md` from `--help`; CI checks it.
- Docs: `docs/quickstart.md`, `docs/python-api.md`, `docs/troubleshooting.md`.

### Changed

- Text report: first summary line `2 findings: 2 confirmed, 0 suspected, 0
  unresolved`; zero findings print `clean: ...` and state that it is not proof
  the answer was correct.
- `whyfailed.canonical.__main__` forwards to the shared CLI dispatcher.

## [0.1.0] - 2026-12-19

First public release: debug failed AI agent runs — deterministic root-cause
analysis for LangGraph, OpenTelemetry and OpenInference traces; no LLM calls.
Offline; no API keys; no network. Published on PyPI as `whyfailed` (the CLI
command is `whyfailed`, the import package `whyfailed`).

### Added

- **Canonical analysis path** (`whyfailed/canonical`, console script
  `whyfailed`): versioned canonical trace (`trace_schema_version: "1"`)
  with path-based validation; seven deterministic detectors — `empty_response`,
  `truncation`, `invalid_tool_args`, `loop`, `tool_output_drift`,
  `empty_tool_output`, `premature_termination`; one shared status function
  (`confirmed` / `suspected` / `unresolved`); causal-chain linking; deterministic
  finding ids; text / markdown / JSON reports; `--redact` and
  `--redaction-config`; `--baseline`, `--loop-threshold`, `--strict`, `--out`,
  `--version`.
- **Importers** — `whyfailed import otel|openinference` converts
  OpenTelemetry GenAI and OpenInference span exports into canonical traces;
  `export_recorder_trace` converts a LangGraph recorder trace (`WorkflowTrace`
  or its dict, raw or normalised) to the canonical schema.
- **LangGraph recorder** (`LangGraphCapture`, `[langgraph]` extra): capture via
  `astream_events(v2)` with raw event payloads, prompts, raw responses, tool
  I/O, state history and errors; `redact=True`, `max_payload_chars`,
  `raise_on_error`, `astream`, `on_partial`.
- **Legacy stored-run pipeline** (`python -m whyfailed`, `[store]` extra):
  SQLAlchemy 2.0 persistence (SQLite / Postgres, schema v4 with additive
  migrations), nine detectors (`llm_response` R01–R20, `config_diff`,
  `tool_drift`, `prompt_diff`, `context_checks`, `tool_selection`, `behavioral`,
  `claims`, `missing_steps`), ranked `Report` with `RankTuple`, coverage matrix,
  elimination hypothesis (`no_input_fault_detected`) and `content_hash`,
  `prompt-diff`, `profiles`, `diff`.
- **Replayable regression cases** (`case export|validate|list`): freeze a
  `decision` step or a `full-run` into a pytest case with recorded tool outputs
  and stable redaction placeholders.
- **Faultlab benchmark**: 28 synthetic faults × 2 variants plus controls over a
  deterministic reference LangGraph agent.
- **Evaluation suite**: `fixtures/canonical` (hand-built traces, recorder
  goldens, importer samples), `python -m scripts.eval_fixtures` with a
  precision/recall baseline gate (`scripts/baseline.json`) and zero findings on
  healthy runs.
- **Fixture agents A01–A10** with manifests, recorded goldens and
  `python -m fixtures.agents evaluate`.
- **Head-to-head tooling**: `exporters/otel_replay.py`, `scripts/send_otlp.py`,
  `scripts/make_scoring_sheet.py` and `docs/head_to_head_protocol.md`.
- **Packaging**: extras `langgraph`, `store`, `benchmark`, `test`, `dev`;
  `requires-python = ">=3.10"`; MIT license; example traces under `examples/`
  (`refund_trace.json`, `tool_drift_trace.json`, `baselines/`); docs under
  `docs/` with a link checker (`scripts/check_links.py`); CI and PyPI trusted
  publishing workflows.

### Known limitations

- A fluent but wrong answer stays `unresolved` by design (it needs an oracle /
  opt-in LLM call).
- Without `--baseline`, `tool_output_drift` only compares a run against itself.
- Provider finish-reason tables (`canonical/provider_data.py`) are marked
  unverified.
- Without the `langgraph` extra on Python 3.10, only the canonical path is
  available (`langgraph>=1.3` and `sqlalchemy>=2.1` require Python 3.11).

[Unreleased]: https://github.com/adem-hosni/whyfailed/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/adem-hosni/whyfailed/releases/tag/v0.1.0
