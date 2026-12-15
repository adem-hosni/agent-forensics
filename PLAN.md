# PLAN — canonical trace format, finding/ranking layer, detectors, importers, CLI

## Current architecture (verified)

- `agent_forensics/capture.py` + `processor.py` stream LangGraph events into `WorkflowTrace` (`events.py`: nodes, tool_calls, llm_calls, state_history, errors, raw_events; timestamps are real, run ids are UUIDs).
- `analysis/` holds deterministic detectors returning `FindingBundle` (`findings.py`: `rule_id`, `status` CONFIRMED/SUSPECTED/UNRESOLVED/RULED_OUT, `evidence` with run/step/field_path resolved by `refs.py`).
- `report/` groups findings into ranked hypotheses (`engine.py`, `builders.py`, `render.py`, schema `2.0.0`, markdown/JSON).
- `fixtures/recordings/<A01..A10>/run.json` are normalised golden recordings (`step-<n>` ids, `<time>`); re-recording is asserted byte-identical. `fixtures/detector_scan.py` runs every detector, `fixtures/manifests/*.json` describe expected findings.
- Recorded `responses` is the flat LangChain message dict (`content`, `tool_calls`, `invalid_tool_calls`, `response_metadata.finish_reason`, `additional_kwargs`); there is no separate provider body, so `raw_response` is the recorded message envelope.
- Tests: pytest (355 passing); lint: `ruff check .`; packaging: pyproject.toml (no console script yet). jsonschema/PyYAML installed in `.venv` but not declared.

## Files to add

- `agent_forensics/canonical/`: `schema.py` (v1 models + `validate`), `recorder_export.py`, `config.py`, `io.py`, `providers.py` + `provider_data.py` (data file), `detectors.py`, `ranking.py`, `render.py`, `redaction.py`, `analysis_cli.py`, `importers/{otel_genai,openinference}.py`.
- `fixtures/canonical/<name>/{trace.json,expected.json}`, `fixtures/canonical/importers/` samples, `scripts/eval_fixtures.py`, `scripts/baseline.json`.
- Tests under `tests/canonical/`; `README` quickstart section; `NOTES.md`.

## Files to change

- `pyproject.toml`: console script `agent-forensics = agent_forensics.analysis_cli:main`, declare `jsonschema`.
- `AGENTS.md` section 10 map (codebase map maintenance rule).

## Conflicts with this spec (resolved conservatively)

1. `analyze` already exists (legacy `--store/--run`) and `import` is a keyword: the new CLI is `python -m agent_forensics.canonical` with the same argv, the console script points at it, and the legacy CLI gains an opt-in `--canonical` switch on `analyze` and an `import-trace` alias. Existing tests untouched.
2. `findings.py` `FindingStatus` uses uppercase values and `report/model.py` requires `datetime`; the new finding model is a separate module so the legacy report stays byte-identical.
3. Existing golden recordings are normalised (`step-n` ids, `<time>`); `WorkflowTrace.model_validate` rejects them. The recorder exporter accepts both real traces and raw (un-normalised) dicts, and takes timestamps from the dict so normalised input survives.
4. Determinism vs `generated_at`: the canonical report carries no timestamp and no run random id; evidence `excerpt` is a string capped at 300 chars.
5. Loop detector can coexist with legacy `llm_response.repeated_tool_call` on the same recording: the canonical engine runs only canonical detectors.
