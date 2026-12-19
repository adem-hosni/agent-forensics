# Documentation index

`whyfailed` — debug failed AI agent runs. Deterministic root-cause analysis
for LangGraph, OpenTelemetry and OpenInference traces. No LLM calls.

Start here: [README](../README.md) (install, 30-second demo, what it detects).

## Using it

| Document | What it covers |
| --- | --- |
| [quickstart.md](quickstart.md) | 30-second start, the three ways to use it, a CI step |
| [python-api.md](python-api.md) | Simple API (`analyze`, `Report`, `check`, `watch`) vs advanced API (original module paths) |
| [cli.md](cli.md) | Generated from `--help`: every command, flag, exit code, auto-detection rules, bundled samples |
| [troubleshooting.md](troubleshooting.md) | Empty report, unrecognized format, async errors in notebooks, missing extras, colors |
| [usage.md](usage.md) | Practical guide: install, the three ways to get a trace (LangGraph recorder, OTel/OpenInference import, own canonical trace), Python API, command and option reference, reading a report, CI use, troubleshooting |
| [trace-format.md](trace-format.md) | Canonical trace schema v1: every top-level field, step type and payload, a verified minimal example, `validate` errors |
| [detectors.md](detectors.md) | All rule tables: the 7 canonical detectors with trigger conditions, status derivation, causal chains and ranking; the 9 legacy detectors; provider finish-reason classes; documented false positives |
| [report-format.md](report-format.md) | Canonical text/markdown/JSON report sections and exit codes; legacy report sections, status definitions, ranking tuple, `content_hash`, JSON schema |
| [sample-output.txt](sample-output.txt) | Exact output of `whyfailed analyze examples/refund_trace.json` |
| [legacy-pipeline.md](legacy-pipeline.md) | The stored-run pipeline (`python -m whyfailed.cli`): capture, SQLite/Postgres storage, legacy detectors, report, regression cases, faultlab — and when to use it instead of the canonical path |
| [architecture.md](architecture.md) | Two analysis paths side by side; then the capture layer, storage, legacy analysis, ranking, cases, faultlab, performance numbers |
| [regression-cases.md](regression-cases.md) | Freezing a failure into a replayable pytest case (legacy pipeline) |
| [storage.md](storage.md) | SQLAlchemy storage schema, store API, capture options (legacy pipeline) |
| [head-to-head-competitors.md](head-to-head-competitors.md) | OTel replay exporter, OTLP sender, scoring sheet for comparing against observability tools |
| [head_to_head_protocol.md](head_to_head_protocol.md) | Step-by-step manual protocol for the head-to-head comparison |

## Contributing and testing

| Document | What it covers |
| --- | --- |
| [../CONTRIBUTING.md](../CONTRIBUTING.md) | Setup, tests, eval, adding a fixture or detector, PR checklist |
| [development.md](development.md) | Dev commands, extras, project layout, conventions |
| [fixtures.md](fixtures.md) | Fixture agents A01–A10, gap analysis, adding a legacy agent or a canonical fixture |
| [good-first-issues.md](good-first-issues.md) | 8–10 scoped issue drafts based on real gaps |
| [../CHANGELOG.md](../CHANGELOG.md) | Release history |
| [../GAP_REPORT.md](../GAP_REPORT.md) | What the legacy detectors find in the fixture agents, and what they miss |

## Launch

| Document | What it covers |
| --- | --- |
| [demo.md](demo.md) | 30–45 second terminal demo script (`demo.tape` for `vhs`) |
| [LAUNCH_CHECKLIST.md](LAUNCH_CHECKLIST.md) | Exact steps for the maintainer: license, PR, tag, PyPI, repo settings, labels, issues, demo, social preview |
| [launch-posts.md](launch-posts.md) | Drafts for Show HN, r/LangChain, LangChain Forum |

## History and audits (read as snapshots, not current status)

| Document | What it covers |
| --- | --- |
| [audit-notes.md](audit-notes.md) | Pre-launch audit: stale README claims, conflicts between the two pipelines, minimum Python version |
| [eval-report.md](eval-report.md) | Repository audit against `AGENTS.md` from 2026-12-09; several findings have since been fixed |
| [capture-audit.md](capture-audit.md) | Recorder audit against the four requirements behind the A08 failure |
| [INVENTORY.md](INVENTORY.md) | Early codebase inventory |
