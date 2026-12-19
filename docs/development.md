# Development

## Setup

```bash
git clone https://github.com/adem-hosni/whyfailed.git && cd whyfailed
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
pip install -e ".[test]"           # core + langgraph + store + pytest + build + twine
pip install -e ".[dev]"            # adds ruff
```

Extras (`pyproject.toml`):

| Extra | Adds | Needed for |
| --- | --- | --- |
| core (no extra) | `pydantic`, `jsonschema` | canonical `whyfailed` CLI, `whyfailed.canonical` |
| `langgraph` | `langgraph`, `langchain-core`, `anyio` | `LangGraphCapture`, fixtures, faultlab |
| `store` | `sqlalchemy` | `whyfailed.storage`, `python -m whyfailed.cli` |
| `benchmark` | `pyyaml` | `scripts/send_otlp.py` |
| `test` | all of the above + `pytest`, `pytest-asyncio`, `pytest-cov`, `build`, `twine` | the suite and packaging checks |
| `dev` | `ruff` | lint |

`pyproject.toml` sets `requires-python = ">=3.10"`.

## Commands

```bash
python -m pytest -q                              # full suite
python -m scripts.eval_fixtures                  # canonical precision/recall + baseline gate
python -m scripts.eval_fixtures --update         # rewrite scripts/baseline.json after an intended change
python -m fixtures.agents evaluate               # legacy fixture agents vs manifests (needs [langgraph])
python -m fixtures.canonical.generate            # regenerate fixtures/canonical
python -m examples.generate_examples             # regenerate examples/*trace*.json
python -m whyfailed.faultlab.cli list      # inspect the fault catalog
python -m ruff check .                           # lint gate
python scripts/check_links.py                    # relative markdown links and anchors
python -m build && twine check dist/*            # sdist + wheel, metadata check
python examples/warehouse_restock_agent.py       # end-to-end legacy pipeline demo
```

Coverage per target (whole-suite coverage that touches the SQLite store crashes
inside SQLAlchemy's C extension under `coverage` with SQLAlchemy 2.1.10 /
Python 3.13; this is a tooling incompatibility, not a test failure):

```bash
python -m pytest -q --cov=whyfailed.canonical --cov-report=term-missing
python -m pytest -q --cov=whyfailed.analysis.behavioral --cov-report=term-missing
```

## Project layout

```
whyfailed/
├── capture.py, processor.py, events.py   # LangGraph recorder -> WorkflowTrace   [langgraph]
├── storage/                              # SQLAlchemy persistence                 [store]
├── analysis/                             # legacy detectors (9) + configs         [core]
├── report/                               # legacy evidence -> ranked hypotheses   [core]
├── cases/                                # replayable regression cases
├── faultlab/                             # synthetic fault benchmark              [langgraph]
├── canonical/                            # canonical trace + 7 detectors + CLI    [core]
│   └── importers/                        # OTel GenAI, OpenInference
├── trace_search.py                       # find a named step in a stored trace
├── cli_main.py, __main__.py              # canonical CLI (whyfailed / python -m whyfailed)
└── cli.py                                # legacy stored-run CLI (python -m whyfailed.cli)
examples/                                 # runnable demos + demo traces
├── refund_trace.json                     # 30-second demo (generated)
├── tool_drift_trace.json, baselines/     # --baseline demo (generated)
└── generate_examples.py
fixtures/                                 # legacy fixture agents A01..A10 + canonical fixtures
├── agents/, recordings/, domain/, manifests.py, harness.py
└── canonical/                            # trace.json + expected.json per case, importers/, real/
scripts/                                  # eval_fixtures, check_links, send_otlp, make_scoring_sheet
exporters/otel_replay.py                  # OTLP/JSON replay export for head-to-head
tests/                                    # pytest suite (tests/canonical for the canonical path)
docs/                                     # all documentation, see docs/index.md
├── usage.md                              # how to use it (the three trace paths, commands)
└── trace-format.md                       # canonical trace schema v1
```

## Conventions

- Every detector ships with tests using recorded fixtures, including at least one
  case where it must not fire.
- No silent failures in the analysis code; surface errors explicitly.
- Do not add dependencies without stating why.
- Do not add LLM calls without explicit approval; any LLM-assisted step must be
  optional and clearly isolated.
- Never change detector behaviour, ranking, schemas or fixture expectations
  without a commit that says so and updates the fixture contract.

Deeper architecture notes: [architecture.md](architecture.md). Contribution
workflow and PR checklist: [CONTRIBUTING.md](../CONTRIBUTING.md). Known issues
worth picking up: [good-first-issues.md](good-first-issues.md).
