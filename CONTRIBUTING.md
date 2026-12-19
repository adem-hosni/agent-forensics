# Contributing to whyfailed

Thanks for helping. Everything here is deterministic and offline by design; the
fastest way to contribute is a bug report with a redacted trace (see below) or
a scoped issue from [docs/good-first-issues.md](docs/good-first-issues.md).

## Setup

```bash
git clone https://github.com/adem-hosni/whyfailed.git && cd whyfailed
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
pip install -e ".[test]"           # core + langgraph + store + test tools
pip install -e ".[dev]"            # adds ruff
```

Python 3.11+ is recommended (3.10 works for the core canonical CLI and
detectors; `langgraph>=1.3` and `sqlalchemy>=2.1` need 3.11).

## Run the checks

```bash
python -m pytest -q
python -m scripts.eval_fixtures        # canonical precision/recall + baseline gate
python scripts/check_links.py          # relative markdown links and anchors
python -m ruff check .
python -m build && twine check dist/*
```

`python -m fixtures.agents evaluate` (legacy fixture agents A01–A10) and
`python -m scripts.eval_fixtures` must both stay green. Full descriptions are
in [docs/development.md](docs/development.md).

## Report a failure whyfailed missed

This is the most valuable contribution: a real trace where a run went wrong
and the tool found nothing or the wrong cause. Open the
**"Failed to detect"** issue form and attach the trace.

Write a redacted copy of the trace before attaching it:

```bash
whyfailed redact trace.json -o trace.redacted.json
```

`redact` replaces emails, API keys, tokens and similar patterns with stable
placeholders (`<EMAIL_1>`, ...) in a copy; the original file is not touched. It
only knows generic patterns, so open the copy and replace customer names, order
ids, addresses and other domain data by hand. `whyfailed analyze
trace.json --redact` redacts the report only.

## Add a fixture

Canonical fixtures live in `fixtures/canonical/<group>/<name>/{trace.json,expected.json}`:
write a builder in `fixtures/canonical/generate.py` using
`fixtures/canonical/builder.py: TraceBuilder`, register it with the exact
expected findings, run `python -m fixtures.canonical.generate`, then
`python -m scripts.eval_fixtures` (use `--update` only when the baseline
intentionally changes) and `python -m pytest -q tests/canonical`.

Real traces (redacted) go under `fixtures/canonical/real/<name>/trace.json`;
with an `expected.json` they are scored, without one they are listed for manual
review and kept out of the metrics. Details:
[docs/fixtures.md](docs/fixtures.md).

## Add a detector

1. Write the detector function `detect_xxx(index: TraceIndex, config:
   DetectorConfig) -> list[Candidate]` in `whyfailed/canonical/detectors.py`.
   Emit evidence only; do not decide the status yourself — `make_finding` and
   `derive_status` do that. Leave healthy runs silent.
2. Register it in `DETECTORS` and in the tuple in
   `canonical/report.py: analyze_trace`. Give it a severity and, if it is a
   heuristic, set `heuristic=True`.
3. Add fixtures that must fire and at least one that must not fire (see
   above). Follow the existing fixture-agent flow for legacy detectors
   (A01–A10 under `fixtures/agents/`, manifests under `fixtures/agents/manifests/`,
   described in [docs/fixtures.md](docs/fixtures.md#adding-a-new-agent)).
4. Document the trigger conditions and status in [docs/detectors.md](docs/detectors.md),
   and if user-facing, the workflow in [docs/usage.md](docs/usage.md).
5. Run `python -m scripts.eval_fixtures` and `python -m pytest -q`.

Do not add an LLM call to a detector. A feature that needs one must be opt-in,
isolated, and justified; open an issue first.

## Pull request checklist

- [ ] `python -m pytest -q` passes.
- [ ] `python -m scripts.eval_fixtures` passes (no regression vs `scripts/baseline.json`, no healthy-run finding).
- [ ] `python scripts/check_links.py` passes.
- [ ] `python -m ruff check .` passes.
- [ ] New behaviour has tests, including a must-not-fire case for detector changes.
- [ ] Docs updated (`README.md` if user-facing, `docs/detectors.md` for rules, `CHANGELOG.md` under "Unreleased").
- [ ] One logical change per commit; no unrelated formatting churn.
- [ ] No secrets, no customer data, no new dependencies without a stated reason.

By contributing you agree your contribution is licensed under the
[MIT License](LICENSE), and you follow the [Code of Conduct](CODE_OF_CONDUCT.md).
