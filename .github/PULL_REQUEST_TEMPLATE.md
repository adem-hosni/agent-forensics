## What does this PR change?

<!-- One or two sentences. Link the issue it closes: "Closes #123". -->

## Why?

<!-- The failure or gap this addresses. -->

## Checklist

- [ ] `python -m pytest -q` passes
- [ ] `python -m scripts.eval_fixtures` passes (no regression vs `scripts/baseline.json`, no healthy-run finding)
- [ ] `python scripts/check_links.py` passes
- [ ] `python -m ruff check .` passes
- [ ] New behaviour is tested, including a must-not-fire case for detector changes
- [ ] Docs updated (`README.md`, `docs/detectors.md`, `CHANGELOG.md` under Unreleased)
- [ ] One logical change per commit; no secrets, no customer data, no new dependency without a reason
