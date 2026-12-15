# Real traces (manual review)

Drop exported traces here to have `python -m scripts.eval_fixtures` analyse them:

```
fixtures/real/<name>/trace.json      # canonical trace (or a recorder run.json)
fixtures/real/<name>/expected.json   # OPTIONAL
```

* **With `expected.json`** (`{"findings": [{"failure_type", "status", "steps"}]}`)
  the trace is scored exactly like the synthetic fixtures (row group `real`).
* **Without `expected.json`** the eval prints every finding (failure type,
  status, `missing_data`) under "REAL TRACES ... manual review — not counted"
  and excludes it from precision, recall and the baseline gate.

Do not commit customer data. Redact with `agent-forensics analyze --redact`
before saving a trace here; the eval never sends anything anywhere.
