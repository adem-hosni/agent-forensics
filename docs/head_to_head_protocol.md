# Head-to-head protocol

Goal: compare how well each competitor tool helps you find the root cause of a
broken agent run, using the same exported spans for every tool and without
leaking the answer to the tool.

**Scoring rule: score from tool output only, never from your own knowledge of
the expected answer.** If the tool does not show a cause, the answer is "no",
even if you know what it is.

## 1. Prepare the exports

1. Put everything under one directory per profile:
   `python -m exporters.otel_replay fixtures/canonical --all-profiles -o out/`
2. Read `out/export_report.md` once. It lists what each profile cannot carry,
   so an expected failure type no export can express is never scored against a
   tool.
3. Never send `MANIFEST.json`; it names the fixtures and the expected answers.

## 2. Fill the config
Complete `competitors.config.yaml` (url, headers, secret env var names, project)
from vendor docs and export the secrets into your shell. Dry run:
`python -m scripts.send_otlp --target <tool> --dir out/otel_genai`; add
`--send` to transmit.

## 3. Send and investigate, one tool at a time

- [ ] **phoenix** — TODO(vendor): project key / space, OTLP endpoint.
  Send: `python -m scripts.send_otlp --target phoenix --dir out/otel_genai --send`.
  Trigger the investigation feature: TODO(vendor): name of the trace/root-cause
  view. Record the link to the trace you opened.
- [ ] **braintrust** — TODO(vendor): project, endpoint.
  Send with the same command and `--target braintrust`.
  Trigger: TODO(vendor): experiment/trace analysis view. Record the link.
- [ ] **langsmith** — TODO(vendor): project, endpoint.
  Send with `--target langsmith`.
  Trigger: TODO(vendor): trace tree / run insights view. Record the link.

Between tools, restart from a clean view so one tool's answer cannot prime the
next.

## 4. Build the sheet

`python -m scripts.make_scoring_sheet out/otel_genai/MANIFEST.json -o scoring_sheet.csv`
Row filters: `--profile otel_genai|openinference` (a dir like `out/` works) and
`--since <text>` (fixture_id/run_id substring); columns never change.

One row per trace, including the healthy runs (record any finding there as a
false positive). Fill, per tool: `detected` (yes / partial / no),
`named_correct_cause` (yes / no), `false_positive_notes`, `result_link`, and
`manual_time_minutes` (time you spent in that tool on that trace). Leave a cell
empty only when the tool was not run on that trace.

## 5. Reporting

Score each trace from what the tool displayed. Do not consult
`expected_failure_types` while judging, only afterwards when filling the sheet.
Diff the two profiles' sheets to see whether one convention loses causes the
other keeps.
