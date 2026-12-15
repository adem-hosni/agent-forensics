"""Evaluate every canonical fixture against its expected findings.

Prints a table with, per failure type, precision and recall, plus the
false-positive count on the healthy runs. Writes/compares ``scripts/baseline.json``
so CI fails when recall drops or a healthy run starts producing findings.

Usage::

    python -m scripts.eval_fixtures            # print table, check the baseline
    python -m scripts.eval_fixtures --update   # rewrite the baseline file
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

from agent_forensics.canonical.findings import Status
from agent_forensics.canonical.importers.otel_genai import import_otel
from agent_forensics.canonical.importers.openinference import import_openinference
from agent_forensics.canonical.report import analyze_trace
from agent_forensics.canonical.schema import Trace

from fixtures.canonical.builder import FIXTURES_DIR, load_fixture_expected, load_fixture_trace

BASELINE_PATH = Path(__file__).resolve().parent / "baseline.json"

# Importer samples: (file, importer). Expected failure types come from the
# committed sample content; every finding must stay non-confirmed.
IMPORT_SAMPLES = [
    ("otel_openai_sample.json", import_otel, set()),
    ("otel_gemini_truncated_sample.json", import_otel, {"truncation"}),
    (
        "openinference_anthropic_sample.json",
        import_openinference,
        {"empty_response"},
    ),
    (
        "openinference_openai_truncated_sample.json",
        import_openinference,
        {"empty_response", "truncation"},
    ),
]

GROUP_NAMES = {
    "healthy": "healthy",
    "empty_response": "empty_response",
    "truncation": "truncation",
    "invalid_tool_args": "invalid_tool_args",
    "loop": "loop",
    "tool_output_drift": "tool_output_drift",
    "empty_tool_output": "empty_tool_output",
    "premature_termination": "premature_termination",
    "causal_chains": "causal_chains",
    "recordings": "recordings (recorder goldens)",
    "importers": "importers (parsed_only)",
}


@dataclass
class Case:
    name: str
    failure_type: str
    expected: set[str]
    actual: set[str]
    healthy: bool
    confirmed: int = 0


def collect_cases() -> list[Case]:
    cases: list[Case] = []
    for directory in sorted(p.parent for p in FIXTURES_DIR.rglob("trace.json")):
        group = directory.relative_to(FIXTURES_DIR).parts[0]
        expected = load_fixture_expected(directory)
        report = analyze_trace(load_fixture_trace(directory))
        want = {f["failure_type"] for f in expected["findings"]}
        got = {f.failure_type for f in report.findings}
        healthy = group == "healthy" or not want
        name = directory.relative_to(FIXTURES_DIR).as_posix()
        if healthy:
            cases.append(Case(name, "healthy", set(), got, True))
            continue
        for failure_type in want | got:
            cases.append(Case(name, failure_type, want, got, False))

    # The recorder goldens are separated so their behaviour stays visible
    # next to the hand-authored cases for the same failure type.
    for case in list(cases):
        if case.name.startswith("recordings/") and not case.healthy:
            cases.append(
                Case(case.name, f"recordings:{case.failure_type}", case.expected, case.actual, False)
            )
            cases.remove(case)

    for filename, importer, want in IMPORT_SAMPLES:
        payload = json.loads((FIXTURES_DIR / "importers" / filename).read_text(encoding="utf-8"))
        report = analyze_trace(importer(payload))
        got = {f.failure_type for f in report.findings}
        confirmed = sum(1 for f in report.findings if f.status == Status.CONFIRMED)
        cases.append(
            Case(f"importers/{filename}", "importers", set(want), got, False, confirmed)
        )
    return cases


def _type_order(failure_type: str) -> tuple[int, str]:
    order = [
        "empty_response",
        "truncation",
        "invalid_tool_args",
        "loop",
        "tool_output_drift",
        "empty_tool_output",
        "premature_termination",
        "causal_chains",
        "recordings (recorder goldens)",
        "importers",
        "healthy",
        "recordings:loop",
        "recordings:truncation",
        "recordings:invalid_tool_args",
        "recordings:empty_response",
    ]
    return (order.index(failure_type) if failure_type in order else len(order), failure_type)


def summarize(cases: list[Case]) -> dict[str, dict]:
    buckets: dict[str, dict] = {}
    for case in cases:
        b = buckets.setdefault(
            case.failure_type,
            {"tp": 0, "fp": 0, "fn": 0, "cases": set(), "healthy": case.healthy,
             "failure_positive": 0},
        )
        b["cases"].add(case.name)
        if case.healthy:
            b["fp"] += len(case.actual - case.expected)
            continue
        b["failure_positive"] += 1
        b["tp"] += len(case.expected & case.actual)
        b["fp"] += len(case.actual - case.expected)
        b["fn"] += len(case.expected - case.actual)
    return buckets


def metrics_total(buckets: dict[str, dict]) -> tuple[float, float]:
    tp = sum(b["tp"] for b in buckets.values())
    fp = sum(b["fp"] for b in buckets.values())
    fn = sum(b["fn"] for b in buckets.values())
    precision = tp / (tp + fp) if (tp + fp) else 1.0
    recall = tp / (tp + fn) if (tp + fn) else 1.0
    return precision, recall


def metrics(row: dict) -> tuple[float, float]:
    precision = row["tp"] / (row["tp"] + row["fp"]) if (row["tp"] + row["fp"]) else 1.0
    recall = row["tp"] / (row["tp"] + row["fn"]) if (row["tp"] + row["fn"]) else 1.0
    return precision, recall


def render_table(cases: list[Case]) -> list[str]:
    buckets = summarize(cases)
    lines = [
        f"{'failure type':<32} {'cases':>5} {'failure-positive':>8} {'tp':>3} "
        f"{'fp':>3} {'fn':>3} {'precision':>9} {'recall':>6}",
        "-" * 85,
    ]
    for failure_type in sorted(buckets, key=_type_order):
        row = buckets[failure_type]
        p, r = metrics(row)
        lines.append(
            f"{failure_type:<32} {len(row['cases']):>5} {row['failure_positive']:>8} "
            f"{row['tp']:>3} {row['fp']:>3} {row['fn']:>3} {p:>9.2f} {r:>6.2f}"
        )
    healthy = [c for c in cases if c.healthy]
    fp_healthy = sum(len(c.actual - c.expected) for c in healthy)
    all_cases = len(cases)
    lines.append("-" * 85)
    lines.append(
        f"{'overall':<32} {all_cases:>5} "
        f"{sum(r['failure_positive'] for r in buckets.values()):>8} "
        f"{sum(r['tp'] for r in buckets.values()):>3} "
        f"{sum(r['fp'] for r in buckets.values()):>3} "
        f"{sum(r['fn'] for r in buckets.values()):>3} "
        f"{metrics_total(buckets)[0]:>9.2f} {metrics_total(buckets)[1]:>6.2f}"
    )
    lines.append(
        f"FALSE POSITIVES ON HEALTHY RUNS: {fp_healthy} "
        f"({len(healthy)} healthy runs; column 'fp' counts reported failure types "
        "that were not expected)"
    )
    confirmed_on_imports = sum(c.confirmed for c in cases if c.failure_type == "importers")
    lines.append(f"confirmed findings on imported (parsed_only) traces: {confirmed_on_imports}")
    return lines


def baseline_payload(cases: list[Case]) -> dict:
    buckets = summarize(cases)
    return {
        "recall": {
            k: round(metrics(v)[1], 4)
            for k, v in sorted(buckets.items())
            if not v["healthy"]
        },
        "healthy_findings": sum(
            len(c.actual - c.expected) for c in cases if c.healthy
        ),
    }


def check_baseline(cases: list[Case], update: bool) -> list[str]:
    payload = baseline_payload(cases)
    healthy_findings = payload["healthy_findings"]
    problems: list[str] = []
    if healthy_findings:
        problems.append(f"{healthy_findings} finding(s) on healthy runs")
    if update:
        BASELINE_PATH.write_text(
            json.dumps(payload, sort_keys=True, indent=2) + "\n", encoding="utf-8"
        )
        return problems
    if not BASELINE_PATH.exists():
        problems.append(f"missing baseline {BASELINE_PATH}; run with --update")
        return problems
    base = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    committed = base.get("recall", {})
    print()
    print(f"{'failure type':<38} {'baseline':>8} {'now':>8}")
    print("-" * 56)
    for failure_type, value in payload["recall"].items():
        previous = committed.get(failure_type)
        print(f"{failure_type:<38} {previous if previous is not None else '-':>8} {value:>8}")
        if previous is not None and value + 1e-9 < previous:
            problems.append(f"recall for {failure_type} dropped {previous} -> {value}")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate canonical fixtures.")
    parser.add_argument("--update", action="store_true", help="rewrite scripts/baseline.json")
    parser.add_argument("--quiet", action="store_true", help="only the baseline check")
    args = parser.parse_args(argv)
    cases = collect_cases()
    if not args.quiet:
        print("\n".join(render_table(cases)))
    problems = check_baseline(cases, args.update)
    if problems:
        print("\nFAILED:", file=sys.stderr)
        for problem in problems:
            print(f"  - {problem}", file=sys.stderr)
        return 1
    print("\nOK: no false positives on healthy runs; recall meets the baseline")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
