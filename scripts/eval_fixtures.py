"""Evaluate every canonical fixture against its expected findings.

Two metric families are reported side by side:

* per finding: ``tp`` / ``fp`` / ``fn`` count expected-vs-reported *failure
  types*; an UNRESOLVED finding that names ``missing_data`` is a data gap, not
  a wrong claim, so it is listed under ``gaps`` instead of ``fp``.
* per case: a case is ``tp`` when every expected failure type was reported,
  ``fp`` when it expects nothing but a finding appeared, ``partial`` when some
  expectation was reported and some was not, ``fn`` when none was reported.

Any ``fixtures/real/<dir>`` trace is analysed too: with an ``expected.json`` it
is scored like the other fixtures; without one its findings are printed for
manual review and kept out of every metric.

``scripts/baseline.json`` holds the committed recall AND precision baselines;
CI fails when any row drops below its baseline or a healthy run produces a
finding.

Usage::

    python -m scripts.eval_fixtures            # print tables, check the baseline
    python -m scripts.eval_fixtures --update   # rewrite the baseline file
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from agent_forensics.canonical.findings import Status
from agent_forensics.canonical.importers.otel_genai import import_otel
from agent_forensics.canonical.importers.openinference import import_openinference
from agent_forensics.canonical.report import analyze_trace
from agent_forensics.canonical.schema import Trace

from fixtures.canonical.builder import FIXTURES_DIR, load_fixture_expected, load_fixture_trace

BASELINE_PATH = Path(__file__).resolve().parent / "baseline.json"
REAL_DIR = FIXTURES_DIR / "real"

# Importer samples: (file, importer, expected failure types). The samples carry
# no raw provider body, so every finding must stay non-confirmed.
IMPORT_SAMPLES = [
    ("otel_openai_sample.json", import_otel, set()),
    ("otel_gemini_truncated_sample.json", import_otel, {"truncation"}),
    (
        "openinference_anthropic_sample.json",
        import_openinference,
        set(),
    ),
    (
        "openinference_openai_truncated_sample.json",
        import_openinference,
        {"truncation"},
    ),
]


@dataclass
class Case:
    name: str
    group: str
    expected: set[str]
    actual: set[str]
    gaps: set[str]
    healthy: bool
    confirmed: int = 0


@dataclass
class RealTrace:
    name: str
    findings: list[tuple[str, str, list[str]]]
    scored: bool
    expected: set[str] = field(default_factory=set)
    actual: set[str] = field(default_factory=set)
    gaps: set[str] = field(default_factory=set)


def _is_gap(status: Status, missing_data: list[str]) -> bool:
    """UNRESOLVED + missing_data = "anomaly seen, data cannot decide"."""
    return status == Status.UNRESOLVED and bool(missing_data)


def _case_from_report(
    name: str, group: str, want: set[str], report, healthy: bool
) -> Case:
    actual = {f.failure_type for f in report.findings}
    gaps = {f.failure_type for f in report.findings if _is_gap(f.status, f.missing_data)}
    return Case(
        name=name,
        group=group,
        expected=want,
        actual=actual,
        gaps=gaps,
        healthy=healthy,
        confirmed=sum(1 for f in report.findings if f.status == Status.CONFIRMED),
    )


def collect_cases() -> tuple[list[Case], list[RealTrace]]:
    cases: list[Case] = []
    for directory in sorted(p.parent for p in FIXTURES_DIR.rglob("trace.json")):
        group = directory.relative_to(FIXTURES_DIR).parts[0]
        name = directory.relative_to(FIXTURES_DIR).as_posix()
        expected_path = directory / "expected.json"
        if group == "real":
            continue
        expected = load_fixture_expected(directory)
        report = analyze_trace(load_fixture_trace(directory))
        want = {f["failure_type"] for f in expected["findings"]}
        healthy = group == "healthy" or not want
        if healthy:
            cases.append(_case_from_report(name, "healthy", set(), report, True))
            continue
        cases.append(_case_from_report(name, group, want, report, False))

    for filename, importer, want in IMPORT_SAMPLES:
        payload = json.loads((FIXTURES_DIR / "importers" / filename).read_text(encoding="utf-8"))
        report = analyze_trace(importer(payload))
        cases.append(
            _case_from_report(f"importers/{filename}", "importers", set(want), report, False)
        )

    real: list[RealTrace] = []
    if REAL_DIR.is_dir():
        for directory in sorted(p.parent for p in REAL_DIR.rglob("trace.json")):
            report = analyze_trace(load_fixture_trace(directory))
            findings = [
                (f.failure_type, f.status.value, list(f.missing_data)) for f in report.findings
            ]
            name = directory.relative_to(REAL_DIR).as_posix()
            expected_path = directory / "expected.json"
            if expected_path.exists():
                expected = json.loads(expected_path.read_text(encoding="utf-8"))
                want = {f["failure_type"] for f in expected.get("findings", [])}
                entry = _case_from_report(name, "real", want, report, not want)
                cases.append(entry)
                real.append(
                    RealTrace(
                        name=name,
                        findings=findings,
                        scored=True,
                        expected=entry.expected,
                        actual=entry.actual,
                        gaps=entry.gaps,
                    )
                )
            else:
                real.append(RealTrace(name=name, findings=findings, scored=False))
    return cases, real


# ------------------------------------------------------------------ metrics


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
        "recordings:empty_response",
        "recordings:invalid_tool_args",
        "recordings:loop",
        "recordings:truncation",
        "importers",
        "real",
        "healthy",
    ]
    return (order.index(failure_type) if failure_type in order else len(order), failure_type)


def summarize(cases: list[Case]) -> dict[str, dict]:
    """Per-finding metrics grouped by failure type (recorder goldens by type)."""
    buckets: dict[str, dict] = {}
    for case in cases:
        key = case.group
        if key == "recordings" and not case.healthy:
            key = f"recordings:{next(iter(case.expected))}"
        b = buckets.setdefault(
            key,
            {"tp": 0, "fp": 0, "fn": 0, "gaps": 0, "healthy": case.healthy},
        )
        if case.healthy:
            unexpected = case.actual - case.expected - case.gaps
            b["fp"] += len(unexpected)
            b["gaps"] += len(case.actual & case.gaps)
            continue
        b["tp"] += len(case.expected & case.actual)
        extra = case.actual - case.expected
        b["expected"] = b.get("expected", 0) + len(case.expected)
        b["fp"] += len(extra - case.gaps)
        b["gaps"] += len(extra & case.gaps)
        b["fn"] += len(case.expected - case.actual)
    return buckets


def summarize_cases(cases: list[Case]) -> dict[str, dict]:
    """Per-case metrics: tp / fp / partial / fn counts per group."""
    buckets: dict[str, dict] = {}
    for case in cases:
        key = case.group
        if key == "recordings" and not case.healthy:
            key = f"recordings:{next(iter(case.expected))}"
        b = buckets.setdefault(key, {"tp": 0, "fp": 0, "partial": 0, "fn": 0, "cases": 0})
        b["cases"] += 1
        found = case.expected & case.actual
        missing = case.expected - case.actual
        unexpected = case.actual - case.expected - case.gaps
        if not case.expected:
            if unexpected or (not case.healthy and case.actual - case.expected):
                b["fp"] += 1
            else:
                b["tp"] += 1
        elif not missing and not unexpected:
            b["tp"] += 1
        elif found and (missing or unexpected):
            b["partial"] += 1
        elif not found and unexpected:
            b["fp"] += 1
        else:
            b["fn"] += 1
    return buckets


def _ratio(num: int, den: int) -> float:
    return round(num / den, 4) if den else 1.0


def metrics(row: dict) -> tuple[float, float]:
    return _ratio(row["tp"], row["tp"] + row["fp"]), _ratio(row["tp"], row["tp"] + row["fn"])


def render_table(cases: list[Case]) -> list[str]:
    buckets = summarize(cases)
    lines = [
        "PER FINDING (expected vs reported failure types; UNRESOLVED+missing_data counted as gap)",
        f"{'failure type':<30} {'cases':>5} {'tp':>3} {'fp':>3} {'gap':>4} {'fn':>3} "
        f"{'precision':>9} {'recall':>6}",
        "-" * 73,
    ]
    per_case = summarize_cases(cases)
    for failure_type in sorted(buckets, key=_type_order):
        row = buckets[failure_type]
        p, r = metrics(row)
        lines.append(
            f"{failure_type:<30} {per_case.get(failure_type, {}).get('cases', 0):>5} "
            f"{row['tp']:>3} {row['fp']:>3} {row['gaps']:>4} {row['fn']:>3} "
            f"{p:>9.2f} {r:>6.2f}"
        )
    total_tp = sum(b["tp"] for b in buckets.values())
    total_fp = sum(b["fp"] for b in buckets.values())
    total_fn = sum(b["fn"] for b in buckets.values())
    total_gap = sum(b["gaps"] for b in buckets.values())
    lines.append("-" * 73)
    lines.append(
        f"{'overall':<30} {len(cases):>5} {total_tp:>3} {total_fp:>3} {total_gap:>4} "
        f"{total_fn:>3} {_ratio(total_tp, total_tp + total_fp):>9.2f} "
        f"{_ratio(total_tp, total_tp + total_fn):>6.2f}"
    )
    lines.append("")
    lines.append("PER CASE (tp = all expected found; partial = some; fp = nothing expected but found)")
    lines.append(f"{'group':<30} {'cases':>5} {'tp':>4} {'partial':>7} {'fp':>3} {'fn':>3}")
    lines.append("-" * 56)
    for group in sorted(per_case, key=_type_order):
        row = per_case[group]
        lines.append(
            f"{group:<30} {row['cases']:>5} {row['tp']:>4} {row['partial']:>7} "
            f"{row['fp']:>3} {row['fn']:>3}"
        )
    healthy = [c for c in cases if c.healthy]
    fp_healthy = sum(len(c.actual - c.expected - c.gaps) for c in healthy)
    lines.append("-" * 56)
    lines.append(
        f"FALSE POSITIVES ON HEALTHY RUNS: {fp_healthy} ({len(healthy)} healthy runs)"
    )
    confirmed_on_imports = sum(c.confirmed for c in cases if c.group == "importers")
    lines.append(f"confirmed findings on imported (parsed_only) traces: {confirmed_on_imports}")
    return lines


def render_real(real: list[RealTrace]) -> list[str]:
    lines = ["REAL TRACES (fixtures/real)"]
    if not real:
        lines.append("  none (place a trace.json under fixtures/canonical/real/<name>/)")
        return lines
    for entry in real:
        mode = "scored" if entry.scored else "manual review — not counted"
        lines.append(f"  {entry.name} [{mode}]")
        for failure_type, status, missing in entry.findings:
            missing_text = f" missing_data={missing}" if missing else ""
            lines.append(f"    {failure_type:<24} {status}{missing_text}")
        if not entry.findings:
            lines.append("    (no findings)")
    return lines


# ------------------------------------------------------------------ baseline


def baseline_payload(cases: list[Case]) -> dict:
    buckets = summarize(cases)
    per_case = summarize_cases(cases)
    recall = {}
    precision = {}
    case_precision = {}
    for key, row in sorted(buckets.items()):
        if row["healthy"]:
            continue
        recall[key] = metrics(row)[1]
        precision[key] = metrics(row)[0]
        pcase = per_case.get(key, {})
        case_precision[key] = _ratio(pcase.get("tp", 0), pcase.get("tp", 0) + pcase.get("fp", 0))
    return {
        "recall": recall,
        "precision": precision,
        "case_precision": case_precision,
        "healthy_findings": sum(
            len(c.actual - c.expected - c.gaps) for c in cases if c.healthy
        ),
    }


def check_baseline(cases: list[Case], update: bool, quiet: bool = False) -> list[str]:
    payload = baseline_payload(cases)
    problems: list[str] = []
    if payload["healthy_findings"]:
        problems.append(f"{payload['healthy_findings']} finding(s) on healthy runs")
    if update:
        BASELINE_PATH.write_text(
            json.dumps(payload, sort_keys=True, indent=2) + "\n", encoding="utf-8"
        )
        return problems
    if not BASELINE_PATH.exists():
        problems.append(f"missing baseline {BASELINE_PATH}; run with --update")
        return problems
    base = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    if not quiet:
        print()
        print(f"{'row':<34} {'recall':>6} {'now':>6} {'prec':>6} {'now':>6} {'c.prec':>6} {'now':>6}")
        print("-" * 74)
    for key, value in payload["recall"].items():
        prev = base.get("recall", {}).get(key)
        prev_p = base.get("precision", {}).get(key)
        prev_cp = base.get("case_precision", {}).get(key)
        if not quiet:
            print(
                f"{key:<34} {prev if prev is not None else '-':>6} {value:>6} "
                f"{prev_p if prev_p is not None else '-':>6} {payload['precision'][key]:>6} "
                f"{prev_cp if prev_cp is not None else '-':>6} {payload['case_precision'][key]:>6}"
            )
        if prev is not None and value + 1e-9 < prev:
            problems.append(f"recall for {key} dropped {prev} -> {value}")
        if prev_p is not None and payload["precision"][key] + 1e-9 < prev_p:
            problems.append(
                f"precision for {key} dropped {prev_p} -> {payload['precision'][key]}"
            )
        if prev_cp is not None and payload["case_precision"][key] + 1e-9 < prev_cp:
            problems.append(
                f"case precision for {key} dropped {prev_cp} -> {payload['case_precision'][key]}"
            )
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate canonical fixtures.")
    parser.add_argument("--update", action="store_true", help="rewrite scripts/baseline.json")
    parser.add_argument("--quiet", "-q", action="store_true", help="only the baseline check")
    parser.add_argument("--json", action="store_true", help="print the metrics and baseline check as JSON")
    args = parser.parse_args(argv)
    cases, real = collect_cases()
    if args.json:
        buckets = summarize(cases)
        payload = baseline_payload(cases)
        out = {
            "rows": {
                key: {
                    "precision": payload["precision"].get(key),
                    "recall": payload["recall"].get(key),
                    "per_case_precision": payload["case_precision"].get(key),
                    "tp": buckets.get(key, {}).get("tp", 0),
                    "fp": buckets.get(key, {}).get("fp", 0),
                    "gap": buckets.get(key, {}).get("gaps", 0),
                    "fn": buckets.get(key, {}).get("fn", 0),
                }
                for key in sorted(buckets)
            },
            "healthy_findings": payload["healthy_findings"],
            "real": [
                {
                    "name": entry.name,
                    "scored": entry.scored,
                    "findings": [
                        {"failure_type": ft, "status": st, "missing_data": md}
                        for ft, st, md in entry.findings
                    ],
                }
                for entry in real
            ],
            "problems": [],
        }
    if not args.quiet and not args.json:
        print("\n".join(render_table(cases)))
        print()
        print("\n".join(render_real(real)))
    problems = check_baseline(cases, args.update, quiet=args.json)
    if args.json:
        out["problems"] = problems
        print(json.dumps(out, indent=2, sort_keys=True))
        return 1 if problems else 0
    if problems:
        print("\nFAILED:", file=sys.stderr)
        for problem in problems:
            print(f"  - {problem}", file=sys.stderr)
        return 1
    if not args.json:
        print("\nOK: no false positives on healthy runs; recall and precision meet the baseline")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
