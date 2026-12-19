"""Markdown + JSON report renderers."""

from __future__ import annotations

import json


def _pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def _ci(lo: float, hi: float) -> str:
    return f"[{_pct(lo)}, {_pct(hi)}]"


def render_markdown(metrics: dict, *, run_id: str, dev_or_holdout: str = "dev") -> str:
    out: list[str] = []
    out.append(f"# Fault-Injection Results — {run_id} ({dev_or_holdout})")
    out.append("")
    out.append(
        "**Synthetic faults do not measure real-world prevalence.** Detection "
        "rates here reflect injected, idealized deviations against a reference "
        "agent. Use them to find detector gaps, not to claim field accuracy."
    )
    out.append("")

    c = metrics["counts"]
    out.append("## Run summary")
    out.append("")
    out.append(f"- Faulty runs: **{c['faulty']}**")
    out.append(f"- Clean runs: **{c['clean']}**")
    out.append(f"- Benign controls: **{c['benign']}**")
    out.append(f"- Harness errors: **{c['errored']}**")
    out.append("")

    # Per family, weakest first
    out.append("## Detection by family (weakest first)")
    out.append("")
    out.append("| Family | n | Detected | Rate | 95% CI |")
    out.append("|---|---|---|---|---|")
    for fam in sorted(metrics["per_family"], key=lambda f: f["detected_rate"]):
        out.append(
            f"| `{fam['family']}` | {fam['n']} | {fam['detected']} | "
            f"{_pct(fam['detected_rate'])} | {_ci(fam['wilson_lo'], fam['wilson_hi'])} |"
        )
    out.append("")

    out.append("## Detection by fault (weakest first)")
    out.append("")
    out.append("| Fault | n | Detected | Rate | Top-1 | Top-3 | 95% CI |")
    out.append("|---|---|---|---|---|---|---|")
    for f in sorted(metrics["per_fault"], key=lambda x: x["detected_rate"]):
        out.append(
            f"| `{f['fault_id']}` | {f['n']} | {f['detected']} | "
            f"{_pct(f['detected_rate'])} | {_pct(f['top1_rate'])} | "
            f"{_pct(f['top3_rate'])} | {_ci(f['wilson_lo'], f['wilson_hi'])} |"
        )
    out.append("")

    out.append("## False positives")
    out.append("")
    fp = metrics["false_positives"]
    out.append("| Set | n | FP | Rate | Per 20 runs | 95% CI |")
    out.append("|---|---|---|---|---|---|")
    for name in ("clean", "benign"):
        row = fp[name]
        out.append(
            f"| {name} | {row['n']} | {row['fp']} | {_pct(row['rate'])} | "
            f"{row['per_20_runs']:.2f} | {_ci(row['wilson_lo'], row['wilson_hi'])} |"
        )
    out.append("")

    out.append("## Confusion matrix (expected → top-1)")
    out.append("")
    out.append("| Expected | Top-1 | Count |")
    out.append("|---|---|---|")
    for row in metrics["confusion"]:
        out.append(f"| `{row['expected']}` | `{row['got']}` | {row['count']} |")
    out.append("")

    e = metrics["elimination"]
    out.append("## Elimination hypothesis")
    out.append("")
    out.append(
        f"- Emitted on faulty runs: {_pct(e['faulty_share'])} " f"(should be near 0)"
    )
    out.append(
        f"- Emitted on clean runs: {_pct(e['clean_share'])} " f"(should be high)"
    )
    out.append(
        f"- Emitted on no-input-fault runs: {_pct(e['nofault_share'])} "
        f"(should be high)"
    )
    out.append("")

    u = metrics["unresolved"]
    out.append("## UNRESOLVED")
    out.append("")
    out.append(
        f"- Total: {u['total']} across {u['runs']} runs "
        f"({u['per_run']:.2f} per run)"
    )
    out.append("")

    if metrics["harness_errors"]:
        out.append("## Harness errors")
        out.append("")
        for err in metrics["harness_errors"][:20]:
            out.append(f"- `{err['scenario_id']}`: {err['error']}")
        if len(metrics["harness_errors"]) > 20:
            out.append(f"- ... and {len(metrics['harness_errors']) - 20} more")
        out.append("")

    return "\n".join(out)


def render_json(metrics: dict) -> str:
    return json.dumps(metrics, indent=2, sort_keys=True)
