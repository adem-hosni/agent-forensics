"""Detection, ranking, false positives, Wilson intervals."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Iterable


def wilson_ci(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score 95% interval for a binomial proportion."""
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = (z / denom) * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (max(0.0, centre - half), min(1.0, centre + half))


def _matches_expected(r: dict) -> bool:
    if not r["expected_rule"]:
        return False
    if r.get("detected_rule") is None:
        return False
    if r["detected_rule"] != r["expected_rule"]:
        # Allow prefixed/short mismatch (llm_response emission shape)
        short = lambda x: x.split(".", 1)[1] if "." in x else x
        if short(r["detected_rule"]) != short(r["expected_rule"]):
            return False
    # Status must be at least the expected severity. Order:
    # RULED_OUT < UNRESOLVED < SUSPECTED < CONFIRMED (CONFIRMED is strongest,
    # so a CONFIRMED detection satisfies an expected-SUSPECTED check).
    sev = {"RULED_OUT": 0, "UNRESOLVED": 1, "SUSPECTED": 2, "CONFIRMED": 3}
    return sev.get(r["detected_status"], -1) >= sev.get(r["expected_status"], 0)


def compute(results: list[dict], baseline_fpr: int = 20) -> dict:
    faulty = [
        r
        for r in results
        if r["fault_id"]
        and not r["harness_error"]
        and not r["fault_id"].startswith("benign.")
    ]
    clean = [r for r in results if r["fault_id"] is None and not r["harness_error"]]
    benign = [
        r
        for r in results
        if r["fault_id"]
        and r["fault_id"].startswith("benign.")
        and not r["harness_error"]
    ]
    errored = [r for r in results if r["harness_error"]]

    # --- Detection per fault ---
    by_fault: dict[str, list[dict]] = defaultdict(list)
    for r in faulty:
        by_fault[r["fault_id"]].append(r)

    per_fault: list[dict] = []
    for fid, rows in sorted(by_fault.items()):
        n = len(rows)
        detected = sum(1 for r in rows if _matches_expected(r))
        correct_anchor = sum(1 for r in rows if r.get("detected_rule") is not None)
        top1 = sum(
            1
            for r in rows
            if r.get("top1_category") == rows[0].get("expected_category")
        )
        top3 = sum(
            1
            for r in rows
            if rows[0].get("expected_category") in (r.get("top3_categories") or [])
        )
        lo, hi = wilson_ci(detected, n)
        per_fault.append(
            {
                "fault_id": fid,
                "n": n,
                "detected": detected,
                "detected_rate": detected / n if n else 0.0,
                "wilson_lo": lo,
                "wilson_hi": hi,
                "top1": top1,
                "top1_rate": top1 / n if n else 0.0,
                "top3": top3,
                "top3_rate": top3 / n if n else 0.0,
            }
        )

    # --- Per family ---
    by_family: dict[str, list[dict]] = defaultdict(list)
    for r in faulty:
        # Family lookup via prefix
        fam = r["fault_id"].split(".", 1)[0]
        prefix_map = {
            "llm": "llm_response",
            "tool": "tool_output_drift",
            "toolsel": "wrong_tool_selection",
            "behavioral": "behavioral_failure",
            "config": "config_change",
            "context": "context_problem",
            "nofault": "no_input_fault",
            "combination": "combination",
        }
        by_family[prefix_map.get(fam, fam)].append(r)

    per_family: list[dict] = []
    for fam, rows in sorted(by_family.items()):
        n = len(rows)
        det = sum(1 for r in rows if _matches_expected(r))
        lo, hi = wilson_ci(det, n)
        per_family.append(
            {
                "family": fam,
                "n": n,
                "detected": det,
                "detected_rate": det / n if n else 0.0,
                "wilson_lo": lo,
                "wilson_hi": hi,
            }
        )

    # --- False positives ---
    def _fp_count(rows: list[dict]) -> int:
        return sum(
            1
            for r in rows
            if (r["confirmed_count"] or 0) > 0 or (r["suspected_count"] or 0) > 0
        )

    fp_clean = _fp_count(clean)
    fp_benign = _fp_count(benign)
    fp_clean_rate = fp_clean / len(clean) if clean else 0.0
    fp_benign_rate = fp_benign / len(benign) if benign else 0.0
    fp_clean_lo, fp_clean_hi = wilson_ci(fp_clean, len(clean))
    fp_benign_lo, fp_benign_hi = wilson_ci(fp_benign, len(benign))

    # --- Confusion matrix ---
    confusion: Counter[tuple[str, str]] = Counter()
    for r in faulty:
        expected = r.get("expected_category") or "?"
        got = r.get("top1_category") or "none"
        confusion[(expected, got)] += 1

    # --- Elimination share ---
    elim_faulty = sum(1 for r in faulty if r["elimination_emitted"])
    elim_clean = sum(1 for r in clean if r["elimination_emitted"])
    elim_nofault = sum(
        1
        for r in faulty
        if r["fault_id"].startswith("nofault.") and r["elimination_emitted"]
    )
    n_nofault = sum(1 for r in faulty if r["fault_id"].startswith("nofault."))

    # --- UNRESOLVED ---
    total_unresolved = sum(r["unresolved_count"] or 0 for r in results)
    total_runs = len(results)

    return {
        "counts": {
            "faulty": len(faulty),
            "clean": len(clean),
            "benign": len(benign),
            "errored": len(errored),
        },
        "per_fault": per_fault,
        "per_family": per_family,
        "false_positives": {
            "clean": {
                "n": len(clean),
                "fp": fp_clean,
                "rate": fp_clean_rate,
                "wilson_lo": fp_clean_lo,
                "wilson_hi": fp_clean_hi,
                "per_20_runs": fp_clean_rate * baseline_fpr,
            },
            "benign": {
                "n": len(benign),
                "fp": fp_benign,
                "rate": fp_benign_rate,
                "wilson_lo": fp_benign_lo,
                "wilson_hi": fp_benign_hi,
                "per_20_runs": fp_benign_rate * baseline_fpr,
            },
        },
        "confusion": [
            {"expected": e, "got": g, "count": c}
            for (e, g), c in sorted(confusion.items())
        ],
        "elimination": {
            "faulty_emitted": elim_faulty,
            "faulty_share": elim_faulty / len(faulty) if faulty else 0.0,
            "clean_emitted": elim_clean,
            "clean_share": elim_clean / len(clean) if clean else 0.0,
            "nofault_emitted": elim_nofault,
            "nofault_share": elim_nofault / n_nofault if n_nofault else 0.0,
        },
        "unresolved": {
            "total": total_unresolved,
            "runs": total_runs,
            "per_run": total_unresolved / total_runs if total_runs else 0.0,
        },
        "harness_errors": [
            {"scenario_id": r["scenario_id"], "error": r["harness_error"]}
            for r in errored
        ],
    }


def gate(
    metrics: dict, *, min_detection: float = 0.80, max_fp_per_20: float = 1.0
) -> tuple[bool, list[str]]:
    """Return (passed, reasons)."""
    reasons: list[str] = []

    for fam in metrics["per_family"]:
        if fam["detected_rate"] < min_detection:
            reasons.append(
                f"family {fam['family']}: detection {fam['detected_rate']:.0%} "
                f"< {min_detection:.0%} ({fam['detected']}/{fam['n']})"
            )

    clean_fp = metrics["false_positives"]["clean"]["per_20_runs"]
    if clean_fp > max_fp_per_20:
        reasons.append(f"clean false positives {clean_fp:.2f}/20 > {max_fp_per_20}/20")

    if metrics["harness_errors"]:
        reasons.append(f"{len(metrics['harness_errors'])} harness error(s)")

    return (not reasons, reasons)
