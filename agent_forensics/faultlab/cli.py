"""python -m faultlab faults list|run|report ..."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import uuid
from datetime import datetime, timezone

from agent_forensics.storage import SqlAlchemyStore

from .faults import FAULTS, FAMILIES, faults_by_family
from .metrics import compute, gate
from .report import render_json, render_markdown
from .runner import run_plan
from .storage import ResultStore


def _parse_seeds(arg: str | None) -> list[int]:
    if not arg:
        return [1, 2, 3]
    return [int(s) for s in arg.split(",")]


def _cmd_list(args) -> int:
    print(f"{'family':20s} {'id':36s} {'variants':8s} {'benign':7s} status")
    print("-" * 90)
    for f in FAULTS:
        print(
            f"{f.family:20s} {f.id:36s} {len(f.variants):<8d} "
            f"{'yes' if f.benign else 'no':7s} expected={f.expected_status}"
        )
    return 0


def _cmd_run(args) -> int:
    store = SqlAlchemyStore(args.store)
    seeds = _parse_seeds(args.seed)

    if args.fault:
        faults = [f for f in FAULTS if f.id == args.fault]
        if not faults:
            print(f"unknown fault: {args.fault}", file=sys.stderr)
            return 2
    elif args.family:
        faults = faults_by_family(args.family)
        if not faults:
            print(f"unknown family: {args.family}", file=sys.stderr)
            return 2
    else:
        faults = [f for f in FAULTS if not f.benign and f.family != "no_input_fault"]

    print(
        f"running {len(faults)} fault(s) × "
        f"{sum(len(f.variants) for f in faults)} variant(s) × "
        f"{len(seeds)} seed(s)"
    )

    payload = run_plan(
        store=store,
        faults=faults,
        seeds=seeds,
        baseline_runs=args.baseline_runs,
        clean_runs=args.clean_runs,
    )

    metrics = compute(payload["results"])
    results_id = (
        f"{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}-"
        f"{uuid.uuid4().hex[:6]}"
    )
    payload["metrics"] = metrics
    payload["results_id"] = results_id
    payload["dev_or_holdout"] = "holdout" if args.holdout else "dev"

    rs = ResultStore(args.results_dir)
    path = rs.save(results_id, payload)
    print(f"saved results: {path}")

    print(
        render_markdown(
            metrics, run_id=results_id, dev_or_holdout=payload["dev_or_holdout"]
        )
    )

    if args.gate:
        ok, reasons = gate(metrics)
        if not ok:
            print("\nGATE FAILED:", file=sys.stderr)
            for r in reasons:
                print(f"  - {r}", file=sys.stderr)
            return 1
    return 0


def _cmd_report(args) -> int:
    rs = ResultStore(args.results_dir)
    payload = rs.load(args.results_id)
    metrics = payload["metrics"]
    if args.format == "json":
        sys.stdout.write(render_json(metrics) + "\n")
    else:
        sys.stdout.write(
            render_markdown(
                metrics,
                run_id=args.results_id,
                dev_or_holdout=payload.get("dev_or_holdout", "dev"),
            )
            + "\n"
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    # The benchmark report uses non-ASCII glyphs (×, →); the Windows console
    # defaults to cp1252 and would crash on print. Force UTF-8 when possible.
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass
    argv = sys.argv[1:] if argv is None else list(argv)
    p = argparse.ArgumentParser(prog="faultlab")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_list = sub.add_parser("list")
    p_list.set_defaults(func=_cmd_list)

    p_run = sub.add_parser("run")
    p_run.add_argument("--store", default="sqlite:///faultlab.db")
    p_run.add_argument("--family", choices=FAMILIES, default=None)
    p_run.add_argument("--fault", default=None)
    p_run.add_argument(
        "--seed", default=None, help="Comma-separated seeds (default: 1,2,3)"
    )
    p_run.add_argument(
        "--runs-per-fault",
        type=int,
        default=1,
        help="Reserved; each seed × variant is one run.",
    )
    p_run.add_argument("--baseline-runs", type=int, default=30)
    p_run.add_argument("--clean-runs", type=int, default=50)
    p_run.add_argument("--holdout", action="store_true")
    p_run.add_argument("--gate", action="store_true")
    p_run.add_argument("--live", default=None, help="(Not implemented) live adapter.")
    p_run.add_argument("--results-dir", default="faultlab/results")
    p_run.set_defaults(func=_cmd_run)

    p_rep = sub.add_parser("report")
    p_rep.add_argument("results_id")
    p_rep.add_argument("--format", choices=["md", "json"], default="md")
    p_rep.add_argument("--results-dir", default="faultlab/results")
    p_rep.set_defaults(func=_cmd_report)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
