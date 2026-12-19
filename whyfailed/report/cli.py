"""CLI handler for `report`."""

from __future__ import annotations

import sys

from ..analysis.findings import FindingStatus
from ..storage import SqlAlchemyStore
from .config import ReportConfig
from .engine import build_report
from .render import render_json, render_markdown


def run_report_command(args) -> int:
    store = SqlAlchemyStore(args.store)
    baselines = None
    if args.baseline:
        baselines = [s.strip() for s in args.baseline.split(",") if s.strip()]

    try:
        cfg = ReportConfig()
        required_steps_file = getattr(args, "required_steps", None)
        if required_steps_file:
            from ..analysis.missing_steps_config import load_required_steps

            cfg.required_steps = load_required_steps(required_steps_file)
        report = build_report(
            run_id=args.run_id,
            store=store,
            config=cfg,
            anchor=args.step,
            baseline=baselines,
            note=args.note,
        )
    except Exception as exc:
        print(f"report error: {exc}", file=sys.stderr)
        return 2

    out = render_markdown(report) if args.format == "md" else render_json(report)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(out)
    else:
        sys.stdout.write(out)
        if not out.endswith("\n"):
            sys.stdout.write("\n")

    if args.fail_on == "none":
        return 0
    has_confirmed = any(
        f.status == FindingStatus.CONFIRMED for f in report.confirmed_findings
    )
    has_suspected = any(h.status == FindingStatus.SUSPECTED for h in report.hypotheses)
    if args.fail_on == "confirmed":
        return 1 if has_confirmed else 0
    if args.fail_on == "suspected":
        return 1 if (has_confirmed or has_suspected) else 0
    return 0
