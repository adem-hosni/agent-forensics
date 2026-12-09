"""case export / validate / list."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ..report.model import Report
from ..storage import SqlAlchemyStore
from .config import CaseExportConfig
from .exporter import export_case
from .validation import validate_case


def _cmd_export(args) -> int:
    store = SqlAlchemyStore(args.store)
    report = Report.model_validate_json(Path(args.report).read_text())

    expects = {
        "contains": args.expect_contains,
        "not_contains": args.expect_not_contains,
        "regex": args.expect_regex,
        "json_path": args.expect_json_path,
        "tool": args.expect_tool,
        "no_tool_call": args.expect_no_tool_call,
    }
    cfg = CaseExportConfig(
        samples=args.samples,
        pass_rate_threshold=args.pass_rate_threshold,
        scrub_enabled=not args.no_scrub,
        scrub_mapping_path=args.scrub_mapping,
    )
    try:
        case_dir = export_case(
            run_id=args.run_id,
            store=store,
            report=report,
            config=cfg,
            mode=args.mode,
            step=args.step,
            expects=expects,
            out_dir=args.out,
            no_scrub_confirm=args.confirm_no_scrub,
        )
    except Exception as exc:
        print(f"export failed: {exc}", file=sys.stderr)
        return 2
    print(f"wrote case: {case_dir}")
    return 0


def _cmd_validate(args) -> int:
    ok, errors = validate_case(Path(args.dir))
    if ok:
        print(f"valid: {args.dir}")
        return 0
    for err in errors:
        print(f"  - {err}", file=sys.stderr)
    return 1


def _cmd_list(args) -> int:
    root = Path(args.dir)
    if not root.is_dir():
        print(f"not a directory: {root}", file=sys.stderr)
        return 2
    found = 0
    for sub in sorted(root.iterdir()):
        if not sub.is_dir():
            continue
        case_p = sub / "case.json"
        if not case_p.exists():
            continue
        try:
            c = json.loads(case_p.read_text())
        except Exception:
            continue
        print(
            f"{c.get('case_id','?'):16s}  {c.get('mode','?'):10s}  "
            f"run={c.get('source_run_id','?')}  step={c.get('decision_step_id','?')}"
        )
        found += 1
    if not found:
        print("(no cases)")
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    p = argparse.ArgumentParser(prog="agent_forensics case")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_exp = sub.add_parser("export")
    p_exp.add_argument("run_id")
    p_exp.add_argument("--store", required=True)
    p_exp.add_argument("--report", required=True)
    p_exp.add_argument("--mode", choices=["decision", "full-run"], default="decision")
    p_exp.add_argument("--step", default=None)
    p_exp.add_argument("--out", default="cases")
    p_exp.add_argument("--samples", type=int, default=1)
    p_exp.add_argument("--pass-rate-threshold", type=float, default=1.0)
    p_exp.add_argument("--no-scrub", action="store_true")
    p_exp.add_argument("--confirm-no-scrub", action="store_true")
    p_exp.add_argument("--scrub-mapping", default=None)
    p_exp.add_argument("--expect-contains", action="append", default=[])
    p_exp.add_argument("--expect-not-contains", action="append", default=[])
    p_exp.add_argument("--expect-regex", action="append", default=[])
    p_exp.add_argument("--expect-json-path", action="append", default=[])
    p_exp.add_argument("--expect-tool", action="append", default=[])
    p_exp.add_argument("--expect-no-tool-call", action="store_true")
    p_exp.set_defaults(func=_cmd_export)

    p_val = sub.add_parser("validate")
    p_val.add_argument("dir")
    p_val.set_defaults(func=_cmd_validate)

    p_ls = sub.add_parser("list")
    p_ls.add_argument("dir")
    p_ls.set_defaults(func=_cmd_list)

    args = p.parse_args(argv)
    return args.func(args)
