"""Legacy stored-run CLI: ``python -m whyfailed.cli <command> ...``.

The ``whyfailed`` console script and ``python -m whyfailed`` are the canonical
CLI (:mod:`whyfailed.cli_main`). This module is the older stored-run pipeline;
run it as ``python -m whyfailed.cli`` (needs the ``[store]`` extra).

Commands:
  ingest       Store one or more trace JSON files in a SQLAlchemy database.
  list         List recorded runs.
  show         Show a single run.
  delete       Delete a run.
  analyze      Run one or more detectors against a stored or file-based run.
  report       Build a ranked root-cause report.
  prompt-diff  Compare assembled prompts between two runs.
  profiles     Learn / show / export / import tool profiles.
  diff         Component-by-component table between two stored runs.
"""

from __future__ import annotations

import argparse
import json
import sys

from .events import WorkflowTrace
from .storage import SqlAlchemyStore, compute_graph_id


# ------------------------------------------------------------------ helpers


def _load_json_trace(path: str) -> WorkflowTrace:
    with open(path, "r", encoding="utf-8") as fh:
        return WorkflowTrace.model_validate(json.load(fh))


def _store(url: str) -> SqlAlchemyStore:
    return SqlAlchemyStore(url)


# ------------------------------------------------------------------ commands


def _cmd_ingest(args) -> int:
    store = _store(args.store)
    saved = 0
    for path in args.trace:
        trace = _load_json_trace(path)
        store.save_trace(trace, replace=args.replace)
        saved += 1
    print(f"ingested {saved} run(s) into {args.store}")
    return 0


def _cmd_list(args) -> int:
    store = _store(args.store)
    runs = store.list_runs(
        graph_id=args.graph_id,
        only_successful=args.only_successful,
        limit=args.limit,
    )
    if not runs:
        print("(no runs)")
        return 0

    header = (
        f"{'run_id':38s} {'started':26s} {'status':10s} "
        f"{'graph':12s} {'nodes':>5s} {'tools':>5s} {'llms':>5s}"
    )
    print(header)
    for r in runs:
        status = (
            "success"
            if r.completed and not r.failed and not r.had_error
            else "failure"
        )
        gid = compute_graph_id(r.graph_topology) or "-"
        started = r.start_time.isoformat()
        print(
            f"{str(r.run_id):38s} {started:26s} {status:10s} "
            f"{gid:12s} {len(r.nodes):>5d} {len(r.tool_calls):>5d} "
            f"{len(r.llm_calls):>5d}"
        )
    return 0


def _cmd_show(args) -> int:
    store = _store(args.store)
    trace = store.load(args.run_id)

    if getattr(args, "find", None):
        from .trace_search import find_step, render_text

        print(render_text(find_step(trace, args.find)))
        return 0

    if args.json:
        print(json.dumps(trace.model_dump(mode="json"), indent=2, default=str))
        return 0

    print(f"run_id      : {trace.run_id}")
    print(f"graph_id    : {compute_graph_id(trace.graph_topology) or '-'}")
    print(f"started_at  : {trace.start_time.isoformat()}")
    print(
        f"finished_at : "
        f"{trace.end_time.isoformat() if trace.end_time else '-'}"
    )
    print(
        f"completed   : {trace.completed}  "
        f"failed: {trace.failed}  had_error: {trace.had_error}"
    )
    print(f"nodes       : {len(trace.nodes)}")
    print(f"tool_calls  : {len(trace.tool_calls)}")
    print(f"llm_calls   : {len(trace.llm_calls)}")
    print(f"errors      : {len(trace.errors)}")
    return 0


def _cmd_delete(args) -> int:
    if not args.yes:
        print("refusing to delete without --yes", file=sys.stderr)
        return 2
    store = _store(args.store)
    ok = store.delete(args.run_id)
    print(f"{'deleted' if ok else 'not found'}: {args.run_id}")
    return 0


def _cmd_analyze(args) -> int:
    from .analysis import (
        AnomalyConfig,
        ConfigDiffConfig,
        ContextChecksConfig,
        DETECTORS,
        PromptDiffConfig,
        ToolDriftConfig,
    )
    from .analysis.tool_profiles import load_profiles

    store = _store(args.store) if args.store else None
    if args.store and args.run:
        trace = store.load(args.run)
    elif args.trace:
        trace = _load_json_trace(args.trace)
    else:
        print("analyze requires --store+--run or --trace", file=sys.stderr)
        return 2

    baselines: list[WorkflowTrace] = []
    if args.baseline and store:
        for rid in args.baseline.split(","):
            rid = rid.strip()
            if rid:
                baselines.append(store.load(rid))
    elif args.auto_baselines and store:
        baselines = store.list_successful_baselines(
            trace.run_id, k=args.auto_baselines
        )

    all_findings = []
    all_ruled_out = []
    for name in [s.strip() for s in args.detectors.split(",") if s.strip()]:
        if name not in DETECTORS:
            print(f"unknown detector: {name}", file=sys.stderr)
            return 2

        if name == "config_diff":
            bundle = DETECTORS[name](
                trace, baselines, store=store, config=ConfigDiffConfig(),
            )
        elif name == "tool_drift":
            profiles = load_profiles(args.profiles) if args.profiles else {}
            bundle = DETECTORS[name](
                trace,
                profiles,
                store=store,
                config=ToolDriftConfig(),
                baseline_runs=baselines or None,
            )
        elif name == "prompt_diff":
            baseline = baselines[0] if baselines else None
            bundle = DETECTORS[name](
                trace,
                baseline,
                store=store,
                config=PromptDiffConfig(),
                node=args.node,
            )
        elif name == "context_checks":
            bundle = DETECTORS[name](
                trace,
                store=store,
                config=ContextChecksConfig(),
                step=args.step,
            )
        elif name == "missing_steps":
            from .analysis.missing_steps_config import (
                MissingStepsConfig,
                load_required_steps,
            )
            from .storage.ids import compute_graph_id

            required = []
            if getattr(args, "required_steps", None):
                mapping = load_required_steps(args.required_steps)
                gid = compute_graph_id(trace.graph_topology)
                required = mapping.get(gid, []) if gid else []
            bundle = DETECTORS[name](
                trace,
                baselines or None,
                required=required,
                store=store,
                config=MissingStepsConfig(),
            )
        else:
            bundle = DETECTORS[name](
                trace, store=store, config=AnomalyConfig()
            )

        all_findings.extend(bundle.findings)
        all_ruled_out.extend(bundle.ruled_out)

    out = {
        "findings": [f.model_dump(mode="json") for f in all_findings],
        "ruled_out": [f.model_dump(mode="json") for f in all_ruled_out],
    }
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=2)
    else:
        json.dump(out, sys.stdout, indent=2)
        sys.stdout.write("\n")

    if args.strict and any(
        f.status.value in ("CONFIRMED", "SUSPECTED", "UNRESOLVED")
        for f in all_findings
    ):
        return 1
    return 0


def _cmd_report(args) -> int:
    from .report.cli import run_report_command
    return run_report_command(args)


def _cmd_prompt_diff(args) -> int:
    from .analysis.prompt_diff_cli import main as pd_main
    argv = [args.run_a, args.run_b]
    if args.node:
        argv += ["--node", args.node]
    if args.out:
        argv += ["--out", args.out]
    return pd_main(argv)


def _cmd_profiles(args) -> int:
    from .analysis.tool_drift_cli import main as profiles_main
    return profiles_main(args.profiles_argv)


def _cmd_diff(args) -> int:
    from .analysis.diff_cli import main as diff_main
    return diff_main([args.run_a, args.run_b])


def _cmd_case(args) -> int:
    from .cases.cli import main as case_main

    return case_main(args.case_argv)


# ------------------------------------------------------------------ entry


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="whyfailed")
    sub = parser.add_subparsers(dest="command", required=True)

    # ---- ingest ----
    p_ingest = sub.add_parser("ingest", help="Store trace JSON files.")
    p_ingest.add_argument("trace", nargs="+")
    p_ingest.add_argument("--store", required=True)
    p_ingest.add_argument("--replace", action="store_true")
    p_ingest.set_defaults(func=_cmd_ingest)

    # ---- list ----
    p_list = sub.add_parser("list", help="List recorded runs.")
    p_list.add_argument("--store", required=True)
    p_list.add_argument("--graph-id")
    p_list.add_argument("--only-successful", action="store_true")
    p_list.add_argument("--limit", type=int)
    p_list.set_defaults(func=_cmd_list)

    # ---- show ----
    p_show = sub.add_parser("show", help="Show a single run.")
    p_show.add_argument("run_id")
    p_show.add_argument("--store", required=True)
    p_show.add_argument("--json", action="store_true")
    p_show.add_argument("--find", help="Search the run for a named node/tool step.")
    p_show.set_defaults(func=_cmd_show)

    # ---- delete ----
    p_del = sub.add_parser("delete", help="Delete a run.")
    p_del.add_argument("run_id")
    p_del.add_argument("--store", required=True)
    p_del.add_argument("--yes", action="store_true")
    p_del.set_defaults(func=_cmd_delete)

    # ---- analyze ----
    p_an = sub.add_parser("analyze", help="Run one or more detectors.")
    p_an.add_argument("--store")
    p_an.add_argument("--run")
    p_an.add_argument("--trace")
    p_an.add_argument("--detectors", default="llm_response")
    p_an.add_argument("--baseline", default="")
    p_an.add_argument("--auto-baselines", type=int)
    p_an.add_argument("--profiles")
    p_an.add_argument("--out")
    p_an.add_argument("--strict", action="store_true")
    p_an.add_argument(
        "--step", default=None,
        help="LLM call run_id to treat as the decision step "
             "(context_checks).",
    )
    p_an.add_argument(
        "--node", default=None,
        help="Restrict prompt_diff alignment to this node name.",
    )
    p_an.add_argument(
        "--required-steps", default=None,
        help="JSON file {graph_id: [tool/node, ...]} for the missing_steps "
        "detector.",
    )
    p_an.set_defaults(func=_cmd_analyze)

    # ---- report ----
    p_rep = sub.add_parser(
        "report", help="Build a ranked root-cause report."
    )
    p_rep.add_argument("run_id")
    p_rep.add_argument("--store", required=True)
    p_rep.add_argument("--format", choices=["md", "json"], default="md")
    p_rep.add_argument("--step", default=None)
    p_rep.add_argument("--baseline", default="")
    p_rep.add_argument("--note", default=None)
    p_rep.add_argument("--out", default=None)
    p_rep.add_argument(
        "--required-steps", default=None,
        help="JSON file {graph_id: [tool/node, ...]} for the missing_steps "
        "detector.",
    )
    p_rep.add_argument(
        "--fail-on",
        choices=["confirmed", "suspected", "none"],
        default="none",
    )
    p_rep.set_defaults(func=_cmd_report)

    # ---- prompt-diff ----
    p_pd = sub.add_parser(
        "prompt-diff",
        help="Compare assembled prompts between two runs.",
    )
    p_pd.add_argument("run_a")
    p_pd.add_argument("run_b")
    p_pd.add_argument("--node", default=None)
    p_pd.add_argument("--out", default=None)
    p_pd.set_defaults(func=_cmd_prompt_diff)

    # ---- profiles ----
    p_prof = sub.add_parser(
        "profiles",
        help="Learn / show / export / import tool profiles.",
    )
    p_prof.add_argument("profiles_argv", nargs=argparse.REMAINDER)
    p_prof.set_defaults(func=_cmd_profiles)

    # ---- diff ----
    p_diff = sub.add_parser(
        "diff",
        help="Component-by-component table between two runs.",
    )
    p_diff.add_argument("run_a")
    p_diff.add_argument("run_b")
    p_diff.set_defaults(func=_cmd_diff)
    
    p_case = sub.add_parser("case", help="Regression-case export / validate / list.")
    p_case.add_argument("case_argv", nargs=argparse.REMAINDER)
    p_case.set_defaults(func=_cmd_case)

    args = parser.parse_args(argv)
    return args.func(args)
