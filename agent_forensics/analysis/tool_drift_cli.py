"""Tool-drift CLI: profiles learn | show | export | import."""

from __future__ import annotations

import argparse
import json
import sys

from ..events import WorkflowTrace
from .tool_drift_config import ToolDriftConfig
from .tool_profiles import (
    learn_tool_profiles,
    load_profiles,
    save_profiles,
)


def _load_traces(paths: list[str]) -> list[WorkflowTrace]:
    out: list[WorkflowTrace] = []
    for path in paths:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        # A single trace or a list of traces?
        if isinstance(data, list):
            for item in data:
                out.append(WorkflowTrace.model_validate(item))
        elif (
            isinstance(data, dict) and "runs" in data and isinstance(data["runs"], list)
        ):
            for item in data["runs"]:
                out.append(WorkflowTrace.model_validate(item))
        else:
            out.append(WorkflowTrace.model_validate(data))
    return out


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    p = argparse.ArgumentParser(prog="agent_forensics.analysis.tool_drift_cli")
    sub = p.add_subparsers(dest="cmd", required=True)

    pl = sub.add_parser("learn")
    pl.add_argument("baselines", nargs="+", help="Paths to baseline run JSONs.")
    pl.add_argument("--out", required=True, help="Where to write the profile.")
    pl.add_argument("--graph", help="Graph hash to restrict baselines to.")
    pl.add_argument(
        "--min-calls-structural",
        type=int,
        default=None,
        help="Override min_calls_structural.",
    )
    pl.add_argument(
        "--min-calls-statistical",
        type=int,
        default=None,
        help="Override min_calls_statistical.",
    )

    ps = sub.add_parser("show")
    ps.add_argument("profiles")
    ps.add_argument("tool", nargs="?", help="Tool name; omit for a summary.")

    pe = sub.add_parser("export")
    pe.add_argument("profiles")
    pe.add_argument("--out", required=True)

    pi = sub.add_parser("import")
    pi.add_argument("exported")
    pi.add_argument("--out", required=True)

    args = p.parse_args(argv)

    if args.cmd == "learn":
        cfg = ToolDriftConfig()
        if args.min_calls_structural is not None:
            cfg = cfg.model_copy(
                update={"min_calls_structural": args.min_calls_structural}
            )
        if args.min_calls_statistical is not None:
            cfg = cfg.model_copy(
                update={"min_calls_statistical": args.min_calls_statistical}
            )
        runs = _load_traces(args.baselines)
        profiles = learn_tool_profiles(runs, graph=args.graph, config=cfg)
        save_profiles(profiles, args.out)
        print(f"learned {len(profiles)} profile(s) → {args.out}")
        return 0

    if args.cmd == "show":
        profiles = load_profiles(args.profiles)
        if not args.tool:
            for name in sorted(profiles.keys()):
                print(f"{name:30s} calls={profiles[name].total_calls}")
            return 0
        if args.tool not in profiles:
            print(f"unknown tool: {args.tool}", file=sys.stderr)
            return 1
        print(
            json.dumps(
                profiles[args.tool].model_dump(mode="json"), indent=2, sort_keys=True
            )
        )
        return 0

    if args.cmd == "export":
        profiles = load_profiles(args.profiles)
        save_profiles(profiles, args.out)
        print(f"exported {len(profiles)} profile(s) → {args.out}")
        return 0

    if args.cmd == "import":
        profiles = load_profiles(args.exported)
        save_profiles(profiles, args.out)
        print(f"imported {len(profiles)} profile(s) → {args.out}")
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
