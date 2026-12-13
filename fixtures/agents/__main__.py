"""``python -m fixtures.agents`` — run, list and evaluate the fixture agents.

Commands::

    python -m fixtures.agents list            # show agents + ground truth
    python -m fixtures.agents run all         # record every agent, write goldens
    python -m fixtures.agents run A04_...     # record one agent
    python -m fixtures.agents evaluate        # run + compare to manifests, table

``evaluate`` exits non-zero if any agent whose manifest says
``detectable_by_current_rules == true`` does not match its manifest.
"""

from __future__ import annotations

import argparse
import sys
from typing import Optional

from fixtures.agents.registry import AGENT_IDS, resolve
from fixtures.harness import RECORDINGS_DIR, freeze_all, run_agent
from fixtures.manifests import compare, load_manifest


def _cmd_list(_args) -> int:
    for agent_id in AGENT_IDS:
        m = load_manifest(agent_id)
        detectable = m.get("detectable_by_current_rules")
        gt = m.get("ground_truth_root_cause", {})
        print(f"{agent_id}")
        print(f"  title       : {m.get('title')}")
        print(f"  cause       : {gt.get('type')} (step {gt.get('step_index')}, "
              f"node {gt.get('node_name')})")
        print(f"  detectable  : {detectable}")
        expected = [f['rule_id'] for f in m.get('expected_detector_findings', [])]
        print(f"  expected    : {expected or '(none)'}")
        print()
    return 0


def _cmd_run(args) -> int:
    targets = AGENT_IDS if args.agent == "all" else [resolve(args.agent)]
    for agent_id in targets:
        out_dir = RECORDINGS_DIR / agent_id
        result = run_agent(agent_id, live=args.live, out_dir=out_dir)
        status = "completed" if result.trace.completed else "INCOMPLETE"
        print(f"{agent_id}: {status}, {len(result.trace.llm_calls)} LLM calls, "
              f"{len(result.trace.tool_calls)} tool calls -> "
              f"{(out_dir / 'run.json')}")
        print(f"  hard findings: {result.rule_ids() or '(none)'}")
    return 0


def _cmd_evaluate(_args) -> int:
    rows = []
    failed = False
    for agent_id in AGENT_IDS:
        manifest = load_manifest(agent_id)
        result = run_agent(agent_id)
        # Every scripted response must be consumed, or the fixture is lying.
        try:
            result.model.assert_consumed()
            consumed = True
        except AssertionError:
            consumed = False
        cmp = compare(manifest, result)
        ok = cmp.status == "match" and consumed
        if manifest.get("detectable_by_current_rules") and not ok:
            failed = True
        rows.append((cmp, consumed, ok))

    _print_table(rows)
    return 1 if failed else 0


def _print_table(rows) -> None:
    header = (
        f"{'agent':28} {'detectable':10} {'expected':22} {'actual':22} "
        f"{'script':7} {'status'}"
    )
    print(header)
    print("-" * len(header))
    for cmp, consumed, ok in rows:
        det = "yes" if cmp.detectable else "no"
        exp = ",".join(cmp.expected) or "-"
        act = ",".join(cmp.actual) or "-"
        status = cmp.status
        if not ok:
            status = f"FAIL ({cmp.status})"
        print(
            f"{cmp.agent_id:28} {det:10} {exp[:22]:22} {act[:22]:22} "
            f"{'ok' if consumed else 'LEFT':7} {status}"
        )
        if cmp.missing:
            print(f"{'':30}missing : {cmp.missing}")
        if cmp.extra:
            print(f"{'':30}extra   : {cmp.extra}")
        if not cmp.steps_ok:
            print(f"{'':30}step_index mismatch vs manifest")


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m fixtures.agents",
        description="Fixture agents for the forensics detector suite.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="list agents and their ground truth").set_defaults(
        func=_cmd_list
    )

    run_p = sub.add_parser("run", help="record an agent (or all)")
    run_p.add_argument("agent", help="agent id, or 'all'")
    run_p.add_argument(
        "--live", action="store_true",
        help="run against a real model (demo only; not deterministic)",
    )
    run_p.set_defaults(func=_cmd_run)

    sub.add_parser(
        "evaluate", help="record all agents and compare findings to manifests"
    ).set_defaults(func=_cmd_evaluate)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
