"""python -m agent_forensics.analysis.prompt_diff_cli <failing.json> <baseline.json>
[--node <name>] [--out <path>]
"""

from __future__ import annotations

import argparse
import json
import sys

from ..events import WorkflowTrace
from .context_config import PromptDiffConfig
from .prompt_diff import diff_assembled_prompts


def _load(path: str) -> WorkflowTrace:
    with open(path, "r", encoding="utf-8") as fh:
        return WorkflowTrace.model_validate(json.load(fh))


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    p = argparse.ArgumentParser(prog="agent_forensics.analysis.prompt_diff_cli")
    p.add_argument("failing")
    p.add_argument("baseline")
    p.add_argument("--node")
    p.add_argument("--out")
    args = p.parse_args(argv)

    failing = _load(args.failing)
    baseline = _load(args.baseline)
    bundle = diff_assembled_prompts(
        failing,
        baseline,
        store=None,
        config=PromptDiffConfig(),
        node=args.node,
    )
    out = {
        "findings": [f.model_dump(mode="json") for f in bundle.findings],
        "ruled_out": [f.model_dump(mode="json") for f in bundle.ruled_out],
    }
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=2)
    else:
        json.dump(out, sys.stdout, indent=2)
        sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
