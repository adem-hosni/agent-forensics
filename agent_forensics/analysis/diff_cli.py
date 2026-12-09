"""python -m agent_forensics.analysis.diff_cli <run_a.json> <run_b.json>

Prints a component-by-component table (run_a is the "failing" reference,
run_b is the single baseline).
"""

from __future__ import annotations

import json
import sys

from ..events import WorkflowTrace
from .config_diff import diff_config_fingerprints
from .config_diff_config import ConfigDiffConfig


def _load(path: str) -> WorkflowTrace:
    with open(path, "r", encoding="utf-8") as fh:
        return WorkflowTrace.model_validate(json.load(fh))


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 2:
        print("usage: diff <run_a.json> <run_b.json>", file=sys.stderr)
        return 2
    a = _load(argv[0])
    b = _load(argv[1])
    bundle = diff_config_fingerprints(a, [b], store=None, config=ConfigDiffConfig())

    print(f"{'component':40s}  {'status':12s}  detail")
    print("-" * 100)
    for f in bundle.findings:
        comp = f.rule_id.replace("config_diff.", "")
        print(f"{comp:40s}  {f.status.value:12s}  {f.detail[:60]}")
    for f in bundle.ruled_out:
        print(f"{'(ruled out)':40s}  {'RULED_OUT':12s}  {f.detail[:60]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
