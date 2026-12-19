"""``python -m whyfailed.canonical`` — kept for compatibility; same as ``whyfailed``.

The console script ``whyfailed`` and ``python -m whyfailed`` are the entry
points; this module forwards to the same dispatcher so existing scripts that
call ``python -m whyfailed.canonical analyze ...`` keep working.
"""

from __future__ import annotations

import sys
from typing import Optional

from ..cli_main import (  # re-exported for callers of the old module path
    EXIT_FINDINGS,
    EXIT_OK,
    EXIT_USAGE,
    SUBCOMMAND_HELP,
    main as _main,
)
from ..cli_main import _cmd_analyze_args, _paths_in  # noqa: F401  (used by older tests)
from .findings import Status
from .report import analyze_trace as cli_analysis_report  # noqa: F401  (compat alias)


def run_id_for(trace, path):  # noqa: ANN001 - compat helper
    from ..cli_main import _run_id

    return _run_id(trace, str(path))


def build_parser():  # noqa: ANN201 - compat: expose the analyze parser
    from ..cli_main import _parse_analyze

    return _parse_analyze


def main(argv: Optional[list[str]] = None) -> int:
    return _main(argv)


if __name__ == "__main__":
    sys.exit(main())


__all__ = [
    "EXIT_FINDINGS",
    "EXIT_OK",
    "EXIT_USAGE",
    "Status",
    "build_parser",
    "cli_analysis_report",
    "main",
    "run_id_for",
]
