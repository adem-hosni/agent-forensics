"""The legacy stored-run CLI (``python -m whyfailed``).

Needs the ``[store]`` extra (sqlalchemy) and, for capture traces, the
``[langgraph]`` extra. A missing optional dependency is reported as a clear
message instead of a traceback.
"""

from __future__ import annotations

import sys

try:
    from .cli import main as _main
except ImportError as exc:  # pragma: no cover - exercised in a core-only venv
    _missing = getattr(exc, "name", None) or str(exc)

    def main(argv=None) -> int:  # type: ignore[misc]
        print(
            "python -m whyfailed runs the legacy stored-run pipeline, which needs "
            "the optional dependencies that are not installed "
            f"({_missing}).\n"
            "Install them with:  pip install 'whyfailed[langgraph,store]'\n"
            "For the canonical CLI without those extras use:  whyfailed --help",
            file=sys.stderr,
        )
        return 2

else:

    def main(argv=None) -> int:  # type: ignore[misc]
        return _main(argv)


if __name__ == "__main__":
    sys.exit(main())
