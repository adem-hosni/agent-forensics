"""``python -m whyfailed`` — same CLI as the ``whyfailed`` console script."""

from __future__ import annotations

import sys

from .cli_main import main

if __name__ == "__main__":
    sys.exit(main())
