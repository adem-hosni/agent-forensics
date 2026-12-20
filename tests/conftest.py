"""Repo-wide pytest configuration.

Demo scripts write generated regression cases under ``examples/_demo`` (and
older runs under ``examples/_complex_demo``). Those directories contain
generated ``test_*.py`` files that pytest would otherwise collect on the next
run, so they are excluded here and in ``.gitignore``.
"""

collect_ignore_glob = [
    "examples/_demo/*",
    "examples/_complex_demo/*",
]
