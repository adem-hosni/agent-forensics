"""Repo-wide pytest configuration.

Demo scripts write generated regression cases under ``examples/_demo`` (and
older runs under ``examples/_complex_demo``). Those directories contain
generated ``test_*.py`` files that pytest would otherwise collect on the next
run, so they are excluded here and in ``.gitignore``.
"""

import importlib.util


def _has(module: str) -> bool:
    return importlib.util.find_spec(module) is not None


# Test modules that need the optional langgraph/langchain stack.
# Skipped at collection time when it is not installed (e.g. Python 3.10 in CI).
collect_ignore = []
if not _has("langchain_core"):
    collect_ignore += [
        "test_audit_fixes.py",
        "test_faultfab.py",
        "test_fixture_agents.py",
        "test_recorder_completeness.py",
        "test_state_attribution.py",
    ]
