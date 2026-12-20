"""Repo-wide pytest configuration.

Demo scripts write generated regression cases under ``examples/_demo`` (and
older runs under ``examples/_complex_demo``). Those directories contain
generated ``test_*.py`` files that pytest would otherwise collect on the next
run, so they are excluded here and in ``.gitignore``.
"""

import importlib.util
import pytest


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

# Individual tests that need langchain_core / langgraph at run time.
# Matched by node-id prefix, so parametrized variants are included.
_NEEDS_LANGCHAIN = (
    "tests/test_behavioral_detector.py::test_healthy_reference_run_is_clean",
    "tests/test_otel_replay.py::test_no_error_status_for_a_silent_tool_failure",
    "tests/test_reasoning_channel_tool_call.py::test_fake_model_reasoning_spec_shape",
    "tests/test_reasoning_channel_tool_call.py::test_fake_model_reasoning_spec_builds_call_string_from_arguments",
    "tests/test_report_engine.py::test_r20_surfaces_as_llm_response_anomaly_in_report",
    "tests/test_storage.py::test_save_trace_with_langchain_message_objects",
)


def pytest_collection_modifyitems(config, items):
    if _has("langchain_core"):
        return
    skip = pytest.mark.skip(
        reason="needs the langgraph extra (not installed on this Python)"
    )
    for item in items:
        if item.nodeid.startswith(_NEEDS_LANGCHAIN):
            item.add_marker(skip)