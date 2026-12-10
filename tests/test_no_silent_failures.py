"""Analysis code must surface errors, not swallow them.

These guard the two silent-failure points the audit flagged: a serialization
error inside the downstream-consumption check, and a detector crash inside the
case harness' post-run check.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from uuid import uuid4

from agent_forensics.analysis.findings import Evidence, Finding, FindingStatus
from agent_forensics.cases import harness
from agent_forensics.events import LLMCall, ToolCall, WorkflowTrace
from agent_forensics.report.builders import is_consumed_downstream

T0 = datetime(2024, 1, 1, tzinfo=timezone.utc)


class _Unserializable:
    def __str__(self) -> str:  # json.dumps(default=str) calls this
        raise RuntimeError("boom in __str__")


def test_consumption_check_logs_instead_of_silent_pass(caplog):
    trace = WorkflowTrace(
        run_id=uuid4(),
        start_time=T0,
        llm_calls=[
            LLMCall(model_name="m", provider="p", run_id=uuid4(),
                    start_time=T0, end_time=T0)
        ],
        tool_calls=[
            ToolCall(tool_name="t", run_id=uuid4(),
                     start_time=T0 + timedelta(seconds=1),
                     end_time=T0 + timedelta(seconds=1),
                     input={"x": _Unserializable()})
        ],
    )
    finding = Finding(
        rule_id="x.rule",
        title="t",
        status=FindingStatus.CONFIRMED,
        step_ids=[str(trace.llm_calls[0].run_id)],
        evidence=[Evidence(step_id="", field_path="", excerpt="needle-" * 5)],
        how_to_verify="v",
    )
    with caplog.at_level(logging.WARNING, logger="agent_forensics.report.builders"):
        consumed = is_consumed_downstream(finding, trace, min_len=5)

    assert consumed is False
    assert any("could not serialize a tool input" in r.message for r in caplog.records)


def test_harness_surfaces_detector_crash(tmp_path, monkeypatch):
    trace = WorkflowTrace(run_id=uuid4(), start_time=T0)

    monkeypatch.setattr(
        harness, "_load_case", lambda case_dir: {"case_id": "t", "frozen_inputs": {}}
    )

    def boom(*a, **k):
        raise RuntimeError("detector exploded")

    monkeypatch.setattr(harness, "detect_llm_response_anomalies", boom)

    def adapter(**kwargs):
        return trace

    result = harness.run_full_run_case(tmp_path, adapter)

    assert result.passed is False
    assert any("detector error" in f for f in result.failures)
