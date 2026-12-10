"""run_full_run_case must evaluate the profile-drift assertions the exporter
pinned; otherwise a full-run case passes on the regression it was exported for.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

from agent_forensics.analysis.tool_profiles import learn_tool_profiles
from agent_forensics.cases.harness import run_full_run_case
from agent_forensics.events import ToolCall, WorkflowTrace

T0 = datetime(2024, 1, 1, tzinfo=timezone.utc)


def _trace(stock_output: dict, *, idx: int = 0) -> WorkflowTrace:
    return WorkflowTrace(
        run_id=uuid4(),
        start_time=T0,
        completed=True,
        graph_topology={"nodes": ["agent"], "edges": []},
        tool_calls=[
            ToolCall(
                tool_name="check_stock",
                run_id=uuid4(),
                start_time=T0 + timedelta(seconds=idx),
                end_time=T0 + timedelta(seconds=idx),
                status="success",
                input={"sku": "SKU-1"},
                raw_output=stock_output,
                output_type="json",
            )
        ],
    )


def _write_case(case_dir: Path, profiles) -> None:
    case_dir.mkdir(parents=True)
    profiles_dir = case_dir / "profiles"
    profiles_dir.mkdir()
    for name, prof in profiles.items():
        (profiles_dir / f"{name}.json").write_text(
            json.dumps(prof.model_dump(mode="json"))
        )
    (case_dir / "case.json").write_text(
        json.dumps(
            {
                "case_id": "t",
                "mode": "full-run",
                "frozen_inputs": {"initial_input": {}},
                "assertions": [
                    {
                        "id": "a_drift",
                        "kind": "no_drift_against_profile",
                        "rule": "tool_drift.missing_field",
                        "description": "Tool output must match the pinned profile.",
                        "expected": None,
                        "failure_message": "drift",
                    }
                ],
            }
        )
    )


def _profiles():
    healthy = _trace({"sku": "SKU-1", "on_hand": 4, "warehouse": "AMS-2"}, idx=0)
    healthy2 = _trace({"sku": "SKU-1", "on_hand": 6, "warehouse": "AMS-2"}, idx=1)
    healthy3 = _trace({"sku": "SKU-1", "on_hand": 5, "warehouse": "AMS-2"}, idx=2)
    return learn_tool_profiles([healthy, healthy2, healthy3])


def test_full_run_passes_on_healthy_replay(tmp_path):
    case_dir = tmp_path / "case"
    _write_case(case_dir, _profiles())

    healthy = _trace({"sku": "SKU-1", "on_hand": 4, "warehouse": "AMS-2"})
    result = run_full_run_case(case_dir, lambda **kw: healthy)

    assert result.passed, result.failures


def test_full_run_fails_on_regressed_replay(tmp_path):
    case_dir = tmp_path / "case"
    _write_case(case_dir, _profiles())

    # The regression: on_hand renamed to quantity, unit added.
    regressed = _trace({"sku": "SKU-1", "quantity": 4, "unit": "cases"})
    result = run_full_run_case(case_dir, lambda **kw: regressed)

    assert not result.passed
    assert any("[drift]" in f for f in result.failures)


def test_full_run_skips_drift_when_no_assertion(tmp_path):
    case_dir = tmp_path / "case"
    case_dir.mkdir()
    (case_dir / "case.json").write_text(
        json.dumps(
            {"case_id": "t", "mode": "full-run",
             "frozen_inputs": {}, "assertions": []}
        )
    )
    regressed = _trace({"sku": "SKU-1", "quantity": 4, "unit": "cases"})
    result = run_full_run_case(case_dir, lambda **kw: regressed)
    assert result.passed, result.failures
