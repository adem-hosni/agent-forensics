from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent_forensics.storage import SqlAlchemyStore
from agent_forensics.faultlab.faults import FAULTS, get_fault
from agent_forensics.faultlab.injectors import RunContext
from agent_forensics.faultlab.metrics import wilson_ci, compute, gate
from agent_forensics.faultlab.runner import _run_one, run_scenario
from agent_forensics.faultlab.storage import ResultStore


@pytest.fixture()
def store():
    return SqlAlchemyStore("sqlite://")


def test_wilson_ci_known_values():
    # 50/100 → approximately [0.40, 0.60]
    lo, hi = wilson_ci(50, 100)
    assert 0.39 < lo < 0.41
    assert 0.59 < hi < 0.61
    # 0/10 → approximately [0, 0.28]
    lo, hi = wilson_ci(0, 10)
    assert lo == 0.0
    assert 0.27 < hi < 0.29


def test_fault_catalog_has_variants():
    for f in FAULTS:
        assert f.variants, f"fault {f.id} has no variants"
        for v in f.variants:
            assert callable(v.install)


def test_fault_hooks_fire(store):
    # Empty-response fault must mutate the last message.
    fault = get_fault("llm.empty_response")
    ctx = RunContext()
    fault.variants[0].install(ctx)
    assert ctx.model_response_hooks
    # Manually invoke the hook chain
    from langchain_core.messages import AIMessage

    msg = AIMessage(content="last answer")
    for h in ctx.model_response_hooks:
        msg = h(msg)
    assert msg.content == ""


def test_clean_run_no_fault(store):
    rid, ctx, err = _run_one(store=store, seed=1)
    assert err is None
    assert ctx.applied is False
    assert store.load(rid) is not None


def test_scenario_metrics_shape(store):
    # Small smoke: run 1 baseline + 1 faulty
    base_rid, _, _ = _run_one(store=store, seed=1)
    fault = get_fault("llm.empty_response")
    res = run_scenario(
        store=store,
        seed=1,
        fault=fault,
        variant=fault.variants[0],
        baseline_run_ids=[base_rid],
    )
    assert res.fault_id == "llm.empty_response"
    assert not res.harness_error


@pytest.mark.parametrize(
    "fault_id,expected_rule",
    [
        ("toolsel.bad_args", "tool_args_violate_schema"),
        ("toolsel.wrong_choice", "tool_mismatch_vs_baseline"),
        ("behavioral.contradicts_status", "final_answer_contradicts_tool_status"),
        ("behavioral.placeholder_answer", "final_answer_unusable"),
    ],
)
def test_new_detector_faults_are_detected(fault_id, expected_rule):
    """Each new class-2/class-1 fault must surface its expected rule end-to-end."""
    store = SqlAlchemyStore("sqlite://")
    baselines = [_run_one(store=store, seed=1_000_000 + i)[0] for i in range(2)]
    fault = get_fault(fault_id)
    res = run_scenario(
        store=store,
        seed=1,
        fault=fault,
        variant=fault.variants[0],
        baseline_run_ids=baselines,
    )
    assert res.harness_error is None
    assert res.applied is True
    assert res.detected_rule is not None, f"{fault_id} produced no detected finding"
    assert res.detected_rule.split(".")[-1] == expected_rule


def test_gate_exit_logic():
    # Build a trivially-passing metrics dict
    metrics = {
        "per_family": [
            {
                "family": "x",
                "n": 10,
                "detected": 9,
                "detected_rate": 0.9,
                "wilson_lo": 0.6,
                "wilson_hi": 0.98,
            }
        ],
        "false_positives": {"clean": {"per_20_runs": 0.5}},
        "harness_errors": [],
    }
    ok, _ = gate(metrics, min_detection=0.8, max_fp_per_20=1.0)
    assert ok
    ok, reasons = gate(metrics, min_detection=0.95)
    assert not ok
    assert "detection" in reasons[0]


def test_result_store_round_trip(tmp_path):
    rs = ResultStore(tmp_path)
    rs.save("test-1", {"a": 1, "b": [2, 3]})
    loaded = rs.load("test-1")
    assert loaded == {"a": 1, "b": [2, 3]}
