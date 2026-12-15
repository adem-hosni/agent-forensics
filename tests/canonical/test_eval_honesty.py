"""Part A — eval honesty: gap accounting, per-case metrics, the real-trace hook.

* UNRESOLVED findings that name ``missing_data`` are data gaps, not false
  positives; a healthy run may report a gap without failing the gate.
* Per-case metrics (tp / partial / fp / fn) are reported next to per-finding
  metrics.
* ``scripts/baseline.json`` now carries a precision and a case-precision
  baseline, and the gate fails when any of the three drops.
* Traces under ``fixtures/canonical/real/`` are analysed; without an
  ``expected.json`` they are printed for review and excluded from the metrics.
"""

from __future__ import annotations

import io
import json
import sys
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import pytest

from agent_forensics.canonical.findings import Status
from agent_forensics.canonical.schema import Trace

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "canonical"


if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import eval_fixtures as E  # noqa: E402


def _manual_case(name: str, expected: set[str], actual: set[str], gaps=(), healthy=False):
    return E.Case(
        name=name,
        group="real",
        expected=set(expected),
        actual=set(actual),
        gaps=set(gaps),
        healthy=healthy,
    )


def test_unresolved_with_missing_data_is_a_gap_not_an_fp():
    case = _manual_case("real/x", {"truncation"}, {"truncation", "loop"}, gaps={"loop"})
    buckets = E.summarize([case])
    row = buckets["real"]
    assert row["tp"] == 1 and row["fp"] == 0 and row["gaps"] == 1


def test_unresolved_without_missing_data_still_counts_as_fp():
    case = _manual_case("real/x", {"truncation"}, {"truncation", "loop"})
    row = E.summarize([case])["real"]
    assert row["fp"] == 1


def test_healthy_run_gap_does_not_fail_the_gate():
    case = _manual_case("real/healthy", set(), {"empty_response"}, gaps={"empty_response"}, healthy=True)
    assert E.baseline_payload([case])["healthy_findings"] == 0


def test_per_case_metrics_tp_partial_fp_fn():
    cases = [
        _manual_case("a", {"truncation"}, {"truncation"}),
        _manual_case("b", {"truncation", "empty_response"}, {"truncation"}),
        _manual_case("c", set(), {"loop"}),
        _manual_case("d", {"loop"}, set()),
    ]
    row = E.summarize_cases(cases)["real"]
    assert (row["tp"], row["partial"], row["fp"], row["fn"]) == (1, 1, 1, 1)


def test_baseline_carries_precision_and_case_precision():
    payload = json.loads((SCRIPTS / "baseline.json").read_text(encoding="utf-8"))
    assert payload["precision"] and payload["case_precision"]
    assert payload["precision"]["importers"] == 0.5


def test_gate_fails_when_precision_drops(monkeypatch, tmp_path):
    fine = tmp_path / "fine.json"
    fine.write_text(json.dumps({"recall": {"real": 1.0}}), encoding="utf-8")
    dropped = tmp_path / "dropped.json"
    dropped.write_text(
        json.dumps({"recall": {"real": 1.0}, "precision": {"real": 1.5}, "case_precision": {"real": 1.0}}),
        encoding="utf-8",
    )
    # One right detection and one unexpected failure type: precision 0.5.
    case = _manual_case("real/x", {"truncation"}, {"truncation", "loop"})
    monkeypatch.setattr(E, "BASELINE_PATH", fine)
    assert not any("dropped" in p for p in E.check_baseline([case], update=False))
    monkeypatch.setattr(E, "BASELINE_PATH", dropped)
    problems = E.check_baseline([case], update=False)
    assert any("precision for real dropped" in p for p in problems)


def test_eval_json_mode_reports_rows_and_no_problems():
    out = io.StringIO()
    with redirect_stdout(out), redirect_stderr(out):
        code = E.main(["--json"])
    assert code == 0
    payload = json.loads(out.getvalue())
    assert payload["problems"] == [] and payload["healthy_findings"] == 0
    assert payload["rows"]["importers"]["precision"] == 0.5
    assert payload["rows"]["loop"]["recall"] == 1.0


def test_eval_runs_clean_with_the_committed_baseline():
    out = io.StringIO()
    with redirect_stdout(out), redirect_stderr(out):
        code = E.main([])
    text = out.getvalue()
    assert code == 0, text
    assert "PER FINDING" in text and "PER CASE" in text
    assert "FALSE POSITIVES ON HEALTHY RUNS: 0" in text


def test_real_trace_without_expected_is_listed_but_not_counted(monkeypatch):
    from fixtures.canonical.builder import load_fixture_trace

    trace = load_fixture_trace(FIXTURES / "loop" / "loop_identical")
    real = E.RealTrace(
        name="acme/support-1",
        findings=[("loop", Status.SUSPECTED.value, [])],
        scored=False,
    )
    rendering = "\n".join(E.render_real([real]))
    assert "acme/support-1" in rendering
    assert "manual review" in rendering
    # The unscored entry contributes nothing to the metrics or the baseline.
    healthy = [c for c in E.collect_cases()[0] if c.healthy]
    assert all(not c.name.startswith("real/") for c in healthy)
    assert isinstance(trace, Trace)
