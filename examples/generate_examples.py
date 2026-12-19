"""Generate the small canonical traces shipped under ``examples/``.

Run with ``python -m examples.generate_examples``. Nothing here is hand-written:
every file is produced from a committed fixture or from the recorder exporter.

* ``examples/refund_trace.json`` -- recorder golden ``A05_truncated_response``
  exported to the canonical schema (a truncated ``issue_refund`` tool call).
* ``examples/baselines/get_order_trace.json`` -- the healthy run used as the
  baseline: ``get_order`` returns ``{"order_id": ..., "state": "delivered"}``.
* ``examples/tool_drift_trace.json`` -- a second run whose ``get_order`` now
  returns ``{"order_id": ..., "status": "delivered"}``. Compared with the
  baseline directory (``whyfailed analyze examples/tool_drift_trace.json
  --baseline examples/baselines``) the renamed key is a confirmed
  ``tool_output_drift`` finding; without the baseline it is not reported because
  the run's first output is taken as its own reference.

Bundled package data (``whyfailed/samples/``, shipped in the wheel and shown by
``whyfailed demo``): copies of committed fixture/example traces:

* ``truncated_tool_call.json`` <- ``examples/refund_trace.json``
* ``tool_output_drift.json``   <- ``fixtures/canonical/tool_output_drift/drift_renamed_key/trace.json``
* ``tool_loop.json``           <- ``fixtures/canonical/loop/loop_identical/trace.json``
"""

from __future__ import annotations

import json
from pathlib import Path

from whyfailed.canonical.recorder_export import export_recorder_trace

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"

A05_RECORDING = ROOT / "fixtures" / "recordings" / "A05_truncated_response" / "run.json"

# The drift pair reuses the two trailing steps of drift_renamed_key (tool-0
# returns ``state``, tool-1 returns ``status``) so the tool outputs are copied
# from a fixture rather than invented.
DRIFT_FIXTURE = ROOT / "fixtures" / "canonical" / "tool_output_drift" / "drift_renamed_key" / "trace.json"
LOOP_FIXTURE = ROOT / "fixtures" / "canonical" / "loop" / "loop_identical" / "trace.json"
SAMPLES = ROOT / "whyfailed" / "samples"


def _copy_fixture(path: Path) -> str:
    """Canonical JSON of a committed fixture (validated by loading it as a trace)."""
    from whyfailed.canonical.schema import load_trace

    return load_trace(str(path)).canonical_json()


def refund_trace() -> dict:
    trace = export_recorder_trace(json.loads(A05_RECORDING.read_text(encoding="utf-8")))
    return json.loads(trace.canonical_json())


def _drift_pair() -> tuple[dict, dict]:
    fixture = json.loads(DRIFT_FIXTURE.read_text(encoding="utf-8"))
    llm_steps = [s for s in fixture["steps"] if s["type"] == "llm_call"]
    tool_steps = [s for s in fixture["steps"] if s["type"] == "tool_call"]
    first_llm, second_llm, last_llm = llm_steps[0], llm_steps[1], llm_steps[2]
    first_tool, second_tool = tool_steps[0], tool_steps[1]

    def _run(run_id: str, steps: list[dict]) -> dict:
        base = json.loads(json.dumps(fixture))
        base["run_id"] = run_id
        ordered = []
        for index, step in enumerate(steps):
            copy = json.loads(json.dumps(step))
            copy["index"] = index
            ordered.append(copy)
        base["steps"] = ordered
        return base

    baseline = _run("example-get-order-baseline", [first_llm, first_tool, last_llm])
    third = baseline["steps"][2]
    third["step_id"] = "call-1"
    third["llm_call"]["parsed_output"]["text"] = "Order O-1 is delivered."
    third["llm_call"]["raw_response"]["content"] = "Order O-1 is delivered."
    baseline["run_info"]["final_output"] = {"answer": "Order O-1 is delivered."}

    drift = _run("example-get-order-drift", [second_llm, second_tool, last_llm])
    return baseline, drift


def main() -> int:
    EXAMPLES.mkdir(parents=True, exist_ok=True)
    (EXAMPLES / "baselines").mkdir(parents=True, exist_ok=True)
    (EXAMPLES / "refund_trace.json").write_text(
        json.dumps(refund_trace(), sort_keys=True, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    baseline, drift = _drift_pair()
    (EXAMPLES / "baselines" / "get_order_trace.json").write_text(
        json.dumps(baseline, sort_keys=True, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (EXAMPLES / "tool_drift_trace.json").write_text(
        json.dumps(drift, sort_keys=True, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    SAMPLES.mkdir(parents=True, exist_ok=True)
    refund = refund_trace()
    refund["run_id"] = "sample-truncated-tool-call"
    (SAMPLES / "truncated_tool_call.json").write_text(
        json.dumps(refund, sort_keys=True, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    drift_fixture = json.loads(DRIFT_FIXTURE.read_text(encoding="utf-8"))
    drift_fixture["run_id"] = "sample-tool-output-drift"
    (SAMPLES / "tool_output_drift.json").write_text(
        json.dumps(drift_fixture, sort_keys=True, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    loop_fixture = json.loads(LOOP_FIXTURE.read_text(encoding="utf-8"))
    loop_fixture["run_id"] = "sample-tool-loop"
    (SAMPLES / "tool_loop.json").write_text(
        json.dumps(loop_fixture, sort_keys=True, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(
        "wrote examples/refund_trace.json, examples/tool_drift_trace.json, "
        "examples/baselines/get_order_trace.json, whyfailed/samples/*.json"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
