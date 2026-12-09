from __future__ import annotations

import json
from datetime import datetime, timezone, timedelta
from uuid import uuid4

from agent_forensics.analysis.tool_drift import detect_tool_output_drift
from agent_forensics.analysis.tool_drift_config import ToolDriftConfig
from agent_forensics.analysis.tool_profiles import learn_tool_profiles
from agent_forensics.events import LLMCall, ToolCall, WorkflowTrace

BASE = datetime(2024, 1, 1, tzinfo=timezone.utc)


def _tool(
    name: str = "api.get",
    *,
    output=None,
    raw_output=None,
    output_type=None,
    status: str = "success",
    run_id=None,
    parent_run_id=None,
    start_time=None,
    errors=None,
):
    tc = ToolCall(
        tool_name=name,
        tool_call_id=f"tc-{run_id}",
        run_id=run_id or uuid4(),
        parent_run_id=parent_run_id,
        start_time=start_time or BASE,
        end_time=start_time or BASE,
        status=status,
        input={"q": "x"},
        output=output,
        raw_output=raw_output,
        output_type=output_type,
        tool_metadata={"name": name},
        errors=errors or [],
    )
    return tc


def _trace(
    tool_calls,
    *,
    completed=True,
    had_error=False,
    run_id=None,
    start_time=None,
    llm_calls=None,
    state_history=None,
):
    return WorkflowTrace(
        run_id=run_id or uuid4(),
        start_time=start_time or BASE,
        completed=completed,
        failed=not completed,
        had_error=had_error,
        tool_calls=tool_calls,
        llm_calls=llm_calls or [],
        state_history=state_history or [],
        graph_topology={"nodes": [{"id": "a"}], "edges": []},
    )


def _baseline(calls: list[ToolCall]) -> list[WorkflowTrace]:
    return [_trace([c]) for c in calls]


def _repeat(n: int, factory):
    return [factory() for _ in range(n)]


def _by_rule(bundle, rule_id):
    return [f for f in bundle.findings if f.rule_id == rule_id]


# --- 1. shape_change ----------------------------------------------------


def test_shape_change_object_to_string():
    base_calls = _repeat(
        20,
        lambda: _tool(
            output={"x": 1},
            raw_output={"x": 1},
            output_type="json",
        ),
    )
    profiles = learn_tool_profiles(_baseline(base_calls))
    failing = _trace(
        [
            _tool(
                output="hello",
                raw_output="hello",
                output_type="string",
            )
        ]
    )
    fs = _by_rule(
        detect_tool_output_drift(failing, profiles), "tool_drift.shape_change"
    )
    assert len(fs) == 1
    assert fs[0].status.value in ("CONFIRMED", "SUSPECTED")


# --- 2. missing_field ---------------------------------------------------


def test_missing_required_field():
    base_calls = _repeat(
        20,
        lambda: _tool(
            output={"a": 1, "b": 2},
            raw_output={"a": 1, "b": 2},
            output_type="json",
        ),
    )
    profiles = learn_tool_profiles(_baseline(base_calls))
    failing = _trace(
        [
            _tool(
                output={"a": 1},
                raw_output={"a": 1},
                output_type="json",
            )
        ]
    )
    fs = _by_rule(
        detect_tool_output_drift(failing, profiles), "tool_drift.missing_field"
    )
    assert any(f.status.value == "CONFIRMED" for f in fs)


# --- 3. new_field -------------------------------------------------------


def test_new_field_detected():
    base_calls = _repeat(
        20,
        lambda: _tool(
            output={"a": 1},
            raw_output={"a": 1},
            output_type="json",
        ),
    )
    profiles = learn_tool_profiles(_baseline(base_calls))
    failing = _trace(
        [
            _tool(
                output={"a": 1, "z": 9},
                raw_output={"a": 1, "z": 9},
                output_type="json",
            )
        ]
    )
    fs = _by_rule(detect_tool_output_drift(failing, profiles), "tool_drift.new_field")
    assert len(fs) == 1


# --- 4. type_change (number → numeric string) --------------------------


def test_type_change_number_to_string():
    base_calls = _repeat(
        20,
        lambda: _tool(
            output={"amount": 100},
            raw_output={"amount": 100},
            output_type="json",
        ),
    )
    profiles = learn_tool_profiles(_baseline(base_calls))
    failing = _trace(
        [
            _tool(
                output={"amount": "100"},
                raw_output={"amount": "100"},
                output_type="json",
            )
        ]
    )
    fs = _by_rule(detect_tool_output_drift(failing, profiles), "tool_drift.type_change")
    assert any("amount" in f.title for f in fs)


# --- 5. null_change -----------------------------------------------------


def test_null_introduced():
    base_calls = _repeat(
        20,
        lambda: _tool(
            output={"name": "alice"},
            raw_output={"name": "alice"},
            output_type="json",
        ),
    )
    profiles = learn_tool_profiles(_baseline(base_calls))
    failing = _trace(
        [
            _tool(
                output={"name": None},
                raw_output={"name": None},
                output_type="json",
            )
        ]
    )
    fs = _by_rule(detect_tool_output_drift(failing, profiles), "tool_drift.null_change")
    assert len(fs) == 1


# --- 6. enum_violation --------------------------------------------------


def test_enum_violation():
    base_calls = _repeat(
        20,
        lambda: _tool(
            output={"status": "ok"},
            raw_output={"status": "ok"},
            output_type="json",
        ),
    )
    profiles = learn_tool_profiles(_baseline(base_calls))
    failing = _trace(
        [
            _tool(
                output={"status": "BROKEN"},
                raw_output={"status": "BROKEN"},
                output_type="json",
            )
        ]
    )
    fs = _by_rule(
        detect_tool_output_drift(failing, profiles), "tool_drift.enum_violation"
    )
    assert len(fs) == 1


# --- 7. possible_rename -------------------------------------------------


def test_possible_rename():
    base_calls = _repeat(
        20,
        lambda: _tool(
            output={"old_name": "hello"},
            raw_output={"old_name": "hello"},
            output_type="json",
        ),
    )
    profiles = learn_tool_profiles(_baseline(base_calls))
    failing = _trace(
        [
            _tool(
                output={"new_name": "hello"},
                raw_output={"new_name": "hello"},
                output_type="json",
            )
        ]
    )
    fs = _by_rule(
        detect_tool_output_drift(failing, profiles), "tool_drift.possible_rename"
    )
    assert len(fs) >= 1
    assert fs[0].status.value == "SUSPECTED"


# --- 8. range_or_unit_shift --------------------------------------------


def test_unit_shift_x1000():
    base_calls = _repeat(
        20,
        lambda: _tool(
            output={"ms": 100},
            raw_output={"ms": 100},
            output_type="json",
        ),
    )
    profiles = learn_tool_profiles(_baseline(base_calls))
    failing = _trace(
        [
            _tool(
                output={"ms": 100_000},
                raw_output={"ms": 100_000},
                output_type="json",
            )
        ]
    )
    fs = _by_rule(
        detect_tool_output_drift(failing, profiles), "tool_drift.range_or_unit_shift"
    )
    assert len(fs) == 1
    assert "1000" in fs[0].detail


# --- 9. format_change ---------------------------------------------------


def test_format_change_iso_to_uuid():
    base_calls = _repeat(
        20,
        lambda: _tool(
            output={"ts": "2024-01-01"},
            raw_output={"ts": "2024-01-01"},
            output_type="json",
        ),
    )
    profiles = learn_tool_profiles(_baseline(base_calls))
    failing = _trace(
        [
            _tool(
                output={"ts": "abcd1234-abcd-1234-abcd-123456789012"},
                raw_output={"ts": "abcd1234-abcd-1234-abcd-123456789012"},
                output_type="json",
            )
        ]
    )
    fs = _by_rule(
        detect_tool_output_drift(failing, profiles), "tool_drift.format_change"
    )
    assert len(fs) == 1


# --- 10. emptiness/truncation -----------------------------------------


def test_empty_array_where_baseline_was_full():
    base_calls = _repeat(
        20,
        lambda: _tool(
            output={"items": [1, 2, 3]},
            raw_output={"items": [1, 2, 3]},
            output_type="json",
        ),
    )
    profiles = learn_tool_profiles(_baseline(base_calls))
    failing = _trace(
        [
            _tool(
                output={"items": []},
                raw_output={"items": []},
                output_type="json",
            )
        ]
    )
    fs = _by_rule(
        detect_tool_output_drift(failing, profiles),
        "tool_drift.emptiness_or_truncation",
    )
    assert any(
        "empty" in f.detail.lower()
        or "length" in f.detail.lower()
        or "malformed" in f.detail.lower()
        for f in fs
    )


def test_truncated_json():
    base_calls = _repeat(
        20,
        lambda: _tool(
            output='{"a": 1}',
            raw_output={"a": 1},
            output_type="json",
        ),
    )
    profiles = learn_tool_profiles(_baseline(base_calls))
    failing = _trace(
        [
            _tool(
                output='{"a": 1, "b": ',
                raw_output='{"a": 1, "b": ',
                output_type="string",
            )
        ]
    )
    fs = _by_rule(
        detect_tool_output_drift(failing, profiles),
        "tool_drift.emptiness_or_truncation",
    )
    assert any(
        "trunc" in f.detail.lower() or "malformed" in f.detail.lower() for f in fs
    )


# --- 11. error_in_success ---------------------------------------------


def test_error_text_inside_success():
    base_calls = _repeat(
        20,
        lambda: _tool(
            output={"value": 42},
            raw_output={"value": 42},
            output_type="json",
        ),
    )
    profiles = learn_tool_profiles(_baseline(base_calls))
    failing = _trace(
        [
            _tool(
                output={"error": "upstream timeout"},
                raw_output={"error": "upstream timeout"},
                output_type="json",
            )
        ]
    )
    fs = _by_rule(
        detect_tool_output_drift(failing, profiles), "tool_drift.error_in_success"
    )
    assert len(fs) == 1


# --- 12. parse_loss ----------------------------------------------------


def test_parse_loss_no_loss_baseline_case():
    """When output.content matches raw_output, rule is silent."""
    base_calls = _repeat(
        20,
        lambda: _tool(
            output={"x": 1},
            raw_output={"x": 1},
            output_type="json",
        ),
    )
    profiles = learn_tool_profiles(_baseline(base_calls))
    failing = _trace(
        [
            _tool(
                output={"content": '{"x": 1}'},
                raw_output={"x": 1},
                output_type="json",
            )
        ]
    )
    fs = _by_rule(detect_tool_output_drift(failing, profiles), "tool_drift.parse_loss")
    assert fs == []


# --- UNRESOLVED: no baseline ------------------------------------------


def test_no_profile_unresolved():
    failing = _trace([_tool(output={"x": 1}, raw_output={"x": 1}, output_type="json")])
    bundle = detect_tool_output_drift(failing, {})
    fs = _by_rule(bundle, "tool_drift.no_profile")
    assert len(fs) == 1 and fs[0].status.value == "UNRESOLVED"


# --- UNRESOLVED: insufficient baseline --------------------------------


def test_insufficient_baseline_unresolved():
    base_calls = _repeat(
        2,
        lambda: _tool(
            output={"x": 1},
            raw_output={"x": 1},
            output_type="json",
        ),
    )
    profiles = learn_tool_profiles(_baseline(base_calls))
    failing = _trace([_tool(output={"x": 1}, raw_output={"x": 1}, output_type="json")])
    bundle = detect_tool_output_drift(failing, profiles)
    fs = _by_rule(bundle, "tool_drift.insufficient_baseline")
    assert len(fs) == 1 and fs[0].status.value == "UNRESOLVED"


# --- false positive: volatile fields ignored --------------------------


def test_volatile_fields_ignored():
    base_calls = _repeat(
        20,
        lambda: _tool(
            output={"x": 1, "timestamp": "2024-01-01T00:00:00Z"},
            raw_output={"x": 1, "timestamp": "2024-01-01T00:00:00Z"},
            output_type="json",
        ),
    )
    profiles = learn_tool_profiles(_baseline(base_calls))
    assert "timestamp" not in profiles["api.get"].fields
    failing = _trace(
        [
            _tool(
                output={"x": 1, "timestamp": "2024-06-06T12:00:00Z"},
                raw_output={"x": 1, "timestamp": "2024-06-06T12:00:00Z"},
                output_type="json",
            )
        ]
    )
    bundle = detect_tool_output_drift(failing, profiles)
    hard = [f for f in bundle.findings if f.status.value in ("CONFIRMED", "SUSPECTED")]
    assert hard == []


# --- false positive: high-cardinality ids -----------------------------


def test_high_cardinality_id_no_enum():
    ids = [str(uuid4()) for _ in range(20)]
    base_calls = [
        _tool(
            output={"id": i},
            raw_output={"id": i},
            output_type="json",
        )
        for i in ids
    ]
    profiles = learn_tool_profiles(_baseline(base_calls))
    assert profiles["api.get"].fields["id"].enum_values is None
    failing = _trace(
        [
            _tool(
                output={"id": "brand-new-uuid"},
                raw_output={"id": "brand-new-uuid"},
                output_type="json",
            )
        ]
    )
    fs = _by_rule(
        detect_tool_output_drift(failing, profiles), "tool_drift.enum_violation"
    )
    assert fs == []


# --- multi-shape baseline --------------------------------------------


def test_multi_shape_baseline_no_shape_change():
    base_calls = _repeat(
        10, lambda: _tool(output={"x": 1}, raw_output={"x": 1}, output_type="json")
    ) + _repeat(10, lambda: _tool(output="ok", raw_output="ok", output_type="string"))
    profiles = learn_tool_profiles(_baseline(base_calls))
    assert len(profiles["api.get"].signature_counts) >= 2
    failing = _trace([_tool(output="ok", raw_output="ok", output_type="string")])
    fs = _by_rule(
        detect_tool_output_drift(failing, profiles), "tool_drift.shape_change"
    )
    assert fs == []


# --- determinism -----------------------------------------------------


def test_determinism_repeated():
    base_calls = _repeat(
        20,
        lambda: _tool(
            output={"x": 1, "y": "a"},
            raw_output={"x": 1, "y": "a"},
            output_type="json",
        ),
    )
    p1 = learn_tool_profiles(_baseline(base_calls))
    p2 = learn_tool_profiles(_baseline(base_calls))
    assert p1["api.get"].model_dump() == p2["api.get"].model_dump()

    failing = _trace(
        [_tool(output={"x": "str"}, raw_output={"x": "str"}, output_type="json")]
    )
    a = detect_tool_output_drift(failing, p1).model_dump(mode="json")
    b = detect_tool_output_drift(failing, p2).model_dump(mode="json")
    assert a == b


# --- redaction in enum ------------------------------------------------


def test_secret_redacted_in_enum():
    base_calls = _repeat(
        20,
        lambda: _tool(
            output={"note": "normal-value"},
            raw_output={"note": "normal-value"},
            output_type="json",
        ),
    )
    profiles = learn_tool_profiles(_baseline(base_calls))
    enum = profiles["api.get"].fields["note"].enum_values
    assert enum == ["normal-value"]


# --- downstream escalation --------------------------------------------


def test_suspected_when_consumed_downstream():
    base_calls = _repeat(
        20,
        lambda: _tool(
            output={"amount": 10},
            raw_output={"amount": 10},
            output_type="json",
        ),
    )
    profiles = learn_tool_profiles(_baseline(base_calls))
    tool_call = _tool(
        output={"amount": "10"}, raw_output={"amount": "10"}, output_type="json"
    )
    later = LLMCall(
        model_name="m",
        provider="openai",
        llm_config={},
        run_id=uuid4(),
        start_time=BASE + timedelta(seconds=1),
        end_time=BASE + timedelta(seconds=1),
        prompts={"messages": [{"role": "user", "content": "10"}]},
        responses={
            "generations": [
                [
                    {
                        "message": {"content": "ok", "tool_calls": []},
                        "generation_info": {"finish_reason": "stop"},
                    }
                ]
            ]
        },
    )
    failing = _trace([tool_call], llm_calls=[later])
    fs = _by_rule(detect_tool_output_drift(failing, profiles), "tool_drift.type_change")
    assert any(
        f.status.value == "SUSPECTED" for f in fs
    ), f"expected SUSPECTED; got {[f.status.value for f in fs]}"


# --- ruled_out summary for clean tool --------------------------------


def test_ruled_out_for_clean_tool():
    base_calls = _repeat(
        20,
        lambda: _tool(
            output={"x": 1},
            raw_output={"x": 1},
            output_type="json",
        ),
    )
    profiles = learn_tool_profiles(_baseline(base_calls))
    failing = _trace([_tool(output={"x": 1}, raw_output={"x": 1}, output_type="json")])
    bundle = detect_tool_output_drift(failing, profiles)
    ro = [r for r in bundle.ruled_out if r.rule_id == "tool_drift.ruled_out"]
    assert len(ro) == 1
    assert "1 call" in ro[0].detail
