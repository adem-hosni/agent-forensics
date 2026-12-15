"""Phase 4 — importer tests (OTel GenAI, OpenInference).

Imported steps carry no raw provider body, so their findings must be
suspected or unresolved, never confirmed. Unknown attributes are ignored and
reported in ``import_warnings``.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent_forensics.canonical.findings import Status
from agent_forensics.canonical.importers.otel_genai import (
    ALIASES as OTEL_ALIASES,
    PINNED_SEMCONV_VERSION,
    import_otel,
)
from agent_forensics.canonical.importers.openinference import (
    PINNED_SEMCONV_VERSION as OI_VERSION,
    import_openinference,
)
from agent_forensics.canonical.report import analyze_trace
from agent_forensics.canonical.schema import validate_trace

SAMPLES = Path(__file__).resolve().parents[2] / "fixtures" / "canonical" / "importers"


def _load(name: str) -> dict:
    return json.loads((SAMPLES / name).read_text(encoding="utf-8"))


CASES = [
    ("otel_openai_sample.json", import_otel),
    ("otel_gemini_truncated_sample.json", import_otel),
    ("openinference_anthropic_sample.json", import_openinference),
    ("openinference_openai_truncated_sample.json", import_openinference),
]


@pytest.mark.parametrize("name,importer", CASES)
def test_imported_trace_is_valid_and_parsed_only(name, importer):
    trace = importer(_load(name))
    assert validate_trace(json.loads(trace.canonical_json())) == []
    assert trace.steps and all(s.capture_level == "parsed_only" for s in trace.steps)
    assert any("raw provider response absent" in hint for hint in trace.missing_data_hints)


@pytest.mark.parametrize("name,importer", CASES)
def test_imported_findings_are_never_confirmed(name, importer):
    report = analyze_trace(importer(_load(name)))
    assert all(f.status != Status.CONFIRMED for f in report.findings), name


def test_otel_openai_sample_is_clean_and_keeps_provider_and_finish_reason():
    trace = import_otel(_load("otel_openai_sample.json"))
    (step,) = trace.steps
    assert step.llm_call.provider == "openai"
    assert step.llm_call.finish_reason_raw == "stop"
    assert step.llm_call.parsed_output.text == "Order O-1 shipped."
    assert analyze_trace(trace).findings == []


def test_otel_gemini_sample_is_suspected_truncation():
    report = analyze_trace(import_otel(_load("otel_gemini_truncated_sample.json")))
    trunc = [f for f in report.findings if f.failure_type == "truncation"]
    assert trunc and trunc[0].status == Status.SUSPECTED


def test_openinference_finish_reason_is_span_level():
    trace = import_openinference(_load("openinference_openai_truncated_sample.json"))
    assert trace.steps[0].llm_call.finish_reason_raw == "length"
    assert trace.source == "openinference"


def test_unknown_attributes_are_warned_not_guessed():
    otel = import_otel(_load("otel_openai_sample.json"))
    assert otel.import_warnings == ["unknown attribute ignored: gen_ai.experimental.future_field"]
    oi = import_openinference(_load("openinference_anthropic_sample.json"))
    assert oi.import_warnings == ["unknown attribute ignored: llm.some_future_attribute"]


def test_alias_table_maps_renamed_attributes():
    payload = _load("otel_openai_sample.json")
    attrs = payload["resourceSpans"][0]["scopeSpans"][0]["spans"][0]["attributes"]
    for item in attrs:
        if item["key"] == "gen_ai.provider.name":
            item["key"] = "gen_ai.system"  # old spelling
    trace = import_otel(payload)
    assert trace.steps[0].llm_call.provider == "openai"
    assert "gen_ai.system" in OTEL_ALIASES["gen_ai.provider.name"]


def test_output_value_fallback_keeps_text():
    """Part A fix #3: text carried only in ``output.value`` is not lost."""
    from agent_forensics.canonical.findings import Status as S

    payload = _load("openinference_anthropic_sample.json")
    payload[0]["attributes"]["output.value"] = "Refunds are accepted within 30 days."
    assert analyze_trace(import_openinference(payload)).findings == []
    # A sample without the text column is still an empty, prematurely ended run.
    truncated = analyze_trace(
        import_openinference(_load("openinference_openai_truncated_sample.json"))
    ).findings
    assert [f.failure_type for f in truncated] == ["truncation"]
    assert all(f.status != S.CONFIRMED for f in truncated)


def test_otel_tool_call_and_call_id_attributes():
    payload = {
        "spans": [
            {
                "name": "execute_tool get_order",
                "attributes": [
                    {"key": "gen_ai.operation.name", "value": {"stringValue": "execute_tool"}},
                    {"key": "gen_ai.provider.name", "value": {"stringValue": "openai"}},
                    {"key": "gen_ai.request.model", "value": {"stringValue": "gpt-4o"}},
                    {"key": "gen_ai.tool.name", "value": {"stringValue": "get_order"}},
                    {"key": "gen_ai.tool.call.id", "value": {"stringValue": "call_ot"}},
                    {
                        "key": "gen_ai.tool.call.arguments",
                        "value": {"stringValue": "{\"order_id\": \"O-1\"}"},
                    },
                ],
            }
        ]
    }
    trace = import_otel(payload)
    # A tool-executing span becomes a canonical tool_call step with its name,
    # call id and parsed arguments; there is no LLM step, so no tool list.
    (step,) = trace.steps
    assert step.type == "tool_call"
    assert step.capture_level == "parsed_only"
    assert step.tool_call.name == "get_order"
    assert step.tool_call.call_id == "call_ot"
    assert step.tool_call.arguments == '{"order_id": "O-1"}'
    assert step.tool_call.error is None
    report = analyze_trace(trace)
    assert all(f.status != Status.CONFIRMED for f in report.findings)


def test_otel_tool_span_with_error_status_keeps_error():
    payload = {
        "spans": [
            {
                "name": "execute_tool get_order",
                "attributes": [
                    {"key": "gen_ai.operation.name", "value": {"stringValue": "execute_tool"}},
                    {"key": "gen_ai.tool.name", "value": {"stringValue": "get_order"}},
                    {"key": "gen_ai.tool.call.id", "value": {"stringValue": "c1"}},
                    {"key": "gen_ai.tool.call.result", "value": {"stringValue": "order not found"}},
                ],
                "status": {"code": "STATUS_CODE_ERROR", "message": "NotFound"},
            }
        ]
    }
    trace = import_otel(payload)
    (step,) = trace.steps
    assert step.type == "tool_call"
    assert step.tool_call.error is not None and "NotFound" in step.tool_call.error
    assert step.tool_call.raw_output == "order not found"


def test_openinference_tool_span_becomes_tool_step():
    payload = [
        {
            "name": "tool",
            "attributes": {
                "openinference.span.kind": "TOOL",
                "tool.name": "search",
                "tool.id": "c2",
                "input.value": '{"query": "x"}',
                "output.value": '{"results": []}',
            },
        }
    ]
    trace = import_openinference(payload)
    (step,) = trace.steps
    assert step.type == "tool_call" and step.capture_level == "parsed_only"
    assert step.tool_call.name == "search" and step.tool_call.call_id == "c2"
    assert step.tool_call.arguments == {"query": "x"}
    assert step.tool_call.raw_output == {"results": []}


def test_plain_span_list_is_accepted():
    spans = _load("openinference_anthropic_sample.json")
    trace = import_openinference({"spans": spans})
    assert len(trace.steps) == 1


def test_provider_detection_from_model_name_when_system_absent():
    payload = _load("openinference_anthropic_sample.json")
    del payload[0]["attributes"]["llm.provider"]
    trace = import_openinference(payload)
    assert trace.steps[0].llm_call.provider == "anthropic"


def test_unknown_provider_is_other():
    payload = _load("openinference_anthropic_sample.json")
    payload[0]["attributes"]["llm.provider"] = "someai"
    payload[0]["attributes"]["llm.model_name"] = "mystery-model"
    trace = import_openinference(payload)
    assert trace.steps[0].llm_call.provider == "other"


def test_empty_payload_warns():
    trace = import_otel({})
    assert trace.steps == []
    assert trace.import_warnings == ["no spans found in the payload"]


def test_semconv_versions_are_pinned_constants():
    assert PINNED_SEMCONV_VERSION
    assert OI_VERSION
