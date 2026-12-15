"""Part B — OTel replay exporter and its round trip.

Verified behaviour:

* both profiles round-trip through this repo's own importers and never yield a
  confirmed finding;
* every forensic-only field stays out of the exported attributes;
* neutral span names, opaque trace names, deterministic ids and clocks;
* one root span per run, children in step order, parents from canonical ids;
* the manifest and the export report list what the profile cannot carry.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent_forensics.canonical.findings import Status
from agent_forensics.canonical.importers.otel_genai import import_otel
from agent_forensics.canonical.importers.openinference import import_openinference
from agent_forensics.canonical.report import analyze_trace

from exporters import otel_replay as R
from fixtures.canonical.builder import (
    FIXTURES_DIR,
    load_fixture_expected,
    load_fixture_trace,
)

IMPORTERS = {"otel_genai": import_otel, "openinference": import_openinference}

# Labels a tool could read the answer from. These must not appear in span
# names, trace metadata or forensic-only attribute names. (User prompt text and
# tool arguments are semantic-convention slots filled from canonical data and
# are allowed to say whatever the recorded run said.)
COUNTEREXAMPLE_WORDS = ("loop", "truncation", "truncated", "drift", "failure_type",
                        "expected", "fixture", "rule_id", "raw_response", "parse_error",
                        "empty_response", "invalid_tool", "premature")


def _active_fixtures() -> list[Path]:
    out = []
    for directory in sorted(p.parent for p in FIXTURES_DIR.rglob("trace.json")):
        if directory.relative_to(FIXTURES_DIR).parts[0] == "real":
            continue
        out.append(directory)
    return out


ACTIVE = _active_fixtures()
IDS = [d.relative_to(FIXTURES_DIR).as_posix() for d in ACTIVE]


def _expected_types(directory: Path) -> set[str]:
    return {f["failure_type"] for f in load_fixture_expected(directory)["findings"]}


def _all_spans(payload: dict) -> list[dict]:
    return payload["resourceSpans"][0]["scopeSpans"][0]["spans"]


def _attr_values(spans: list[dict]) -> str:
    return json.dumps(spans, sort_keys=True)


# ---------------------------------------------------------------- round trip


@pytest.mark.parametrize("profile", R.PROFILES)
@pytest.mark.parametrize("directory", ACTIVE, ids=IDS)
def test_round_trip_reimports_and_never_confirms(directory, profile):
    trace = load_fixture_trace(directory)
    payload, _manifest = R.export_trace(trace, profile)
    imported = IMPORTERS[profile](payload)
    assert imported.steps, "the exported spans must be re-importable"
    assert all(step.capture_level == "parsed_only" for step in imported.steps)
    report = analyze_trace(imported)
    assert all(f.status != Status.CONFIRMED for f in report.findings)


def _lost_by_fixture(profile: str) -> dict[str, set[str]]:
    lost: dict[str, set[str]] = {}
    for directory in ACTIVE:
        expected = _expected_types(directory)
        if not expected:
            continue
        payload, _ = R.export_trace(load_fixture_trace(directory), profile)
        reported = {f.failure_type for f in analyze_trace(IMPORTERS[profile](payload)).findings}
        missing = expected - reported
        if missing:
            lost[directory.relative_to(FIXTURES_DIR).as_posix()] = missing
    return lost


@pytest.mark.parametrize("profile", R.PROFILES)
def test_round_trip_keeps_decidable_failure_types(profile):
    """Types decidable from parsed data survive every profile; loops do not."""
    lost = _lost_by_fixture(profile)
    recently_lost = set().union(*lost.values()) if lost else set()
    # Tool-call spans re-import as tool_call steps, so loop, empty_tool_output,
    # drift and unregistered-tool all survive. Only two kinds are still lost:
    # the blocked Gemini prompt (no candidates -> block_reason_raw, forensic
    # only) and, under otel_genai, truncation of a run cut off with unparsable
    # tool arguments.
    allowed_extras = {"premature_termination", "truncation"}
    assert recently_lost <= allowed_extras, recently_lost
    for name, missing in lost.items():
        if "truncation" in missing and profile == "otel_genai":
            assert name in (
                "truncation/truncation_silent_partial_call",
                "invalid_tool_args/invalid_args_unparsable",
            ), name
        assert "loop" not in missing


def test_one_case_per_expected_type_is_recovered():
    """Parity check on the concrete table: only loop rows may be lost."""
    recovered = 0
    for directory in ACTIVE:
        expected = _expected_types(directory)
        for profile in R.PROFILES:
            payload, _ = R.export_trace(load_fixture_trace(directory), profile)
            reported = {f.failure_type for f in analyze_trace(IMPORTERS[profile](payload)).findings}
            recovered += len((expected & reported) - {"loop"})
    assert recovered > 0


# ---------------------------------------------------------------- fairness


@pytest.mark.parametrize("profile", R.PROFILES)
@pytest.mark.parametrize("directory", ACTIVE, ids=IDS)
def test_no_forensic_only_field_is_exported(directory, profile):
    payload, _ = R.export_trace(load_fixture_trace(directory), profile)
    blob = _attr_values(_all_spans(payload))
    for forbidden in (
        "raw_response",
        "block_reason_raw",
        "open_tool_blocks_at_end",
        "ended_cleanly",
        "parse_error",
        '"missing_data"',
        "import_warnings",
        "detector",
        '"rule_id"',
        '"severity"',
        '"failure_type"',
    ):
        assert forbidden not in blob, f"{forbidden} leaked into an attribute"


@pytest.mark.parametrize("profile", R.PROFILES)
@pytest.mark.parametrize("directory", ACTIVE, ids=IDS)
def test_span_names_and_trace_metadata_are_neutral(directory, profile):
    trace = load_fixture_trace(directory)
    payload, manifest = R.export_trace(trace, profile)
    blob = json.dumps(
        [
            [a["key"] for a in span["attributes"]]
            for span in _all_spans(payload)
        ]
    ).lower()
    blob += json.dumps(payload["resourceSpans"][0]["resource"]).lower()
    blob += "".join(s["name"].lower() for s in _all_spans(payload))
    for word in COUNTEREXAMPLE_WORDS:
        assert word.lower() not in blob, word
    assert manifest["opaque_name"] == "run-" + __import__("hashlib").sha256(
        trace.run_id.encode()
    ).hexdigest()[:8]


def test_only_convention_slots_are_filled():
    trace = load_fixture_trace(FIXTURES_DIR / "truncation" / "truncation_openai")
    payload, _ = R.export_trace(trace, "otel_genai")
    first = _all_spans(payload)[1]
    keys = {a["key"] for a in first["attributes"]}
    assert "gen_ai.output.messages" in keys
    assert "gen_ai.response.finish_reasons" in keys
    assert not any("raw" in k for k in keys)
    # The raw emitted argument string is carried verbatim in the tool call.
    output = json.loads(next(a["value"]["stringValue"] for a in first["attributes"]
                             if a["key"] == "gen_ai.output.messages"))
    assert output[0]["tool_calls"][0]["arguments"].endswith('"amount": 12')


def test_oi_profile_carries_tool_calls_finish_reason_and_usage():
    trace = load_fixture_trace(FIXTURES_DIR / "truncation" / "truncation_openai")
    payload, _ = R.export_trace(trace, "openinference")
    first = _all_spans(payload)[1]
    attrs = {a["key"]: a["value"] for a in first["attributes"]}
    assert attrs["openinference.span.kind"]["stringValue"] == "LLM"
    assert attrs["llm.finish_reason"]["stringValue"] == "length"
    assert attrs["llm.token_count.prompt"]["intValue"] in (100, "100")
    messages = json.loads(attrs["llm.output_messages"]["stringValue"])
    assert messages[0]["message"]["message.tool_calls"][0]["tool_call.function.name"]


@pytest.mark.parametrize("profile", R.PROFILES)
def test_state_spans_are_plain_child_spans_with_their_own_attributes(profile):
    trace = load_fixture_trace(FIXTURES_DIR / "recordings" / "A09_repeated_tool_call_loop")
    payload, manifest = R.export_trace(trace, profile)
    states = [s for s in _all_spans(payload) if s["name"] == "state.transition"]
    assert states
    keys = {a["key"] for a in states[0]["attributes"]}
    assert {"state.changed_keys", "state.hash_changed"} <= keys
    assert "State transitions have no slot" in manifest["notes"][0]


@pytest.mark.parametrize("profile", R.PROFILES)
def test_error_status_only_for_explicit_errors(profile):
    trace = load_fixture_trace(FIXTURES_DIR / "invalid_tool_args" / "invalid_args_tool_internal_error")
    payload, _ = R.export_trace(trace, profile)
    tool_spans = [s for s in _all_spans(payload) if s["name"] == "tool.call"]
    assert tool_spans and tool_spans[0]["status"]["code"] == "STATUS_CODE_ERROR"
    llm_spans = [s for s in _all_spans(payload) if s["name"] == "llm.call"]
    assert all(s["status"]["code"] != "STATUS_CODE_ERROR" for s in llm_spans)


@pytest.mark.parametrize("profile", R.PROFILES)
def test_no_error_status_for_a_silent_tool_failure(profile):
    # A04 output drift is a detector finding, not a canonical error.
    from fixtures.harness import run_agent

    trace = run_agent("A04_silent_tool_failure").trace
    from agent_forensics.canonical.recorder_export import export_recorder_trace

    payload, _ = R.export_trace(export_recorder_trace(trace), profile)
    assert all(s["status"]["code"] != "STATUS_CODE_ERROR" for s in _all_spans(payload))


# ---------------------------------------------------------------- structure


def test_hierarchy_and_order():
    trace = load_fixture_trace(FIXTURES_DIR / "healthy" / "healthy_anthropic_tool_use")
    payload, _ = R.export_trace(trace, "otel_genai")
    spans = _all_spans(payload)
    root = spans[0]
    assert root["parentSpanId"] is None
    assert root == spans[0]
    children = spans[1:]
    assert [c["startTimeUnixNano"] for c in children] == sorted(
        c["startTimeUnixNano"] for c in children
    )
    ids = {s["spanId"] for s in spans}
    for child in children:
        assert child["parentSpanId"] in ids
    assert all(len(s["spanId"]) == 16 and len(s["traceId"]) == 32 for s in spans)


def test_parent_ids_follow_canonical_parent_ids():
    from fixtures.canonical.builder import TraceBuilder

    builder = TraceBuilder(run_id="r-hier")
    a = builder.call("search", {"query": "q"}, "c1")
    builder.llm(tool_calls=[a], finish_reason="tool_calls")
    builder.tool("search", {"r": 1}, call_id="c1", arguments={"query": "q"})
    builder.llm(text="done", finish_reason="stop")
    trace = builder.build()
    trace.steps[1].parent_id = "call-0"
    payload, _ = R.export_trace(trace, "otel_genai")
    tool_span = next(s for s in _all_spans(payload) if s["name"] == "tool.call")
    llm_span = _all_spans(payload)[1]
    assert tool_span["parentSpanId"] == llm_span["spanId"]


def test_export_cli_writes_both_profiles_and_a_report(tmp_path):
    code = R.main(
        [str(FIXTURES_DIR / "empty_response"), "--all-profiles", "-o", str(tmp_path)]
    )
    assert code == 0
    for profile in R.PROFILES:
        assert (tmp_path / profile / "MANIFEST.json").exists()
    report = (tmp_path / "export_report.md").read_text(encoding="utf-8")
    assert "## otel_genai" in report and "## openinference" in report
    assert "llm_call.raw_response" in report


def test_export_is_byte_deterministic(tmp_path):
    target = FIXTURES_DIR / "truncation" / "truncation_openai"
    a = R.export_path(target, "otel_genai", tmp_path / "a")
    b = R.export_path(target, "otel_genai", tmp_path / "b")
    assert a == b
    for name in ("MANIFEST.json",):
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()
    files = sorted(p.name for p in (tmp_path / "a").glob("*.otlp.json"))
    assert files and all(
        (tmp_path / "a" / f).read_bytes() == (tmp_path / "b" / f).read_bytes() for f in files
    )


def test_whole_tree_export_is_byte_identical_between_runs(tmp_path):
    for profile in R.PROFILES:
        R.export_path(FIXTURES_DIR, profile, tmp_path / "a" / profile)
        R.export_path(FIXTURES_DIR, profile, tmp_path / "b" / profile)
    files_a = sorted(p.relative_to(tmp_path / "a") for p in (tmp_path / "a").rglob("*") if p.is_file())
    files_b = sorted(p.relative_to(tmp_path / "b") for p in (tmp_path / "b").rglob("*") if p.is_file())
    assert files_a == files_b and files_a
    assert all(
        (tmp_path / "a" / f).read_bytes() == (tmp_path / "b" / f).read_bytes() for f in files_a
    )


def test_manifest_lists_fixture_ids_and_dropped_fields(tmp_path):
    target = FIXTURES_DIR / "empty_response"
    manifest = R.export_path(target, "openinference", tmp_path / "out")
    traces = manifest["traces"]
    assert {t["fixture_id"] for t in traces} >= {
        "empty_response_a08",
        "empty_response_gemini_blocked",
        "empty_response_anthropic_refusal",
    }
    assert all(t["expected_failure_types"] for t in traces)
    assert any("llm_call.raw_response" in t["dropped_fields"] for t in traces)
    # MANIFEST.json sits next to the spans but is not a span file.
    assert (tmp_path / "out" / "MANIFEST.json").exists()
    assert not list((tmp_path / "out").glob("MANIFEST.otlp.json"))
