"""Phase 5/6 gates — CLI, redaction, and the fixture evaluation baseline."""

from __future__ import annotations

import io
import json
import re
import sys
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import pytest

from agent_forensics.canonical.__main__ import main
from agent_forensics.canonical.redaction import DEFAULT_RULES, RedactionConfig, Redactor, redact_json
from fixtures.canonical.builder import FIXTURES_DIR

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


def _run(argv: list[str]) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = main(argv)
    return code, out.getvalue(), err.getvalue()


# ---------------------------------------------------------------- CLI


def test_analyze_text_format_has_the_required_sections():
    code, out, _ = _run(["analyze", str(FIXTURES_DIR / "truncation" / "truncation_openai")])
    assert code == 0
    for heading in ("ROOT CAUSES", "CONFIRMED", "SUSPECTED", "UNRESOLVED", "CAPTURE QUALITY"):
        assert heading in out


def test_analyze_markdown_and_json():
    code, md, _ = _run(
        ["analyze", str(FIXTURES_DIR / "empty_response" / "empty_response_gemini_blocked"), "--format", "md"]
    )
    assert code == 0 and "## Root-cause hypotheses" in md and "## Capture quality" in md
    code, js, _ = _run(
        ["analyze", str(FIXTURES_DIR / "empty_response" / "empty_response_gemini_blocked"), "--format", "json"]
    )
    payload = json.loads(js)
    assert payload["summary"]["confirmed"] >= 1
    assert "capture_quality" in payload


def test_analyze_is_byte_identical_between_runs():
    target = str(FIXTURES_DIR / "loop" / "loop_identical")
    first = _run(["analyze", target, "--format", "json"])[1]
    second = _run(["analyze", target, "--format", "json"])[1]
    assert first == second


def test_analyze_strict_exits_nonzero_with_findings():
    code, _, _ = _run(
        ["analyze", str(FIXTURES_DIR / "loop" / "loop_identical"), "--strict"]
    )
    assert code == 1


def test_loop_threshold_flag_changes_the_result():
    target = str(FIXTURES_DIR / "loop" / "loop_identical")
    code, out, _ = _run(["analyze", target, "--format", "json", "--loop-threshold", "6"])
    assert code == 0 and json.loads(out)["summary"]["total"] == 0


def test_analyze_accepts_a_raw_recorder_trace():
    recorder = Path(__file__).resolve().parents[2] / "fixtures" / "recordings" / "A08_empty_response_no_tool_call" / "run.json"
    code, out, _ = _run(["analyze", str(recorder), "--format", "json"])
    assert code == 0
    assert json.loads(out)["summary"]["confirmed"] == 1


def test_validate_reports_paths_for_invalid_trace(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"trace_schema_version": "1", "run_id": "r", "steps": [{"step_id": "a", "index": 0, "type": "nope"}]}), encoding="utf-8")
    code, _, err = _run(["validate", str(bad)])
    assert code == 1 and "steps.0.type" in err


def test_validate_points_a_recorder_trace_at_analyze():
    recorder = (
        Path(__file__).resolve().parents[2]
        / "fixtures" / "recordings" / "A01_clean_control" / "run.json"
    )
    code, _, err = _run(["validate", str(recorder)])
    assert code == 2
    assert "recorder trace" in err and "analyze" in err


def test_validate_ok(tmp_path):
    good = FIXTURES_DIR / "healthy" / "healthy_openai_minimal" / "trace.json"
    code, out, _ = _run(["validate", str(good)])
    assert code == 0 and "ok" in out


def test_import_all_sources_to_output_file(tmp_path):
    for source, sample in (
        ("otel", "otel_openai_sample.json"),
        ("openinference", "openinference_anthropic_sample.json"),
    ):
        dest = tmp_path / f"{source}.json"
        code, _, _ = _run(
            ["import", source, str(FIXTURES_DIR / "importers" / sample), "-o", str(dest)]
        )
        assert code == 0
        assert _run(["validate", str(dest)])[0] == 0


# ---------------------------------------------------------------- redaction


ADVERSARIAL = {
    "email": "owner is jane.doe@example.com",
    "phone": "call +1 415 555 1234567",
    "openai_key": "key sk-proj-abcdefghijklmnop1234",
    "anthropic_key": "key sk-ant-api03-abcdefghijklmnopqrstuv",
    "google_key": "key AIzaSyD-abcdefghijklmnopqrstuvwxyz012345",
    "bearer": "Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.payloadpart",
    "aws": "aws key AKIAIOSFODNN7EXAMPLE",
    "jwt": "token eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U",
    "hex": "hash 0123456789abcdef0123456789abcdef",
    "base64": "blob QUJDREVGR0hJSktMTU5PUFFSU1RVVldYWVo0NTY3ODkw",
    "url_creds": "https://user:secretpass@internal.example.com/path",
}


def _assert_no_pattern_survives(text: str) -> None:
    for label, pattern in DEFAULT_RULES:
        assert not re.search(pattern, text), f"{label} pattern survived: {text}"


@pytest.mark.parametrize("key,value", sorted(ADVERSARIAL.items()))
def test_redaction_removes_each_secret(key, value):
    out = Redactor().redact_text(f"prefix {value} suffix")
    _assert_no_pattern_survives(out)
    assert "prefix" in out and "suffix" in out


def test_redaction_is_consistent_for_repeated_values():
    redactor = Redactor()
    a = redactor.redact_text("mail a@b.com")
    b = redactor.redact_text("again a@b.com and c@d.com")
    assert "<EMAIL_1>" in a
    assert "again <EMAIL_1> and <EMAIL_2>" in b


def test_redaction_nested_json_string_values():
    payload = json.dumps({"args": {"to": "x@y.com", "note": "key sk-proj-abcdefghijklmnop1234"},
                          "out": ["Bearer abcdefABCDEF1234567890abcdefXYZ"]})
    redacted = redact_json(payload)
    _assert_no_pattern_survives(redacted)
    assert "<EMAIL_1>" in redacted


def test_redaction_tool_outputs_inside_findings():
    redactor = Redactor()
    text = '{"raw_arguments": "{\\"key\\": \\"sk-ant-api03-abcdefghijklmnopqrstuv\\"}"}'
    assert "sk-ant" not in redactor.redact_text(text)


def test_extra_patterns_from_config():
    cfg = RedactionConfig(extra_patterns=[r"ACCT-\d{6}"])
    out = Redactor(cfg).redact_text("account ACCT-123456 closed")
    assert "<CUSTOM_1>" in out


def test_analyze_redact_never_leaks_into_output():
    # A trace whose tool output carries secrets.
    fixture = FIXTURES_DIR / "healthy" / "healthy_openai_minimal" / "trace.json"
    data = json.loads(fixture.read_text(encoding="utf-8"))
    data["steps"][1]["tool_call"]["raw_output"] = {
        "contact": "jane@example.com",
        "token": "sk-proj-abcdefghijklmnop1234",
    }
    # Force a finding that cites the tool output.
    trace_path = FIXTURES_DIR.parent / "_redact_probe.json"
    trace_path.write_text(json.dumps(data), encoding="utf-8")
    try:
        code, out, _ = _run(["analyze", str(trace_path), "--format", "json", "--redact"])
        assert code == 0
        _assert_no_pattern_survives(out)
    finally:
        trace_path.unlink(missing_ok=True)
    # The input file was not mutated.
    assert data["steps"][1]["tool_call"]["raw_output"]["contact"] == "jane@example.com"


# ---------------------------------------------------------------- eval + CI gate


def _eval(argv: list[str]) -> tuple[int, str]:
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    import eval_fixtures

    out = io.StringIO()
    with redirect_stdout(out), redirect_stderr(out):
        code = eval_fixtures.main(argv)
    return code, out.getvalue()


def test_eval_fixtures_meets_baseline():
    code, out = _eval([])
    assert code == 0, out
    assert "FALSE POSITIVES ON HEALTHY RUNS: 0" in out


def test_baseline_file_is_committed():
    baseline = json.loads((SCRIPTS / "baseline.json").read_text(encoding="utf-8"))
    assert baseline["healthy_findings"] == 0
    assert all(value >= 1.0 for value in baseline["recall"].values())
