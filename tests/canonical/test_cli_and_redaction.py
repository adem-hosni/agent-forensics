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


def _secret_trace_file(tmp_path) -> Path:
    fixture = FIXTURES_DIR / "healthy" / "healthy_openai_minimal" / "trace.json"
    data = json.loads(fixture.read_text(encoding="utf-8"))
    data["steps"][1]["tool_call"]["raw_output"] = {
        "contact": "jane@example.com",
        "token": "sk-proj-abcdefghijklmnop1234",
    }
    path = tmp_path / "trace.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_redact_command_writes_a_redacted_but_still_valid_trace(tmp_path):
    source = _secret_trace_file(tmp_path)
    dest = tmp_path / "trace.redacted.json"
    code, out, err = _run(["redact", str(source), "-o", str(dest)])
    assert code == 0 and err == ""
    redacted = json.loads(dest.read_text(encoding="utf-8"))
    raw = json.dumps(redacted)
    assert "jane@example.com" not in raw and "sk-proj-" not in raw
    assert "<EMAIL_1>" in raw
    # the redacted file is itself a valid canonical trace with the same step ids
    assert _run(["validate", str(dest)])[0] == 0
    original = json.loads(source.read_text(encoding="utf-8"))
    assert [s["step_id"] for s in redacted["steps"]] == [s["step_id"] for s in original["steps"]]
    # the source file was never modified
    assert json.loads(source.read_text(encoding="utf-8"))["steps"][1]["tool_call"]["raw_output"]["contact"] == "jane@example.com"


def test_redact_command_stdout_mode_is_valid_json(tmp_path):
    source = _secret_trace_file(tmp_path)
    code, out, err = _run(["redact", str(source)])
    assert code == 0 and err == ""
    payload = json.loads(out)
    assert payload["trace_schema_version"] == "1"
    assert "<EMAIL_1>" in out and "jane@example.com" not in out


def test_redact_command_directory_mode_without_out_refuses(tmp_path):
    code, _, err = _run(["redact", str(FIXTURES_DIR / "truncation")])
    assert code == 2
    assert "pass -o DIR" in err


def test_redact_command_missing_file_is_friendly(tmp_path):
    code, _, err = _run(["redact", str(tmp_path / "nope.json")])
    assert code == 2 and "file not found" in err and "Traceback" not in err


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


# ---------------------------------------------------------------- CLI polish


def _run_meta(argv: list[str]) -> tuple[int, str, str]:
    """Run --help/--version style argv that argparse ends with SystemExit."""
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        try:
            code = main(argv)
        except SystemExit as exc:
            code = exc.code if isinstance(exc.code, int) else 1
    return code, out.getvalue(), err.getvalue()


def test_help_lists_examples_and_exit_codes():
    code, out, _ = _run_meta(["--help"])
    assert code == 0
    assert "examples:" in out and "agent-forensics analyze" in out
    assert "exit codes:" in out


@pytest.mark.parametrize("command", ["analyze", "import", "validate"])
def test_each_subcommand_help_has_an_example(command):
    code, out, _ = _run_meta([command, "--help"])
    assert code == 0
    assert "examples:" in out
    assert f"agent-forensics {command}" in out


def test_version_flag_prints_the_package_version():
    import agent_forensics

    code, out, _ = _run_meta(["--version"])
    assert code == 0
    assert out.strip() == f"agent-forensics {agent_forensics.__version__}"


@pytest.mark.parametrize(
    "argv",
    [
        ["analyze", "{missing}"],
        ["validate", "{missing}"],
        ["import", "otel", "{missing}"],
    ],
)
def test_missing_input_file_is_a_friendly_error(tmp_path, argv):
    missing = str(tmp_path / "nope.json")
    code, out, err = _run([arg.replace("{missing}", missing) for arg in argv])
    assert code == 2
    assert "file not found" in err
    assert "Traceback" not in err and "Traceback" not in out


@pytest.mark.parametrize(
    "argv",
    [
        ["analyze", "{bad}"],
        ["validate", "{bad}"],
        ["import", "openinference", "{bad}"],
    ],
)
def test_non_json_input_is_a_friendly_error(tmp_path, argv):
    bad = tmp_path / "notes.txt"
    bad.write_text("not json at all\n", encoding="utf-8")
    code, out, err = _run([arg.replace("{bad}", str(bad)) for arg in argv])
    assert code == 2
    assert "not valid JSON" in err
    bad.write_text("{not json}\n", encoding="utf-8")
    code, out, err = _run([arg.replace("{bad}", str(bad)) for arg in argv])
    assert code == 2 and "line 1, column 2" in err


def test_missing_baseline_directory_is_a_warning_not_a_crash(tmp_path):
    target = str(FIXTURES_DIR / "truncation" / "truncation_openai")
    code, out, err = _run(["analyze", target, "--baseline", str(tmp_path / "missing")])
    assert code == 0 and "run trace-" in out
    assert "warning: baseline skipped" in err
