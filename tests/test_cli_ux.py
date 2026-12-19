"""Tests for the CLI that guesses right: shorthand, auto-detection, stdin, last,
explain, formats, friendly errors, color handling."""

from __future__ import annotations

import io
import json
import os
import sys
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import pytest

from whyfailed.cli_main import main
from whyfailed.explain import EXPLANATIONS

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "fixtures"
SAMPLES = FIXTURES / "canonical" / "importers"
RECORDER = FIXTURES / "recordings" / "A05_truncated_response" / "run.json"


def _run(argv: list[str], *, stdin: str | None = None) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    old_stdin = sys.stdin
    if stdin is not None:
        sys.stdin = io.StringIO(stdin)
    try:
        with redirect_stdout(out), redirect_stderr(err):
            code = main(argv)
    finally:
        sys.stdin = old_stdin
    return code, out.getvalue(), err.getvalue()


# ---------------------------------------------------------------- shorthand


@pytest.mark.parametrize(
    "target,needle",
    [
        ("examples/refund_trace.json", "invalid_tool_args:060c15cb1a"),
        ("examples/tool_drift_trace.json", "clean: no findings"),
        (str(RECORDER), "truncation"),
    ],
)
def test_shorthand_path_equals_analyze(target, needle):
    code1, out1, err1 = _run([target, "--no-color"])
    code2, out2, err2 = _run(["analyze", target, "--no-color"])
    assert code1 == code2 == 0
    assert out1 == out2
    assert err1 == err2
    assert needle in out1


def test_shorthand_directory_works():
    code, out, err = _run([str(FIXTURES / "canonical" / "truncation"), "--no-color"])
    assert code == 0
    assert out.count("ROOT CAUSES") == 4
    assert "detected:" in err


# ---------------------------------------------------------------- detection


@pytest.mark.parametrize(
    "path,expected",
    [
        ("examples/refund_trace.json", "canonical trace"),
        (str(RECORDER), "LangGraph recorder run.json"),
        (str(SAMPLES / "otel_openai_sample.json"), "OTel GenAI spans"),
        (str(SAMPLES / "otel_gemini_truncated_sample.json"), "OTel GenAI spans"),
        (str(SAMPLES / "openinference_anthropic_sample.json"), "OpenInference spans"),
        (str(SAMPLES / "openinference_openai_truncated_sample.json"), "OpenInference spans"),
    ],
)
def test_auto_detect_prints_one_line_to_stderr(path, expected):
    code, out, err = _run([path, "--no-color"])
    assert code == 0
    detect_lines = [line for line in err.splitlines() if line.startswith("detected:")]
    assert detect_lines == [f"detected: {expected}"]
    assert "ROOT CAUSES" in out


def test_otel_span_list_without_resource_envelope_is_detected(tmp_path):
    payload = json.loads((SAMPLES / "otel_openai_sample.json").read_text(encoding="utf-8"))
    spans = payload["resourceSpans"][0]["scopeSpans"][0]["spans"]
    path = tmp_path / "spans.json"
    path.write_text(json.dumps({"spans": spans}), encoding="utf-8")
    code, out, err = _run([str(path), "--no-color"])
    assert code == 0
    assert "detected: OTel GenAI spans" in err


def test_openinference_truncated_sample_yields_suspected_truncation():
    code, out, err = _run(
        [str(SAMPLES / "openinference_openai_truncated_sample.json"), "--no-color"]
    )
    assert code == 0
    assert "detected: OpenInference spans" in err
    assert "[suspected] Model output truncated" in out
    assert "1 suspected" in out


def test_import_command_is_unchanged(tmp_path):
    dest = tmp_path / "trace.json"
    code, out, err = _run(["import", "otel", str(SAMPLES / "otel_openai_sample.json"), "-o", str(dest)])
    assert code == 0 and err == ""
    assert dest.exists()
    code2, out2, _ = _run(["import", "openinference", str(SAMPLES / "openinference_anthropic_sample.json")])
    assert code2 == 0 and json.loads(out2)["trace_schema_version"] == "1"


def test_unknown_format_is_a_friendly_error_mentioning_formats_command(tmp_path):
    path = tmp_path / "x.json"
    path.write_text('{"hello": 1}', encoding="utf-8")
    code, out, err = _run([str(path)])
    assert code == 2
    assert "unrecognized format" in err
    assert "Tried:" in err
    assert "Supported formats:" in err
    assert "whyfailed formats" in err
    assert "Traceback" not in err and "Traceback" not in out


def test_directory_of_unknown_json_fails_with_format_error(tmp_path):
    (tmp_path / "nothing.json").write_text('{"hello": 1}', encoding="utf-8")
    code, _, err = _run([str(tmp_path)])
    assert code == 2
    assert "unrecognized format" in err and "whyfailed formats" in err


# ---------------------------------------------------------------- stdin


def test_stdin_with_dash():
    data = (ROOT / "examples" / "refund_trace.json").read_text(encoding="utf-8")
    code, out, err = _run(["-", "--no-color"], stdin=data)
    assert code == 0
    assert "invalid_tool_args:060c15cb1a" in out
    assert "detected: canonical trace" in err
    assert "run trace-" in out


def test_stdin_analyze_dash_with_otel_spans():
    data = (SAMPLES / "otel_gemini_truncated_sample.json").read_text(encoding="utf-8")
    code, out, err = _run(["analyze", "-", "--no-color"], stdin=data)
    assert code == 0
    assert "detected: OTel GenAI spans" in err
    assert "truncation" in out


def test_stdin_empty_is_a_friendly_error():
    code, _, err = _run(["-"], stdin="")
    assert code == 2
    assert "not valid JSON" in err and "Traceback" not in err


# ---------------------------------------------------------------- no args / help / version


def test_no_arguments_prints_short_help_with_four_examples():
    code, out, err = _run([])
    assert code == 0 and err == ""
    assert "whyfailed <path>" in out
    assert "examples:" in out
    examples = [line for line in out.splitlines() if line.strip().startswith("whyfailed demo")
                or line.strip().startswith("whyfailed my_trace.json")
                or line.strip().startswith("whyfailed trace.json --format md --strict")
                or line.strip().startswith("whyfailed explain truncation")]
    assert len(examples) >= 4
    assert "usage:" in out and "exit codes:" in out
    assert "Traceback" not in out


@pytest.mark.parametrize("command", ["analyze", "last", "demo", "explain", "formats", "import", "validate", "redact"])
def test_every_subcommand_help_has_an_example(command):
    code, out, _ = _run([command, "--help"])
    assert code == 0
    assert "examples:" in out
    assert f"whyfailed {command}" in out


def test_top_help_has_examples_exit_codes_and_version():
    code, out, _ = _run(["--help"])
    assert code == 0
    assert "examples:" in out and "exit codes:" in out and "--version" in out
    code, out, _ = _run(["--version"])
    import whyfailed

    assert code == 0 and out.strip() == f"whyfailed {whyfailed.__version__}"


# ---------------------------------------------------------------- last


def test_last_without_runs_is_a_clear_message(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    code, out, err = _run(["last"])
    assert code == 2
    assert "no saved runs under .whyfailed/runs/" in err
    assert "whyfailed watch" not in err
    assert "Traceback" not in err


def test_last_analyzes_the_most_recent_saved_run(tmp_path, monkeypatch):
    runs = tmp_path / ".whyfailed" / "runs"
    runs.mkdir(parents=True)
    # A recorder run saved by watch(): the A05 fixture run.json is a recorder trace.
    (runs / "run-a.json").write_text(RECORDER.read_text(encoding="utf-8"), encoding="utf-8")
    other = json.loads(RECORDER.read_text(encoding="utf-8"))
    other["run_id"] = "run-b"
    (runs / "run-b.json").write_text(json.dumps(other), encoding="utf-8")
    os.utime(runs / "run-a.json", (1, 1))
    monkeypatch.chdir(tmp_path)
    code, out, err = _run(["last", "--no-color"])
    assert code == 0
    assert "detected: LangGraph recorder run.json" in err
    assert "run-b.json" in err
    assert "truncation" in out


def test_last_runs_dir_flag(tmp_path):
    runs = tmp_path / "custom_runs"
    runs.mkdir()
    (runs / "r.json").write_text(RECORDER.read_text(encoding="utf-8"), encoding="utf-8")
    code, out, err = _run(["last", "--runs-dir", str(runs), "--no-color"])
    assert code == 0 and "truncation" in out


# ---------------------------------------------------------------- explain


def test_explain_lists_all_detectors():
    code, out, _ = _run(["explain"])
    assert code == 0
    for name in EXPLANATIONS:
        assert name in out


@pytest.mark.parametrize("name", sorted(EXPLANATIONS))
def test_explain_every_detector(name):
    code, out, _ = _run(["explain", name])
    assert code == 0
    info = EXPLANATIONS[name]
    assert out.startswith(name)
    for key in ("summary", "checks", "fires", "silent", "needs"):
        assert info[key][:40] in out
    assert "What it checks:" in out and "When it fires:" in out
    assert "When it does not:" in out and "What data it needs:" in out


def test_explain_aliases():
    code, out, _ = _run(["explain", "tool_drift"])
    assert code == 0 and out.startswith("tool_output_drift")
    code, out, _ = _run(["explain", "drift"])
    assert code == 0 and out.startswith("tool_output_drift")


def test_explain_unknown_is_a_friendly_error():
    code, _, err = _run(["explain", "nope"])
    assert code == 2
    assert "unknown failure type" in err and "truncation" in err
    assert "Traceback" not in err
    code, _, err = _run(["explain", "llm_response"])
    assert code == 2 and "legacy" in err


# ---------------------------------------------------------------- formats


def test_formats_lists_every_supported_format_with_an_example():
    code, out, _ = _run(["formats"])
    assert code == 0
    for needle in ("canonical trace", "LangGraph recorder", "OTel GenAI spans", "OpenInference spans"):
        assert needle in out
    assert "whyfailed analyze trace.json" in out
    assert "whyfailed import otel" in out and "whyfailed import openinference" in out
    assert "whyfailed -" in out


# ---------------------------------------------------------------- friendly errors / debug


@pytest.mark.parametrize("argv,needle", [
    (["nope.json"], "file not found"),
    (["analyze", "nope.json"], "file not found"),
    (["last", "--runs-dir", "missing_dir_xyz"], "no saved runs"),
])
def test_user_errors_never_show_tracebacks(argv, needle):
    code, out, err = _run(argv)
    assert code == 2
    assert needle in err
    assert "Traceback" not in err and "Traceback" not in out


def test_invalid_json_is_friendly_and_debug_shows_the_traceback(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{broken", encoding="utf-8")
    code, out, err = _run([str(bad)])
    assert code == 2 and "not valid JSON" in err and "Traceback" not in err
    code2, out2, err2 = _run([str(bad), "--debug"])
    assert code2 == 2 and "Traceback" in err2


def test_unknown_option_is_friendly():
    code, _, err = _run(["--bogus"])
    assert code == 2 and "unknown option" in err and "Traceback" not in err


# ---------------------------------------------------------------- color


def test_no_color_strips_ansi():
    code, out, _ = _run(["demo", "truncated_tool_call", "--no-color"])
    assert code == 0
    assert "\033[" not in out
    assert "[confirmed]" in out


def test_no_color_env_var_disables_color(monkeypatch):
    monkeypatch.setenv("NO_COLOR", "1")
    code, out, _ = _run(["demo", "truncated_tool_call", "--color"])
    # --color asks for color but an explicit NO_COLOR wins only in auto mode;
    # the contract is: NO_COLOR disables color.
    assert code == 0
    assert "\033[" not in out


def test_color_forced_lists_ansi_codes():
    # --color forces ANSI only when a TTY; under redirect it stays plain unless
    # FORCE_COLOR is set (so captured logs stay clean).
    import os as _os

    old = _os.environ.get("FORCE_COLOR")
    _os.environ["FORCE_COLOR"] = "1"
    try:
        code, out, _ = _run(["demo", "truncated_tool_call", "--color"])
    finally:
        if old is None:
            _os.environ.pop("FORCE_COLOR", None)
        else:
            _os.environ["FORCE_COLOR"] = old
    assert code == 0
    assert "\033[" in out
    assert "\033[31mconfirmed\033[0m" in out  # red for confirmed
    assert "SUSPECTED" in out


def test_non_tty_stdout_has_no_color_by_default():
    code, out, _ = _run(["demo", "truncated_tool_call"])
    assert code == 0
    assert "\033[" not in out


# ---------------------------------------------------------------- clean run line


def test_zero_findings_prints_the_clean_run_line():
    code, out, _ = _run(["examples/tool_drift_trace.json", "--no-color"])
    assert code == 0
    assert "clean: 0 findings, 0 confirmed, 0 suspected, 0 unresolved" in out
    assert "no findings in" in out
    assert "This is not proof the answer was correct." in out
    assert "empty_response, truncation, invalid_tool_args, loop, tool_output_drift" in out


def test_summary_line_is_first_after_run_id():
    code, out, _ = _run(["examples/refund_trace.json", "--no-color"])
    lines = out.splitlines()
    assert lines[0].startswith("run trace-")
    assert lines[1] == "2 findings: 2 confirmed, 0 suspected, 0 unresolved"
