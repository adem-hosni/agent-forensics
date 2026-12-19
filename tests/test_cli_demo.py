"""Tests for ``whyfailed demo``, the bundled samples and the sample package data."""

from __future__ import annotations

import io
import json
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import pytest

from whyfailed.cli_main import main
from whyfailed.samples import SAMPLES, SAMPLE_NAMES, sample_path, samples_dir


def _run(argv: list[str]) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = main(argv)
    return code, out.getvalue(), err.getvalue()


EXPECTED = {
    "truncated_tool_call": ("2 confirmed", "invalid_tool_args:060c15cb1a", "truncation:0d3eb52607"),
    "tool_output_drift": ("1 confirmed", "tool_output_drift:45c13f1cd4", "renamed_key"),
    "tool_loop": ("1 suspected", "loop:a2899fd61a", "Tool loop"),
}


def test_three_samples_are_bundled_valid_and_from_fixtures():
    assert set(SAMPLE_NAMES) == set(EXPECTED)
    for name in SAMPLE_NAMES:
        path = sample_path(name)
        assert path.exists(), path
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data["trace_schema_version"] == "1"
        assert data["run_id"].startswith("sample-")
        assert len(data["steps"]) >= 3
        assert path.read_text(encoding="utf-8").endswith("\n")
    assert Path(samples_dir()).is_dir()


@pytest.mark.parametrize("name", SAMPLE_NAMES)
def test_demo_runs_every_sample(name):
    code, out, err = _run(["demo", name, "--no-color"])
    assert code == 0, err
    summary, fid, title = EXPECTED[name]
    assert summary in out
    assert fid in out
    assert title in out
    assert "ROOT CAUSES" in out
    assert "Now try it on your own trace: whyfailed <file>" in err
    assert "detected:" not in err  # demo does not print the detect line
    assert "Traceback" not in err


def test_demo_default_runs_the_truncated_tool_call():
    code, out, err = _run(["demo", "--no-color"])
    assert code == 0
    assert "invalid_tool_args:060c15cb1a" in out
    assert "2 confirmed" in out
    assert "truncated_tool_call" in out or "truncation" in out


def test_demo_list_lists_samples_and_exits_zero():
    code, out, err = _run(["demo", "--list"])
    assert code == 0
    for name in SAMPLE_NAMES:
        assert name in out
    assert "whyfailed demo <name>" in out


def test_demo_save_writes_the_trace_to_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    code, out, err = _run(["demo", "tool_loop", "--save"])
    assert code == 0
    saved = tmp_path / "tool_loop.json"
    assert saved.exists()
    assert str(saved) in out
    assert json.loads(saved.read_text(encoding="utf-8")) == json.loads(
        sample_path("tool_loop").read_text(encoding="utf-8")
    )
    assert "Now try it on your own trace" not in out + err


def test_demo_save_run_also_analyzes(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    code, out, err = _run(["demo", "tool_output_drift", "--save", "--run", "--no-color"])
    assert code == 0
    assert (tmp_path / "tool_output_drift.json").exists()
    assert "tool_output_drift:45c13f1cd4" in out
    assert "Now try it on your own trace: whyfailed <file>" in err


def test_demo_unknown_sample_is_a_friendly_error():
    code, out, err = _run(["demo", "nope"])
    assert code == 2
    assert "unknown sample" in err and "truncated_tool_call" in err
    assert "Traceback" not in err


def test_demo_strict_exits_one_on_findings():
    code, out, _ = _run(["demo", "tool_output_drift", "--strict", "--no-color"])
    assert code == 1
    assert "tool_output_drift" in out


def test_demo_format_json_is_valid_json():
    code, out, _ = _run(["demo", "tool_loop", "--format", "json"])
    assert code == 0
    assert json.loads(out)["summary"]["suspected"] == 1


def test_help_lists_demo_and_samples(monkeypatch):
    code, out, _ = _run(["demo", "--help"])
    assert code == 0
    assert "whyfailed demo" in out and "--list" in out and "--save" in out
    assert "truncated_tool_call" in out
