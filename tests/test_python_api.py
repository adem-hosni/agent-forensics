"""Tests for the simple Python API: analyze/Report/check/watch and lazy extras."""

from __future__ import annotations

import asyncio
import importlib
import io
import json
import sys
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import pytest

import whyfailed
from whyfailed import Report, UnrecognizedFormatError, WhyFailedError, analyze, check
from whyfailed.canonical.schema import Trace

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "fixtures"
SAMPLES = FIXTURES / "canonical" / "importers"
RECORDER = FIXTURES / "recordings" / "A05_truncated_response" / "run.json"
HEALTHY = FIXTURES / "canonical" / "healthy" / "healthy_openai_minimal" / "trace.json"
TRUNCATED = ROOT / "examples" / "refund_trace.json"


# ---------------------------------------------------------------- analyze sources


def test_analyze_accepts_a_path_str_and_pathlib(tmp_path):
    r1 = analyze(str(TRUNCATED))
    r2 = analyze(TRUNCATED)
    assert isinstance(r1, Report) and isinstance(r2, Report)
    assert r1.run_id == r2.run_id
    assert r1.summary["confirmed"] == 2
    assert r1.detected_format == "canonical"


def test_analyze_accepts_a_json_string_and_a_dict():
    text = TRUNCATED.read_text(encoding="utf-8")
    r1 = analyze(text)
    r2 = analyze(json.loads(text))
    assert r1.summary == r2.summary and r1.summary["total"] == 2


def test_analyze_accepts_a_canonical_trace_object():
    from whyfailed.canonical import load_trace

    trace = load_trace(str(TRUNCATED))
    assert isinstance(trace, Trace)
    report = analyze(trace)
    assert report.summary["confirmed"] == 2


def test_analyze_accepts_a_recorder_payload():
    data = json.loads(RECORDER.read_text(encoding="utf-8"))
    r1 = analyze(data)
    assert r1.detected_format == "recorder"
    assert r1.summary["confirmed"] >= 1


def test_analyze_accepts_a_workflow_trace_object():
    from datetime import datetime, timezone

    from whyfailed.events import WorkflowTrace

    trace = WorkflowTrace(
        run_id="11111111-1111-1111-1111-111111111111",
        start_time=datetime.now(timezone.utc),
    )
    report = analyze(trace)
    assert report.detected_format == "recorder"
    assert report.ok  # an empty recorder run has nothing to blame


def test_analyze_detects_otel_and_openinference_payloads(tmp_path):
    r = analyze(str(SAMPLES / "otel_gemini_truncated_sample.json"))
    assert r.detected_format == "otel"
    r2 = analyze(str(SAMPLES / "openinference_openai_truncated_sample.json"))
    assert r2.detected_format == "openinference"
    assert r2.summary["suspected"] == 1 and r2.summary["confirmed"] == 0


def test_analyze_reads_stdin_with_dash(monkeypatch):
    data = TRUNCATED.read_text(encoding="utf-8")
    monkeypatch.setattr(sys, "stdin", io.StringIO(data))
    monkeypatch.delattr(sys.stdin, "buffer", raising=False)
    r = analyze("-")
    assert r.summary["confirmed"] == 2


def test_analyze_accepts_baselines_and_loop_threshold():
    r = analyze(
        str(FIXTURES / "canonical" / "loop" / "loop_identical" / "trace.json"),
        loop_threshold=6,
    )
    assert r.ok
    r2 = analyze(
        str(FIXTURES / "canonical" / "loop" / "loop_identical" / "trace.json"),
        loop_threshold=3,
    )
    assert r2.summary["suspected"] == 1


def test_analyze_with_baseline_dir(tmp_path):
    drift = analyze(str(ROOT / "examples" / "tool_drift_trace.json"))
    assert drift.ok  # the run's first output is its own reference
    drift_b = analyze(
        str(ROOT / "examples" / "tool_drift_trace.json"),
        baseline_dir=str(ROOT / "examples" / "baselines"),
    )
    assert drift_b.summary["confirmed"] == 1


def test_analyze_missing_file_and_unknown_format():
    with pytest.raises(FileNotFoundError):
        analyze("no_such_trace.json")
    with pytest.raises(UnrecognizedFormatError) as excinfo:
        analyze({"hello": 1})
    assert "whyfailed formats" in str(excinfo.value)


def test_whyfailed_module_exposes_the_simple_api():
    for name in ("analyze", "check", "watch", "Report", "WhyFailedError", "UnrecognizedFormatError"):
        assert hasattr(whyfailed, name), name
    assert whyfailed.analyze is analyze


# ---------------------------------------------------------------- Report object


def test_report_properties():
    r = analyze(str(TRUNCATED))
    assert not r.ok
    assert r.summary == {"total": 2, "confirmed": 2, "suspected": 0, "unresolved": 0}
    assert [f.failure_type for f in r.confirmed] == ["truncation", "invalid_tool_args"]
    assert len(r.root_causes) == 1 and r.root_causes[0].failure_type == "invalid_tool_args"
    assert r.suspected == [] and r.unresolved == []
    assert r.findings == r.analysis.findings


def test_report_ok_on_clean_run():
    r = analyze(str(HEALTHY))
    assert r.ok
    assert r.summary["total"] == 0
    text = str(r)
    assert "clean: no findings" in text
    assert "This is not proof the answer was correct." in text


def test_report_str_markdown_json_and_jupyter():
    r = analyze(str(TRUNCATED))
    text = str(r)
    assert "2 findings: 2 confirmed, 0 suspected, 0 unresolved" in text
    assert "\033[" not in text  # no color inside a string
    md = r.to_markdown()
    assert md.startswith("# Root-cause report")
    assert r._repr_markdown_() == md
    payload = json.loads(r.to_json())
    assert payload["summary"]["confirmed"] == 2
    assert "Report(run_id=" in repr(r)


def test_report_raise_if_levels():
    r = analyze(str(TRUNCATED))
    with pytest.raises(WhyFailedError) as excinfo:
        r.raise_if()
    assert excinfo.value.report is r
    assert "2 findings" in str(excinfo.value)
    with pytest.raises(WhyFailedError):
        r.raise_if("any")
    with pytest.raises(WhyFailedError):
        r.raise_if("confirmed")
    # confirmed is the top level (any finding); a confirmed-only finding does
    # not trigger the lower levels
    assert r.raise_if("suspected") is r
    assert r.raise_if("unresolved") is r
    with pytest.raises(ValueError):
        r.raise_if("nonsense")

    clean = analyze(str(HEALTHY))
    assert clean.raise_if("confirmed") is clean


def test_report_raise_if_suspected_only():
    r = analyze(str(FIXTURES / "canonical" / "loop" / "loop_identical" / "trace.json"))
    assert r.summary["suspected"] == 1 and r.summary["confirmed"] == 0
    with pytest.raises(WhyFailedError):
        r.raise_if("confirmed")  # "confirmed" is the top level: any finding fails
    with pytest.raises(WhyFailedError):
        r.raise_if("suspected")
    assert r.raise_if("unresolved") is r


def test_check_passes_on_clean_and_raises_on_findings():
    assert check(str(HEALTHY)).ok
    with pytest.raises(WhyFailedError):
        check(str(TRUNCATED))
    with pytest.raises(WhyFailedError):
        check(str(FIXTURES / "canonical" / "loop" / "loop_identical" / "trace.json"),
              fail_on="suspected")
    result = check(str(FIXTURES / "canonical" / "loop" / "loop_identical" / "trace.json"),
                   fail_on="unresolved")
    assert result.summary["suspected"] == 1  # did not raise: nothing is unresolved


# ---------------------------------------------------------------- lazy extras / py.typed


def test_py_typed_marker_is_shipped():
    assert (Path(whyfailed.__file__).parent / "py.typed").exists()


def test_langgraph_capture_lazy_import_message(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def fake_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name.startswith("langgraph") or name.startswith("langchain_core"):
            raise ImportError(f"No module named {name!r}")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    monkeypatch.delitem(sys.modules, "whyfailed.capture", raising=False)
    monkeypatch.delitem(sys.modules, "whyfailed.capture", raising=False)
    for key in list(sys.modules):
        if key == "whyfailed.capture" or key.startswith("langgraph") or key.startswith("langchain_core"):
            monkeypatch.delitem(sys.modules, key, raising=False)
    import importlib

    watch_mod = importlib.import_module("whyfailed.watch")

    class FakeGraph:
        def invoke(self, *a, **k):
            return {}

    wrapped = watch_mod.WatchedGraph(FakeGraph())
    with pytest.raises(ImportError) as excinfo:
        wrapped._capture()
    assert "This needs the langgraph extra: pip install 'whyfailed[langgraph]'" in str(excinfo.value)


# ---------------------------------------------------------------- watch


def _langgraph_available() -> bool:
    try:
        import langgraph  # noqa: F401

        return True
    except Exception:
        return False


needs_langgraph = pytest.mark.skipif(not _langgraph_available(), reason="langgraph extra not installed")


def _make_graph():
    from langgraph.graph import END, StateGraph

    def node(state):
        return {"messages": state["messages"] + [{"role": "assistant", "content": "done"}]}

    return (
        StateGraph(dict)
        .add_node("n", node)
        .add_edge("__start__", "n")
        .add_edge("n", END)
        .compile()
    )


def _make_failing_graph():
    from langgraph.graph import END, StateGraph

    def boom(state):
        raise RuntimeError("graph exploded")

    return StateGraph(dict).add_node("boom", boom).add_edge("__start__", "boom").add_edge("boom", END).compile()


@needs_langgraph
def test_watch_invoke_records_saves_and_returns_the_graph_result(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    graph = _make_graph()
    plain = graph.invoke({"messages": [{"role": "user", "content": "hi"}]})
    wrapped = whyfailed.watch(graph)
    result = wrapped.invoke({"messages": [{"role": "user", "content": "hi"}]})
    assert result["messages"][-1]["content"] == plain["messages"][-1]["content"]
    runs = list((tmp_path / ".whyfailed" / "runs").glob("*.json"))
    assert len(runs) == 1 and wrapped.last_run_path == runs[0]
    data = json.loads(runs[0].read_text(encoding="utf-8"))
    assert data["run_id"] == str(wrapped.last_trace.run_id)
    report = wrapped.last_report()
    assert isinstance(report, Report) and report.ok
    assert report.analysis is not None


@needs_langgraph
def test_watch_ainvoke_records_and_returns_the_graph_result(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    graph = _make_graph()
    wrapped = whyfailed.watch(graph)

    async def run():
        return await wrapped.ainvoke({"messages": [{"role": "user", "content": "async"}]})

    result = asyncio.run(run())
    assert result["messages"][-1]["content"] == "done"
    assert wrapped.last_run_path is not None and wrapped.last_run_path.exists()
    assert wrapped.last_report().ok


@needs_langgraph
def test_watch_reraises_the_graph_exception_and_still_saves_a_partial_run(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    wrapped = whyfailed.watch(_make_failing_graph())
    with pytest.raises(RuntimeError, match="graph exploded"):
        wrapped.invoke({"messages": []})
    runs = list((tmp_path / ".whyfailed" / "runs").glob("*.json"))
    assert len(runs) == 1


@needs_langgraph
def test_watch_save_false_and_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    wrapped = whyfailed.watch(_make_graph(), save=False)
    wrapped.invoke({"messages": []})
    assert not (tmp_path / ".whyfailed").exists()
    assert wrapped.last_report().ok  # in-memory trace still analysable

    custom = tmp_path / "custom_runs"
    wrapped2 = whyfailed.watch(_make_graph(), dir=str(custom))
    wrapped2.invoke({"messages": []})
    assert len(list(custom.glob("*.json"))) == 1


@needs_langgraph
def test_watch_invoke_inside_a_running_loop_runs_uncaptured_with_a_warning(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    wrapped = whyfailed.watch(_make_graph())

    async def main():
        with pytest.warns(RuntimeWarning):
            return wrapped.invoke({"messages": [{"role": "user", "content": "x"}]})

    result = asyncio.run(main())
    assert result["messages"][-1]["content"] == "done"
    assert not (tmp_path / ".whyfailed").exists()  # not captured, as documented


@needs_langgraph
def test_watch_last_report_before_any_run_is_a_clear_error(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    wrapped = whyfailed.watch(_make_graph(), save=False)
    with pytest.raises(LookupError, match="no recorded run"):
        wrapped.last_report()


def test_advanced_api_stays_importable_from_original_paths():
    from whyfailed.canonical import analyze_trace, export_recorder_trace, load_trace, render_text
    from whyfailed.canonical.importers.openinference import import_openinference
    from whyfailed.canonical.importers.otel_genai import import_otel
    from whyfailed.canonical.report import AnalysisReport
    from whyfailed.events import WorkflowTrace

    assert callable(analyze_trace) and callable(load_trace) and callable(render_text)
    assert callable(export_recorder_trace) and callable(import_otel) and callable(import_openinference)
    assert AnalysisReport is not None and WorkflowTrace is not None
    assert whyfailed.canonical is importlib.import_module("whyfailed.canonical")
