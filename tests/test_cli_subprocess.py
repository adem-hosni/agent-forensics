"""Subprocess tests: run the CLI as a user would, from outside the repo.

Every test here is skipped unless ``whyfailed`` is really installed in the
interpreter running pytest (``pip install -e .`` or ``pip install .``): the
children run with a temp directory as CWD and PYTHONPATH cleared, so they can
only work if the package is on the installed path.

``PYTHONPATH`` is only passed to the child when the parent itself needed it to
import whyfailed (a plain checkout without an install); in that case the tests
skip with an explanation instead.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _package_origin() -> Path | None:
    spec = importlib.util.find_spec("whyfailed")
    if spec is None or not spec.origin:
        return None
    return Path(spec.origin).resolve()


def _installed_package() -> bool:
    """True when the package is installed (editable or not) in this interpreter.

    A source checkout that only imports because the repo root is on sys.path is
    not an installation: the child processes would fail and the tests would be
    testing CWD import, not the installed CLI.
    """
    origin = _package_origin()
    if origin is None:
        return False
    # importlib.metadata knows distributions installed by pip (editable or not)
    from importlib import metadata

    try:
        dist = metadata.distribution("whyfailed")
    except metadata.PackageNotFoundError:
        return False
    return dist is not None


def _is_installed() -> bool:
    return _installed_package()


def _console_script() -> str | None:
    scripts = Path(sys.executable).parent
    for name in ("whyfailed", "whyfailed.exe", "whyfailed-script.py"):
        candidate = scripts / name
        if candidate.exists():
            return str(candidate)
    return shutil.which("whyfailed")


def _child_pythonpath() -> str | None:
    """PYTHONPATH the child needs to import the same package as the parent."""
    origin = _package_origin()
    if origin is None:
        return None
    if _is_installed():
        return None  # found via site-packages; do not leak the CWD repo
    # parent imports from the repo tree only because it was on sys.path
    return str(ROOT)


def _env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
    env.pop("NO_COLOR", None)
    env.pop("WHYFAILED_RUNS_DIR", None)
    env.pop("FORCE_COLOR", None)
    env["PYTHONIOENCODING"] = "utf-8"
    extra = _child_pythonpath()
    if extra:
        env["PYTHONPATH"] = extra
    return env


def _run(argv: list[str], cwd: Path, stdin: str | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        argv, cwd=str(cwd), input=stdin, capture_output=True, text=True, timeout=120, env=_env()
    )


def _cli(*args: str) -> list[str]:
    console = _console_script()
    if console and _is_installed():
        return [console, *args]
    return [sys.executable, "-m", "whyfailed", *args]


needs_install = pytest.mark.skipif(
    not _is_installed(),
    reason=(
        "whyfailed is not installed in this interpreter (install with "
        "`pip install -e .` to run the subprocess tests from outside the repo)"
    ),
)


@needs_install
def test_installed_console_script_exists():
    console = _console_script()
    assert console is not None, "no whyfailed console script next to this interpreter"
    proc = _run([console, "--version"], cwd=Path(__file__).resolve().parent)
    assert proc.returncode == 0 and proc.stdout.startswith("whyfailed ")


@needs_install
@pytest.mark.parametrize("use_module", [False, True])
def test_demo_from_a_temp_directory_outside_the_repo(tmp_path, use_module):
    if use_module:
        argv = [sys.executable, "-m", "whyfailed", "demo", "--no-color"]
    else:
        console = _console_script()
        if console is None:
            pytest.skip("no console script")
        argv = [console, "demo", "--no-color"]
    proc = _run(argv, cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    assert "ROOT CAUSES" in proc.stdout
    assert "invalid_tool_args:060c15cb1a" in proc.stdout
    assert "2 findings: 2 confirmed, 0 suspected, 0 unresolved" in proc.stdout
    assert "Now try it on your own trace: whyfailed <file>" in proc.stderr
    assert "detected:" not in proc.stderr


@needs_install
def test_module_and_console_agree(tmp_path):
    a = _run([sys.executable, "-m", "whyfailed", "demo", "--no-color"], cwd=tmp_path)
    assert a.returncode == 0, a.stderr
    console = _console_script()
    if console is None:
        pytest.skip("no console script")
    b = _run([console, "demo", "--no-color"], cwd=tmp_path)
    assert b.returncode == 0, b.stderr
    assert a.stdout == b.stdout


@needs_install
def test_demo_save_then_analyze_the_saved_file(tmp_path):
    proc = _run(_cli("demo", "truncated_tool_call", "--save"), cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    saved = tmp_path / "truncated_tool_call.json"
    assert saved.exists()
    analyzed = _run(_cli(str(saved), "--no-color"), cwd=tmp_path)
    assert analyzed.returncode == 0, analyzed.stderr
    assert "detected: canonical trace" in analyzed.stderr
    assert "2 findings: 2 confirmed" in analyzed.stdout


@needs_install
def test_demo_save_then_python_api(tmp_path):
    proc = _run(_cli("demo", "tool_loop", "--save"), cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    code = (
        "import whyfailed; r = whyfailed.analyze('tool_loop.json'); "
        "print(r.summary['suspected'], r.root_causes[0].failure_type)"
    )
    out = _run([sys.executable, "-c", code], cwd=tmp_path)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "1 loop"


@needs_install
def test_demo_no_longer_needs_the_repo_on_path(tmp_path):
    # The samples are package data: deleting the repo's examples/ would not matter.
    proc = _run(_cli("demo", "tool_output_drift", "--format", "json"), cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["summary"]["confirmed"] == 1


@needs_install
def test_stdin_pipe(tmp_path):
    sample = (ROOT / "examples" / "refund_trace.json").read_text(encoding="utf-8")
    proc = _run(_cli("-", "--no-color"), cwd=tmp_path, stdin=sample)
    assert proc.returncode == 0, proc.stderr
    assert "detected: canonical trace" in proc.stderr
    assert "invalid_tool_args:060c15cb1a" in proc.stdout


@needs_install
def test_no_args_prints_short_help(tmp_path):
    proc = _run(_cli(), cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    assert "usage:" in proc.stdout and "examples:" in proc.stdout
    assert "Traceback" not in proc.stderr


@needs_install
def test_missing_file_is_friendly_and_debug_shows_traceback(tmp_path):
    proc = _run(_cli("nope.json"), cwd=tmp_path)
    assert proc.returncode == 2
    assert "file not found" in proc.stderr and "Traceback" not in proc.stderr
    proc = _run(_cli("nope.json", "--debug"), cwd=tmp_path)
    assert proc.returncode == 2 and "Traceback" in proc.stderr


@needs_install
def test_last_after_a_saved_run_is_found(tmp_path):
    runs = tmp_path / ".whyfailed" / "runs"
    runs.mkdir(parents=True)
    run = json.loads(
        (ROOT / "fixtures" / "recordings" / "A05_truncated_response" / "run.json").read_text(
            encoding="utf-8"
        )
    )
    (runs / "abc.json").write_text(json.dumps(run), encoding="utf-8")
    proc = _run(_cli("last", "--no-color"), cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    assert "detected: LangGraph recorder run.json (abc.json)" in proc.stderr
    assert "truncation" in proc.stdout


@needs_install
def test_unknown_format_from_a_temp_dir(tmp_path):
    bad = tmp_path / "x.json"
    bad.write_text('{"not": "a trace"}', encoding="utf-8")
    proc = _run(_cli(str(bad)), cwd=tmp_path)
    assert proc.returncode == 2
    assert "unrecognized format" in proc.stderr and "whyfailed formats" in proc.stderr
    assert "Traceback" not in proc.stderr


@needs_install
def test_version_and_help(tmp_path):
    proc = _run(_cli("--version"), cwd=tmp_path)
    assert proc.returncode == 0 and proc.stdout.startswith("whyfailed ")
    for cmd in ("analyze", "last", "demo", "explain", "formats", "import", "validate", "redact"):
        h = _run(_cli(cmd, "--help"), cwd=tmp_path)
        assert h.returncode == 0 and "examples:" in h.stdout, cmd


@needs_install
def test_no_color_and_force_color_env(tmp_path):
    plain = _run(_cli("demo", "--no-color"), cwd=tmp_path)
    assert "\033[" not in plain.stdout
    env = _env()
    env["FORCE_COLOR"] = "1"
    forced = subprocess.run(
        _cli("demo", "truncated_tool_call", "--color"),
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
    )
    assert forced.returncode == 0, forced.stderr
    assert "\033[" in forced.stdout
