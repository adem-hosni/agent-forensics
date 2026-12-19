"""The ``whyfailed`` console script and ``python -m whyfailed``.

Commands
--------
``whyfailed <path>`` (shorthand for ``analyze``)
    Analyse a trace file, a directory of traces, or ``-`` (stdin). The input
    format is auto-detected (canonical trace, recorder run.json, OTel GenAI,
    OpenInference) and named on stderr.
``whyfailed analyze <path|dir|->``
    Same, explicit.
``whyfailed last``
    Analyse the most recent trace saved in ``.whyfailed/runs/``.
``whyfailed demo [name] [--list] [--save]``
    Run a bundled sample trace (no input needed).
``whyfailed explain [failure_type]``
    Plain-language explanation of each detector.
``whyfailed formats``
    The supported input formats with one example each.
``whyfailed import otel|openinference <file> [-o out.json]``
    Convert an exported span file into a canonical trace.
``whyfailed validate <file>``
    Validate a canonical trace; prints every path-based error.
``whyfailed redact <target> [-o out]``
    Write a redacted copy of a trace before sharing it.

Exit codes: 0 analysed or valid; 1 the trace is invalid, or ``--strict`` and a
finding; 2 usage error or unreadable input. User errors never print a
traceback; pass ``--debug`` to see the Python exception.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from pathlib import Path
from typing import Optional

from . import api
from .api import FORMAT_LABELS, Report, UnrecognizedFormatError
from .canonical.config import DetectorConfig, load_redaction_config
from .canonical.importers.openinference import import_openinference
from .canonical.importers.otel_genai import import_otel
from .canonical.schema import Trace, validate_trace
from .explain import UNKNOWN_FAILURE_TYPE, explain_text, list_text, resolve
from .samples import SAMPLES, sample_path, sample_names

EXIT_OK = 0
EXIT_FINDINGS = 1
EXIT_USAGE = 2

COMMANDS = (
    "analyze",
    "last",
    "demo",
    "explain",
    "formats",
    "import",
    "validate",
    "redact",
)

FLAGS_WITH_VALUE = {
    "--format",
    "-o",
    "--out",
    "--baseline",
    "--loop-threshold",
    "--redaction-config",
}
SHARED_FLAGS = {
    "--format",
    "-o",
    "--out",
    "--redact",
    "--strict",
    "--baseline",
    "--loop-threshold",
    "--no-color",
    "--debug",
    "--color",
    "--redaction-config",
}


# ------------------------------------------------------------------ helpers


def _version() -> str:
    from . import __version__

    return __version__


def _debug_enabled(argv: list[str]) -> bool:
    return "--debug" in argv


def _print_err(message: str) -> None:
    print(message, file=sys.stderr)


def _write_stdout(text: str) -> None:
    """Write UTF-8 text without the console code page mangling em dashes."""
    if not text.endswith("\n"):
        text += "\n"
    buffer = getattr(sys.stdout, "buffer", None)
    if buffer is None:
        sys.stdout.write(text)
        sys.stdout.flush()
        return
    buffer.write(text.encode("utf-8"))
    buffer.flush()


def _color_setting(args: argparse.Namespace) -> Optional[bool]:
    """None = auto (TTY), False = --no-color, True = --color."""
    if getattr(args, "no_color", False):
        return False
    if getattr(args, "color", False):
        return True
    return None


def _run_id(trace: Trace, label: str) -> str:
    """Stable content-derived title (same rule the CLI always used)."""
    import hashlib

    digest = hashlib.sha256(f"{trace.run_id}|{Path(label).as_posix()}".encode("utf-8")).hexdigest()
    return f"trace-{digest[:8]}"


def _paths_in(target: str) -> list[Path]:
    path = Path(target)
    if path.is_dir():
        paths = sorted(path.rglob("trace.json"))
        if not paths:
            paths = sorted(p for p in path.rglob("*.json") if p.name != "expected.json")
        return paths
    return [path]


def _load_baselines(directory: Optional[str]) -> list[Trace]:
    if not directory:
        return []
    if not Path(directory).is_dir():
        _print_err(f"warning: baseline skipped: {directory}: not a directory")
        return []
    out: list[Trace] = []
    for path in _paths_in(directory):
        try:
            trace, _, _ = api.load_source(str(path))
            out.append(trace)
        except (OSError, ValueError, TypeError) as exc:
            _print_err(f"warning: baseline skipped: {exc}")
    return out


def _analyze_one(
    trace: Trace,
    label: str,
    detected: str,
    *,
    config: DetectorConfig,
    baselines: list[Trace],
    emit_detected: bool,
) -> Report:
    from .canonical.report import analyze_trace

    analysis = analyze_trace(trace, config, baselines=baselines or None)
    run_id = _run_id(trace, label) if label not in ("<stdin>", "<data>") else _run_id(trace, label)
    analysis = analysis.model_copy(update={"run_id": run_id})
    if emit_detected and detected in FORMAT_LABELS:
        _print_err(f"detected: {FORMAT_LABELS[detected]}")
    return Report(analysis, detected_format=detected)


def _render(report: Report, args: argparse.Namespace) -> str:
    from .canonical.report import render

    if args.format == "json":
        return render(report.analysis, "json", redact=args.redact,
                      redaction_config=load_redaction_config(getattr(args, "redaction_config", None)))
    if args.redact:
        return _redact_text(
            report,
            args.format,
            load_redaction_config(getattr(args, "redaction_config", None)),
        )
    if args.format == "md":
        return report.to_markdown()
    return report.to_text(color=_color_setting(args))


def _redact_text(report: Report, fmt: str, redaction_config) -> str:
    from .canonical.redaction import Redactor

    redactor = Redactor(redaction_config)
    copy = report.analysis.model_copy(deep=True)
    for f in copy.findings + copy.root_causes + copy.confirmed + copy.suspected + copy.unresolved:
        for ev in f.evidence + f.contradicting_evidence:
            ev.excerpt = redactor.redact_text(ev.excerpt)
        f.explanation = redactor.redact_text(f.explanation)
        f.title = redactor.redact_text(f.title)
    copy.capture_quality.missing_data_hints = [
        redactor.redact_text(h) for h in copy.capture_quality.missing_data_hints
    ]
    if fmt == "md":
        return Report(copy).to_markdown()
    return Report(copy).to_text(color=False)


def _handle_errors(exc: BaseException, debug: bool) -> int:
    if debug:
        traceback.print_exc()
    if isinstance(exc, FileNotFoundError):
        _print_err(str(exc))
        return EXIT_USAGE
    if isinstance(exc, IsADirectoryError):
        _print_err(str(exc))
        return EXIT_USAGE
    if isinstance(exc, UnrecognizedFormatError):
        _print_err(str(exc))
        return EXIT_USAGE
    if isinstance(exc, (ValueError, OSError)):
        _print_err(str(exc))
        return EXIT_USAGE
    _print_err(f"unexpected error: {type(exc).__name__}: {exc} (re-run with --debug for the traceback)")
    return EXIT_USAGE


# ------------------------------------------------------------------ analyze


def _cmd_analyze_args(argv: list[str], debug: bool, *, emit_detected: bool = True) -> int:
    args = _parse_analyze(argv)
    config = DetectorConfig(loop_threshold=args.loop_threshold)
    baselines = _load_baselines(args.baseline)

    if args.target == "-":
        trace, detected, label = api.load_source("-")
        report = _analyze_one(trace, label, detected, config=config, baselines=baselines,
                              emit_detected=emit_detected)
        return _emit([report], args)

    paths = _paths_in(args.target)
    if not paths:
        _print_err(f"no trace files under {args.target}")
        return EXIT_USAGE
    reports: list[Report] = []
    for path in paths:
        trace, detected, label = api.load_source(str(path))
        reports.append(
            _analyze_one(trace, label, detected, config=config, baselines=baselines,
                         emit_detected=emit_detected)
        )
    return _emit(reports, args)


def _emit(reports: list[Report], args: argparse.Namespace) -> int:
    if args.format == "json" and len(reports) > 1:
        payload = {"reports": [json.loads(r.to_json()) for r in reports]}
        text = json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=False) + "\n"
        if args.redact:
            from .canonical.redaction import redact_json

            text = redact_json(
                text, load_redaction_config(getattr(args, "redaction_config", None))
            )
    else:
        text = "\n".join(_render(r, args) for r in reports)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    else:
        _write_stdout(text)
    total = sum(len(r.findings) for r in reports)
    if args.strict and total:
        return EXIT_FINDINGS
    return EXIT_OK


def _cmd_last(argv: list[str], debug: bool) -> int:
    from .watch import latest_run

    args = _parse_last(argv)
    # Do not mutate the process environment here: --runs-dir is a per-call
    # choice. (WHYFAILED_RUNS_DIR is honoured when set by the user's shell.)
    latest = latest_run(args.runs_dir)
    if latest is None:
        where = args.runs_dir or ".whyfailed/runs/"
        _print_err(
            f"no saved runs under {where} yet. "
            "Record one with whyfailed.watch(graph) (pip install 'whyfailed[langgraph]'), "
            "or analyze a trace file directly: whyfailed <file>"
        )
        return EXIT_USAGE
    # The saved run is a recorder JSON: print the detected line once, then analyze.
    _print_err(f"detected: {FORMAT_LABELS['recorder']} ({latest.name})")
    analyze_argv = [str(latest)] + _passthrough(argv)
    return _cmd_analyze_args(analyze_argv, debug, emit_detected=False)


def _passthrough(argv: list[str]) -> list[str]:
    out: list[str] = []
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg == "--runs-dir":
            i += 2
            continue
        if arg.startswith("--runs-dir="):
            i += 1
            continue
        out.append(arg)
        i += 1
    return out


def _cmd_demo(argv: list[str], debug: bool) -> int:
    args = _parse_demo(argv)
    if args.list:
        print("Bundled sample traces (no file needed):")
        for name in sample_names():
            print(f"  {name:<20} {SAMPLES[name]}")
        print()
        print("Run one with:  whyfailed demo <name>   (default: truncated_tool_call)")
        print("Save it to the current directory with:  whyfailed demo <name> --save")
        return EXIT_OK
    name = args.name or "truncated_tool_call"
    if name not in SAMPLES:
        _print_err(
            f"unknown sample {name!r}. Available: {', '.join(sample_names())} "
            "(see `whyfailed demo --list`)"
        )
        return EXIT_USAGE
    path = sample_path(name)
    if args.save:
        dest = Path.cwd() / f"{name}.json"
        dest.write_bytes(path.read_bytes())
        print(f"saved {dest}")
        if not args.run:
            return EXIT_OK
    emit_args = _parse_analyze(
        [str(path)]
        + (["--format", args.format] if args.format else [])
        + (["-o", args.out] if args.out else [])
        + (["--redact"] if args.redact else [])
        + (["--no-color"] if args.no_color else [])
        + (["--color"] if args.color else [])
        + (["--strict"] if args.strict else [])
        + (["--loop-threshold", str(args.loop_threshold)] if args.loop_threshold is not None else [])
    )
    emit_args.format = args.format or "text"
    code = _emit([_demo_report(path, emit_args)], emit_args)
    _print_err("Now try it on your own trace: whyfailed <file>")
    return code


def _demo_report(path: Path, args: argparse.Namespace) -> Report:
    trace, detected, label = api.load_source(str(path))
    return _analyze_one(
        trace, label, detected, config=DetectorConfig(), baselines=[], emit_detected=False
    )


def _cmd_explain(argv: list[str], debug: bool) -> int:
    args = _parse_simple(argv, "explain")
    if args.name is None:
        print(list_text())
        return EXIT_OK
    key = resolve(args.name)
    if key is None:
        hint = UNKNOWN_FAILURE_TYPE.get(args.name.strip().lower())
        extra = f" ({hint})" if hint else ""
        _print_err(
            f"unknown failure type {args.name!r}{extra}. "
            "Use one of: " + ", ".join(sorted(explain_text(n).splitlines()[0] for n in (
                "empty_response", "truncation", "invalid_tool_args", "loop",
                "tool_output_drift", "empty_tool_output", "premature_termination",
            )))
        )
        return EXIT_USAGE
    print(explain_text(key))
    return EXIT_OK


def _cmd_formats(argv: list[str], debug: bool) -> int:
    _parse_simple(argv, "formats")
    print(FORMATS_TEXT)
    return EXIT_OK


FORMATS_TEXT = """\
Supported input formats (auto-detected; `whyfailed <file>` does not need `import`):

  canonical trace     a trace_schema_version "1" JSON file (from `whyfailed import`, `export_recorder_trace`, or hand-written)
      whyfailed analyze trace.json

  LangGraph recorder  the JSON written by LangGraphCapture.export_json() or whyfailed.watch()
      whyfailed analyze run.json

  OTel GenAI spans    an OTLP/JSON export (resourceSpans) or a span list with gen_ai.* attributes
      whyfailed import otel spans.json -o trace.json     (or: whyfailed spans.json)

  OpenInference spans a JSON list of spans with llm.* attributes (Arize OpenInference)
      whyfailed import openinference spans.json -o trace.json   (or: whyfailed spans.json)

stdin:  cat trace.json | whyfailed -       or   whyfailed analyze -
Hand-built canonical traces: see docs/trace-format.md.  Validate one with: whyfailed validate trace.json
"""


def _cmd_import(argv: list[str], debug: bool) -> int:
    args = _parse_import(argv)
    try:
        raw = Path(args.file).read_text(encoding="utf-8")
    except FileNotFoundError:
        _print_err(f"{args.file}: file not found")
        return EXIT_USAGE
    except IsADirectoryError:
        _print_err(f"{args.file}: is a directory, expected a span export file")
        return EXIT_USAGE
    except (OSError, UnicodeDecodeError) as exc:
        _print_err(f"{args.file}: cannot read file ({exc})")
        return EXIT_USAGE
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        _print_err(f"{args.file}: not valid JSON ({api._describe_json_error(exc)})")
        return EXIT_USAGE
    trace = import_otel(payload) if args.source == "otel" else import_openinference(payload)
    text = trace.canonical_json()
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    else:
        _write_stdout(text)
    return EXIT_OK


def _cmd_validate(argv: list[str], debug: bool) -> int:
    args = _parse_simple(argv, "validate", positional="file")
    try:
        data = json.loads(Path(args.file).read_text(encoding="utf-8"))
    except FileNotFoundError:
        _print_err(f"{args.file}: file not found")
        return EXIT_USAGE
    except (OSError, UnicodeDecodeError) as exc:
        _print_err(f"{args.file}: cannot read file ({exc})")
        return EXIT_USAGE
    except json.JSONDecodeError as exc:
        _print_err(f"{args.file}: not valid JSON ({api._describe_json_error(exc)})")
        return EXIT_USAGE
    fmt = api.detect_format(data)
    if fmt == "recorder":
        _print_err(
            f"{args.file}: this is a recorder trace (llm_calls), not a canonical trace; "
            "`whyfailed analyze` exports it on the fly, or use export_recorder_trace to write trace.json"
        )
        return EXIT_USAGE
    if fmt in ("otel", "openinference"):
        _print_err(
            f"{args.file}: this is {FORMAT_LABELS[fmt]} data, not a canonical trace; "
            f"`whyfailed analyze` imports it on the fly, or run `whyfailed import "
            f"{'otel' if fmt == 'otel' else 'openinference'} {args.file} -o trace.json`"
        )
        return EXIT_USAGE
    errors = validate_trace(data)
    if not errors:
        trace = Trace.model_validate(data)
        print(f"{args.file}: ok ({len(trace.steps)} steps, schema {trace.trace_schema_version})")
        return EXIT_OK
    for error in errors:
        _print_err(f"{error.path}: {error.message}")
    return EXIT_FINDINGS


def _cmd_redact(argv: list[str], debug: bool) -> int:
    from .canonical.redaction import redact_trace

    args = _parse_redact(argv)
    redaction_config = load_redaction_config(args.redaction_config)
    target = Path(args.target)
    if target.is_dir():
        paths = _paths_in(target)
        if not paths:
            paths = sorted(
                p for p in target.rglob("*.json") if p.name not in ("expected.json", "MANIFEST.json")
            )
    else:
        paths = [target]
    if not paths:
        _print_err(f"no trace files under {args.target}")
        return EXIT_USAGE
    traces = []
    for path in paths:
        trace, _, _ = api.load_source(str(path))
        traces.append(trace)
    if args.out is None:
        if len(traces) != 1:
            _print_err(
                f"{len(traces)} traces under {args.target}; pass -o DIR to write redacted copies"
            )
            return EXIT_USAGE
        _write_stdout(redact_trace(traces[0], redaction_config).canonical_json().rstrip("\n"))
        return EXIT_OK
    directory_mode = (
        args.out.endswith(("/", "\\"))
        or len(traces) > 1
        or (Path(args.out).exists() and Path(args.out).is_dir())
    )
    if directory_mode:
        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        for path, trace in zip(paths, traces):
            redacted = redact_trace(trace, redaction_config)
            dest = out_dir / f"{path.parent.name}.trace.json"
            dest.write_text(redacted.canonical_json(), encoding="utf-8")
            print(f"{path} -> {dest}")
        return EXIT_OK
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(redact_trace(traces[0], redaction_config).canonical_json(), encoding="utf-8")
    print(f"{paths[0]} -> {out_path}")
    return EXIT_OK


# ------------------------------------------------------------------ argument parsers


def _add_analyze_options(p: argparse.ArgumentParser) -> None:
    p.add_argument("--format", choices=["text", "json", "md"], default="text",
                   help="report format (default: text)")
    p.add_argument("--redact", action="store_true",
                   help="redact secrets (emails, keys, tokens) in the report")
    p.add_argument("--redaction-config", default=None,
                   help="JSON file with extra regexes: {\"extra_patterns\": [...]}")
    p.add_argument("--baseline", default=None,
                   help="directory of baseline traces to compare tool outputs against")
    p.add_argument("--loop-threshold", type=int, default=3,
                   help="identical consecutive tool calls that make a loop (default: 3)")
    p.add_argument("-o", "--out", default=None, help="write the report to this file")
    p.add_argument("--strict", action="store_true", help="exit 1 when any finding is reported")
    p.add_argument("--no-color", action="store_true",
                   help="never color status labels (also: NO_COLOR env var, non-TTY stdout)")
    p.add_argument("--color", action="store_true", help="force color on a TTY (testing)")
    p.add_argument("--debug", action="store_true", help="show Python tracebacks for errors")


def _parse_analyze(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="whyfailed analyze", add_help=True)
    _add_analyze_options(p)
    p.add_argument("target", help="trace file, directory, or - for stdin")
    return p.parse_args(argv)


def _parse_last(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="whyfailed last", add_help=True)
    _add_analyze_options(p)
    p.add_argument("--runs-dir", default=None, help="directory with saved runs (default: .whyfailed/runs)")
    return p.parse_args(argv)


def _parse_demo(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="whyfailed demo", add_help=True)
    p.add_argument("name", nargs="?", default=None, help="sample name (default: truncated_tool_call)")
    p.add_argument("--list", action="store_true", help="list the bundled samples")
    p.add_argument("--save", action="store_true", help="write the sample trace to the current directory")
    p.add_argument("--run", action="store_true", help="with --save: also analyze after saving")
    p.add_argument("--format", choices=["text", "json", "md"], default="text")
    p.add_argument("--redact", action="store_true")
    p.add_argument("-o", "--out", default=None)
    p.add_argument("--strict", action="store_true")
    p.add_argument("--loop-threshold", type=int, default=None)
    p.add_argument("--no-color", action="store_true")
    p.add_argument("--color", action="store_true")
    p.add_argument("--debug", action="store_true")
    return p.parse_args(argv)


def _parse_simple(argv: list[str], prog: str, positional: Optional[str] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog=f"whyfailed {prog}", add_help=True)
    p.add_argument("--debug", action="store_true")
    if positional:
        p.add_argument(positional, help=f"{positional} to check")
    else:
        p.add_argument("name", nargs="?", default=None)
    return p.parse_args(argv)


def _parse_import(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="whyfailed import", add_help=True)
    p.add_argument("--debug", action="store_true")
    p.add_argument("source", choices=["otel", "openinference"])
    p.add_argument("file", help="exported span file (JSON)")
    p.add_argument("-o", "--out", default=None, help="output trace file (default: stdout)")
    return p.parse_args(argv)


def _parse_redact(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="whyfailed redact", add_help=True)
    p.add_argument("--debug", action="store_true")
    p.add_argument("target", help="canonical trace.json, a recorder run.json, or a directory")
    p.add_argument("-o", "--out", default=None,
                   help="output file (single trace) or directory (one <name>.trace.json per trace)")
    p.add_argument("--redaction-config", default=None,
                   help="JSON file with extra regexes: {\"extra_patterns\": [...]}")
    return p.parse_args(argv)


# ------------------------------------------------------------------ help texts

HELP = """\
whyfailed — debug failed AI agent runs. Deterministic root-cause analysis for
LangGraph, OpenTelemetry and OpenInference traces. No LLM calls. Offline.

usage:
  whyfailed <path>                       analyze a trace (file, directory, or - for stdin)
  whyfailed analyze <path|dir|-> [...]   same, explicit (--format md|json, --baseline, --strict)
  whyfailed last                         analyze the most recent saved run (.whyfailed/runs/)
  whyfailed demo [name] [--list] [--save] run a bundled sample trace
  whyfailed explain [failure_type]       what each detector checks
  whyfailed formats                      supported input formats, one example each
  whyfailed import otel|openinference <file> [-o out.json]
  whyfailed validate <file>              validate a canonical trace
  whyfailed redact <target> [-o out]     write a redacted copy of a trace
  whyfailed --version                    print the version
  whyfailed --help                       this screen; --help on a command for its options

examples:
  whyfailed demo
  whyfailed my_trace.json
  whyfailed trace.json --format md --strict
  whyfailed explain truncation

exit codes: 0 analysed or valid; 1 invalid trace, or --strict found something;
2 usage error or unreadable input.  Add --debug to any command to see Python
tracebacks for errors.
Docs: https://github.com/adem-hosni/whyfailed/tree/main/docs
"""

SUBCOMMAND_HELP = {
    "analyze": """\
usage: whyfailed analyze TARGET [options]
       whyfailed TARGET [options]          (shorthand)

Analyze a canonical trace, a recorder run.json, OTel GenAI or OpenInference
spans (auto-detected), or every trace.json under a directory. TARGET may be
"-" to read from stdin. The detected format is printed to stderr.

options:
  --format text|md|json     report format (default: text)
  --baseline DIR            known-good traces for tool_output_drift
  --loop-threshold N        consecutive equivalent tool calls that make a loop (default: 3)
  --strict                  exit 1 when any finding is reported
  -o, --out FILE            write the report to a file
  --redact                  redact secrets in the report (stable placeholders)
  --redaction-config FILE   extra regexes: {"extra_patterns": [...]}
  --no-color                never color status labels (also: NO_COLOR, non-TTY stdout)
  --debug                   show Python tracebacks for errors
  --version                 print the version

examples:
  whyfailed analyze my_trace.json
  whyfailed analyze traces/ --strict --format json -o report.json
  cat run.json | whyfailed analyze -
""",
    "last": """\
usage: whyfailed last [options]

Analyze the most recent trace saved in .whyfailed/runs/ (written by
whyfailed.watch(graph)). Options are the same as `whyfailed analyze`.

examples:
  whyfailed last
  whyfailed last --format md
""",
    "demo": """\
usage: whyfailed demo [name] [--list] [--save]

Run a bundled sample trace (no input file needed) and print the real report.

samples:
  truncated_tool_call   (default) truncated refund tool call
  tool_output_drift     silent tool-output shape change
  tool_loop             the same tool called four times with no progress

options:
  --list         list the samples
  --save         write the sample trace to the current directory
  --run          with --save, also analyze after saving
  --format md|json, -o FILE, --redact, --strict, --no-color   as for analyze

examples:
  whyfailed demo
  whyfailed demo tool_loop
  whyfailed demo tool_output_drift --save
""",
    "explain": """\
usage: whyfailed explain [failure_type]

Print what a detector checks, when it fires, when it does not and which
recorded data it needs. Without a name, list every detector.

failure types: empty_response, truncation, invalid_tool_args, loop,
  tool_output_drift, empty_tool_output, premature_termination

examples:
  whyfailed explain
  whyfailed explain truncation
""",
    "formats": """\
usage: whyfailed formats

List the supported input formats (canonical trace, LangGraph recorder run.json,
OTel GenAI spans, OpenInference spans) with one example each.

examples:
  whyfailed formats
""",
    "import": """\
usage: whyfailed import otel|openinference FILE [-o OUT]

Convert an exported span file (OTel GenAI or OpenInference JSON) into a
canonical trace. Imported steps are parsed_only, so findings on them are
suspected. (`whyfailed FILE` does this automatically; `import` is explicit.)

examples:
  whyfailed import otel spans.json -o trace.json
  whyfailed import openinference spans.json -o trace.json
""",
    "validate": """\
usage: whyfailed validate FILE

Validate a canonical trace against schema version 1 and print every path-based
error. Exit 0 valid, 1 invalid, 2 unreadable.

examples:
  whyfailed validate trace.json
""",
    "redact": """\
usage: whyfailed redact TARGET [-o OUT] [--redaction-config FILE]

Write a redacted copy of a trace (emails, keys, tokens -> stable placeholders).
The input file is never modified. Review the copy for names and ids by hand.

examples:
  whyfailed redact trace.json -o trace.redacted.json
  whyfailed redact fixtures/canonical -o redacted_dir/
""",
}

EXAMPLES = """\
examples:
  whyfailed demo
  whyfailed examples/refund_trace.json
  whyfailed analyze trace.json --format md --baseline baselines/
  whyfailed import otel spans.json -o trace.json
  whyfailed validate trace.json

exit codes: 0 analysed; 1 the trace is invalid, or --strict found something;
2 usage error or unreadable input.
"""


# ------------------------------------------------------------------ dispatch


def _short_help() -> int:
    print(HELP)
    return EXIT_OK


def _help_for(command: str) -> int:
    sys.stdout.write(SUBCOMMAND_HELP[command])
    if not SUBCOMMAND_HELP[command].endswith("\n"):
        sys.stdout.write("\n")
    return EXIT_OK


def _dispatch(argv: list[str]) -> int:
    if not argv:
        return _short_help()
    first = argv[0]
    if first in ("-h", "--help", "help"):
        print(HELP)
        return EXIT_OK
    if first in ("--version", "-V"):
        print(f"whyfailed {_version()}")
        return EXIT_OK
    if first in SUBCOMMAND_HELP and any(a in ("-h", "--help") for a in argv[1:]):
        return _help_for(first)
    debug = _debug_enabled(argv[1:])
    rest = argv[1:]
    try:
        if first == "analyze":
            return _cmd_analyze_args(rest, debug)
        if first == "last":
            return _cmd_last(rest, debug)
        if first == "demo":
            return _cmd_demo(rest, debug)
        if first == "explain":
            return _cmd_explain(rest, debug)
        if first == "formats":
            return _cmd_formats(rest, debug)
        if first == "import":
            return _cmd_import(rest, debug)
        if first == "validate":
            return _cmd_validate(rest, debug)
        if first == "redact":
            return _cmd_redact(rest, debug)
        # Shorthand: whyfailed <path> (file, directory, or - for stdin)
        if first.startswith("-") and first != "-":
            _print_err(f"unknown option {first!r}. Run `whyfailed --help`.")
            return EXIT_USAGE
        return _cmd_analyze_args(argv, debug)
    except UnrecognizedFormatError as exc:
        _print_err(str(exc))
        return EXIT_USAGE
    except (FileNotFoundError, IsADirectoryError, ValueError, OSError) as exc:
        return _handle_errors(exc, debug)
    except KeyboardInterrupt:
        _print_err("interrupted")
        return 130
    except Exception as exc:  # pragma: no cover - defensive
        return _handle_errors(exc, debug)


def main(argv: Optional[list[str]] = None) -> int:
    """Console entry point: ``whyfailed`` (also ``python -m whyfailed``)."""
    return _dispatch(list(sys.argv[1:] if argv is None else argv))


if __name__ == "__main__":
    sys.exit(main())
