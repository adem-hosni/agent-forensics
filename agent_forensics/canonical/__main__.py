"""``python -m agent_forensics.canonical`` / ``agent-forensics`` console script.

Commands
--------
``analyze <file|dir> [--format text|json|md] [--redact] [--baseline DIR] [--loop-threshold N]``
    Analyse canonical traces (a ``trace.json`` or any ``*.json`` in a directory)
    with the deterministic detectors and print a report.
``import otel|openinference <file> -o out.json``
    Convert an exported span file into a canonical trace.
``validate <file>``
    Validate a canonical trace; prints every path-based error.

Nothing here touches the network and nothing mutates the input files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Optional

from .config import DetectorConfig, load_redaction_config
from .findings import Status
from .importers.otel_genai import import_otel
from .importers.openinference import import_openinference
from .recorder_export import export_recorder_trace
from .report import AnalysisReport, analyze_trace, render
from .schema import Trace, load_trace, validate_trace

EXIT_OK = 0
EXIT_FINDINGS = 1
EXIT_USAGE = 2


# ------------------------------------------------------------------ input


def _describe_json_error(exc: json.JSONDecodeError) -> str:
    """Readable one-liner for a JSON parse failure (no byte-offset noise)."""
    message = exc.msg
    if message.startswith("Expecting value") and exc.pos == 0:
        return "file is empty or does not start with a JSON value"
    return f"{message} (line {exc.lineno}, column {exc.colno})"


def _is_recorder_payload(data: dict) -> bool:
    return "llm_calls" in data and "trace_schema_version" not in data


def _load_any(path: Path) -> Trace:
    """Load a canonical trace file, or export a recorder trace on the fly."""
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise ValueError(f"{path}: file not found") from None
    except IsADirectoryError:
        raise ValueError(f"{path}: is a directory, expected a trace file") from None
    except PermissionError:
        raise ValueError(f"{path}: permission denied") from None
    except UnicodeDecodeError:
        raise ValueError(f"{path}: not a UTF-8 text file") from None
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"{path}: not valid JSON ({_describe_json_error(exc)})"
        ) from None
    if isinstance(data, dict) and _is_recorder_payload(data):
        return export_recorder_trace(data)
    errors = validate_trace(data)
    if errors:
        rendered = "; ".join(f"{e.path}: {e.message}" for e in errors)
        raise ValueError(f"{path}: invalid canonical trace: {rendered}")
    return Trace.model_validate(data)


def _trace_paths(target: Path) -> list[Path]:
    if target.is_dir():
        paths = sorted(target.rglob("trace.json"))
        if not paths:
            paths = sorted(
                p for p in target.rglob("*.json") if p.name != "expected.json"
            )
        return paths
    return [target]


def _redact_trace_paths(target: Path) -> list[Path]:
    """One trace file, or every trace under a directory (single files allowed)."""
    if target.is_dir():
        paths = _trace_paths(target)
        if paths:
            return paths
        return sorted(
            p for p in target.rglob("*.json") if p.name not in ("expected.json", "MANIFEST.json")
        )
    return [target]


def _baselines(directory: Optional[str]) -> list[Trace]:
    if not directory:
        return []
    out: list[Trace] = []
    for path in _trace_paths(Path(directory)):
        try:
            out.append(_load_any(path))
        except ValueError as exc:  # a bad baseline must not stop the analysis
            print(f"warning: baseline skipped: {exc}", file=sys.stderr)
    return out


# ------------------------------------------------------------------ helpers


def _write_stdout(text: str) -> None:
    """Write UTF-8 text without the console code page mangling em dashes.

    ``sys.stdout`` may be redirected (tests) and then has no ``buffer``; in that
    case the text goes through the stream as is.
    """
    if not text.endswith("\n"):
        text += "\n"
    buffer = getattr(sys.stdout, "buffer", None)
    if buffer is None:
        sys.stdout.write(text)
        sys.stdout.flush()
        return
    buffer.write(text.encode("utf-8"))
    buffer.flush()


def run_id_for(trace: Trace, path: Path) -> str:
    """Stable, content-derived run id (no timestamps, no random ids in output).

    The run id printed in a report is a digest of the run's own id and of the
    file it was read from, so the same input always prints the same title.
    """
    digest = hashlib.sha256(f"{trace.run_id}|{path.as_posix()}".encode("utf-8")).hexdigest()
    return f"trace-{digest[:8]}"


def _report_view(trace: Trace, path: Path, report: AnalysisReport) -> AnalysisReport:
    return report.model_copy(update={"run_id": run_id_for(trace, path)})


def cli_analysis_report(
    trace: Trace, path: Path, config: Optional[DetectorConfig] = None,
    baselines: Optional[list[Trace]] = None,
) -> AnalysisReport:
    """The report exactly as ``analyze`` prints it (stable id, same findings)."""
    return _report_view(trace, path, analyze_trace(trace, config, baselines=baselines))


# ------------------------------------------------------------------ commands


def _cmd_analyze(args) -> int:
    config = DetectorConfig(loop_threshold=args.loop_threshold)
    redaction_config = load_redaction_config(args.redaction_config)
    baselines = _baselines(args.baseline)
    paths = _trace_paths(Path(args.target))
    if not paths:
        print(f"no trace files under {args.target}", file=sys.stderr)
        return EXIT_USAGE

    reports: list[AnalysisReport] = []
    for path in paths:
        trace = _load_any(path)
        reports.append(cli_analysis_report(trace, path, config, baselines))

    if args.format == "json" and len(reports) > 1:
        payload = {"reports": [json.loads(r.canonical_json()) for r in reports]}
        text = json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=False) + "\n"
        if args.redact:
            from .redaction import redact_json

            text = redact_json(text, redaction_config)
    else:
        text = "\n".join(
            render(r, args.format, redact=args.redact, redaction_config=redaction_config)
            for r in reports
        )
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    else:
        _write_stdout(text)

    total = sum(len(r.findings) for r in reports)
    if args.strict and total:
        return EXIT_FINDINGS
    return EXIT_OK


def _cmd_redact(args) -> int:
    from .redaction import redact_trace

    redaction_config = load_redaction_config(args.redaction_config)
    paths = _redact_trace_paths(Path(args.target))
    if not paths:
        print(f"no trace files under {args.target}", file=sys.stderr)
        return EXIT_USAGE
    traces = [_load_any(path) for path in paths]
    if args.out is None:
        if len(traces) != 1:
            print(
                f"{len(traces)} traces under {args.target}; pass -o DIR to write redacted copies",
                file=sys.stderr,
            )
            return EXIT_USAGE
        _write_stdout(redact_trace(traces[0], redaction_config).canonical_json().rstrip("\n"))
        return EXIT_OK
    # -o DIR (an existing directory, a trailing slash, or a multi-trace target)
    # writes one <name>.trace.json per trace; -o FILE writes a single trace.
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


def _cmd_import(args) -> int:
    path = Path(args.file)
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise ValueError(f"{path}: file not found") from None
    except IsADirectoryError:
        raise ValueError(f"{path}: is a directory, expected a span export file") from None
    except (OSError, UnicodeDecodeError) as exc:
        raise ValueError(f"{path}: cannot read file ({exc})") from None
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"{path}: not valid JSON ({_describe_json_error(exc)})"
        ) from None
    if args.source == "otel":
        trace = import_otel(payload)
    else:
        trace = import_openinference(payload)
    text = trace.canonical_json()
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    else:
        _write_stdout(text)
    return EXIT_OK


def _cmd_validate(args) -> int:
    try:
        data = json.loads(Path(args.file).read_text(encoding="utf-8"))
    except FileNotFoundError:
        print(f"{args.file}: file not found", file=sys.stderr)
        return EXIT_USAGE
    except (OSError, UnicodeDecodeError) as exc:
        print(f"{args.file}: cannot read file ({exc})", file=sys.stderr)
        return EXIT_USAGE
    except json.JSONDecodeError as exc:
        print(
            f"{args.file}: not valid JSON ({_describe_json_error(exc)})",
            file=sys.stderr,
        )
        return EXIT_USAGE
    if isinstance(data, dict) and _is_recorder_payload(data):
        print(
            f"{args.file}: this is a recorder trace (llm_calls), not a canonical trace; "
            "`analyze` exports it on the fly, or use export_recorder_trace to write trace.json",
            file=sys.stderr,
        )
        return EXIT_USAGE
    errors = validate_trace(data)
    if not errors:
        trace = Trace.model_validate(data)
        print(f"{args.file}: ok ({len(trace.steps)} steps, schema {trace.trace_schema_version})")
        return EXIT_OK
    for error in errors:
        print(f"{error.path}: {error.message}", file=sys.stderr)
    return EXIT_FINDINGS


# ------------------------------------------------------------------ entry


EXAMPLES = """\
examples:
  agent-forensics analyze examples/refund_trace.json
  agent-forensics analyze trace.json --format md --baseline baselines/
  agent-forensics analyze trace.json --redact
  agent-forensics redact trace.json -o trace.redacted.json
  agent-forensics import otel spans.json -o trace.json
  agent-forensics import openinference spans.json -o trace.json
  agent-forensics validate trace.json

exit codes: 0 analysed; 1 the trace is invalid, or --strict found something;
2 usage error or unreadable input.  Docs: docs/index.md
"""


def _version() -> str:
    from . import __version__

    return __version__


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agent-forensics",
        description=(
            "Deterministic, offline root-cause analysis for LLM agent traces: "
            "canonical traces, LangGraph recordings, OpenTelemetry GenAI and "
            "OpenInference spans. No API keys, no network, no LLM calls."
        ),
        epilog=EXAMPLES,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {_version()}"
    )
    sub = parser.add_subparsers(dest="command", required=True, metavar="{analyze,import,validate,redact}")

    p_an = sub.add_parser(
        "analyze",
        help="Analyze a canonical trace file or directory.",
        description=(
            "Run the seven deterministic canonical detectors on a canonical "
            "trace (trace_schema_version 1), a raw recorder run.json, or every "
            "trace.json under a directory. No network, no LLM calls."
        ),
        epilog=(
            "examples:\n"
            "  agent-forensics analyze examples/refund_trace.json\n"
            "  agent-forensics analyze examples/tool_drift_trace.json --baseline examples/baselines\n"
            "  agent-forensics analyze trace.json --format md --redact\n"
            "  agent-forensics analyze trace.json --strict    # exit 1 on any finding\n"
            "  agent-forensics analyze fixtures/canonical -o report.json --format json"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p_an.add_argument("target", help="canonical trace.json, or a directory of them")
    p_an.add_argument(
        "--format",
        choices=["text", "json", "md"],
        default="text",
        help="report format (default: text)",
    )
    p_an.add_argument(
        "--redact",
        action="store_true",
        help="redact secrets (emails, keys, tokens) in the report",
    )
    p_an.add_argument(
        "--redaction-config",
        default=None,
        help="JSON file with extra regexes: {\"extra_patterns\": [...]}",
    )
    p_an.add_argument(
        "--baseline",
        default=None,
        help="directory of baseline traces to compare tool outputs against",
    )
    p_an.add_argument(
        "--loop-threshold",
        type=int,
        default=3,
        help="identical consecutive tool calls that make a loop (default: 3)",
    )
    p_an.add_argument("-o", "--out", default=None, help="write the report to this file")
    p_an.add_argument(
        "--strict", action="store_true", help="exit 1 when any finding is reported"
    )
    p_an.set_defaults(func=_cmd_analyze)

    p_imp = sub.add_parser(
        "import",
        help="Convert exported spans into a canonical trace.",
        description=(
            "Convert an exported span file (OTel GenAI or OpenInference JSON) "
            "into a canonical trace. Imported steps are marked parsed_only, so "
            "findings on them are at most suspected."
        ),
        epilog=(
            "examples:\n"
            "  agent-forensics import otel spans.json -o trace.json\n"
            "  agent-forensics import openinference spans.json -o trace.json\n"
            "  agent-forensics analyze trace.json"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p_imp.add_argument("source", choices=["otel", "openinference"])
    p_imp.add_argument("file", help="exported span file (JSON)")
    p_imp.add_argument("-o", "--out", default=None, help="output trace file (default: stdout)")
    p_imp.set_defaults(func=_cmd_import)

    p_val = sub.add_parser(
        "validate",
        help="Validate a canonical trace.",
        description=(
            "Validate a canonical trace against schema version 1 and print "
            "every path-based error. Exit 0 valid, 1 invalid, 2 unreadable."
        ),
        epilog=(
            "examples:\n"
            "  agent-forensics validate examples/refund_trace.json\n"
            "  agent-forensics validate trace.json"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p_val.add_argument("file", help="canonical trace.json")
    p_val.set_defaults(func=_cmd_validate)

    p_red = sub.add_parser(
        "redact",
        help="Write a redacted copy of a trace (secrets -> placeholders) before sharing it.",
        description=(
            "Redact secret-shaped strings (emails, API keys, bearer tokens, JWTs, "
            "long hex/base64 blobs, ...) in a canonical trace or recorder run.json. "
            "The input file is never modified. Review the result by hand for "
            "domain data (names, order ids); --redact only knows generic patterns."
        ),
        epilog=(
            "examples:\n"
            "  agent-forensics redact trace.json -o trace.redacted.json\n"
            "  agent-forensics redact trace.json > trace.redacted.json\n"
            "  agent-forensics redact fixtures/canonical -o redacted_dir/"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p_red.add_argument("target", help="canonical trace.json, a recorder run.json, or a directory")
    p_red.add_argument("-o", "--out", default=None,
                       help="output file (single trace) or directory (one <name>.trace.json per trace)")
    p_red.add_argument(
        "--redaction-config",
        default=None,
        help="JSON file with extra regexes: {\"extra_patterns\": [...]}",
    )
    p_red.set_defaults(func=_cmd_redact)
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return EXIT_USAGE


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "EXIT_FINDINGS",
    "EXIT_OK",
    "EXIT_USAGE",
    "Status",
    "build_parser",
    "cli_analysis_report",
    "main",
    "run_id_for",
]
