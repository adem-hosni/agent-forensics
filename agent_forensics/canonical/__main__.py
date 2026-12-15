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


def _is_recorder_payload(data: dict) -> bool:
    return "llm_calls" in data and "trace_schema_version" not in data


def _load_any(path: Path) -> Trace:
    """Load a canonical trace file, or export a recorder trace on the fly."""
    data = json.loads(path.read_text(encoding="utf-8"))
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


def _cmd_import(args) -> int:
    payload = json.loads(Path(args.file).read_text(encoding="utf-8"))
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
    except (OSError, json.JSONDecodeError) as exc:
        print(f"{args.file}: {exc}", file=sys.stderr)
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agent-forensics",
        description="Deterministic post-execution forensics for LLM agent traces.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_an = sub.add_parser("analyze", help="Analyze a canonical trace file or directory.")
    p_an.add_argument("target", help="canonical trace.json, or a directory of them")
    p_an.add_argument("--format", choices=["text", "json", "md"], default="text")
    p_an.add_argument("--redact", action="store_true", help="redact secrets in the report")
    p_an.add_argument(
        "--redaction-config",
        default=None,
        help="JSON file with extra regexes: {\"extra_patterns\": [...]}",
    )
    p_an.add_argument("--baseline", default=None, help="directory of baseline traces")
    p_an.add_argument(
        "--loop-threshold", type=int, default=3, help="identical calls that make a loop"
    )
    p_an.add_argument("--out", default=None)
    p_an.add_argument(
        "--strict", action="store_true", help="exit 1 when any finding is reported"
    )
    p_an.set_defaults(func=_cmd_analyze)

    p_imp = sub.add_parser("import", help="Convert exported spans into a canonical trace.")
    p_imp.add_argument("source", choices=["otel", "openinference"])
    p_imp.add_argument("file")
    p_imp.add_argument("-o", "--out", default=None)
    p_imp.set_defaults(func=_cmd_import)

    p_val = sub.add_parser("validate", help="Validate a canonical trace.")
    p_val.add_argument("file")
    p_val.set_defaults(func=_cmd_validate)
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
