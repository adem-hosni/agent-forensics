"""The simple Python API and all input-format handling.

``whyfailed.analyze(source, **options) -> Report`` is the one-line entry point.
``source`` may be a path (``str`` / ``Path``), a JSON string, a ``dict``, a
canonical :class:`~whyfailed.canonical.schema.Trace`, a recorder
:class:`~whyfailed.events.WorkflowTrace` (or its dict), or an OTel GenAI /
OpenInference span payload. The format is auto-detected with the same rules the
CLI uses, so a file, stdin and a Python object go through one code path.

The lower-level functions (``load_trace``, ``analyze_trace``,
``export_recorder_trace``, ``import_otel``, ``import_openinference``) stay
importable from their existing modules; this module only adds the convenience
layer on top.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Literal, Optional, Union

from .canonical.config import DetectorConfig
from .canonical.findings import Finding, Status
from .canonical.importers.openinference import import_openinference
from .canonical.importers.otel_genai import import_otel
from .canonical.recorder_export import export_recorder_trace
from .canonical.report import AnalysisReport, analyze_trace, render_markdown, render_text
from .canonical.schema import Trace, validate_trace

InputFormat = Literal["canonical", "recorder", "otel", "openinference", "unknown"]

FORMAT_LABELS: dict[str, str] = {
    "canonical": "canonical trace",
    "recorder": "LangGraph recorder run.json",
    "otel": "OTel GenAI spans",
    "openinference": "OpenInference spans",
}

SUPPORTED_FORMATS = tuple(FORMAT_LABELS)


class WhyFailedError(Exception):
    """Raised by :meth:`Report.raise_if` and :func:`check` when findings exist."""

    def __init__(self, message: str, report: Optional["Report"] = None) -> None:
        super().__init__(message)
        self.report = report


class UnrecognizedFormatError(ValueError):
    """The input JSON is none of the supported formats."""

    def __init__(self, what: str, detail: str = "") -> None:
        self.what = what
        self.detail = detail
        message = (
            f"{what}: unrecognized format. Tried: canonical trace (trace_schema_version: \"1\"), "
            "LangGraph recorder run.json (llm_calls), OTel GenAI spans (gen_ai.* attributes), "
            "OpenInference spans (llm.* attributes). "
            f"Supported formats: {', '.join(FORMAT_LABELS.values())}. "
            "Run `whyfailed formats` for one example of each."
        )
        if detail:
            message += f" ({detail})"
        super().__init__(message)


# ---------------------------------------------------------------- detection


def _otel_spans(payload: dict) -> list[dict]:
    out: list[dict] = []
    for resource in payload.get("resourceSpans") or payload.get("resource_spans") or []:
        if not isinstance(resource, dict):
            continue
        for scope in (
            resource.get("scopeSpans") or resource.get("instrumentationLibrarySpans") or []
        ):
            if isinstance(scope, dict):
                out.extend(s for s in (scope.get("spans") or []) if isinstance(s, dict))
    if not out and isinstance(payload.get("spans"), list):
        out = [s for s in payload["spans"] if isinstance(s, dict)]
    return out


def _span_keys(span: dict) -> set[str]:
    keys = set(span)
    attrs = span.get("attributes")
    if isinstance(attrs, dict):
        keys.update(attrs)
    elif isinstance(attrs, list):
        for item in attrs:
            if isinstance(item, dict) and "key" in item:
                keys.add(str(item["key"]))
    return keys


def _is_openinference_spans(spans: list[dict]) -> bool:
    for span in spans:
        keys = _span_keys(span)
        if any(k.startswith("llm.") or k.startswith("openinference.") for k in keys):
            return True
    return False


def _is_otel_spans(spans: list[dict]) -> bool:
    for span in spans:
        if any(k.startswith("gen_ai.") for k in _span_keys(span)):
            return True
    return False


def _detect(data: Any) -> tuple[str, str]:
    """Return ``(format, detail)``; ``detail`` explains an ``unknown``."""
    if isinstance(data, list):
        spans = [s for s in data if isinstance(s, dict)]
        if spans and _is_openinference_spans(spans):
            return "openinference", ""
        if spans and _is_otel_spans(spans):
            return "otel", ""
        return "unknown", "a JSON list without OpenInference (llm.*) or gen_ai.* span attributes"
    if not isinstance(data, dict):
        return "unknown", f"a JSON {type(data).__name__}, expected an object or a span list"
    if data.get("trace_schema_version") == "1" and "steps" in data:
        return "canonical", ""
    if "llm_calls" in data and "trace_schema_version" not in data:
        return "recorder", ""
    if any(k in data for k in ("resourceSpans", "resource_spans", "spans")):
        spans = _otel_spans(data)
        if _is_openinference_spans(spans):
            return "openinference", ""
        if _is_otel_spans(spans):
            return "otel", ""
        if "resourceSpans" in data or "resource_spans" in data:
            return "otel", ""
        return "unknown", "a span list without gen_ai.* or llm.* attributes"
    if any(k.startswith("llm.") or k.startswith("openinference.") for k in data) or any(
        k in data for k in ("span_kind", "spanKind")
    ):
        return "openinference", ""
    if "steps" in data and "run_id" in data:
        return "unknown", "looks like a trace but trace_schema_version is not \"1\""
    return "unknown", "no known top-level keys (trace_schema_version, llm_calls, resourceSpans, llm.*)"


def detect_format(data: Any) -> str:
    """Return ``canonical``, ``recorder``, ``otel``, ``openinference`` or ``unknown``."""
    return _detect(data)[0]


def coerce_trace(data: Any) -> tuple[Trace, str]:
    """Convert any supported payload into a canonical :class:`Trace`.

    Returns ``(trace, detected_format)``. Raises :class:`UnrecognizedFormatError`
    (a ``ValueError``) when the payload is not one of the supported formats, and
    ``ValueError`` with path-based errors when it looks like a canonical trace
    but is invalid.
    """
    if isinstance(data, Trace):
        return data, "canonical"
    if type(data).__name__ == "WorkflowTrace" and hasattr(data, "model_dump"):
        return export_recorder_trace(data), "recorder"
    fmt, detail = _detect(data)
    if fmt == "canonical":
        errors = validate_trace(data)
        if errors:
            rendered = "; ".join(f"{e.path}: {e.message}" for e in errors)
            raise ValueError(f"invalid canonical trace: {rendered}")
        return Trace.model_validate(data), "canonical"
    if fmt == "recorder":
        return export_recorder_trace(data), "recorder"
    if fmt == "otel":
        return import_otel(data), "otel"
    if fmt == "openinference":
        return import_openinference(data), "openinference"
    raise UnrecognizedFormatError("input", detail)


# ---------------------------------------------------------------- sources


def _describe_json_error(exc: json.JSONDecodeError) -> str:
    message = exc.msg
    if message.startswith("Expecting value") and exc.pos == 0:
        return "file is empty or does not start with a JSON value"
    return f"{message} (line {exc.lineno}, column {exc.colno})"


def _parse_text(raw: str, label: str) -> tuple[Trace, str, str]:
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{label}: not valid JSON ({_describe_json_error(exc)})") from None
    try:
        trace, fmt = coerce_trace(data)
    except UnrecognizedFormatError as exc:
        raise UnrecognizedFormatError(label, exc.detail) from None
    except ValueError as exc:
        raise ValueError(f"{label}: {exc}") from None
    return trace, fmt, label


def read_stdin() -> str:
    """Read all of stdin as UTF-8 text."""
    buffer = getattr(sys.stdin, "buffer", None)
    if buffer is not None:
        return buffer.read().decode("utf-8", errors="replace")
    return sys.stdin.read()


def load_source(source: Any) -> tuple[Trace, str, str]:
    """Read ``source`` and return ``(trace, detected_format, label)``.

    Raises ``FileNotFoundError`` for a missing path, ``ValueError`` for JSON /
    schema / format problems, ``IsADirectoryError`` for a directory.
    """
    if isinstance(source, Trace):
        return source, "canonical", "<trace>"
    if type(source).__name__ == "WorkflowTrace" and hasattr(source, "model_dump"):
        return export_recorder_trace(source), "recorder", "<recorder>"
    if isinstance(source, os.PathLike):
        source = str(source)
    if isinstance(source, (dict, list)):
        trace, fmt = coerce_trace(source)
        return trace, fmt, "<data>"
    if isinstance(source, (bytes, bytearray)):
        source = source.decode("utf-8")
    if isinstance(source, str):
        stripped = source.strip()
        if stripped == "-":
            return _parse_text(read_stdin(), "<stdin>")
        if stripped.startswith(("{", "[")):
            try:
                json.loads(stripped)
            except json.JSONDecodeError:
                pass  # not JSON text: may still be a path that starts oddly; try the file
            else:
                return _parse_text(stripped, "<string>")
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"{source}: file not found")
        if path.is_dir():
            raise IsADirectoryError(f"{path}: is a directory, expected a trace file")
        try:
            raw = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            raise ValueError(f"{path}: not a UTF-8 text file") from None
        except PermissionError:
            raise ValueError(f"{path}: permission denied") from None
        return _parse_text(raw, str(path))
    raise TypeError(
        "source must be a path, JSON string, dict, Trace or WorkflowTrace, "
        f"not {type(source).__name__}"
    )


# ---------------------------------------------------------------- Report


def _level_name(level: Union[str, Status]) -> str:
    if isinstance(level, Status):
        level = level.value
    text = str(level).strip().lower()
    if text in ("high", "confirmed"):
        return "confirmed"
    if text in ("medium", "suspected"):
        return "suspected"
    if text in ("low", "unresolved"):
        return "unresolved"
    if text == "any":
        return "any"
    raise ValueError(f"unknown level {level!r}: use 'confirmed', 'suspected' or 'unresolved'")


class Report:
    """The analyzed run, with text / markdown / JSON views.

    Wraps :class:`~whyfailed.canonical.report.AnalysisReport`. ``str(report)`` is
    the text report, ``report.to_markdown()`` and ``report.to_json()`` are the
    other views, and Jupyter renders the markdown via ``_repr_markdown_``.
    """

    def __init__(
        self,
        analysis: AnalysisReport,
        *,
        detected_format: str = "canonical",
        color: Optional[bool] = None,
    ) -> None:
        self._analysis = analysis
        self._detected_format = detected_format
        self._color = color

    # -- pass-through attributes ---------------------------------------

    @property
    def analysis(self) -> AnalysisReport:
        """The underlying ``AnalysisReport`` (advanced API)."""
        return self._analysis

    @property
    def run_id(self) -> str:
        return self._analysis.run_id

    @property
    def detected_format(self) -> str:
        return self._detected_format

    @property
    def summary(self) -> dict[str, int]:
        return dict(self._analysis.summary)

    @property
    def findings(self) -> list[Finding]:
        return list(self._analysis.findings)

    @property
    def root_causes(self) -> list[Finding]:
        return list(self._analysis.root_causes)

    @property
    def confirmed(self) -> list[Finding]:
        return list(self._analysis.confirmed)

    @property
    def suspected(self) -> list[Finding]:
        return list(self._analysis.suspected)

    @property
    def unresolved(self) -> list[Finding]:
        return list(self._analysis.unresolved)

    @property
    def capture_quality(self):
        return self._analysis.capture_quality

    @property
    def ok(self) -> bool:
        """``True`` when the analysis reported no findings at all."""
        return len(self._analysis.findings) == 0

    # -- rendering ------------------------------------------------------

    def __str__(self) -> str:
        return render_text(self._analysis, color=self._color)

    def __repr__(self) -> str:
        s = self.summary
        return (
            f"Report(run_id={self._analysis.run_id!r}, total={s.get('total', 0)}, "
            f"confirmed={s.get('confirmed', 0)}, suspected={s.get('suspected', 0)}, "
            f"unresolved={s.get('unresolved', 0)})"
        )

    def _repr_markdown_(self) -> str:
        return self.to_markdown()

    def to_markdown(self) -> str:
        return render_markdown(self._analysis)

    def to_json(self) -> str:
        return self._analysis.canonical_json()

    def to_text(self, color: Optional[bool] = None) -> str:
        return render_text(self._analysis, color=self._color if color is None else color)

    # -- assertions -----------------------------------------------------

    def raise_if(self, level: Union[str, Status] = "confirmed") -> "Report":
        """Raise :class:`WhyFailedError` when a finding at ``level`` or above exists.

        ``level`` is ``"confirmed"`` (also ``"high"``: any finding),
        ``"suspected"`` / ``"medium"`` (suspected or unresolved) or
        ``"unresolved"`` / ``"low"`` (unresolved only), or ``"any"``. Returns the
        report when it passes.
        """
        if not self._fails(level):
            return self
        text = render_text(self._analysis, color=False)
        raise WhyFailedError(
            f"whyfailed: findings at or above '{_level_name(level)}' in run {self._analysis.run_id}\n{text}",
            self,
        )

    def _fails(self, level: Union[str, Status]) -> bool:
        """True when a finding at ``level`` or a more certain one is present.

        ``confirmed`` = the most certain level: any finding (confirmed,
        suspected or unresolved) fails it. ``suspected`` fails on suspected or
        unresolved; ``unresolved`` only on unresolved; ``any`` on anything.
        """
        name = _level_name(level)
        s = self.summary
        if name == "any":
            return s.get("total", 0) > 0
        if name == "confirmed":
            return s.get("total", 0) > 0
        if name == "suspected":
            return s.get("suspected", 0) > 0 or s.get("unresolved", 0) > 0
        if name == "unresolved":
            return s.get("unresolved", 0) > 0
        raise ValueError(
            f"unknown level {level!r}: use 'confirmed', 'suspected' or 'unresolved'"
        )


# ---------------------------------------------------------------- analyze


def _baseline_traces(
    baselines: Optional[list[Any]], baseline_dir: Optional[Union[str, os.PathLike]]
) -> list[Trace]:
    out: list[Trace] = []
    for item in baselines or []:
        trace, _, _ = load_source(item)
        out.append(trace)
    if baseline_dir is not None:
        directory = Path(baseline_dir)
        if not directory.is_dir():
            raise FileNotFoundError(f"{baseline_dir}: baseline directory not found")
        paths = sorted(directory.rglob("trace.json")) or sorted(
            p for p in directory.rglob("*.json") if p.name != "expected.json"
        )
        for path in paths:
            try:
                trace, _, _ = load_source(str(path))
                out.append(trace)
            except ValueError as exc:  # a bad baseline must not stop the analysis
                print(f"warning: baseline skipped: {exc}", file=sys.stderr)
    return out


def analyze(
    source: Any,
    *,
    baselines: Optional[list[Any]] = None,
    baseline_dir: Optional[Union[str, os.PathLike]] = None,
    loop_threshold: int = 3,
    config: Optional[DetectorConfig] = None,
    baselines_for: Optional[Any] = None,
) -> Report:
    """Analyze a trace and return a :class:`Report`.

    ``source`` is a path (``str`` / ``Path``), ``"-"`` (stdin), a JSON string, a
    ``dict`` (canonical trace, recorder run, OTel or OpenInference spans), a
    canonical ``Trace`` or a recorder ``WorkflowTrace``. The format is
    auto-detected; ``report.detected_format`` names what was found.

    ``baselines`` is a list of sources used as known-good runs (for
    ``tool_output_drift``); ``baseline_dir`` loads every trace under a
    directory; ``baselines_for`` is accepted as an alias of ``baselines``.
    ``loop_threshold`` is the number of consecutive equivalent tool calls that
    make a loop (default 3); pass ``config=DetectorConfig(...)`` for every
    threshold.

    Raises ``FileNotFoundError`` / ``ValueError`` for unreadable or unrecognized
    input.
    """
    if config is not None and loop_threshold != 3:
        raise ValueError("pass either config= or loop_threshold=, not both")
    trace, fmt, _ = load_source(source)
    cfg = config or DetectorConfig(loop_threshold=loop_threshold)
    baseline_traces = _baseline_traces(
        list(baselines or []) + list(baselines_for or []), baseline_dir
    )
    analysis = analyze_trace(trace, cfg, baselines=baseline_traces or None)
    return Report(analysis, detected_format=fmt)


def check(source: Any, fail_on: Union[str, Status] = "confirmed", **options: Any) -> Report:
    """Analyze ``source`` and raise :class:`WhyFailedError` if it is not clean.

    For tests and CI: ``whyfailed.check("trace.json")`` passes on a clean run
    and raises with the text report otherwise. ``fail_on`` is the same as
    :meth:`Report.raise_if` (``"confirmed"``, ``"suspected"``,
    ``"unresolved"`` or ``"any"``).
    """
    report = analyze(source, **options)
    return report.raise_if(fail_on)


__all__ = [
    "FORMAT_LABELS",
    "SUPPORTED_FORMATS",
    "Report",
    "UnrecognizedFormatError",
    "WhyFailedError",
    "analyze",
    "check",
    "coerce_trace",
    "detect_format",
    "load_source",
]
