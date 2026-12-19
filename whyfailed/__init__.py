"""whyfailed — debug failed AI agent runs.

Deterministic root-cause analysis for LangGraph, OpenTelemetry and OpenInference
traces. No LLM calls. Offline: no API keys, no network.

Simple API (this module)::

    import whyfailed
    report = whyfailed.analyze("trace.json")   # -> Report
    report = whyfailed.check("trace.json")      # raises WhyFailedError on findings
    wrapped = whyfailed.watch(graph)            # LangGraph recording (needs [langgraph])

Advanced API (kept at its original module paths): ``whyfailed.canonical``
(``analyze_trace``, ``load_trace``, ``render_text``, ``export_recorder_trace``,
importers), ``whyfailed.capture.LangGraphCapture``, ``whyfailed.analysis``,
``whyfailed.report``, ``whyfailed.storage``. See ``docs/python-api.md``.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

from .api import (
    FORMAT_LABELS,
    SUPPORTED_FORMATS,
    Report,
    UnrecognizedFormatError,
    WhyFailedError,
    analyze,
    check,
    detect_format,
)
from .events import (
    ErrorRecord,
    InterruptRecord,
    LLMCall,
    NodeExecution,
    StateSnapshot,
    ToolCall,
    WorkflowTrace,
)
from .watch import WatchedGraph, watch

__version__ = "0.1.0"

_LAZY = {
    "LangGraphCapture": ("whyfailed.capture", "langgraph"),
}

__all__ = [
    # simple API
    "Report",
    "WhyFailedError",
    "UnrecognizedFormatError",
    "analyze",
    "check",
    "watch",
    "WatchedGraph",
    "detect_format",
    "FORMAT_LABELS",
    "SUPPORTED_FORMATS",
    # advanced API (original module paths kept)
    "LangGraphCapture",
    "WorkflowTrace",
    "NodeExecution",
    "ToolCall",
    "LLMCall",
    "StateSnapshot",
    "InterruptRecord",
    "ErrorRecord",
    "canonical",
    "__version__",
]


def __getattr__(name: str) -> Any:
    if name == "canonical":
        return import_module("whyfailed.canonical")
    if name in _LAZY:
        module_name, extra = _LAZY[name]
        try:
            module = import_module(module_name)
        except ImportError:  # clear message for a core-only install
            raise ImportError(
                f"This needs the {extra} extra: pip install 'whyfailed[{extra}]'"
            ) from None
        return getattr(module, name)
    raise AttributeError(f"module 'whyfailed' has no attribute {name!r}")
