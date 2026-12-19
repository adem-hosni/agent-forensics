"""Framework-neutral canonical-trace analysis. No LangGraph/SQLAlchemy import."""

from __future__ import annotations

from .config import DetectorConfig, RedactionConfig, load_redaction_config
from .findings import (
    Candidate,
    EvidenceItem,
    Finding,
    Severity,
    Status,
    derive_status,
    make_finding,
)
from .recorder_export import export_recorder_trace
from .report import AnalysisReport, analyze_trace, render, render_markdown, render_text
from .schema import Trace, load_trace, validate_trace

__all__ = [
    "AnalysisReport",
    "Candidate",
    "DetectorConfig",
    "EvidenceItem",
    "Finding",
    "RedactionConfig",
    "Severity",
    "Status",
    "Trace",
    "analyze_trace",
    "derive_status",
    "export_recorder_trace",
    "load_redaction_config",
    "load_trace",
    "make_finding",
    "render",
    "render_markdown",
    "render_text",
    "validate_trace",
]

__version__ = "0.1.0"
