"""agent_forensics — debug failed AI agent runs.

Deterministic root-cause analysis for LangGraph, OpenTelemetry and OpenInference
traces. No LLM calls.

Importing this package stays importable without LangGraph: the recorder
(``LangGraphCapture``) needs the ``[langgraph]`` extra and is loaded lazily on
first attribute access. The canonical analysis path lives in
:mod:`agent_forensics.canonical` and needs only ``pydantic`` and ``jsonschema``.
"""

from __future__ import annotations

from importlib import import_module

from .events import (
    ErrorRecord,
    InterruptRecord,
    LLMCall,
    NodeExecution,
    StateSnapshot,
    ToolCall,
    WorkflowTrace,
)

__version__ = "0.1.0"

_LAZY = {
    "LangGraphCapture": ("agent_forensics.capture", "langgraph"),
}

__all__ = [
    "LangGraphCapture",
    "WorkflowTrace",
    "NodeExecution",
    "ToolCall",
    "LLMCall",
    "StateSnapshot",
    "InterruptRecord",
    "ErrorRecord",
    "__version__",
]


def __getattr__(name: str):
    if name in _LAZY:
        module_name, extra = _LAZY[name]
        try:
            module = import_module(module_name)
        except ImportError:  # clear message for a core-only install
            raise ImportError(
                f"agent_forensics.{name} needs the '{extra}' extra: "
                f"pip install 'agent-forensics[{extra}]'"
            ) from None
        return getattr(module, name)
    raise AttributeError(f"module 'agent_forensics' has no attribute {name!r}")
