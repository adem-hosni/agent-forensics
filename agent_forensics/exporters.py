"""Pluggable exporters for traces."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod

from .events import WorkflowTrace
from .utils import jsonable_encoder


class BaseExporter(ABC):
    """Interface for trace exporters."""

    @abstractmethod
    def export(self, trace: WorkflowTrace) -> None: ...


class JSONExporter(BaseExporter):
    """Write the trace to a JSON file."""

    def __init__(self, path: str):
        self.path = path

    def export(self, trace: WorkflowTrace) -> None:
        with open(self.path, "w", encoding="utf-8") as fh:
            json.dump(jsonable_encoder(trace), fh, indent=2)


class ConsoleExporter(BaseExporter):
    """Pretty-print a compact summary to stdout."""

    def export(self, trace: WorkflowTrace) -> None:
        print(f"Workflow run {trace.run_id}")
        print(f"  start: {trace.start_time}  end: {trace.end_time}")
        print(
            f"  nodes: {len(trace.nodes)}  tools: {len(trace.tool_calls)}  "
            f"llm calls: {len(trace.llm_calls)}"
        )
        if trace.errors:
            print("  errors:")
            for err in trace.errors:
                print(f"    - {err}")
