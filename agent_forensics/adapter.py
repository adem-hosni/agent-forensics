"""Framework adapter boundary.

The recorder is LangGraph-first today, but nothing downstream needs to know
that. This module states the contract an adapter must satisfy so another
framework can be added without touching detectors, storage, or ranking.

Two things are framework-specific and belong behind the adapter boundary:

* :class:`LangGraphCapture` (``capture.py``) — knows ``astream_events``.
* :class:`~agent_forensics.processor.EventProcessor` — translates the callback
  event dicts into the neutral records. It imports ``langchain_core`` only for
  ``ToolMessage`` (a message-shape detail); everything it *produces* is a
  framework-neutral record from ``events.py``.

Everything else — ``events.WorkflowTrace``, ``storage``, ``analysis``,
``report`` — operates on the neutral model and must not import a framework.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Protocol, runtime_checkable

from .events import WorkflowTrace


@runtime_checkable
class Recorder(Protocol):
    """Minimal surface every framework adapter exposes to the rest of the system."""

    async def ainvoke(
        self, input: Any, config: Optional[Dict[str, Any]] = None, **kwargs: Any
    ) -> WorkflowTrace:
        """Run the user's agent once and return the neutral trace."""
        ...


# Framework-neutral record roots. Detectors and ranking read only these.
NEUTRAL_RECORD_ROOTS = (
    "nodes",
    "tool_calls",
    "llm_calls",
    "state_history",
    "interrupts",
    "errors",
    "raw_events",
)
