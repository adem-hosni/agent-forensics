"""Stable graph-topology hashes (used as a derived column on workflow_runs)."""

from __future__ import annotations

import hashlib
import json
from typing import Optional


def compute_graph_id(graph_topology: Optional[dict]) -> Optional[str]:
    """SHA256 of the graph topology, truncated to 16 hex chars.

    Callers MUST pass ``trace.graph_topology`` (a dict), not the trace itself.
    Passing a ``WorkflowTrace`` would serialize per-run fields (UUIDs,
    timestamps) and produce a non-deterministic hash — guard against that here.
    """
    if graph_topology is None:
        return None
    if not isinstance(graph_topology, dict):
        raise TypeError(
            "compute_graph_id expects a dict (trace.graph_topology), "
            f"got {type(graph_topology).__name__}. "
            "Did you mean compute_graph_id(trace.graph_topology)?"
        )
    if not graph_topology:
        return None
    try:
        blob = json.dumps(graph_topology, sort_keys=True, default=str)
    except Exception:
        return None
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]
