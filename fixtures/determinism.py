"""Deterministic recording: normalise the only non-deterministic fields.

Two things vary between two runs of the same agent: wall-clock timestamps and
the UUIDs LangGraph/our recorder mint for each step. :func:`normalize_trace`
rewrites both to stable, order-based placeholders so two recordings of the same
agent compare byte-for-byte. Nothing else is touched — prompts, tool outputs,
model responses and state history are left exactly as recorded.

UUIDs are replaced by ``step-<n>`` in first-appearance order across the whole
trace (run id first, then nodes/tool calls/llm calls/state/errors in recording
order), which keeps every cross-reference intact after normalisation.
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any

_UUID = r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
# Match a UUID that may be embedded in a longer token, e.g. LangChain message ids
# like "lc_<uuid>", "lc_run--<uuid>-0", "lc_<uuid>" run placeholders.
_UUID_RE = re.compile(rf"(?:[A-Za-z0-9_.\-]*?)({_UUID})(?:[A-Za-z0-9_.\-]*)")
_ISO_RE = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:\+00:00|Z)?")
# Python object reprs embed heap addresses ("<function get_order at 0x...>").
_ADDR_RE = re.compile(r"0x[0-9a-fA-F]{6,}")

# Fields that carry a wall-clock time and must be pinned for comparison.
_TIME_FIELDS = {
    "start_time",
    "end_time",
    "error_time",
    "timestamp",
    "retrieved_at",
    "captured_at",
    "duration_ms",
}


def _placeholder_map(raw: Any) -> dict[str, str]:
    """Assign ``step-<n>`` to each distinct id-bearing token, in first-seen order.

    A token is the whole match around a UUID (e.g. ``lc_run--<uuid>-0``) so that
    prefixed vs bare forms of the same UUID stay distinct and every cross-
    reference keeps resolving to the same placeholder.
    """
    seen: dict[str, str] = {}

    def walk(obj: Any) -> None:
        if isinstance(obj, dict):
            for v in obj.values():
                walk(v)
        elif isinstance(obj, (list, tuple)):
            for v in obj:
                walk(v)
        elif isinstance(obj, str):
            for m in _UUID_RE.finditer(obj):
                token = m.group(0)
                if token not in seen:
                    seen[token] = f"step-{len(seen)}"

    walk(raw)
    return seen


def normalize_trace(trace_dict: dict) -> dict:
    """Return a deep, normalised copy of a ``LangGraphCapture.to_dict()`` payload."""
    import copy

    data = copy.deepcopy(trace_dict)
    mapping = _placeholder_map(data)

    def walk(obj: Any, key: str | None = None) -> Any:
        if isinstance(obj, dict):
            return {k: walk(v, k) for k, v in obj.items()}
        if isinstance(obj, list):
            return [walk(v, key) for v in obj]
        if key in _TIME_FIELDS and obj is not None:
            return "<time>"
        if isinstance(obj, str):
            obj = _ADDR_RE.sub("0x<addr>", obj)
            return _UUID_RE.sub(
                lambda m: mapping.get(m.group(0), m.group(0)), obj
            )
        return obj

    data = walk(data)

    # Raw events carry the UUIDs/timestamps too; normalise the same way.
    if isinstance(data.get("raw_events"), list):
        data["raw_events"] = [walk(ev) for ev in data["raw_events"]]

    return data


# Callback metadata that depends only on the installed LangChain release, not on
# the run: the golden run.json is recorded on one release, while a fresh install
# may resolve a newer patch release. ``lc_versions`` names the versions that
# produced the event; ``lc_tool_call_id`` was added to tool events in 1.9.x.
# Both are stripped from the comparison view so goldens test the recorder, not
# the LangChain patch number.
_VERSION_ONLY_METADATA = frozenset({"lc_versions", "lc_tool_call_id"})


def comparable_view(trace_dict: dict) -> dict:
    """Drop version-only callback metadata for golden comparison.

    The same per-event ``metadata`` dict is also copied onto the derived
    records (``errors[].metadata``, ``tool_calls[].metadata``,
    ``tool_calls[].errors[].metadata``, ...); those go away only because the
    whole metadata dict was recorded verbatim, so strip the two keys everywhere
    a ``metadata`` dict appears.
    """
    import copy

    data = copy.deepcopy(trace_dict)

    def strip(obj: Any) -> None:
        if isinstance(obj, dict):
            meta = obj.get("metadata")
            if isinstance(meta, dict):
                for key in _VERSION_ONLY_METADATA:
                    meta.pop(key, None)
            for value in obj.values():
                strip(value)
        elif isinstance(obj, list):
            for value in obj:
                strip(value)

    strip(data)
    return data


def is_normalized(trace_dict: dict) -> bool:
    """True when no UUIDs or ISO timestamps remain (for test assertions)."""
    blob = repr(trace_dict)
    if _UUID_RE.search(blob):
        return False
    # Allow no ISO timestamps anywhere.
    return not _ISO_RE.search(blob)
