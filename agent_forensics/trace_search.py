"""Search a recorded trace for a named step (node or tool).

``find_step(trace, name)`` matches node names and tool names — exact first,
then case-insensitive substring. It returns whether the step is present, every
matching execution (id, status, start time, error, input/raw output truncated
to 500 chars), and the two events before and after each match. For an absent
step it returns the nearest candidate names by edit distance so typos and
renamed steps are visible.

The module is deterministic and read-only; it never mutates the trace.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from difflib import SequenceMatcher, get_close_matches
from typing import Any, Optional

from .events import NodeExecution, ToolCall, WorkflowTrace

_TRUNCATE = 500


@dataclass
class StepMatch:
    kind: str  # "node" | "tool"
    name: str
    run_id: str
    status: Optional[str]
    start_time: Any
    error: Optional[str]
    input: str
    raw_output: str
    index: int  # position in the ordered event list


@dataclass
class FindResult:
    query: str
    present: bool
    matches: list[StepMatch] = field(default_factory=list)
    before: dict[int, list[StepMatch]] = field(default_factory=dict)
    after: dict[int, list[StepMatch]] = field(default_factory=dict)
    suggestions: list[str] = field(default_factory=list)


def _trunc(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        s = value
    else:
        try:
            s = json.dumps(value, default=str)
        except Exception:
            s = str(value)
    return s if len(s) <= _TRUNCATE else s[: _TRUNCATE - 1] + "…"


def _error_str(errors: list[Any]) -> Optional[str]:
    if not errors:
        return None
    e = errors[0]
    msg = getattr(e, "error_message", None) or str(e)
    etype = getattr(e, "error_type", None)
    return f"{etype}: {msg}" if etype else str(msg)


def _ordered(trace: WorkflowTrace) -> list[tuple[str, Any]]:
    """All node/tool executions as (kind, record), ordered by start_time."""
    items: list[tuple[str, Any]] = []
    for n in trace.nodes:
        items.append(("node", n))
    for t in trace.tool_calls:
        items.append(("tool", t))
    items.sort(
        key=lambda k: (
            getattr(k[1], "start_time", None).timestamp()
            if getattr(k[1], "start_time", None) is not None
            else float("inf")
        )
    )
    return items


def _to_match(kind: str, rec: Any, index: int) -> StepMatch:
    if kind == "node":
        return StepMatch(
            kind="node",
            name=rec.name,
            run_id=str(rec.run_id),
            status=None,
            start_time=rec.start_time,
            error=_error_str(rec.errors),
            input=_trunc(rec.input),
            raw_output=_trunc(rec.output),
            index=index,
        )
    return StepMatch(
        kind="tool",
        name=rec.tool_name,
        run_id=str(rec.run_id),
        status=rec.status,
        start_time=rec.start_time,
        error=_error_str(rec.errors),
        input=_trunc(rec.input),
        raw_output=_trunc(rec.raw_tool_output),
        index=index,
    )


def _candidate_names(trace: WorkflowTrace) -> list[str]:
    names = {n.name for n in trace.nodes if n.name}
    names |= {t.tool_name for t in trace.tool_calls if t.tool_name}
    return sorted(names)


def _suggest(query: str, candidates: list[str], top: int = 3) -> list[str]:
    # get_close_matches is edit-distance based (difflib); case-insensitive.
    lowered = {c.lower(): c for c in candidates}
    close = get_close_matches(query.lower(), list(lowered), n=top, cutoff=0.0)
    # Keep only reasonable matches; fall back to best ratios if none clear cutoff.
    picked = [lowered[c] for c in close]
    if not picked:
        ranked = sorted(
            candidates,
            key=lambda c: SequenceMatcher(None, query.lower(), c.lower()).ratio(),
            reverse=True,
        )
        picked = ranked[:top]
    return picked[:top]


def find_step(trace: Optional[WorkflowTrace], name: str) -> FindResult:
    """Locate a step by name (exact, then case-insensitive substring)."""
    if trace is None or not name:
        return FindResult(query=name or "", present=False)

    ordered = _ordered(trace)
    matches: list[StepMatch] = []

    def _name_of(rec: Any) -> str:
        return rec.name if isinstance(rec, NodeExecution) else rec.tool_name

    # Exact match first.
    for i, (kind, rec) in enumerate(ordered):
        if _name_of(rec) == name:
            matches.append(_to_match(kind, rec, i))
    # Fall back to case-insensitive substring only if no exact match.
    if not matches:
        needle = name.lower()
        for i, (kind, rec) in enumerate(ordered):
            if needle in _name_of(rec).lower():
                matches.append(_to_match(kind, rec, i))

    if not matches:
        return FindResult(
            query=name,
            present=False,
            suggestions=_suggest(name, _candidate_names(trace)),
        )

    before: dict[int, list[StepMatch]] = {}
    after: dict[int, list[StepMatch]] = {}
    for m in matches:
        i = m.index
        before[i] = [
            _to_match(kind, rec, j)
            for j, (kind, rec) in enumerate(ordered)
            if i - 2 <= j < i
        ]
        after[i] = [
            _to_match(kind, rec, j)
            for j, (kind, rec) in enumerate(ordered)
            if i < j <= i + 2
        ]

    return FindResult(
        query=name, present=True, matches=matches, before=before, after=after
    )


def render_text(result: FindResult) -> str:
    """Plain-text rendering for the CLI."""
    if not result.present:
        lines = [f"step {result.query!r}: ABSENT"]
        if result.suggestions:
            lines.append("  nearest candidates:")
            for s in result.suggestions:
                lines.append(f"    - {s}")
        return "\n".join(lines)

    lines = [f"step {result.query!r}: PRESENT ({len(result.matches)} match(es))"]
    for m in result.matches:
        lines.append(
            f"  [{m.kind}] {m.name} id={m.run_id} "
            f"status={m.status or '-'} at={m.start_time}"
        )
        if m.error:
            lines.append(f"    error: {m.error}")
        if m.input:
            lines.append(f"    input: {m.input}")
        if m.raw_output:
            lines.append(f"    output: {m.raw_output}")
        for ev in result.before.get(m.index, []):
            lines.append(f"    before: [{ev.kind}] {ev.name} ({ev.run_id})")
        for ev in result.after.get(m.index, []):
            lines.append(f"    after:  [{ev.kind}] {ev.name} ({ev.run_id})")
    return "\n".join(lines)
