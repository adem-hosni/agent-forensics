"""Tool stub for replaying recorded outputs; adapter contract helpers."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Optional


def canonical_args_hash(args: Any) -> str:
    try:
        blob = json.dumps(args, sort_keys=True, default=str)
    except Exception:
        blob = repr(args)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


@dataclass
class ToolRecord:
    tool_name: str
    args_hash: str
    args: Any
    call_index: int
    output: Any
    is_error: bool = False


class RecordedToolStub:
    """Replays recorded tool outputs.

    Lookup order:
      1. (tool_name, args_hash) exact
      2. tool_name only, in call order
      3. RecordedToolMismatch on no match

    Set ``strict=True`` (default) to raise on mismatch. Set ``strict=False`` to
    fall back to returning ``None`` with a warning.
    """

    def __init__(self, records: Iterable[ToolRecord], *, strict: bool = True):
        self.records = list(records)
        self.strict = strict
        self._by_hash: dict[tuple[str, str], list[ToolRecord]] = {}
        self._by_name: dict[str, list[ToolRecord]] = {}
        for r in self.records:
            self._by_hash.setdefault((r.tool_name, r.args_hash), []).append(r)
            self._by_name.setdefault(r.tool_name, []).append(r)
        self._consumed: set[int] = set()

    def _take(self, candidates: list[ToolRecord]) -> Optional[ToolRecord]:
        for r in candidates:
            key = id(r)
            if key not in self._consumed:
                self._consumed.add(key)
                return r
        return candidates[-1] if candidates else None

    def __call__(self, tool_name: str, args: Any) -> Any:
        ah = canonical_args_hash(args)
        exact = self._by_hash.get((tool_name, ah), [])
        rec = self._take(exact)
        if rec is None:
            by_name = self._by_name.get(tool_name, [])
            rec = self._take(by_name)
        if rec is None:
            if self.strict:
                raise RecordedToolMismatch(
                    f"No recorded output for tool={tool_name!r}, "
                    f"args_hash={ah}. Known tool names: "
                    f"{sorted(self._by_name)}"
                )
            return None
        if rec.is_error:
            raise RecordedToolError(
                f"Recorded tool {tool_name!r} errored (index {rec.call_index})."
            )
        return rec.output


class RecordedToolMismatch(RuntimeError):
    """Stub had no matching recorded call for the requested tool+args."""


class RecordedToolError(RuntimeError):
    """Stub replays a recorded tool error."""


def wrap_langchain_tools(tools: Iterable[Any], stub: RecordedToolStub) -> list[Any]:
    """Return LangChain-compatible wrappers that route through the stub.

    Each input tool must have ``.name``, ``.args_schema`` (or ``.args``),
    and ``.description``. The returned objects are minimal BaseTool-like
    stubs whose ``.invoke(args)`` delegates to ``stub(name, args)``.
    """
    wrapped: list[Any] = []
    for t in tools:
        name = getattr(t, "name", None) or getattr(t, "__name__", None)
        if not name:
            continue
        wrapped.append(_StubTool(name=name, stub=stub, original=t))
    return wrapped


class _StubTool:
    def __init__(self, name: str, stub: RecordedToolStub, original: Any):
        self.name = name
        self._stub = stub
        self._original = original
        self.description = getattr(original, "description", "")
        self.args_schema = getattr(original, "args_schema", None) or getattr(
            original, "args", None
        )

    def invoke(self, args: Any, *a: Any, **kw: Any) -> Any:
        return self._stub(self.name, args)

    def __call__(self, *a: Any, **kw: Any) -> Any:
        return self._stub(self.name, kw)

    def __repr__(self) -> str:
        return f"<StubTool name={self.name!r}>"
