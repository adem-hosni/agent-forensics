"""``whyfailed.watch(graph)`` — capture a LangGraph run and save its trace.

Runs the graph exactly as before (same inputs, same return value, same
exceptions) while :class:`~whyfailed.capture.LangGraphCapture` records the
run. Every run is written to ``.whyfailed/runs/<run_id>.json`` (recorder JSON,
accepted directly by ``whyfailed analyze`` and ``whyfailed last``).

The recorder needs the ``langgraph`` extra. The recorder module is imported
lazily inside ``WatchedGraph.invoke``/``ainvoke`` so importing :mod:`whyfailed`
on a core install never pulls LangGraph (the capture module is the only one
that imports it).
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Optional

from .api import Report, analyze

DEFAULT_RUNS_DIR = ".whyfailed/runs"
RUNS_DIR_ENV = "WHYFAILED_RUNS_DIR"


def _need_extra(extra: str) -> None:
    raise ImportError(
        f"This needs the {extra} extra: pip install 'whyfailed[{extra}]'"
    )


def _recorder():
    """Import the recorder module lazily (the only module that imports langgraph)."""
    import importlib

    try:
        return importlib.import_module("whyfailed.capture")
    except ImportError:
        _need_extra("langgraph")
        raise  # pragma: no cover - _need_extra always raises


def runs_dir(directory: Optional[str] = None) -> Path:
    """Directory holding saved runs.

    Precedence: ``directory`` argument, then the env var ``WHYFAILED_RUNS_DIR``
    (set by ``whyfailed last --runs-dir``), then ``.whyfailed/runs`` in the
    current directory.
    """
    if directory:
        return Path(directory)
    import os

    env = os.environ.get(RUNS_DIR_ENV)
    return Path(env) if env else Path(DEFAULT_RUNS_DIR)


def save_run(trace_dict: dict[str, Any], directory: Optional[str] = None) -> Path:
    """Write a recorder trace dict to ``<runs dir>/<run_id>.json``; return the path."""
    run_dir = runs_dir(directory).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    run_id = str(trace_dict.get("run_id") or "run")
    dest = run_dir / f"{run_id}.json"
    dest.write_text(json.dumps(trace_dict, indent=2, default=str), encoding="utf-8")
    return dest


def latest_run(directory: Optional[str] = None) -> Optional[Path]:
    """Newest saved run (by modification time), or ``None``."""
    run_dir = runs_dir(directory)
    if not run_dir.is_dir():
        return None
    files = [p for p in run_dir.glob("*.json") if p.is_file()]
    if not files:
        return None
    return max(files, key=lambda p: (p.stat().st_mtime, p.name))


def _running_loop() -> Optional[asyncio.AbstractEventLoop]:
    try:
        return asyncio.get_running_loop()
    except RuntimeError:
        return None


class WatchedGraph:
    """Wrapper returned by :func:`watch`: same API as the graph, plus recording.

    ``invoke(input, config=None, **kwargs)`` and ``ainvoke(...)`` behave like the
    wrapped graph's own methods: they return the graph's result and re-raise the
    graph's exceptions. Each call records the run and saves it to
    ``.whyfailed/runs/<run_id>.json`` unless ``save=False``.
    """

    def __init__(
        self,
        graph: Any,
        *,
        save: bool = True,
        directory: Optional[str] = None,
        redact: bool = False,
        max_payload_chars: Optional[int] = None,
        raise_on_error: bool = True,
        bound_tools: Optional[list[dict[str, Any]]] = None,
        checkpointer_config: Optional[dict[str, Any]] = None,
    ) -> None:
        self.graph = graph
        self.save = save
        self.directory = directory
        self.redact = redact
        self.max_payload_chars = max_payload_chars
        self.raise_on_error = raise_on_error
        self.bound_tools = bound_tools
        self.checkpointer_config = checkpointer_config
        self.last_run_path: Optional[Path] = None
        self.last_trace: Any = None

    # -- attribute pass-through (graph methods not overridden here) -----

    def __getattr__(self, name: str) -> Any:
        return getattr(self.graph, name)

    # -- capture ---------------------------------------------------------

    def _capture(self):
        recorder = _recorder()
        return recorder.LangGraphCapture(
            self.graph,
            checkpointer_config=self.checkpointer_config,
            raise_on_error=self.raise_on_error,
            bound_tools=self.bound_tools,
            redact=self.redact,
            max_payload_chars=self.max_payload_chars,
        )

    def _run_with_result(self, capture: Any, result_box: list) -> Any:
        """Attach a raw-result sink to the capture's stream consumption.

        ``LangGraphCapture`` returns a ``WorkflowTrace`` whose ``final_output``
        is JSON-normalised; the graph's own result can contain objects that do
        not survive that (datetimes, custom dataclasses). The root
        ``on_chain_end`` event carries the untouched output, so keep that one
        for the return value.
        """
        original = capture._consume

        async def consume(stream, processor, trace):
            caught = None
            try:
                async for event in stream:
                    processor.process_event(event)
                    if (
                        result_box and result_box[0] is None
                        and event.get("event") == "on_chain_end"
                        and not event.get("parent_ids")
                        and isinstance(event.get("data"), dict)
                        and "output" in event["data"]
                    ):
                        result_box[0] = event["data"]["output"]
            except BaseException as exc:
                caught = exc
                capture._record_stream_exception(trace, exc)
            finally:
                import contextlib

                with contextlib.suppress(Exception):
                    await stream.aclose()
            return caught

        capture._consume = consume
        return original

    def _finish(self, capture: Any, graph_result: Any = None) -> None:
        self.last_trace = capture.trace
        data = capture.to_dict()
        if self.save:
            self.last_run_path = save_run(data, self.directory)
        self._result = graph_result

    def invoke(self, input: Any, config: Optional[dict[str, Any]] = None, **kwargs: Any) -> Any:
        """Run the graph synchronously (recorded), return the graph's result.

        The return value is what ``graph.invoke`` returns; the graph's
        exceptions are re-raised after the partial run is saved. Inside a
        running event loop the graph runs uncaptured with a warning (a new loop
        cannot run there); use ``await wrapped.ainvoke(...)`` instead.
        """
        capture = self._capture()
        if _running_loop() is not None:
            import warnings

            warnings.warn(
                "whyfailed.watch: invoke() called inside a running event loop; "
                "the graph runs uncaptured. Use `await wrapped.ainvoke(...)` instead.",
                RuntimeWarning,
                stacklevel=2,
            )
            return self.graph.invoke(input, config, **kwargs)
        box: list[Any] = [None]
        self._run_with_result(capture, box)
        try:
            trace = capture.invoke(input, config, **kwargs)
        except BaseException:
            # The graph raised: the capture recorded the exception and re-raised.
            # Save the partial trace, then re-raise the graph's exception.
            self._safe_save(capture)
            raise
        self._finish(capture)
        if box[0] is not None:
            return box[0]
        return trace.final_output

    async def ainvoke(
        self, input: Any, config: Optional[dict[str, Any]] = None, **kwargs: Any
    ) -> Any:
        """Run the graph asynchronously (recorded), return the graph's result."""
        capture = self._capture()
        box: list[Any] = [None]
        self._run_with_result(capture, box)
        try:
            trace = await capture.ainvoke(input, config, **kwargs)
        except BaseException:
            self._safe_save(capture)
            raise
        self._finish(capture)
        if box[0] is not None:
            return box[0]
        return trace.final_output

    def _safe_save(self, capture: Any) -> None:
        self.last_trace = getattr(capture, "trace", None)
        if not self.save or self.last_trace is None:
            return
        try:
            self.last_run_path = save_run(capture.to_dict(), self.directory)
        except Exception:  # never mask the graph's own exception
            pass

    # -- reports ---------------------------------------------------------

    def last_report(self, **options: Any) -> Report:
        """Analyze the most recent saved run and return a :class:`Report`.

        With ``save=False`` the last recorded trace in memory is analyzed.
        """
        if self.last_run_path is not None and self.last_run_path.exists():
            return analyze(str(self.last_run_path), **options)
        latest = latest_run(self.directory)
        if latest is None and self.save:
            # the directory may have been configured through the env var
            latest = latest_run(self.directory)
        if latest is not None:
            return analyze(str(latest), **options)
        if self.last_trace is not None:
            return analyze(self.last_trace, **options)
        raise LookupError(
            "no recorded run yet: call invoke()/ainvoke() first (or have a saved run under .whyfailed/runs/)"
        )


def watch(
    graph: Any,
    *,
    save: bool = True,
    directory: Optional[str] = None,
    dir: Optional[str] = None,
    redact: bool = False,
    max_payload_chars: Optional[int] = None,
    raise_on_error: bool = True,
    bound_tools: Optional[list[dict[str, Any]]] = None,
    checkpointer_config: Optional[dict[str, Any]] = None,
) -> WatchedGraph:
    """Wrap a compiled LangGraph graph so every run is recorded.

    ``wrapped = whyfailed.watch(graph)`` has ``invoke`` and ``ainvoke`` that
    behave like the graph's own and save the run to
    ``.whyfailed/runs/<run_id>.json`` (``save=False`` disables; ``directory=`` or
    its alias ``dir=`` changes the location). ``wrapped.last_report()`` analyzes
    the latest run. Raises ``ImportError`` with the install hint when the
    ``langgraph`` extra is missing (checked when the first run is recorded).
    """
    return WatchedGraph(
        graph,
        save=save,
        directory=directory or dir,
        redact=redact,
        max_payload_chars=max_payload_chars,
        raise_on_error=raise_on_error,
        bound_tools=bound_tools,
        checkpointer_config=checkpointer_config,
    )


__all__ = ["WatchedGraph", "latest_run", "runs_dir", "save_run", "watch"]
