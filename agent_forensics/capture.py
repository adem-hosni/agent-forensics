from __future__ import annotations

import contextlib
import json
import logging
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional
from uuid import uuid4

from langgraph.graph.state import CompiledStateGraph

from .events import ErrorRecord, StateSnapshot, ToolCall, WorkflowTrace
from .processor import EventProcessor
from .utils import jsonable_encoder, stable_traceback

try:
    from langgraph.types import Command as _LGCommand
except ImportError:
    _LGCommand = None

logger = logging.getLogger(__name__)

_SENTINELS = {"__end__", "__start__"}


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _summarize_message(m: Any) -> Dict[str, Any]:
    if isinstance(m, dict):
        return {
            "type": m.get("type"),
            "name": m.get("name"),
            "tool_call_id": m.get("tool_call_id"),
            "content": jsonable_encoder(m.get("content")),
            "content_preview": str(m.get("content", ""))[:120],
        }
    return {
        "type": getattr(m, "type", type(m).__name__),
        "name": getattr(m, "name", None),
        "tool_call_id": getattr(m, "tool_call_id", None),
        "content": jsonable_encoder(getattr(m, "content", None)),
        "content_preview": str(getattr(m, "content", ""))[:120],
    }


def _state_mutating_payload(output: Any) -> Optional[Dict[str, Any]]:
    if _LGCommand is not None and isinstance(output, _LGCommand):
        upd = getattr(output, "update", None)
        if isinstance(upd, dict) and upd:
            return upd
        return None
    if isinstance(output, dict):
        return output
    return None


def _state_updates_from_output(output: Any) -> Dict[str, Any]:
    payload = _state_mutating_payload(output)
    if payload is None:
        return {}

    updates: Dict[str, Any] = {}
    for k, v in payload.items():
        if k == "messages" and isinstance(v, list):
            try:
                from langchain_core.messages import RemoveMessage

                removals = sum(1 for m in v if isinstance(m, RemoveMessage))
            except ImportError:
                removals = 0
            if removals:
                updates[k] = {
                    "operation": "modify",
                    "removals": removals,
                    "additions": len(v) - removals,
                    "items": [_summarize_message(m) for m in v],
                }
            else:
                updates[k] = {
                    "operation": "append",
                    "count": len(v),
                    "items": [_summarize_message(m) for m in v],
                }
        elif isinstance(v, list):
            updates[k] = {
                "operation": "set",
                "type": "list",
                "count": len(v),
                "items": [jsonable_encoder(x) for x in v],
            }
        elif isinstance(v, dict):
            updates[k] = {
                "operation": "set",
                "type": "dict",
                "keys": list(v.keys()),
                "value": jsonable_encoder(v),
            }
        else:
            updates[k] = {
                "operation": "set",
                "type": type(v).__name__,
                "value": jsonable_encoder(v),
                "value_preview": str(v)[:120],
            }
    return updates


def _pick_output(trace: WorkflowTrace) -> Optional[Any]:
    root = next(
        (
            n
            for n in trace.nodes
            if n.parent_run_id is None and n.output is not None and not n.errors
        ),
        None,
    )
    if root is not None:
        return root.output

    for n in reversed(trace.nodes):
        if n.output is None or n.errors:
            continue
        if isinstance(n.output, str) and n.output in _SENTINELS:
            continue
        return n.output

    return None


def _jsonkey(value: Any) -> str:
    try:
        return json.dumps(value, sort_keys=True, default=str)
    except Exception:
        return repr(value)


class LangGraphCapture:
    def __init__(
        self,
        graph: CompiledStateGraph,
        checkpointer_config: Optional[Dict[str, Any]] = None,
        raise_on_error: bool = True,
        bound_tools: Optional[List[Dict[str, Any]]] = None,
        *,
        redact: bool = False,
        max_payload_chars: Optional[int] = None,
        on_partial: Optional[Callable[["WorkflowTrace"], None]] = None,
    ):
        self.graph = graph
        self.checkpointer_config = checkpointer_config or {}
        self.raise_on_error = raise_on_error
        self.bound_tools = bound_tools
        self.redact = redact
        self.max_payload_chars = max_payload_chars
        # Optional sink invoked with the *current* trace when the run raises, so
        # a crash or failure can persist a partial recording. It must not raise.
        self.on_partial = on_partial
        self.trace: Optional[WorkflowTrace] = None

    async def ainvoke(
        self,
        input: Any,
        config: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> WorkflowTrace:
        trace, processor, pre_run_ckpt, config = await self._prepare(input, config)
        stream = self.graph.astream_events(input, config=config, version="v2", **kwargs)
        caught = await self._consume(stream, processor, trace)
        return await self._finalize(trace, processor, pre_run_ckpt, caught=caught)

    async def astream(
        self,
        input: Any,
        config: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ):
        """Record the run while yielding each callback event to the caller.

        Yields ``(event_type, name, data)`` triples — the same events
        ``astream_events(version="v2")`` produces — so callers can stream tokens
        while the recorder captures the full trace. After iteration, the trace
        is available on ``self.trace``.
        """
        trace, processor, pre_run_ckpt, config = await self._prepare(input, config)
        stream = self.graph.astream_events(input, config=config, version="v2", **kwargs)
        caught: Optional[BaseException] = None
        try:
            async for event in stream:
                processor.process_event(event)
                yield event.get("event"), event.get("name"), event.get("data")
        except BaseException as exc:  # pragma: no cover - exercised on graph error
            caught = exc
            self._record_stream_exception(trace, exc)
        finally:
            with contextlib.suppress(Exception):
                await stream.aclose()
        await self._finalize(trace, processor, pre_run_ckpt, caught=caught)

    async def _prepare(
        self, input: Any, config: Optional[Dict[str, Any]]
    ) -> tuple[WorkflowTrace, EventProcessor, Optional[str], Dict[str, Any]]:
        config = dict(config or {})
        trace = WorkflowTrace(
            run_id=uuid4(),
            thread_id=self._thread_id(config),
            start_time=_now(),
            input=jsonable_encoder(input),
        )
        bound_tools, source = self._resolve_bound_tools()
        processor = EventProcessor(
            trace,
            bound_tools=bound_tools,
            bound_tools_source=source,
            redact=self.redact,
            max_payload_chars=self.max_payload_chars,
        )
        pre_run_ckpt = await self._latest_checkpoint_id()
        return trace, processor, pre_run_ckpt, config

    async def _consume(
        self, stream: Any, processor: EventProcessor, trace: WorkflowTrace
    ) -> Optional[BaseException]:
        caught: Optional[BaseException] = None
        try:
            async for event in stream:
                processor.process_event(event)
        except BaseException as exc:
            caught = exc
            self._record_stream_exception(trace, exc)
        finally:
            with contextlib.suppress(Exception):
                await stream.aclose()
        return caught

    async def _finalize(
        self,
        trace: WorkflowTrace,
        processor: EventProcessor,
        pre_run_ckpt: Optional[str],
        *,
        caught: Optional[BaseException] = None,
    ) -> WorkflowTrace:
        trace.end_time = _now()

        if self.checkpointer_config:
            err = await self._enrich_state(trace, processor, pre_run_ckpt)
            trace.state_capture_status = "failed" if err else "ok"
            trace.state_capture_error = err
            try:
                final = await self.graph.aget_state(self.checkpointer_config)
                trace.final_state = jsonable_encoder(final.values)
            except Exception as exc:
                logger.warning("Could not retrieve final state: %s", exc)
        else:
            trace.state_capture_status = "no_checkpointer"
            trace.state_capture_error = None

        try:
            trace.graph_topology = jsonable_encoder(self.graph.get_graph().to_json())
        except Exception as exc:
            logger.warning("Could not extract graph topology: %s", exc)

        self._enrich_tool_records(trace)

        trace.final_output = _pick_output(trace)
        trace.output = trace.final_output

        root = next((n for n in trace.nodes if n.parent_run_id is None), None)
        trace.completed = (
            root is not None and root.end_time is not None and not root.errors
        )
        trace.failed = not trace.completed

        # Gap detection: a record with a start but no end means the capture is
        # incomplete (stream truncated, process aborted, or event never fired).
        self._detect_gaps(trace)

        self.trace = trace

        if caught is not None:
            # Persist a partial recording before propagating, so a failed run
            # is not lost. The sink must not raise into the caller.
            if self.on_partial is not None:
                try:
                    self.on_partial(trace)
                except Exception:  # pragma: no cover - defensive
                    logger.exception("on_partial sink raised; ignoring")
            if self.raise_on_error:
                raise caught.with_traceback(caught.__traceback__)

        return trace

    def _thread_id(self, config: Dict[str, Any]) -> Optional[str]:
        conf = config.get("configurable") or {}
        tid = conf.get("thread_id")
        return str(tid) if tid is not None else None

    def _detect_gaps(self, trace: WorkflowTrace) -> None:
        """Flag the run incomplete when a recorded operation never ended."""
        def _open(records, kind):
            for rec in records:
                if rec.end_time is None and not rec.errors:
                    return f"{kind} {getattr(rec, 'name', None) or getattr(rec, 'tool_name', None) or getattr(rec, 'model_name', None) or rec.run_id} started but never ended"
            return None

        gap = (
            _open(trace.nodes, "node")
            or _open(trace.tool_calls, "tool")
            or _open(trace.llm_calls, "llm")
        )
        # A trace with no root node at all never produced a graph run.
        if gap is None and not trace.nodes:
            gap = "no chain events were captured"
        if gap is not None:
            trace.incomplete = True
            trace.gap_reason = gap

    # ------------------------------------------------------------------
    # Bound-tool discovery (adapter-side; analysis never inspects the graph)
    # ------------------------------------------------------------------
    def _resolve_bound_tools(self) -> tuple[List[Dict[str, Any]], str]:
        """Return ``(tools, source)`` for the tools bound to the model.

        The callback API does not expose ``bind_tools`` arguments. When the
        tools are not supplied explicitly, the nearest recorded fact is the
        graph's ToolNode, which is what agent graphs bind to the model.
        """
        if self.bound_tools is not None:
            return jsonable_encoder(self.bound_tools), "explicit"

        try:
            nodes = getattr(self.graph, "nodes", {}) or {}
        except Exception:
            nodes = {}
        for node in nodes.values():
            bound = getattr(node, "bound", None)
            tools_by_name = getattr(bound, "tools_by_name", None)
            if not tools_by_name:
                continue
            tools: List[Dict[str, Any]] = []
            for tool in tools_by_name.values():
                schema = getattr(tool, "args_schema", None)
                if isinstance(schema, type) and hasattr(schema, "model_json_schema"):
                    try:
                        schema = schema.model_json_schema()
                    except Exception:
                        schema = getattr(tool, "args", None)
                elif hasattr(schema, "model_json_schema"):
                    try:
                        schema = schema.model_json_schema()
                    except Exception:
                        schema = getattr(tool, "args", None)
                tools.append(
                    {
                        "name": getattr(tool, "name", None),
                        "description": getattr(tool, "description", None),
                        "args_schema": jsonable_encoder(schema),
                    }
                )
            if tools:
                return tools, "graph_tool_node"
        return [], "unrecorded"

    # ------------------------------------------------------------------
    # Tool-record enrichment (call after final_state is available)
    # ------------------------------------------------------------------
    def _enrich_tool_records(self, trace: WorkflowTrace) -> None:
        """
        Post-hoc enrichment for failed tools. Solves three problems that
        cannot be solved at callback time:

          1. tool_call_id is not in `on_tool_start.input` for plain tools;
             it comes from the ToolMessage on success. Failed tools never
             reach on_tool_end, so we recover it from final_state.messages.
          2. Retries fire fresh on_tool_start events with the same tool_call_id.
             We group by tool_call_id and assign 1-indexed attempt numbers.
          3. Failed tools have no model_visible_output; the error ToolMessage
             LangGraph creates (handle_tool_errors=True) lives only in state.

        Tool calls execute in the AI message's declared order, and the recorder
        appends tool_calls in that same order, so when several calls share the
        identical (name, args) we pair them with their ids in order rather than
        giving up on the ambiguity.
        """
        # Build (name, args) -> list[tool_call_id] from final_state AIMessages,
        # preserving order so repeated identical calls can be paired in order.
        ai_to_ids: Dict[str, List[str]] = {}
        if trace.final_state:
            for msg in trace.final_state.get("messages", []) or []:
                if isinstance(msg, dict) and msg.get("type") == "ai":
                    for tc in msg.get("tool_calls") or []:
                        key = _jsonkey((tc.get("name"), tc.get("args")))
                        ai_to_ids.setdefault(key, []).append(tc.get("id"))

        # 1. Backfill missing tool_call_id (unambiguous, or ordered when the
        #    counts line up and every shared id is distinct).
        pending: Dict[str, List[ToolCall]] = {}
        for tool in trace.tool_calls:
            if tool.tool_call_id:
                continue
            key = _jsonkey((tool.tool_name, tool.input))
            pending.setdefault(key, []).append(tool)
        for key, tools in pending.items():
            ids = ai_to_ids.get(key) or []
            if not ids:
                continue
            if len(ids) == 1:
                for tool in tools:
                    tool.tool_call_id = ids[0]
                continue
            unordered = sorted(
                tools, key=lambda t: (t.seq if t.seq is not None else 0, t.start_time)
            )
            if len(unordered) == len(ids) and len(set(ids)) == len(ids):
                for tool, call_id in zip(unordered, ids):
                    tool.tool_call_id = call_id

        # 2. Assign attempt numbers within each tool_call_id group
        groups: Dict[str, List[ToolCall]] = {}
        for tool in trace.tool_calls:
            if not tool.tool_call_id:
                continue
            groups.setdefault(tool.tool_call_id, []).append(tool)
        for group in groups.values():
            for idx, tool in enumerate(
                sorted(group, key=lambda t: t.start_time), start=1
            ):
                tool.attempt = idx
                if idx > 1:
                    # A repeated tool_call_id means an earlier attempt was
                    # retried; record the prior attempt's failure as the reason
                    # and stamp it on this attempt's error records.
                    prior = sorted(group, key=lambda t: t.start_time)[idx - 2]
                    reasons = [e.error_message for e in prior.errors if e.error_message]
                    reason = (
                        f"retry after attempt {idx - 1} "
                        f"status={prior.status}"
                        + (f": {reasons[-1]}" if reasons else "")
                    )
                    tool.attempts_reason = reason
                    for err in tool.errors:
                        if err.retry_attempt is None:
                            err.retry_attempt = idx

        # 3. Enrich model-visible output from final_state messages. On a handled
        #    tool error LangGraph never fires on_tool_end for the inner tool, so
        #    the ToolMessage(status="error") it returns exists only in state; fill
        #    the output fields from it so the model-visible error is recorded too.
        if trace.final_state:
            for tool in trace.tool_calls:
                if tool.model_visible_output is not None:
                    continue
                if not tool.tool_call_id:
                    continue
                for msg in trace.final_state.get("messages", []) or []:
                    if (
                        isinstance(msg, dict)
                        and msg.get("tool_call_id") == tool.tool_call_id
                    ):
                        tool.model_visible_output = msg
                        if tool.parsed_output is None and tool.raw_tool_output is None:
                            content = msg.get("content")
                            tool.raw_tool_output = (
                                content
                                if isinstance(content, str)
                                else jsonable_encoder(content)
                            )
                            if isinstance(content, str):
                                try:
                                    parsed = json.loads(content)
                                except (json.JSONDecodeError, TypeError):
                                    parsed = content
                                tool.raw_output = parsed
                                tool.parsed_output = parsed
                                tool.output_type = (
                                    "json"
                                    if not isinstance(parsed, str)
                                    else "string"
                                )
                            else:
                                tool.raw_output = jsonable_encoder(content)
                                tool.parsed_output = tool.raw_output
                                tool.output_type = type(content).__name__
                        if msg.get("status") == "error":
                            if tool.status in ("unknown", "success"):
                                tool.status = "failed"
                        break

    # ------------------------------------------------------------------
    async def _latest_checkpoint_id(self) -> Optional[str]:
        if not self.checkpointer_config:
            return None
        try:
            snap = await self.graph.aget_state(self.checkpointer_config)
            return (snap.config or {}).get("configurable", {}).get("checkpoint_id")
        except Exception:
            return None

    def _record_stream_exception(
        self, trace: WorkflowTrace, exc: BaseException
    ) -> None:
        if trace.errors:
            trace.had_error = True
            return

        open_tool = next(
            (t for t in reversed(trace.tool_calls) if t.end_time is None), None
        )
        open_llm = next(
            (c for c in reversed(trace.llm_calls) if c.end_time is None), None
        )
        open_node = next((n for n in reversed(trace.nodes) if n.end_time is None), None)

        if open_tool is not None:
            target = open_tool
            kind, name = "tool", target.tool_name
            target.status = "failed"
        elif open_llm is not None:
            target = open_llm
            kind, name = "llm", target.model_name
        elif open_node is not None:
            target = open_node
            kind, name = "node", target.name
        else:
            target = None
            kind, name = "workflow", None

        record = ErrorRecord(
            error_type=type(exc).__name__,
            error_message=str(exc),
            traceback=stable_traceback(exc),
            event_type="stream_exception",
            category="unknown",
            run_id=target.run_id if target else trace.run_id,
            parent_run_id=getattr(target, "parent_run_id", None),
            component_kind=kind,
            component_name=name,
            error_time=_now(),
        )
        trace.errors.append(record)
        if target is not None:
            target.errors.append(record)
            target.end_time = record.error_time
        trace.had_error = True

    async def _enrich_state(
        self,
        trace: WorkflowTrace,
        processor: EventProcessor,
        pre_run_ckpt: Optional[str],
    ) -> Optional[str]:
        try:
            # A run that began from an existing checkpoint is a resume.
            trace.resumed_from_checkpoint = pre_run_ckpt
            snapshots: List[StateSnapshot] = []
            async for snap in self.graph.aget_state_history(self.checkpointer_config):
                ckpt_id = (
                    (snap.config or {}).get("configurable", {}).get("checkpoint_id")
                )
                if ckpt_id and ckpt_id == pre_run_ckpt:
                    break
                snapshots.append(
                    StateSnapshot(
                        step=snap.metadata.get("step"),
                        source=snap.metadata.get("source"),
                        values=jsonable_encoder(snap.values),
                        next_nodes=snap.next or [],
                        checkpoint_id=ckpt_id,
                        timestamp=getattr(snap, "created_at", None),
                    )
                )
            processor.set_state_history(snapshots)
            self._attach_node_states(trace, snapshots)
            self._attach_error_snapshots(trace, snapshots)
            return None
        except Exception as exc:
            logger.warning("Could not retrieve state history: %s", exc)
            return f"{type(exc).__name__}: {exc}"

    def _attach_node_states(
        self, trace: WorkflowTrace, snapshots: List[StateSnapshot]
    ) -> None:
        by_step: Dict[int, StateSnapshot] = {
            s.step: s for s in snapshots if s.step is not None
        }
        for node in trace.nodes:
            if node.parent_run_id is None:
                node.state_updates = {}
                continue

            if _state_mutating_payload(node.output) is not None:
                node.state_updates = _state_updates_from_output(node.output)
                step = node.metadata.get("langgraph_step")
                if step is not None:
                    before = by_step.get(step - 1)
                    after = by_step.get(step)
                    if before is not None and node.state_before is None:
                        node.state_before = before.values
                    if after is not None and node.state_after is None:
                        node.state_after = after.values
            else:
                node.state_updates = {}
                if isinstance(node.input, dict):
                    if node.state_before is None:
                        node.state_before = node.input
                    if node.state_after is None:
                        node.state_after = node.input

    def _attach_error_snapshots(
        self, trace: WorkflowTrace, snapshots: List[StateSnapshot]
    ) -> None:
        if not trace.errors or not snapshots:
            return
        for err in trace.errors:
            if err.state_snapshot is not None:
                continue
            step = err.metadata.get("langgraph_step")
            match = None
            if step is not None:
                match = next((s for s in snapshots if s.step == step - 1), None)
            if match is None and err.component_name:
                match = next(
                    (
                        s
                        for s in snapshots
                        if err.component_name in (s.next_nodes or [])
                    ),
                    None,
                )
            err.state_snapshot = (match or snapshots[0]).values

    def invoke(
        self,
        input: Any,
        config: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> WorkflowTrace:
        import anyio

        return anyio.run(self.ainvoke, input, config, **kwargs)

    def to_dict(self) -> Dict[str, Any]:
        if not self.trace:
            raise RuntimeError("No trace available. Run invoke() first.")
        return jsonable_encoder(self.trace)

    def export_json(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=2, default=str)
