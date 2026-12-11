from __future__ import annotations

import json as _json
import logging
import traceback
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from uuid import UUID

from langchain_core.messages import ToolMessage

from .events import (
    ErrorRecord,
    InterruptRecord,
    LLMCall,
    NodeExecution,
    StateSnapshot,
    ToolCall,
    WorkflowTrace,
)
from .utils import capture_value, jsonable_encoder, redact_value

logger = logging.getLogger(__name__)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _first_parent(event: Dict[str, Any]) -> Optional[UUID]:
    parents = event.get("parent_ids") or []
    return parents[0] if parents else None


def _format_exception(exc: BaseException) -> str:
    return "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))


def _classify_error(exc: Optional[BaseException]) -> str:
    """
    Best-effort category based on the exception TYPE only.
    A manually-raised TimeoutError gets category="timeout" — this is
    a hint about what *kind* of failure the exception type suggests,
    not proof that an external timeout occurred. The original
    error_type/error_message are preserved unchanged.
    """
    if exc is None:
        return "unknown"
    try:
        import asyncio

        if isinstance(exc, asyncio.CancelledError):
            return "cancelled"
    except ImportError:
        pass
    if isinstance(exc, TimeoutError):
        return "timeout"
    try:
        from json import JSONDecodeError

        if isinstance(exc, JSONDecodeError):
            return "serialization"
    except ImportError:
        pass
    if isinstance(exc, UnicodeError):
        return "serialization"
    return "tool_execution"


def _is_empty_output(tool: ToolCall) -> bool:
    value = tool.parsed_output if tool.parsed_output is not None else tool.raw_output
    if tool.output is None:
        return False
    if tool.output_type == "none":
        return True
    if value is None and tool.output_type in ("json", "string"):
        return True
    if value == "" and tool.output_type in ("json", "string"):
        return True
    if isinstance(value, (list, dict)) and len(value) == 0:
        return True
    return False


def _extract_model_info(event: Dict[str, Any]) -> Dict[str, Any]:
    data = event.get("data") or {}
    serialized = data.get("serialized") or {}
    metadata = event.get("metadata") or {}
    id_params = serialized.get("_identifying_params") or {}

    model_name = (
        serialized.get("name")
        or serialized.get("model_name")
        or serialized.get("model")
        or id_params.get("model_name")
        or id_params.get("model")
        or metadata.get("ls_model_name")
    )
    if not model_name:
        ids = serialized.get("id")
        if isinstance(ids, list) and ids:
            model_name = ids[-1]

    provider = metadata.get("ls_provider")
    if not provider:
        ids = serialized.get("id")
        if isinstance(ids, list) and len(ids) >= 3:
            provider = ids[2]

    return {
        "model_name": model_name,
        "provider": provider,
        "llm_config": dict(id_params),
        "temperature": id_params.get("temperature") or metadata.get("ls_temperature"),
        "max_tokens": (
            id_params.get("max_tokens")
            or id_params.get("max_output_tokens")
            or metadata.get("ls_max_tokens")
        ),
        "stop": id_params.get("stop") or id_params.get("stop_sequences"),
        "seed": id_params.get("seed"),
        "tool_choice": id_params.get("tool_choice"),
        "response_format": id_params.get("response_format"),
        "context_window_tokens": (
            id_params.get("max_context_tokens")
            or id_params.get("context_window")
            or id_params.get("context_length")
            or metadata.get("ls_context_window")
        ),
    }


def _normalize_prompts(raw: Any) -> Any:
    if not isinstance(raw, dict):
        return jsonable_encoder(raw)
    msgs = raw.get("messages")
    if not isinstance(msgs, list) or not msgs:
        return jsonable_encoder(raw)
    if isinstance(msgs[0], list):
        rest = {k: v for k, v in raw.items() if k != "messages"}
        if len(msgs) == 1:
            return {**jsonable_encoder(rest), "messages": jsonable_encoder(msgs[0])}
        return {
            **jsonable_encoder(rest),
            "batches": [jsonable_encoder(b) for b in msgs],
        }
    return jsonable_encoder(raw)


def _build_error_record(
    event: Dict[str, Any],
    component_kind: str,
    component_name: Optional[str] = None,
    start_time: Optional[datetime] = None,
    input_payload: Any = None,
) -> ErrorRecord:
    data = event.get("data") or {}
    exc = data.get("error")

    if isinstance(exc, BaseException):
        error_type = type(exc).__name__
        error_message = str(exc)
        tb = _format_exception(exc)
    else:
        error_type = type(exc).__name__ if exc is not None else "UnknownError"
        error_message = str(exc) if exc is not None else "Unknown error"
        tb = data.get("traceback") or None

    known = {"error", "input", "output", "serialized", "traceback"}
    raw_extra = {k: v for k, v in data.items() if k not in known}
    raw_input = input_payload if input_payload is not None else data.get("input")

    # Error records are a common leak point (a failed auth call carries the
    # key). Redact the normalized record; raw_events keeps the original.
    redacted_input, _ = redact_value(jsonable_encoder(raw_input))
    redacted_extra, _ = redact_value(jsonable_encoder(raw_extra))

    return ErrorRecord(
        error_type=error_type,
        error_message=error_message,
        traceback=tb,
        event_type=event.get("event", "unknown"),
        category=_classify_error(exc),
        run_id=event["run_id"],
        parent_run_id=_first_parent(event),
        component_name=component_name or event.get("name"),
        component_kind=component_kind,
        start_time=start_time,
        input=redacted_input,
        metadata=jsonable_encoder(event.get("metadata") or {}),
        tags=event.get("tags") or [],
        extra=redacted_extra,
    )


def _extract_text_from_output(output: Any) -> Optional[str]:
    """Best-effort final assistant text from a ChatResult/LLMResult/message/dict."""
    try:
        # A streaming run's on_chat_model_end carries the assembled AIMessage
        # directly, not a ChatResult.
        content = getattr(output, "content", None)
        if content is not None and not hasattr(output, "generations"):
            return _content_to_text(content)
        if hasattr(output, "generations"):
            gens = output.generations
            gen = gens[0][0] if gens and isinstance(gens[0], list) else gens[0]
            msg = getattr(gen, "message", None)
            content = getattr(msg, "content", None) if msg is not None else None
            if content is None:
                content = getattr(gen, "text", None)
            return _content_to_text(content)
        if isinstance(output, dict):
            gens = output.get("generations")
            if isinstance(gens, list) and gens and isinstance(gens[0], list) and gens[0]:
                g = gens[0][0]
                if isinstance(g, dict):
                    msg = g.get("message") or {}
                    content = msg.get("content") if isinstance(msg, dict) else None
                    if content is None and isinstance(g.get("text"), str):
                        return g["text"]
                    return _content_to_text(content)
            if "content" in output:
                return _content_to_text(output.get("content"))
    except (IndexError, AttributeError, TypeError):
        return None
    return None


def _content_to_text(content: Any) -> Optional[str]:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            b.get("text", "")
            for b in content
            if isinstance(b, dict) and isinstance(b.get("text"), str)
        ]
        return "".join(parts)
    if content is None:
        return None
    return str(content)


class EventProcessor:
    def __init__(
        self,
        trace: WorkflowTrace,
        *,
        bound_tools: Optional[List[Dict[str, Any]]] = None,
        bound_tools_source: str = "unrecorded",
        redact: bool = False,
        max_payload_chars: Optional[int] = None,
    ):
        self.trace = trace
        self._run_stack: List[UUID] = []
        self._node_runs: Dict[UUID, NodeExecution] = {}
        self._tool_runs: Dict[UUID, ToolCall] = {}
        self._llm_runs: Dict[UUID, LLMCall] = {}
        self._llm_stream: Dict[UUID, List[str]] = {}
        self._bound_tools = list(bound_tools or [])
        self._bound_tools_source = bound_tools_source
        self._redact = redact
        self._max_payload_chars = max_payload_chars
        # Strictly monotonic per-run sequence, assigned in arrival order.
        self._seq = 0
        # Idempotency: (event, run_id) already applied, so a duplicate event
        # delivered twice does not create a second record.
        self._seen_events: set[tuple[str, str]] = set()

    def _next_seq(self) -> int:
        seq = self._seq
        self._seq += 1
        return seq

    def _capture(self, obj: Any) -> tuple[Any, bool, bool]:
        """Deep snapshot + optional redaction/truncation at event time."""
        value, redacted, truncated = capture_value(
            obj,
            redact=self._redact,
            max_chars=self._max_payload_chars,
        )
        if redacted:
            self.trace.redacted = True
        if truncated:
            self.trace.truncated = True
        return value, redacted, truncated

    def _resolve_parent(self, event: Dict[str, Any]) -> Optional[UUID]:
        if self._run_stack:
            return self._run_stack[-1]
        return _first_parent(event)

    def _push(self, run_id: UUID) -> None:
        self._run_stack.append(run_id)

    def _pop(self, run_id: UUID) -> None:
        if run_id in self._run_stack:
            self._run_stack.remove(run_id)

    def process_event(self, event: Dict[str, Any]) -> None:
        # Idempotency: ignore an exact duplicate delivery of the same lifecycle
        # event (start/end/error), which is unique per run_id. Streaming/token
        # events legitimately repeat for one run_id and are never deduped.
        kind = str(event.get("event"))
        rid = str(event.get("run_id"))
        dedupe = kind.endswith(("_start", "_end", "_error"))
        key = (kind, rid)
        if dedupe and rid != "None" and key in self._seen_events:
            logger.debug("ignoring duplicate event %s", key)
            return
        if dedupe:
            self._seen_events.add(key)
        # Raw payloads are the source of truth: keep every event, untruncated,
        # before deriving records from it.
        self.trace.raw_events.append(jsonable_encoder(event))
        try:
            self._process_event(event)
        except Exception:
            logger.exception(
                "processor failed on event=%s name=%s",
                event.get("event"),
                event.get("name"),
            )

    def _process_event(self, event: Dict[str, Any]) -> None:
        kind = event.get("event")
        if kind == "on_chain_start":
            self._on_chain_start(event)
        elif kind == "on_chain_end":
            self._on_chain_end(event)
        elif kind == "on_tool_start":
            self._on_tool_start(event)
        elif kind == "on_tool_end":
            self._on_tool_end(event)
        elif kind in ("on_llm_start", "on_chat_model_start"):
            self._on_llm_start(event)
        elif kind in ("on_llm_end", "on_chat_model_end"):
            self._on_llm_end(event)
        elif kind in ("on_llm_stream", "on_chat_model_stream"):
            self._on_llm_stream(event)
        elif kind in ("on_llm_new_token",):
            self._on_llm_stream(event)
        elif kind == "on_chain_stream":
            self._on_chain_stream(event)
        elif kind == "on_chain_error":
            self._on_chain_error(event)
        elif kind == "on_tool_error":
            self._on_tool_error(event)
        elif kind == "on_llm_error":
            self._on_llm_error(event)

    def _on_chain_start(self, event: Dict[str, Any]) -> None:
        parent = self._resolve_parent(event)
        self._push(event["run_id"])
        data = event.get("data") or {}
        node_input, redacted, truncated = self._capture(data.get("input"))
        node = NodeExecution(
            name=event.get("name", "unknown"),
            run_id=event["run_id"],
            parent_run_id=parent,
            seq=self._next_seq(),
            start_time=_now(),
            input=node_input,
            metadata=event.get("metadata") or {},
            tags=event.get("tags") or [],
            redacted=redacted,
            truncated=truncated,
        )
        self._node_runs[event["run_id"]] = node
        self.trace.nodes.append(node)

    def _on_chain_end(self, event: Dict[str, Any]) -> None:
        self._pop(event["run_id"])
        data = event.get("data") or {}
        node = self._node_runs.get(event["run_id"])
        if not node:
            return
        node.end_time = _now()
        node_output, redacted, truncated = self._capture(data.get("output"))
        node.output = node_output
        node.redacted = node.redacted or redacted
        node.truncated = node.truncated or truncated

    def _assign_streamed_output(self, name: str, output: Any) -> bool:
        """Attach a node output seen only in an ``on_chain_stream`` chunk.

        LangGraph emits no ``on_chain_end`` for a node when a sibling
        routing function raises in the same superstep, but it does emit the
        node's return value in the graph's ``on_chain_stream`` chunk. Without
        this, a completed node's output (and every state update derived from
        it) is silently lost on mid-superstep failures.
        """
        candidates = [
            n for n in self.trace.nodes if n.name == name and n.output is None
        ]
        if not candidates:
            return False
        node = candidates[-1]
        captured, redacted, truncated = self._capture(output)
        node.output = captured
        node.redacted = node.redacted or redacted
        node.truncated = node.truncated or truncated
        if node.end_time is None:
            node.end_time = _now()
        return True

    def _on_chain_stream(self, event: Dict[str, Any]) -> None:
        chunk = (event.get("data") or {}).get("chunk")
        if not isinstance(chunk, dict) or not chunk:
            return
        # Interrupts arrive as an ``__interrupt__`` key in the graph chunk.
        if "__interrupt__" in chunk:
            self._capture_interrupts(event, chunk["__interrupt__"])
        node_names = {n.name for n in self.trace.nodes}
        root_names = {n.name for n in self.trace.nodes if n.parent_run_id is None}
        keys = set(chunk)
        # Graph-level stream: emitted by the root chain and keyed by node name.
        if event.get("name") in root_names and keys <= node_names:
            for node_name, output in chunk.items():
                self._assign_streamed_output(node_name, output)
            return
        # Node-level stream: the chunk is this node's return value.
        name = event.get("name")
        if isinstance(name, str):
            self._assign_streamed_output(name, chunk)

    def _capture_interrupts(self, event: Dict[str, Any], payload: Any) -> None:
        items = payload if isinstance(payload, (list, tuple)) else [payload]
        for item in items:
            if isinstance(item, dict):
                iid = item.get("id")
                value = item.get("value")
            else:
                iid = getattr(item, "id", None)
                value = getattr(item, "value", None)
            captured, redacted, truncated = self._capture(value)
            self.trace.interrupts.append(
                InterruptRecord(
                    interrupt_id=str(iid) if iid is not None else None,
                    value=captured,
                    node_name=event.get("name"),
                    run_id=event.get("run_id"),
                    captured_at=_now(),
                )
            )

    def _on_chain_error(self, event: Dict[str, Any]) -> None:
        self._pop(event["run_id"])
        node = self._node_runs.get(event["run_id"])
        record = _build_error_record(
            event,
            component_kind="node",
            component_name=node.name if node else event.get("name"),
            start_time=node.start_time if node else None,
            input_payload=node.input if node else None,
        )
        if node:
            node.errors.append(record)
            node.end_time = record.error_time
        self.trace.errors.append(record)
        self.trace.had_error = True

    def _on_tool_start(self, event: Dict[str, Any]) -> None:
        parent = self._resolve_parent(event)
        self._push(event["run_id"])
        data = event.get("data") or {}
        serialized = data.get("serialized") or {}
        input_data = data.get("input")
        metadata = event.get("metadata") or {}
        tool_call_id = (
            input_data.get("tool_call_id") if isinstance(input_data, dict) else None
        ) or metadata.get("tool_call_id")
        tool_input, redacted, truncated = self._capture(input_data)
        tool = ToolCall(
            tool_name=serialized.get("name") or event.get("name", "unknown"),
            tool_call_id=tool_call_id,
            run_id=event["run_id"],
            parent_run_id=parent,
            seq=self._next_seq(),
            start_time=_now(),
            input=tool_input,
            tool_metadata=serialized,
            status="unknown",
            attempt=1,
            redacted=redacted,
            truncated=truncated,
        )
        self._tool_runs[event["run_id"]] = tool
        self.trace.tool_calls.append(tool)

    def _on_tool_end(self, event: Dict[str, Any]) -> None:
        self._pop(event["run_id"])
        data = event.get("data") or {}
        tool = self._tool_runs.get(event["run_id"])
        if not tool:
            return
        tool.end_time = _now()
        if tool.start_time:
            tool.duration_ms = int(
                (tool.end_time - tool.start_time).total_seconds() * 1000
            )
        live_output = data.get("output")
        if isinstance(live_output, ToolMessage) and not tool.tool_call_id:
            tool.tool_call_id = live_output.tool_call_id
        # Classify from the live object (extracts the exact string / JSON), then
        # replace with a detached snapshot so later mutation cannot rewrite it.
        tool.output = live_output
        self._classify_tool_output(tool)
        output_snap, redacted, truncated = self._capture(tool.output)
        tool.output = output_snap
        tool.redacted = tool.redacted or redacted
        tool.truncated = tool.truncated or truncated

    def _classify_tool_output(self, tool: ToolCall) -> None:
        if tool.output is None:
            if tool.errors:
                tool.status = "failed"
            return

        tool.model_visible_output = jsonable_encoder(tool.output)

        if isinstance(tool.output, ToolMessage):
            content = tool.output.content
            # Exact value before any parsing/serialization.
            tool.raw_tool_output = (
                content if isinstance(content, str) else jsonable_encoder(content)
            )
            if isinstance(content, str):
                try:
                    tool.raw_output = _json.loads(content)
                    tool.parsed_output = tool.raw_output
                    tool.output_type = "json"
                except (_json.JSONDecodeError, TypeError):
                    tool.raw_output = content
                    tool.parsed_output = content
                    tool.output_type = "string"
            elif content is None:
                tool.raw_output = None
                tool.parsed_output = None
                tool.output_type = "none"
            else:
                tool.raw_output = jsonable_encoder(content)
                tool.parsed_output = tool.raw_output
                tool.output_type = type(content).__name__
        else:
            tool.raw_tool_output = jsonable_encoder(tool.output)
            tool.raw_output = jsonable_encoder(tool.output)
            tool.parsed_output = tool.raw_output
            tool.output_type = type(tool.output).__name__

        tool.status = "empty" if _is_empty_output(tool) else "success"

        # Structured HTTP status, if the tool returned an API-shaped payload.
        parsed = tool.parsed_output
        if isinstance(parsed, dict):
            for key in ("status_code", "statusCode", "http_status", "httpStatus"):
                val = parsed.get(key)
                if isinstance(val, int):
                    tool.http_status = val
                    break

        # Redact the structured forms too (raw string / parsed / model-visible).
        if self._redact:
            for attr in ("raw_tool_output", "raw_output", "parsed_output",
                         "model_visible_output"):
                val = getattr(tool, attr)
                if val is None:
                    continue
                red, changed = redact_value(val)
                if changed:
                    setattr(tool, attr, red)
            if tool.redacted:
                self.trace.redacted = True

    def _on_tool_error(self, event: Dict[str, Any]) -> None:
        self._pop(event["run_id"])
        tool = self._tool_runs.get(event["run_id"])
        record = _build_error_record(
            event,
            component_kind="tool",
            component_name=tool.tool_name if tool else event.get("name"),
            start_time=tool.start_time if tool else None,
            input_payload=(
                tool.input if tool else (event.get("data") or {}).get("input")
            ),
        )
        if tool:
            tool.status = "failed"
            tool.errors.append(record)
            tool.end_time = record.error_time
            if tool.start_time:
                tool.duration_ms = int(
                    (record.error_time - tool.start_time).total_seconds() * 1000
                )
        self.trace.errors.append(record)
        self.trace.had_error = True

    def _on_llm_start(self, event: Dict[str, Any]) -> None:
        parent = self._resolve_parent(event)
        self._push(event["run_id"])
        data = event.get("data") or {}
        info = _extract_model_info(event)
        raw_prompts = data.get("input") or event.get("input")
        prompts, redacted, truncated = self._capture(
            _normalize_prompts(raw_prompts)
        )
        call = LLMCall(
            model_name=info["model_name"],
            provider=info["provider"],
            seq=self._next_seq(),
            llm_config=info["llm_config"],
            temperature=info["temperature"],
            max_tokens=info["max_tokens"],
            stop=jsonable_encoder(info["stop"]),
            seed=info["seed"],
            tool_choice=jsonable_encoder(info["tool_choice"]),
            response_format=jsonable_encoder(info["response_format"]),
            context_window_tokens=info["context_window_tokens"],
            run_id=event["run_id"],
            parent_run_id=parent,
            start_time=_now(),
            prompts=prompts,
            bound_tools=list(self._bound_tools),
            bound_tools_source=self._bound_tools_source,
            redacted=redacted,
            truncated=truncated,
        )
        self._llm_runs[event["run_id"]] = call
        self.trace.llm_calls.append(call)

    def _on_llm_end(self, event: Dict[str, Any]) -> None:
        self._pop(event["run_id"])
        data = event.get("data") or {}
        call = self._llm_runs.get(event["run_id"])
        if not call:
            return
        call.end_time = _now()
        output = data.get("output")
        captured, redacted, truncated = self._capture(output)
        call.responses = captured
        call.redacted = call.redacted or redacted
        call.truncated = call.truncated or truncated

        gen_info: Dict[str, Any] = {}
        usage: Optional[Dict[str, Any]] = None
        served_model: Optional[str] = None

        if hasattr(output, "generations"):
            try:
                gens = output.generations
                gen = gens[0][0] if gens and isinstance(gens[0], list) else gens[0]
                gen_info = dict(getattr(gen, "generation_info", {}) or {})
                msg = getattr(gen, "message", None)
                if msg is not None:
                    usage = getattr(msg, "usage_metadata", None) or (
                        getattr(msg, "response_metadata", None) or {}
                    ).get("token_usage")
                    rm = getattr(msg, "response_metadata", None) or {}
                    served_model = rm.get("model_name") or rm.get("model")
                llm_out = getattr(output, "llm_output", None) or {}
                served_model = (
                    served_model or llm_out.get("model_name") or llm_out.get("model")
                )
            except (IndexError, AttributeError):
                pass

        if usage is None and hasattr(output, "usage_metadata"):
            usage = getattr(output, "usage_metadata", None)
            rm = getattr(output, "response_metadata", None) or {}
            if usage is None:
                usage = rm.get("token_usage") or rm.get("usage_metadata")
            served_model = served_model or rm.get("model_name") or rm.get("model")

        if usage is None and isinstance(output, dict):
            gen_info = output.get("generation_info") or {}
            rm = output.get("response_metadata") or {}
            usage = (
                gen_info.get("token_usage")
                or gen_info.get("usage_metadata")
                or output.get("usage_metadata")
                or rm.get("token_usage")
            )
            served_model = served_model or rm.get("model_name") or rm.get("model")

        call.generation_info = gen_info
        if usage:
            call.token_usage = {
                k: int(v) for k, v in usage.items() if isinstance(v, (int, float))
            }
        if served_model:
            call.model_name = served_model

        # Prompt tokens for the context-window comparison (1.15).
        for key in ("prompt_tokens", "input_tokens"):
            val = call.token_usage.get(key)
            if isinstance(val, int):
                call.prompt_tokens = val
                break

        # Streaming assembly check (1.17).
        chunks = self._llm_stream.pop(event["run_id"], None)
        if chunks:
            call.streamed_text = "".join(chunks)
            call.stream_chunk_count = len(chunks)
            final_text = _extract_text_from_output(output)
            if final_text is not None:
                call.streamed_equals_response = (
                    call.streamed_text.strip() == final_text.strip()
                )

    def _on_llm_stream(self, event: Dict[str, Any]) -> None:
        """Accumulate partial text from stream events for the assembly check."""
        run_id = event.get("run_id")
        chunk = (event.get("data") or {}).get("chunk")
        text: Optional[str] = None
        if isinstance(chunk, str):
            text = chunk
        else:
            # ChatGenerationChunk / AIMessageChunk
            content = getattr(chunk, "content", None)
            if content is None and isinstance(chunk, dict):
                content = chunk.get("content") or (chunk.get("text"))
            if isinstance(content, str):
                text = content
            elif isinstance(content, list):
                text = "".join(
                    b.get("text", "")
                    for b in content
                    if isinstance(b, dict) and isinstance(b.get("text"), str)
                )
        if text is None:
            return
        self._llm_stream.setdefault(run_id, []).append(text)

    def _on_llm_error(self, event: Dict[str, Any]) -> None:
        self._pop(event["run_id"])
        call = self._llm_runs.get(event["run_id"])
        record = _build_error_record(
            event,
            component_kind="llm",
            component_name=call.model_name if call else event.get("name"),
            start_time=call.start_time if call else None,
            input_payload=(
                call.prompts if call else (event.get("data") or {}).get("input")
            ),
        )
        if call:
            call.errors.append(record)
            call.end_time = record.error_time
        self.trace.errors.append(record)
        self.trace.had_error = True

    def set_state_history(self, snapshots: List[StateSnapshot]) -> None:
        self.trace.state_history = snapshots
