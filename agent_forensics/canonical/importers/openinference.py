"""OpenInference (Arize) importer: span-list JSON -> canonical trace.

Reads the ``llm.*`` attribute family (``llm.input_messages.*``,
``llm.output_messages.*``, ``llm.tools.*``, span-level ``llm.finish_reason``)
as well as JSON-encoded ``input.value`` / ``output.value`` payloads. The
conventions are in Development status: renamed attributes go through
``ALIASES``, unknown ``llm.*`` attributes are ignored and listed in
``trace.import_warnings``. Imported steps are ``parsed_only`` unless the span
carries a raw response.

Dotted attribute keys may arrive either as nested JSON objects (one object per
message part, as in the reference examples) or as flat ``llm.input_messages.N.``
keys; both are accepted.
"""

from __future__ import annotations

import json
from typing import Any, Optional

from ..providers import provider_from_model
from ..schema import (
    CanonicalToolCall,
    LLMOutput,
    LLMRequest,
    LLMStep,
    LLMUsage,
    Message,
    RunInfo,
    Step,
    ToolDefinition,
    ToolStep,
    Trace,
)

PINNED_SEMCONV_VERSION = "openinference-llm-semconv/development"

ALIASES: dict[str, tuple[str, ...]] = {
    "llm.model_name": ("llm.model",),
    "llm.finish_reason": ("llm.response.finish_reason",),
    "llm.token_count.prompt": ("llm.token_count.input",),
    "llm.token_count.completion": ("llm.token_count.output",),
    "llm.provider": ("llm.system",),
}

KNOWN_ATTRIBUTES = frozenset(
    {
        "llm.model_name",
        "llm.model",
        "llm.finish_reason",
        "llm.response.finish_reason",
        "llm.provider",
        "llm.system",
        "llm.token_count.prompt",
        "llm.token_count.input",
        "llm.token_count.completion",
        "llm.token_count.output",
        "llm.input_messages",
        "llm.output_messages",
        "llm.tools",
        "input.value",
        "input.mime_type",
        "output.value",
        "output.mime_type",
        "raw.response",
    }
)


def _lookup(attrs: dict[str, Any], name: str) -> Any:
    if name in attrs:
        return attrs[name]
    for alias in ALIASES.get(name, ()):
        if alias in attrs:
            return attrs[alias]
    return None


def _collect_spans(payload: Any) -> list[dict]:
    """Plain span list, ``{"spans": [...]}``, or an OTLP/JSON export.

    The OTLP shape is the one competitor tools ingest, and the same file is
    re-imported by the round-trip test, so both layouts are read.
    """
    if isinstance(payload, list):
        return [s for s in payload if isinstance(s, dict)]
    if not isinstance(payload, dict):
        return []
    if isinstance(payload.get("spans"), list):
        return [s for s in payload["spans"] if isinstance(s, dict)]
    spans: list[dict] = []
    for resource in payload.get("resourceSpans") or payload.get("resource_spans") or []:
        resource_attrs = _span_attr_map(resource.get("resource", {}))
        for scope in resource.get("scopeSpans") or resource.get("instrumentationLibrarySpans") or []:
            for span in scope.get("spans") or []:
                if not isinstance(span, dict):
                    continue
                item = dict(span)
                item["attributes"] = {
                    **resource_attrs,
                    **_span_attr_map(span),
                }
                spans.append(item)
    return spans


def _span_attr_map(node: dict) -> dict[str, Any]:
    """Attributes as a flat mapping, from an OTLP list or a plain dict."""
    own = node.get("attributes") or {}
    if isinstance(own, dict):
        return dict(own)
    out: dict[str, Any] = {}
    for item in own:
        if not isinstance(item, dict) or not item.get("key"):
            continue
        value = item.get("value") or {}
        for kind in ("stringValue", "intValue", "doubleValue", "boolValue"):
            if kind in value:
                out[item["key"]] = value[kind]
                break
        else:
            if "arrayValue" in value:
                out[item["key"]] = value["arrayValue"].get("values") or []
    return out


def _flat(attrs: dict[str, Any]) -> dict[str, Any]:
    """Expand ``{"llm.input_messages.0.message.content": x}`` style keys."""
    out: dict[str, Any] = {}
    for key, value in attrs.items():
        out[key] = value
    return out


def _message_list(attrs: dict[str, Any], which: str) -> list[Message]:
    nested = attrs.get(f"llm.{which}_messages")
    if isinstance(nested, str):
        nested = _decode_json(nested)
    if isinstance(nested, list):
        out: list[Message] = []
        for item in nested:
            if isinstance(item, dict):
                out.append(_message(item))
        if out:
            return out
    # Flat form: llm.<which>_messages.N.message.role / .content / tool_calls...
    prefix = f"llm.{which}_messages."
    groups: dict[int, dict[str, Any]] = {}
    for key, value in attrs.items():
        if not key.startswith(prefix):
            continue
        rest = key[len(prefix):]
        head, _, tail = rest.partition(".")
        if not head.isdigit():
            continue
        groups.setdefault(int(head), {})[tail] = value
    out = []
    for index in sorted(groups):
        fields = groups[index]
        out.append(
            Message(
                role=str(fields.get("message.role") or "user"),
                content=fields.get("message.content", ""),
            )
        )
    return out


def _message(item: dict) -> Message:
    msg = item.get("message") if isinstance(item.get("message"), dict) else item
    # The message object may carry dotted keys verbatim ("message.role"); both
    # shapes describe the same message.
    if "role" not in msg:
        msg = {
            key[len("message."):]: value
            for key, value in msg.items()
            if key.startswith("message.")
        } or msg
    content = msg.get("content")
    if content is None:
        # OpenInference serialises content as message.contents.N.message_content_text.
        parts = sorted(
            (k, v)
            for k, v in msg.items()
            if k.startswith("contents.") and k.endswith(".message_content_text")
        )
        content = "".join(str(v) for _, v in parts if v is not None)
    calls: list[CanonicalToolCall] = []
    for i, tc in enumerate(msg.get("tool_calls") or []):
        if not isinstance(tc, dict):
            continue
        name = tc.get("tool_call.function.name") or tc.get("name")
        args = tc.get("tool_call.function.arguments") or tc.get("arguments")
        raw = args if isinstance(args, str) else (json.dumps(args, sort_keys=True) if args is not None else None)
        parsed = None
        if raw is not None:
            try:
                parsed = json.loads(raw)
            except ValueError:
                parsed = None
        calls.append(
            CanonicalToolCall(
                call_id=tc.get("tool_call.id") or tc.get("id"),
                name=name,
                raw_arguments=raw,
                parsed_arguments=parsed,
                parse_error=None if parsed is not None or raw is None else "invalid JSON",
            )
        )
    return Message(role=str(msg.get("role") or "assistant"), content=content, tool_calls=calls)


def _tools(attrs: dict[str, Any]) -> list[ToolDefinition]:
    tools = _decode_json(attrs.get("llm.tools"))
    if isinstance(tools, dict):
        tools = list(tools.values())
    out: list[ToolDefinition] = []
    for item in tools or []:
        if not isinstance(item, dict):
            continue
        fn = item.get("tool.json_schema") if isinstance(item.get("tool.json_schema"), dict) else item
        name = fn.get("name") or item.get("tool.function.name")
        if not isinstance(name, str):
            continue
        out.append(
            ToolDefinition(
                name=name,
                description=fn.get("description"),
                parameters_schema=fn.get("parameters") if isinstance(fn.get("parameters"), dict) else None,
            )
        )
    return out


def _decode_json(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            return value
    return value


def _as_int(value: Any) -> Optional[int]:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            return None
    return None


def _is_tool_span(attrs: dict[str, Any]) -> bool:
    kind = attrs.get("openinference.span.kind")
    if isinstance(kind, str) and kind.upper() == "TOOL":
        return True
    # A tool span that failed is written with kind ERROR; the tool slots tell
    # it apart from a failed LLM span.
    return isinstance(kind, str) and kind.upper() == "ERROR" and bool(
        attrs.get("tool.name") or attrs.get("tool.id")
    )


def _tool_step(step_id: str, span: dict, attrs: dict[str, Any], index: int) -> Step:
    kind = attrs.get("openinference.span.kind")
    failed = isinstance(kind, str) and kind.upper() == "ERROR"
    error = None
    if failed:
        error = str(attrs.get("error.message") or attrs.get("error.type") or "tool span error")
    args = _decode_json(attrs.get("input.value"))
    result = _decode_json(attrs.get("output.value"))
    start = span.get("start_time") or span.get("startTime")
    end = span.get("end_time") or span.get("endTime")
    return Step(
        step_id=step_id,
        parent_id=None,
        index=index,
        type="tool_call",
        started_at=str(start) if start is not None else None,
        ended_at=str(end) if end is not None else None,
        capture_level="parsed_only",
        tool_call=ToolStep(
            name=attrs.get("tool.name") if isinstance(attrs.get("tool.name"), str) else None,
            call_id=str(attrs.get("tool.id")) if attrs.get("tool.id") is not None else None,
            arguments=args,
            raw_output=result,
            error=error,
        ),
    )


def import_openinference(payload: Any, run_id: Optional[str] = None) -> Trace:
    spans = _collect_spans(payload)
    warnings: list[str] = []
    hints: list[str] = [
        "imported from OpenInference: only llm.* semantic-convention attributes were read",
    ]
    steps: list[Step] = []
    for span in spans:
        attrs = _flat(span.get("attributes") or {})
        for key in sorted(attrs):
            if key.startswith("llm.") and key not in KNOWN_ATTRIBUTES and not key.startswith(
                ("llm.input_messages.", "llm.output_messages.", "llm.tools.", "llm.token_count.")
            ):
                warnings.append(f"unknown attribute ignored: {key}")
        model = _lookup(attrs, "llm.model_name")
        provider_raw = _lookup(attrs, "llm.provider")
        provider = provider_from_model(str(model)) if model else "other"
        if isinstance(provider_raw, str) and provider_raw.lower() in (
            "openai",
            "anthropic",
            "gemini",
            "google",
            "mistral",
            "ollama",
        ):
            provider = {"google": "gemini"}.get(provider_raw.lower(), provider_raw.lower())  # type: ignore[assignment]
        inputs = _message_list(attrs, "input")
        outputs = _message_list(attrs, "output")
        if not inputs and isinstance(attrs.get("input.value"), str):
            inputs = [Message(role="user", content=attrs["input.value"])]
        flat_output: Optional[str] = None
        if isinstance(attrs.get("output.value"), str):
            flat_output = attrs["output.value"]
        if not outputs and flat_output is not None:
            outputs = [Message(role="assistant", content=flat_output)]
        elif flat_output is not None and not any(
            isinstance(msg.content, str) and msg.content.strip() for msg in outputs
        ):
            # The span's flat value column carries the text (or the tool call the
            # model emitted as JSON) when the parsed message objects hold none.
            # It is only a fallback: message content and parsed tool calls win.
            decoded = _decode_json(flat_output)
            calls: list[CanonicalToolCall] = []
            if isinstance(decoded, dict):
                # The exporter writes the model's text and its tool calls as a
                # JSON object under output.value (the convention's text slot).
                text = str(decoded.get("content", "") or "")
                for i, tc in enumerate(decoded.get("tool_calls") or []):
                    if not isinstance(tc, dict):
                        continue
                    args = tc.get("arguments", tc.get("args"))
                    raw = args if isinstance(args, str) else json.dumps(args, sort_keys=True)
                    try:
                        json.loads(raw)
                    except (TypeError, ValueError):
                        continue
                    calls.append(
                        CanonicalToolCall(
                            call_id=tc.get("id") or tc.get("call_id"),
                            name=tc.get("name"),
                            raw_arguments=raw,
                            parsed_arguments=json.loads(raw) if raw else None,
                        )
                    )
                outputs[0] = Message(role="assistant", content=text, tool_calls=calls)
            else:
                outputs[0] = Message(role="assistant", content=flat_output)
        raw = _decode_json(attrs.get("raw.response"))
        text = "".join(str(m.content) for m in outputs if isinstance(m.content, str))
        tool_calls = [tc for m in outputs for tc in m.tool_calls]
        finish = _lookup(attrs, "llm.finish_reason")
        span_kind = attrs.get("openinference.span.kind")
        span_error = None
        if isinstance(span_kind, str) and span_kind.upper() == "ERROR":
            # OTLP/JSON omits an unset enum (STATUS_CODE_UNSET = 0) and drops
            # STATUS_CODE_ERROR (2) on some exporters, so the span kind carries it.
            span_error = (
                str(attrs.get("error.message"))
                if attrs.get("error.message")
                else str(attrs.get("error.type") or "error")
            )
        call_count = sum(1 for st in steps if st.type == "llm_call")
        tool_count = sum(1 for st in steps if st.type == "tool_call")
        if _is_tool_span(attrs):
            steps.append(_tool_step(f"tool-{tool_count}", span, attrs, len(steps)))
            continue
        step_id = f"call-{call_count}"
        llm = LLMStep(
            provider=provider,  # type: ignore[arg-type]
            model=str(model) if model else None,
            request=LLMRequest(messages=inputs, tools=_tools(attrs)),
            raw_response=raw if isinstance(raw, dict) else None,
            parsed_output=LLMOutput(text=text, tool_calls=tool_calls),
            finish_reason_raw=str(finish) if finish is not None else None,
            usage=LLMUsage(
                input_tokens=_as_int(_lookup(attrs, "llm.token_count.prompt")),
                output_tokens=_as_int(_lookup(attrs, "llm.token_count.completion")),
            ),
        )
        start = span.get("start_time") or span.get("startTime")
        end = span.get("end_time") or span.get("endTime")
        steps.append(
            Step(
                step_id=step_id,
                parent_id=None,
                index=len(steps),
                type="llm_call",
                error={"error_type": "error", "message": span_error} if span_error else None,  # type: ignore[arg-type]
                started_at=str(start) if start is not None else None,
                ended_at=str(end) if end is not None else None,
                capture_level="raw" if llm.raw_response else "parsed_only",
                llm_call=llm,
            )
        )
        if llm.raw_response is None:
            hints.append(f"{step_id}: raw provider response absent (imported parsed fields only)")
        if finish is None:
            hints.append(f"{step_id}: finish reason absent from the span")
    if not spans:
        warnings.append("no spans found in the payload")
    return Trace(
        run_id=run_id or "openinference-import",
        framework="other",
        source="openinference",
        steps=steps,
        run_info=RunInfo(outcome="unknown"),
        import_warnings=warnings,
        missing_data_hints=hints,
    )
