"""OTel GenAI importer: OTLP JSON exports or plain span-list JSON -> canonical.

Implements the GenAI semantic conventions named in ``gen_ai.*`` attributes.
The conventions are in Development status, so:

* ``PINNED_SEMCONV_VERSION`` names the version this mapping was written against;
* ``ALIASES`` maps renamed attribute spellings onto the canonical name;
* unknown ``gen_ai.*`` attributes are ignored and listed in
  ``trace.import_warnings``.

Imported steps are ``parsed_only`` unless a raw provider body is present
(``gen_ai.raw_response`` / ``raw.response``). Missing fields become
``missing_data_hints`` so findings explain what importing lost.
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

PINNED_SEMCONV_VERSION = "1.30.0-development"

# Canonical attribute -> spellings seen in the wild (older/renamed names).
ALIASES: dict[str, tuple[str, ...]] = {
    "gen_ai.provider.name": ("gen_ai.system",),
    "gen_ai.system_instructions": ("gen_ai.system.message",),
    "gen_ai.input.messages": ("gen_ai.prompt", "gen_ai.prompt.messages"),
    "gen_ai.output.messages": ("gen_ai.completion", "gen_ai.response.messages"),
    "gen_ai.response.finish_reasons": (
        "gen_ai.response.finish_reason",
        "gen_ai.finish_reasons",
    ),
    "gen_ai.request.model": ("gen_ai.request.model_name",),
    "gen_ai.usage.input_tokens": ("gen_ai.usage.prompt_tokens",),
    "gen_ai.usage.output_tokens": ("gen_ai.usage.completion_tokens",),
    "gen_ai.tool.call.arguments": ("gen_ai.tool.input",),
}

KNOWN_PREFIXES = ("gen_ai.", "openinference.", "llm.", "raw.", "tool.", "server.", "http.")


def _alias_lookup(attrs: dict[str, Any], name: str) -> Optional[Any]:
    if name in attrs:
        return attrs[name]
    for alias in ALIASES.get(name, ()):
        if alias in attrs:
            return attrs[alias]
    return None


def _decode_json(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            return value
    return value


def _collect_spans(payload: Any) -> list[dict]:
    """Flatten OTLP JSON (resourceSpans -> scopeSpans -> spans) or a span list."""
    if isinstance(payload, list):
        return [s for s in payload if isinstance(s, dict)]
    spans: list[dict] = []
    if isinstance(payload, dict):
        for resource in payload.get("resourceSpans") or payload.get("resource_spans") or []:
            resource_attrs = _attrs_from_otel(resource.get("resource", {}))
            for scope in resource.get("scopeSpans") or resource.get("instrumentationLibrarySpans") or []:
                for span in scope.get("spans") or []:
                    span = dict(span)
                    span.setdefault("resource_attributes", resource_attrs)
                    spans.append(span)
        if not spans and isinstance(payload.get("spans"), list):
            spans = [s for s in payload["spans"] if isinstance(s, dict)]
    return spans


def _attrs_from_otel(node: dict) -> dict[str, Any]:
    """OTLP JSON attributes are ``[{"key": ..., "value": {"stringValue": ...}}]``."""
    out: dict[str, Any] = {}
    for item in node.get("attributes") or []:
        if not isinstance(item, dict):
            continue
        key = item.get("key")
        value = item.get("value") or {}
        if not key or not isinstance(value, dict):
            continue
        for kind in ("stringValue", "intValue", "doubleValue", "boolValue"):
            if kind in value:
                out[key] = value[kind]
                break
        else:
            if "arrayValue" in value:
                out[key] = [
                    list(v.values())[0] for v in (value["arrayValue"].get("values") or []) if v
                ]
    return out


def _span_attrs(span: dict) -> dict[str, Any]:
    """Resource attributes overlaid by the span's own attributes.

    A plain span-list export may carry attributes either as an OTLP list of
    ``{"key": ..., "value": ...}`` entries or as a flat mapping.
    """
    attrs = dict(span.get("resource_attributes") or {})
    own = span.get("attributes") or {}
    if isinstance(own, list):
        own = _attrs_from_otel({"attributes": own})
    attrs.update(own)
    return attrs


def _messages(value: Any) -> list[Message]:
    value = _decode_json(value)
    out: list[Message] = []
    if isinstance(value, str):
        return [Message(role="user", content=value)]
    if isinstance(value, dict):
        value = [value]
    for item in value or []:
        if not isinstance(item, dict):
            continue
        parts = item.get("parts") or item.get("content")
        text = ""
        tool_calls: list[CanonicalToolCall] = []
        if isinstance(parts, list):
            for part in parts:
                if isinstance(part, dict):
                    if isinstance(part.get("text"), str):
                        text += part["text"]
                    if isinstance(part.get("content"), str):
                        text += part["content"]
        elif isinstance(parts, str):
            text = parts
        for tc in item.get("tool_calls") or []:
            if isinstance(tc, dict):
                args = tc.get("arguments", tc.get("args"))
                raw = args if isinstance(args, str) else json.dumps(args, sort_keys=True)
                tool_calls.append(
                    CanonicalToolCall(
                        call_id=tc.get("id") or tc.get("call_id"),
                        name=tc.get("name"),
                        raw_arguments=raw,
                        parsed_arguments=_decode_json(args) if args is not None else None,
                    )
                )
        out.append(
            Message(role=str(item.get("role") or "user"), content=text, tool_calls=tool_calls)
        )
    return out


def _tool_definitions(value: Any) -> list[ToolDefinition]:
    value = _decode_json(value)
    out: list[ToolDefinition] = []
    for item in value or []:
        if not isinstance(item, dict):
            continue
        name = item.get("name")
        if not isinstance(name, str):
            continue
        out.append(
            ToolDefinition(
                name=name,
                description=item.get("description"),
                parameters_schema=item.get("parameters") or item.get("schema"),
            )
        )
    return out


def _finish(value: Any) -> Optional[str]:
    value = _decode_json(value)
    if isinstance(value, list):
        return str(value[0]) if value else None
    if isinstance(value, str):
        return value
    return None


def import_otel(payload: Any, run_id: Optional[str] = None) -> Trace:
    spans = _collect_spans(payload)
    warnings: list[str] = []
    hints: list[str] = [
        "imported from OTel GenAI: only semantic-convention attributes were read",
    ]
    steps: list[Step] = []
    for i, span in enumerate(spans):
        attrs = _span_attrs(span)
        # The conventions are still in Development: an attribute we do not
        # know is ignored, never guessed at, and named in the warnings.
        for key in sorted(attrs):
            if key.startswith("gen_ai.") and key not in _known_attributes():
                warnings.append(f"unknown attribute ignored: {key}")
        provider_raw = _alias_lookup(attrs, "gen_ai.provider.name")
        model = _alias_lookup(attrs, "gen_ai.request.model")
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
        call_count = sum(1 for st in steps if st.type == "llm_call")
        tool_count = sum(1 for st in steps if st.type == "tool_call")
        if _is_tool_span(attrs):
            steps.append(_tool_step(f"tool-{tool_count}", span, attrs, len(steps)))
            continue
        step_id = f"call-{call_count}"
        start = span.get("startTimeUnixNano") or span.get("start_time")
        end = span.get("endTimeUnixNano") or span.get("end_time")
        raw_attrs = attrs.get("gen_ai.raw_response") or attrs.get("raw.response")
        raw = _decode_json(raw_attrs) if raw_attrs else None
        messages = _messages(_alias_lookup(attrs, "gen_ai.input.messages"))
        system = _alias_lookup(attrs, "gen_ai.system_instructions")
        if system and isinstance(system, str):
            messages.insert(0, Message(role="system", content=system))
        tools = _tool_definitions(attrs.get("gen_ai.tool.definitions") or attrs.get("gen_ai.request.tools"))
        output_messages = _messages(_alias_lookup(attrs, "gen_ai.output.messages"))
        text = "".join(m.content for m in output_messages if isinstance(m.content, str))
        tool_calls = [tc for m in output_messages for tc in m.tool_calls]
        usage = LLMUsage(
            input_tokens=_as_int(_alias_lookup(attrs, "gen_ai.usage.input_tokens")),
            output_tokens=_as_int(_alias_lookup(attrs, "gen_ai.usage.output_tokens")),
        )
        llm = LLMStep(
            provider=provider,  # type: ignore[arg-type]
            model=str(model) if model else None,
            request=LLMRequest(messages=messages, tools=tools),
            raw_response=raw if isinstance(raw, dict) else None,
            parsed_output=LLMOutput(text=text, tool_calls=tool_calls),
            finish_reason_raw=_finish(_alias_lookup(attrs, "gen_ai.response.finish_reasons")),
            usage=usage if (usage.input_tokens or usage.output_tokens) else None,
        )
        steps.append(
            Step(
                step_id=step_id,
                parent_id=None,
                index=len(steps),
                type="llm_call",
                started_at=_time_str(start),
                ended_at=_time_str(end),
                capture_level="raw" if llm.raw_response else "parsed_only",
                llm_call=llm,
            )
        )
        if llm.raw_response is None:
            hints.append(f"{step_id}: raw provider response absent (imported parsed fields only)")
    if not spans:
        warnings.append("no spans found in the payload")
    return Trace(
        run_id=run_id or "otel-import",
        framework="other",
        source="otel",
        steps=steps,
        run_info=RunInfo(outcome="unknown"),
        import_warnings=warnings,
        missing_data_hints=hints,
    )


_KNOWN_CACHE: Optional[frozenset[str]] = None


def _known_attributes() -> frozenset[str]:
    global _KNOWN_CACHE
    if _KNOWN_CACHE is None:
        names = set(ALIASES)
        for aliases in ALIASES.values():
            names.update(aliases)
        names.update(
            {
                "gen_ai.operation.name",
                "gen_ai.tool.name",
                "gen_ai.tool.call.id",
                "gen_ai.tool.call.arguments",
                "gen_ai.tool.definitions",
                "gen_ai.request.tools",
                "gen_ai.request.temperature",
                "gen_ai.request.max_tokens",
                "gen_ai.response.id",
                "gen_ai.response.model",
                "gen_ai.raw_response",
                "raw.response",
            }
        )
        _KNOWN_CACHE = frozenset(names)
    return _KNOWN_CACHE


def _as_int(value: Any) -> Optional[int]:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.isdigit():
        return int(value)
    return None


def _tool_step(step_id: str, span: dict, attrs: dict[str, Any], index: int) -> Step:
    """A tool-executing span becomes a canonical ``tool_call`` step.

    ``gen_ai.operation.name=execute_tool`` (or a ``gen_ai.tool.name`` on a span
    that is not a chat call) is the convention's slot for a tool execution.
    """
    args = _alias_lookup(attrs, "gen_ai.tool.call.arguments")
    result = _decode_json(attrs.get("gen_ai.tool.call.result"))
    status = span.get("status") or {}
    failed = status.get("code") == "STATUS_CODE_ERROR"
    error = None
    if failed:
        error = str(status.get("message") or span.get("status_message") or "tool span error")
    start = span.get("startTimeUnixNano") or span.get("start_time")
    end = span.get("endTimeUnixNano") or span.get("end_time")
    return Step(
        step_id=step_id,
        parent_id=None,
        index=index,
        type="tool_call",
        started_at=_time_str(start),
        ended_at=_time_str(end),
        capture_level="parsed_only",
        tool_call=ToolStep(
            name=attrs.get("gen_ai.tool.name") if isinstance(attrs.get("gen_ai.tool.name"), str) else None,
            call_id=(
                str(attrs.get("gen_ai.tool.call.id"))
                if attrs.get("gen_ai.tool.call.id") is not None
                else None
            ),
            arguments=args,
            raw_output=result,
            error=error,
        ),
    )


def _is_tool_span(attrs: dict[str, Any]) -> bool:
    op = attrs.get("gen_ai.operation.name")
    if isinstance(op, str) and op in ("execute_tool", "tool"):
        return True
    return False


def _time_str(value: Any) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, str):
        if value.isdigit():
            return value
        return value
    if isinstance(value, int):
        return str(value)
    return str(value)
