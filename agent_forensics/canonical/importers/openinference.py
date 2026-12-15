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
    if isinstance(payload, list):
        return [s for s in payload if isinstance(s, dict)]
    if isinstance(payload, dict):
        if isinstance(payload.get("spans"), list):
            return [s for s in payload["spans"] if isinstance(s, dict)]
    return []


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
    tools = attrs.get("llm.tools")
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
        elif outputs and flat_output is not None and not any(
            isinstance(m.content, str) and m.content.strip() for m in outputs
        ):
            # The span's flat value column carries the text when the parsed
            # message objects hold none (the convention's slot for it).
            outputs[0] = Message(role="assistant", content=flat_output)
        raw = _decode_json(attrs.get("raw.response"))
        text = "".join(str(m.content) for m in outputs if isinstance(m.content, str))
        tool_calls = [tc for m in outputs for tc in m.tool_calls]
        finish = _lookup(attrs, "llm.finish_reason")
        step_id = f"call-{len(steps)}"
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
