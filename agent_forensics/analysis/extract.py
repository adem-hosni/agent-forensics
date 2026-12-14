"""Safe accessors over the opaque `LLMCall.responses` payload.

`responses` is whatever `jsonable_encoder` produced from the raw
ChatResult/LLMResult. For most providers this is the dict form
{"generations": [[{"generation_info": ..., "message": {...}}]], "llm_output": ...}.
Fallbacks handle the case where `responses` is already an AIMessage dict.
"""

from __future__ import annotations

import json
from typing import Any, Optional

from ..events import LLMCall


def get_primary_message(call: LLMCall) -> Optional[dict]:
    resp = call.responses
    if not isinstance(resp, dict):
        return None
    gens = resp.get("generations")
    if isinstance(gens, list) and gens and isinstance(gens[0], list) and gens[0]:
        g = gens[0][0]
        if isinstance(g, dict):
            m = g.get("message")
            if isinstance(m, dict):
                return m
    if "content" in resp or "tool_calls" in resp:
        return resp
    return None


def get_visible_text(msg: Optional[dict]) -> str:
    if not msg:
        return ""
    content = msg.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict):
                if isinstance(block.get("text"), str):
                    parts.append(block["text"])
        return "".join(parts)
    return ""


def get_tool_calls(msg: Optional[dict]) -> list[dict]:
    if not msg:
        return []
    tc = msg.get("tool_calls")
    return [t for t in tc if isinstance(t, dict)] if isinstance(tc, list) else []


def get_raw_tool_argument_strings(msg: Optional[dict]) -> list[str]:
    """Raw pre-parsed JSON strings from provider envelopes.

    OpenAI-compatible: additional_kwargs.tool_calls[].function.arguments
    """
    if not msg:
        return []
    out: list[str] = []
    ak = msg.get("additional_kwargs") or {}
    if isinstance(ak, dict):
        raw = ak.get("tool_calls")
        if isinstance(raw, list):
            for entry in raw:
                if not isinstance(entry, dict):
                    continue
                fn = entry.get("function") or {}
                if isinstance(fn, dict) and isinstance(fn.get("arguments"), str):
                    out.append(fn["arguments"])
    return out


_FINISH_KEYS = ("finish_reason", "stop_reason")


def get_finish_reason(call: LLMCall) -> tuple[Optional[str], str]:
    """Return (raw_finish_reason, field_path_of_first_hit)."""
    gi = call.generation_info or {}
    if isinstance(gi, dict):
        for k in _FINISH_KEYS:
            v = gi.get(k)
            if isinstance(v, str) and v:
                return v, f"llm_calls[].generation_info.{k}"

    msg = get_primary_message(call)
    if msg:
        rm = msg.get("response_metadata") or {}
        if isinstance(rm, dict):
            for k in _FINISH_KEYS:
                v = rm.get(k)
                if isinstance(v, str) and v:
                    return (
                        v,
                        f"llm_calls[].responses.generations[0][0].message.response_metadata.{k}",
                    )

    resp = call.responses if isinstance(call.responses, dict) else {}
    lo = resp.get("llm_output") or {}
    if isinstance(lo, dict):
        for k in _FINISH_KEYS:
            v = lo.get(k)
            if isinstance(v, str) and v:
                return v, f"llm_calls[].responses.llm_output.{k}"

    return None, ""


def get_reasoning_tokens(call: LLMCall) -> tuple[Optional[int], str]:
    """Probe every known spot for reasoning/thinking token count."""
    # 1) token_usage already carries it (rare with current extraction, but possible
    #    if a future capture path retains it).
    tu = call.token_usage or {}
    for k in ("reasoning_tokens", "reasoning", "output_reasoning_tokens"):
        if isinstance(tu.get(k), int):
            return tu[k], f"llm_calls[].token_usage.{k}"

    msg = get_primary_message(call)
    if msg:
        um = msg.get("usage_metadata") or {}
        if isinstance(um, dict):
            otd = um.get("output_token_details") or {}
            if isinstance(otd, dict) and isinstance(otd.get("reasoning"), int):
                return otd["reasoning"], (
                    "llm_calls[].responses.generations[0][0].message"
                    ".usage_metadata.output_token_details.reasoning"
                )
        rm = msg.get("response_metadata") or {}
        if isinstance(rm, dict):
            usage = rm.get("usage") or rm.get("token_usage") or {}
            if isinstance(usage, dict):
                ctd = usage.get("completion_tokens_details") or {}
                if isinstance(ctd, dict) and isinstance(
                    ctd.get("reasoning_tokens"), int
                ):
                    return ctd["reasoning_tokens"], (
                        "llm_calls[].responses.generations[0][0].message"
                        ".response_metadata.usage.completion_tokens_details.reasoning_tokens"
                    )
                otd = usage.get("output_tokens_details") or {}
                if isinstance(otd, dict) and isinstance(otd.get("reasoning"), int):
                    return otd["reasoning"], (
                        "llm_calls[].responses.generations[0][0].message"
                        ".response_metadata.usage.output_tokens_details.reasoning"
                    )
    return None, ""


def get_visible_token_count(call: LLMCall) -> Optional[int]:
    """Rough visible-token count. Uses token_usage.output_tokens if present,
    otherwise 0 when visible text is empty, else None (unknown → caller must
    decide whether that blocks the rule)."""
    tu = call.token_usage or {}
    out = tu.get("output_tokens")
    if isinstance(out, int):
        rt, _ = get_reasoning_tokens(call)
        if rt is not None:
            return max(out - rt, 0)
        return out
    return None


def get_token_count(call: LLMCall, *keys: str) -> Optional[int]:
    """First integer among ``keys`` in token_usage, or None."""
    tu = call.token_usage or {}
    for k in keys:
        v = tu.get(k)
        if isinstance(v, int):
            return v
    return None


def get_prompt_tokens(call: LLMCall) -> Optional[int]:
    return call.prompt_tokens or get_token_count(
        call, "prompt_tokens", "input_tokens"
    )


def get_completion_tokens(call: LLMCall) -> Optional[int]:
    return get_token_count(call, "completion_tokens", "output_tokens")


def get_max_tokens(call: LLMCall) -> Optional[int]:
    """Configured completion cap, if recorded."""
    if isinstance(call.max_tokens, int):
        return call.max_tokens
    cfg = call.llm_config or {}
    for k in ("max_tokens", "max_output_tokens"):
        if isinstance(cfg.get(k), int):
            return cfg[k]
    return None


def get_context_window(call: LLMCall) -> Optional[int]:
    """Model context-window size in tokens, if recorded."""
    if isinstance(call.context_window_tokens, int):
        return call.context_window_tokens
    cfg = call.llm_config or {}
    for k in ("max_context_tokens", "context_window", "context_length"):
        if isinstance(cfg.get(k), int):
            return cfg[k]
    return None


def get_expected_output_schema(call: LLMCall) -> Optional[dict]:
    """The JSON schema the call was asked to conform to, if recorded.

    Looks at ``response_format`` (json_schema) first, then ``llm_config``.
    """
    rf = call.response_format
    if rf is None:
        rf = (call.llm_config or {}).get("response_format")
    if isinstance(rf, dict):
        if rf.get("type") == "json_schema":
            schema = (rf.get("json_schema") or {}).get("schema")
            if isinstance(schema, dict):
                return schema
            if isinstance(rf.get("schema"), dict):
                return rf["schema"]
        schema = rf.get("schema")
        if isinstance(schema, dict):
            return schema
    return None


def expects_json(call: LLMCall) -> bool:
    """True when the call asked for JSON or a JSON schema output."""
    rf = call.response_format or (call.llm_config or {}).get("response_format")
    if isinstance(rf, dict) and rf.get("type") in {"json_object", "json_schema"}:
        return True
    return get_expected_output_schema(call) is not None


def get_reasoning_channel_texts(
    msg: Optional[dict], fields: "list[str]"
) -> list[tuple[str, str]]:
    """Return ``(field_name, text)`` for every raw reasoning-channel extra.

    Probes ``message.additional_kwargs`` and ``message.response_metadata`` for
    the configured field names (``reasoning_content``, ``reasoning``, ...). Only
    string values are returned; each value is checked for a call-shaped
    substring by the caller. The recorded location is
    ``...message.<container>.<field>`` (see R20's field paths).
    """
    if not msg:
        return []
    out: list[tuple[str, str]] = []
    for container in ("additional_kwargs", "response_metadata"):
        block = msg.get(container) or {}
        if not isinstance(block, dict):
            continue
        for field in fields:
            value = block.get(field)
            if isinstance(value, str) and value.strip():
                out.append((f"{container}.{field}", value))
    return out

