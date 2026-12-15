"""Provider finish-reason knowledge, kept as data (never in detector logic).

Every entry is ``unverified``: the values are the ones named in the project
specification and were not checked against provider documentation by the
author of this file. Do not flip ``verified`` to true; a reviewer confirms each
value against the provider docs and fills ``source_url``.

Structure of a provider entry::

    provider:
      raw_chat:            # request/response-channel raw values (finish_reason,
                           # stop_reason, done_reason, ...)
        <raw value>: <internal class>
        _default: other    # class for a value not listed (ollama-style)
      complete_statuses:   # Responses-API style complete signals
        <status>: <class or null>
      incomplete_reasons:  # Responses-API incomplete_details.reason
        <reason>: <class>
      no_candidates_classes:  # class when a provider returned no candidates
        <raw value>: <class>

Internal classes: normal_stop | tool_stop | truncated | filtered | refused |
error | unknown.
"""

from __future__ import annotations

PROVIDER_DATA: dict[str, dict] = {
    "openai": {
        "verified": False,
        "source_url": "",
        "raw_chat": {
            "stop": "normal_stop",
            "length": "truncated",
            "tool_calls": "tool_stop",
            "content_filter": "filtered",
            "function_call": "tool_stop",
        },
        # Responses API: a completed response shares the chat vocabulary.
        "complete_statuses": {
            "completed": None,
        },
        "incomplete_reasons": {
            "max_output_tokens": "truncated",
            "max_messages": "truncated",
            "content_filter": "filtered",
            "steered": "unknown",
        },
        "no_candidates_classes": {},
    },
    "anthropic": {
        "verified": False,
        "source_url": "",
        "raw_chat": {
            "end_turn": "normal_stop",
            "max_tokens": "truncated",
            "stop_sequence": "normal_stop",
            "tool_use": "tool_stop",
            "pause_turn": "unknown",
            "refusal": "refused",
            "model_context_window_exceeded": "truncated",
        },
        "complete_statuses": {},
        "incomplete_reasons": {},
        "no_candidates_classes": {},
    },
    "gemini": {
        "verified": False,
        "source_url": "",
        "raw_chat": {
            "STOP": "normal_stop",
            "MAX_TOKENS": "truncated",
            "SAFETY": "filtered",
            "RECITATION": "filtered",
            "LANGUAGE": "filtered",
            "OTHER": "unknown",
            "BLOCKLIST": "filtered",
            "PROHIBITED_CONTENT": "filtered",
            "SPII": "filtered",
            "MALFORMED_FUNCTION_CALL": "error",
            "IMAGE_SAFETY": "filtered",
            "UNEXPECTED_TOOL_CALL": "error",
            "TOO_MANY_TOOL_CALLS": "error",
            "MISSING_THOUGHT_SIGNATURE": "error",
            "CONTINUATION": "unknown",
        },
        # A blocked prompt has no candidates; the block reason is reported on
        # promptFeedback instead of a candidate finish reason.
        "complete_statuses": {},
        "incomplete_reasons": {},
        "no_candidates_classes": {
            "SAFETY": "filtered",
            "OTHER": "filtered",
            "BLOCKLIST": "filtered",
            "PROHIBITED_CONTENT": "filtered",
            "SPII": "filtered",
            "IMAGE_SAFETY": "filtered",
            "RECITATION": "filtered",
        },
    },
    "mistral": {
        "verified": False,
        "source_url": "",
        "raw_chat": {
            "stop": "normal_stop",
            "length": "truncated",
            "model_length": "truncated",
            "error": "error",
            "tool_calls": "tool_stop",
        },
        "complete_statuses": {},
        "incomplete_reasons": {},
        "no_candidates_classes": {},
    },
    "ollama": {
        "verified": False,
        "source_url": "",
        # Not a closed enum: unlisted values are ``other`` and produce an
        # unresolved note, never a finding.
        "raw_chat": {
            "stop": "normal_stop",
            "length": "truncated",
            "_default": "other",
        },
        "complete_statuses": {},
        "incomplete_reasons": {},
        "no_candidates_classes": {},
    },
}

INTERNAL_CLASSES = (
    "normal_stop",
    "tool_stop",
    "truncated",
    "filtered",
    "refused",
    "error",
    "unknown",
)
