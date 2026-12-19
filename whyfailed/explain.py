"""``whyfailed.explain`` — plain-language explanations of every detector.

The text is written from the trigger conditions in
:mod:`whyfailed.canonical.detectors` and the rule table in ``docs/detectors.md``.
Keep it in sync when a rule changes (``tests/test_explain.py`` checks every
canonical failure type is documented).
"""

from __future__ import annotations

# failure_type -> (one-line summary, checks, fires when, does not fire when, data needed)
EXPLANATIONS: dict[str, dict[str, str]] = {
    "empty_response": {
        "summary": "The model produced no text and no tool calls.",
        "checks": (
            "An LLM step whose parsed output has empty text and no tool calls."
        ),
        "fires": (
            "no text and no tool calls; the subtype comes from the finish/block reason: "
            "`blocked` (content filter), `refused` (refusal), or `silent_empty` "
            "(anything else, e.g. finish_reason=\"stop\" with content \"\")."
        ),
        "silent": (
            "the step emitted text or at least one tool call (valid or unparsable), or "
            "the step carries a recognisable finish reason that is not `stop`/`end_turn` "
            "and is not a filter/refusal (then it is a truncation or another rule)."
        ),
        "needs": (
            "the LLM step's `parsed_output.text`, `parsed_output.tool_calls`, "
            "`finish_reason_raw` and/or `block_reason_raw`. With `capture_level: raw` "
            "the finding is `confirmed`; parsed_only/partial makes it `suspected`."
        ),
    },
    "truncation": {
        "summary": "The model output was cut off.",
        "checks": (
            "The finish reason (`length`, `max_tokens`, `MAX_TOKENS`, ...), an open tool "
            "block at stream end, and tool calls whose arguments failed to parse."
        ),
        "fires": (
            "the finish reason classifies as truncated; or the stream record says tool "
            "blocks were still open at the end; or a tool call has a `parse_error`. If the "
            "unparsable call still ran (a tool step with the same `call_id`), the title "
            "becomes \"Truncated tool call was executed (silent partial call)\" — a "
            "truncated call that was sent to the tool anyway."
        ),
        "silent": (
            "a normal finish reason with a complete tool call and no parse error "
            "(empty output is `empty_response`, not truncation); a tool-internal exception "
            "with valid arguments is not a truncation."
        ),
        "needs": (
            "`llm_call.finish_reason_raw` (must be in the provider table), "
            "`llm_call.stream.open_tool_blocks_at_end`, or the tool call's "
            "`parsed_output.tool_calls[].parse_error`. A parse error alone on a "
            "`parsed_only` step is `suspected`."
        ),
    },
    "invalid_tool_args": {
        "summary": "The model called a tool with arguments that cannot be used.",
        "checks": (
            "Each tool call the model emitted: JSON parsing, JSON-schema validation "
            "against the tools listed in the request, whether the tool was offered at "
            "all, and whether it has a `call_id`; per executed tool step: a missing "
            "`call_id` or a tool name not offered in the producing request."
        ),
        "fires": (
            "`unparsable_json` — `raw_arguments` are not valid JSON; `schema_violation` — "
            "`parsed_arguments` violate `request.tools[].parameters_schema` (validated "
            "with jsonschema); `unregistered_tool` — the tool name is not in the request's "
            "tools list; `provider_malformed_tool_call` — the provider reported a "
            "malformed function call (e.g. Gemini `MALFORMED_FUNCTION_CALL`); "
            "`missing_call_id` — a tool call or tool step has no id."
        ),
        "silent": (
            "arguments that parse and match the schema and name an offered tool; a tool "
            "that raised at runtime (that is a tool error, not an invalid argument); "
            "when `request.tools` is empty, schema and membership checks cannot run and "
            "stay silent."
        ),
        "needs": (
            "`llm_call.parsed_output.tool_calls[]` (`raw_arguments`, `parsed_arguments`, "
            "`parse_error`, `name`, `call_id`) and `llm_call.request.tools[]` for the "
            "schema and membership checks; `tool_call.name`/`call_id` for executed steps."
        ),
    },
    "loop": {
        "summary": "The agent kept calling the same tool with the same arguments and made no progress.",
        "checks": (
            "Consecutive tool steps with the same tool name and equal (or near-equal: "
            "difflib ratio >= 0.9 per string leaf) arguments, whether the state or the "
            "output changed between them, and an error step mentioning a recursion limit."
        ),
        "fires": (
            "N consecutive calls (default 3, `--loop-threshold`) to the same tool with "
            "equivalent arguments AND no progress: the state hash after each call is "
            "unchanged, or every output/error signature is identical. Also a "
            "recursion-limit error (`error.error_type`/`message` mentions recursion, or "
            "`run_info.recursion_error`) becomes a `loop` finding, citing the last "
            "repeated tool pattern when there is one."
        ),
        "silent": (
            "calls are not consecutive (an interleaved A,B,A,B pattern is not a loop); "
            "arguments differ beyond the similarity threshold; or the state/output "
            "changed between calls (progress was made). This rule is a heuristic: its "
            "findings are `suspected`, never `confirmed`."
        ),
        "needs": (
            "`tool_call.name`, `tool_call.arguments`, the output/error of each tool step, "
            "`state_transition.state_after_hash` steps between calls, and/or an error step "
            "with the recursion text. `--loop-threshold N` changes how many calls count."
        ),
    },
    "tool_output_drift": {
        "summary": "A tool returned a different shape than expected.",
        "checks": (
            "The inferred JSON schema of each non-error, non-empty tool output against the "
            "reference schema for that tool: keys removed, keys added, or a value type "
            "changed."
        ),
        "fires": (
            "the shape differs from the reference: `renamed_key` (exactly one key removed "
            "and one added at the same parent with the same value type — high severity), "
            "`retyped` (a key's type changed), or `shape_changed` (anything else, medium). "
            "The reference is the first successful output of the tool in the `--baseline` "
            "traces when a baseline is given, otherwise the run's own first successful "
            "output; after a finding the new shape is adopted so one change is reported "
            "once."
        ),
        "silent": (
            "on the first output of a tool there is nothing to compare against without a "
            "baseline; steps inside a detected loop are skipped; error outputs and empty "
            "outputs are not compared; a value-only change (same keys, same types) is "
            "not drift."
        ),
        "needs": (
            "at least two `tool_call.raw_output` values for the same tool, or one plus a "
            "`--baseline` directory with a trace that contains an output for that tool. "
            "Without a baseline, a single run that changes once cannot be checked."
        ),
    },
    "empty_tool_output": {
        "summary": "A tool returned nothing and the model carried on as if it had.",
        "checks": (
            "Tool steps with no error whose output is empty (`[]`, `{}`, \"\" or null), "
            "followed by an LLM step that did not retry the call."
        ),
        "fires": (
            "the tool returned empty and the model proceeded to the next LLM step without "
            "an explicit retry of the same call; the step is not part of a detected loop. "
            "If the same tool returned non-empty output earlier in the run, that earlier "
            "output is attached as contradicting evidence. This rule is a heuristic: "
            "its findings are `suspected`."
        ),
        "silent": (
            "the tool step carries an `error` (an explicit failure is not a silent empty "
            "output); the output is non-empty; the model retried the same call; the step "
            "is a member of a detected loop."
        ),
        "needs": (
            "`tool_call.raw_output` (or `parsed_output`) and `tool_call.error` of the "
            "tool step, plus the following LLM step's tool calls (to see whether it "
            "retried)."
        ),
    },
    "premature_termination": {
        "summary": "The run ended without a final answer.",
        "checks": (
            "The last step of the run: whether it is an LLM step with no text, a "
            "recognised finish-reason class other than tool_stop, no later step, and tool "
            "calls that were never answered with a final answer."
        ),
        "fires": (
            "the run's last step is an LLM step with empty text, nothing after it, a "
            "recognised non-`tool_stop` finish reason, and no final answer text (if the "
            "step emitted tool calls that are the end of the trace). `missing_data` gains "
            "`run_info.outcome` when the outcome is unknown. This rule is a heuristic: "
            "its findings are `suspected`."
        ),
        "silent": (
            "the last step produced final text, or a tool result step follows the last "
            "LLM step (the run continues), or it was a normal tool stop (`tool_stop`)."
        ),
        "needs": (
            "`run_info.outcome`, the ordered steps (the last one's type and "
            "`parsed_output.text`/`tool_calls`), and `finish_reason_raw` for the "
            "recognised class."
        ),
    },
}

ALIASES: dict[str, str] = {
    # friendly names / common synonyms
    "invalid-args": "invalid_tool_args",
    "invalid_args": "invalid_tool_args",
    "tool_args": "invalid_tool_args",
    "drift": "tool_output_drift",
    "tool_drift": "tool_output_drift",
    "empty_output": "empty_tool_output",
    "empty_tool": "empty_tool_output",
    "empty": "empty_response",
    "termination": "premature_termination",
    "truncated": "truncation",
    "recursion": "loop",
    "infinite_loop": "loop",
}

UNKNOWN_FAILURE_TYPE = {
    # legacy detector names that have no canonical counterpart
    "llm_response": "this is a legacy (stored-run pipeline) detector name, not a canonical failure type",
    "behavioral": "this is a legacy (stored-run pipeline) detector name, not a canonical failure type",
    "tool_selection": "this is a legacy (stored-run pipeline) detector name, not a canonical failure type",
    "context_checks": "this is a legacy (stored-run pipeline) detector name, not a canonical failure type",
    "config_diff": "this is a legacy (stored-run pipeline) detector name, not a canonical failure type",
    "prompt_diff": "this is a legacy (stored-run pipeline) detector name, not a canonical failure type",
    "claims": "this is a legacy (stored-run pipeline) detector name, not a canonical failure type",
    "missing_steps": "this is a legacy (stored-run pipeline) detector name, not a canonical failure type",
}


def resolve(name: str) -> str | None:
    key = name.strip().lower().replace(" ", "_").replace("-", "_")
    if key in EXPLANATIONS:
        return key
    return ALIASES.get(key)


def explain_text(name: str) -> str:
    """Long explanation for one failure type; raises ``KeyError`` when unknown."""
    key = resolve(name)
    if key is None:
        raise KeyError(name)
    info = EXPLANATIONS[key]
    return "\n".join(
        [
            key,
            "",
            info["summary"],
            "",
            "What it checks: " + info["checks"],
            "When it fires: " + info["fires"],
            "When it does not: " + info["silent"],
            "What data it needs: " + info["needs"],
            "",
            "See also: docs/detectors.md and `whyfailed explain` for the list.",
        ]
    )


def list_text() -> str:
    """Short listing: every canonical failure type with its one-line summary."""
    lines = ["Detectors (failure types) — `whyfailed explain <name>` for details:"]
    for key in (
        "empty_response",
        "truncation",
        "invalid_tool_args",
        "loop",
        "tool_output_drift",
        "empty_tool_output",
        "premature_termination",
    ):
        lines.append(f"  {key:<22} {EXPLANATIONS[key]['summary']}")
    return "\n".join(lines)


__all__ = ["ALIASES", "EXPLANATIONS", "UNKNOWN_FAILURE_TYPE", "explain_text", "list_text", "resolve"]
