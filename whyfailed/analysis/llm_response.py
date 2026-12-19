"""Detector: LLM response anomalies."""

from __future__ import annotations

import difflib
import json
import re
from typing import Optional
from uuid import UUID

from ..events import LLMCall, WorkflowTrace
from .config import AnomalyConfig
from .extract import (
    expects_json,
    get_completion_tokens,
    get_context_window,
    get_expected_output_schema,
    get_finish_reason,
    get_max_tokens,
    get_primary_message,
    get_prompt_tokens,
    get_raw_tool_argument_strings,
    get_reasoning_channel_texts,
    get_reasoning_tokens,
    get_tool_calls,
    get_visible_text,
    get_visible_token_count,
)
from .findings import Evidence, Finding, FindingBundle, FindingStatus
from .finish_reasons import normalize
from .refs import finalize_findings
from .tool_selection import _schema_for, _schema_violations
from .tool_selection_config import ToolSelectionConfig

# ---------------------------------------------------------------- helpers


def _sid(call: LLMCall) -> str:
    return str(call.run_id)


def _downstream_consumed(
    call: LLMCall,
    trace: Optional[WorkflowTrace],
    evidence: "list[Evidence] | None" = None,
) -> tuple[bool, str]:
    if trace is None:
        return False, ""

    ids = {
        tc.get("id")
        for tc in get_tool_calls(get_primary_message(call))
        if isinstance(tc.get("id"), str)
    }
    if ids:
        for t in trace.tool_calls:
            if t.tool_call_id and t.tool_call_id in ids:
                return True, (
                    f"tool {t.tool_name!r} executed with tool_call_id "
                    f"{t.tool_call_id!r} produced by this LLM call"
                )

    if call.parent_run_id:
        for n in trace.nodes:
            if n.run_id == call.parent_run_id and n.state_updates:
                # An empty output can only be "consumed downstream" if one of
                # its non-blank evidence values literally appears in the recorded
                # state update. Blank content (an empty message) proves nothing,
                # so it must not downgrade a CONFIRMED empty/shape finding.
                needles = [
                    ev.excerpt
                    for ev in (evidence or [])
                    if isinstance(ev.excerpt, str) and ev.excerpt.strip()
                ]
                blob = json.dumps(n.state_updates, default=str)
                if any(needle in blob for needle in needles):
                    return True, (
                        f"owning node {n.name!r} recorded state_updates from this output"
                    )

    if (
        trace.had_error
        and trace.llm_calls
        and trace.llm_calls[-1].run_id == call.run_id
    ):
        return True, "this is the last recorded LLM call before the recorded failure"

    return False, ""


def _make(
    rule_id: str,
    title: str,
    status: FindingStatus,
    call: LLMCall,
    field_paths: list[str],
    evidence: list[Evidence],
    how_to_verify: str,
    detail: str,
    trace: Optional[WorkflowTrace],
    contradicting: Optional[list[Evidence]] = None,
    linked: Optional[list[str]] = None,
) -> Finding:
    if status == FindingStatus.CONFIRMED:
        consumed, why = _downstream_consumed(call, trace, evidence)
        if consumed:
            status = FindingStatus.SUSPECTED
            detail = f"{detail} — escalated to SUSPECTED: {why}."

    return Finding(
        rule_id=rule_id,
        title=title,
        status=status,
        step_ids=[_sid(call)],
        field_paths=field_paths,
        evidence=evidence,
        contradicting_evidence=contradicting or [],
        how_to_verify=how_to_verify,
        detail=detail,
        linked_step_ids=linked or [],
    )


def _ruled_out(rule_id: str, title: str, n_evaluated: int) -> Finding:
    return Finding(
        rule_id=rule_id,
        title=title,
        status=FindingStatus.RULED_OUT,
        how_to_verify="Re-run with -v; the check ran and found nothing.",
        detail=f"check ran on {n_evaluated} LLM call(s) and found nothing",
    )


# ---------------------------------------------------------------- rules


def _rule_empty_response(
    call: LLMCall, cfg: AnomalyConfig, trace: Optional[WorkflowTrace]
) -> list[Finding]:
    msg = get_primary_message(call)
    if msg is None:
        return []
    text = get_visible_text(msg).strip()
    tcs = get_tool_calls(msg)
    # False-positive guard: tool-call-only is NOT empty.
    if tcs or text:
        return []
    return [
        _make(
            "empty_response",
            "LLM response has no visible text and no tool calls",
            FindingStatus.CONFIRMED,
            call,
            ["llm_calls[].responses.generations[0][0].message.content"],
            [
                Evidence(
                    step_id=_sid(call),
                    field_path="llm_calls[].responses.generations[0][0].message.content",
                    excerpt=text,
                )
            ],
            "Inspect the provider payload for this run_id; confirm the "
            "assistant message has empty content and empty tool_calls.",
            "content was empty after whitespace strip and tool_calls == []",
            trace,
        )
    ]


def _rule_truncated_by_length(
    call: LLMCall, cfg: AnomalyConfig, trace: Optional[WorkflowTrace]
) -> list[Finding]:
    raw, path = get_finish_reason(call)
    if raw is None:
        return []
    canon, recognized = normalize(call.provider, raw)
    if not recognized:
        return [
            _make(
                "truncated_by_length",
                "finish_reason value is unrecognized; cannot decide truncation",
                FindingStatus.UNRESOLVED,
                call,
                [path],
                [Evidence(step_id=_sid(call), field_path=path, excerpt=raw)],
                "Add the provider value to finish_reasons.py after confirming "
                "its documented meaning.",
                f"raw finish_reason={raw!r} not in mapping for "
                f"provider={call.provider!r}",
                trace,
            )
        ]
    if canon != "length":
        return []
    return [
        _make(
            "truncated_by_length",
            "Output hit the token limit",
            FindingStatus.CONFIRMED,
            call,
            [path],
            [Evidence(step_id=_sid(call), field_path=path, excerpt=raw)],
            f"Compare token_usage.output_tokens ({call.token_usage.get('output_tokens')}) "
            f"against llm_config.max_tokens ({call.max_tokens}).",
            f"finish_reason={raw!r} normalized to 'length'",
            trace,
        )
    ]


def _rule_blocked_response(
    call: LLMCall, cfg: AnomalyConfig, trace: Optional[WorkflowTrace]
) -> list[Finding]:
    raw, path = get_finish_reason(call)
    if raw is None:
        return []
    canon, recognized = normalize(call.provider, raw)
    if not recognized:
        return [
            _make(
                "blocked_response",
                "finish_reason value is unrecognized; cannot decide blocking",
                FindingStatus.UNRESOLVED,
                call,
                [path],
                [Evidence(step_id=_sid(call), field_path=path, excerpt=raw)],
                "Add the provider value to finish_reasons.py after confirming "
                "its documented meaning.",
                f"raw finish_reason={raw!r} not in mapping for "
                f"provider={call.provider!r}",
                trace,
            )
        ]
    if canon != "content_filter":
        return []
    return [
        _make(
            "blocked_response",
            "Provider blocked the response (content filter / safety stop / refusal)",
            FindingStatus.CONFIRMED,
            call,
            [path],
            [Evidence(step_id=_sid(call), field_path=path, excerpt=raw)],
            "Cross-reference this run_id against the provider's moderation log.",
            f"finish_reason={raw!r} normalized to 'content_filter'",
            trace,
        )
    ]


def _rule_finish_reason_mismatch(
    call: LLMCall, cfg: AnomalyConfig, trace: Optional[WorkflowTrace]
) -> list[Finding]:
    raw, path = get_finish_reason(call)
    msg = get_primary_message(call)
    if msg is None:
        return []
    tcs = get_tool_calls(msg)

    if raw is None:
        return [
            _make(
                "finish_reason_mismatch",
                "finish_reason is missing",
                FindingStatus.UNRESOLVED,
                call,
                ["llm_calls[].generation_info", "llm_calls[].responses.llm_output"],
                [],
                "Inspect the raw provider response; the recorder stores finish_reason "
                "under generation_info.finish_reason or llm_output.finish_reason.",
                "no finish_reason found in generation_info, response_metadata, or llm_output",
                trace,
            )
        ]

    canon, recognized = normalize(call.provider, raw)
    if not recognized:
        return [
            _make(
                "finish_reason_mismatch",
                "finish_reason value is unrecognized",
                FindingStatus.UNRESOLVED,
                call,
                [path],
                [Evidence(step_id=_sid(call), field_path=path, excerpt=raw)],
                "Add the provider value to finish_reasons.py after confirming "
                "its documented meaning.",
                f"raw finish_reason={raw!r} not in mapping for "
                f"provider={call.provider!r}",
                trace,
            )
        ]

    mismatch: Optional[str] = None
    if canon == "tool_calls" and not tcs:
        mismatch = f"finish_reason={raw!r} implies tool calls but tool_calls == []"
    elif canon == "stop" and tcs:
        mismatch = f"finish_reason={raw!r} implies no tool calls but {len(tcs)} present"
    if not mismatch:
        return []
    return [
        _make(
            "finish_reason_mismatch",
            "finish_reason contradicts the recorded message shape",
            FindingStatus.CONFIRMED,
            call,
            [path, "llm_calls[].responses.generations[0][0].message.tool_calls"],
            [
                Evidence(step_id=_sid(call), field_path=path, excerpt=raw),
                Evidence(
                    step_id=_sid(call),
                    field_path="llm_calls[].responses.generations[0][0].message.tool_calls",
                    excerpt=[t.get("name") for t in tcs],
                ),
            ],
            "Diff the provider's finish_reason against the AIMessage.tool_calls "
            "stored in the trace.",
            mismatch,
            trace,
        )
    ]


def _rule_reasoning_budget_exhausted(
    call: LLMCall, cfg: AnomalyConfig, trace: Optional[WorkflowTrace]
) -> list[Finding]:
    msg = get_primary_message(call)
    if msg is None:
        return []

    visible = get_visible_text(msg).strip()
    visible_tokens = get_visible_token_count(call)
    little_visible = (not visible) or (
        visible_tokens is not None
        and visible_tokens <= cfg.reasoning_max_visible_tokens
    )
    # Not the anomaly's scenario at all → this rule is RULED_OUT for this call.
    if not little_visible:
        return []

    rt, rt_path = get_reasoning_tokens(call)
    cap = call.max_tokens
    if rt is None or cap is None or cap <= 0:
        missing = []
        if rt is None:
            missing.append(
                "reasoning tokens (probed llm_calls[].token_usage.*reasoning*, "
                "message.usage_metadata.output_token_details.reasoning, "
                "message.response_metadata.usage.*reasoning*)"
            )
        if cap is None:
            missing.append("completion cap (llm_calls[].llm_config.max_tokens)")
        return [
            _make(
                "reasoning_budget_exhausted",
                "reasoning budget exhaustion cannot be evaluated",
                FindingStatus.UNRESOLVED,
                call,
                [
                    rt_path or "llm_calls[].token_usage",
                    "llm_calls[].llm_config.max_tokens",
                ],
                [],
                "Ensure the capture layer records usage_metadata.output_token_details "
                "and llm_config.max_tokens; then re-run.",
                "missing required field(s): " + "; ".join(missing),
                trace,
            )
        ]

    ratio = rt / cap
    if ratio < cfg.reasoning_near_limit_ratio:
        return []

    return [
        _make(
            "reasoning_budget_exhausted",
            "Reasoning consumed nearly the whole completion budget with little visible text",
            FindingStatus.CONFIRMED,
            call,
            [rt_path, "llm_calls[].llm_config.max_tokens"],
            [
                Evidence(step_id=_sid(call), field_path=rt_path, excerpt=rt),
                Evidence(
                    step_id=_sid(call),
                    field_path="llm_calls[].max_tokens",
                    excerpt=cap,
                ),
                Evidence(
                    step_id=_sid(call),
                    field_path="llm_calls[].responses.generations[0][0].message.content",
                    excerpt=visible[:200],
                ),
            ],
            "Raise max_tokens (or disable extended reasoning) and re-run this thread.",
            f"reasoning={rt} / cap={cap} = {ratio:.2f} ≥ "
            f"{cfg.reasoning_near_limit_ratio}, visible_tokens={visible_tokens}",
            trace,
        )
    ]


def _looks_truncated_json(s: str) -> bool:
    s = s.strip()
    if not s:
        return False
    if s.count("{") != s.count("}"):
        return True
    # crude string-parity check: unescaped quotes must be even
    in_str = False
    esc = False
    for ch in s:
        if esc:
            esc = False
            continue
        if ch == "\\":
            esc = True
            continue
        if ch == '"':
            in_str = not in_str
    return in_str


def _rule_invalid_or_partial_json(
    call: LLMCall, cfg: AnomalyConfig, trace: Optional[WorkflowTrace]
) -> list[Finding]:
    msg = get_primary_message(call)
    if msg is None:
        return []
    findings: list[Finding] = []

    # (a) raw provider tool-call argument strings
    for raw_index, raw in enumerate(get_raw_tool_argument_strings(msg)):
        try:
            json.loads(raw)
            continue
        except json.JSONDecodeError:
            pass
        truncated = _looks_truncated_json(raw)
        findings.append(
            _make(
                "invalid_or_partial_json",
                "Tool-call arguments are not valid JSON",
                FindingStatus.CONFIRMED,
                call,
                [
                    "llm_calls[].responses.generations[0][0].message"
                    f".additional_kwargs.tool_calls[{raw_index}]"
                    ".function.arguments"
                ],
                [
                    Evidence(
                        step_id=_sid(call),
                        field_path="llm_calls[].responses.generations[0][0]"
                        f".message.additional_kwargs.tool_calls[{raw_index}]"
                        ".function.arguments",
                        excerpt=raw[:200],
                    )
                ],
                "Reproduce the parse failure with json.loads(raw_arguments).",
                f"truncated_suspected={truncated}",
                trace,
            )
        )
        if truncated:
            findings[-1].detail += (
                " — also flagged by truncated_by_length on the same step"
                " when applicable"
            )
            # link the sibling truncated finding if present for this call
            for sib in _rule_truncated_by_length(call, cfg, trace):
                findings[-1].linked_step_ids.append(_sid(call))
                break

    # (b) structured-output responses when the call requested JSON
    rf = (call.llm_config or {}).get("response_format") or {}
    wants_json = isinstance(rf, dict) and rf.get("type") in {
        "json_object",
        "json_schema",
    }
    if wants_json:
        content = get_visible_text(msg).strip()
        if content:
            try:
                json.loads(content)
            except json.JSONDecodeError:
                findings.append(
                    _make(
                        "invalid_or_partial_json",
                        "Structured-output response is not valid JSON",
                        FindingStatus.CONFIRMED,
                        call,
                        ["llm_calls[].responses.generations[0][0].message.content"],
                        [
                            Evidence(
                                step_id=_sid(call),
                                field_path="llm_calls[].responses.generations[0][0]"
                                ".message.content",
                                excerpt=content[:200],
                            )
                        ],
                        "Reproduce the parse failure on message.content.",
                        "llm_config.response_format requested JSON but content failed to parse",
                        trace,
                    )
                )
    return findings


def _rule_unknown_tool_call(
    call: LLMCall, cfg: AnomalyConfig, trace: Optional[WorkflowTrace]
) -> list[Finding]:
    tcs = get_tool_calls(get_primary_message(call))
    if not tcs:
        return []
    bound_names = {
        t.get("name")
        for t in (call.bound_tools or [])
        if isinstance(t, dict) and t.get("name")
    }
    if not bound_names:
        # The recorder could not determine the bound tool list for this call.
        return [
            _make(
                "unknown_tool_call",
                "Bound tool list is not recorded on this LLM call",
                FindingStatus.UNRESOLVED,
                call,
                ["llm_calls[].bound_tools"],
                [],
                "Extend the capture layer to persist the bound tool list per LLM "
                "call (llm_calls[].bound_tools), then re-run.",
                "required field 'llm_calls[].bound_tools' (bound tool list) is not "
                "captured; cannot decide whether the called tool name is in the "
                "bound set",
                trace,
            )
        ]

    findings: list[Finding] = []
    for i, tc in enumerate(tcs):
        name = tc.get("name")
        if not name or name in bound_names:
            continue
        findings.append(
            _make(
                "unknown_tool_call",
                f"Called tool {name!r} is not in the bound tool list",
                FindingStatus.CONFIRMED,
                call,
                ["llm_calls[].responses"],
                [
                    Evidence(
                        step_id=_sid(call),
                        field_path="llm_calls[].responses",
                        excerpt=name,
                        locator=f"tool_calls[{i}].name (bound={sorted(bound_names)})",
                    )
                ],
                "Compare the called tool name with llm_calls[].bound_tools.",
                f"unknown tool {name!r}; bound={sorted(bound_names)}",
                trace,
            )
        )
    return findings


def _msg_signature(call: LLMCall) -> Optional[tuple]:
    msg = get_primary_message(call)
    if msg is None:
        return None
    text = get_visible_text(msg).strip()
    tcs = get_tool_calls(msg)
    tc_sig = tuple(
        sorted(
            (
                t.get("name") or "",
                json.dumps(t.get("args") or {}, sort_keys=True, default=str),
            )
            for t in tcs
        )
    )
    return (text, tc_sig)


def _dominant_line(text: str) -> tuple[str, int, int]:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return "", 0, 0
    counts: dict[str, int] = {}
    for ln in lines:
        counts[ln] = counts.get(ln, 0) + 1
    dom, n = max(counts.items(), key=lambda kv: kv[1])
    return dom, n, len(lines)


def _rule_degenerate_output(
    call: LLMCall, cfg: AnomalyConfig, trace: Optional[WorkflowTrace]
) -> list[Finding]:
    # Line-repetition sub-check (per call).
    msg = get_primary_message(call)
    text = get_visible_text(msg)
    dom, n, total = _dominant_line(text)
    if (
        total >= cfg.degenerate_min_lines
        and n >= cfg.degenerate_min_repeats
        and (n / total) >= cfg.degenerate_line_repeat_ratio
    ):
        return [
            _make(
                "degenerate_output",
                "Response is dominated by a repeated line",
                FindingStatus.CONFIRMED,
                call,
                ["llm_calls[].responses.generations[0][0].message.content"],
                [
                    Evidence(
                        step_id=_sid(call),
                        field_path="llm_calls[].responses.generations[0][0].message.content",
                        excerpt=text[:240],
                    )
                ],
                "Open the raw provider response for this run_id and compare "
                "line counts.",
                f"dominant line appears {n}/{total} times (ratio {n/total:.2f})",
                trace,
            )
        ]
    return []  # consecutive-repeat check handled at trace level below


# ---------------------------------------------------------------- R02 mid-structure
_CODE_FENCE_RE = re.compile(r"```")
_TERMINAL_PUNCT = ".!?\"'`)]}"


def _looks_mid_structure(text: str, expects_structured: bool) -> str:
    """Return a reason string when ``text`` looks cut off mid-structure, else ''."""
    s = text.rstrip()
    if not s:
        return ""
    # Unclosed JSON-ish braces / brackets.
    if s.count("{") > s.count("}") or s.count("[") > s.count("]"):
        return "unbalanced braces/brackets"
    # Unclosed code fence.
    if s.count("```") % 2 == 1:
        return "unclosed code fence"
    # Structured output expected and it ends without a terminal delimiter.
    if expects_structured and s and s[-1] not in _TERMINAL_PUNCT:
        return "structured output ends mid-value"
    # Plain prose ending mid-sentence with no terminal punctuation.
    if not expects_structured and s and s[-1] not in _TERMINAL_PUNCT:
        return "ends without terminal punctuation"
    return ""


def _balanced_array(s: str) -> bool:
    return s.count("[") == s.count("]")


def _rule_mid_structure(
    call: LLMCall, cfg: AnomalyConfig, trace: Optional[WorkflowTrace]
) -> list[Finding]:
    msg = get_primary_message(call)
    if msg is None:
        return []
    text = get_visible_text(msg)
    if not text.strip():
        return []
    raw_fr, _ = get_finish_reason(call)
    canon, _ = normalize(call.provider, raw_fr)
    structured = expects_json(call)
    reason = _looks_mid_structure(text, structured)
    if not reason:
        return []
    # Only a real concern when truncation is plausible: finish_reason length or
    # the output was expected to be structured.
    if canon != "length" and not structured:
        return []
    return [
        _make(
            "mid_structure_truncation",
            "Response appears cut off mid-structure",
            FindingStatus.SUSPECTED,
            call,
            ["llm_calls[].responses.generations[0][0].message.content"],
            [
                Evidence(
                    step_id=_sid(call),
                    field_path="llm_calls[].responses.generations[0][0].message.content",
                    excerpt=text[-cfg.max_excerpt_chars:],
                )
            ],
            "Check the tail of the raw response; confirm whether the provider "
            "stopped before completing the structure.",
            f"{reason}; finish_reason={raw_fr!r}, structured_expected={structured}",
            trace,
        )
    ]


# ---------------------------------------------------------------- R03 context window
def _rule_context_window_pressure(
    call: LLMCall, cfg: AnomalyConfig, trace: Optional[WorkflowTrace]
) -> list[Finding]:
    window = get_context_window(call)
    prompt_tokens = get_prompt_tokens(call)
    if window is None or prompt_tokens is None or window <= 0:
        return []
    ratio = prompt_tokens / window
    if ratio < cfg.context_window_ratio:
        return []
    return [
        _make(
            "context_window_pressure",
            "Prompt is near the model's context-window limit",
            FindingStatus.SUSPECTED,
            call,
            ["llm_calls[].prompt_tokens", "llm_calls[].context_window_tokens"],
            [
                Evidence(step_id=_sid(call), field_path="llm_calls[].prompt_tokens",
                         excerpt=prompt_tokens),
                Evidence(step_id=_sid(call), field_path="llm_calls[].context_window_tokens",
                         excerpt=window),
            ],
            "Compare prompt_tokens against the context window; if trimming is in "
            "place, inspect what was removed.",
            f"prompt_tokens={prompt_tokens} is {ratio:.1%} of window={window}",
            trace,
        )
    ]


# ---------------------------------------------------------------- R04 completion cap
def _rule_completion_at_cap(
    call: LLMCall, cfg: AnomalyConfig, trace: Optional[WorkflowTrace]
) -> list[Finding]:
    cap = get_max_tokens(call)
    completion = get_completion_tokens(call)
    if cap is None or completion is None or cap <= 0:
        return []
    if completion != cap:
        return []
    return [
        _make(
            "completion_at_max_tokens",
            "Completion tokens equal the configured max_tokens",
            FindingStatus.CONFIRMED,
            call,
            ["llm_calls[].token_usage", "llm_calls[].max_tokens"],
            [
                Evidence(step_id=_sid(call), field_path="llm_calls[].token_usage",
                         excerpt={"completion_tokens": completion}),
                Evidence(step_id=_sid(call), field_path="llm_calls[].max_tokens",
                         excerpt=cap),
            ],
            "Raise max_tokens and re-run; confirm the output was not cut off.",
            f"completion_tokens={completion} == max_tokens={cap}",
            trace,
        )
    ]


# ---------------------------------------------------------------- R06 refusal text
def _rule_refusal_text(
    call: LLMCall, cfg: AnomalyConfig, trace: Optional[WorkflowTrace]
) -> list[Finding]:
    msg = get_primary_message(call)
    if msg is None:
        return []
    text = get_visible_text(msg).lower()
    if not text.strip():
        return []
    hit = next((p for p in cfg.refusal_patterns if p.lower() in text), None)
    if hit is None:
        return []
    return [
        _make(
            "refusal_response",
            "Response contains a refusal / safety phrase",
            FindingStatus.SUSPECTED,
            call,
            ["llm_calls[].responses.generations[0][0].message.content"],
            [
                Evidence(
                    step_id=_sid(call),
                    field_path="llm_calls[].responses.generations[0][0].message.content",
                    excerpt=get_visible_text(msg)[: cfg.max_excerpt_chars],
                )
            ],
            "Read the response; decide whether the refusal is appropriate for the "
            "task or a false block.",
            f"matched refusal phrase {hit!r}",
            trace,
        )
    ]


# ---------------------------------------------------------------- structured output
def _strip_fence_and_prose(text: str) -> tuple[str, bool, bool]:
    """Return (candidate_json, had_fence, had_prose)."""
    stripped = text.strip()
    had_fence = stripped.startswith("```")
    if had_fence:
        # drop the opening fence line and a trailing fence
        body = stripped.split("\n", 1)[1] if "\n" in stripped else ""
        if body.rstrip().endswith("```"):
            body = body.rstrip()[: -3]
        stripped = body.strip()
    had_prose = False
    if stripped and stripped[0] not in "{[":
        # try to find the first JSON structure in the prose
        m = re.search(r"[\[{]", stripped)
        if m:
            had_prose = True
            stripped = stripped[m.start():]
    if stripped and stripped[-1] not in "}]":
        # trim trailing prose after the JSON
        m = re.search(r"[\}\]](?!.*[\}\]])", stripped, re.DOTALL)
        if m:
            had_prose = True
            stripped = stripped[: m.end()]
    return stripped, had_fence, had_prose


def _rule_json_wrapped(
    call: LLMCall, cfg: AnomalyConfig, trace: Optional[WorkflowTrace]
) -> list[Finding]:
    if not cfg.json_fence_prose_enabled or not expects_json(call):
        return []
    msg = get_primary_message(call)
    if msg is None:
        return []
    text = get_visible_text(msg).strip()
    if not text:
        return []
    candidate, had_fence, had_prose = _strip_fence_and_prose(text)
    if not (had_fence or had_prose):
        return []
    # Only flag when the stripped candidate is itself valid JSON: that proves the
    # wrapper is the only problem.
    try:
        json.loads(candidate)
    except json.JSONDecodeError:
        return []
    return [
        _make(
            "json_wrapped",
            "JSON response was wrapped in markdown or prose",
            FindingStatus.CONFIRMED,
            call,
            ["llm_calls[].responses.generations[0][0].message.content"],
            [
                Evidence(
                    step_id=_sid(call),
                    field_path="llm_calls[].responses.generations[0][0].message.content",
                    excerpt=text[: cfg.max_excerpt_chars],
                )
            ],
            "Downstream parsers may reject fenced/prose-wrapped JSON; strip the "
            "wrapper or tighten the prompt.",
            f"fence={had_fence}, prose={had_prose}; candidate parses as JSON",
            trace,
        )
    ]


def _rule_schema_violation(
    call: LLMCall, cfg: AnomalyConfig, trace: Optional[WorkflowTrace]
) -> list[Finding]:
    schema = get_expected_output_schema(call)
    if schema is None:
        return []
    msg = get_primary_message(call)
    if msg is None:
        return []
    text = get_visible_text(msg).strip()
    if not text:
        return []
    candidate, _, _ = _strip_fence_and_prose(text)
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        return []  # R07 handles invalid-JSON
    violations = _schema_violations(parsed, schema, ToolSelectionConfig())
    if not violations:
        return []
    return [
        _make(
            "structured_output_schema_violation",
            "Structured output does not satisfy the requested schema",
            FindingStatus.CONFIRMED,
            call,
            ["llm_calls[].responses.generations[0][0].message.content"],
            [
                Evidence(
                    step_id=_sid(call),
                    field_path="llm_calls[].responses.generations[0][0].message.content",
                    excerpt=candidate[: cfg.max_excerpt_chars],
                    locator=f"violations: {violations}",
                )
            ],
            "Compare the parsed JSON against the requested response_format schema.",
            f"schema violations: {'; '.join(violations)}",
            trace,
        )
    ]


def _rule_raw_parsed_disagree(
    call: LLMCall, cfg: AnomalyConfig, trace: Optional[WorkflowTrace]
) -> list[Finding]:
    if not expects_json(call):
        return []
    msg = get_primary_message(call)
    if msg is None:
        return []
    text = get_visible_text(msg).strip()
    if not text:
        return []
    # Parsed output must have been recorded for this to be comparable; skip
    # cleanly when the recorder did not parse the response.
    parsed = call.parsed_output
    if parsed is None:
        return []
    parsed_empty = parsed in ({}, [], "")
    if not parsed_empty:
        return []
    return [
        _make(
            "raw_parsed_disagree",
            "Parsed output is empty/defaulted but the raw response had content",
            FindingStatus.SUSPECTED,
            call,
            ["llm_calls[].responses.generations[0][0].message.content"],
            [
                Evidence(
                    step_id=_sid(call),
                    field_path="llm_calls[].responses.generations[0][0].message.content",
                    excerpt=text[: cfg.max_excerpt_chars],
                )
            ],
            "Check whether the downstream parser dropped the content; the raw "
            "response is authoritative.",
            "raw content present, parsed output empty/None",
            trace,
        )
    ]


# ---------------------------------------------------------------- R15 repeated tool call
def _norm_args(args: object) -> str:
    try:
        return json.dumps(args, sort_keys=True, default=str)
    except Exception:
        return repr(args)


def _rule_repeated_tool_call(
    trace: Optional[WorkflowTrace], cfg: AnomalyConfig
) -> list[Finding]:
    if trace is None:
        return []
    counts: dict[tuple[str, str], list[LLMCall]] = {}
    for call in trace.llm_calls:
        for tc in get_tool_calls(get_primary_message(call)):
            name = tc.get("name")
            if not name:
                continue
            key = (name, _norm_args(tc.get("args") or {}))
            counts.setdefault(key, []).append(call)
    findings: list[Finding] = []
    for (name, _args), calls in counts.items():
        if len(calls) < cfg.repeated_tool_call_min:
            continue
        last = calls[-1]
        findings.append(
            _make(
                "repeated_tool_call",
                f"Tool {name!r} called with identical arguments "
                f"{len(calls)}×",
                FindingStatus.SUSPECTED,
                last,
                ["llm_calls[].responses.generations[0][0].message.tool_calls"],
                [
                    Evidence(
                        step_id=_sid(last),
                        field_path="llm_calls[].responses.generations[0][0].message.tool_calls",
                        excerpt={"tool": name, "args": _args, "count": len(calls)},
                    )
                ],
                "Inspect whether the tool result changed between calls; identical "
                "repeats often indicate a loop.",
                f"{name} called {len(calls)}× with identical args "
                f"(threshold {cfg.repeated_tool_call_min})",
                trace,
            )
        )
    return findings


# ---------------------------------------------------------------- R16 near-duplicate
def _rule_near_duplicate(
    trace: Optional[WorkflowTrace], cfg: AnomalyConfig
) -> list[Finding]:
    if trace is None:
        return []
    findings: list[Finding] = []
    # Group calls by owning node so comparisons stay within one node.
    by_node: dict[Optional[UUID], list[LLMCall]] = {}
    for c in trace.llm_calls:
        by_node.setdefault(c.parent_run_id, []).append(c)
    for calls in by_node.values():
        if len(calls) < cfg.near_duplicate_min_repeats:
            continue
        for i in range(len(calls) - cfg.near_duplicate_min_repeats + 1):
            window = calls[i : i + cfg.near_duplicate_min_repeats]
            texts = [
                get_visible_text(get_primary_message(c)) for c in window
            ]
            if not all(t.strip() for t in texts):
                continue
            base = texts[0]
            ratios = [
                difflib.SequenceMatcher(None, base, t).ratio() for t in texts[1:]
            ]
            if ratios and min(ratios) >= cfg.near_duplicate_ratio:
                last = window[-1]
                findings.append(
                    _make(
                        "near_duplicate_responses",
                        f"{cfg.near_duplicate_min_repeats} near-identical "
                        "responses in the same node",
                        FindingStatus.SUSPECTED,
                        last,
                        ["llm_calls[].responses.generations[0][0].message.content"],
                        [
                            Evidence(
                                step_id=_sid(last),
                                field_path="llm_calls[].responses.generations[0][0]"
                                ".message.content",
                                excerpt=last and texts[-1][: cfg.max_excerpt_chars],
                            )
                        ],
                        "Compare the consecutive assistant messages; near-identical "
                        "outputs suggest the model is stuck.",
                        f"min similarity {min(ratios):.2f} ≥ "
                        f"{cfg.near_duplicate_ratio} over "
                        f"{cfg.near_duplicate_min_repeats} calls",
                        trace,
                    )
                )
                # one finding per run per node window start
                break
    return findings


# ---------------------------------------------------------------- R17 degenerate n-gram
def _rule_degenerate_ngram(
    call: LLMCall, cfg: AnomalyConfig, trace: Optional[WorkflowTrace]
) -> list[Finding]:
    msg = get_primary_message(call)
    if msg is None:
        return []
    text = get_visible_text(msg)
    words = text.split()
    n = cfg.degenerate_ngram_size
    if n <= 0 or len(words) < n * cfg.degenerate_ngram_min_repeats:
        return []
    counts: dict[tuple[str, ...], int] = {}
    for i in range(len(words) - n + 1):
        gram = tuple(words[i : i + n])
        counts[gram] = counts.get(gram, 0) + 1
    gram, reps = max(counts.items(), key=lambda kv: kv[1])
    if reps < cfg.degenerate_ngram_min_repeats:
        return []
    excerpt = " ".join(gram)[: cfg.max_excerpt_chars]
    return [
        _make(
            "degenerate_ngram_repetition",
            "A phrase repeats degenerately within the response",
            FindingStatus.SUSPECTED,
            call,
            ["llm_calls[].responses.generations[0][0].message.content"],
            [
                Evidence(
                    step_id=_sid(call),
                    field_path="llm_calls[].responses.generations[0][0].message.content",
                    excerpt=excerpt,
                )
            ],
            "Open the raw response; repeated n-grams indicate a generation loop.",
            f"{n}-word phrase repeated {reps}× (threshold "
            f"{cfg.degenerate_ngram_min_repeats})",
            trace,
        )
    ]


# ---------------------------------------------------------------- R19 ignores tool error
def _tool_returned_error(tc) -> bool:
    if tc.errors:
        return True
    payload = tc.parsed_output
    if isinstance(payload, dict):
        for k, v in payload.items():
            if isinstance(k, str) and k.lower() in {"error", "err", "exception"}:
                return bool(v)
        status = payload.get("status")
        if isinstance(status, str) and status.lower() in {"error", "failed", "failure"}:
            return True
    if isinstance(payload, str):
        low = payload.lower()
        if low.startswith("error") or "traceback" in low:
            return True
    return tc.status == "failed"


def _rule_ignores_tool_error(
    trace: Optional[WorkflowTrace], cfg: AnomalyConfig
) -> list[Finding]:
    if trace is None or not trace.llm_calls:
        return []
    findings: list[Finding] = []
    calls = trace.llm_calls
    for i in range(1, len(calls)):
        prev, cur = calls[i - 1], calls[i]
        # Tools that ran between prev and cur (by time).
        between = [
            t
            for t in trace.tool_calls
            if t.start_time
            and prev.end_time
            and cur.start_time
            and prev.end_time <= t.start_time <= cur.start_time
        ]
        errored = [t for t in between if _tool_returned_error(t)]
        if not errored:
            continue
        text = get_visible_text(get_primary_message(cur)).lower()
        if not text.strip():
            continue
        acked = any(tok in text for tok in cfg.tool_error_ack_tokens)
        if acked:
            continue
        findings.append(
            _make(
                "ignores_tool_error",
                "Response does not acknowledge a prior tool error",
                FindingStatus.SUSPECTED,
                cur,
                ["llm_calls[].responses.generations[0][0].message.content"],
                [
                    Evidence(
                        step_id=_sid(cur),
                        field_path="llm_calls[].responses.generations[0][0]"
                        ".message.content",
                        excerpt=get_visible_text(get_primary_message(cur))[
                            : cfg.max_excerpt_chars
                        ],
                    ),
                    Evidence(
                        step_id=str(errored[0].run_id),
                        field_path="tool_calls[].status",
                        excerpt=errored[0].status,
                        locator=f"tool {errored[0].tool_name!r} errored",
                    ),
                ],
                "Check whether the response should have reported the tool failure.",
                f"tool(s) {[t.tool_name for t in errored]} errored before this "
                "response, which contains no error acknowledgement",
                trace,
            )
        )
    return findings


def _rule_degenerate_consecutive(
    trace: Optional[WorkflowTrace], cfg: AnomalyConfig
) -> list[Finding]:
    if trace is None or not trace.llm_calls:
        return []
    findings: list[Finding] = []
    run: list[LLMCall] = []
    last_sig: Optional[tuple] = None
    for call in trace.llm_calls:
        sig = _msg_signature(call)
        if sig is None:
            last_sig = None
            run = []
            continue
        if sig == last_sig:
            run.append(call)
        else:
            last_sig = sig
            run = [call]
        if len(run) == cfg.degenerate_min_repeats:
            for c in run:
                findings.append(
                    _make(
                        "degenerate_output",
                        f"Same assistant message repeated {cfg.degenerate_min_repeats}× consecutively",
                        FindingStatus.CONFIRMED,
                        c,
                        ["llm_calls[].responses.generations[0][0].message"],
                        [
                            Evidence(
                                step_id=_sid(c),
                                field_path="llm_calls[].responses.generations[0][0].message",
                                excerpt=_msg_signature(c),
                            )
                        ],
                        "Sort llm_calls by start_time; the same signature repeats "
                        f"{cfg.degenerate_min_repeats}+ times in a row.",
                        f"consecutive run of {cfg.degenerate_min_repeats} identical signatures "
                        f"ending at run_id={_sid(c)}",
                        trace,
                    )
                )
    return findings


def _rule_empty_or_missing_generations(
    call: LLMCall, cfg: AnomalyConfig, trace: Optional[WorkflowTrace]
) -> list[Finding]:
    if call.errors:
        return [
            _make(
                "empty_or_missing_generations",
                "Provider error recorded for this LLM call",
                FindingStatus.CONFIRMED,
                call,
                ["llm_calls[].errors"],
                [
                    Evidence(
                        step_id=_sid(call),
                        field_path="llm_calls[].errors",
                        excerpt=[e.error_type for e in call.errors],
                    )
                ],
                "Open the ErrorRecord attached to this LLMCall.",
                "one or more ErrorRecord objects on llm_calls[].errors",
                trace,
            )
        ]

    resp = call.responses
    if resp is None or resp == {}:
        return [
            _make(
                "empty_or_missing_generations",
                "No response payload recorded",
                FindingStatus.CONFIRMED,
                call,
                ["llm_calls[].responses"],
                [
                    Evidence(
                        step_id=_sid(call),
                        field_path="llm_calls[].responses",
                        excerpt=resp,
                    )
                ],
                "Confirm llm_calls[].responses for this run_id.",
                "responses is None or {}",
                trace,
            )
        ]
    if isinstance(resp, dict) and "generations" in resp:
        gens = resp["generations"]
        empty = (
            not isinstance(gens, list)
            or not gens
            or (isinstance(gens[0], list) and not gens[0])
        )
        if empty:
            return [
                _make(
                    "empty_or_missing_generations",
                    "Provider returned no generations",
                    FindingStatus.CONFIRMED,
                    call,
                    ["llm_calls[].responses.generations"],
                    [
                        Evidence(
                            step_id=_sid(call),
                            field_path="llm_calls[].responses.generations",
                            excerpt=gens,
                        )
                    ],
                    "Confirm the provider response for this run_id was empty.",
                    "generations list is empty",
                    trace,
                )
            ]
    return []


def _rule_reasoning_channel_tool_call(
    call: LLMCall, cfg: AnomalyConfig, trace: Optional[WorkflowTrace]
) -> list[Finding]:
    """R20: raw reasoning/analysis extras carry a call naming a declared tool,
    while the parsed message has no tool_calls.

    The parsed message is authoritative for what the agent could execute: empty
    ``tool_calls`` means the call never reached the tool node. A call-shaped
    string in a reasoning-channel extra is *consistent with* the serving layer
    -- not the agent, not the detector -- having emitted the call in the wrong
    channel, but it is not proof, so the finding is SUSPECTED.
    """
    msg = get_primary_message(call)
    if msg is None:
        return []
    if get_tool_calls(msg):
        return []
    extras = get_reasoning_channel_texts(msg, cfg.reasoning_call_fields)
    if not extras:
        return []
    try:
        pattern = re.compile(cfg.reasoning_call_pattern)
    except re.error:
        return [
            _make(
                "reasoning_channel_tool_call",
                "reasoning_call_pattern is not a valid regex",
                FindingStatus.UNRESOLVED,
                call,
                ["llm_calls[].responses"],
                [],
                "Fix AnomalyConfig.reasoning_call_pattern; the reasoning-channel "
                "tool-call check could not run.",
                f"invalid regex: {cfg.reasoning_call_pattern!r}",
                trace,
            )
        ]

    declared = {
        str(t.get("name"))
        for t in call.bound_tools
        if isinstance(t, dict) and t.get("name")
    }

    findings: list[Finding] = []
    for container_field, text in extras:
        named = [
            m.group("tool")
            for m in pattern.finditer(text)
            if m.groupdict().get("tool")
        ]
        if not named:
            continue
        field_path = (
            f"llm_calls[].responses.generations[0][0].message.{container_field}"
        )
        excerpt = text[: cfg.max_excerpt_chars]
        for tool in dict.fromkeys(named):
            in_bound = tool in declared
            if in_bound:
                status = FindingStatus.SUSPECTED
            else:
                status = FindingStatus.UNRESOLVED
            bound_note = (
                f"{tool!r} is a declared (bound) tool"
                if in_bound
                else f"{tool!r} is not in bound_tools; the name may be unrecorded"
            )
            findings.append(
                _make(
                    "reasoning_channel_tool_call",
                    f"Tool call for {tool!r} appears in the reasoning channel "
                    f"but the parsed message has no tool_calls",
                    status,
                    call,
                    [field_path, "llm_calls[].responses.generations[0][0].message.tool_calls"],
                    [
                        Evidence(
                            step_id=_sid(call),
                            field_path=field_path,
                            excerpt=excerpt,
                        ),
                        Evidence(
                            step_id=_sid(call),
                            field_path=(
                                "llm_calls[].responses.generations[0][0]"
                                ".message.tool_calls"
                            ),
                            excerpt=[],
                        ),
                    ],
                    f"Dump the raw provider response for this run_id and confirm the "
                    f"call for {tool!r} sits in {container_field} rather than "
                    "tool_calls; then re-run the same prompt on another model/serving "
                    "path to confirm the serving layer is the cause.",
                    f"reasoning extra {container_field} contains a call-shaped "
                    f"'to=...{tool}...' string; parsed tool_calls == []; {bound_note}",
                    trace,
                )
            )
    return findings


# ---------------------------------------------------------------- entry point

_RULES = (
    (
        "empty_response",
        "LLM response has no visible text and no tool calls",
        lambda c, cfg, t: _rule_empty_response(c, cfg, t),
    ),
    (
        "truncated_by_length",
        "Output hit the token limit",
        lambda c, cfg, t: _rule_truncated_by_length(c, cfg, t),
    ),
    (
        "blocked_response",
        "Provider blocked the response",
        lambda c, cfg, t: _rule_blocked_response(c, cfg, t),
    ),
    (
        "reasoning_budget_exhausted",
        "Reasoning consumed the completion budget",
        lambda c, cfg, t: _rule_reasoning_budget_exhausted(c, cfg, t),
    ),
    (
        "invalid_or_partial_json",
        "Tool args / structured output not valid JSON",
        lambda c, cfg, t: _rule_invalid_or_partial_json(c, cfg, t),
    ),
    (
        "finish_reason_mismatch",
        "finish_reason contradicts message shape",
        lambda c, cfg, t: _rule_finish_reason_mismatch(c, cfg, t),
    ),
    (
        "unknown_tool_call",
        "Called tool not in bound tool list",
        lambda c, cfg, t: _rule_unknown_tool_call(c, cfg, t),
    ),
    (
        "degenerate_output",
        "Repeated message / repeated lines",
        lambda c, cfg, t: _rule_degenerate_output(c, cfg, t),
    ),
    (
        "empty_or_missing_generations",
        "Empty provider response or error",
        lambda c, cfg, t: _rule_empty_or_missing_generations(c, cfg, t),
    ),
    (
        "mid_structure_truncation",
        "Response cut off mid-structure",
        lambda c, cfg, t: _rule_mid_structure(c, cfg, t),
    ),
    (
        "context_window_pressure",
        "Prompt near the context window",
        lambda c, cfg, t: _rule_context_window_pressure(c, cfg, t),
    ),
    (
        "completion_at_max_tokens",
        "Completion hit max_tokens",
        lambda c, cfg, t: _rule_completion_at_cap(c, cfg, t),
    ),
    (
        "refusal_response",
        "Refusal / safety phrase",
        lambda c, cfg, t: _rule_refusal_text(c, cfg, t),
    ),
    (
        "json_wrapped",
        "JSON wrapped in fence/prose",
        lambda c, cfg, t: _rule_json_wrapped(c, cfg, t),
    ),
    (
        "structured_output_schema_violation",
        "Structured output violates its schema",
        lambda c, cfg, t: _rule_schema_violation(c, cfg, t),
    ),
    (
        "raw_parsed_disagree",
        "Raw response and parsed output disagree",
        lambda c, cfg, t: _rule_raw_parsed_disagree(c, cfg, t),
    ),
    (
        "degenerate_ngram_repetition",
        "Degenerate n-gram repetition",
        lambda c, cfg, t: _rule_degenerate_ngram(c, cfg, t),
    ),
    (
        "tool_args_violate_schema",
        "Tool-call args violate the declared schema",
        lambda c, cfg, t: _rule_tool_args_schema(c, cfg, t),
    ),
    (
        "reasoning_channel_tool_call",
        "Tool call emitted in the reasoning channel, not parsed",
        lambda c, cfg, t: _rule_reasoning_channel_tool_call(c, cfg, t),
    ),
)

# Rules that need the whole ordered run (cross-call / within-run).
_RUN_RULES = (
    ("repeated_tool_call", "Identical tool call repeated", _rule_repeated_tool_call),
    ("near_duplicate_responses", "Near-identical responses", _rule_near_duplicate),
    ("ignores_tool_error", "Response ignores a tool error", _rule_ignores_tool_error),
)


def _rule_tool_args_schema(
    call: LLMCall, cfg: AnomalyConfig, trace: Optional[WorkflowTrace]
) -> list[Finding]:
    """R13: tool-call arguments violate the declared JSON schema of the tool."""
    tcs = get_tool_calls(get_primary_message(call))
    if not tcs:
        return []
    findings: list[Finding] = []
    for i, tc in enumerate(tcs):
        name = tc.get("name")
        if not name:
            continue
        schema = _schema_for(call, name)
        if schema is None:
            continue
        violations = _schema_violations(tc.get("args"), schema, ToolSelectionConfig())
        if not violations:
            continue
        findings.append(
            _make(
                "tool_args_violate_schema",
                f"Tool-call arguments for {name!r} violate its schema",
                FindingStatus.CONFIRMED,
                call,
                ["llm_calls[].responses"],
                [
                    Evidence(
                        step_id=_sid(call),
                        field_path="llm_calls[].responses",
                        excerpt={name: violations},
                        locator=f"tool_calls[{i}].args (violations: {violations})",
                    )
                ],
                f"Compare tool_calls[{i}].args with the declared args_schema in "
                "llm_calls[].bound_tools.",
                f"schema violations: {'; '.join(violations)}",
                trace,
            )
        )
    return findings


def detect_llm_response_anomalies(
    trace: Optional[WorkflowTrace],
    store: object = None,
    config: Optional[AnomalyConfig] = None,
) -> FindingBundle:
    """Detector entry point. `store` is reserved for future SQLite/other backends;
    this implementation reads only from `trace` (the recorded WorkflowTrace).
    """
    cfg = config or AnomalyConfig()
    findings: list[Finding] = []
    ruled_out: list[Finding] = []
    calls = list(trace.llm_calls) if trace else []

    for rule_id, title, fn in _RULES:
        rule_findings: list[Finding] = []
        for call in calls:
            rule_findings.extend(fn(call, cfg, trace))
        # Trace-level extra pass for degenerate consecutive signatures
        if rule_id == "degenerate_output":
            rule_findings.extend(_rule_degenerate_consecutive(trace, cfg))
        if rule_findings:
            findings.extend(rule_findings)
        else:
            ruled_out.append(_ruled_out(rule_id, title, len(calls)))

    for rule_id, title, run_fn in _RUN_RULES:
        rule_findings = run_fn(trace, cfg)
        if rule_findings:
            findings.extend(rule_findings)
        else:
            ruled_out.append(_ruled_out(rule_id, title, len(calls)))

    # stable ordering for determinism
    def _key(f: Finding):
        return (f.rule_id, f.step_ids[0] if f.step_ids else "", f.status.value)

    findings.sort(key=_key)
    ruled_out.sort(key=lambda f: f.rule_id)
    if trace is not None:
        finalize_findings(findings, trace)
    return FindingBundle(findings=findings, ruled_out=ruled_out)
