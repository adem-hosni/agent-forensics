"""Detector: LLM response anomalies."""

from __future__ import annotations

import json
from typing import Optional
from uuid import UUID

from ..events import LLMCall, WorkflowTrace
from .config import AnomalyConfig
from .extract import (
    get_finish_reason,
    get_primary_message,
    get_raw_tool_argument_strings,
    get_reasoning_tokens,
    get_tool_calls,
    get_visible_text,
    get_visible_token_count,
)
from .findings import Evidence, Finding, FindingBundle, FindingStatus
from .finish_reasons import normalize
from .refs import finalize_findings

# ---------------------------------------------------------------- helpers


def _sid(call: LLMCall) -> str:
    return str(call.run_id)


def _downstream_consumed(
    call: LLMCall, trace: Optional[WorkflowTrace]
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
        consumed, why = _downstream_consumed(call, trace)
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
)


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

    # stable ordering for determinism
    def _key(f: Finding):
        return (f.rule_id, f.step_ids[0] if f.step_ids else "", f.status.value)

    findings.sort(key=_key)
    ruled_out.sort(key=lambda f: f.rule_id)
    if trace is not None:
        finalize_findings(findings, trace)
    return FindingBundle(findings=findings, ruled_out=ruled_out)
