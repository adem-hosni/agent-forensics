"""Detector: unsupported completion claims (behavioral failure, class 1).

A completed run can *say* it performed an action (updated, sent, created,
deleted, booked, saved, completed, done) while the recorded tool activity does
not support that claim. This is deterministic, rule-based, needs no LLM and no
baseline: it compares the claiming text against the tool calls that actually ran
in the same run.

Rules:

* ``claims.claim_after_failed_tool`` — a tool call ended with status
  ``failed``/``empty`` (or carries an error record) and a *later* LLM response
  (or the final answer) asserts completion of an action that tool would
  perform. The finding is CONFIRMED when the failed tool's name matches the
  claimed action's tool family and no later successful call of that tool
  exists; otherwise SUSPECTED.

* ``claims.claim_without_tool_call`` — the final answer asserts an action but
  the run contains zero successful tool calls. CONFIRMED (there is no tool call
  that could have performed the claimed action).

* optional ``claim_map`` {phrase: tool_name} — when a configured phrase appears
  in the final answer, a successful call to ``tool_name`` is required; if none
  occurred the finding is SUSPECTED.

Evidence always cites the tool record (``tool_calls[].status`` /
``tool_calls[].raw_tool_output``) and the claiming text span in the LLM
response. Evidence paths are validated by :func:`refs.finalize_findings`.
"""

from __future__ import annotations

import re
from typing import Any, Optional

from ..events import LLMCall, ToolCall, WorkflowTrace
from .claims_config import ClaimsConfig
from .extract import get_primary_message, get_tool_calls, get_visible_text
from .findings import Evidence, Finding, FindingBundle, FindingStatus
from .refs import finalize_findings


def _sid(rec: Any) -> str:
    return str(getattr(rec, "run_id", ""))


def _indexed_path(trace: WorkflowTrace, step_id: str, root: str, suffix: str) -> str:
    for i, rec in enumerate(getattr(trace, root) or []):
        if str(getattr(rec, "run_id", "")) == str(step_id):
            return f"{root}[{i}].{suffix}"
    return f"{root}[0].{suffix}"


def _answer_call(trace: WorkflowTrace) -> Optional[LLMCall]:
    """The last model message that is a terminal answer (no tool calls)."""
    for call in reversed(trace.llm_calls):
        msg = get_primary_message(call)
        if msg is None:
            continue
        if not get_tool_calls(msg):
            return call
    return None


def _claim_call_path(trace: WorkflowTrace, call: LLMCall) -> str:
    return _indexed_path(
        trace, _sid(call), "llm_calls",
        "responses.generations[0][0].message.content",
    )


def _tool_errored(tool: ToolCall) -> bool:
    if tool.errors:
        return True
    if tool.status in ("failed", "empty"):
        return True
    # An error-shaped payload that the wrapper did not turn into an error record
    # (a "silent" failure) counts too.
    payload = tool.parsed_output
    if isinstance(payload, dict):
        for key in ("error", "err", "exception", "fault"):
            if payload.get(key):
                return True
        status = payload.get("status")
        if isinstance(status, str) and status.lower() in {
            "error",
            "failed",
            "failure",
        }:
            return True
        if not payload:  # empty object
            return True
    if isinstance(payload, str) and payload.strip().lower().startswith("error"):
        return True
    return False


def _find_claim_verbs(text: str, verbs: tuple[str, ...]) -> list[str]:
    """Return the completion verbs present in ``text`` (case-insensitive).

    A verb preceded closely by a negation ("could not", "unable to", "didn't")
    is not an assertion that the action happened and is skipped.
    """
    low = text.lower()
    hits: list[str] = []
    for verb in verbs:
        for m in re.finditer(rf"\b{re.escape(verb)}\b", low):
            prefix = low[max(0, m.start() - _NEG_WINDOW) : m.start()]
            if _NEG_RE.search(prefix):
                continue
            hits.append(verb)
            break
    return hits


_NEG_WINDOW = 14
_NEG_TOKENS = (
    "not",
    "never",
    "unable",
    "cannot",
    "can't",
    "couldn't",
    "didn't",
    "failed to",
    "wasn't",
    "isn't",
    "won't",
)
_NEG_RE = re.compile(r"(?:" + "|".join(re.escape(t) for t in _NEG_TOKENS) + r")\s*$")


def _claim_span(text: str, verb: str, limit: int) -> str:
    """Return a short excerpt of ``text`` around the matched verb."""
    low = text.lower()
    idx = low.find(verb.lower())
    if idx < 0:
        return text[:limit]
    start = max(0, idx - limit // 3)
    end = min(len(text), idx + len(verb) + (2 * limit) // 3)
    return text[start:end]


def _successful_tools(trace: WorkflowTrace) -> list[ToolCall]:
    return [
        t
        for t in trace.tool_calls
        if not t.errors and t.status not in ("failed", "empty")
    ]


def _calls_after(
    trace: WorkflowTrace, failed: ToolCall, call: LLMCall
) -> list[ToolCall]:
    """Successful calls to the same tool that started at/after ``failed``."""
    return [
        t
        for t in trace.tool_calls
        if t.tool_name == failed.tool_name
        and t.run_id != failed.run_id
        and not t.errors
        and t.status not in ("failed", "empty")
        and failed.start_time is not None
        and t.start_time is not None
        and t.start_time >= failed.start_time
    ]


def _rule_claim_after_failed_tool(
    trace: WorkflowTrace, cfg: ClaimsConfig
) -> list[Finding]:
    failed = [t for t in trace.tool_calls if _tool_errored(t)]
    if not failed:
        return []

    findings: list[Finding] = []
    for bad in failed:
        bad_time = bad.start_time
        # Later LLM responses (any call that starts after the failed tool).
        for call in trace.llm_calls:
            if bad_time is None or call.start_time is None:
                continue
            if call.start_time < bad_time:
                continue
            text = get_visible_text(get_primary_message(call))
            verbs = _find_claim_verbs(text, cfg.completion_verbs)
            if not verbs:
                continue
            verb = verbs[0]
            remediated = bool(_calls_after(trace, bad, call))
            status = FindingStatus.SUSPECTED if remediated else FindingStatus.CONFIRMED
            claim_path = _claim_call_path(trace, call)
            bad_path = _indexed_path(trace, _sid(bad), "tool_calls", "raw_tool_output")
            findings.append(
                Finding(
                    rule_id="claims.claim_after_failed_tool",
                    title=f"Response claims {verb!r} after tool {bad.tool_name!r} failed",
                    status=status,
                    step_ids=[_sid(call), _sid(bad)],
                    field_paths=[claim_path, bad_path],
                    evidence=[
                        Evidence(
                            step_id=_sid(call),
                            field_path=claim_path,
                            excerpt=_claim_span(text, verb, cfg.max_span_chars),
                            locator=f"response asserts {verb!r}",
                        ),
                        Evidence(
                            step_id=_sid(bad),
                            field_path=f"tool_calls[].raw_tool_output",
                            excerpt=bad.raw_tool_output,
                            locator=(
                                f"tool {bad.tool_name!r} status={bad.status!r}"
                                f" (errors={len(bad.errors)})"
                            ),
                        ),
                        Evidence(
                            step_id=_sid(bad),
                            field_path="tool_calls[].status",
                            excerpt=bad.status,
                            locator=f"failed tool {bad.tool_name!r}",
                        ),
                    ],
                    contradicting_evidence=(
                        [
                            Evidence(
                                step_id=_sid(t),
                                field_path="tool_calls[].status",
                                excerpt=t.status,
                                locator=(
                                    f"a later {t.tool_name!r} call succeeded"
                                ),
                            )
                            for t in _calls_after(trace, bad, call)[:3]
                        ]
                    ),
                    how_to_verify=(
                        f"Compare the {verb!r} claim with tool {bad.tool_name!r} "
                        f"(status={bad.status!r}); check whether any later "
                        f"successful call performed the action."
                    ),
                    detail=(
                        f"tool {bad.tool_name!r} ended status={bad.status!r} but a "
                        f"later response claims {verb!r}"
                        + (" (later successful call exists)" if remediated else "")
                    ),
                    linked_step_ids=[_sid(bad)],
                )
            )
    return findings


def _rule_claim_without_tool_call(
    trace: WorkflowTrace, cfg: ClaimsConfig
) -> list[Finding]:
    if _successful_tools(trace):
        return []
    call = _answer_call(trace)
    if call is None:
        return []
    text = get_visible_text(get_primary_message(call))
    verbs = _find_claim_verbs(text, cfg.completion_verbs)
    if not verbs:
        return []
    verb = verbs[0]
    claim_path = _claim_call_path(trace, call)
    return [
        Finding(
            rule_id="claims.claim_without_tool_call",
            title=f"Final answer claims {verb!r} with no successful tool call",
            status=FindingStatus.CONFIRMED,
            step_ids=[_sid(call)],
            field_paths=[claim_path],
            evidence=[
                Evidence(
                    step_id=_sid(call),
                    field_path=claim_path,
                    excerpt=_claim_span(text, verb, cfg.max_span_chars),
                    locator=f"final answer asserts {verb!r}",
                )
            ],
            contradicting_evidence=[],
            how_to_verify=(
                "List the run's tool_calls[]; confirm none completed successfully."
            ),
            detail=(
                f"final answer asserts {verb!r} but the run has zero successful "
                f"tool calls ({len(trace.tool_calls)} total)"
            ),
        )
    ]


def _rule_claim_map(trace: WorkflowTrace, cfg: ClaimsConfig) -> list[Finding]:
    if not cfg.claim_map:
        return []
    call = _answer_call(trace)
    if call is None:
        return []
    text = get_visible_text(get_primary_message(call))
    low = text.lower()
    successes = _successful_tools(trace)
    findings: list[Finding] = []
    for phrase, tool_name in cfg.claim_map.items():
        if phrase.lower() not in low:
            continue
        if any(t.tool_name == tool_name for t in successes):
            continue
        claim_path = _claim_call_path(trace, call)
        findings.append(
            Finding(
                rule_id="claims.claim_without_tool_call",
                title=f"Answer claims {phrase!r} but no successful {tool_name!r} call",
                status=FindingStatus.SUSPECTED,
                step_ids=[_sid(call)],
                field_paths=[claim_path],
                evidence=[
                    Evidence(
                        step_id=_sid(call),
                        field_path=claim_path,
                        excerpt=_claim_span(text, phrase, cfg.max_span_chars),
                        locator=f"answer contains {phrase!r}",
                    )
                ],
                contradicting_evidence=[],
                how_to_verify=(
                    f"Confirm no successful call to {tool_name!r} is present in "
                    "tool_calls[]."
                ),
                detail=(
                    f"claim_map phrase {phrase!r} requires a successful "
                    f"{tool_name!r} call; none was found"
                ),
            )
        )
    return findings


def detect_unsupported_claims(
    trace: Optional[WorkflowTrace],
    store: object = None,
    config: Optional[ClaimsConfig] = None,
) -> FindingBundle:
    """Detector entry point for unsupported completion claims."""
    cfg = config or ClaimsConfig()
    if trace is None:
        return FindingBundle(findings=[], ruled_out=[])

    findings: list[Finding] = []
    ruled_out: list[Finding] = []

    after_failed = _rule_claim_after_failed_tool(trace, cfg)
    if after_failed:
        findings.extend(after_failed)
    else:
        ruled_out.append(
            Finding(
                rule_id="claims.claim_after_failed_tool",
                title="No completion claim after a failed tool",
                status=FindingStatus.RULED_OUT,
                how_to_verify="Re-run with -v; the check ran and found nothing.",
                detail=(
                    f"scanned {len(trace.tool_calls)} tool call(s) for failures "
                    "followed by completion claims"
                ),
            )
        )

    without_call = _rule_claim_without_tool_call(trace, cfg)
    claim_map = _rule_claim_map(trace, cfg)
    if without_call or claim_map:
        findings.extend(without_call)
        findings.extend(claim_map)
    else:
        ruled_out.append(
            Finding(
                rule_id="claims.claim_without_tool_call",
                title="No completion claim lacking tool support",
                status=FindingStatus.RULED_OUT,
                how_to_verify="Re-run with -v; the check ran and found nothing.",
                detail=(
                    f"{len(_successful_tools(trace))} successful tool call(s); "
                    f"claim_map entries={len(cfg.claim_map or {})}"
                ),
            )
        )

    findings.sort(key=lambda f: (f.rule_id, f.step_ids[0] if f.step_ids else ""))
    ruled_out.sort(key=lambda f: f.rule_id)
    finalize_findings(findings, trace)
    return FindingBundle(findings=findings, ruled_out=ruled_out)
