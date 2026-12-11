"""Detector: final-answer behavioural failures (classes 1 and 5, bounded).

The system cannot judge whether an answer is *correct* without an oracle and an
LLM call, both of which the project forbids. This detector makes only
deterministic, data-backed claims about the answer a completed run produced:

* ``behavioral.final_answer_unusable`` (CONFIRMED) — the run reported success
  (``completed`` and not ``failed``) but produced no final assistant message, or
  a placeholder one ("[no answer]", "N/A", "I don't know", ...). The failure is
  directly demonstrated by the recorded final model response.
* ``behavioral.final_answer_contradicts_tool_status`` (SUSPECTED) — a tool in
  this same run returned a decision-like fact (``status``/``state``/...) with a
  value from a closed vocabulary (``issued``, ``fulfilled``, ``active``, ...),
  and the final answer asserts the explicit opposite without also stating the
  value. It is SUSPECTED because the contradiction is read from text, not from
  semantics; the tool record is kept as supporting evidence.

Not handled here (out of scope without an oracle): a fluent, well-formed answer
that is simply wrong. Such a run can legitimately stay ``UNRESOLVED``.
"""

from __future__ import annotations

from typing import Any, Optional

from ..events import LLMCall, ToolCall, WorkflowTrace
from .behavioral_config import BehavioralConfig
from .extract import get_primary_message, get_tool_calls, get_visible_text
from .findings import Evidence, Finding, FindingBundle, FindingStatus
from .refs import finalize_findings

_DECISION_KEYS = ("status", "state", "result", "outcome", "decision", "disposition")

# Canonical value -> tokens that assert the opposite. Tokens deliberately do not
# contain the canonical value, so "still <value>" never trips the rule. The
# vocabulary covers common status/state words seen in tool payloads; unmatched
# values simply produce no finding (the detector never guesses).
_OPPOSITES: dict[str, tuple[str, ...]] = {
    "issued": (
        "declined", "rejected", "denied", "failed", "could not", "unable to",
        "paused", "on hold", "on-hold", "hold", "cancelled", "canceled",
        "backorder", "pending", "not issued", "never issued",
    ),
    "fulfilled": (
        "pending", "cancelled", "canceled", "backorder", "failed", "paused",
        "on hold", "declined", "rejected", "unfulfilled", "not fulfilled",
    ),
    "active": (
        "inactive", "suspended", "disabled", "deactivated", "blocked",
        "paused", "expired", "closed", "terminated",
    ),
    "approved": (
        "denied", "rejected", "declined", "not approved", "paused",
        "pending", "on hold",
    ),
    "granted": ("denied", "rejected", "refused", "declined", "revoked"),
    "completed": ("incomplete", "failed", "pending", "aborted", "paused"),
    "succeeded": ("failed", "error", "unsuccessful", "pending"),
    "success": ("failed", "error", "unsuccessful", "pending"),
    "paid": ("unpaid", "pending", "failed", "declined", "refunded", "voided"),
    "shipped": (
        "pending", "cancelled", "canceled", "backorder", "not shipped",
        "unshipped", "on hold",
    ),
    "delivered": ("undelivered", "pending", "in transit", "shipped", "failed"),
    "open": ("closed", "resolved", "cancelled", "canceled"),
    "enabled": ("disabled", "inactive", "blocked", "suspended"),
    "verified": ("unverified", "failed", "rejected", "pending"),
    "valid": ("invalid", "expired", "revoked", "rejected"),
    "confirmed": ("unconfirmed", "cancelled", "canceled", "pending", "rejected"),
    "in_stock": ("out of stock", "out-of-stock", "unavailable", "backorder"),
    "available": ("unavailable", "out of stock", "out-of-stock"),
}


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


def _normalize_answer(text: str) -> str:
    return " ".join(text.strip().lower().split()).rstrip(".")


def _answer_text(trace: WorkflowTrace, call: Optional[LLMCall]) -> str:
    if call is None:
        return ""
    return get_visible_text(get_primary_message(call))


def _facts(trace: WorkflowTrace) -> list[tuple[ToolCall, str, str]]:
    """Collect (tool, key, value) decision-like facts from parsed tool output."""
    out: list[tuple[ToolCall, str, str]] = []
    for tool in trace.tool_calls:
        payload = tool.parsed_output
        items = payload if isinstance(payload, list) else [payload]
        for item in items:
            if not isinstance(item, dict):
                continue
            for key in _DECISION_KEYS:
                val = item.get(key)
                if isinstance(val, str) and val.strip():
                    out.append((tool, key, val.strip()))
    return out


def _rule_answer_unusable(
    trace: WorkflowTrace, cfg: BehavioralConfig
) -> list[Finding]:
    if trace.failed or not trace.llm_calls:
        return []
    call = _answer_call(trace)
    placeholders = {_normalize_answer(p) for p in cfg.placeholder_answers}

    if call is None:
        last = trace.llm_calls[-1]
        return [
            Finding(
                rule_id="behavioral.final_answer_unusable",
                title="Run completed with no final answer message",
                status=FindingStatus.CONFIRMED,
                step_ids=[_sid(last)],
                field_paths=[_indexed_path(trace, _sid(last), "llm_calls", "responses")],
                evidence=[
                    Evidence(
                        step_id=_sid(last),
                        field_path=_indexed_path(
                            trace, _sid(last), "llm_calls", "responses"
                        ),
                        excerpt="[no terminal assistant message]",
                        locator="last LLM call is a tool-calling message",
                    )
                ],
                contradicting_evidence=[],
                how_to_verify=(
                    "Confirm the run completed without any tool-call-free assistant "
                    "message in llm_calls[].responses."
                ),
                detail="run completed but no terminal assistant message was recorded",
            )
        ]

    text = _answer_text(trace, call)
    if text.strip() and _normalize_answer(text) not in placeholders:
        return []
    # Contradicting fact: the run reported completion, so the unusable answer
    # is the only signal — record it rather than hiding it.
    contradicting = []
    if trace.completed:
        contradicting.append(
            Evidence(
                step_id="",
                field_path="completed",
                excerpt=True,
                locator="run completed successfully, yet the answer is unusable",
            )
        )
    return [
        Finding(
            rule_id="behavioral.final_answer_unusable",
            title="Run completed with an unusable final answer",
            status=FindingStatus.CONFIRMED,
            step_ids=[_sid(call)],
            field_paths=[_indexed_path(trace, _sid(call), "llm_calls", "responses")],
            evidence=[
                Evidence(
                    step_id=_sid(call),
                    field_path=_indexed_path(
                        trace, _sid(call), "llm_calls", "responses"
                    ),
                    excerpt=text[:200],
                    locator="final answer message content",
                )
            ],
            contradicting_evidence=contradicting,
            how_to_verify="Inspect the final assistant message content.",
            detail=f"final answer is empty or a placeholder ({text!r})",
        )
    ]


def _rule_contradicts_status(
    trace: WorkflowTrace, cfg: BehavioralConfig
) -> list[Finding]:
    call = _answer_call(trace)
    if call is None:
        return []
    answer = _answer_text(trace, call).lower()[: cfg.max_answer_chars]
    if not answer:
        return []

    findings: list[Finding] = []
    seen: set[tuple[str, str]] = set()
    for tool, key, raw_value in _facts(trace):
        value = raw_value.lower()
        opposites = _OPPOSITES.get(value)
        if not opposites:
            continue
        if value in answer:
            continue
        hit = next((o for o in opposites if o in answer), None)
        if hit is None:
            continue
        sig = (key, value)
        if sig in seen:
            continue
        seen.add(sig)
        answer_path = _indexed_path(trace, _sid(call), "llm_calls", "responses")
        fact_path = _indexed_path(trace, _sid(tool), "tool_calls", "parsed_output")
        findings.append(
            Finding(
                rule_id="behavioral.final_answer_contradicts_tool_status",
                title=(
                    f"Final answer contradicts fetched {key}={raw_value!r}"
                ),
                status=FindingStatus.SUSPECTED,
                step_ids=[_sid(call)],
                field_paths=[answer_path, fact_path],
                evidence=[
                    Evidence(
                        step_id=_sid(call),
                        field_path=answer_path,
                        excerpt=hit,
                        locator=f"final answer asserts {hit!r}",
                    ),
                    Evidence(
                        step_id=_sid(tool),
                        field_path=fact_path,
                        excerpt={key: raw_value},
                        locator=f"tool {tool.tool_name!r} returned {key}={raw_value!r}",
                    ),
                ],
                contradicting_evidence=[],
                how_to_verify=(
                    f"Compare tool {tool.tool_name!r} {key}={raw_value!r} with the "
                    f"final answer, which says {hit!r}."
                ),
                detail=(
                    f"tool returned {key}={raw_value!r}, but the final answer "
                    f"contains the opposite {hit!r}"
                ),
            )
        )
    return findings


def detect_final_answer_issues(
    trace: Optional[WorkflowTrace],
    store: object = None,
    config: Optional[BehavioralConfig] = None,
) -> FindingBundle:
    """Detector entry point for bounded behavioural checks (classes 1 and 5)."""
    cfg = config or BehavioralConfig()
    if trace is None:
        return FindingBundle(
            findings=[], ruled_out=[]
        )

    findings: list[Finding] = []
    ruled_out: list[Finding] = []

    unusable = _rule_answer_unusable(trace, cfg)
    if unusable:
        findings.extend(unusable)
    else:
        ruled_out.append(
            Finding(
                rule_id="behavioral.final_answer_unusable",
                title="Run produced a usable final answer",
                status=FindingStatus.RULED_OUT,
                how_to_verify="Re-run with -v; the check ran and found nothing.",
                detail="final answer message is present and non-placeholder",
            )
        )

    contradiction = _rule_contradicts_status(trace, cfg)
    if contradiction:
        findings.extend(contradiction)
    else:
        ruled_out.append(
            Finding(
                rule_id="behavioral.final_answer_contradicts_tool_status",
                title="Final answer does not contradict fetched statuses",
                status=FindingStatus.RULED_OUT,
                how_to_verify="Re-run with -v; the check ran and found nothing.",
                detail=(
                    f"scanned {len(_facts(trace))} decision-like tool fact(s)"
                ),
            )
        )

    findings.sort(key=lambda f: (f.rule_id, f.step_ids[0] if f.step_ids else ""))
    ruled_out.sort(key=lambda f: f.rule_id)
    finalize_findings(findings, trace)
    return FindingBundle(findings=findings, ruled_out=ruled_out)
