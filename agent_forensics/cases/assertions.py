"""Map each Finding to a concrete, machine-checkable assertion.

Assertions are generated from CONFIRMED **and** SUSPECTED findings, per the
regression-case spec. Duplicate findings (same rule/step/path) yield a single
assertion.

Note on rule-id shape: `llm_response` emits bare rule ids ("empty_response"),
while the other detectors emit prefixed ones ("config_diff.prompt_system",
"tool_drift.shape_change", "context_checks.missing_system_prompt"). This module
normalizes both shapes so dispatch works for either.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from ..analysis.findings import Finding, FindingStatus

# Every rule emitted by the llm_response detector (bare ids, as observed).
_LLM_RESPONSE_RULES = {
    "empty_response",
    "truncated_by_length",
    "blocked_response",
    "reasoning_budget_exhausted",
    "invalid_or_partial_json",
    "finish_reason_mismatch",
    "unknown_tool_call",
    "degenerate_output",
    "empty_or_missing_generations",
}

_KNOWN_PREFIXES = (
    "llm_response.",
    "context_checks.",
    "config_diff.",
    "tool_drift.",
    "prompt_diff.",
)


def _aid(prefix: str, *parts: str) -> str:
    key = "|".join(parts)
    return f"a_{prefix}_{hashlib.sha256(key.encode()).hexdigest()[:10]}"


def _excerpt(value: Any, n: int = 400) -> str:
    s = value if isinstance(value, str) else json.dumps(value, default=str)
    return s if len(s) <= n else s[: n - 1] + "…"


def _finding_id(f: Finding) -> str:
    key = "|".join(
        [
            f.rule_id,
            ",".join(sorted(f.step_ids)),
            f.field_paths[0] if f.field_paths else "",
        ]
    )
    return hashlib.sha256(key.encode()).hexdigest()[:12]


def _short_rule(rule: str) -> str:
    """Strip a known detector prefix. Idempotent on already-short rules."""
    for prefix in _KNOWN_PREFIXES:
        if rule.startswith(prefix):
            return rule[len(prefix) :]
    return rule


def _fail_msg(f: Finding) -> str:
    if f.evidence and f.evidence[0].excerpt is not None:
        return f"Original evidence ({f.rule_id}): " f"{_excerpt(f.evidence[0].excerpt)}"
    return f"Original finding: {f.title}"


def _assertion(
    finding: Finding,
    rule: str,
    kind: str,
    description: str,
    expected: Any,
) -> dict:
    return {
        "id": _aid(kind, _finding_id(finding), rule),
        "source_finding_id": _finding_id(finding),
        "rule": rule,
        "kind": kind,
        "description": description,
        "expected": expected,
        "failure_message": _fail_msg(finding),
    }


def assertions_from_findings(findings: list[Finding]) -> list[dict]:
    out: list[dict] = []
    seen_finding_ids: set[str] = set()

    for f in findings:
        # Per spec: assertions come from CONFIRMED *and* SUSPECTED findings.
        if f.status not in (FindingStatus.CONFIRMED, FindingStatus.SUSPECTED):
            continue

        fid = _finding_id(f)
        if fid in seen_finding_ids:
            continue
        seen_finding_ids.add(fid)

        rule = f.rule_id
        short = _short_rule(rule)
        detector = rule.split(".", 1)[0] if "." in rule else ""

        # --- llm_response rules (short or prefixed form) -------------
        if short == "empty_response":
            out.append(
                _assertion(
                    f,
                    rule,
                    "response_not_empty",
                    "Model response has visible text or tool calls.",
                    None,
                )
            )
        elif short == "truncated_by_length":
            out.append(
                _assertion(
                    f,
                    rule,
                    "finish_reason_not_length",
                    "Response must not be truncated by token limit.",
                    None,
                )
            )
        elif short == "blocked_response":
            out.append(
                _assertion(
                    f,
                    rule,
                    "finish_reason_not_filtered",
                    "Response must not be blocked by a content filter.",
                    None,
                )
            )
        elif short == "invalid_or_partial_json":
            out.append(
                _assertion(
                    f,
                    rule,
                    "tool_args_parse_as_json",
                    "Tool-call arguments must parse as JSON.",
                    None,
                )
            )
        elif short == "finish_reason_mismatch":
            out.append(
                _assertion(
                    f,
                    rule,
                    "finish_reason_consistent",
                    "finish_reason must agree with the presence of tool calls.",
                    None,
                )
            )
        elif short == "reasoning_budget_exhausted":
            out.append(
                _assertion(
                    f,
                    rule,
                    "visible_output_sufficient",
                    "Reasoning tokens must not exhaust the token budget with "
                    "no visible output.",
                    None,
                )
            )
        elif short == "degenerate_output":
            out.append(
                _assertion(
                    f,
                    rule,
                    "response_not_repeated",
                    "Response must not repeat the same content consecutively.",
                    None,
                )
            )
        elif short == "empty_or_missing_generations":
            out.append(
                _assertion(
                    f,
                    rule,
                    "response_present",
                    "Response must not be empty or missing.",
                    None,
                )
            )

        # --- context_checks rules -----------------------------------
        elif short == "missing_system_prompt":
            out.append(
                _assertion(
                    f,
                    rule,
                    "prompt_has_system",
                    "Prompt must include a system message.",
                    None,
                )
            )
        elif short == "truncation_marker":
            out.append(
                _assertion(
                    f,
                    rule,
                    "prompt_no_truncation_marker",
                    "Prompt must not contain a truncation marker.",
                    None,
                )
            )
        elif short == "orphan_tool_result":
            out.append(
                _assertion(
                    f,
                    rule,
                    "prompt_no_orphan_tool",
                    "Every tool result must have a matching tool call.",
                    None,
                )
            )
        elif short == "tool_call_without_result":
            out.append(
                _assertion(
                    f,
                    rule,
                    "prompt_no_unmatched_tool_call",
                    "Every tool call must have a matching result.",
                    None,
                )
            )
        elif short == "duplicate_segment":
            out.append(
                _assertion(
                    f,
                    rule,
                    "prompt_no_duplicate_segments",
                    "No two prompt segments may be identical.",
                    None,
                )
            )
        elif short.startswith("contradictory_value."):
            key = short.split(".", 1)[1]
            out.append(
                _assertion(
                    f,
                    rule,
                    "prompt_no_contradiction",
                    f"Field {key!r} must have a consistent value across segments.",
                    key,
                )
            )
        elif short == "ungrounded_argument":
            out.append(
                _assertion(
                    f,
                    rule,
                    "ungrounded_argument_absent",
                    "Tool-call arguments must appear in prior context.",
                    None,
                )
            )

        # --- config_diff / prompt_diff / tool_drift -----------------
        # These emit prefixed rule ids today; keep the prefix check.
        elif detector == "config_diff" or rule.startswith("config_diff."):
            out.append(
                _assertion(
                    f,
                    rule,
                    "config_component_matches_baseline",
                    f"Component {rule!r} must match the pinned baseline value.",
                    None,
                )
            )
        elif detector == "tool_drift" or rule.startswith("tool_drift."):
            out.append(
                _assertion(
                    f,
                    rule,
                    "no_drift_against_profile",
                    "Tool output must match the pinned profile.",
                    None,
                )
            )
        # unknown_tool_call (UNRESOLVED) has no rule, so no assertion.

    out.sort(key=lambda a: a["id"])
    return out


# ---- user-supplied outcome assertions ----------------------------


def user_assertions_from_flags(
    *,
    expect_contains: list[str] | None = None,
    expect_not_contains: list[str] | None = None,
    expect_regex: list[str] | None = None,
    expect_json_path: list[str] | None = None,
    expect_tool: list[str] | None = None,
    expect_no_tool_call: bool = False,
) -> list[dict]:
    out: list[dict] = []

    def _mk(kind: str, payload: Any, desc: str) -> None:
        out.append(
            {
                "id": _aid("user", kind, json.dumps(payload, sort_keys=True)),
                "source_finding_id": "user",
                "rule": f"user.{kind}",
                "kind": kind,
                "description": desc,
                "expected": payload,
                "failure_message": f"User-supplied outcome check failed: {desc}",
            }
        )

    for s in expect_contains or []:
        _mk("response_contains", s, f"Response must contain {s!r}.")
    for s in expect_not_contains or []:
        _mk("response_not_contains", s, f"Response must not contain {s!r}.")
    for s in expect_regex or []:
        _mk("response_matches_regex", s, f"Response must match regex {s!r}.")
    for spec in expect_json_path or []:
        if "=" not in spec:
            continue
        path, want = spec.split("=", 1)
        _mk(
            "response_json_path",
            {"path": path, "value": want},
            f"Response JSON path {path!r} must equal {want!r}.",
        )
    for name in expect_tool or []:
        _mk("response_calls_tool", name, f"Response must call tool {name!r}.")
    if expect_no_tool_call:
        _mk("response_no_tool_call", True, "Response must not call any tool.")

    out.sort(key=lambda a: a["id"])
    return out
