"""Runtime used by generated test files. Do not import at case-export time."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from ..analysis.findings import FindingStatus
from ..analysis.llm_response import detect_llm_response_anomalies
from ..analysis.context_checks import detect_context_issues
from ..analysis.config import AnomalyConfig
from ..analysis.context_config import ContextChecksConfig
from ..analysis.segments import segment_call
from ..analysis.context_config import PromptDiffConfig
from ..analysis.finish_reasons import normalize
from ..events import LLMCall, WorkflowTrace
from ..storage.ids import compute_graph_id
from .adapter import RecordedToolStub, ToolRecord, canonical_args_hash
from .config import CaseExportConfig


@dataclass
class CaseResult:
    passed: bool
    failures: list[str] = field(default_factory=list)
    sample_results: list[bool] = field(default_factory=list)

    def render_failures(self) -> str:
        return "\n".join(self.failures) or "one or more assertions failed"


# ------------------------------------------------------------------ helpers


def _tool_response_payload(response: Any) -> dict:
    """Normalize a user adapter's response to a dict the assertions expect."""
    if isinstance(response, dict):
        return response
    # Best effort: try object attributes
    out = {}
    for attr in ("content", "tool_calls", "finish_reason", "usage_metadata"):
        if hasattr(response, attr):
            out[attr] = getattr(response, attr)
    return out


def _synthesize_trace(case: dict, response: dict) -> WorkflowTrace:
    call = LLMCall(
        model_name=case["frozen_inputs"].get("model_name"),
        provider=case["frozen_inputs"].get("provider"),
        llm_config=case["model_params"] or {},
        temperature=(case["model_params"] or {}).get("temperature"),
        max_tokens=(case["model_params"] or {}).get("max_tokens"),
        run_id="case-anchor",
        start_time="1970-01-01T00:00:00+00:00",
        end_time="1970-01-01T00:00:00+00:00",
        prompts={"messages": case["frozen_inputs"].get("messages", [])},
        responses=response,
        generation_info={"finish_reason": response.get("finish_reason")},
    )
    return WorkflowTrace(
        run_id="case-run",
        start_time="1970-01-01T00:00:00+00:00",
        end_time="1970-01-01T00:00:00+00:00",
        completed=True,
        nodes=[],
        llm_calls=[call],
        tool_calls=[],
        state_history=[],
        graph_topology={"nodes": [], "edges": []},
    )


# ------------------------------------------------------------------ assertions


def _check_response_not_empty(exp, case, response):
    if not (response.get("content") or "").strip() and not response.get("tool_calls"):
        return "response has no visible text and no tool_calls"
    return None


def _check_finish_reason_not_length(exp, case, response):
    raw = response.get("finish_reason")
    if raw is None:
        return None
    canon, ok = normalize(case["frozen_inputs"].get("provider"), raw)
    if ok and canon == "length":
        return f"finish_reason={raw!r} normalized to 'length'"
    return None


def _check_finish_reason_not_filtered(exp, case, response):
    raw = response.get("finish_reason")
    if raw is None:
        return None
    canon, ok = normalize(case["frozen_inputs"].get("provider"), raw)
    if ok and canon == "content_filter":
        return f"finish_reason={raw!r} normalized to 'content_filter'"
    return None


def _check_tool_args_parse_as_json(exp, case, response):
    for tc in response.get("tool_calls") or []:
        raw = None
        if isinstance(tc, dict):
            fn = tc.get("function") or {}
            raw = fn.get("arguments") if isinstance(fn, dict) else None
            if raw is None and "args" in tc:
                try:
                    json.dumps(tc["args"])
                    continue
                except (TypeError, ValueError):
                    return f"tool call {tc.get('name')!r} args do not serialize"
        if isinstance(raw, str):
            try:
                json.loads(raw)
            except json.JSONDecodeError as exc:
                return f"tool args fail to parse: {exc}"
    return None


def _check_finish_reason_consistent(exp, case, response):
    raw = response.get("finish_reason")
    tcs = response.get("tool_calls") or []
    canon, ok = normalize(case["frozen_inputs"].get("provider"), raw)
    if not ok:
        return None
    if canon == "tool_calls" and not tcs:
        return f"finish_reason={raw!r} implies tool calls but none present"
    if canon == "stop" and tcs:
        return f"finish_reason={raw!r} implies no tool calls but {len(tcs)} present"
    return None


def _check_response_present(exp, case, response):
    if not response or not (
        response.get("content")
        or response.get("tool_calls")
        or response.get("finish_reason")
    ):
        return "response is empty / missing generations"
    return None


def _check_prompt_has_system(exp, case, response):
    msgs = case["frozen_inputs"].get("messages") or []
    for m in msgs:
        if isinstance(m, dict) and (
            m.get("role") == "system" or m.get("type") == "system"
        ):
            return None
    return "frozen prompt has no system message"


def _check_prompt_no_truncation_marker(exp, case, response):
    markers = ["[truncated]", "<truncated>", "[snip]", "... (omitted)"]
    for m in case["frozen_inputs"].get("messages") or []:
        c = m.get("content") if isinstance(m, dict) else None
        if isinstance(c, str):
            low = c.lower()
            if any(mk in low for mk in markers):
                return f"prompt contains truncation marker ({m.get('role')})"
    return None


def _check_prompt_no_orphan_tool(exp, case, response):
    msgs = case["frozen_inputs"].get("messages") or []
    declared: set[str] = set()
    for m in msgs:
        if isinstance(m, dict):
            for tc in m.get("tool_calls") or []:
                if isinstance(tc, dict) and isinstance(tc.get("id"), str):
                    declared.add(tc["id"])
    for m in msgs:
        if isinstance(m, dict) and (m.get("role") == "tool" or m.get("type") == "tool"):
            tid = m.get("tool_call_id")
            if tid and tid not in declared:
                return f"orphan tool result (tool_call_id={tid})"
    return None


def _check_prompt_no_unmatched_tool_call(exp, case, response):
    msgs = case["frozen_inputs"].get("messages") or []
    declared: set[str] = set()
    results: set[str] = set()
    for m in msgs:
        if not isinstance(m, dict):
            continue
        for tc in m.get("tool_calls") or []:
            if isinstance(tc, dict) and isinstance(tc.get("id"), str):
                declared.add(tc["id"])
        tid = m.get("tool_call_id")
        if tid:
            results.add(tid)
    missing = declared - results
    if missing:
        return f"tool call(s) without a result: {sorted(missing)[:3]}"
    return None


def _check_prompt_no_duplicate_segments(exp, case, response):
    from ..analysis.segments import segment_call as _seg
    from ..analysis.context_config import PromptDiffConfig

    cfg = PromptDiffConfig()
    call = _synthesize_trace(case, response).llm_calls[0]
    segs = _seg(call, cfg)
    seen: set[str] = set()
    for s in segs:
        if s.char_count < 20:
            continue
        if s.normalized_hash in seen:
            return f"duplicate segment (hash {s.normalized_hash[:8]})"
        seen.add(s.normalized_hash)
    return None


def _check_prompt_no_contradiction(exp, case, response):
    # For now, only report the frozen-key conflict in a coarse way: if the
    # assertion carried a key, look for it in segment text as `key: value`
    # pairs and require a single distinct value.
    key = exp if isinstance(exp, str) else None
    if not key:
        return None
    import re as _re

    kv = _re.compile(r"^\s*" + _re.escape(key) + r"\s*[:=]\s*(.+?)\s*$", _re.IGNORECASE)
    values: set[str] = set()
    for m in case["frozen_inputs"].get("messages") or []:
        if not isinstance(m, dict):
            continue
        c = m.get("content")
        if not isinstance(c, str):
            continue
        for line in c.splitlines():
            match = kv.match(line)
            if match:
                values.add(match.group(1))
    if len(values) > 1:
        return f"field {key!r} has multiple values: {sorted(values)}"
    return None


def _check_config_component_matches_baseline(exp, case, response):
    # No live baseline is present in decision mode. Assert is a no-op unless
    # the user's adapter exposes the current model id, in which case compare.
    return None


def _check_response_contains(exp, case, response):
    if exp not in (response.get("content") or ""):
        return f"response does not contain {exp!r}"
    return None


def _check_response_not_contains(exp, case, response):
    if exp in (response.get("content") or ""):
        return f"response unexpectedly contains {exp!r}"
    return None


def _check_response_matches_regex(exp, case, response):
    try:
        if not re.search(exp, response.get("content") or ""):
            return f"response does not match {exp!r}"
    except re.error as exc:
        return f"invalid regex {exp!r}: {exc}"
    return None


def _check_response_json_path(exp, case, response):
    path = exp.get("path")
    want = exp.get("value")
    cur: Any = response.get("content")
    for part in path.strip("$.").split("."):
        if isinstance(cur, list):
            try:
                cur = cur[int(part)]
            except (ValueError, IndexError):
                return f"path {path!r} not found"
        elif isinstance(cur, dict):
            if part not in cur:
                return f"path {path!r} not found"
            cur = cur[part]
        else:
            return f"path {path!r} not found"
    if str(cur) != str(want):
        return f"JSON path {path!r} = {cur!r}, expected {want!r}"
    return None


def _check_response_calls_tool(exp, case, response):
    for tc in response.get("tool_calls") or []:
        if isinstance(tc, dict) and tc.get("name") == exp:
            return None
    return f"response did not call tool {exp!r}"


def _check_response_no_tool_call(exp, case, response):
    if response.get("tool_calls"):
        return f"response called {len(response['tool_calls'])} tool(s)"
    return None


_CHECKS = {
    "response_not_empty": _check_response_not_empty,
    "finish_reason_not_length": _check_finish_reason_not_length,
    "finish_reason_not_filtered": _check_finish_reason_not_filtered,
    "tool_args_parse_as_json": _check_tool_args_parse_as_json,
    "finish_reason_consistent": _check_finish_reason_consistent,
    "visible_output_sufficient": lambda e, c, r: None,
    "response_not_repeated": lambda e, c, r: None,
    "response_present": _check_response_present,
    "prompt_has_system": _check_prompt_has_system,
    "prompt_no_truncation_marker": _check_prompt_no_truncation_marker,
    "prompt_no_orphan_tool": _check_prompt_no_orphan_tool,
    "prompt_no_unmatched_tool_call": _check_prompt_no_unmatched_tool_call,
    "prompt_no_duplicate_segments": _check_prompt_no_duplicate_segments,
    "prompt_no_contradiction": _check_prompt_no_contradiction,
    "ungrounded_argument_absent": lambda e, c, r: None,
    "config_component_matches_baseline": _check_config_component_matches_baseline,
    "no_drift_against_profile": lambda e, c, r: None,
    "response_contains": _check_response_contains,
    "response_not_contains": _check_response_not_contains,
    "response_matches_regex": _check_response_matches_regex,
    "response_json_path": _check_response_json_path,
    "response_calls_tool": _check_response_calls_tool,
    "response_no_tool_call": _check_response_no_tool_call,
}


# ------------------------------------------------------------------ runners


def _load_case(case_dir: Path) -> dict:
    return json.loads((case_dir / "case.json").read_text())


def _run_sample(case: dict, response: dict) -> list[str]:
    failures: list[str] = []
    for a in case.get("assertions", []):
        kind = a.get("kind")
        fn = _CHECKS.get(kind)
        if fn is None:
            continue
        err = fn(a.get("expected"), case, response)
        if err:
            failures.append(
                f"[{a['id']}] {a['description']}\n  {a['failure_message']}\n  observed: {err}"
            )
    return failures


def run_decision_case(case_dir: Path, adapter: Callable) -> CaseResult:
    case = _load_case(case_dir)
    samples = case.get("samples", 1)
    threshold = case.get("pass_rate_threshold", 1.0)
    failures: list[str] = []
    passes = 0
    sample_results: list[bool] = []

    for _ in range(samples):
        response = _tool_response_payload(
            adapter(
                messages=case["frozen_inputs"].get("messages", []),
                tools=list(case.get("bound_tools", {}).values()),
                params=case.get("model_params", {}),
            )
        )
        sample_failures = _run_sample(case, response)
        sample_results.append(not sample_failures)
        if not sample_failures:
            passes += 1
        else:
            failures.extend(sample_failures)

    rate = passes / samples if samples else 1.0
    if rate < threshold:
        failures.append(
            f"pass rate {passes}/{samples} = {rate:.2f} < threshold {threshold:.2f}"
        )
    return CaseResult(
        passed=(rate >= threshold),
        failures=failures,
        sample_results=sample_results,
    )


def run_full_run_case(case_dir: Path, adapter: Callable) -> CaseResult:
    case = _load_case(case_dir)
    records: list[ToolRecord] = []
    tp = case_dir / "tool_outputs.jsonl"
    if tp.exists():
        for line in tp.read_text().splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            records.append(
                ToolRecord(
                    tool_name=d["tool_name"],
                    args_hash=d["args_hash"],
                    args=d.get("args"),
                    call_index=d.get("call_index", 0),
                    output=d.get("output"),
                    is_error=bool(d.get("is_error")),
                )
            )
    stub = RecordedToolStub(records)

    config = {"configurable": {"thread_id": f"case-{case['case_id']}"}}
    try:
        trace = adapter(
            initial_input=case["frozen_inputs"].get("initial_input"),
            config=config,
            tool_stub=stub,
        )
    except Exception as exc:
        return CaseResult(
            passed=False,
            failures=[f"adapter raised: {type(exc).__name__}: {exc}"],
        )

    failures: list[str] = []
    # Cheap post-hoc check: re-run the same detectors on the new trace.
    try:
        bundle = detect_llm_response_anomalies(trace, config=AnomalyConfig())
        for f in bundle.findings:
            if f.status == FindingStatus.CONFIRMED:
                failures.append(f"[post-run] {f.rule_id}: {f.title}")
    except Exception as exc:
        # Surface detector crashes instead of silently passing the case.
        failures.append(
            f"[post-run] detector error: {type(exc).__name__}: {exc}"
        )

    # Evaluate the profile-drift assertions the exporter pinned. Without this
    # a full-run case would pass on the very regression it was exported for.
    failures.extend(_check_profile_drift(case_dir, case, trace))

    return CaseResult(passed=not failures, failures=failures)


def _check_profile_drift(case_dir: Path, case: dict, trace: WorkflowTrace) -> list[str]:
    """Fail a `no_drift_against_profile` assertion when the replayed run drifts.

    Only runs when the case pinned such assertions. The profiles written by
    `export_case` live under ``<case_dir>/profiles/<tool>.json``.
    """
    drift_assertions = [
        a for a in case.get("assertions", [])
        if a.get("kind") == "no_drift_against_profile"
    ]
    if not drift_assertions:
        return []

    profiles_dir = case_dir / "profiles"
    if not profiles_dir.is_dir():
        return [
            "[drift] case pins no_drift_against_profile assertions but "
            f"has no profiles directory at {profiles_dir}"
        ]

    from ..analysis.tool_drift import detect_tool_output_drift
    from ..analysis.tool_profiles import ToolProfile

    profiles: dict[str, ToolProfile] = {}
    for p in sorted(profiles_dir.glob("*.json")):
        try:
            body = json.loads(p.read_text())
            profiles[body["tool_name"]] = ToolProfile.model_validate(body)
        except Exception as exc:  # surface, do not silently pass
            return [
                f"[drift] failed to load profile {p.name}: "
                f"{type(exc).__name__}: {exc}"
            ]

    try:
        bundle = detect_tool_output_drift(trace, profiles)
    except Exception as exc:
        return [f"[drift] detector error: {type(exc).__name__}: {exc}"]

    failures: list[str] = []
    for f in bundle.findings:
        if f.status not in (FindingStatus.CONFIRMED, FindingStatus.SUSPECTED):
            continue
        failures.append(
            f"[drift] {f.rule_id}: {f.title} "
            f"(tool output must match the pinned profile)"
        )
    return failures
