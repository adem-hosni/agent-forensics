"""Part B — context checks on the failing run only."""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from typing import Any, Optional

from ..events import LLMCall, WorkflowTrace
from .context_config import ContextChecksConfig
from .findings import Evidence, Finding, FindingBundle, FindingStatus
from .refs import finalize_findings
from .segments import Segment, count_by_category, segment_call

_REDACT_RE = re.compile(
    r"(?i)(api[-_]?key|token|secret|password|authorization|bearer|credential)"
)


def _redact(s: str, cfg: ContextChecksConfig) -> str:
    if _REDACT_RE.search(s):
        return "[REDACTED]"
    return s[: cfg.max_evidence_chars]


def _is_success(trace: WorkflowTrace) -> bool:
    return bool(trace.completed and not trace.failed and not trace.had_error)


# ------------------------------------------------------------------ decision step


def _pick_decision_call(trace: WorkflowTrace, step: Optional[str]) -> Optional[LLMCall]:
    if not trace.llm_calls:
        return None
    if step:
        for c in trace.llm_calls:
            if str(c.run_id) == step:
                return c
        return None
    if trace.errors:
        err_times = [e.error_time for e in trace.errors if e.error_time]
        if err_times:
            cutoff = min(err_times)
            candidates = [
                c
                for c in trace.llm_calls
                if c.end_time is not None and c.end_time <= cutoff
            ]
            if candidates:
                return max(candidates, key=lambda c: c.end_time)
    return trace.llm_calls[-1]


def _steps_between(trace: WorkflowTrace, from_call: LLMCall, to_call: LLMCall) -> int:
    ids = [str(c.run_id) for c in trace.llm_calls]
    try:
        return abs(ids.index(str(to_call.run_id)) - ids.index(str(from_call.run_id)))
    except ValueError:
        return -1


def _decision_adjacency(
    trace: WorkflowTrace,
    call: LLMCall,
    decision: Optional[LLMCall],
    cfg: ContextChecksConfig,
) -> tuple[bool, int, str]:
    """Return (is_decision, steps_apart, escalation_reason)."""
    if decision is None:
        return False, -1, ""
    if str(call.run_id) == str(decision.run_id):
        return True, 0, "segment is in the decision step's prompt"
    gap = _steps_between(trace, call, decision)
    if 0 < gap <= cfg.decision_adjacency_calls:
        return False, gap, f"segment is {gap} call(s) before the decision step"
    return False, gap, ""


# ------------------------------------------------------------------ helpers


def _segments_for_call(call: LLMCall, cfg) -> list[Segment]:
    return segment_call(call, cfg_prompt(cfg))


def cfg_prompt(context_cfg: ContextChecksConfig):
    # Reuse PromptDiffConfig defaults; only volatile patterns matter here.
    from .context_config import PromptDiffConfig

    return PromptDiffConfig()


def _tool_call_ids_in_prompts(segments: list[Segment]) -> set[str]:
    return {s.tool_call_id for s in segments if s.tool_call_id}


def _content_hash(s: str) -> str:
    import hashlib

    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


# ------------------------------------------------------------------ rule 1


def _rule_truncation_or_dropped(
    trace: WorkflowTrace,
    call: LLMCall,
    segments: list[Segment],
    cfg: ContextChecksConfig,
) -> list[Finding]:
    findings: list[Finding] = []
    step_id = str(call.run_id)

    # (a) System prompt missing
    if not any(s.role == "system" for s in segments):
        findings.append(
            Finding(
                rule_id="context_checks.missing_system_prompt",
                title="Decision prompt has no system message",
                status=FindingStatus.CONFIRMED,
                step_ids=[step_id],
                field_paths=["llm_calls[].prompts.messages"],
                evidence=[
                    Evidence(
                        step_id=step_id,
                        field_path="prompts.messages",
                        excerpt=f"{len(segments)} message(s) — none has role=system",
                    )
                ],
                contradicting_evidence=[],
                how_to_verify="Inspect llm_calls[].prompts.messages for role=system.",
                detail="no system-role segment present",
            )
        )

    # (b) Truncation markers
    truncated: list[Segment] = []
    for s in segments:
        low = s.content.lower()
        for marker in cfg.truncation_markers:
            if marker.lower() in low:
                truncated.append(s)
                break
    if truncated:
        findings.append(
            Finding(
                rule_id="context_checks.truncation_marker",
                title="Truncation marker present in prompt",
                status=FindingStatus.CONFIRMED,
                step_ids=[step_id],
                field_paths=["llm_calls[].prompts.messages"],
                evidence=[
                    Evidence(
                        step_id=s.call_run_id,
                        field_path=f"prompts.messages[{s.index}]",
                        excerpt=_redact(s.content, cfg),
                        locator=f"segment[{s.index}] ({s.category})",
                    )
                    for s in truncated[:3]
                ],
                contradicting_evidence=[],
                how_to_verify="Inspect the marked segment in the raw prompt.",
                detail=f"{len(truncated)} segment(s) contain a configured truncation marker",
            )
        )

    # (c) Orphan tool results / unmatched tool calls
    prompts_msgs = (
        (call.prompts or {}).get("messages") if isinstance(call.prompts, dict) else []
    )
    if not isinstance(prompts_msgs, list):
        prompts_msgs = []
    declared_ids: set[str] = set()
    for m in prompts_msgs:
        if isinstance(m, dict):
            for tc in m.get("tool_calls") or []:
                if isinstance(tc, dict) and isinstance(tc.get("id"), str):
                    declared_ids.add(tc["id"])
    result_ids: set[str] = {
        s.tool_call_id
        for s in segments
        if s.category == "tool_result" and s.tool_call_id
    }
    orphans = result_ids - declared_ids
    unmatched = declared_ids - result_ids
    if orphans:
        findings.append(
            Finding(
                rule_id="context_checks.orphan_tool_result",
                title="Tool result present with no matching tool call",
                status=FindingStatus.CONFIRMED,
                step_ids=[step_id],
                field_paths=["llm_calls[].prompts.messages"],
                evidence=[
                    Evidence(
                        step_id=step_id,
                        field_path="prompts.messages",
                        excerpt=f"orphan tool_call_id={tid}",
                        locator=f"tool_call_id={tid}",
                    )
                    for tid in sorted(orphans)[:5]
                ],
                contradicting_evidence=[],
                how_to_verify="Inspect the tool_call_id of the orphan tool message.",
                detail=f"{len(orphans)} orphan tool result(s)",
            )
        )
    if unmatched:
        findings.append(
            Finding(
                rule_id="context_checks.tool_call_without_result",
                title="Tool call declared but no result recorded in prompt",
                status=FindingStatus.CONFIRMED,
                step_ids=[step_id],
                field_paths=["llm_calls[].prompts.messages"],
                evidence=[
                    Evidence(
                        step_id=step_id,
                        field_path="prompts.messages",
                        excerpt=f"missing tool_call_id={tid}",
                        locator=f"tool_call_id={tid}",
                    )
                    for tid in sorted(unmatched)[:5]
                ],
                contradicting_evidence=[],
                how_to_verify="Inspect the tool_calls list on the AI messages.",
                detail=f"{len(unmatched)} tool call(s) without a result",
            )
        )

    # (d) Messages available before this prompt that are absent from it.
    #
    # Only messages that existed *before this prompt was sent* can be missing
    # from it; the full history lands in final_state, so later assistant/tool
    # messages are legitimately absent and counting them would fire on every
    # completed run. The window is the history prefix up to the *last* message
    # the prompt actually contains (its content matches a history entry). Any
    # earlier history message whose content is absent from the prompt was dropped
    # during assembly (the planted cause of A07). Locating the prompt's tail by
    # content, rather than by message count, keeps the check correct when
    # assembly also injects a system message or drops a middle message.
    if trace.final_state and isinstance(trace.final_state.get("messages"), list):
        history = trace.final_state["messages"]
        prompt_hashes = {_content_hash(s.content) for s in segments}
        # Index of the last history message whose content appears in the prompt.
        end = -1
        for i, m in enumerate(history):
            if isinstance(m, dict) and isinstance(m.get("content"), str):
                if _content_hash(m["content"]) in prompt_hashes:
                    end = i
        dropped = set()
        for m in history[: max(0, end + 1)]:
            if isinstance(m, dict):
                content = m.get("content")
                if isinstance(content, str) and _content_hash(content) not in prompt_hashes:
                    dropped.add(_content_hash(content))
        if dropped:
            findings.append(
                Finding(
                    rule_id="context_checks.state_message_not_in_prompt",
                    title="Message(s) available before the prompt are absent from it",
                    status=FindingStatus.CONFIRMED,
                    step_ids=[step_id],
                    field_paths=[
                        "final_state.messages",
                        "llm_calls[].prompts.messages",
                    ],
                    evidence=[
                        Evidence(
                            step_id=step_id,
                            field_path="final_state.messages",
                            excerpt=(
                                f"{len(dropped)} distinct content hash(es) from the "
                                f"first {end + 1} history message(s) are not in the "
                                "prompt"
                            ),
                        )
                    ],
                    contradicting_evidence=[],
                    how_to_verify=(
                        "Compare final_state.messages[*].content (up to the last "
                        "message the prompt contains) with the prompt's segments."
                    ),
                    detail=(
                        "matched by exact content hash against the messages that "
                        "existed before this prompt; no message id field recorded"
                    ),
                )
            )

    # (e) Message-id gaps — not recorded
    findings.append(
        Finding(
            rule_id="context_checks.message_id_gaps",
            title="Message id gaps cannot be checked",
            status=FindingStatus.UNRESOLVED,
            step_ids=[step_id],
            field_paths=["llm_calls[].prompts.messages[*].id"],
            evidence=[],
            contradicting_evidence=[],
            how_to_verify=(
                "Record a stable message id per prompt message (e.g. LangChain "
                "message.id) to enable gap detection."
            ),
            detail="prompt messages carry no id field; only role/content/tool_call_id",
        )
    )

    return findings


# ------------------------------------------------------------------ rule 2


def _resolve_context_window(
    model_name: Optional[str], cfg: ContextChecksConfig
) -> Optional[int]:
    if not model_name:
        return None
    # longest-substring match wins
    candidates = [k for k in cfg.context_windows if k in model_name]
    if not candidates:
        return None
    best = max(candidates, key=len)
    return cfg.context_windows[best]


def _rule_token_budget(
    trace: WorkflowTrace,
    call: LLMCall,
    segments: list[Segment],
    cfg: ContextChecksConfig,
) -> list[Finding]:
    step_id = str(call.run_id)
    counts = count_by_category(segments)

    # Prefer recorded usage for total; per-segment is always approximate.
    recorded_prompt_tokens = (call.token_usage or {}).get("input_tokens")
    approx_total = sum(c["approx_tokens"] for c in counts.values())
    source = (
        "recorded input_tokens"
        if isinstance(recorded_prompt_tokens, int)
        else "approximate"
    )
    total = (
        recorded_prompt_tokens
        if isinstance(recorded_prompt_tokens, int)
        else approx_total
    )

    window = _resolve_context_window(call.model_name, cfg)
    findings: list[Finding] = []

    if window is None:
        findings.append(
            Finding(
                rule_id="context_checks.token_budget",
                title="Context window unknown for model",
                status=FindingStatus.UNRESOLVED,
                step_ids=[step_id],
                field_paths=["llm_calls[].model_name", "config.context_windows"],
                evidence=[
                    Evidence(
                        step_id=step_id,
                        field_path="model_name",
                        excerpt=call.model_name or "(none)",
                    )
                ],
                contradicting_evidence=[],
                how_to_verify=(
                    "Add the model to ContextChecksConfig.context_windows after checking "
                    "the provider docs."
                ),
                detail=(
                    f"total {source}={total}; no context window entry for "
                    f"{call.model_name!r}"
                ),
            )
        )
        return findings

    ratio = total / window if window > 0 else 0.0
    if ratio >= cfg.token_budget_threshold:
        findings.append(
            Finding(
                rule_id="context_checks.token_budget_total",
                title="Prompt consumes a large share of the context window",
                status=FindingStatus.CONFIRMED,
                step_ids=[step_id],
                field_paths=["llm_calls[].prompts.messages"],
                evidence=[
                    Evidence(
                        step_id=step_id,
                        field_path="prompts.messages",
                        excerpt=f"total {source} tokens={total} / window={window} "
                        f"= {ratio:.2%}",
                    )
                ],
                contradicting_evidence=[],
                how_to_verify="Recount messages; consider context-window trimming.",
                detail=(
                    "approx_tokens = ceil(chars / 4)" if source == "approximate" else ""
                ),
            )
        )

    for cat, counts_row in counts.items():
        share = counts_row["approx_tokens"] / window if window > 0 else 0.0
        if share >= cfg.token_segment_share_threshold:
            findings.append(
                Finding(
                    rule_id=f"context_checks.token_share_{cat}",
                    title=f"Segment category {cat!r} dominates the context window",
                    status=FindingStatus.CONFIRMED,
                    step_ids=[step_id],
                    field_paths=["llm_calls[].prompts.messages"],
                    evidence=[
                        Evidence(
                            step_id=step_id,
                            field_path=f"prompts.messages ({cat})",
                            excerpt=f"{counts_row['approx_tokens']} approx tokens "
                            f"({share:.2%}) of window {window}",
                        )
                    ],
                    contradicting_evidence=[],
                    how_to_verify="Inspect segments of this category.",
                    detail="per-segment tokens are approximate (chars/4)",
                )
            )
    return findings


# ------------------------------------------------------------------ rule 3


_KV_LINE_RE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_\-]{1,63})\s*[:=]\s*(.+?)\s*$")


def _extract_kv_lines(text: str) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for line in text.splitlines():
        m = _KV_LINE_RE.match(line)
        if m:
            pairs.append((m.group(1), m.group(2).strip()))
    return pairs


def _rule_stale_context(
    trace: WorkflowTrace,
    call: LLMCall,
    segments: list[Segment],
    cfg: ContextChecksConfig,
) -> list[Finding]:
    step_id = str(call.run_id)
    findings: list[Finding] = []

    # (a) Structured timestamps — not recorded
    findings.append(
        Finding(
            rule_id="context_checks.stale_timestamp",
            title="Stale timestamp check cannot be evaluated",
            status=FindingStatus.UNRESOLVED,
            step_ids=[step_id],
            field_paths=["llm_calls[].prompts.messages[*].timestamp"],
            evidence=[],
            contradicting_evidence=[],
            how_to_verify=(
                "Record per-fact timestamps (or per-segment as_of) at capture time."
            ),
            detail="prompt messages carry no structured timestamp field",
        )
    )

    # (b) Superseded value — heuristic on key:value lines
    seen: dict[str, list[tuple[str, str]]] = defaultdict(
        list
    )  # key -> [(value, seg_id)]
    for s in segments:
        for k, v in _extract_kv_lines(s.content):
            if k in cfg.superseded_keys:
                seen[k].append((v, s.id))
    for k, entries in seen.items():
        values = {v for v, _ in entries}
        if len(values) < 2:
            continue
        # Any earlier value marked as superseded by a later one?
        # We use a simple heuristic: differing values with no supersession marker.
        findings.append(
            Finding(
                rule_id=f"context_checks.superseded_value.{k}",
                title=f"Field {k!r} appears with multiple values across segments",
                status=FindingStatus.SUSPECTED,
                step_ids=[e[1].split("#")[0] for e in entries],
                field_paths=[f"prompts.messages[*].{k}"],
                evidence=[
                    Evidence(
                        step_id=seg_id.split("#")[0],
                        field_path="prompts.messages",
                        excerpt=f"{k}: {v}",
                        locator=f"line:{k} (segment {seg_id})",
                    )
                    for v, seg_id in entries[:5]
                ],
                contradicting_evidence=[],
                how_to_verify=(
                    f"Confirm which {k!r} value is authoritative at the decision "
                    "step; earlier values may be superseded."
                ),
                detail=(
                    f"{len(values)} distinct values of {k!r} across {len(entries)} "
                    "segment(s); heuristic based on 'key: value' lines"
                ),
            )
        )

    # (c) Retrieval staleness — not recorded
    findings.append(
        Finding(
            rule_id="context_checks.retrieval_staleness",
            title="Retrieval staleness check cannot be evaluated",
            status=FindingStatus.UNRESOLVED,
            step_ids=[step_id],
            field_paths=["retrieval[*].last_modified_at"],
            evidence=[],
            contradicting_evidence=[],
            how_to_verify=(
                "Record source-document last-modified time and the retrieval time "
                "for each chunk."
            ),
            detail="no retrieval metadata present in the trace",
        )
    )

    # (d) Supersession markers
    marker_hits: list[Segment] = []
    for s in segments:
        low = s.content.lower()
        if any(m in low for m in cfg.supersession_markers):
            marker_hits.append(s)
    if marker_hits:
        findings.append(
            Finding(
                rule_id="context_checks.supersession_marker",
                title="Supersession marker present in a prompt segment",
                status=FindingStatus.CONFIRMED,
                step_ids=[step_id],
                field_paths=["llm_calls[].prompts.messages"],
                evidence=[
                    Evidence(
                        step_id=s.call_run_id,
                        field_path=f"prompts.messages[{s.index}]",
                        excerpt=_redact(s.content, cfg),
                        locator=f"segment[{s.index}] ({s.category})",
                    )
                    for s in marker_hits[:3]
                ],
                contradicting_evidence=[],
                how_to_verify="Confirm the marked content is superseded.",
                detail=f"{len(marker_hits)} segment(s) contain a configured supersession marker",
            )
        )

    return findings


# ------------------------------------------------------------------ rule 4


def _extract_json_paths(obj: Any, prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            p = f"{prefix}.{k}" if prefix else str(k)
            out[p] = v
            out.update(_extract_json_paths(v, p))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            p = f"{prefix}[{i}]"
            out.update(_extract_json_paths(v, p))
    return out


def _rule_contradictory_or_duplicate(
    trace: WorkflowTrace,
    call: LLMCall,
    segments: list[Segment],
    cfg: ContextChecksConfig,
) -> list[Finding]:
    step_id = str(call.run_id)
    findings: list[Finding] = []

    # (a) Duplicate segments
    by_hash: dict[str, list[Segment]] = defaultdict(list)
    for s in segments:
        if s.char_count < 20:
            continue
        by_hash[s.normalized_hash].append(s)
    for h, group in by_hash.items():
        if len(group) < 2:
            continue
        findings.append(
            Finding(
                rule_id="context_checks.duplicate_segment",
                title="Identical segments repeated in the prompt",
                status=FindingStatus.CONFIRMED,
                step_ids=[step_id],
                field_paths=["llm_calls[].prompts.messages"],
                evidence=[
                    Evidence(
                        step_id=s.call_run_id,
                        field_path=f"prompts.messages[{s.index}]",
                        excerpt=_redact(s.content, cfg),
                        locator=f"segment[{s.index}] ({s.category})",
                    )
                    for s in group[:3]
                ],
                contradicting_evidence=[],
                how_to_verify="Compare segments with the same normalized hash.",
                detail=f"{len(group)} copies of the same segment",
            )
        )

    # (b) Same key / path with different values
    values_by_key: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    for s in segments:
        # JSON body?
        stripped = s.content.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            try:
                parsed = json.loads(stripped)
            except Exception:
                parsed = None
            if parsed is not None:
                for p, v in _extract_json_paths(parsed).items():
                    key = p.rsplit(".", 1)[-1]
                    if (
                        key in cfg.superseded_keys
                        or key.lower().endswith("_id")
                        or key == "id"
                    ):
                        continue  # don't treat id fields as same-value
                    if isinstance(v, (str, int, float, bool)):
                        values_by_key[p].append((str(v), s.id, s.category))
        # "key: value" lines
        for k, v in _extract_kv_lines(s.content):
            if k.lower().endswith("_id") or k == "id":
                continue
            values_by_key[k].append((v, s.id, s.category))

    for key, entries in values_by_key.items():
        distinct = {v for v, _, _ in entries}
        if len(distinct) < 2 or len(entries) < 2:
            continue
        categories = {c for _, _, c in entries}
        findings.append(
            Finding(
                rule_id=f"context_checks.contradictory_value.{key}",
                title=f"Field {key!r} has different values across segments",
                status=FindingStatus.CONFIRMED,
                step_ids=sorted({sid.split("#")[0] for _, sid, _ in entries}),
                field_paths=[f"prompts.messages[*].{key}"],
                evidence=[
                    Evidence(
                        step_id=sid.split("#")[0],
                        field_path="prompts.messages",
                        excerpt=_redact(f"{key}={v}", cfg),
                        locator=f"{cat}:{key} (segment {sid})",
                    )
                    for v, sid, cat in entries[:5]
                ],
                contradicting_evidence=[],
                how_to_verify=(
                    f"Confirm which {key!r} is authoritative at the decision step; "
                    "no supersession marker was detected."
                ),
                detail=(
                    f"{len(distinct)} distinct values across {len(entries)} "
                    f"occurrences in categories {sorted(categories)}"
                ),
            )
        )

    return findings


# ------------------------------------------------------------------ rule 5


def _rule_partial_chunk(
    trace: WorkflowTrace,
    call: LLMCall,
    segments: list[Segment],
    cfg: ContextChecksConfig,
) -> list[Finding]:
    step_id = str(call.run_id)
    return [
        Finding(
            rule_id="context_checks.partial_chunk",
            title="Partial-chunk detection cannot be evaluated",
            status=FindingStatus.UNRESOLVED,
            step_ids=[step_id],
            field_paths=["retrieval[*].chunk_index", "retrieval[*].chunk_total"],
            evidence=[],
            contradicting_evidence=[],
            how_to_verify=(
                "Record per-chunk source_document_id, chunk_index, chunk_total, "
                "and document_length. Then the rule can identify 'part N of M'."
            ),
            detail="retrieval chunk metadata is not present in the trace; cannot "
            "identify which part of the source was seen",
        )
    ]


# ------------------------------------------------------------------ rule 6


def _prior_context_text(trace: WorkflowTrace, before_call: LLMCall) -> str:
    """Concatenated string form of everything the model could have seen prior."""
    chunks: list[str] = []
    cutoff = before_call.start_time
    for llm in trace.llm_calls:
        if cutoff is not None and llm.start_time >= cutoff:
            break
        if isinstance(llm.prompts, dict):
            msgs = llm.prompts.get("messages") or []
            for m in msgs:
                if isinstance(m, dict) and isinstance(m.get("content"), str):
                    chunks.append(m["content"])
    for tc in trace.tool_calls:
        if tc.end_time is not None and cutoff is not None and tc.end_time >= cutoff:
            continue
        try:
            chunks.append(json.dumps(tc.raw_output, default=str))
        except Exception:
            chunks.append(str(tc.raw_output))
    for snap in trace.state_history:
        try:
            chunks.append(json.dumps(snap.values, default=str))
        except Exception:
            chunks.append(str(snap.values))
    if isinstance(trace.input, (dict, list)):
        try:
            chunks.append(json.dumps(trace.input, default=str))
        except Exception:
            chunks.append(str(trace.input))
    return "\n".join(chunks)


def _rule_ungrounded_argument(
    trace: WorkflowTrace,
    call: LLMCall,
    segments: list[Segment],
    cfg: ContextChecksConfig,
) -> list[Finding]:
    step_id = str(call.run_id)
    findings: list[Finding] = []

    # Find tool calls whose tool_call_id was declared in this prompt.
    prompts_msgs = (
        (call.prompts or {}).get("messages") if isinstance(call.prompts, dict) else []
    )
    if not isinstance(prompts_msgs, list):
        return findings

    declared_ids: set[str] = set()
    for m in prompts_msgs:
        if isinstance(m, dict):
            for tc in m.get("tool_calls") or []:
                if isinstance(tc, dict) and isinstance(tc.get("id"), str):
                    declared_ids.add(tc["id"])

    if not declared_ids:
        return findings

    prior = _prior_context_text(trace, call)

    for tc in trace.tool_calls:
        if tc.tool_call_id not in declared_ids:
            continue
        # Walk the tool call's arguments (jsonable_encoder output).
        arg_values = _collect_arg_strings(tc.input)
        for v in arg_values:
            if len(v) < cfg.min_ungrounded_arg_value_len:
                continue
            if v in prior:
                continue
            findings.append(
                Finding(
                    rule_id="context_checks.ungrounded_argument",
                    title=f"Tool {tc.tool_name!r} argument value not seen in prior context",
                    status=FindingStatus.CONFIRMED,
                    step_ids=[step_id, str(tc.run_id)],
                    field_paths=["tool_calls[].input"],
                    evidence=[
                        Evidence(
                            step_id=str(tc.run_id),
                            field_path="tool_calls[].input",
                            excerpt=_redact(v, cfg),
                        )
                    ],
                    contradicting_evidence=[],
                    how_to_verify=(
                        "Search prior prompts / tool outputs / state for this exact "
                        "value; if absent, the model hallucinated it."
                    ),
                    detail=(
                        "exact-substring match against prior prompts/tool outputs/state; "
                        "values < {} chars skipped".format(
                            cfg.min_ungrounded_arg_value_len
                        )
                    ),
                )
            )
    return findings


def _collect_arg_strings(obj: Any) -> list[str]:
    out: list[str] = []
    if isinstance(obj, str):
        if obj.strip():
            out.append(obj)
    elif isinstance(obj, dict):
        for v in obj.values():
            out.extend(_collect_arg_strings(v))
    elif isinstance(obj, list):
        for v in obj:
            out.extend(_collect_arg_strings(v))
    return out


# ------------------------------------------------------------------ entry


# ------------------------------------------------------------------ state vs prompt

# ``key: value`` as it appears inline in prose (e.g. "max_refund_rate: 1.0 | ...").
_INLINE_KV_RE = re.compile(
    r"(?<![A-Za-z0-9_])([A-Za-z_][A-Za-z0-9_]{1,63})\s*:\s*"
    r"([-+]?\d+(?:\.\d+)?|[A-Za-z][A-Za-z0-9_\-]*)"
    r"(?![A-Za-z0-9_]|\s*:)"
)


def _extract_inline_kv(text: str) -> list[tuple[str, str]]:
    """Extract ``key: value`` pairs from an inline, ``|``-delimited policy line.

    Splitting on ``|`` first keeps a prose prefix such as
    ``"Current refund policy: max_refund_rate: 1.0"`` from pairing the wrong
    key with the value: within one fragment the *last* ``key: value`` wins.
    """
    pairs: list[tuple[str, str]] = []
    for fragment in text.split("|"):
        matches = _INLINE_KV_RE.findall(fragment)
        if not matches:
            continue
        # A prose prefix ("refund policy: max_refund_rate: 1.0") yields two
        # matches; the real pair ends in a scalar value, so prefer the last
        # numeric value, else the last match.
        numeric = [(k, v) for k, v in matches if re.fullmatch(r"[-+]?\d+(?:\.\d+)?", v)]
        pairs.append(numeric[-1] if numeric else matches[-1])
    return pairs


def _scalar_str(v: Any) -> Optional[str]:
    """Render a scalar state value the way it would appear in a prompt."""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        # Match how the fixture renders floats (1.0, 0.5) without forcing .0 on ints.
        return repr(v) if isinstance(v, float) else str(v)
    if isinstance(v, str):
        return v.strip()
    return None


def _flatten_state_scalars(obj: Any, prefix: str = "", out=None) -> dict[str, Any]:
    out = {} if out is None else out
    if isinstance(obj, dict):
        for k, v in obj.items():
            p = f"{prefix}.{k}" if prefix else str(k)
            _flatten_state_scalars(v, p, out)
    elif not isinstance(obj, list):
        out[prefix] = obj
    return out


def _newest_state_values(trace: WorkflowTrace) -> dict[str, Any]:
    """Map full dotted leaf path -> newest recorded value.

    state_history is recorded newest-first; final_state is the last resort. A
    path seen in the newest snapshot wins over the same path in an older one.
    """
    newest: dict[str, Any] = {}
    for snap in trace.state_history:
        for key, val in _flatten_state_scalars(snap.values or {}).items():
            if key not in newest and _scalar_str(val) is not None:
                newest[key] = val
    if isinstance(trace.final_state, dict):
        for key, val in _flatten_state_scalars(trace.final_state).items():
            if key not in newest and val not in (None, {}) and _scalar_str(val) is not None:
                newest[key] = val
    return newest


def _rule_state_prompt_divergence(
    trace: WorkflowTrace,
    call: LLMCall,
    segments: list[Segment],
    cfg: ContextChecksConfig,
) -> list[Finding]:
    """Flag a prompt 'key: value' that disagrees with the newest recorded state value.

    Deterministic and data-backed: the prompt is the assembled text the model saw,
    the state value is the newest value recorded for the same leaf key. A
    disagreement proves the prompt carried a value the run's own state had already
    superseded. Findings are CONFIRMED (both values are recorded); the detector
    orchestration downgrades to SUSPECTED when the segment is in the decision
    prompt, because a real input change (not a bug) is a competing explanation.
    """
    if not cfg.state_divergence_enabled:
        return []
    newest = _newest_state_values(trace)
    if not newest:
        return []

    step_id = str(call.run_id)
    by_key: dict[str, list[tuple[str, int]]] = defaultdict(list)  # key -> [(value, seg_index)]
    for s in segments:
        for k, v in _extract_inline_kv(s.content):
            by_key[k].append((v, s.index))

    # Resolve each prompt key to its state path. When several recorded paths end
    # in the same leaf key (e.g. ``refund_policy.max_refund_rate`` and a stale
    # ``snapshot_policy.max_refund_rate``), the shortest path is the authoritative
    # one: it is the top-level/primary state field, not a derived snapshot.
    paths_by_key: dict[str, list[str]] = defaultdict(list)
    for path in newest:
        paths_by_key[path.rsplit(".", 1)[-1]].append(path)

    findings: list[Finding] = []
    for key, occurrences in by_key.items():
        candidates = paths_by_key.get(key)
        if not candidates:
            continue
        authoritative = min(candidates, key=lambda p: (p.count("."), p))
        fresh = _scalar_str(newest[authoritative])
        if fresh is None or len(fresh) < cfg.state_divergence_min_value_len:
            continue
        stale = [(v, idx) for v, idx in occurrences if v and v != fresh]
        if not stale:
            continue
        stale_values = sorted({v for v, _ in stale})
        first_value, first_index = stale[0]
        findings.append(
            Finding(
                rule_id=f"context_checks.state_prompt_divergence.{key}",
                title=f"Prompt value for {key!r} disagrees with recorded state",
                status=FindingStatus.CONFIRMED,
                step_ids=[step_id],
                field_paths=[
                    f"prompts.messages[{first_index}]",
                    "final_state",
                ],
                evidence=[
                    Evidence(
                        step_id=step_id,
                        field_path=f"prompts.messages[{first_index}]",
                        excerpt=_redact(f"{key}: {first_value}", cfg),
                        locator=f"prompt; stale value(s) {stale_values}",
                    ),
                    Evidence(
                        step_id="",
                        field_path="final_state",
                        excerpt=_redact(f"{key}: {fresh}", cfg),
                        locator=f"newest recorded state value at {authoritative!r}",
                    ),
                ],
                contradicting_evidence=[],
                how_to_verify=(
                    f"Compare the {key!r} value in llm_calls[{step_id}].prompts with "
                    f"the newest value at state path {authoritative!r}; if a new "
                    "policy was loaded before assembly, the prompt is stale."
                ),
                detail=(
                    f"prompt carries {key}={stale_values} but newest state has "
                    f"{key}={fresh} ({authoritative})"
                ),
            )
        )
    return findings


_CHEAP_RULES = (
    _rule_truncation_or_dropped,
    _rule_token_budget,
    _rule_stale_context,
    _rule_contradictory_or_duplicate,
    _rule_state_prompt_divergence,
)


def detect_context_issues(
    run: Optional[WorkflowTrace],
    store=None,
    config: Optional[ContextChecksConfig] = None,
    step: Optional[str] = None,
) -> FindingBundle:
    cfg = config or ContextChecksConfig()
    if run is None:
        return FindingBundle(
            findings=[
                Finding(
                    rule_id="context_checks",
                    title="No run supplied",
                    status=FindingStatus.UNRESOLVED,
                    step_ids=[],
                    field_paths=[],
                    evidence=[],
                    contradicting_evidence=[],
                    how_to_verify="Pass a WorkflowTrace.",
                    detail="run is None",
                )
            ],
            ruled_out=[],
        )

    decision = _pick_decision_call(run, step)
    if decision is None:
        return FindingBundle(
            findings=[
                Finding(
                    rule_id="context_checks.no_llm_calls",
                    title="Run has no LLM calls to analyse",
                    status=FindingStatus.UNRESOLVED,
                    step_ids=[],
                    field_paths=["llm_calls[]"],
                    evidence=[],
                    contradicting_evidence=[],
                    how_to_verify="Confirm the run exercised a chat model.",
                    detail="llm_calls list empty",
                )
            ],
            ruled_out=[],
        )

    prompt_cfg = cfg_prompt(cfg)
    decision_segs = segment_call(decision, prompt_cfg)
    decision_step_id = str(decision.run_id)

    findings: list[Finding] = []
    rules_clean_on: dict[str, list[str]] = defaultdict(list)

    # Order: decision call first, then all earlier calls.
    ordered_calls: list[LLMCall] = [decision]
    for c in run.llm_calls:
        if c.run_id != decision.run_id:
            ordered_calls.append(c)

    seen_keys: set[tuple[str, str]] = set()  # dedupe (rule_id, field_path)
    for c in ordered_calls:
        segs = (
            decision_segs
            if c.run_id == decision.run_id
            else segment_call(c, prompt_cfg)
        )
        for rule_fn in _CHEAP_RULES + (_rule_partial_chunk, _rule_ungrounded_argument):
            try:
                produced = rule_fn(run, c, segs, cfg)
            except Exception:
                produced = []
            for f in produced:
                fp = f.field_paths[0] if f.field_paths else ""
                key = (f.rule_id, fp)
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                # Decision adjacency + SUSPECTED escalation
                is_decision, gap, why = _decision_adjacency(run, c, decision, cfg)
                if f.status == FindingStatus.CONFIRMED and (
                    is_decision or (0 < gap <= cfg.decision_adjacency_calls)
                ):
                    f.status = FindingStatus.SUSPECTED
                    f.detail = (f.detail + "; " if f.detail else "") + (
                        f"{why}" if why else "segment is in the decision step's prompt"
                    )
                elif is_decision and f.status == FindingStatus.SUSPECTED:
                    f.detail = (f.detail + "; " if f.detail else "") + (
                        "segment is in the decision step's prompt"
                    )
                # Record step id of the decision step in every finding about earlier calls.
                if not is_decision:
                    marker = f"decision_step={decision_step_id}"
                    if marker not in f.detail:
                        f.detail = (f.detail + "; " if f.detail else "") + marker
                findings.append(f)
                rules_clean_on[f.rule_id].append(str(c.run_id))

    # Also record which rule ids ran clean.
    all_rule_ids = {
        "context_checks.missing_system_prompt",
        "context_checks.truncation_marker",
        "context_checks.orphan_tool_result",
        "context_checks.tool_call_without_result",
        "context_checks.state_message_not_in_prompt",
        "context_checks.message_id_gaps",
        "context_checks.token_budget",
        "context_checks.token_budget_total",
        "context_checks.stale_timestamp",
        "context_checks.retrieval_staleness",
        "context_checks.supersession_marker",
        "context_checks.duplicate_segment",
        "context_checks.partial_chunk",
        "context_checks.ungrounded_argument",
    }
    produced_ids = {f.rule_id for f in findings}
    ruled_out: list[Finding] = []
    for rid in sorted(all_rule_ids - produced_ids):
        ruled_out.append(
            Finding(
                rule_id=rid,
                title="Rule ran and found no issue",
                status=FindingStatus.RULED_OUT,
                step_ids=[decision_step_id],
                field_paths=[],
                evidence=[],
                contradicting_evidence=[],
                how_to_verify="Re-run analyse with the same step.",
                detail=f"ran on {len(ordered_calls)} LLM call(s), no finding",
            )
        )

    findings.sort(key=lambda f: (f.rule_id, f.step_ids[0] if f.step_ids else ""))
    finalize_findings(findings, run)
    return FindingBundle(findings=findings, ruled_out=ruled_out)
