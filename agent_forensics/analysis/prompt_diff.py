"""Part A — assembled-prompt diff (failing run vs healthy baseline)."""

from __future__ import annotations

import difflib
from typing import Optional

from ..events import LLMCall, NodeExecution, WorkflowTrace
from .context_config import PromptDiffConfig
from .findings import Evidence, Finding, FindingBundle, FindingStatus
from .refs import finalize_findings
from .segments import Segment, count_by_category, segment_call

# ------------------------------------------------------------------ alignment


def _node_name(trace: WorkflowTrace, parent_run_id: Optional[object]) -> Optional[str]:
    if parent_run_id is None:
        return None
    for n in trace.nodes:
        if n.run_id == parent_run_id:
            return n.name
    return None


def _calls_by_node(trace: WorkflowTrace) -> list[tuple[Optional[str], LLMCall]]:
    out: list[tuple[Optional[str], LLMCall]] = []
    for c in trace.llm_calls:
        out.append((_node_name(trace, c.parent_run_id), c))
    return out


def _align_calls(
    failing: WorkflowTrace,
    baseline: WorkflowTrace,
    node_filter: Optional[str],
) -> tuple[list[tuple[LLMCall, LLMCall]], list[LLMCall], list[LLMCall]]:
    f_calls = _calls_by_node(failing)
    b_calls = _calls_by_node(baseline)
    if node_filter is not None:
        f_calls = [(n, c) for (n, c) in f_calls if n == node_filter]
        b_calls = [(n, c) for (n, c) in b_calls if n == node_filter]

    pairs: list[tuple[LLMCall, LLMCall]] = []
    f_unpaired: list[LLMCall] = []
    b_unpaired: list[LLMCall] = []

    # Bucket by node name, preserving order.
    f_by_node: dict[Optional[str], list[LLMCall]] = {}
    b_by_node: dict[Optional[str], list[LLMCall]] = {}
    for name, c in f_calls:
        f_by_node.setdefault(name, []).append(c)
    for name, c in b_calls:
        b_by_node.setdefault(name, []).append(c)

    for name in set(f_by_node) | set(b_by_node):
        f_list = f_by_node.get(name, [])
        b_list = b_by_node.get(name, [])
        for i in range(min(len(f_list), len(b_list))):
            pairs.append((f_list[i], b_list[i]))
        for c in f_list[len(b_list) :]:
            f_unpaired.append(c)
        for c in b_list[len(f_list) :]:
            b_unpaired.append(c)

    pairs.sort(key=lambda p: str(p[0].run_id))
    return pairs, f_unpaired, b_unpaired


# ------------------------------------------------------------------ diff


def _segment_diff(
    f_segs: list[Segment],
    b_segs: list[Segment],
) -> dict:
    """Use difflib on (category, hash) sequences."""
    f_seq = [(s.category, s.normalized_hash) for s in f_segs]
    b_seq = [(s.category, s.normalized_hash) for s in b_segs]
    matcher = difflib.SequenceMatcher(a=b_seq, b=f_seq, autojunk=False)
    added_idx: list[int] = []
    removed_idx: list[int] = []
    changed_idx: list[tuple[int, int]] = []  # (f_idx, b_idx)
    reordered: bool = False

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "insert":
            added_idx.extend(range(j1, j2))
        elif tag == "delete":
            removed_idx.extend(range(i1, i2))
        elif tag == "replace":
            for k in range(min(i2 - i1, j2 - j1)):
                changed_idx.append((j1 + k, i1 + k))

    # Reorder detection: same set of matched hashes but out of order
    matched_pairs = [
        (i, j) for i, j, size in matcher.get_matching_blocks() for _ in range(size)
    ]
    if len(matched_pairs) >= 2:
        # Baseline indices should be increasing alongside failing indices if not reordered.
        for (bi_a, fi_a), (bi_b, fi_b) in zip(matched_pairs, matched_pairs[1:]):
            if (bi_b - bi_a) * (fi_b - fi_a) < 0:
                reordered = True
                break

    return {
        "added_idx": added_idx,
        "removed_idx": removed_idx,
        "changed_idx": changed_idx,
        "reordered": reordered,
    }


def _format_diff(f_text: str, b_text: str, cfg: PromptDiffConfig) -> str:
    diff = list(
        difflib.unified_diff(
            b_text.splitlines(),
            f_text.splitlines(),
            fromfile="baseline",
            tofile="failing",
            lineterm="",
        )
    )
    if len(diff) > cfg.max_diff_lines:
        diff = diff[: cfg.max_diff_lines] + ["... (diff truncated)"]
    return "\n".join(diff)[: cfg.max_evidence_chars]


def _counts_finding(
    f_call: LLMCall,
    b_call: LLMCall,
    f_segs: list[Segment],
    b_segs: list[Segment],
    cfg: PromptDiffConfig,
    diff: dict,
) -> Optional[Finding]:
    """Quantitative context for a *detected* prompt difference.

    Returns None when the paired prompts are structurally identical: a
    CONFIRMED finding means recorded data demonstrates a difference, so this
    must never fire on a zero-delta comparison.
    """
    if not (
        diff["added_idx"]
        or diff["removed_idx"]
        or diff["changed_idx"]
        or diff["reordered"]
    ):
        return None

    f_counts = count_by_category(f_segs)
    b_counts = count_by_category(b_segs)
    categories = sorted(set(f_counts) | set(b_counts))
    rows: list[str] = []
    for cat in categories:
        f = f_counts.get(cat, {"chars": 0, "approx_tokens": 0, "count": 0})
        b = b_counts.get(cat, {"chars": 0, "approx_tokens": 0, "count": 0})
        rows.append(
            f"{cat:16s} failing: chars={f['chars']:6d} tokens≈{f['approx_tokens']:5d} "
            f"n={f['count']:2d} | baseline: chars={b['chars']:6d} "
            f"tokens≈{b['approx_tokens']:5d} n={b['count']:2d} | "
            f"Δchars={f['chars']-b['chars']:+d} Δtokens≈{f['approx_tokens']-b['approx_tokens']:+d}"
        )
    return Finding(
        rule_id="prompt_diff.segment_counts",
        title="Assembled-prompt segment counts (failing vs baseline)",
        status=FindingStatus.CONFIRMED,
        step_ids=[str(f_call.run_id), str(b_call.run_id)],
        field_paths=["llm_calls[].prompts.messages"],
        evidence=[
            Evidence(
                step_id=str(f_call.run_id),
                field_path="llm_calls[].prompts.messages",
                excerpt="\n".join(rows)[: cfg.max_evidence_chars],
            )
        ],
        contradicting_evidence=[],
        how_to_verify=(
            "Compare segment-by-segment character counts between the two "
            "captured prompts."
        ),
        detail="approximate tokens = ceil(chars / 4); no tokenizer",
    )


def _diff_findings(
    f_call: LLMCall,
    b_call: LLMCall,
    f_segs: list[Segment],
    b_segs: list[Segment],
    cfg: PromptDiffConfig,
    diff: Optional[dict] = None,
) -> list[Finding]:
    d = diff if diff is not None else _segment_diff(f_segs, b_segs)
    findings: list[Finding] = []

    if d["added_idx"]:
        for idx in d["added_idx"]:
            seg = f_segs[idx]
            findings.append(
                Finding(
                    rule_id="prompt_diff.segment_added",
                    title=f"Segment added in failing prompt ({seg.category})",
                    status=FindingStatus.CONFIRMED,
                    step_ids=[str(f_call.run_id)],
                    field_paths=[f"llm_calls[].prompts.messages[{idx}]"],
                    evidence=[
                        Evidence(
                            step_id=str(f_call.run_id),
                            field_path=f"prompts.messages[{seg.index}]",
                            excerpt=seg.content[: cfg.max_evidence_chars],
                            locator=f"segment[{idx}] ({seg.category})",
                        )
                    ],
                    contradicting_evidence=[],
                    how_to_verify="Compare the two prompts' segment lists at this index.",
                    detail=f"category={seg.category} provenance={seg.provenance} "
                    f"chars={seg.char_count}",
                )
            )

    if d["removed_idx"]:
        for idx in d["removed_idx"]:
            seg = b_segs[idx]
            findings.append(
                Finding(
                    rule_id="prompt_diff.segment_removed",
                    title=f"Segment removed from failing prompt ({seg.category})",
                    status=FindingStatus.CONFIRMED,
                    step_ids=[str(b_call.run_id)],
                    field_paths=[f"llm_calls[].prompts.messages[{idx}] (baseline)"],
                    evidence=[
                        Evidence(
                            step_id=str(b_call.run_id),
                            field_path=f"prompts.messages[{seg.index}]",
                            excerpt=seg.content[: cfg.max_evidence_chars],
                            locator=f"baseline segment[{idx}] ({seg.category})",
                        )
                    ],
                    contradicting_evidence=[],
                    how_to_verify="Confirm this segment is absent from the failing prompt.",
                    detail=f"baseline category={seg.category} chars={seg.char_count}",
                )
            )

    if d["changed_idx"]:
        for f_idx, b_idx in d["changed_idx"]:
            f_seg = f_segs[f_idx]
            b_seg = b_segs[b_idx]
            findings.append(
                Finding(
                    rule_id="prompt_diff.segment_changed",
                    title=f"Segment changed in failing prompt ({f_seg.category})",
                    status=FindingStatus.CONFIRMED,
                    step_ids=[str(f_call.run_id), str(b_call.run_id)],
                    field_paths=[f"llm_calls[].prompts.messages[{f_idx}]"],
                    evidence=[
                        Evidence(
                            step_id=str(f_call.run_id),
                            field_path=f"prompts.messages[{f_seg.index}]",
                            excerpt=_format_diff(f_seg.content, b_seg.content, cfg),
                            locator=f"segment[{f_idx}]",
                        ),
                        Evidence(
                            step_id=str(b_call.run_id),
                            field_path=f"prompts.messages[{b_seg.index}]",
                            excerpt=b_seg.content[: cfg.max_evidence_chars],
                            locator=f"baseline segment[{b_idx}]",
                        ),
                    ],
                    contradicting_evidence=[],
                    how_to_verify="Inspect the unified diff between the two segments.",
                    detail=f"category={f_seg.category}",
                )
            )

    if d["reordered"]:
        findings.append(
            Finding(
                rule_id="prompt_diff.segments_reordered",
                title="Assembled-prompt segments are reordered",
                status=FindingStatus.CONFIRMED,
                step_ids=[str(f_call.run_id), str(b_call.run_id)],
                field_paths=["llm_calls[].prompts.messages"],
                evidence=[],
                contradicting_evidence=[],
                how_to_verify="Compare the relative order of the matching segments.",
                detail="at least one pair of matched segments appears in opposite order",
            )
        )

    return findings


# ------------------------------------------------------------------ entry


def diff_assembled_prompts(
    failing_run: Optional[WorkflowTrace],
    baseline_run: Optional[WorkflowTrace] = None,
    store=None,
    config: Optional[PromptDiffConfig] = None,
    node: Optional[str] = None,
) -> FindingBundle:
    cfg = config or PromptDiffConfig()
    if failing_run is None or baseline_run is None:
        return FindingBundle(
            findings=[
                Finding(
                    rule_id="prompt_diff",
                    title="Failing and baseline runs required",
                    status=FindingStatus.UNRESOLVED,
                    step_ids=[],
                    field_paths=[],
                    evidence=[],
                    contradicting_evidence=[],
                    how_to_verify="Pass both a failing and a baseline WorkflowTrace.",
                    detail="one or both runs missing",
                )
            ],
            ruled_out=[],
        )

    pairs, f_unpaired, b_unpaired = _align_calls(failing_run, baseline_run, node)

    findings: list[Finding] = []

    if not pairs:
        findings.append(
            Finding(
                rule_id="prompt_diff.no_paired_calls",
                title="No aligned LLM calls between the two runs",
                status=FindingStatus.UNRESOLVED,
                step_ids=[],
                field_paths=["llm_calls[].parent_run_id"],
                evidence=[],
                contradicting_evidence=[],
                how_to_verify=(
                    "Verify the failing and baseline runs use the same graph nodes; "
                    "check llm_calls[].parent_run_id points at a node present in both."
                ),
                detail=f"node filter={node!r}; pairs=0, "
                f"failing_unpaired={len(f_unpaired)}, "
                f"baseline_unpaired={len(b_unpaired)}",
            )
        )
        return FindingBundle(findings=findings, ruled_out=[])

    if f_unpaired or b_unpaired:
        findings.append(
            Finding(
                rule_id="prompt_diff.call_count_mismatch",
                title="LLM-call count differs between runs",
                status=FindingStatus.CONFIRMED,
                step_ids=(
                    [str(c.run_id) for c in f_unpaired]
                    + [str(c.run_id) for c in b_unpaired]
                ),
                field_paths=["llm_calls[]"],
                evidence=[],
                contradicting_evidence=[],
                how_to_verify=(
                    "Count llm_calls per node name in each run; identify the extra or "
                    "missing calls."
                ),
                detail=f"failing has {len(f_unpaired)} unpaired call(s); "
                f"baseline has {len(b_unpaired)}",
            )
        )

    for f_call, b_call in pairs:
        f_segs = segment_call(f_call, cfg)
        b_segs = segment_call(b_call, cfg)
        diff = _segment_diff(f_segs, b_segs)
        counts = _counts_finding(f_call, b_call, f_segs, b_segs, cfg, diff)
        if counts is not None:
            findings.append(counts)
        findings.extend(_diff_findings(f_call, b_call, f_segs, b_segs, cfg, diff))

    # Mark low-provenance caveat as a single advisory finding.
    low_provenance = [
        s
        for f_call, _ in pairs
        for s in segment_call(f_call, cfg)
        if s.provenance == "low"
    ]
    if low_provenance:
        findings.append(
            Finding(
                rule_id="prompt_diff.low_provenance",
                title="Segment provenance is low (role-only)",
                status=FindingStatus.UNRESOLVED,
                step_ids=sorted({s.call_run_id for s in low_provenance}),
                field_paths=["llm_calls[].prompts.messages"],
                evidence=[],
                contradicting_evidence=[],
                how_to_verify=(
                    "Persist per-segment provenance at capture time (state key, "
                    "tool_call_id, document id, node name) to upgrade this to high."
                ),
                detail=f"{len(low_provenance)} segment(s) classified by role only",
            )
        )

    ruled_out: list[Finding] = []
    if not any(
        f.status in (FindingStatus.CONFIRMED, FindingStatus.SUSPECTED)
        and f.rule_id.startswith("prompt_diff.")
        and f.rule_id not in ("prompt_diff.segment_counts",)
        for f in findings
    ):
        ruled_out.append(
            Finding(
                rule_id="prompt_diff.ruled_out",
                title="Segments compared and found identical",
                status=FindingStatus.RULED_OUT,
                step_ids=[str(c.run_id) for c, _ in pairs],
                field_paths=[],
                evidence=[],
                contradicting_evidence=[],
                how_to_verify="Re-run with a different baseline if suspicious.",
                detail=f"{len(pairs)} paired call(s) compared, no structural diff",
            )
        )

    findings.sort(key=lambda f: (f.rule_id, f.step_ids[0] if f.step_ids else ""))
    _mark_baseline_evidence(findings, failing_run, baseline_run)
    finalize_findings(findings, failing_run, [baseline_run])
    return FindingBundle(findings=findings, ruled_out=ruled_out)


def _mark_baseline_evidence(
    findings: list[Finding],
    failing_run: WorkflowTrace,
    baseline_run: WorkflowTrace,
) -> None:
    failing_ids = {str(c.run_id) for c in failing_run.llm_calls}
    baseline_ids = {str(c.run_id) for c in baseline_run.llm_calls}
    for finding in findings:
        for ev in [*finding.evidence, *finding.contradicting_evidence]:
            if ev.step_id in failing_ids:
                ev.run_id = str(failing_run.run_id)
            elif ev.step_id in baseline_ids:
                ev.baseline_run_id = str(baseline_run.run_id)
