"""Tool-output drift detector."""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from typing import Any, Optional

from ..events import ToolCall, WorkflowTrace
from .findings import Evidence, Finding, FindingBundle, FindingStatus
from .refs import (
    EvidenceResolutionError,
    finalize_findings,
    index_path,
    resolve_evidence,
)
from .tool_drift_config import ToolDriftConfig
from .tool_profiles import (
    ToolProfile,
    _leaf_ignored,
    _flatten,
    _output_format_class,
    _output_shape,
    _redact,
    _string_format,
    _type_of,
)

# ------------------------------------------------------------------ helpers


def _sid(tc: ToolCall) -> str:
    return str(tc.run_id)


def _find_tool_profile(
    tc: ToolCall, profiles: dict[str, ToolProfile]
) -> Optional[ToolProfile]:
    return profiles.get(tc.tool_name)


def _is_mostly_success(run: Optional[WorkflowTrace]) -> bool:
    if run is None:
        return False
    return bool(run.completed and not run.had_error and not run.failed)


def _truncate(s: str, cfg: ToolDriftConfig) -> str:
    return s[: cfg.max_string_length_in_finding]


def _short(v: Any, cfg: ToolDriftConfig) -> str:
    try:
        return _truncate(str(v), cfg)
    except Exception:
        return "<?>"


def _value_consumed_downstream(
    value: Any,
    tc: ToolCall,
    trace: WorkflowTrace,
    cfg: ToolDriftConfig,
) -> list[str]:
    """Return step ids where `value` (string form) appears after this tool call."""
    if value is None:
        return []
    needle = _short(value, cfg)
    if len(needle) < cfg.min_downstream_needle_len:
        return []

    end = tc.end_time or tc.start_time
    found: list[str] = []

    for llm in trace.llm_calls:
        if end is not None and llm.start_time <= end:
            continue
        if _contains_str(llm.prompts, needle):
            found.append(str(llm.run_id))
            break

    for other in trace.tool_calls:
        if other.run_id == tc.run_id:
            continue
        if end is not None and other.start_time <= end:
            continue
        if _contains_str(other.input, needle):
            found.append(str(other.run_id))

    for snap in trace.state_history:
        if _contains_str(snap.values, needle):
            cp = snap.checkpoint_id or f"step:{snap.step}"
            found.append(f"state:{cp}")
            break

    return found


def _contains_str(obj: Any, needle: str) -> bool:
    if isinstance(obj, str):
        return needle in obj
    if isinstance(obj, dict):
        return any(_contains_str(v, needle) for v in obj.values())
    if isinstance(obj, list):
        return any(_contains_str(v, needle) for v in obj)
    return False


def _upgrade_status(
    status: FindingStatus,
    value: Any,
    tc: ToolCall,
    trace: WorkflowTrace,
    cfg: ToolDriftConfig,
) -> tuple[FindingStatus, str]:
    if status != FindingStatus.CONFIRMED:
        return status, ""
    consumed = _value_consumed_downstream(value, tc, trace, cfg)
    if not consumed:
        return status, ""
    return (
        FindingStatus.SUSPECTED,
        f"value consumed downstream at steps: {', '.join(consumed[:3])}"
        + (f" (+{len(consumed)-3} more)" if len(consumed) > 3 else ""),
    )


# ------------------------------------------------------------------ rules


def _rule_shape_change(
    tc: ToolCall,
    profile: ToolProfile,
    trace: WorkflowTrace,
    cfg: ToolDriftConfig,
) -> Optional[Finding]:
    shape = _output_shape(tc.parsed_output, tc.output_type)
    fmt = _output_format_class(tc.parsed_output, tc.output_type)
    sig = f"{shape}/{fmt}"
    if sig in profile.signature_counts:
        return None
    known = sorted(profile.signature_counts.keys())
    detail = f"output signature={sig}; baseline signatures={known}"
    if len(known) > 1:
        detail += " (baseline is multi-shape)"
    return Finding(
        rule_id="tool_drift.shape_change",
        title=f"Tool {tc.tool_name!r} top-level shape/format changed",
        status=FindingStatus.CONFIRMED,
        step_ids=[_sid(tc)],
        field_paths=[f"tool_calls[].parsed_output[shape={sig}]"],
        evidence=[
            Evidence(
                step_id=_sid(tc),
                field_path="tool_calls[].parsed_output",
                excerpt=detail,
            )
        ],
        contradicting_evidence=(
            [
                Evidence(
                    step_id="baseline",
                    field_path="tool_calls[].parsed_output",
                    excerpt=f"baseline is multi-shape: {known}",
                )
            ]
            if len(known) > 1
            else []
        ),
        how_to_verify=(
            "Open the failing tool call's raw_output and compare its top-level "
            "type / parseability against a baseline call."
        ),
        detail=detail,
    )


def _rule_missing_field(
    tc: ToolCall,
    profile: ToolProfile,
    trace: WorkflowTrace,
    cfg: ToolDriftConfig,
) -> list[Finding]:
    if tc.parsed_output is None:
        return []
    flat = _flatten(tc.parsed_output)
    present_paths = set(flat.keys())
    findings: list[Finding] = []
    for path, stats in profile.fields.items():
        if path.endswith(".__len__"):
            continue
        if _leaf_ignored(path, tc.tool_name, cfg):
            continue
        if stats.presence_rate < cfg.missing_field_presence:
            continue
        if path in present_paths:
            continue
        findings.append(
            Finding(
                rule_id="tool_drift.missing_field",
                title=f"Tool {tc.tool_name!r} dropped required field {path!r}",
                status=FindingStatus.CONFIRMED,
                step_ids=[_sid(tc)],
                field_paths=[f"tool_calls[].parsed_output.{path}"],
                evidence=[
                    Evidence(
                        step_id=_sid(tc),
                        field_path=f"tool_calls[].parsed_output.{path}",
                        excerpt=f"absent in this call; present in "
                        f"{stats.presence_rate*100:.1f}% of baseline calls",
                    )
                ],
                contradicting_evidence=[],
                how_to_verify=f"Inspect raw_output for key path {path!r}.",
                detail=(
                    f"presence in baseline {stats.presence_rate:.2f} "
                    f"≥ {cfg.missing_field_presence} and path missing here"
                ),
            )
        )
    return findings


def _rule_new_field(
    tc: ToolCall,
    profile: ToolProfile,
    trace: WorkflowTrace,
    cfg: ToolDriftConfig,
) -> list[Finding]:
    if tc.parsed_output is None:
        return []
    flat = _flatten(tc.parsed_output)
    findings: list[Finding] = []
    for path in flat.keys():
        if path.endswith(".__len__"):
            continue
        if _leaf_ignored(path, tc.tool_name, cfg):
            continue
        stats = profile.fields.get(path)
        if stats is not None and stats.presence_rate >= cfg.new_field_presence:
            continue
        findings.append(
            Finding(
                rule_id="tool_drift.new_field",
                title=f"Tool {tc.tool_name!r} added new field {path!r}",
                status=FindingStatus.CONFIRMED,
                step_ids=[_sid(tc)],
                field_paths=[f"tool_calls[].parsed_output.{path}"],
                evidence=[
                    Evidence(
                        step_id=_sid(tc),
                        field_path=f"tool_calls[].parsed_output.{path}",
                        excerpt=_short(flat[path][0] if flat[path] else None, cfg),
                    )
                ],
                contradicting_evidence=[],
                how_to_verify=f"Inspect raw_output for the new path {path!r}.",
                detail="low severity: additive change (never seen in baseline)",
            )
        )
    return findings


def _rule_type_change(
    tc: ToolCall,
    profile: ToolProfile,
    trace: WorkflowTrace,
    cfg: ToolDriftConfig,
) -> list[Finding]:
    if tc.parsed_output is None:
        return []
    flat = _flatten(tc.parsed_output)
    findings: list[Finding] = []
    for path, values in flat.items():
        if path.endswith(".__len__"):
            continue
        if _leaf_ignored(path, tc.tool_name, cfg):
            continue
        stats = profile.fields.get(path)
        if stats is None:
            continue
        for v in values:
            t = _type_of(v)
            base_rate = stats.type_distribution.get(t, 0.0)
            if base_rate >= cfg.type_change_threshold:
                continue
            findings.append(
                Finding(
                    rule_id="tool_drift.type_change",
                    title=f"Tool {tc.tool_name!r} field {path!r} type changed",
                    status=FindingStatus.CONFIRMED,
                    step_ids=[_sid(tc)],
                    field_paths=[f"tool_calls[].parsed_output.{path}"],
                    evidence=[
                        Evidence(
                            step_id=_sid(tc),
                            field_path=f"tool_calls[].parsed_output.{path}",
                            # Raw value — enables exact downstream matching.
                            # The type pair is preserved in `detail`.
                            excerpt=v,
                        )
                    ],
                    contradicting_evidence=[],
                    how_to_verify=f"Compare type of {path!r} in this call and a baseline.",
                    detail=(
                        f"baseline dominant={stats.dominant_type} "
                        f"({stats.dominant_type_rate:.2f}); "
                        f"failing type={t} (rate {base_rate:.2f} in baseline)"
                    ),
                )
            )
            break  # one finding per path
    return findings


def _rule_null_change(
    tc: ToolCall,
    profile: ToolProfile,
    trace: WorkflowTrace,
    cfg: ToolDriftConfig,
) -> list[Finding]:
    if tc.parsed_output is None:
        return []
    flat = _flatten(tc.parsed_output)
    findings: list[Finding] = []
    for path, values in flat.items():
        if path.endswith(".__len__"):
            continue
        if _leaf_ignored(path, tc.tool_name, cfg):
            continue
        stats = profile.fields.get(path)
        if stats is None:
            continue
        if stats.null_rate >= cfg.null_change_threshold:
            continue
        if not any(v is None for v in values):
            continue
        findings.append(
            Finding(
                rule_id="tool_drift.null_change",
                title=f"Tool {tc.tool_name!r} field {path!r} became null",
                status=FindingStatus.CONFIRMED,
                step_ids=[_sid(tc)],
                field_paths=[f"tool_calls[].parsed_output.{path}"],
                evidence=[
                    Evidence(
                        step_id=_sid(tc),
                        field_path=f"tool_calls[].parsed_output.{path}",
                        excerpt="null in this call",
                    )
                ],
                contradicting_evidence=[],
                how_to_verify=f"Inspect raw_output for {path!r}.",
                detail=(
                    f"baseline null rate {stats.null_rate:.2f} < "
                    f"{cfg.null_change_threshold} but null here"
                ),
            )
        )
    return findings


def _rule_enum_violation(
    tc: ToolCall,
    profile: ToolProfile,
    trace: WorkflowTrace,
    cfg: ToolDriftConfig,
) -> list[Finding]:
    if tc.parsed_output is None:
        return []
    flat = _flatten(tc.parsed_output)
    findings: list[Finding] = []
    for path, values in flat.items():
        if path.endswith(".__len__"):
            continue
        if _leaf_ignored(path, tc.tool_name, cfg):
            continue
        stats = profile.fields.get(path)
        if stats is None or not stats.enum_values:
            continue
        for v in values:
            if v is None:
                continue
            sv = _redact(str(v), cfg)
            if sv in stats.enum_values:
                continue
            findings.append(
                Finding(
                    rule_id="tool_drift.enum_violation",
                    title=f"Tool {tc.tool_name!r} field {path!r} outside known enum",
                    status=FindingStatus.CONFIRMED,
                    step_ids=[_sid(tc)],
                    field_paths=[f"tool_calls[].parsed_output.{path}"],
                    evidence=[
                        Evidence(
                            step_id=_sid(tc),
                            field_path=f"tool_calls[].parsed_output.{path}",
                            excerpt=sv,
                        )
                    ],
                    contradicting_evidence=[],
                    how_to_verify=(
                        f"Compare value of {path!r} against baseline enum "
                        f"{stats.enum_values}."
                    ),
                    detail=(
                        f"baseline enum={stats.enum_values}; observed {sv!r} not in set"
                    ),
                )
            )
            break
    return findings


def _rule_possible_rename(
    tc: ToolCall,
    profile: ToolProfile,
    trace: WorkflowTrace,
    cfg: ToolDriftConfig,
) -> list[Finding]:
    if tc.parsed_output is None:
        return []
    flat = _flatten(tc.parsed_output)
    present = set(flat.keys())

    dropped: list[str] = []
    for path, stats in profile.fields.items():
        if path.endswith(".__len__"):
            continue
        if _leaf_ignored(path, tc.tool_name, cfg):
            continue
        if stats.presence_rate >= cfg.missing_field_presence and path not in present:
            dropped.append(path)
    if not dropped:
        return []

    added = [
        p
        for p in present
        if p not in profile.fields
        and not p.endswith(".__len__")
        and not _leaf_ignored(p, tc.tool_name, cfg)
    ]
    if not added:
        return []

    findings: list[Finding] = []
    for old in dropped:
        old_stats = profile.fields[old]
        for new in added:
            vals = flat[new]
            if not vals:
                continue
            sample = vals[0]
            if not _value_plausible_for(sample, old_stats):
                continue
            findings.append(
                Finding(
                    rule_id="tool_drift.possible_rename",
                    title=(
                        f"Tool {tc.tool_name!r}: {old!r} disappeared and {new!r} "
                        f"appeared with compatible values"
                    ),
                    status=FindingStatus.SUSPECTED,
                    step_ids=[_sid(tc)],
                    field_paths=[
                        f"tool_calls[].parsed_output.{old}",
                        f"tool_calls[].parsed_output.{new}",
                    ],
                    evidence=[
                        Evidence(
                            step_id=_sid(tc),
                            field_path=f"tool_calls[].parsed_output.{new}",
                            excerpt=_short(sample, cfg),
                        )
                    ],
                    contradicting_evidence=[],
                    how_to_verify=(
                        f"Compare the semantics of {old!r} and {new!r} in this call."
                    ),
                    detail=(
                        f"old type={old_stats.dominant_type}, "
                        f"new type={_type_of(sample)}"
                    ),
                )
            )
            break
    return findings


def _value_plausible_for(sample: Any, stats: Any) -> bool:
    t = _type_of(sample)
    base_rate = stats.type_distribution.get(t, 0.0)
    if base_rate < 0.05:
        return False
    if stats.enum_values and isinstance(sample, str):
        if _redact(sample, ToolDriftConfig()) not in stats.enum_values:
            return False
    if isinstance(sample, (int, float)) and not isinstance(sample, bool):
        if stats.numeric_min is not None and stats.numeric_max is not None:
            if not (stats.numeric_min <= sample <= stats.numeric_max):
                return False
    return True


def _rule_range_or_unit_shift(
    tc: ToolCall,
    profile: ToolProfile,
    trace: WorkflowTrace,
    cfg: ToolDriftConfig,
) -> list[Finding]:
    if tc.parsed_output is None:
        return []
    if profile.total_calls < cfg.min_calls_statistical:
        return []  # caller emits UNRESOLVED separately
    flat = _flatten(tc.parsed_output)
    findings: list[Finding] = []
    for path, values in flat.items():
        if path.endswith(".__len__"):
            continue
        if _leaf_ignored(path, tc.tool_name, cfg):
            continue
        stats = profile.fields.get(path)
        if stats is None or stats.numeric_median is None:
            continue
        if (
            stats.numeric_iqr is None
            or stats.numeric_samples < cfg.min_calls_statistical
        ):
            continue
        for v in values:
            if not isinstance(v, (int, float)) or isinstance(v, bool):
                continue
            # Unit shift?
            if stats.numeric_median and stats.numeric_median != 0:
                ratio = v / stats.numeric_median
                factor = _match_unit_shift(
                    ratio, cfg.unit_shift_factors, cfg.unit_shift_tolerance
                )
                if factor is not None:
                    findings.append(
                        _range_finding(
                            tc,
                            path,
                            v,
                            stats,
                            cfg,
                            note=f"consistent with ×{factor:g} unit change",
                        )
                    )
                    break
            # IQR outlier?
            q1 = stats.numeric_q1
            q3 = stats.numeric_q3
            iqr = stats.numeric_iqr
            if q1 is not None and q3 is not None and iqr is not None and iqr > 0:
                lo = q1 - cfg.range_iqr_multiplier * iqr
                hi = q3 + cfg.range_iqr_multiplier * iqr
                if v < lo or v > hi:
                    findings.append(
                        _range_finding(
                            tc,
                            path,
                            v,
                            stats,
                            cfg,
                            note=f"outside [{lo:.3g}, {hi:.3g}]",
                        )
                    )
                    break
    return findings


def _match_unit_shift(
    ratio: float, factors: list[float], tol: float
) -> Optional[float]:
    if ratio == 0:
        return None
    for f in factors:
        if abs(ratio - f) / f <= tol:
            return f
        inv = 1.0 / f
        if abs(ratio - inv) / inv <= tol:
            return f
    return None


def _range_finding(
    tc: ToolCall,
    path: str,
    v: Any,
    stats: Any,
    cfg: ToolDriftConfig,
    *,
    note: str,
) -> Finding:
    return Finding(
        rule_id="tool_drift.range_or_unit_shift",
        title=f"Tool {tc.tool_name!r} field {path!r} is out of range",
        status=FindingStatus.CONFIRMED,
        step_ids=[_sid(tc)],
        field_paths=[f"tool_calls[].parsed_output.{path}"],
        evidence=[
            Evidence(
                step_id=_sid(tc),
                field_path=f"tool_calls[].parsed_output.{path}",
                # Raw value — enables exact downstream matching.
                excerpt=v,
            )
        ],
        contradicting_evidence=[],
        how_to_verify=(
            f"Compare {path!r} against baseline median "
            f"{stats.numeric_median} and IQR {stats.numeric_iqr}."
        ),
        detail=note,
    )


def _rule_format_change(
    tc: ToolCall,
    profile: ToolProfile,
    trace: WorkflowTrace,
    cfg: ToolDriftConfig,
) -> list[Finding]:
    if tc.parsed_output is None:
        return []
    flat = _flatten(tc.parsed_output)
    findings: list[Finding] = []
    for path, values in flat.items():
        if path.endswith(".__len__"):
            continue
        if _leaf_ignored(path, tc.tool_name, cfg):
            continue
        stats = profile.fields.get(path)
        if stats is None or not stats.string_format:
            continue
        for v in values:
            if not isinstance(v, str) or not v.strip():
                continue
            fmt = _string_format(v)
            if fmt == stats.string_format:
                continue
            findings.append(
                Finding(
                    rule_id="tool_drift.format_change",
                    title=f"Tool {tc.tool_name!r} field {path!r} string format changed",
                    status=FindingStatus.CONFIRMED,
                    step_ids=[_sid(tc)],
                    field_paths=[f"tool_calls[].parsed_output.{path}"],
                    evidence=[
                        Evidence(
                            step_id=_sid(tc),
                            field_path=f"tool_calls[].parsed_output.{path}",
                            excerpt=_short(v, cfg),
                        )
                    ],
                    contradicting_evidence=[],
                    how_to_verify=(
                        f"Compare the format of {path!r}: baseline "
                        f"{stats.string_format!r}, observed {fmt!r}."
                    ),
                    detail=(
                        f"baseline format {stats.string_format!r} "
                        f"({stats.string_format_rate:.2f}); observed {fmt!r}"
                    ),
                )
            )
            break
    return findings


def _looks_truncated_json(s: str) -> bool:
    s = s.strip()
    if not s:
        return False
    if s.count("{") != s.count("}"):
        return True
    if s.count("[") != s.count("]"):
        return True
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


def _rule_emptiness_or_truncation(
    tc: ToolCall,
    profile: ToolProfile,
    trace: WorkflowTrace,
    cfg: ToolDriftConfig,
) -> list[Finding]:
    findings: list[Finding] = []
    raw = tc.parsed_output
    if raw is None:
        # missing raw output → UNRESOLVED for this tool
        return [
            Finding(
                rule_id="tool_drift.emptiness_or_truncation",
                title=f"Tool {tc.tool_name!r} has no recorded raw output",
                status=FindingStatus.UNRESOLVED,
                step_ids=[_sid(tc)],
                field_paths=["tool_calls[].parsed_output"],
                evidence=[],
                contradicting_evidence=[],
                how_to_verify="Ensure on_tool_end runs and raw_output is serialized.",
                detail="raw_output is None",
            )
        ]

    # (a) empty where baseline is non-empty
    # (a1) top-level emptiness (unchanged)
    if isinstance(raw, (str, list, dict)):
        is_empty = (raw == "" or raw == [] or raw == {})
        if is_empty:
            empty_rates = [
                s.empty_rate for p, s in profile.fields.items()
                if not p.endswith(".__len__")
            ]
            if empty_rates and all(r < 0.05 for r in empty_rates):
                findings.append(Finding(
                    rule_id="tool_drift.emptiness_or_truncation",
                    title=f"Tool {tc.tool_name!r} output is empty",
                    status=FindingStatus.CONFIRMED,
                    step_ids=[_sid(tc)],
                    field_paths=["tool_calls[].parsed_output"],
                    evidence=[
                        Evidence(
                            step_id=_sid(tc),
                            field_path="tool_calls[].parsed_output",
                            excerpt=repr(raw),
                        )
                    ],
                    contradicting_evidence=[],
                    how_to_verify=(
                        "Inspect raw_output; confirm it is empty while baseline "
                        "was non-empty."
                    ),
                    detail="empty container/string; baseline empty-rate < 0.05",
                ))

    # (a2) per-path emptiness — an empty array/string/object at a field
    # whose baseline empty-rate is low.
    if isinstance(raw, (dict, list)):
        flat_failing = _flatten(raw)
        for path, values in flat_failing.items():
            if path.endswith(".__len__"):
                continue
            if _leaf_ignored(path, tc.tool_name, cfg):
                continue
            stats = profile.fields.get(path)
            if stats is None:
                continue
            if stats.empty_rate >= 0.05:
                continue
            for v in values:
                if v == "" or v == [] or v == {}:
                    findings.append(Finding(
                        rule_id="tool_drift.emptiness_or_truncation",
                        title=(
                            f"Tool {tc.tool_name!r} field {path!r} is empty "
                            f"where baseline was non-empty"
                        ),
                        status=FindingStatus.CONFIRMED,
                        step_ids=[_sid(tc)],
                        field_paths=[f"tool_calls[].parsed_output.{path}"],
                        evidence=[
                            Evidence(
                                step_id=_sid(tc),
                                field_path=f"tool_calls[].parsed_output.{path}",
                                excerpt=repr(v),
                            )
                        ],
                        contradicting_evidence=[],
                        how_to_verify=(
                            f"Inspect {path!r} in raw_output; baseline empty-rate "
                            f"was {stats.empty_rate:.2f}."
                        ),
                        detail=(
                            f"empty; baseline empty-rate "
                            f"{stats.empty_rate:.2f} < 0.05"
                        ),
                    ))
                    break
                
    # (b) output length outlier
    try:
        full_len = len(raw) if not isinstance(raw, str) else len(raw)
    except Exception:
        full_len = 0
    if (
        profile.output_length_samples >= cfg.min_calls_statistical
        and profile.output_length_q3 is not None
        and profile.output_length_q1 is not None
    ):
        q1 = profile.output_length_q1
        q3 = profile.output_length_q3
        if full_len > q3 * cfg.length_outlier_ratio and q3 > 0:
            findings.append(
                _emptiness_finding(
                    tc,
                    cfg,
                    f"output length {full_len} > {cfg.length_outlier_ratio}×q3 ({q3:.1f})",
                )
            )
        elif q1 > 0 and full_len * cfg.length_outlier_ratio < q1:
            findings.append(
                _emptiness_finding(
                    tc,
                    cfg,
                    f"output length {full_len} < q1/{cfg.length_outlier_ratio} ({q1:.1f})",
                )
            )

    # (c) truncation / parse attempt
    if isinstance(raw, str) and raw.strip().startswith(("{", "[")):
        if _looks_truncated_json(raw):
            findings.append(
                _emptiness_finding(
                    tc,
                    cfg,
                    "raw_output looks like truncated JSON",
                )
            )
        else:
            try:
                json.loads(raw)
            except json.JSONDecodeError:
                findings.append(
                    _emptiness_finding(
                        tc,
                        cfg,
                        "raw_output starts like JSON but does not parse",
                    )
                )

    return findings


def _emptiness_finding(tc: ToolCall, cfg: ToolDriftConfig, note: str) -> Finding:
    return Finding(
        rule_id="tool_drift.emptiness_or_truncation",
        title=f"Tool {tc.tool_name!r} output truncated or malformed",
        status=FindingStatus.CONFIRMED,
        step_ids=[_sid(tc)],
        field_paths=["tool_calls[].parsed_output"],
        evidence=[
            Evidence(
                step_id=_sid(tc),
                field_path="tool_calls[].parsed_output",
                excerpt=_short(tc.parsed_output, cfg),
            )
        ],
        contradicting_evidence=[],
        how_to_verify="Inspect raw_output content; confirm truncation or parse failure.",
        detail=note,
    )


def _rule_error_in_success(
    tc: ToolCall,
    profile: ToolProfile,
    trace: WorkflowTrace,
    cfg: ToolDriftConfig,
) -> list[Finding]:
    if tc.parsed_output is None:
        return []
    if profile.baseline_has_error_keys:
        return []
    if not _contains_error(tc.parsed_output, cfg):
        return []
    return [
        Finding(
            rule_id="tool_drift.error_in_success",
            title=f"Tool {tc.tool_name!r} succeeded but output contains error-like content",
            status=FindingStatus.CONFIRMED,
            step_ids=[_sid(tc)],
            field_paths=["tool_calls[].parsed_output"],
            evidence=[
                Evidence(
                    step_id=_sid(tc),
                    field_path="tool_calls[].parsed_output",
                    excerpt=_short(tc.parsed_output, cfg),
                )
            ],
            contradicting_evidence=[],
            how_to_verify=(
                "Search raw_output for error keys/words; confirm the baseline lacks them."
            ),
            detail="error-like content present; tool.status was success",
        )
    ]


def _contains_error(obj: Any, cfg: ToolDriftConfig) -> bool:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(k, str) and k.lower() in cfg.error_keys:
                return True
            if _contains_error(v, cfg):
                return True
    elif isinstance(obj, list):
        return any(_contains_error(v, cfg) for v in obj)
    elif isinstance(obj, str):
        low = obj.lower()
        return any(w in low for w in cfg.error_text_words)
    return False


def _rule_parse_loss(
    tc: ToolCall,
    profile: ToolProfile,
    trace: WorkflowTrace,
    cfg: ToolDriftConfig,
) -> list[Finding]:
    """Best-effort parse_loss check.

    The capture layer stores `raw_output` as a parse of `output.content`, so
    they usually agree by construction. This rule fires only when the string
    `output.content` parses as JSON and structurally differs from `raw_output`.
    """
    if not isinstance(tc.output, dict):
        return []
    content = tc.output.get("content")
    if not isinstance(content, str):
        return []
    try:
        parsed_content = json.loads(content)
    except (json.JSONDecodeError, TypeError):
        return []

    if parsed_content == tc.parsed_output:
        return []

    # Detect a real structural difference
    differences = _structural_diff(parsed_content, tc.parsed_output, "")
    if not differences:
        return []

    return [
        Finding(
            rule_id="tool_drift.parse_loss",
            title=f"Tool {tc.tool_name!r} parsed output lost or coerced fields",
            status=FindingStatus.CONFIRMED,
            step_ids=[_sid(tc)],
            field_paths=["tool_calls[].parsed_output"],
            evidence=[
                Evidence(
                    step_id=_sid(tc),
                    field_path="tool_calls[].parsed_output",
                    excerpt=_short(differences[:5], cfg),
                )
            ],
            contradicting_evidence=[],
            how_to_verify=(
                "Diff json.loads(tool.output.content) against tool.raw_output."
            ),
            detail="parsed output differs from json.loads(output.content)",
        )
    ]


def _structural_diff(a: Any, b: Any, prefix: str) -> list[str]:
    if type(a) is not type(b):
        return [prefix or "<root>"]
    if isinstance(a, dict):
        out: list[str] = []
        for k in a.keys():
            p = f"{prefix}.{k}" if prefix else k
            if k not in b:
                out.append(p)
            else:
                out.extend(_structural_diff(a[k], b[k], p))
        return out
    if isinstance(a, list):
        out = []
        for i, (x, y) in enumerate(zip(a, b)):
            out.extend(_structural_diff(x, y, f"{prefix}[{i}]"))
        return out
    return []


# ------------------------------------------------------------------ change-point


def _change_point_note(
    profile: ToolProfile,
    baselines: list[WorkflowTrace],
    cfg: ToolDriftConfig,
) -> Optional[str]:
    if len(baselines) < cfg.min_runs_for_change_point:
        return None
    ordered = sorted(baselines, key=lambda r: r.start_time)
    n = len(ordered)
    if n < cfg.min_runs_for_change_point:
        return None
    # Find earliest run where the current profile's newest signature appears.
    current_sigs = set(profile.signature_counts.keys())
    if not current_sigs:
        return None
    first_seen = None
    for i, run in enumerate(ordered):
        for tc in run.tool_calls:
            if tc.tool_name != profile.tool_name:
                continue
            sig = (
                f"{_output_shape(tc.parsed_output, tc.output_type)}/"
                f"{_output_format_class(tc.parsed_output, tc.output_type)}"
            )
            if sig in current_sigs:
                first_seen = i
                break
        if first_seen is not None:
            break
    if first_seen is None:
        return None
    before = first_seen
    after = n - first_seen
    warn = " (small sample)" if min(before, after) < cfg.small_sample_threshold else ""
    return (
        f"correlation: newest signature first appeared at run {first_seen+1}/{n} "
        f"in baseline history; {before} runs before, {after} runs after{warn}"
    )


# ------------------------------------------------------------------ entry point


def detect_tool_output_drift(
    failing_run: WorkflowTrace,
    profiles: dict[str, ToolProfile],
    store: Any = None,
    config: Optional[ToolDriftConfig] = None,
    baseline_runs: Optional[list[WorkflowTrace]] = None,
) -> FindingBundle:
    """Run all drift rules for every tool call in `failing_run`."""
    cfg = config or ToolDriftConfig()

    findings: list[Finding] = []
    tools_seen: dict[str, int] = defaultdict(int)
    tools_with_findings: set[str] = set()

    # Group calls per tool so we can emit one UNRESOLVED per under-sized tool.
    per_tool_calls: dict[str, list[ToolCall]] = defaultdict(list)
    for tc in failing_run.tool_calls:
        per_tool_calls[tc.tool_name].append(tc)
        tools_seen[tc.tool_name] += 1

    # Accumulators (rule, tool, path) → details; aggregated findings.
    # We build findings directly per call here (simpler; low volume in tests).
    for tool_name, calls in per_tool_calls.items():
        profile = profiles.get(tool_name)
        if profile is None:
            findings.append(
                Finding(
                    rule_id="tool_drift.no_profile",
                    title=f"No learned profile for tool {tool_name!r}",
                    status=FindingStatus.UNRESOLVED,
                    step_ids=[_sid(tc) for tc in calls],
                    field_paths=[],
                    evidence=[],
                    contradicting_evidence=[],
                    how_to_verify=(
                        "Run `profiles learn` on successful baselines that exercise "
                        "this tool."
                    ),
                    detail=(
                        f"{len(calls)} call(s) in failing run; no baseline profile "
                        "available for this tool name"
                    ),
                )
            )
            tools_with_findings.add(tool_name)
            continue

        if profile.total_calls < cfg.min_calls_structural:
            findings.append(
                Finding(
                    rule_id="tool_drift.insufficient_baseline",
                    title=f"Insufficient baseline for tool {tool_name!r}",
                    status=FindingStatus.UNRESOLVED,
                    step_ids=[_sid(tc) for tc in calls],
                    field_paths=[],
                    evidence=[],
                    contradicting_evidence=[],
                    how_to_verify=(
                        f"Collect at least {cfg.min_calls_structural} successful "
                        "baseline calls of this tool."
                    ),
                    detail=(
                        f"baseline calls={profile.total_calls} "
                        f"< min_calls_structural={cfg.min_calls_structural}"
                    ),
                )
            )
            tools_with_findings.add(tool_name)
            continue

        # Statistical rules require more baseline data
        statistical_rules_applicable = profile.total_calls >= cfg.min_calls_statistical

        for tc in calls:
            for rule_fn in (
                _rule_shape_change,
                _rule_missing_field,
                _rule_new_field,
                _rule_type_change,
                _rule_null_change,
                _rule_enum_violation,
                _rule_possible_rename,
                _rule_format_change,
                _rule_emptiness_or_truncation,
                _rule_error_in_success,
                _rule_parse_loss,
            ):
                r = rule_fn(tc, profile, failing_run, cfg)
                if r is None:
                    continue
                items = r if isinstance(r, list) else [r]
                findings.extend(items)
                if items:
                    tools_with_findings.add(tool_name)

            # Range/unit — requires statistical minimum
            if statistical_rules_applicable:
                for f in _rule_range_or_unit_shift(tc, profile, failing_run, cfg):
                    findings.append(f)
                    tools_with_findings.add(tool_name)
            else:
                findings.append(
                    Finding(
                        rule_id="tool_drift.range_or_unit_shift",
                        title=f"Range/unit check skipped for tool {tool_name!r}",
                        status=FindingStatus.UNRESOLVED,
                        step_ids=[_sid(tc)],
                        field_paths=[],
                        evidence=[],
                        contradicting_evidence=[],
                        how_to_verify=(
                            f"Collect at least {cfg.min_calls_statistical} baseline "
                            "calls of this tool."
                        ),
                        detail=(
                            f"baseline calls={profile.total_calls} < "
                            f"min_calls_statistical={cfg.min_calls_statistical}"
                        ),
                    )
                )
                tools_with_findings.add(tool_name)

        # Change-point correlation (attached to the first shape-change finding)
        if baseline_runs:
            note = _change_point_note(profile, baseline_runs, cfg)
            if note:
                for f in findings:
                    if (
                        f.rule_id == "tool_drift.shape_change"
                        and any(tc.tool_name == tool_name for tc in calls)
                        and not f.detail.endswith("; " + note)
                    ):
                        f.detail += f"; {note}"
                        break

    # Upgrade CONFIRMED → SUSPECTED where value is consumed downstream
    for f in findings:
        if f.status != FindingStatus.CONFIRMED:
            continue
        # Use the first step id to look up the originating call
        try:
            call = next(
                (
                    tc
                    for tc in failing_run.tool_calls
                    if str(tc.run_id) == f.step_ids[0]
                ),
                None,
            )
        except IndexError:
            call = None
        if call is None:
            continue
        # Try to extract a plausible "value" from the evidence excerpt
        excerpt = f.evidence[0].excerpt if f.evidence else None
        if excerpt is None:
            continue
        new_status, reason = _upgrade_status(f.status, excerpt, call, failing_run, cfg)
        if (
            new_status == FindingStatus.SUSPECTED
            and f.status == FindingStatus.CONFIRMED
        ):
            f.status = FindingStatus.SUSPECTED
            if reason:
                f.detail = f"{f.detail}; escalated: {reason}".strip("; ")

    # RULED_OUT per tool (all rules ran, no deviations)
    ruled_out: list[Finding] = []
    for tool_name, n_calls in sorted(tools_seen.items()):
        if tool_name in tools_with_findings:
            continue
        ruled_out.append(
            Finding(
                rule_id="tool_drift.ruled_out",
                title=f"No drift detected for tool {tool_name!r}",
                status=FindingStatus.RULED_OUT,
                step_ids=[],
                field_paths=[],
                evidence=[],
                contradicting_evidence=[],
                how_to_verify="Re-run `analyze --detectors tool_drift`.",
                detail=f"all rules ran on {n_calls} call(s) and found no deviation",
            )
        )

    findings.sort(key=lambda f: (f.rule_id, f.step_ids[0] if f.step_ids else ""))
    _rebind_baseline_evidence(findings, failing_run, baseline_runs or [])
    _collapse_absent_field_evidence(findings, failing_run, baseline_runs or [])
    finalize_findings(findings, failing_run, baseline_runs or [])
    return FindingBundle(findings=findings, ruled_out=ruled_out)


def _collapse_absent_field_evidence(
    findings: list[Finding],
    failing_run: WorkflowTrace,
    baseline_runs: list[WorkflowTrace],
) -> None:
    """Evidence for an *absent* field must cite the container, not a path.

    Rules such as ``missing_field`` and ``possible_rename`` describe a value
    that is not present; pointing evidence at the missing sub-path would be an
    unresolvable reference. Collapse it to the recorded container and keep the
    intended path in ``locator``.
    """
    runs = [failing_run, *baseline_runs]
    for finding in findings:
        for ev in [*finding.evidence, *finding.contradicting_evidence]:
            if not ev.field_path.startswith("tool_calls[]"):
                continue
            target = next(
                (
                    r
                    for r in runs
                    if str(r.run_id)
                    == str(ev.baseline_run_id or ev.run_id or failing_run.run_id)
                ),
                failing_run,
            )
            probe = ev.model_copy(deep=True)
            try:
                probe.field_path = index_path(target, probe.step_id, probe.field_path)
                resolve_evidence(probe, failing_run, baseline_runs)
            except EvidenceResolutionError:
                ev.locator = f"absent field path: {ev.field_path}"
                ev.field_path = "tool_calls[].parsed_output"


def _rebind_baseline_evidence(
    findings: list[Finding],
    failing_run: WorkflowTrace,
    baseline_runs: list[WorkflowTrace],
) -> None:
    """Point profile-level contradiction evidence at a real baseline call.

    Shape-change findings may note that the baseline profile was multi-shape.
    That fact comes from learned profiles, not a single call, so the evidence
    is rebound to a representative baseline tool call of the same tool and the
    locator records the aggregate nature.
    """
    by_step = {str(tc.run_id): tc for tc in failing_run.tool_calls}
    for finding in findings:
        failing_tc = by_step.get(finding.step_ids[0]) if finding.step_ids else None
        if failing_tc is None:
            continue
        for ev in finding.contradicting_evidence:
            if ev.step_id != "baseline":
                continue
            for base in baseline_runs:
                base_tc = next(
                    (
                        tc
                        for tc in base.tool_calls
                        if tc.tool_name == failing_tc.tool_name
                    ),
                    None,
                )
                if base_tc is None:
                    continue
                ev.baseline_run_id = str(base.run_id)
                ev.step_id = str(base_tc.run_id)
                ev.locator = "baseline profile (learned across baseline calls)"
                break
