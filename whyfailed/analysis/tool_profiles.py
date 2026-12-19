"""Learn per-tool output profiles from baseline runs."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from typing import Any, Iterable, Optional

from pydantic import BaseModel, Field

from ..events import ToolCall, WorkflowTrace
from .tool_drift_config import ToolDriftConfig
from ..storage.ids import compute_graph_id as _graph_id

_UUID_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.I
)
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}")
_URL_RE = re.compile(r"^https?://")
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_NUMERIC_STRING_RE = re.compile(r"^-?\d+(\.\d+)?$")


def _type_of(v: Any) -> str:
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "boolean"
    if isinstance(v, int):
        return "integer"
    if isinstance(v, float):
        return "number"
    if isinstance(v, str):
        return "string"
    if isinstance(v, list):
        return "array"
    if isinstance(v, dict):
        return "object"
    return "other"


def _string_format(s: str) -> str:
    st = s.strip()
    if _UUID_RE.match(st):
        return "uuid"
    if _ISO_DATE_RE.match(st):
        return "iso_date"
    if _URL_RE.match(st):
        return "url"
    if _EMAIL_RE.match(st):
        return "email"
    if _NUMERIC_STRING_RE.match(st):
        return "numeric_string"
    return "other"


def _redact(s: str, cfg: ToolDriftConfig) -> str:
    try:
        if re.search(cfg.redact_pattern, s):
            return "[REDACTED]"
    except re.error:
        pass
    return s


def _output_shape(raw: Any, output_type: Optional[str]) -> str:
    if output_type == "none" or raw is None:
        return "empty"
    if isinstance(raw, bool):
        return "boolean"
    if isinstance(raw, (int, float)):
        return "number"
    if isinstance(raw, dict):
        return "object"
    if isinstance(raw, list):
        return "array"
    if isinstance(raw, str):
        return "empty" if not raw.strip() else "string"
    return "other"


def _output_format_class(raw: Any, output_type: Optional[str]) -> str:
    if output_type == "none" or raw is None:
        return "empty"
    if output_type == "json" or isinstance(raw, (dict, list)):
        return "json"
    if isinstance(raw, str):
        st = raw.strip()
        if not st:
            return "empty"
        if st.startswith("{") or st.startswith("["):
            return "json_attempt"
        if st.startswith("<"):
            return "xml"
        if "\n" in st and "," in st:
            return "csv"
        return "text"
    if isinstance(raw, (int, float, bool)):
        return "scalar"
    return "other"


def _walk_values(obj: Any, prefix: str, out: dict[str, list[Any]]) -> None:
    """Record values per JSON path. Arrays flatten to `[*]`."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            p = f"{prefix}.{k}" if prefix else str(k)
            out.setdefault(p, []).append(v)
            if isinstance(v, list):
                out.setdefault(p + ".__len__", []).append(len(v))
            _walk_values(v, p, out)
    elif isinstance(obj, list):
        p = f"{prefix}[*]" if prefix else "[*]"
        for v in obj:
            out.setdefault(p, []).append(v)
            if isinstance(v, list):
                out.setdefault(p + ".__len__", []).append(len(v))
            _walk_values(v, p, out)


def _flatten(raw: Any) -> dict[str, list[Any]]:
    out: dict[str, list[Any]] = {}
    _walk_values(raw, "", out)
    return out


def _quantile(values: list[float], q: float) -> Optional[float]:
    if not values:
        return None
    s = sorted(values)
    n = len(s)
    if n == 1:
        return s[0]
    pos = (n - 1) * q
    lo = int(pos)
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    return s[lo] + (s[hi] - s[lo]) * frac


def _is_success(trace: WorkflowTrace) -> bool:
    return bool(trace.completed and not trace.had_error and not trace.failed)


# ------------------------------------------------------------------ models


class FieldStats(BaseModel):
    path: str
    presence_rate: float = 0.0
    null_rate: float = 0.0
    dominant_type: str = "other"
    dominant_type_rate: float = 0.0
    type_distribution: dict[str, float] = Field(default_factory=dict)
    enum_values: Optional[list[str]] = None
    numeric_median: Optional[float] = None
    numeric_q1: Optional[float] = None
    numeric_q3: Optional[float] = None
    numeric_iqr: Optional[float] = None
    numeric_min: Optional[float] = None
    numeric_max: Optional[float] = None
    numeric_samples: int = 0
    string_format: Optional[str] = None
    string_format_rate: Optional[float] = None
    array_len_median: Optional[float] = None
    array_len_max: Optional[float] = None
    empty_rate: float = 0.0
    sample_count: int = 0


class ToolProfile(BaseModel):
    tool_name: str
    graph_id: Optional[str] = None
    total_calls: int = 0
    signature_counts: dict[str, int] = Field(default_factory=dict)
    output_length_median: Optional[float] = None
    output_length_q1: Optional[float] = None
    output_length_q3: Optional[float] = None
    output_length_max: Optional[float] = None
    output_length_samples: int = 0
    baseline_has_error_keys: bool = False
    fields: dict[str, FieldStats] = Field(default_factory=dict)


# ------------------------------------------------------------------ learning


def _leaf_ignored(path: str, tool_name: str, cfg: ToolDriftConfig) -> bool:
    leaf = path.rsplit(".", 1)[-1].replace("[*]", "").replace(".__len__", "")
    extra = cfg.per_tool_ignore.get(tool_name, [])
    return leaf in cfg.ignore_paths or leaf in extra


def _build_field_stats(
    path: str,
    per_call_values: list[list[Any]],
    total_calls: int,
    cfg: ToolDriftConfig,
) -> FieldStats:
    calls_with = sum(1 for v in per_call_values if v)
    flat: list[Any] = [item for lst in per_call_values for item in lst]
    n_values = len(flat)
    stats = FieldStats(
        path=path,
        presence_rate=(calls_with / total_calls) if total_calls else 0.0,
        sample_count=n_values,
    )
    if not flat:
        return stats

    type_counts: Counter[str] = Counter(_type_of(v) for v in flat)
    total_typed = sum(type_counts.values())
    stats.type_distribution = {t: c / total_typed for t, c in type_counts.items()}
    dom, dom_n = type_counts.most_common(1)[0]
    stats.dominant_type = dom
    stats.dominant_type_rate = dom_n / total_typed

    stats.null_rate = type_counts.get("null", 0) / total_typed

    stats.empty_rate = sum(1 for v in flat if v in ("", [], {})) / total_typed

    # Enum candidate (scalars only, redacted)
    if (
        n_values >= cfg.enum_min_samples
        and dom != "null"
        and len(type_counts) <= 2  # mostly one type
        and all(
            _type_of(v) in ("string", "integer", "number", "boolean", "null")
            for v in flat
        )
    ):
        distinct = set()
        for v in flat:
            if v is None:
                continue
            distinct.add(_redact(str(v), cfg))
            if len(distinct) > cfg.enum_max_cardinality:
                break
        # High uniqueness (close to 1.0) means IDs, not enums — reject.
        non_null_count = sum(1 for v in flat if v is not None)
        unique_ratio = len(distinct) / max(non_null_count, 1)
        if 0 < len(distinct) <= cfg.enum_max_cardinality and unique_ratio <= 0.5:
            stats.enum_values = sorted(distinct)[: cfg.max_stored_enum_values]
            
    # Numeric stats
    nums = [
        float(v)
        for v in flat
        if isinstance(v, (int, float)) and not isinstance(v, bool)
    ]
    if nums:
        stats.numeric_samples = len(nums)
        stats.numeric_median = _quantile(nums, 0.5)
        stats.numeric_q1 = _quantile(nums, 0.25)
        stats.numeric_q3 = _quantile(nums, 0.75)
        if stats.numeric_q1 is not None and stats.numeric_q3 is not None:
            stats.numeric_iqr = stats.numeric_q3 - stats.numeric_q1
        stats.numeric_min = min(nums)
        stats.numeric_max = max(nums)

    # String format
    strs = [v for v in flat if isinstance(v, str) and v.strip()]
    if len(strs) >= cfg.format_min_samples:
        fmt_counts: Counter[str] = Counter(_string_format(v) for v in strs)
        top, top_n = fmt_counts.most_common(1)[0]
        rate = top_n / len(strs)
        if rate >= cfg.format_min_rate and top != "other":
            stats.string_format = top
            stats.string_format_rate = rate

    # Array length
    if path.endswith(".__len__"):
        # This is a length marker; store summary directly.
        lens = [int(v) for v in flat]
        if lens:
            stats.array_len_median = _quantile(lens, 0.5)
            stats.array_len_max = max(lens)

    return stats


def learn_tool_profiles(
    source: Any,
    graph: Optional[str] = None,
    config: Optional[ToolDriftConfig] = None,
) -> dict[str, ToolProfile]:
    """Learn profiles from baseline runs.

    `source` may be:
      - a list of WorkflowTrace
      - an object exposing .list_runs() -> Iterable[WorkflowTrace]

    Only runs with status success are used. If `graph` (a graph_id hash) is
    provided, runs whose graph_id differs are skipped.
    """
    cfg = config or ToolDriftConfig()

    if isinstance(source, (list, tuple)):
        runs: list[WorkflowTrace] = list(source)
    else:
        loader = getattr(source, "list_runs", None)
        if loader is None:
            return {}
        try:
            runs = list(loader())
        except Exception:
            return {}

    successes = [r for r in runs if _is_success(r)]
    if graph is not None:
        successes = [
            r for r in successes if (_graph_id(r.graph_topology) or "") == graph
        ]

    # tool_name → list[ToolCall] (capped)
    per_tool: dict[str, list[tuple[WorkflowTrace, ToolCall]]] = defaultdict(list)
    for run in successes:
        for tc in run.tool_calls:
            if tc.status not in ("success", "empty", "unknown"):
                continue
            if len(per_tool[tc.tool_name]) >= cfg.baseline_max_calls_per_tool:
                continue
            per_tool[tc.tool_name].append((run, tc))

    profiles: dict[str, ToolProfile] = {}
    for tool_name, entries in per_tool.items():
        total = len(entries)
        profile = ToolProfile(tool_name=tool_name, total_calls=total)

        gid = _graph_id(entries[0][0].graph_topology) if entries else None
        profile.graph_id = gid

        sig_counter: Counter[str] = Counter()
        length_vals: list[float] = []
        any_error_key = False

        # path → list of per-call value lists
        per_path: dict[str, list[list[Any]]] = defaultdict(list)

        for _run, tc in entries:
            raw = tc.raw_output
            ot = tc.output_type
            shape = _output_shape(raw, ot)
            fmt = _output_format_class(raw, ot)
            sig_counter[f"{shape}/{fmt}"] += 1

            length_vals.append(
                len(raw if not isinstance(raw, str) else raw) if raw is not None else 0
            )

            # error keys presence
            if _contains_error_key(raw, cfg):
                any_error_key = True

            flat = _flatten(raw) if raw is not None else {}
            for path, vals in flat.items():
                if _leaf_ignored(path, tool_name, cfg):
                    continue
                per_path[path].append(vals)

        profile.signature_counts = dict(sig_counter)
        if length_vals:
            profile.output_length_samples = len(length_vals)
            profile.output_length_median = _quantile(length_vals, 0.5)
            profile.output_length_q1 = _quantile(length_vals, 0.25)
            profile.output_length_q3 = _quantile(length_vals, 0.75)
            profile.output_length_max = max(length_vals)
        profile.baseline_has_error_keys = any_error_key

        # Fields
        all_paths = set(per_path.keys())
        for path in all_paths:
            # Fill missing calls with empty lists so presence_rate is per-call.
            filled: list[list[Any]] = per_path[path] + [
                [] for _ in range(total - len(per_path[path]))
            ]
            profile.fields[path] = _build_field_stats(path, filled, total, cfg)

        profiles[tool_name] = profile

    return profiles


def _contains_error_key(obj: Any, cfg: ToolDriftConfig) -> bool:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(k, str) and k.lower() in cfg.error_keys:
                return True
            if _contains_error_key(v, cfg):
                return True
    elif isinstance(obj, list):
        for v in obj:
            if _contains_error_key(v, cfg):
                return True
    elif isinstance(obj, str):
        low = obj.lower()
        return any(w in low for w in cfg.error_text_words)
    return False


# ------------------------------------------------------------------ IO


def save_profiles(profiles: dict[str, ToolProfile], path: str) -> None:
    payload = {name: p.model_dump(mode="json") for name, p in sorted(profiles.items())}
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)


def load_profiles(path: str) -> dict[str, ToolProfile]:
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    return {name: ToolProfile.model_validate(body) for name, body in data.items()}
