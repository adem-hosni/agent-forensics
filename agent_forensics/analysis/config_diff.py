"""Config fingerprint diff detector."""

from __future__ import annotations

import difflib
import hashlib
import json
import re
from typing import Any, Optional, Sequence

from pydantic import BaseModel, Field

from ..events import LLMCall, WorkflowTrace
from .config_diff_config import ConfigDiffConfig
from .extract import get_primary_message
from .findings import Evidence, Finding, FindingBundle, FindingStatus
from .refs import (
    EvidenceResolutionError,
    finalize_findings,
    index_path,
    resolve_evidence,
)

_SECRET_RE = re.compile(
    r"api[-_]?key|token|secret|password|authorization|bearer|credential|auth",
    re.IGNORECASE,
)


def _is_secret_key(key: str) -> bool:
    return bool(_SECRET_RE.search(key))


def _redact_dict(d: dict) -> dict:
    return {k: ("[REDACTED]" if _is_secret_key(k) else v) for k, v in d.items()}


def _hash(obj: Any) -> str:
    try:
        s = json.dumps(obj, sort_keys=True, default=str)
    except Exception:
        s = repr(obj)
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


def _is_success(trace: WorkflowTrace) -> bool:
    return bool(trace.completed and not trace.failed and not trace.had_error)


# ------------------------------------------------------------------ extraction


class _Config(BaseModel):
    model_alias: Optional[str] = None
    model_served: Optional[str] = None
    model_served_source: Optional[str] = None
    params: dict[str, Any] = Field(default_factory=dict)
    system_prompt_hash: Optional[str] = None
    system_prompt_text: Optional[str] = None
    tool_descriptions: dict[str, Optional[str]] = Field(default_factory=dict)
    tool_args_hashes: dict[str, Optional[str]] = Field(default_factory=dict)
    graph_nodes: Optional[list[str]] = None
    graph_edges_hash: Optional[str] = None


def _extract_system_prompt(
    trace: WorkflowTrace,
) -> tuple[Optional[str], Optional[str]]:
    for call in trace.llm_calls:
        prompts = call.prompts
        if not isinstance(prompts, dict):
            continue
        msgs = prompts.get("messages")
        if not isinstance(msgs, list):
            continue
        for m in msgs:
            if not isinstance(m, dict):
                continue
            role = m.get("role") or m.get("type")
            if role != "system":
                continue
            content = m.get("content")
            if isinstance(content, str) and content.strip():
                return _hash(content), content
            if isinstance(content, list):
                text = "".join(
                    b.get("text", "") for b in content if isinstance(b, dict)
                )
                if text.strip():
                    return _hash(text), text
    return None, None


def _extract_served_model(call: LLMCall) -> tuple[Optional[str], Optional[str]]:
    msg = get_primary_message(call)
    if msg:
        rm = msg.get("response_metadata") or {}
        if isinstance(rm, dict):
            for k in ("model_name", "model", "model_id"):
                v = rm.get(k)
                if isinstance(v, str) and v:
                    return v, (
                        f"llm_calls[].responses.generations[0][0]"
                        f".message.response_metadata.{k}"
                    )
    resp = call.responses if isinstance(call.responses, dict) else {}
    lo = resp.get("llm_output") or {}
    if isinstance(lo, dict):
        for k in ("model_name", "model", "model_id"):
            v = lo.get(k)
            if isinstance(v, str) and v:
                return v, f"llm_calls[].responses.llm_output.{k}"
    return None, None


_MODEL_PARAM_KEYS: dict[str, tuple[str, ...]] = {
    "temperature": ("temperature",),
    "top_p": ("top_p",),
    "top_k": ("top_k",),
    "max_tokens": ("max_tokens", "max_output_tokens"),
    "seed": ("seed",),
    "reasoning_effort": ("reasoning_effort", "reasoning"),
    "response_format": ("response_format",),
    "stop": ("stop", "stop_sequences"),
}


def _pick_param(llm_config: dict, call: Optional[LLMCall], keys: Sequence[str]) -> Any:
    for k in keys:
        if k in llm_config:
            return llm_config[k]
    if call is not None:
        for k in keys:
            v = getattr(call, k, None)
            if v is not None:
                return v
    return None


def _fill_graph(cfg: _Config, trace: WorkflowTrace) -> None:
    topo = trace.graph_topology or {}
    nodes = topo.get("nodes") or []
    edges = topo.get("edges") or []
    if nodes:
        ids = []
        for n in nodes:
            if isinstance(n, dict):
                nid = n.get("id") or n.get("name")
                if isinstance(nid, str):
                    ids.append(nid)
        if ids:
            cfg.graph_nodes = sorted(ids)
    if edges:
        pairs = [
            (e.get("source"), e.get("target")) for e in edges if isinstance(e, dict)
        ]
        if pairs:
            cfg.graph_edges_hash = _hash(sorted(pairs))


def _extract_config(trace: WorkflowTrace) -> _Config:
    cfg = _Config()
    if not trace.llm_calls:
        _fill_graph(cfg, trace)
        return cfg

    first = trace.llm_calls[0]
    llm_config = dict(first.llm_config or {})
    cfg.model_alias = (
        llm_config.get("model_name") or llm_config.get("model") or first.model_name
    )
    served, src = _extract_served_model(first)
    if served:
        cfg.model_served = served
        cfg.model_served_source = src
    elif first.model_name and first.model_name != llm_config.get("model_name"):
        cfg.model_served = first.model_name
        cfg.model_served_source = "llm_calls[].model_name"

    for name, keys in _MODEL_PARAM_KEYS.items():
        v = _pick_param(llm_config, first, keys)
        if v is not None:
            cfg.params[name] = v

    cfg.system_prompt_hash, cfg.system_prompt_text = _extract_system_prompt(trace)

    for tc in trace.tool_calls:
        if tc.tool_name in cfg.tool_descriptions:
            continue
        meta = tc.tool_metadata or {}
        desc = meta.get("description")
        args = meta.get("args_schema") or meta.get("args")
        cfg.tool_descriptions[tc.tool_name] = _hash(desc) if desc else None
        cfg.tool_args_hashes[tc.tool_name] = _hash(args) if args else None

    _fill_graph(cfg, trace)
    return cfg


# ------------------------------------------------------------------ helpers


def _load_run(run_or_id: Any, store: Any) -> Optional[WorkflowTrace]:
    if isinstance(run_or_id, WorkflowTrace):
        return run_or_id
    if store is not None:
        loader = getattr(store, "load", None) or getattr(store, "get", None)
        if loader is not None:
            try:
                got = loader(run_or_id)
                return got if isinstance(got, WorkflowTrace) else None
            except Exception:
                return None
    return None


def _make_finding(
    rule_id: str,
    title: str,
    status: FindingStatus,
    step_ids: list[str],
    field_paths: list[str],
    evidence: list[Evidence],
    contradicting: list[Evidence],
    how_to_verify: str,
    detail: str,
) -> Finding:
    return Finding(
        rule_id=rule_id,
        title=title,
        status=status,
        step_ids=step_ids,
        field_paths=field_paths,
        evidence=evidence,
        contradicting_evidence=contradicting,
        how_to_verify=how_to_verify,
        detail=detail,
    )


def _first_llm_step(trace: WorkflowTrace) -> str:
    if trace.llm_calls:
        return str(trace.llm_calls[0].run_id)
    return f"run:{trace.run_id}"


def _first_tool_step(trace: WorkflowTrace) -> str:
    if trace.tool_calls:
        return str(trace.tool_calls[0].run_id)
    return f"run:{trace.run_id}"


# ------------------------------------------------------------------ components


def _check_prompt(
    cfg_f: _Config,
    cfg_bases: list[_Config],
    failing: WorkflowTrace,
    baselines: list[WorkflowTrace],
    config: ConfigDiffConfig,
) -> list[Finding]:
    f = cfg_f.system_prompt_hash
    if f is None:
        any_base = any(b.system_prompt_hash for b in cfg_bases)
        if not any_base:
            return [
                _make_finding(
                    "config_diff.prompt_system",
                    "System prompt not recorded",
                    FindingStatus.UNRESOLVED,
                    [f"run:{failing.run_id}"],
                    ["llm_calls[].prompts.messages[role=system].content"],
                    [],
                    [],
                    "Extend recorder to persist the system-prompt template (pre-render).",
                    "no system-role message found in llm_calls[].prompts",
                )
            ]
        return [
            _make_finding(
                "config_diff.prompt_system",
                "Failing run has no recorded system prompt but baselines do",
                FindingStatus.UNRESOLVED,
                [f"run:{failing.run_id}"],
                ["llm_calls[].prompts.messages"],
                [],
                [],
                "Inspect the failing run's llm_calls[].prompts directly.",
                "system prompt missing in failing run only",
            )
        ]

    have = [b.system_prompt_hash for b in cfg_bases if b.system_prompt_hash]
    if not have:
        return [
            _make_finding(
                "config_diff.prompt_system",
                "System prompt not recorded in any baseline run",
                FindingStatus.UNRESOLVED,
                [f"run:{failing.run_id}"],
                ["llm_calls[].prompts.messages[role=system].content"],
                [
                    Evidence(
                        step_id=f"run:{failing.run_id}",
                        field_path="llm_calls[].prompts.messages",
                        excerpt=f,
                    )
                ],
                [],
                "Extend recorder to persist the system-prompt template.",
                "no system-prompt hash found across baseline runs",
            )
        ]

    if f in have:
        return []

    # Changed. Build a size-limited diff if we have raw text.
    baseline_text = None
    for bc in cfg_bases:
        if bc.system_prompt_text and bc.system_prompt_hash != f:
            baseline_text = bc.system_prompt_text
            break
    diff_snippet = ""
    if baseline_text and cfg_f.system_prompt_text:
        diff = list(
            difflib.unified_diff(
                baseline_text.splitlines(),
                cfg_f.system_prompt_text.splitlines(),
                fromfile="baseline",
                tofile="failing",
                lineterm="",
            )
        )
        diff_snippet = "\n".join(diff)[: config.max_diff_chars]

    contradicting: list[Evidence] = []
    matching = sum(1 for h in have if h == f)
    if matching:
        contradicting.append(
            Evidence(
                step_id=f"baselines:{len(have)}",
                field_path="llm_calls[].prompts.messages[role=system].content",
                excerpt=f"novel value also seen in {matching}/{len(have)} baseline runs",
            )
        )

    return [
        _make_finding(
            "config_diff.prompt_system",
            "System prompt hash differs from baselines",
            FindingStatus.CONFIRMED,
            [_first_llm_step(failing)],
            ["llm_calls[].prompts.messages[role=system].content"],
            [
                Evidence(
                    step_id=f"run:{failing.run_id}",
                    field_path="llm_calls[].prompts.messages[role=system].content",
                    excerpt=(cfg_f.system_prompt_text or "")[:400],
                )
            ],
            contradicting,
            "Open the failing run's first LLM call and diff its system-prompt content "
            "against any baseline run.",
            f"failing hash={f}; baseline hashes={have}"
            + (f"\n--- diff ---\n{diff_snippet}" if diff_snippet else ""),
        )
    ]


def _check_model_alias(
    cfg_f: _Config,
    cfg_bases: list[_Config],
    failing: WorkflowTrace,
    baselines: list[WorkflowTrace],
) -> list[Finding]:
    f = cfg_f.model_alias
    if f is None:
        return [
            _make_finding(
                "config_diff.model_alias",
                "Requested model id not recorded",
                FindingStatus.UNRESOLVED,
                [f"run:{failing.run_id}"],
                ["llm_calls[].llm_config.model_name"],
                [],
                [],
                "Extend recorder to persist the requested model id explicitly.",
                "llm_config.model_name / model_name empty on first LLM call",
            )
        ]
    have = [b.model_alias for b in cfg_bases if b.model_alias]
    if not have:
        return [
            _make_finding(
                "config_diff.model_alias",
                "Requested model id not recorded in baselines",
                FindingStatus.UNRESOLVED,
                [f"run:{failing.run_id}"],
                ["llm_calls[].llm_config.model_name"],
                [
                    Evidence(
                        step_id=f"run:{failing.run_id}",
                        field_path="llm_calls[].llm_config.model_name",
                        excerpt=f,
                    )
                ],
                [],
                "Extend recorder to persist the requested model id.",
                "no baseline has llm_config.model_name",
            )
        ]
    if f in have:
        return []
    contradicting: list[Evidence] = []
    matching = sum(1 for h in have if h == f)
    if matching:
        contradicting.append(
            Evidence(
                step_id=f"baselines:{len(have)}",
                field_path="llm_calls[].llm_config.model_name",
                excerpt=f"failing value also seen in {matching}/{len(have)} baselines",
            )
        )
    return [
        _make_finding(
            "config_diff.model_alias",
            "Requested model id differs from baselines",
            FindingStatus.SUSPECTED,
            [_first_llm_step(failing)],
            ["llm_calls[].llm_config.model_name"],
            [
                Evidence(
                    step_id=f"run:{failing.run_id}",
                    field_path="llm_calls[].llm_config.model_name",
                    excerpt=f,
                )
            ],
            contradicting,
            "Compare the model argument passed to the provider constructor across runs.",
            f"failing={f!r}; baseline ids={sorted(set(have))}",
        )
    ]


def _check_model_served(
    cfg_f: _Config,
    cfg_bases: list[_Config],
    failing: WorkflowTrace,
    baselines: list[WorkflowTrace],
) -> list[Finding]:
    f_served = cfg_f.model_served
    if f_served is None:
        return [
            _make_finding(
                "config_diff.model_served",
                "Served model id not recorded",
                FindingStatus.UNRESOLVED,
                [f"run:{failing.run_id}"],
                [
                    "llm_calls[].responses.generations[0][0]"
                    ".message.response_metadata.model_name"
                ],
                [],
                [],
                "Extend recorder to persist the served model id from the response.",
                "no served model id in response_metadata or llm_output",
            )
        ]
    have = [b.model_served for b in cfg_bases if b.model_served]
    if not have:
        return [
            _make_finding(
                "config_diff.model_served",
                "Served model id not recorded in baselines",
                FindingStatus.UNRESOLVED,
                [f"run:{failing.run_id}"],
                [
                    "llm_calls[].responses.generations[0][0]"
                    ".message.response_metadata.model_name"
                ],
                [
                    Evidence(
                        step_id=f"run:{failing.run_id}",
                        field_path=cfg_f.model_served_source or "responses",
                        excerpt=f_served,
                    )
                ],
                [],
                "Extend recorder to persist the served model id.",
                "no baseline has served-model metadata",
            )
        ]
    if f_served in have:
        return []

    aliases = [b.model_alias for b in cfg_bases if b.model_alias]
    alias_unchanged = (
        cfg_f.model_alias is not None
        and aliases
        and all(a == cfg_f.model_alias for a in aliases)
    )
    if alias_unchanged:
        rule_id = "config_diff.model_silent_update"
        title = "Provider silently changed served model (alias unchanged)"
        reason = (
            f"requested alias {cfg_f.model_alias!r} unchanged across baselines, "
            f"but served id changed from {sorted(set(have))} to {f_served!r} "
            "— silent provider update"
        )
    else:
        rule_id = "config_diff.model_served"
        title = "Served model id differs from baselines"
        reason = f"served id changed from {sorted(set(have))} to {f_served!r}"

    contradicting: list[Evidence] = []
    matching = sum(1 for h in have if h == f_served)
    if matching:
        contradicting.append(
            Evidence(
                step_id=f"baselines:{len(have)}",
                field_path="responses...model_name",
                excerpt=f"failing served id also in {matching}/{len(have)} baselines",
            )
        )

    return [
        _make_finding(
            rule_id,
            title,
            FindingStatus.SUSPECTED,
            [_first_llm_step(failing)],
            [
                cfg_f.model_served_source or "responses...model_name",
                "llm_calls[].llm_config.model_name",
            ],
            [
                Evidence(
                    step_id=f"run:{failing.run_id}",
                    field_path=cfg_f.model_served_source or "responses...model_name",
                    excerpt=f_served,
                ),
                Evidence(
                    step_id=f"run:{failing.run_id}",
                    field_path="llm_calls[].llm_config.model_name",
                    excerpt=cfg_f.model_alias,
                ),
            ],
            contradicting,
            "Compare the provider response metadata across runs; check the provider's "
            "model-update log for the served id change date.",
            reason,
        )
    ]


def _check_params(
    cfg_f: _Config,
    cfg_bases: list[_Config],
    failing: WorkflowTrace,
    baselines: list[WorkflowTrace],
) -> list[Finding]:
    findings: list[Finding] = []
    for key, val in cfg_f.params.items():
        base_vals = [b.params.get(key) for b in cfg_bases]
        have = [v for v in base_vals if v is not None]
        path = f"llm_calls[].llm_config.{key}"
        if not have:
            findings.append(
                _make_finding(
                    f"config_diff.param.{key}",
                    f"Parameter {key!r} not recorded in any baseline",
                    FindingStatus.UNRESOLVED,
                    [_first_llm_step(failing)],
                    [path],
                    [
                        Evidence(
                            step_id=f"run:{failing.run_id}",
                            field_path=path,
                            excerpt=val,
                        )
                    ],
                    [],
                    "Extend recorder to persist this parameter.",
                    f"no baseline has {key}",
                )
            )
            continue
        if all(v == val for v in have):
            continue
        contradicting: list[Evidence] = []
        matching = sum(1 for v in have if v == val)
        if matching:
            contradicting.append(
                Evidence(
                    step_id=f"baselines:{len(have)}",
                    field_path=path,
                    excerpt=f"failing value also in {matching}/{len(have)} baselines",
                )
            )
        findings.append(_make_finding(
            f"config_diff.param.{key}",
            f"Parameter {key!r} changed",
            FindingStatus.CONFIRMED,
            [_first_llm_step(failing)], [path],
            [Evidence(step_id=f"run:{failing.run_id}",
                      field_path=path, excerpt=val)],
            contradicting,
            f"Diff llm_config.{key} between the failing run and a baseline run.",
            # Some params (response_format, stop) are dicts/lists — str() first.
            f"{key}: failing={val!r}; baselines={sorted({str(v) for v in have})}",
        ))
    return findings


def _check_tool_schemas(
    cfg_f: _Config,
    cfg_bases: list[_Config],
    failing: WorkflowTrace,
    baselines: list[WorkflowTrace],
    config: ConfigDiffConfig,
) -> list[Finding]:
    findings: list[Finding] = []
    called_in_failing = {tc.tool_name for tc in failing.tool_calls}
    all_names = set(cfg_f.tool_descriptions)
    for b in cfg_bases:
        all_names |= set(b.tool_descriptions)

    for name in sorted(all_names):
        f_desc = cfg_f.tool_descriptions.get(name)
        f_args = cfg_f.tool_args_hashes.get(name)
        base_descs = [
            b.tool_descriptions[name] for b in cfg_bases if name in b.tool_descriptions
        ]
        base_args = [
            b.tool_args_hashes.get(name)
            for b in cfg_bases
            if name in b.tool_descriptions
        ]

        # Added
        if f_desc is not None and not base_descs:
            findings.append(
                _make_finding(
                    f"config_diff.tools.added.{name}",
                    f"Tool {name!r} invoked in failing run but not in baselines",
                    FindingStatus.CONFIRMED,
                    [_first_tool_step(failing)],
                    [f"tool_calls[].tool_metadata (tool={name})"],
                    [
                        Evidence(
                            step_id=f"run:{failing.run_id}",
                            field_path="tool_calls[].tool_name",
                            excerpt=name,
                        )
                    ],
                    [],
                    f"Confirm {name!r} is in the baseline bound-tool list — "
                    "requires recorder change to persist bound tools.",
                    "tool invoked only in the failing run",
                )
            )
            continue

        # Removed
        if f_desc is None and base_descs:
            findings.append(
                _make_finding(
                    f"config_diff.tools.removed.{name}",
                    f"Tool {name!r} invoked in baselines but not in failing run",
                    FindingStatus.CONFIRMED,
                    [f"run:{failing.run_id}"],
                    [f"tool_calls[].tool_metadata (tool={name})"],
                    [],
                    [
                        Evidence(
                            step_id=f"baselines:{len(base_descs)}",
                            field_path="tool_calls[].tool_name",
                            excerpt=name,
                        )
                    ],
                    f"Confirm {name!r} is in the failing run's bound-tool list — "
                    "requires recorder change.",
                    "tool invoked in baselines only",
                )
            )
            continue

        # Description changed
        if f_desc and base_descs:
            have_desc = [v for v in base_descs if v is not None]
            if have_desc and f_desc not in have_desc:
                suspicious = name in called_in_failing
                findings.append(
                    _make_finding(
                        f"config_diff.tools.schema_description.{name}",
                        f"Tool {name!r} description changed",
                        (
                            FindingStatus.SUSPECTED
                            if suspicious
                            else FindingStatus.CONFIRMED
                        ),
                        [_first_tool_step(failing)],
                        [f"tool_calls[].tool_metadata.description (tool={name})"],
                        [
                            Evidence(
                                step_id=f"run:{failing.run_id}",
                                field_path="tool_calls[].tool_metadata.description",
                                excerpt=f_desc,
                            )
                        ],
                        [],
                        f"Compare tool {name!r}'s description between the failing run "
                        "and a baseline run.",
                        f"description hash changed ({have_desc[0]} -> {f_desc})"
                        + (
                            " — tool was called in the failing run"
                            if suspicious
                            else ""
                        ),
                    )
                )
            have_args = [v for v in base_args if v is not None]
            if f_args and have_args and f_args not in have_args:
                suspicious = name in called_in_failing
                findings.append(
                    _make_finding(
                        f"config_diff.tools.schema_args.{name}",
                        f"Tool {name!r} args schema changed",
                        (
                            FindingStatus.SUSPECTED
                            if suspicious
                            else FindingStatus.CONFIRMED
                        ),
                        [_first_tool_step(failing)],
                        [f"tool_calls[].tool_metadata.args_schema (tool={name})"],
                        [
                            Evidence(
                                step_id=f"run:{failing.run_id}",
                                field_path="tool_calls[].tool_metadata.args_schema",
                                excerpt=f_args,
                            )
                        ],
                        [],
                        f"Compare tool {name!r}'s args schema across runs.",
                        f"args hash changed ({have_args[0]} -> {f_args})",
                    )
                )
    return findings


def _scalar_diff(
    rule_id: str,
    title: str,
    f_val: Any,
    base_vals: list[Any],
    failing: WorkflowTrace,
    field_path: str,
    step_id: str,
    missing_detail: str,
    propose: str,
) -> list[Finding]:
    have = [v for v in base_vals if v is not None]
    if f_val is None:
        if not have:
            return [
                _make_finding(
                    rule_id,
                    f"{title} (not recorded)",
                    FindingStatus.UNRESOLVED,
                    [step_id],
                    [field_path],
                    [],
                    [],
                    propose,
                    missing_detail,
                )
            ]
        return [
            _make_finding(
                rule_id,
                f"{title} (missing in failing run)",
                FindingStatus.UNRESOLVED,
                [step_id],
                [field_path],
                [],
                [],
                propose,
                "failing value missing while baselines have one",
            )
        ]
    if not have:
        return [
            _make_finding(
                rule_id,
                f"{title} (not recorded in baselines)",
                FindingStatus.UNRESOLVED,
                [step_id],
                [field_path],
                [Evidence(step_id=step_id, field_path=field_path, excerpt=f_val)],
                [],
                propose,
                "no baseline has this value",
            )
        ]
    if all(v == f_val for v in have):
        return []
    contradicting: list[Evidence] = []
    matching = sum(1 for v in have if v == f_val)
    if matching:
        contradicting.append(
            Evidence(
                step_id=f"baselines:{len(have)}",
                field_path=field_path,
                excerpt=f"failing value also seen in {matching}/{len(have)} baselines",
            )
        )
    return [
        _make_finding(
            rule_id,
            title,
            FindingStatus.CONFIRMED,
            [step_id],
            [field_path],
            [Evidence(step_id=step_id, field_path=field_path, excerpt=f_val)],
            contradicting,
            f"Diff the failing run's {field_path} against a baseline run.",
            # `have` may contain lists/dicts (e.g. graph_nodes, response_format),
            # so dedupe by str() — never on the raw value.
            f"failing={f_val!r}; baselines={sorted({str(v) for v in have})}",
        )
    ]
# ------------------------------------------------------------------ entry point


def diff_config_fingerprints(
    failing_run: Any,
    baseline_runs: Optional[list[Any]] = None,
    store: Any = None,
    config: Optional[ConfigDiffConfig] = None,
) -> FindingBundle:
    cfg = config or ConfigDiffConfig()

    failing = _load_run(failing_run, store)
    if failing is None:
        return FindingBundle(
            findings=[
                _make_finding(
                    "config_diff",
                    "Failing run could not be loaded",
                    FindingStatus.UNRESOLVED,
                    [],
                    ["failing_run"],
                    [],
                    [],
                    "Pass a WorkflowTrace or a store exposing .load(id)/.get(id).",
                    "failing_run is an id and no store was supplied or it returned None",
                )
            ],
            ruled_out=[],
        )

    baselines: list[WorkflowTrace] = []
    unresolved_baselines = 0
    for br in baseline_runs or []:
        t = _load_run(br, store)
        if t is None:
            unresolved_baselines += 1
        else:
            baselines.append(t)

    if not baselines:
        return FindingBundle(
            findings=[
                _make_finding(
                    "config_diff",
                    "No baseline runs available",
                    FindingStatus.UNRESOLVED,
                    [f"run:{failing.run_id}"],
                    ["baseline_runs"],
                    [],
                    [],
                    "Provide at least one successful baseline run (or a working store).",
                    f"baseline_runs empty or unresolvable "
                    f"({unresolved_baselines} unresolved)",
                )
            ],
            ruled_out=[],
        )

    cfg_f = _extract_config(failing)
    cfg_bases = [_extract_config(b) for b in baselines]

    findings: list[Finding] = []
    unchanged: list[str] = []

    # 1. Prompt (system)
    r = _check_prompt(cfg_f, cfg_bases, failing, baselines, cfg)
    if r:
        findings.extend(r)
    else:
        unchanged.append("prompt_system")

    # 1b. Rendered prompts — by design, UNRESOLVED with explanation
    findings.append(
        _make_finding(
            "config_diff.prompt_rendered",
            "Rendered conversation prompts not compared (would be noisy)",
            FindingStatus.UNRESOLVED,
            [f"run:{failing.run_id}"],
            ["llm_calls[].prompts.messages"],
            [],
            [],
            "Extend recorder to persist the pre-render prompt template per node; "
            "then compare template hashes.",
            "recorded prompts are fully rendered with per-run dynamic data; "
            "hashing them would differ on every run",
        )
    )

    # 2. Model alias
    r = _check_model_alias(cfg_f, cfg_bases, failing, baselines)
    if r:
        findings.extend(r)
    else:
        unchanged.append("model_alias")

    # 2b. Served model
    r = _check_model_served(cfg_f, cfg_bases, failing, baselines)
    if r:
        findings.extend(r)
    else:
        unchanged.append("model_served")

    # 3. Params
    r = _check_params(cfg_f, cfg_bases, failing, baselines)
    if r:
        findings.extend(r)
    else:
        unchanged.append("params")

    # 4. Tool schemas (partial: only called tools)
    r = _check_tool_schemas(cfg_f, cfg_bases, failing, baselines, cfg)
    if r:
        findings.extend(r)
    else:
        unchanged.append("tool_schemas")

    # 4b/4c. Bound list + order — not recorded
    findings.append(
        _make_finding(
            "config_diff.tools.bound_list",
            "Bound tool list not recorded",
            FindingStatus.UNRESOLVED,
            [f"run:{failing.run_id}"],
            ["llm_calls[].llm_config.tools"],
            [],
            [],
            "Extend recorder to persist the bound tool list per LLM call.",
            "added/removed tools cannot be reliably determined: only invoked tools "
            "are captured, not the bound list",
        )
    )
    findings.append(
        _make_finding(
            "config_diff.tools.order",
            "Bound tool order not recorded",
            FindingStatus.UNRESOLVED,
            [f"run:{failing.run_id}"],
            ["llm_calls[].llm_config.tools"],
            [],
            [],
            "Extend recorder to persist the bound tool list including order.",
            "tool order is a property of the bound list, which is not captured",
        )
    )

    # 5. Retrieval — not recorded
    findings.append(
        _make_finding(
            "config_diff.retrieval",
            "Retrieval config not recorded",
            FindingStatus.UNRESOLVED,
            [f"run:{failing.run_id}"],
            [
                "retrieval.index_version",
                "retrieval.corpus_snapshot",
                "retrieval.embedding_model",
                "retrieval.top_k",
                "retrieval.chunking",
            ],
            [],
            [],
            "Extend recorder to capture index version, corpus snapshot id, embedding "
            "model, top_k and chunking settings.",
            "no retrieval metadata is present in the trace",
        )
    )

    # 6. Graph nodes
    r = _scalar_diff(
        "config_diff.graph.nodes",
        "Graph node set differs from baselines",
        cfg_f.graph_nodes,
        [b.graph_nodes for b in cfg_bases],
        failing,
        "graph_topology.nodes[].id",
        f"run:{failing.run_id}",
        "graph_topology.nodes missing",
        "Ensure graph_topology is captured (already is by default).",
    )
    if r:
        findings.extend(r)
    else:
        unchanged.append("graph_nodes")

    # 6b. Graph edges
    r = _scalar_diff(
        "config_diff.graph.edges",
        "Graph edge set differs from baselines",
        cfg_f.graph_edges_hash,
        [b.graph_edges_hash for b in cfg_bases],
        failing,
        "graph_topology.edges",
        f"run:{failing.run_id}",
        "graph_topology.edges missing",
        "Ensure graph_topology is captured (already is by default).",
    )
    if r:
        findings.extend(r)
    else:
        unchanged.append("graph_edges")

    # 6c. State schema — not recorded
    findings.append(
        _make_finding(
            "config_diff.graph.state_schema",
            "State schema hash not recorded",
            FindingStatus.UNRESOLVED,
            [f"run:{failing.run_id}"],
            ["state_schema_hash"],
            [],
            [],
            "Extend recorder to compute and persist a state-schema hash.",
            "no state schema hash is present",
        )
    )

    # 7. Runtime — not recorded
    findings.append(
        _make_finding(
            "config_diff.runtime",
            "Runtime versions not recorded",
            FindingStatus.UNRESOLVED,
            [f"run:{failing.run_id}"],
            [
                "runtime.langgraph_version",
                "runtime.langchain_core_version",
                "runtime.provider_sdk_version",
                "runtime.python_version",
                "runtime.git_id",
            ],
            [],
            [],
            "Extend recorder to capture version strings and deploy/git id at capture "
            "time.",
            "no runtime version metadata is present",
        )
    )

    # 8. Feature flags / env — not recorded
    findings.append(
        _make_finding(
            "config_diff.feature_flags",
            "Feature flags / config values not recorded",
            FindingStatus.UNRESOLVED,
            [f"run:{failing.run_id}"],
            ["config.flags"],
            [],
            [],
            "Extend recorder to snapshot an allowlisted set of config values (and env "
            "vars via ConfigDiffConfig.env_allowlist).",
            "no feature-flag or config-value snapshot is present",
        )
    )

    ruled_out: list[Finding] = []
    if unchanged:
        ruled_out.append(
            Finding(
                rule_id="config_diff.ruled_out",
                title="Components compared and found identical",
                status=FindingStatus.RULED_OUT,
                step_ids=[f"run:{failing.run_id}"],
                field_paths=[],
                evidence=[],
                contradicting_evidence=[],
                how_to_verify="Re-run diff; unchanged components appear under "
                "ruled_out.",
                detail=f"compared and found identical: {', '.join(sorted(unchanged))}",
            )
        )

    findings.sort(key=lambda f: (f.rule_id, f.step_ids[0] if f.step_ids else ""))
    _normalize_refs(findings, failing, baselines)
    finalize_findings(findings, failing, baselines)
    return FindingBundle(findings=findings, ruled_out=ruled_out)


# ------------------------------------------------------------------ references


def _tool_name_from_rule(rule_id: str) -> Optional[str]:
    if ".tools." not in rule_id:
        return None
    return rule_id.rsplit(".", 1)[-1]


def _root(field_path: str) -> str:
    return field_path.split(".", 1)[0].split("[", 1)[0]


def _pick_step(
    run: WorkflowTrace, field_path: str, tool_name: Optional[str]
) -> str:
    """Pick the record id that owns ``field_path`` inside ``run``."""
    root = _root(field_path)
    if root == "tool_calls" or field_path.startswith("raw_output"):
        if tool_name:
            tc = next(
                (t for t in run.tool_calls if t.tool_name == tool_name), None
            )
            if tc is not None:
                return str(tc.run_id)
        return str(run.tool_calls[0].run_id) if run.tool_calls else ""
    if root == "llm_calls" or field_path.startswith(
        ("prompts.", "responses", "llm_config.", "model_name")
    ):
        return str(run.llm_calls[0].run_id) if run.llm_calls else ""
    return ""


def _normalize_path(field_path: str) -> str:
    if field_path.startswith("responses"):
        return "llm_calls[].responses"
    if field_path == "graph_topology.nodes[].id":
        return "graph_topology.nodes"
    if field_path == "graph_topology.edges":
        return "graph_topology.edges"
    return field_path


def _container_for(field_path: str) -> str:
    root = _root(field_path)
    if root == "tool_calls":
        return "tool_calls[].tool_metadata"
    return "llm_calls[].llm_config"


def _normalize_refs(
    findings: list[Finding],
    failing: WorkflowTrace,
    baselines: list[WorkflowTrace],
) -> None:
    """Replace synthetic ``run:``/``baselines:`` refs with real record ids."""
    for finding in findings:
        tool_name = _tool_name_from_rule(finding.rule_id)

        # Finding-level step ids: keep only real record ids.
        real_steps: list[str] = []
        for step in finding.step_ids:
            if step.startswith(("run:", "baselines:")) or not step:
                continue
            if step not in real_steps:
                real_steps.append(step)
        if not real_steps and not finding.step_ids:
            pass
        elif not real_steps:
            fallback = _pick_step(failing, "llm_calls[]", tool_name)
            if fallback:
                real_steps = [fallback]
        finding.step_ids = real_steps

        for ev in [*finding.evidence, *finding.contradicting_evidence]:
            ev.field_path = _normalize_path(ev.field_path)
            if ev.step_id.startswith("run:"):
                ev.run_id = str(failing.run_id)
                ev.step_id = _pick_step(failing, ev.field_path, tool_name)
                _index_or_collapse(ev, failing, finding, baselines)
            elif ev.step_id.startswith("baselines:"):
                _bind_baseline(ev, finding, failing, baselines, tool_name)
            elif ev.step_id in {str(x.run_id) for x in failing.llm_calls} | {
                str(x.run_id) for x in failing.tool_calls
            }:
                ev.run_id = str(failing.run_id)
                _index_or_collapse(ev, failing, finding, baselines)


def _bind_baseline(
    ev: Evidence,
    finding: Finding,
    failing: WorkflowTrace,
    baselines: list[WorkflowTrace],
    tool_name: Optional[str],
) -> None:
    """Bind baseline-side evidence to a real baseline record."""
    original = ev.field_path
    for base in baselines:
        if tool_name and not any(t.tool_name == tool_name for t in base.tool_calls):
            continue
        step = _pick_step(base, original, tool_name)
        if not step:
            continue
        probe = ev.model_copy(deep=True)
        probe.baseline_run_id = str(base.run_id)
        probe.step_id = step
        try:
            probe.field_path = index_path(base, step, original)
            resolve_evidence(probe, failing, baselines)
        except EvidenceResolutionError:
            continue
        ev.baseline_run_id = str(base.run_id)
        ev.step_id = step
        ev.field_path = probe.field_path
        ev.locator = "baseline aggregate"
        return

    # Nothing resolved on the baseline side. For a data-gap finding, cite the
    # baseline container honestly; otherwise the reference is a real defect.
    if finding.status != FindingStatus.UNRESOLVED or not baselines:
        raise EvidenceResolutionError(
            f"baseline evidence {original!r} did not resolve on any baseline"
        )
    base = baselines[0]
    step = _pick_step(base, original, tool_name)
    ev.baseline_run_id = str(base.run_id)
    ev.step_id = step
    ev.locator = f"absent field path: {original}"
    ev.field_path = _container_for(original)


def _index_or_collapse(
    ev: Evidence,
    failing: WorkflowTrace,
    finding: Finding,
    baselines: list[WorkflowTrace],
) -> None:
    if not ev.step_id:
        # Run-level path (graph_topology, final_state): must resolve as-is.
        return
    probe = ev.model_copy(deep=True)
    target = failing
    try:
        probe.field_path = index_path(target, probe.step_id, probe.field_path)
        resolve_evidence(probe, failing, baselines)
        ev.field_path = probe.field_path
    except EvidenceResolutionError:
        if finding.status == FindingStatus.UNRESOLVED:
            ev.locator = f"absent field path: {ev.field_path}"
            ev.field_path = _container_for(ev.field_path)
        else:
            raise
