"""Detector: wrong tool selection (failure class 2).

The run picked a tool that was available but inappropriate. Two deterministic
rules over recorded data:

* ``tool_args_violate_schema`` — the arguments the model sent for a tool do not
  satisfy that tool's recorded ``args_schema`` (missing required key, wrong
  top-level type, or a key the schema forbids). This is a direct mismatch
  between the tool's contract and what the model chose to pass: CONFIRMED.
* ``tool_mismatch_vs_baseline`` — at the same logical step, a successful
  baseline chose a different tool than the failing run. The model selected a
  tool that worked in the healthy run: the failing choice is SUSPECTED (a
  different tool can be legitimate; only agreement across baselines raises it
  above a heuristic, and the baseline choice is kept as contradicting
  evidence).

Tool calls are read from the LLM response (``tool_calls``) because that is the
selection moment; the bound tool list and its schema come from
``LLMCall.bound_tools`` captured per call.
"""

from __future__ import annotations

from typing import Any, Optional

from ..events import LLMCall, WorkflowTrace
from .extract import get_primary_message, get_tool_calls
from .findings import Evidence, Finding, FindingBundle, FindingStatus
from .refs import finalize_findings
from .tool_selection_config import ToolSelectionConfig

# JSON-schema type names to Python/JSON value checks.
_JSON_TYPE_CHECKS = {
    "string": lambda v: isinstance(v, str),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
    "array": lambda v: isinstance(v, list),
    "object": lambda v: isinstance(v, dict),
    "null": lambda v: v is None,
}


def _sid(call: LLMCall) -> str:
    return str(call.run_id)


def _schema_for(call: LLMCall, tool_name: str) -> Optional[dict]:
    for t in call.bound_tools or []:
        if isinstance(t, dict) and t.get("name") == tool_name:
            schema = t.get("args_schema")
            return schema if isinstance(schema, dict) else None
    return None


def _locate_record(trace: WorkflowTrace, step_id: str) -> tuple[str, int] | None:
    for root in ("llm_calls", "tool_calls", "nodes", "state_history", "errors"):
        for i, rec in enumerate(getattr(trace, root) or []):
            if str(getattr(rec, "run_id", "")) == str(step_id):
                return root, i
    return None


def _response_path(trace: WorkflowTrace, call: LLMCall) -> str:
    """Indexed path to the recorded response so evidence resolves."""
    loc = _locate_record(trace, str(call.run_id))
    idx = loc[1] if loc else 0
    return f"llm_calls[{idx}].responses"


def _type_allows(declared: Any, value: Any) -> bool:
    """True when ``value`` matches a declared JSON-schema ``type`` (or list of)."""
    types = declared if isinstance(declared, list) else [declared]
    for name in types:
        check = _JSON_TYPE_CHECKS.get(name)
        if check is not None and check(value):
            return True
    return False


def _schema_violations(
    args: Any, schema: dict, cfg: ToolSelectionConfig
) -> list[str]:
    """Return human-readable violations of ``schema`` by ``args``."""
    if not isinstance(args, dict):
        declared = schema.get("type", "object")
        if not _type_allows(declared, args):
            return [f"arguments must be of type {declared!r}, got {type(args).__name__}"]
        return []

    props = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
    violations: list[str] = []

    for req in schema.get("required") or []:
        if isinstance(req, str) and req not in args:
            violations.append(f"missing required argument {req!r}")

    for key, val in args.items():
        prop = props.get(key)
        if isinstance(prop, dict) and "type" in prop:
            if not _type_allows(prop["type"], val):
                violations.append(
                    f"argument {key!r} must be {prop['type']!r}, "
                    f"got {type(val).__name__}"
                )
        elif key not in props:
            # Flag unknown keys only when the schema forbids extra properties,
            # or the caller opts in. An absent/true additionalProperties is
            # permissive.
            if schema.get("additionalProperties") is False or cfg.flag_unknown_keys:
                violations.append(f"argument {key!r} is not allowed by the schema")

    return violations


def _rule_args_violate_schema(
    call: LLMCall, cfg: ToolSelectionConfig, trace: WorkflowTrace
) -> list[Finding]:
    tcs = get_tool_calls(get_primary_message(call))
    if not tcs:
        return []

    # Tool calls that actually executed, keyed by tool_call_id, so a finding can
    # record the contradicting fact when the violating call still succeeded.
    completed = {
        t.tool_call_id: t
        for t in trace.tool_calls
        if t.tool_call_id and t.end_time is not None and not t.errors
    }

    findings: list[Finding] = []
    path = _response_path(trace, call)
    for i, tc in enumerate(tcs):
        name = tc.get("name")
        if not name:
            continue
        schema = _schema_for(call, name)
        if schema is None:
            continue
        args = tc.get("args")
        violations = _schema_violations(args, schema, cfg)
        if not violations:
            continue
        contradicting: list[Evidence] = []
        tc_id = tc.get("id")
        execd = completed.get(tc_id) if isinstance(tc_id, str) else None
        if execd is not None:
            loc = next(
                (j for j, t in enumerate(trace.tool_calls) if t.run_id == execd.run_id),
                None,
            )
            if loc is not None:
                contradicting.append(
                    Evidence(
                        step_id=str(execd.run_id),
                        field_path=f"tool_calls[{loc}].status",
                        excerpt=execd.status,
                        locator=(
                            f"tool {name!r} still executed with "
                            f"status={execd.status!r}"
                        ),
                    )
                )
        findings.append(
            Finding(
                rule_id="tool_selection.tool_args_violate_schema",
                title=f"Arguments for tool {name!r} violate its schema",
                status=FindingStatus.CONFIRMED,
                step_ids=[_sid(call)],
                field_paths=[path],
                evidence=[
                    Evidence(
                        step_id=_sid(call),
                        field_path=path,
                        excerpt={name: violations},
                        locator=f"tool_calls[{i}].args (violations: {violations})",
                    )
                ],
                contradicting_evidence=contradicting,
                how_to_verify=(
                    f"Compare tool_calls[{i}].args with the bound args_schema for "
                    f"{name!r} (llm_calls[].bound_tools)."
                ),
                detail=(
                    f"tool {name!r} called with arguments that do not satisfy its "
                    f"schema: {'; '.join(violations)}"
                ),
            )
        )
    return findings


def _selected_tool(call: LLMCall) -> Optional[str]:
    tcs = get_tool_calls(get_primary_message(call))
    names = [tc.get("name") for tc in tcs if tc.get("name")]
    return names[0] if len(names) == 1 else None


def _rule_mismatch_vs_baseline(
    trace: WorkflowTrace,
    baselines: list[WorkflowTrace],
    cfg: ToolSelectionConfig,
) -> list[Finding]:
    if not baselines:
        return []

    # baseline tool choice keyed by (call position in the run, single tool name)
    baseline_choice: dict[int, str] = {}
    baseline_src: dict[int, WorkflowTrace] = {}
    for i in range(len(trace.llm_calls)):
        picks: list[str] = []
        src: Optional[WorkflowTrace] = None
        for b in baselines:
            if i >= len(b.llm_calls):
                continue
            name = _selected_tool(b.llm_calls[i])
            if name:
                picks.append(name)
                src = b
        if picks and len(picks) >= cfg.min_baselines_agreement:
            # require agreement across all contributing baselines
            if len(set(picks)) == 1:
                baseline_choice[i] = picks[0]
                baseline_src[i] = src  # type: ignore[assignment]

    findings: list[Finding] = []
    for i, call in enumerate(trace.llm_calls):
        expected = baseline_choice.get(i)
        if expected is None:
            continue
        actual = _selected_tool(call)
        if actual is None or actual == expected:
            continue
        src = baseline_src[i]
        findings.append(
            Finding(
                rule_id="tool_selection.tool_mismatch_vs_baseline",
                title=f"Chose tool {actual!r} where baseline chose {expected!r}",
                status=FindingStatus.SUSPECTED,
                step_ids=[_sid(call)],
                field_paths=[_response_path(trace, call)],
                evidence=[
                    Evidence(
                        step_id=_sid(call),
                        field_path=_response_path(trace, call),
                        excerpt=actual,
                        locator=f"tool_calls[0].name (failing={actual})",
                    )
                ],
                contradicting_evidence=[
                    Evidence(
                        step_id=str(src.llm_calls[i].run_id),
                        field_path=f"llm_calls[{i}].responses",
                        excerpt=expected,
                        baseline_run_id=str(src.run_id),
                        locator=f"baseline chose {expected!r} at the same step",
                    )
                ],
                how_to_verify=(
                    "Compare the tool chosen at this step in the failing run with "
                    "the successful baseline(s); confirm whether the failing "
                    "choice was inappropriate for the step's intent."
                ),
                detail=(
                    f"step {i}: failing run chose {actual!r}, "
                    f"{len(baselines)} baseline(s) chose {expected!r}"
                ),
            )
        )
    return findings


def detect_wrong_tool_selection(
    trace: Optional[WorkflowTrace],
    baselines: Optional[list[WorkflowTrace]] = None,
    store: object = None,
    config: Optional[ToolSelectionConfig] = None,
) -> FindingBundle:
    """Detector entry point for failure class 2 (wrong tool selection)."""
    cfg = config or ToolSelectionConfig()
    baselines = list(baselines or [])
    findings: list[Finding] = []
    ruled_out: list[Finding] = []

    calls = list(trace.llm_calls) if trace else []
    selection_calls = [c for c in calls if get_tool_calls(get_primary_message(c))]

    if trace is not None:
        schema_hits: list[Finding] = []
        for call in calls:
            schema_hits.extend(_rule_args_violate_schema(call, cfg, trace))
        if schema_hits:
            findings.extend(schema_hits)
        else:
            ruled_out.append(
                Finding(
                    rule_id="tool_selection.tool_args_violate_schema",
                    title="Tool arguments satisfy their recorded schemas",
                    status=FindingStatus.RULED_OUT,
                    how_to_verify="Re-run with -v; the check ran and found nothing.",
                    detail=(
                        f"check ran on {len(selection_calls)} tool-selecting call(s) "
                        "and found no schema violation"
                    ),
                )
            )

        mismatch_hits = _rule_mismatch_vs_baseline(trace, baselines, cfg)
        if mismatch_hits:
            findings.extend(mismatch_hits)
        elif baselines:
            ruled_out.append(
                Finding(
                    rule_id="tool_selection.tool_mismatch_vs_baseline",
                    title="Tool choices match the successful baseline(s)",
                    status=FindingStatus.RULED_OUT,
                    how_to_verify="Re-run with -v; the check ran and found nothing.",
                    detail=(
                        f"check compared {len(calls)} call(s) against "
                        f"{len(baselines)} baseline(s) and found no mismatch"
                    ),
                )
            )

    def _key(f: Finding):
        return (f.rule_id, f.step_ids[0] if f.step_ids else "", f.status.value)

    findings.sort(key=_key)
    ruled_out.sort(key=lambda f: f.rule_id)
    if trace is not None:
        finalize_findings(findings, trace, baselines)
    return FindingBundle(findings=findings, ruled_out=ruled_out)
