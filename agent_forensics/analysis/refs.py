"""Stable, resolvable references from evidence items to recorded data.

An :class:`~agent_forensics.analysis.findings.Evidence` names a run, a
record inside that run, and an *indexed* path within the run, e.g.::

    run_id=<failing run>, step_id=<llm run id>,
    field_path="llm_calls[2].prompts.messages[1].content"

``finalize_findings`` rewrites the legacy ``[]`` collection selectors and
relative paths emitted by detectors into that index-qualified form, and
``resolve_evidence`` walks a path back to the recorded value. Both raise
:class:`EvidenceResolutionError` when a reference does not point at real
recorded data.
"""

from __future__ import annotations

import re
from typing import Any, Iterable, Optional

from ..events import WorkflowTrace
from .findings import Evidence, Finding

_ANNOTATION_RE = re.compile(r"\s+\([^)]*\)$")
_PART_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)((?:\[[^\]]*\])*)")
_SUBSCRIPT_RE = re.compile(r"\[([^\]]*)\]")

RECORD_ROOTS = ("llm_calls", "tool_calls", "nodes", "state_history", "errors")
RUN_ROOTS = (
    "final_state",
    "graph_topology",
    "input",
    "final_output",
    "output",
    "run_id",
    "completed",
    "failed",
    "had_error",
)

_LLM_RELATIVE_PREFIXES = (
    "prompts.",
    "responses",
    "llm_config.",
    "model_name",
    "provider",
    "token_usage",
    "generation_info",
)
_TOOL_RELATIVE_PREFIXES = (
    "raw_output",
    "output",
    "tool_name",
    "tool_metadata.",
    "input",
    "status",
    "output_type",
)


class EvidenceResolutionError(Exception):
    """An evidence reference does not resolve to recorded data."""


# ------------------------------------------------------------------ indexing


def _records_for_root(trace: WorkflowTrace, root: str) -> list[Any]:
    return list(getattr(trace, root) or [])


def locate_record(trace: WorkflowTrace, step_id: str) -> tuple[str, int]:
    """Return ``(root, index)`` of the recorded record with ``step_id``."""
    if not step_id:
        raise EvidenceResolutionError("evidence has no step_id")
    for root in RECORD_ROOTS:
        for i, rec in enumerate(_records_for_root(trace, root)):
            if str(getattr(rec, "run_id", "")) == str(step_id):
                return root, i
    raise EvidenceResolutionError(
        f"step_id {step_id!r} does not match any record in trace {trace.run_id}"
    )


def _replace_first_empty_index(path: str, index: int) -> Optional[str]:
    if "[]" not in path:
        return None
    return path.replace("[]", f"[{index}]", 1)


def index_path(trace: WorkflowTrace, step_id: str, field_path: str) -> str:
    """Rewrite a detector path into an index-qualified path.

    Legacy forms handled: ``llm_calls[]...``, ``tool_calls[]...``, relative
    ``prompts.*`` / ``raw_output.*``, and prompt-segment paths such as
    ``messages[3]`` or ``failing.messages[3]``.
    """
    path = _ANNOTATION_RE.sub("", (field_path or "").strip())
    if not path:
        raise EvidenceResolutionError("evidence has no field_path")

    root = path.split(".", 1)[0].split("[", 1)[0]
    if root in RUN_ROOTS:
        return path

    if root in RECORD_ROOTS:
        indexed = _replace_first_empty_index(path, 0)
        if indexed is None:
            return path
        kind, idx = locate_record(trace, step_id)
        expected = {"llm_calls": "llm_calls", "tool_calls": "tool_calls"}.get(
            root, root
        )
        if kind != expected:
            raise EvidenceResolutionError(
                f"path {path!r} points at {expected} but step_id {step_id!r} "
                f"is a {kind} record"
            )
        return _replace_first_empty_index(path, idx) or path

    kind, idx = locate_record(trace, step_id)

    if path.startswith("baseline.") or path.startswith("failing."):
        path = path.split(".", 1)[1]
        if not path.startswith("messages["):
            raise EvidenceResolutionError(
                f"unsupported segment path {field_path!r}"
            )
        return f"llm_calls[{idx}].prompts.{path}" if kind == "llm_calls" else path

    if path.startswith("messages["):
        if kind != "llm_calls":
            raise EvidenceResolutionError(
                f"segment path {field_path!r} needs an LLM-call step_id"
            )
        return f"llm_calls[{idx}].prompts.{path}"

    if path.startswith(_LLM_RELATIVE_PREFIXES):
        if kind != "llm_calls":
            raise EvidenceResolutionError(
                f"path {field_path!r} needs an LLM-call step_id, got {kind}"
            )
        return f"llm_calls[{idx}].{path}"

    if path.startswith(_TOOL_RELATIVE_PREFIXES):
        if kind != "tool_calls":
            raise EvidenceResolutionError(
                f"path {field_path!r} needs a tool-call step_id, got {kind}"
            )
        return f"tool_calls[{idx}].{path}"

    raise EvidenceResolutionError(f"unsupported field_path {field_path!r}")


# ------------------------------------------------------------------ resolving


def _get(value: Any, key: str, path: str) -> Any:
    if isinstance(value, dict):
        if key not in value:
            raise EvidenceResolutionError(f"missing key {key!r} in {path!r}")
        return value[key]
    if isinstance(value, (list, tuple)):
        try:
            return value[int(key)]
        except (ValueError, IndexError):
            raise EvidenceResolutionError(
                f"invalid list index {key!r} in {path!r}"
            ) from None
    if hasattr(value, key):
        return getattr(value, key)
    raise EvidenceResolutionError(f"missing attribute {key!r} in {path!r}")


def _select(value: Any, selector: str, path: str) -> Any:
    if not isinstance(value, (list, tuple)):
        raise EvidenceResolutionError(f"selector {selector!r} on non-list in {path!r}")
    if "=" in selector:
        key, want = selector.split("=", 1)
        for item in value:
            got = item.get(key) if isinstance(item, dict) else getattr(item, key, None)
            # Recorded LangChain messages carry ``type`` (system/human/ai) rather
            # than ``role``; a ``role=system`` selector must still resolve.
            if got is None and key == "role" and isinstance(item, dict):
                got = item.get("type")
            if got == want:
                return item
        raise EvidenceResolutionError(
            f"no item with {key}={want!r} in {path!r}"
        )
    try:
        return value[int(selector)]
    except (ValueError, IndexError):
        raise EvidenceResolutionError(f"invalid selector {selector!r} in {path!r}") from None


def _walk(value: Any, path: str) -> Any:
    for part in path.split("."):
        m = _PART_RE.fullmatch(part)
        if not m:
            raise EvidenceResolutionError(f"unparseable path segment {part!r}")
        name, subs = m.group(1), m.group(2)
        if name:
            value = _get(value, name, path)
        for selector in _SUBSCRIPT_RE.findall(subs or ""):
            value = _select(value, selector, path)
    return value


def _walk_with_alias(record: Any, path: str) -> Any:
    """Walk ``path``, accepting the flat response shape used by some traces.

    Recorded ``responses`` is either the nested ChatResult dict
    (``generations[0][0].message.*``) or the message dict itself. Evidence
    names the nested form; a flat record resolves through the alias.
    """
    try:
        return _walk(record, path)
    except EvidenceResolutionError:
        marker = "responses.generations[0][0].message."
        if marker in path:
            return _walk(record, path.replace(marker, "responses."))
        # The nested form names the message itself (no trailing field), e.g.
        # ``responses.generations[0][0].message``; a flat response is the dict.
        bare = "responses.generations[0][0].message"
        if path == bare:
            return _walk(record, "responses")
        if bare + "[" in path:
            return _walk(record, path.replace(bare, "responses"))
        raise


def resolve_evidence(
    evidence: Evidence,
    trace: WorkflowTrace,
    baselines: Iterable[WorkflowTrace] = (),
) -> Any:
    """Return the recorded value referenced by ``evidence`` or raise."""
    baselines = list(baselines)
    runs = {str(t.run_id): t for t in [trace, *baselines]}

    if evidence.baseline_run_id:
        run = runs.get(str(evidence.baseline_run_id))
        if run is None:
            raise EvidenceResolutionError(
                f"baseline run {evidence.baseline_run_id!r} was not provided"
            )
    else:
        run_id = evidence.run_id or str(trace.run_id)
        run = runs.get(str(run_id))
        if run is None:
            raise EvidenceResolutionError(f"run {run_id!r} was not provided")

    path = evidence.field_path
    root = path.split(".", 1)[0].split("[", 1)[0]

    if root in RECORD_ROOTS:
        m = re.match(rf"{root}\[([^\]]*)\]", path)
        if not m or not m.group(1):
            raise EvidenceResolutionError(f"path {path!r} is not indexed")
        index = int(m.group(1))
        records = _records_for_root(run, root)
        if index >= len(records):
            raise EvidenceResolutionError(f"index {index} out of range in {path!r}")
        record = records[index]
        rec_id = str(getattr(record, "run_id", ""))
        if evidence.step_id and rec_id != str(evidence.step_id):
            raise EvidenceResolutionError(
                f"{path!r} points at {rec_id!r}, evidence names {evidence.step_id!r}"
            )
        rest = path.split(".", 1)[1] if "." in path else ""
        return _walk_with_alias(record, rest) if rest else record

    if root in RUN_ROOTS:
        if root == "run_id":
            return str(run.run_id)
        return _walk(run, path)

    raise EvidenceResolutionError(f"unsupported field_path root in {path!r}")


# ------------------------------------------------------------------ finalize


def _finalize_one(
    ev: Evidence,
    trace: WorkflowTrace,
    baselines: list[WorkflowTrace],
) -> None:
    if ev.baseline_run_id:
        target = next(
            (b for b in baselines if str(b.run_id) == str(ev.baseline_run_id)), None
        )
        if target is None:
            raise EvidenceResolutionError(
                f"baseline_run_id {ev.baseline_run_id!r} was not provided"
            )
    else:
        target = trace
        if not ev.run_id:
            ev.run_id = str(trace.run_id)
        elif str(ev.run_id) != str(trace.run_id):
            target = next(
                (b for b in baselines if str(b.run_id) == str(ev.run_id)), None
            )
            if target is None:
                raise EvidenceResolutionError(f"run_id {ev.run_id!r} was not provided")

    if ev.step_id:
        # Raises when the step id belongs to no record in the target run.
        locate_record(target, ev.step_id)
    ev.field_path = index_path(target, ev.step_id, ev.field_path)
    # Raises when the indexed path does not exist on the recorded data.
    resolve_evidence(ev, trace, baselines)


def finalize_findings(
    findings: Iterable[Finding],
    trace: WorkflowTrace,
    baselines: Iterable[WorkflowTrace] = (),
) -> None:
    """Normalize and validate every evidence item emitted by a detector."""
    baselines = list(baselines)
    for finding in findings:
        for ev in [*finding.evidence, *finding.contradicting_evidence]:
            _finalize_one(ev, trace, baselines)
