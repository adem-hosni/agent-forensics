"""export_case — turn a diagnosed run + report into a replayable case."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Optional

from ..analysis.findings import Finding
from ..analysis.tool_profiles import ToolProfile, learn_tool_profiles
from ..events import LLMCall, ToolCall, WorkflowTrace
from ..report.builders import resolve_anchor
from ..report.model import Report
from ..storage.ids import compute_graph_id
from .adapter import ToolRecord, canonical_args_hash
from .assertions import assertions_from_findings, user_assertions_from_flags
from .config import CaseExportConfig
from .scrubbing import Scrubber

# ------------------------------------------------------------------ helpers


def _extract_messages(call: LLMCall) -> list[dict]:
    if not isinstance(call.prompts, dict):
        return []
    msgs = call.prompts.get("messages")
    if isinstance(msgs, list):
        return [m for m in msgs if isinstance(m, dict)]
    batches = call.prompts.get("batches")
    if isinstance(batches, list) and batches and isinstance(batches[0], list):
        return [m for m in batches[0] if isinstance(m, dict)]
    return []


def _extract_tool_schemas(trace: WorkflowTrace, anchor_call: LLMCall) -> dict:
    """Best-effort: only tools that were actually called on this trace.

    The recorder does not persist the bound tool list per LLM call, so this
    is an approximation. ``bound_tools_complete`` in case.json is False.
    """
    tools: dict[str, dict] = {}
    for tc in trace.tool_calls:
        if tc.tool_name in tools:
            continue
        meta = tc.tool_metadata or {}
        tools[tc.tool_name] = {
            "name": tc.tool_name,
            "description": meta.get("description"),
            "parameters_schema": meta.get("args_schema") or meta.get("args"),
        }
    return tools


def _case_id(
    mode: str, source_run_id: str, step_id: Optional[str], frozen_inputs: dict
) -> str:
    key = "|".join(
        [
            mode,
            source_run_id,
            step_id or "",
            json.dumps(frozen_inputs, sort_keys=True, default=str),
        ]
    )
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


def _tool_records(trace: WorkflowTrace) -> list[ToolRecord]:
    out: list[ToolRecord] = []
    for i, tc in enumerate(trace.tool_calls):
        is_error = (
            tc.status == "failed"
            or bool(tc.errors)
            or (isinstance(tc.output, dict) and tc.output.get("status") == "error")
        )
        out.append(
            ToolRecord(
                tool_name=tc.tool_name,
                args_hash=canonical_args_hash(tc.input),
                args=tc.input,
                call_index=i,
                output=tc.raw_output,
                is_error=is_error,
            )
        )
    return out


def _learn_profiles_for_case(
    trace: WorkflowTrace, baselines: list[WorkflowTrace]
) -> dict[str, ToolProfile]:
    if baselines:
        return learn_tool_profiles(baselines)
    # Weak fallback — profile the failing run itself, so at least the case is
    # self-consistent. Marked in case.json via bound_tools_complete=False.
    return learn_tool_profiles([trace])


def _collect_assertion_sources(report: Report) -> list[Finding]:
    """Union of CONFIRMED findings and the linked findings of every
    SUSPECTED hypothesis. Dedup happens inside assertions_from_findings."""
    sources: list[Finding] = list(report.confirmed_findings)
    for h in report.suspected_hypotheses:
        sources.extend(h.linked_findings)
    return sources


def _write_json(path: Path, payload: Any) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)


def _write_jsonl(path: Path, rows: list[Any]) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, sort_keys=True) + "\n")


_TEST_TEMPLATE = '''\
"""Auto-generated regression case test for case_id={case_id}.

Mode: {mode}.

The user must supply an adapter via conftest.py:
  - decision mode:   call_model(messages, tools, params) -> dict
  - full-run mode:   run_graph(initial_input, config, tool_stub) -> WorkflowTrace

This file does not execute any recorded content.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent_forensics.cases.harness import (
    run_decision_case,
    run_full_run_case,
)

CASE_DIR = Path(__file__).parent


def test_case_{case_id}(case_adapter):
    case = json.loads((CASE_DIR / "case.json").read_text())
    if case["mode"] == "decision":
        result = run_decision_case(CASE_DIR, case_adapter)
    else:
        result = run_full_run_case(CASE_DIR, case_adapter)
    assert result.passed, result.render_failures()


def outcome_check(response):
    # TODO: add explicit outcome assertions specific to this case.
    return True
'''


def _render_test_file(cid: str, mode: str) -> str:
    return _TEST_TEMPLATE.format(case_id=cid, mode=mode)


# ------------------------------------------------------------------ export


def export_case(
    run_id,
    store,
    report: Report,
    config: Optional[CaseExportConfig] = None,
    mode: str = "decision",
    step: Optional[str] = None,
    expects: Optional[dict] = None,
    baselines: Optional[list[WorkflowTrace]] = None,
    out_dir: Optional[str] = None,
    no_scrub_confirm: bool = False,
) -> Path:
    cfg = config or CaseExportConfig()
    expects = expects or {}

    if not cfg.scrub_enabled and not no_scrub_confirm:
        raise ValueError(
            "Scrubbing is disabled but confirmation not given. Pass "
            "no_scrub_confirm=True (CLI: --no-scrub --confirm-no-scrub) to "
            "proceed."
        )

    trace = store.load(run_id)
    anchor_override = step or report.anchor_step_id
    anchor = resolve_anchor(trace, anchor_override)
    if anchor is None:
        raise ValueError("Cannot resolve an anchor LLM call for this run.")

    if baselines is None:
        baselines = store.list_successful_baselines(trace.run_id, k=5)

    # ---- frozen inputs per mode ---------------------------------
    if mode == "decision":
        frozen_inputs = {
            "messages": _extract_messages(anchor),
            "model_name": anchor.model_name,
            "provider": anchor.provider,
        }
        bound_tools = _extract_tool_schemas(trace, anchor)
        model_params = {
            "temperature": anchor.temperature,
            "max_tokens": anchor.max_tokens,
            **(anchor.llm_config or {}),
        }
        original_response = anchor.responses
        tool_outputs: list[dict] = []
    elif mode == "full-run":
        frozen_inputs = {"initial_input": trace.input}
        bound_tools = _extract_tool_schemas(trace, anchor)
        model_params = {}
        original_response = trace.final_output
        tool_outputs = [r.__dict__ for r in _tool_records(trace)]
    else:
        raise ValueError(f"Unknown mode: {mode}")

    # ---- assertions ---------------------------------------------
    assertion_sources = _collect_assertion_sources(report)
    gen_assertions = assertions_from_findings(assertion_sources)
    user_assertions = user_assertions_from_flags(
        expect_contains=expects.get("contains"),
        expect_not_contains=expects.get("not_contains"),
        expect_regex=expects.get("regex"),
        expect_json_path=expects.get("json_path"),
        expect_tool=expects.get("tool"),
        expect_no_tool_call=bool(expects.get("no_tool_call")),
    )
    assertions = gen_assertions + user_assertions

    # ---- profiles ----------------------------------------------
    profiles = _learn_profiles_for_case(trace, baselines)

    # ---- scrubbing --------------------------------------------
    scrubber = Scrubber(cfg)
    redacted_frozen = scrubber.scrub(frozen_inputs)
    redacted_tool_outputs = scrubber.scrub(tool_outputs)
    redacted_assertions = scrubber.scrub(assertions)
    redacted_original = scrubber.scrub(original_response)

    cid = _case_id(mode, str(trace.run_id), str(anchor.run_id), redacted_frozen)

    # ---- write ----------------------------------------------
    base = Path(out_dir) if out_dir else Path("cases")
    case_dir = base / cid
    case_dir.mkdir(parents=True, exist_ok=True)

    case_meta = {
        "schema_version": cfg.schema_version,
        "case_id": cid,
        "mode": mode,
        "source_run_id": str(trace.run_id),
        "decision_step_id": str(anchor.run_id),
        "frozen_inputs": redacted_frozen,
        "bound_tools": bound_tools,
        "bound_tools_complete": False,  # recorder gap
        "model_params": model_params,
        "config_fingerprint": {
            "graph_id": compute_graph_id(trace.graph_topology),
            "system_prompt_present": any(
                isinstance(m, dict)
                and (m.get("role") == "system" or m.get("type") == "system")
                for m in _extract_messages(anchor)
            ),
        },
        "original_response": redacted_original,
        "assertions": redacted_assertions,
        "scrub_report": scrubber.report(),
        "scrub_enabled": cfg.scrub_enabled,
        "samples": cfg.samples,
        "pass_rate_threshold": cfg.pass_rate_threshold,
        "notes": [],
    }
    _write_json(case_dir / "case.json", case_meta)

    if mode == "full-run":
        _write_jsonl(case_dir / "tool_outputs.jsonl", redacted_tool_outputs)

    _write_json(case_dir / "source_report.json", report.model_dump(mode="json"))

    profiles_dir = case_dir / "profiles"
    profiles_dir.mkdir(exist_ok=True)
    for name, prof in sorted(profiles.items()):
        if name in bound_tools:
            _write_json(
                profiles_dir / f"{name}.json",
                scrubber.scrub(prof.model_dump(mode="json")),
            )

    test_source = _render_test_file(cid, mode)
    (case_dir / f"test_{cid}.py").write_text(test_source, encoding="utf-8")

    if cfg.scrub_mapping_path:
        mapping_path = Path(cfg.scrub_mapping_path).resolve()
        if mapping_path.parent == case_dir.resolve():
            raise ValueError(
                "Refusing to write scrub mapping inside the case directory. "
                "Choose a path outside."
            )
        scrubber.write_mapping(str(mapping_path))

    return case_dir
