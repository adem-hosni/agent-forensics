"""Replay recorded trace fixtures through the new detectors.

These fixtures are genuine traces captured with ``LangGraphCapture`` from the
reference agent (one healthy baseline, one run per injected fault). Replaying
them keeps the detector tests on recorded data rather than in-code models, and
guards against evidence paths that only resolve on freshly-built objects.
"""

from __future__ import annotations

import json
from pathlib import Path

from agent_forensics.analysis.behavioral import detect_final_answer_issues
from agent_forensics.analysis.tool_selection import detect_wrong_tool_selection
from agent_forensics.events import WorkflowTrace

FIXTURES = Path(__file__).parent / "fixtures"


def _load(name: str) -> WorkflowTrace:
    data = json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))
    return WorkflowTrace.model_validate(data)


def _rules(bundle) -> set[str]:
    return {f.rule_id for f in bundle.findings}


def test_replay_bad_args_fires_schema_rule():
    b = detect_wrong_tool_selection(_load("toolsel_bad_args"))
    assert "tool_selection.tool_args_violate_schema" in _rules(b)


def test_replay_wrong_choice_fires_mismatch_rule():
    b = detect_wrong_tool_selection(
        _load("toolsel_wrong_choice"), [_load("baseline_healthy")]
    )
    assert "tool_selection.tool_mismatch_vs_baseline" in _rules(b)


def test_replay_behavioral_contradicts_fires():
    b = detect_final_answer_issues(_load("behavioral_contradicts"))
    assert "behavioral.final_answer_contradicts_tool_status" in _rules(b)


def test_replay_behavioral_placeholder_fires():
    b = detect_final_answer_issues(_load("behavioral_placeholder"))
    assert "behavioral.final_answer_unusable" in _rules(b)


def test_replay_healthy_baseline_is_clean():
    """The healthy recorded run must trip neither new detector (must-not-fire),
    even when it is also supplied as its own baseline."""
    healthy = _load("baseline_healthy")
    assert _rules(detect_final_answer_issues(healthy)) == set()
    assert _rules(detect_wrong_tool_selection(healthy, [healthy])) == set()
