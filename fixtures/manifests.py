"""Manifest loading and the expected-vs-actual comparison used by ``evaluate``."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

MANIFEST_DIR = Path(__file__).resolve().parent / "agents" / "manifests"

# Findings every agent shares because of a rule that mis-compares against
# final_state. This set is now empty: the former global false positive
# (``context_checks.state_message_not_in_prompt``) was fixed to compare only the
# messages that predate each prompt, so it stays silent on healthy runs and fires
# only when a real message was dropped. Per-agent ``known_false_positives`` still
# apply on top of this set.
GLOBAL_FALSE_POSITIVES: set[str] = set()


def manifest_path(agent_id: str) -> Path:
    return MANIFEST_DIR / f"{agent_id}.json"


def load_manifest(agent_id: str) -> dict:
    path = manifest_path(agent_id)
    if not path.exists():
        raise FileNotFoundError(f"no manifest for {agent_id!r} at {path}")
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def load_all_manifests() -> dict[str, dict]:
    return {
        p.stem: json.loads(p.read_text(encoding="utf-8"))
        for p in sorted(MANIFEST_DIR.glob("*.json"))
    }


@dataclass
class RuleExpectation:
    rule_id: str
    detector: Optional[str] = None
    step_index: Optional[object] = None  # int for llm steps, "tool" for tool steps
    certainty: Optional[str] = None


@dataclass
class Comparison:
    agent_id: str
    detectable: bool
    expected: list[str]
    actual: list[str]
    missing: list[str]  # expected but not observed
    extra: list[str]  # observed but not expected
    steps_ok: bool

    @property
    def status(self) -> str:
        if self.detectable:
            if not self.missing and not self.extra and self.steps_ok:
                return "match"
            if self.missing:
                return "missed"
            return "unexpected_extra"
        # Not detectable: pass when the detector stayed silent on the cause and
        # any extra findings are documented false positives.
        if not self.actual:
            return "match"
        return "unexpected_extra"


def _step_index_for(finding, llm_order: dict[str, int]) -> object:
    """Return the LLM step index of the finding's first step id, or 'tool'."""
    if not finding.step_ids:
        return None
    sid = finding.step_ids[0]
    if sid in llm_order:
        return llm_order[sid]
    return "tool"


def expected_rule_ids(manifest: dict) -> list[str]:
    return [f["rule_id"] for f in manifest.get("expected_detector_findings", [])]


def compare(manifest: dict, result) -> Comparison:
    """Compare the recorded run's hard findings against the manifest.

    Findings the manifest lists under ``known_false_positives`` are allowed: they
    are reported by a detector but are not the planted cause. They are removed
    from the "extra" set (and from ``actual``) so the table reflects only what
    matters for the comparison; the gap report discusses them explicitly.
    """
    llm_order = {str(c.run_id): i for i, c in enumerate(result.trace.llm_calls)}
    allowed = GLOBAL_FALSE_POSITIVES | {
        fp["rule_id"] for fp in manifest.get("known_false_positives", [])
    }
    hard = [f for f in result.findings if f.rule_id not in allowed]

    actual_rules = sorted({f.rule_id for f in hard})
    expected_rules = sorted(set(expected_rule_ids(manifest)))

    missing = sorted(set(expected_rules) - set(actual_rules))
    extra = sorted(set(actual_rules) - set(expected_rules))

    # Verify step_index for every expected finding that has one.
    steps_ok = True
    # Build a set of observed (rule_id, step_index) pairs.
    observed_pairs = {
        (f.rule_id, _step_index_for(f, llm_order)) for f in hard
    }
    for exp in manifest.get("expected_detector_findings", []):
        if "step_index" not in exp:
            continue
        pair = (exp["rule_id"], exp["step_index"])
        if pair not in observed_pairs:
            steps_ok = False

    return Comparison(
        agent_id=manifest["agent_id"],
        detectable=bool(manifest.get("detectable_by_current_rules")),
        expected=expected_rules,
        actual=actual_rules,
        missing=missing,
        extra=extra,
        steps_ok=steps_ok,
    )
