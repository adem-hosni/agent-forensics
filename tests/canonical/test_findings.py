"""Phase 2 — finding model, shared status function, causal chains and ranking."""

from __future__ import annotations

import pytest

from agent_forensics.canonical.findings import (
    Candidate,
    EvidenceItem,
    Severity,
    Status,
    derive_status,
    excerpt,
    link_causal_chains,
    make_finding,
    rank_findings,
)


def _ev(step: str = "s1") -> EvidenceItem:
    return EvidenceItem(step_id=step, field_path="llm_call.parsed_output", excerpt="x")


# ---------------------------------------------------------------- status rules


def test_confirmed_requires_raw_evidence_and_no_contradiction():
    assert (
        derive_status(evidence=[_ev()], primary_capture_level="raw") == Status.CONFIRMED
    )


@pytest.mark.parametrize("level", ["parsed_only", "partial", None])
def test_non_raw_evidence_is_suspected(level):
    assert derive_status(evidence=[_ev()], primary_capture_level=level) == Status.SUSPECTED


def test_contradicting_evidence_downgrades_to_suspected():
    assert (
        derive_status(
            evidence=[_ev()],
            contradicting_evidence=[_ev("s2")],
            primary_capture_level="raw",
        )
        == Status.SUSPECTED
    )


def test_heuristic_rule_never_confirms():
    assert (
        derive_status(evidence=[_ev()], primary_capture_level="raw", heuristic=True)
        == Status.SUSPECTED
    )


def test_no_evidence_is_unresolved():
    assert derive_status(evidence=[]) == Status.UNRESOLVED


# ---------------------------------------------------------------- finding model


def test_make_finding_sets_deterministic_id_and_sorted_missing_data():
    cand = Candidate(
        detector="truncation",
        failure_type="truncation",
        title="t",
        explanation="e",
        evidence=[_ev()],
        missing_data=["b.field", "a.field", "a.field"],
        step_ids=["s1"],
    )
    a = make_finding(cand, "raw")
    b = make_finding(cand, "raw")
    assert a.id == b.id
    assert a.missing_data == ["a.field", "b.field"]
    assert a.status == Status.CONFIRMED


def test_excerpt_is_capped_and_marks_truncation():
    text = excerpt("x" * 1000)
    assert len(text) <= 300
    assert text.endswith("…[truncated]")
    assert excerpt({"a": 1}) == '{"a": 1}'


def test_finding_ids_differ_by_step():
    base = dict(detector="loop", failure_type="loop", title="t", explanation="e", evidence=[_ev()])
    a = make_finding(Candidate(**base, step_ids=["s1"]), "raw")
    b = make_finding(Candidate(**base, step_ids=["s2"]), "raw")
    assert a.id != b.id


# ---------------------------------------------------------------- chains + ranking


def _finding(failure_type: str, step: str, severity=Severity.HIGH, caused_by=None):
    return make_finding(
        Candidate(
            detector=failure_type,
            failure_type=failure_type,
            title=failure_type,
            explanation="x",
            evidence=[_ev(step)],
            severity=severity,
            step_ids=[step],
            caused_by=caused_by,
        ),
        "raw",
    ).model_copy(update={"id": f"{failure_type}:{step}"})


def test_truncation_is_root_of_invalid_args_at_same_step():
    trunc = _finding("truncation", "s2")
    invalid = _finding("invalid_tool_args", "s2")
    link_causal_chains([trunc, invalid], {"s2": 2})
    assert invalid.caused_by == trunc.id
    assert trunc.caused_by is None


def test_empty_tool_output_is_root_of_loop_starting_after_it():
    empty = _finding("empty_tool_output", "t1")
    loop = _finding("loop", "t2")
    link_causal_chains([empty, loop], {"t1": 1, "t2": 4})
    assert loop.caused_by == empty.id


def test_drift_is_root_of_invalid_args_and_loop_after_it():
    drift = _finding("tool_output_drift", "t2")
    invalid = _finding("invalid_tool_args", "c4")
    loop = _finding("loop", "t5")
    link_causal_chains([drift, invalid, loop], {"t2": 2, "c4": 4, "t5": 5})
    assert invalid.caused_by == drift.id
    assert loop.caused_by == drift.id


def test_chain_does_not_link_backwards():
    loop = _finding("loop", "t1")
    drift = _finding("tool_output_drift", "t2")
    link_causal_chains([loop, drift], {"t1": 1, "t2": 2})
    assert loop.caused_by is None


def test_ranking_puts_roots_first_then_severity_status_step():
    drift = _finding("tool_output_drift", "t2", Severity.HIGH)
    invalid = _finding("invalid_tool_args", "c4", Severity.HIGH)
    link_causal_chains([drift, invalid], {"t2": 2, "c4": 4})
    independent = _finding("empty_response", "c0", Severity.HIGH)
    order = rank_findings([drift, invalid, independent], {"t2": 2, "c4": 4, "c0": 0})
    # Drift is a root (it explains invalid_tool_args); the independent finding
    # is a root too. A chain root ranks before other roots, the downstream
    # finding last.
    assert order[-1].failure_type == "invalid_tool_args"
    assert {order[0].failure_type, order[1].failure_type} == {
        "tool_output_drift",
        "empty_response",
    }


def test_ranking_severity_and_status_order_for_roots():
    high = _finding("truncation", "s5", Severity.HIGH)
    low_confirmed = make_finding(
        Candidate(
            detector="empty_response",
            failure_type="empty_response",
            title="t",
            explanation="x",
            evidence=[_ev("s9")],
            severity=Severity.LOW,
            step_ids=["s9"],
        ),
        "raw",
    )
    low_confirmed.id = "empty_response:s9"
    indexed = {high.primary_step_id(): 5, low_confirmed.primary_step_id(): 9}
    order = rank_findings([low_confirmed, high], indexed)
    assert [f.failure_type for f in order] == ["truncation", "empty_response"]


def test_ranking_step_index_breaks_ties():
    a = make_finding(
        Candidate(
            detector="empty_response",
            failure_type="empty_response",
            title="t",
            explanation="x",
            evidence=[_ev("s1")],
            severity=Severity.MEDIUM,
            step_ids=["s1"],
            heuristic=True,
        ),
        "raw",
    )
    a.id = "x:s1"
    b = make_finding(
        Candidate(
            detector="empty_response",
            failure_type="empty_response",
            title="t",
            explanation="x",
            evidence=[_ev("s3")],
            severity=Severity.MEDIUM,
            step_ids=["s3"],
            heuristic=True,
        ),
        "raw",
    )
    b.id = "y:s3"
    later = _finding("empty_response", "s7", Severity.MEDIUM).model_copy(
        update={"id": "z:s7", "status": Status.SUSPECTED}
    )
    order = rank_findings([later, b, a], {"s1": 1, "s3": 3, "s7": 7})
    assert order[-1].id == "z:s7"
    assert [f.primary_step_id() for f in order[:2]] == ["s1", "s3"]
