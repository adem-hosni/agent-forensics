"""Part D — scoring sheet and the head-to-head protocol doc."""

from __future__ import annotations

import csv
import io
from pathlib import Path

from exporters import otel_replay as R
from fixtures.canonical.builder import FIXTURES_DIR
from scripts import make_scoring_sheet as M


def _manifest(tmp_path: Path) -> Path:
    R.export_path(FIXTURES_DIR, "otel_genai", tmp_path / "out")
    return tmp_path / "out" / "MANIFEST.json"


def test_sheet_has_one_row_per_trace_and_empty_result_columns(tmp_path):
    sheet = tmp_path / "scoring_sheet.csv"
    rows = M.write_sheet(_manifest(tmp_path), sheet)
    manifest = __import__("json").loads((tmp_path / "out" / "MANIFEST.json").read_text(encoding="utf-8"))
    assert len(rows) == len(manifest["traces"]) == 38
    parsed = list(csv.DictReader(io.StringIO(sheet.read_text(encoding="utf-8"))))
    assert len(parsed) == 38
    header = list(parsed[0].keys())
    assert header[:3] == ["opaque_name", "fixture_id", "expected_failure_types"]
    for tool in M.TOOLS:
        assert f"{tool}_detected" in header
        assert f"{tool}_named_correct_cause" in header
        assert f"{tool}_false_positive_notes" in header
        assert f"{tool}_result_link" in header
    assert header[-1] == "manual_time_minutes"
    for row in parsed:
        for column in header[3:]:
            assert row[column] == ""


def test_healthy_fixtures_are_in_the_sheet_with_empty_expectations(tmp_path):
    sheet = tmp_path / "scoring_sheet.csv"
    M.write_sheet(_manifest(tmp_path), sheet)
    rows = list(csv.DictReader(io.StringIO(sheet.read_text(encoding="utf-8"))))
    healthy = [r for r in rows if r["fixture_id"].startswith("healthy/")]
    assert len(healthy) == 5
    assert all(r["expected_failure_types"] == "" for r in healthy)
    failures = [r for r in rows if r["expected_failure_types"]]
    assert failures


def test_sheet_is_deterministic(tmp_path):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    manifest = _manifest(tmp_path)
    M.write_sheet(manifest, a)
    M.write_sheet(manifest, b)
    assert a.read_bytes() == b.read_bytes()


def test_profile_filter_keeps_only_that_profile(tmp_path):
    both = tmp_path / "out"
    for profile in R.PROFILES:
        R.export_path(FIXTURES_DIR, profile, both / profile)
    # A merged view of two profiles, tagged per trace, keeps only the asked one.
    merged = {
        "traces": [
            {**t, "profile": profile}
            for profile in R.PROFILES
            for t in M.load_manifest(both / profile)["traces"]
        ]
    }
    kept = M.rows_from_manifest(merged, profile="openinference")
    assert len(kept) == 38
    assert M.rows_from_manifest(merged, profile="OPENINFERENCE") == kept
    assert len(M.rows_from_manifest(merged, profile="otel_genai")) == 38


def test_since_filter_matches_fixture_id_substring(tmp_path):
    manifest = _manifest(tmp_path)
    rows = M.write_sheet(manifest, tmp_path / "loop.csv", since="loop")
    assert rows and all("loop" in r["fixture_id"].lower() for r in rows)
    assert "loop/loop_identical" in {r["fixture_id"] for r in rows}
    healthy = M.write_sheet(manifest, tmp_path / "healthy.csv", since="healthy/")
    assert healthy and all(r["expected_failure_types"] == "" for r in healthy)
    assert M.write_sheet(manifest, tmp_path / "none.csv", since="no-such-text") == []


def test_directory_of_profile_exports_is_accepted(tmp_path):
    both = tmp_path / "out"
    for profile in R.PROFILES:
        R.export_path(FIXTURES_DIR, profile, both / profile)
    rows = M.write_sheet(both, tmp_path / "all.csv")
    assert len(rows) == 2 * 38  # both profiles


def test_cli_accepts_the_filters(tmp_path):
    manifest = _manifest(tmp_path)
    out = tmp_path / "sheet.csv"
    code = M.main([str(manifest), "-o", str(out), "--since", "truncation"])
    assert code == 0 and out.exists()
    parsed = list(csv.DictReader(io.StringIO(out.read_text(encoding="utf-8"))))
    assert parsed and all("truncation" in r["fixture_id"].lower() for r in parsed)
    assert M.main([str(tmp_path / "missing.json")]) == 2


def test_protocol_doc_exists_and_follows_the_scoring_rule():
    doc = Path(__file__).resolve().parents[1] / "docs" / "head_to_head_protocol.md"
    text = doc.read_text(encoding="utf-8")
    assert len(text.splitlines()) < 60
    assert "score from tool output only" in text.lower()
    for tool in M.TOOLS:
        assert tool in text
    assert "TODO" in text  # vendor-specific steps are placeholders
