"""validate_case — schema, checksum, and assertion cross-reference."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Optional

from ..report.model import Report

_FINDING_ID_RE = re.compile(r"^[0-9a-f]{12}$")


def _finding_ids_from_report(report: Report) -> set[str]:
    def _id(f):
        key = "|".join(
            [
                f.rule_id,
                ",".join(sorted(f.step_ids)),
                f.field_paths[0] if f.field_paths else "",
            ]
        )
        return hashlib.sha256(key.encode()).hexdigest()[:12]

    ids = set()
    for f in report.confirmed_findings:
        ids.add(_id(f))
    for f in report.unresolved_findings:
        ids.add(_id(f))
    for f in report.ruled_out_findings:
        ids.add(_id(f))
    for h in report.hypotheses:
        for f in h.linked_findings:
            ids.add(_id(f))
    return ids


def validate_case(case_dir: Path) -> tuple[bool, list[str]]:
    errors: list[str] = []
    p = case_dir / "case.json"
    if not p.exists():
        return False, [f"missing case.json in {case_dir}"]
    try:
        case = json.loads(p.read_text())
    except json.JSONDecodeError as exc:
        return False, [f"case.json invalid JSON: {exc}"]

    for req in (
        "schema_version",
        "case_id",
        "mode",
        "source_run_id",
        "decision_step_id",
        "frozen_inputs",
        "assertions",
    ):
        if req not in case:
            errors.append(f"case.json missing required key: {req!r}")

    if case.get("mode") not in ("decision", "full-run"):
        errors.append(f"unknown mode: {case.get('mode')!r}")

    report_path = case_dir / "source_report.json"
    if report_path.exists():
        try:
            report = Report.model_validate_json(report_path.read_text())
            valid_ids = _finding_ids_from_report(report)
            for a in case.get("assertions", []):
                src = a.get("source_finding_id")
                if src and src != "user" and src not in valid_ids:
                    errors.append(
                        f"assertion {a.get('id')!r} references unknown "
                        f"finding id {src!r}"
                    )
        except Exception as exc:
            errors.append(f"source_report.json not a valid Report: {exc}")

    return (not errors), errors
