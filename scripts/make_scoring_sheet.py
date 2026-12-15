"""Build the head-to-head scoring sheet from an export's ``MANIFEST.json``.

Rows: one per exported trace. Columns: identifying labels, then, per competitor
tool, the columns a human fills after running the investigation:

    <tool>_detected            yes | partial | no
    <tool>_named_correct_cause yes | no
    <tool>_false_positive_notes
    <tool>_result_link
manual_time_minutes

Every result column starts empty. Healthy fixtures are included (their
``expected_failure_types`` is empty) so false positives can be recorded.

Usage::

    python -m scripts.make_scoring_sheet out/MANIFEST.json -o scoring_sheet.csv

The CSV is written deterministically (sorted rows, fixed column order, ``\\n``
line endings) so re-running it on the same manifest is byte-identical.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from pathlib import Path

TOOLS = ("phoenix", "braintrust", "langsmith")
BASE_COLUMNS = ("opaque_name", "fixture_id", "expected_failure_types")


def result_columns(tools: tuple[str, ...] = TOOLS) -> list[str]:
    columns: list[str] = []
    for tool in tools:
        columns.extend(
            [
                f"{tool}_detected",
                f"{tool}_named_correct_cause",
                f"{tool}_false_positive_notes",
                f"{tool}_result_link",
            ]
        )
    columns.append("manual_time_minutes")
    return columns


def rows_from_manifest(manifest: dict) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for trace in sorted(manifest.get("traces", []), key=lambda t: t["opaque_name"]):
        row = {
            "opaque_name": trace["opaque_name"],
            "fixture_id": trace.get("fixture_id", ""),
            "expected_failure_types": ";".join(sorted(trace.get("expected_failure_types") or [])),
        }
        for column in result_columns():
            row[column] = ""
        rows.append(row)
    return rows


def render_csv(rows: list[dict[str, str]]) -> str:
    buffer = io.StringIO()
    header = list(BASE_COLUMNS) + result_columns()
    writer = csv.DictWriter(buffer, fieldnames=header, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow(row)
    return buffer.getvalue()


def write_sheet(manifest_path: Path | str, out_path: Path | str) -> list[dict[str, str]]:
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    rows = rows_from_manifest(manifest)
    Path(out_path).write_text(render_csv(rows), encoding="utf-8", newline="")
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write scoring_sheet.csv from MANIFEST.json.")
    parser.add_argument("manifest", help="path to MANIFEST.json")
    parser.add_argument("-o", "--out", default="scoring_sheet.csv")
    args = parser.parse_args(argv)
    path = Path(args.manifest)
    if not path.exists():
        print(f"no such manifest: {path}", file=sys.stderr)
        return 2
    rows = write_sheet(path, args.out)
    print(f"wrote {args.out}: {len(rows)} trace(s) x {len(result_columns()) + len(BASE_COLUMNS)} columns")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
