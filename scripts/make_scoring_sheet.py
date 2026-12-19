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
    python -m scripts.make_scoring_sheet out/MANIFEST.json -o sheet.csv \
        --profile otel_genai --since loop      # filter rows
    python -m scripts.make_scoring_sheet out -o sheet.csv   # directory holding
        # profile sub-dirs with their own MANIFEST.json (``--all-profiles``)

Filters (row selection only, the columns never change):

* ``--profile`` keeps traces of that profile. A manifest already names one
  profile, so the flag is only a guard unless the manifest is mixed or a
  directory of manifests is read.
* ``--since <text or date>`` keeps traces whose ``fixture_id`` or ``run_id``
  contains the given text (case-insensitive), so "everything from the loop
  fixtures on" works as a simple substring filter.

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


def _manifest_traces(manifest: dict) -> list[dict]:
    """Traces of one manifest; when the manifest is a directory listing of
    profile sub-manifests (``{"profiles": {"otel_genai": {...}, ...}}``) the
    named profile section is returned, else every trace in order."""
    if "traces" in manifest:
        return list(manifest.get("traces", []))
    out: list[dict] = []
    for section in manifest.get("profiles", {}).values():
        out.extend(section.get("traces", []))
    return out


def _keep(trace: dict, profile: str, since: str) -> bool:
    if profile and (trace.get("profile") or "").lower() != profile.lower():
        return False
    if since:
        needle = since.lower()
        hay = f"{trace.get('fixture_id', '')}\n{trace.get('run_id', '')}".lower()
        if needle not in hay:
            return False
    return True


def rows_from_manifest(
    manifest: dict, profile: str = "", since: str = ""
) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    traces = [t for t in _manifest_traces(manifest) if _keep(t, profile, since)]
    for trace in sorted(traces, key=lambda t: t["opaque_name"]):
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


def load_manifest(path: Path | str) -> dict:
    """One MANIFEST.json, or a directory of profile exports.

    A directory is accepted when it contains ``<profile>/MANIFEST.json``
    sub-directories (the layout ``exporters.otel_replay --all-profiles``
    writes) or a ``MANIFEST.json`` at its root.
    """
    path = Path(path)
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    profiles: dict[str, dict] = {}
    for sub in sorted(path.glob("*/MANIFEST.json")):
        profiles[sub.parent.name] = json.loads(sub.read_text(encoding="utf-8"))
    if not profiles and (path / "MANIFEST.json").exists():
        return json.loads((path / "MANIFEST.json").read_text(encoding="utf-8"))
    if not profiles:
        raise FileNotFoundError(f"no MANIFEST.json under {path}")
    return {"profiles": profiles}


def write_sheet(
    manifest_path: Path | str,
    out_path: Path | str,
    *,
    profile: str = "",
    since: str = "",
) -> list[dict[str, str]]:
    manifest = load_manifest(manifest_path)
    rows = rows_from_manifest(manifest, profile=profile, since=since)
    Path(out_path).write_text(render_csv(rows), encoding="utf-8", newline="")
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write scoring_sheet.csv from MANIFEST.json.")
    parser.add_argument(
        "manifest",
        help="path to MANIFEST.json, or a directory of <profile>/MANIFEST.json exports",
    )
    parser.add_argument("-o", "--out", default="scoring_sheet.csv")
    parser.add_argument(
        "--profile",
        default="",
        help="keep only traces exported under this profile (otel_genai|openinference)",
    )
    parser.add_argument(
        "--since",
        default="",
        help="keep only traces whose fixture_id or run_id contains this text",
    )
    args = parser.parse_args(argv)
    path = Path(args.manifest)
    if not path.exists():
        print(f"no such manifest: {path}", file=sys.stderr)
        return 2
    try:
        rows = write_sheet(path, args.out, profile=args.profile, since=args.since)
    except (OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(f"wrote {args.out}: {len(rows)} trace(s) x {len(result_columns()) + len(BASE_COLUMNS)} columns")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
