"""JSON-file result store.

The SQLAlchemyStore exists for runs; the harness result set is JSON for now.
Additive tables (injected_faults, fault_results) are ready to implement on
approval — this interface mirrors what those tables would expose.
"""

from __future__ import annotations

import json
from pathlib import Path


class ResultStore:
    def __init__(self, root: str | Path = "faultlab/results"):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def save(self, results_id: str, payload: dict) -> Path:
        path = self.root / f"{results_id}.json"
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True)
        return path

    def load(self, results_id: str) -> dict:
        path = self.root / f"{results_id}.json"
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)

    def list_ids(self) -> list[str]:
        return sorted(p.stem for p in self.root.glob("*.json"))
