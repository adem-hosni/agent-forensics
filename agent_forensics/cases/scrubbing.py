"""Stable, category-aware redaction with reversible placeholders."""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from typing import Any, Optional

from .config import CaseExportConfig


class Scrubber:
    def __init__(self, cfg: CaseExportConfig):
        self.cfg = cfg
        self._patterns = [
            (cat, re.compile(pat)) for cat, pat in cfg.scrub_patterns.items()
        ]
        self._map: dict[tuple[str, str], str] = {}
        self._counts: dict[str, int] = defaultdict(int)
        self._reverse: dict[str, str] = {}

    def _placeholder(self, category: str, raw: str) -> str:
        key = (category, raw)
        if key in self._map:
            return self._map[key]
        h = hashlib.sha256(f"{category}:{raw}".encode("utf-8")).hexdigest()[:8]
        ph = f"[REDACTED_{h}]"
        self._map[key] = ph
        self._reverse[ph] = raw
        self._counts[category] += 1
        return ph

    def _scrub_str(self, s: str) -> str:
        if not s:
            return s
        out = s
        for cat, pat in self._patterns:
            out = pat.sub(lambda m: self._placeholder(cat, m.group(0)), out)
        return out

    def scrub(self, obj: Any) -> Any:
        if not self.cfg.scrub_enabled:
            return obj
        if isinstance(obj, str):
            return self._scrub_str(obj)
        if isinstance(obj, dict):
            return {k: self.scrub(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [self.scrub(v) for v in obj]
        return obj

    def report(self) -> dict[str, int]:
        return dict(sorted(self._counts.items()))

    def mapping(self) -> dict[str, str]:
        return dict(sorted(self._reverse.items()))

    def write_mapping(self, path: str) -> None:
        payload = {
            "version": self.cfg.schema_version,
            "placeholder_to_raw": self.mapping(),
        }
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True)
