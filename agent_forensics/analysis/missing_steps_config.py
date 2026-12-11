from __future__ import annotations

import json
from typing import Iterable

from pydantic import BaseModel, Field


class MissingStepsConfig(BaseModel):
    """Configuration for the missing-step detector.

    ``required`` is a user-declared set of tool names and/or node names that a
    run of this graph must execute at least once. It can be supplied directly
    or loaded from a JSON file keyed by ``graph_id`` (see
    :func:`load_required_steps`).
    """

    required: list[str] = Field(
        default_factory=list,
        description="Tool and/or node names that must execute at least once.",
    )
    min_baselines: int = Field(
        default=3,
        description="Baselines required before baseline_step_missing is "
        "evaluated; below this the rule emits UNRESOLVED stating the count.",
    )


def load_required_steps(path: str) -> dict[str, list[str]]:
    """Load a ``{graph_id: [required, ...]}`` mapping from a JSON file.

    The file is a JSON object keyed by graph id; each value is a list of tool
    and/or node names. This mirrors the ``load_profiles`` file pattern used by
    the other detectors.
    """
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError("required-steps file must be a JSON object")
    out: dict[str, list[str]] = {}
    for graph_id, names in data.items():
        if not isinstance(names, list):
            raise ValueError(f"required steps for {graph_id!r} must be a list")
        out[str(graph_id)] = [str(n) for n in names]
    return out


def save_required_steps(mapping: dict[str, Iterable[str]], path: str) -> None:
    payload = {gid: sorted(names) for gid, names in sorted(mapping.items())}
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)
