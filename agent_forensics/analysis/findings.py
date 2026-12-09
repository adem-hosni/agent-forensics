from __future__ import annotations

from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


class FindingStatus(str, Enum):
    CONFIRMED = "CONFIRMED"
    SUSPECTED = "SUSPECTED"
    UNRESOLVED = "UNRESOLVED"
    RULED_OUT = "RULED_OUT"


class Evidence(BaseModel):
    """A reference to one recorded value.

    ``run_id`` identifies the run the value lives in. It may be empty on old
    (schema 1.x) serialized reports, where it means "the report's run".
    ``baseline_run_id`` is set when the value comes from a baseline run.
    ``step_id`` must be the id of a recorded node/tool/LLM call, or empty for
    run-level fields (``final_state``, ``graph_topology``).
    ``locator`` carries a human-readable locator for aggregates or segments
    that are not themselves addressable records.
    """

    step_id: str = ""
    field_path: str = ""
    excerpt: Any = None
    run_id: str = ""
    baseline_run_id: Optional[str] = None
    locator: Optional[str] = None



class Finding(BaseModel):
    rule_id: str
    title: str
    status: FindingStatus
    step_ids: list[str] = Field(default_factory=list)
    field_paths: list[str] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)
    contradicting_evidence: list[Evidence] = Field(default_factory=list)
    how_to_verify: str
    detail: str = ""
    linked_step_ids: list[str] = Field(default_factory=list)


class FindingBundle(BaseModel):
    findings: list[Finding]
    ruled_out: list[Finding]
