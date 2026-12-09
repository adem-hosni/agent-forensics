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
    step_id: str
    field_path: str
    excerpt: Any = None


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
