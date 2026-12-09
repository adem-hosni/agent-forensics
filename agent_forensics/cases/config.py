from __future__ import annotations
from pydantic import BaseModel, Field


class CaseExportConfig(BaseModel):
    schema_version: str = "1.0.0"
    samples: int = Field(default=1, ge=1)
    pass_rate_threshold: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="Fraction of samples that must pass for the case test to "
        "be considered green.",
    )
    max_excerpt_chars: int = Field(
        default=400,
        description="Truncate strings kept in case metadata (not the full prompt "
        "or tool output — those are preserved).",
    )
    scrub_enabled: bool = Field(
        default=True,
        description="Redact secrets and configured patterns before writing the case.",
    )
    scrub_patterns: dict[str, str] = Field(
        default_factory=lambda: {
            "secret": r"(?i)(api[-_]?key|token|secret|password|authorization|bearer|credential)",
            "email": r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
            "phone": r"\+?\d[\d\s().-]{7,}\d",
            "uuid": r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}",
        },
        description="Category name → regex. Applied in order; first match wins "
        "for a given value so placeholders stay stable across calls.",
    )
    scrub_mapping_path: str | None = Field(
        default=None,
        description="If set and scrub_enabled=True, write a stable placeholder→raw "
        "mapping here. Written OUTSIDE the case directory by default; "
        "the CLI refuses to write inside the case dir.",
    )
