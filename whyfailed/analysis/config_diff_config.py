from __future__ import annotations

from pydantic import BaseModel, Field


class ConfigDiffConfig(BaseModel):
    baseline_k: int = Field(
        default=5,
        description="Default number of most-recent successful baseline runs to use "
        "when the caller supplies none.",
    )
    min_runs_for_temporal: int = Field(
        default=10,
        description="Minimum (baselines + failing) before computing first-seen / "
        "before-after failure-rate correlation.",
    )
    small_sample_threshold: int = Field(
        default=5,
        description="Below this, emit a small-sample warning on temporal correlation.",
    )
    max_diff_chars: int = Field(
        default=2000,
        description="Truncation limit for a unified-diff excerpt on a changed prompt.",
    )
    env_allowlist: tuple[str, ...] = Field(
        default_factory=tuple,
        description="Environment variable names permitted for comparison. Values are "
        "never printed; only their hashes. Not used today (env not recorded).",
    )
    compare_rendered_prompts: bool = Field(
        default=False,
        description="If True, hash the fully rendered conversation. Defaults to False "
        "because rendered text differs on every run; only the system prompt is "
        "compared in the default configuration.",
    )
