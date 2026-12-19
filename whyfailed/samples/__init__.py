"""Package data shipped inside the wheel: demo sample traces.

The files in ``whyfailed/samples/`` are copies of committed fixtures, generated
by ``examples/generate_examples.py`` (never hand-edited). ``whyfailed demo``
reads them from here so the first run needs no checkout of the repository.
"""

from __future__ import annotations

from importlib.resources import files
from pathlib import Path

# name -> (one-line description, expected finding summary for the list view)
SAMPLES: dict[str, str] = {
    "truncated_tool_call": (
        "truncated tool call: the model hit max_tokens mid-JSON in an issue_refund call "
        "and the agent still completed"
    ),
    "tool_output_drift": (
        "silent tool-output drift: the same tool returned `state` on one call and `status` on the next"
    ),
    "tool_loop": (
        "tool loop: the model called the same tool four times with equivalent arguments and no progress"
    ),
}

SAMPLE_NAMES = tuple(SAMPLES)


def samples_dir() -> Path:
    """Directory holding the bundled sample traces."""
    return Path(str(files("whyfailed").joinpath("samples")))


def sample_path(name: str) -> Path:
    """Path of the bundled sample called ``name`` (``truncated_tool_call`` ...)."""
    if name not in SAMPLES:
        raise KeyError(name)
    return samples_dir() / f"{name}.json"


def sample_names() -> list[str]:
    return list(SAMPLES)


__all__ = ["SAMPLES", "SAMPLE_NAMES", "sample_names", "sample_path", "samples_dir"]
