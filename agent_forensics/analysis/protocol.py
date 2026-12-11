"""Detector interface.

Detectors are deterministic functions over recorded data. There is no OO base
class because the signatures differ per detector (baselines, profiles, step
anchor). The shared contract, enforced here and in ``analysis/__init__.py``, is:

    fn(trace, *args, store=..., config=...) -> FindingBundle

Every registered detector must also expose a ``DEFAULT_CONFIG`` type/instance so
the report layer can build/threshold it uniformly. ``run_detector`` calls a
detector with the keyword arguments it actually accepts, so the engine no longer
hand-branches per detector.
"""

from __future__ import annotations

import inspect
from typing import Any, Callable, Optional

from ..events import WorkflowTrace
from .findings import FindingBundle

# What every detector returns.
DetectorOutput = FindingBundle

# A detector is a callable matching this shape (positional baselines/profiles
# vary, so the type is loose on purpose).
Detector = Callable[..., FindingBundle]

# Keyword arguments the engine may supply; each detector consumes the subset it
# declares in its signature.
DETECTOR_KWARGS = ("store", "config", "baseline_runs", "node", "step")


def run_detector(
    fn: Detector,
    trace: WorkflowTrace,
    *,
    positional: tuple[Any, ...] = (),
    kwargs: Optional[dict[str, Any]] = None,
) -> FindingBundle:
    """Invoke ``fn`` passing only the kwargs it declares.

    Raises whatever the detector raises so the caller can record a coverage gap
    instead of silently swallowing it.
    """
    kwargs = dict(kwargs or {})
    sig = inspect.signature(fn)
    accepted = {
        name
        for name, p in sig.parameters.items()
        if p.kind in (p.KEYWORD_ONLY, p.POSITIONAL_OR_KEYWORD)
    }
    call_kwargs = {k: v for k, v in kwargs.items() if k in accepted}
    return fn(trace, *positional, **call_kwargs)
