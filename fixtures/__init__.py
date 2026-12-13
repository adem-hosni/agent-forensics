"""Deliberately broken agents used as regression fixtures and demo material.

Each agent under :mod:`fixtures.agents` plants exactly one root cause that is
known with certainty (see its ``manifest.py``). The suite runs the whole
forensics pipeline — record, detect, rank — and reports what the deterministic
detectors do and do not find.

Entry point::

    python -m fixtures.agents list
    python -m fixtures.agents run all
    python -m fixtures.agents evaluate

Ground truth lives in one place per agent (``manifest.py``); the recorded
golden traces live in ``fixtures/recordings/<agent_id>/run.json``.
"""
