"""Recording harness: run one agent through the recorder and persist or freeze it.

:func:`run_agent` is the single entry point used by the CLI, the gap-analysis
script and the tests. It records the agent with the repo's own recorder
(``agent_forensics.capture.LangGraphCapture``), the same mechanism every example
uses, then returns the recorded :class:`WorkflowTrace` plus the per-detector
findings.

It also freezes a normalised copy to ``<out_dir>/run.json`` when asked; the golden
fixtures live under ``fixtures/recordings/<agent_id>/``.
"""

from __future__ import annotations

import importlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from agent_forensics.events import WorkflowTrace

from fixtures.detector_scan import hard_findings, run_all_detectors
from fixtures.determinism import normalize_trace
from fixtures.fake_model import ScriptedChatModel

RECORDINGS_DIR = Path(__file__).resolve().parent / "recordings"

# LangGraph's default recursion limit (25) is too low for the 12-step loop
# fixture (12 agent turns + 12 tool turns); the loop stops on its own step cap.
RECURSION_LIMIT = 100


@dataclass
class RunResult:
    agent_id: str
    trace: WorkflowTrace
    model: ScriptedChatModel
    trace_dict: dict  # raw to_dict()
    normalized: dict  # normalised for golden comparison
    bundles: dict[str, Any] = field(default_factory=dict)

    @property
    def findings(self) -> list:
        """CONFIRMED or SUSPECTED findings across every detector."""
        return hard_findings(self.bundles)

    def rule_ids(self) -> list[str]:
        return sorted({f.rule_id for f in self.findings})


def _agent_module(agent_id: str):
    from fixtures.agents.registry import AGENT_MODULES

    mod_name = AGENT_MODULES.get(agent_id)
    if mod_name is None and _is_control(agent_id):
        mod_name = AGENT_MODULES[agent_id[: -len("_control")]]
    if mod_name is None:
        raise KeyError(
            f"unknown agent_id {agent_id!r}; known: {sorted(AGENT_MODULES)}"
        )
    return importlib.import_module(mod_name)


def _is_control(agent_id: str) -> bool:
    """True when ``agent_id`` selects a control variant of a registered agent."""
    from fixtures.agents.registry import AGENT_MODULES

    if agent_id.endswith("_control") and agent_id not in AGENT_MODULES:
        return agent_id[: -len("_control")] in AGENT_MODULES
    return False


def run_agent(
    agent_id: str,
    live: bool = False,
    *,
    baselines: Optional[list[WorkflowTrace]] = None,
    out_dir: Optional[str | Path] = None,
) -> RunResult:
    """Record one agent and return its trace, findings and normalised copy.

    A ``<agent_id>_control`` name records the agent's control variant (its
    ``make_components(control=True)``); see :func:`_is_control`.
    """
    from agent_forensics import LangGraphCapture

    module = _agent_module(agent_id)
    if _is_control(agent_id):
        graph, model, tools, state = module.make_components(
            live=live, control=True
        )
    else:
        graph, model, tools, state = module.make_components(live=live)

    # Agents whose planted cause needs baselines (e.g. tool drift) expose a
    # ``record_baselines`` helper; record them unless the caller supplied some.
    if baselines is None and hasattr(module, "record_baselines"):
        baselines = module.record_baselines()

    thread_id = f"fixture-{agent_id}"
    config = {"configurable": {"thread_id": thread_id}}
    capture = LangGraphCapture(
        graph,
        checkpointer_config=config,
        bound_tools=tools,
    )
    invoke_config = {**config, "recursion_limit": RECURSION_LIMIT}
    trace = capture.invoke(state, config=invoke_config)

    bundles = run_all_detectors(trace, baselines)
    trace_dict = capture.to_dict()
    result = RunResult(
        agent_id=agent_id,
        trace=trace,
        model=model,
        trace_dict=trace_dict,
        normalized=normalize_trace(trace_dict),
        bundles=bundles,
    )
    if out_dir is not None:
        _freeze(result, Path(out_dir))
    return result


def _freeze(result: RunResult, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "run.json", "w", encoding="utf-8") as fh:
        json.dump(result.normalized, fh, indent=2, sort_keys=True)
        fh.write("\n")


def freeze_all(out_root: Path = RECORDINGS_DIR) -> list[Path]:
    """Record every registered agent and control, write golden ``run.json``."""
    from fixtures.agents.registry import RECORDED_IDS

    paths: list[Path] = []
    for agent_id in RECORDED_IDS:
        dest = out_root / agent_id
        run_agent(agent_id, out_dir=dest)
        paths.append(dest / "run.json")
    return paths
