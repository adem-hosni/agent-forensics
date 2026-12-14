"""The agent registry: every agent id mapped to its module."""

from __future__ import annotations

AGENT_MODULES: dict[str, str] = {
    "A01_clean_control": "fixtures.agents.a01_clean_control",
    "A02_wrong_tool_selection": "fixtures.agents.a02_wrong_tool_selection",
    "A03_stale_context": "fixtures.agents.a03_stale_context",
    "A04_silent_tool_failure": "fixtures.agents.a04_silent_tool_failure",
    "A05_truncated_response": "fixtures.agents.a05_truncated_response",
    "A06_incorrect_reasoning": "fixtures.agents.a06_incorrect_reasoning",
    "A07_missing_context": "fixtures.agents.a07_missing_context",
    "A08_empty_response_no_tool_call": (
        "fixtures.agents.a08_empty_response_no_tool_call"
    ),
    "A09_repeated_tool_call_loop": "fixtures.agents.a09_repeated_tool_call_loop",
    "A10_repeated_failing_tool_call": (
        "fixtures.agents.a10_repeated_failing_tool_call"
    ),
}

# Display order for `list` / `run all` / `evaluate`.
AGENT_IDS: list[str] = sorted(AGENT_MODULES)

# Negative controls: same graph as a registered agent, no planted fault. They get
# a recorded golden and run through the same determinism tests, but are kept out
# of `evaluate`'s detectable gate (they must simply stay clean).
CONTROL_IDS: list[str] = [
    "A09_repeated_tool_call_loop_control",
    "A10_repeated_failing_tool_call_control",
]

# Every agent id that has a committed golden under fixtures/recordings/.
RECORDED_IDS: list[str] = AGENT_IDS + CONTROL_IDS


def resolve(agent_id: str) -> str:
    if agent_id not in AGENT_MODULES:
        raise KeyError(
            f"unknown agent_id {agent_id!r}; known: {', '.join(AGENT_IDS)}"
        )
    return agent_id
