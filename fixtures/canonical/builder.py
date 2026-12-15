"""Builders for hand-authored canonical traces used by tests and fixtures.

A trace is built with fluent helpers so every fixture file can show exactly the
step it needs (a truncated OpenAI block, a Gemini blocked prompt, ...). The
output is always valid canonical JSON: ids follow the recorder exporter
convention (``call-N`` / ``tool-N`` / ``state-N`` / ``error-N``) and indexes are
assigned in insertion order.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

from agent_forensics.canonical.recorder_export import export_recorder_trace
from agent_forensics.canonical.schema import (
    CanonicalToolCall,
    ErrorStep,
    LLMOutput,
    LLMRequest,
    LLMStep,
    LLMStreamInfo,
    LLMUsage,
    Message,
    RunInfo,
    StateTransitionStep,
    Step,
    ToolDefinition,
    ToolStep,
    Trace,
)

FIXTURES_DIR = Path(__file__).resolve().parents[2] / "fixtures" / "canonical"

PROVIDER_MODELS = {
    "openai": "gpt-4o",
    "anthropic": "claude-3-5-sonnet",
    "gemini": "gemini-1.5-pro",
    "mistral": "mistral-large-latest",
    "ollama": "llama3.1",
    "other": "unknown-model",
}

TOOL_SCHEMAS: dict[str, dict] = {
    "get_order": {
        "type": "object",
        "properties": {"order_id": {"type": "string"}},
        "required": ["order_id"],
        "additionalProperties": False,
    },
    "issue_refund": {
        "type": "object",
        "properties": {
            "order_id": {"type": "string"},
            "amount": {"type": "number"},
        },
        "required": ["order_id", "amount"],
        "additionalProperties": False,
    },
    "search": {
        "type": "object",
        "properties": {"query": {"type": "string"}},
        "required": ["query"],
        "additionalProperties": False,
    },
}


class TraceBuilder:
    def __init__(self, run_id: str = "run-1", provider: str = "openai",
                 tools: Optional[list[str]] = None):
        self.run_id = run_id
        self.provider = provider
        self.tools = list(TOOL_SCHEMAS if tools is None else tools)
        self.steps: list[Step] = []
        self._calls = 0
        self._tool_steps = 0
        self._states = 0
        self._errors = 0
        self.recursion_error: Optional[str] = None
        self.final_output: Any = {"answer": "ok"}
        self.import_warnings: list[str] = []
        self.missing_data_hints: list[str] = []

    # -- helpers ---------------------------------------------------------
    def _definitions(self) -> list[ToolDefinition]:
        return [
            ToolDefinition(name=n, parameters_schema=TOOL_SCHEMAS.get(n))
            for n in self.tools
        ]

    def _append(self, step: Step) -> Step:
        step.index = len(self.steps)
        self.steps.append(step)
        return step

    # -- LLM -------------------------------------------------------------
    def llm(
        self,
        text: str = "",
        tool_calls: Optional[list[CanonicalToolCall]] = None,
        *,
        finish_reason: Optional[str] = "stop",
        block_reason: Optional[str] = None,
        capture_level: str = "raw",
        raw_response: Optional[dict] = None,
        usage: Optional[tuple[int, int]] = None,
        model: Optional[str] = None,
        provider: Optional[str] = None,
        messages: Optional[list[Message]] = None,
        stream: Optional[LLMStreamInfo] = None,
        tools: Optional[list[str]] = None,
    ) -> Step:
        provider = provider or self.provider
        step_id = f"call-{self._calls}"
        self._calls += 1
        body = raw_response
        if body is None and capture_level == "raw":
            body = {
                "provider": provider,
                "content": text,
                "tool_calls": [
                    {"id": c.call_id, "name": c.name, "arguments": c.raw_arguments}
                    for c in (tool_calls or [])
                ],
                "finish_reason": finish_reason,
            }
            if block_reason:
                body["promptFeedback"] = {"blockReason": block_reason}
        tool_defs = self._definitions()
        if tools is not None:
            tool_defs = [d for d in tool_defs if d.name in tools]
        llm = LLMStep(
            provider=provider if provider != "other" else "other",
            model=model or PROVIDER_MODELS.get(provider, "unknown-model"),
            request=LLMRequest(
                messages=messages or [Message(role="user", content="do the task")],
                tools=tool_defs,
                params={"max_tokens": 512},
            ),
            raw_response=body,
            parsed_output=LLMOutput(text=text, tool_calls=list(tool_calls or [])),
            finish_reason_raw=finish_reason,
            block_reason_raw=block_reason,
            usage=LLMUsage(
                input_tokens=usage[0] if usage else 100,
                output_tokens=usage[1] if usage else 20,
                total_tokens=(usage[0] + usage[1]) if usage else 120,
            ),
            stream=stream,
        )
        return self._append(
            Step(step_id=step_id, index=0, type="llm_call",
                 capture_level=capture_level, llm_call=llm, node="agent")  # type: ignore[arg-type]
        )

    def call(
        self,
        name: str,
        args: Any,
        call_id: Optional[str] = None,
        *,
        raw: Optional[str] = None,
        parse_error: Optional[str] = None,
    ) -> CanonicalToolCall:
        return CanonicalToolCall(
            call_id=call_id,
            name=name,
            raw_arguments=raw if raw is not None else json.dumps(args, sort_keys=True),
            parsed_arguments=args if parse_error is None else None,
            parse_error=parse_error,
        )

    # -- tool ------------------------------------------------------------
    def tool(
        self,
        name: str,
        output: Any,
        *,
        call_id: Optional[str] = None,
        arguments: Any = None,
        error: Optional[str] = None,
        capture_level: str = "raw",
    ) -> Step:
        step_id = f"tool-{self._tool_steps}"
        self._tool_steps += 1
        return self._append(
            Step(
                step_id=step_id,
                index=0,
                type="tool_call",
                capture_level=capture_level,  # type: ignore[arg-type]
                tool_call=ToolStep(
                    name=name,
                    call_id=call_id,
                    arguments=arguments if arguments is not None else {},
                    raw_output=output,
                    error=error,
                    duration_ms=12.0,
                ),
                node="tools",
            )
        )

    # -- state -----------------------------------------------------------
    def state(self, before: Optional[str], after: str, changed: list[str]) -> Step:
        step_id = f"state-{self._states}"
        self._states += 1
        return self._append(
            Step(
                step_id=step_id,
                index=0,
                type="state_transition",
                capture_level="raw",
                state_transition=StateTransitionStep(
                    state_before_hash=before,
                    state_after_hash=after,
                    changed_keys=changed,
                ),
            )
        )

    def error(self, error_type: str, message: str) -> Step:
        step_id = f"error-{self._errors}"
        self._errors += 1
        return self._append(
            Step(
                step_id=step_id,
                index=0,
                type="error",
                capture_level="raw",
                error=ErrorStep(error_type=error_type, message=message),
            )
        )

    def build(self) -> Trace:
        return Trace(
            run_id=self.run_id,
            framework="other",
            source="recorder",
            steps=self.steps,
            run_info=RunInfo(
                outcome="failed" if self.recursion_error else "completed",
                final_output=self.final_output,
                recursion_error=self.recursion_error,
            ),
            import_warnings=self.import_warnings,
            missing_data_hints=self.missing_data_hints,
        )


# ------------------------------------------------------------------ loaders


def load_fixture_trace(directory: Path | str) -> Trace:
    directory = Path(directory)
    return Trace.model_validate(json.loads((directory / "trace.json").read_text(encoding="utf-8")))


def load_fixture_expected(directory: Path | str) -> dict:
    directory = Path(directory)
    return json.loads((directory / "expected.json").read_text(encoding="utf-8"))


def export_recording(name: str) -> Trace:
    """Export one committed recorder golden (``fixtures/recordings/<name>``)."""
    base = Path(__file__).resolve().parents[2] / "fixtures" / "recordings" / name / "run.json"
    return export_recorder_trace(json.loads(base.read_text(encoding="utf-8")))


__all__ = [
    "FIXTURES_DIR",
    "PROVIDER_MODELS",
    "TOOL_SCHEMAS",
    "TraceBuilder",
    "export_recording",
    "load_fixture_expected",
    "load_fixture_trace",
]
