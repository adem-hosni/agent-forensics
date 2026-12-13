"""A deterministic, scriptable chat model for the fixtures suite.

Each call to the model consumes the next entry of ``script``. An entry is one
of:

* ``AIMessage`` — returned as-is (tool calls, text, usage metadata, finish
  reason all come from the message). This is the common case.
* a *spec* dict — used for the failure shapes the detector rules care about:

    {"kind": "length_truncated_tool_call",
     "content": "Issuing the refund.",
     "tool_name": "issue_refund",
     "raw_arguments": "{\\"order_id\\": \\"O-9001\\", \\"amount\\": 12",  # cut off
     "id": "call-3"}

  which produces an ``AIMessage`` whose ``tool_calls`` is empty and whose
  ``invalid_tool_calls`` carries the truncated raw argument string, with
  ``finish_reason="length"`` and ``output_tokens`` equal to ``max_tokens`` — the
  exact shape a provider emits when a tool call is cut off at the token limit.

* ``{"kind": "empty"}`` — an empty assistant message (no text, no tool calls).

The model refuses to guess: calling it more times than the script has entries
raises :class:`ScriptExhausted` so a test can prove every scripted response was
consumed (a leftover script is also reported, see :meth:`remaining`).

Determinism
-----------
The only non-deterministic inputs to a run are timestamps and the ``run_id``
UUIDs; those are normalised by :mod:`fixtures.determinism`. Everything the model
returns is fixed here, so the same script yields a byte-identical recording
apart from those fields.
"""

from __future__ import annotations

from typing import Any, List, Optional, Union

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import PrivateAttr


class ScriptExhausted(RuntimeError):
    """Raised when the model is called more times than the script allows."""


ScriptEntry = Union[AIMessage, dict]


def _truncated_tool_call_message(spec: dict) -> AIMessage:
    tool_name = spec["tool_name"]
    raw = spec["raw_arguments"]
    call_id = spec.get("id", "call-0")
    return AIMessage(
        content=spec.get("content", ""),
        tool_calls=[],
        invalid_tool_calls=[
            {
                "name": tool_name,
                "args": raw,
                "id": call_id,
                "error": "Failed to parse tool call arguments as JSON",
            }
        ],
        additional_kwargs={
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": tool_name, "arguments": raw},
                }
            ]
        },
        usage_metadata={
            "input_tokens": spec.get("input_tokens", 120),
            "output_tokens": spec["max_tokens"],
            "total_tokens": spec.get("input_tokens", 120) + spec["max_tokens"],
        },
    )


def _empty_message() -> AIMessage:
    return AIMessage(content="", tool_calls=[])


class ScriptedChatModel(BaseChatModel):
    """Return pre-scripted responses for each call, in order."""

    script: List[Any]
    finish_reasons: List[Optional[str]]
    model_name: str = "scripted-support-v1"
    max_tokens: Optional[int] = None
    _idx: int = PrivateAttr(default=0)

    def __init__(
        self,
        script: List[ScriptEntry],
        *,
        finish_reasons: Optional[List[Optional[str]]] = None,
        model_name: str = "scripted-support-v1",
        max_tokens: Optional[int] = None,
        **kwargs: Any,
    ):
        super().__init__(
            script=list(script),
            finish_reasons=list(finish_reasons or [None] * len(script)),
            model_name=model_name,
            max_tokens=max_tokens,
            **kwargs,
        )

    # ------------------------------------------------------------------
    @property
    def _llm_type(self) -> str:
        return "scripted"

    @property
    def _identifying_params(self) -> dict:
        params: dict[str, Any] = {"model_name": self.model_name}
        if self.max_tokens is not None:
            params["max_tokens"] = self.max_tokens
        return params

    @property
    def calls_made(self) -> int:
        return self._idx

    @property
    def remaining(self) -> int:
        return len(self.script) - self._idx

    def assert_consumed(self) -> None:
        """Raise if any scripted response was not used."""
        if self._idx != len(self.script):
            left = self.script[self._idx :]
            raise AssertionError(
                f"script has {len(self.script) - self._idx} unused response(s) "
                f"after {self._idx} call(s): {left!r}"
            )

    # ------------------------------------------------------------------
    def _entry_to_message(self, entry: Any) -> AIMessage:
        if isinstance(entry, AIMessage):
            return entry
        if isinstance(entry, dict):
            kind = entry.get("kind")
            if kind == "length_truncated_tool_call":
                return _truncated_tool_call_message(entry)
            if kind == "empty":
                return _empty_message()
            if kind == "message":
                return AIMessage(
                    content=entry.get("content", ""),
                    tool_calls=entry.get("tool_calls", []),
                    usage_metadata=entry.get("usage_metadata"),
                )
            raise ValueError(f"unknown script spec kind: {kind!r}")
        raise TypeError(f"unsupported script entry: {type(entry).__name__}")

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        if self._idx >= len(self.script):
            raise ScriptExhausted(
                f"model called {self._idx + 1} time(s) but the script has only "
                f"{len(self.script)} response(s)"
            )
        entry = self.script[self._idx]
        finish = self.finish_reasons[self._idx]
        self._idx += 1
        message = self._entry_to_message(entry)
        generation_info = {"finish_reason": finish} if finish else {}
        return ChatResult(
            generations=[
                ChatGeneration(
                    message=message,
                    generation_info=generation_info,
                    text=message.content if isinstance(message.content, str) else "",
                )
            ]
        )

    def bind_tools(self, tools: Any, **kwargs: Any) -> "ScriptedChatModel":
        # The scripted responses already carry tool_calls; the bound tool list is
        # captured separately by the recorder, so nothing to bind here.
        return self

    def reset(self) -> None:
        self._idx = 0


# --------------------------------------------------------------------- helpers
# Small constructors so agent scripts stay readable.


def tool_call(
    name: str,
    args: dict,
    call_id: str,
    *,
    text: str = "",
    input_tokens: int = 100,
    output_tokens: int = 20,
) -> AIMessage:
    return AIMessage(
        content=text,
        tool_calls=[{"name": name, "args": args, "id": call_id}],
        usage_metadata={
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
        },
    )


def text_answer(
    text: str, *, input_tokens: int = 100, output_tokens: int = 40
) -> AIMessage:
    return AIMessage(
        content=text,
        tool_calls=[],
        usage_metadata={
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
        },
    )
