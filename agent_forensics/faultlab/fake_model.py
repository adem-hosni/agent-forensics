"""Deterministic scripted chat model. No network, no API keys."""

from __future__ import annotations

from typing import Any, List, Optional

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import PrivateAttr


class ScriptedChatModel(BaseChatModel):
    responses: List[AIMessage]
    model_name: str = "scripted-reference"
    _idx: int = PrivateAttr(default=0)

    @property
    def _llm_type(self) -> str:
        return "scripted"

    @property
    def _identifying_params(self) -> dict:
        return {"model_name": self.model_name}

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        if self._idx >= len(self.responses):
            msg = AIMessage(content="[scripted-exhausted]")
        else:
            msg = self.responses[self._idx]
        self._idx += 1
        return ChatResult(generations=[ChatGeneration(message=msg)])

    def bind_tools(self, tools: Any, **kwargs: Any) -> "ScriptedChatModel":
        # The scripted responses already carry tool_calls. Do not bind.
        return self

    def reset(self) -> None:
        self._idx = 0
