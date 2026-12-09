from __future__ import annotations

import itertools
from typing import Any, Dict, List, Optional

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult


class MockChatModel(BaseChatModel):
    """Deterministic BaseChatModel that replays a scripted list of AIMessages."""

    responses: List[AIMessage]
    model_name: str = "mock-llm"

    _idx: Any = None

    def __init__(
        self, responses: List[AIMessage], model_name: str = "mock-llm", **kw: Any
    ):
        super().__init__(responses=responses, model_name=model_name, **kw)
        object.__setattr__(self, "_idx", itertools.count())
        self.model_name = "scripted-mock-v1"

    @property
    def _identifying_params(self) -> Dict[str, Any]:
        return {"model_name": self.model_name}

    @property
    def _llm_type(self) -> str:
        return "mock-chat-model"

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        i = next(self._idx)
        if i < len(self.responses):
            msg = self.responses[i]
        else:
            msg = AIMessage(content="[mock] no more scripted responses")
        return ChatResult(generations=[ChatGeneration(message=msg)])
