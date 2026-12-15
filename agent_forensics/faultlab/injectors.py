"""Execution-time injection wrappers.

The wrappers do not edit the trace after the fact. They wrap the live model
and tools so the recorder captures the injected behavior naturally.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import BaseTool
from pydantic import ConfigDict

ModelPromptHook = Callable[[list[BaseMessage]], list[BaseMessage]]
ModelResponseHook = Callable[[AIMessage], AIMessage]
ToolHook = Callable[[str, dict, Any], Any]


class InjectedModel(BaseChatModel):
    """A BaseChatModel that delegates to `base` and runs hooks around each call."""

    base: BaseChatModel
    prompt_hooks: list = field(default_factory=list)
    response_hooks: list = field(default_factory=list)

    model_config = ConfigDict(arbitrary_types_allowed=True)

    @property
    def _llm_type(self) -> str:
        return "injected"

    @property
    def _identifying_params(self) -> dict:
        return {"model_name": getattr(self.base, "model_name", "unknown")}

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: Optional[list[str]] = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        msgs = list(messages)
        for h in self.prompt_hooks:
            msgs = h(msgs)
        result = self.base._generate(msgs, stop=stop, run_manager=run_manager, **kwargs)
        # langchain-core >= 1.x uses a flat list of ChatGeneration; older
        # versions used a list of lists. Support both without changing shape.
        gens = list(result.generations)
        nested = bool(gens) and isinstance(gens[0], list)
        groups = gens if nested else [gens]
        new_groups: list[list[ChatGeneration]] = []
        for gen_list in groups:
            out_list: list[ChatGeneration] = []
            for gen in gen_list:
                msg = gen.message
                for h in self.response_hooks:
                    msg = h(msg)
                out_list.append(
                    ChatGeneration(
                        message=msg,
                        generation_info=gen.generation_info,
                        text=getattr(msg, "content", ""),
                    )
                )
            new_groups.append(out_list)
        new_generations = new_groups if nested else (new_groups[0] if new_groups else [])
        return ChatResult(
            generations=new_generations, llm_output=result.llm_output
        )

    def bind_tools(self, tools: Any, **kwargs: Any) -> "InjectedModel":
        return InjectedModel(
            base=self.base,
            prompt_hooks=self.prompt_hooks,
            response_hooks=self.response_hooks,
        )


class InjectedTool(BaseTool):
    """Wraps a BaseTool and runs hooks on each invocation."""

    original: BaseTool
    hooks: list = []

    model_config = ConfigDict(arbitrary_types_allowed=True)

    def __init__(self, original: BaseTool, hooks: list):
        super().__init__(
            name=original.name,
            description=original.description,
            args_schema=original.args_schema,
            original=original,
            hooks=hooks,
        )

    def _run(
        self, *args: Any, config: Any = None, run_manager: Any = None, **kwargs: Any
    ) -> Any:
        out = self._invoke_original(args, kwargs, config, run_manager, is_async=False)
        hook_args = {k: v for k, v in kwargs.items() if k != "run_manager"}
        for h in self.hooks:
            out = h(self.name, hook_args, out)
        return out

    async def _arun(
        self, *args: Any, config: Any = None, run_manager: Any = None, **kwargs: Any
    ) -> Any:
        original_arun = getattr(self.original, "_arun", None)
        if original_arun is not None:
            out = await original_arun(
                *args, config=config, run_manager=run_manager, **kwargs
            )
        else:
            out = self.original._run(
                *args, config=config, run_manager=run_manager, **kwargs
            )
        hook_args = {k: v for k, v in kwargs.items() if k != "run_manager"}
        for h in self.hooks:
            out = h(self.name, hook_args, out)
        return out

    def _invoke_original(
        self, args: Any, kwargs: Any, config: Any, run_manager: Any, *, is_async: bool
    ) -> Any:
        return self.original._run(
            *args, config=config, run_manager=run_manager, **kwargs
        )


@dataclass
class RunContext:
    """Accumulates hooks and structural overrides for one scenario run."""

    model_prompt_hooks: list[ModelPromptHook] = field(default_factory=list)
    model_response_hooks: list[ModelResponseHook] = field(default_factory=list)
    tool_hooks: list[ToolHook] = field(default_factory=list)

    # Structural overrides applied at graph-build time
    extra_tools: list[BaseTool] = field(default_factory=list)
    removed_tool_names: set[str] = field(default_factory=set)
    system_prompt_override: Optional[str] = None
    model_name_override: Optional[str] = None

    # Bookkeeping — populated by the runner
    faulted_step_run_ids: list[str] = field(default_factory=list)
    applied: bool = False

    def wrap_tool(self, t: BaseTool) -> BaseTool:
        if not self.tool_hooks:
            return t
        return InjectedTool(original=t, hooks=self.tool_hooks)

    def wrap_model(self, m: BaseChatModel) -> BaseChatModel:
        if not (self.model_prompt_hooks or self.model_response_hooks):
            return m
        return InjectedModel(
            base=m,
            prompt_hooks=self.model_prompt_hooks,
            response_hooks=self.model_response_hooks,
        )
