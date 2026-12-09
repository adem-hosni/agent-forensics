import functools
from typing import Any, Callable, Dict
from uuid import UUID

_RAW_TOOL_OUTPUTS: Dict[str, Any] = {}


def forensic_tool(fn: Callable) -> Callable:
    """Wrap a tool function so its true return value is captured by key."""

    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        result = fn(*args, **kwargs)
        # Use the tool_call_id if LangChain injected it via config, else fall back
        tool_call_id = kwargs.get("tool_call_id")
        if tool_call_id:
            _RAW_TOOL_OUTPUTS[tool_call_id] = result
        return result

    return wrapped


def pop_raw_output(tool_call_id: str) -> Any:
    return _RAW_TOOL_OUTPUTS.pop(tool_call_id, None)
