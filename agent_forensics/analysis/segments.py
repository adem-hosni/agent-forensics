"""Shared segmentation of assembled prompts.

Every rule consumes ``list[Segment]``; nothing else re-parses prompts.

Provenance levels:
  high — segment has a verified structural link (tool_call_id matches an earlier
         assistant tool_call in the same prompt).
  low  — role-only. Segment category derived purely from role.
  none — unknown role; category "unknown".
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import Any, Optional

from pydantic import BaseModel, Field

from ..events import LLMCall
from .context_config import PromptDiffConfig

_HIGH_ROLE_ALIASES = {
    "system": "system",
    "user": "user",
    "human": "user",
    "assistant": "assistant",
    "ai": "assistant",
    "tool": "tool_result",
}


class Segment(BaseModel):
    id: str
    call_run_id: str
    index: int
    role: str
    category: str
    content: str
    normalized_hash: str
    char_count: int
    approx_tokens: int
    provenance: str  # high | low | none
    tool_call_id: Optional[str] = None
    detail: str = ""


def _stringify(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict) and isinstance(block.get("text"), str):
                parts.append(block["text"])
            else:
                parts.append(str(block))
        return "".join(parts)
    if content is None:
        return ""
    return str(content)


def _role_of(msg: dict) -> str:
    raw = msg.get("role") or msg.get("type") or "unknown"
    return _HIGH_ROLE_ALIASES.get(str(raw), "unknown")


def _normalize_for_hash(text: str, cfg: PromptDiffConfig) -> str:
    out = text
    for pat in cfg.volatile_patterns:
        try:
            out = re.sub(pat, "<VOL>", out)
        except re.error:
            continue
    return out


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _approx_tokens(text: str) -> int:
    return int(math.ceil(len(text) / 4))


def _looks_like_retrieval(content: str) -> bool:
    low = content.lower()
    return any(
        marker in low
        for marker in (
            "source_document",
            "chunk_id",
            "retrieved from",
            "page_content",
            "document_id",
            "chunk_index",
        )
    )


def _looks_like_summary(content: str) -> bool:
    low = content.lower()
    return any(
        marker in low
        for marker in (
            "summary of",
            "previous conversation",
            "memory:",
            "so far,",
            "conversation so far",
        )
    )


def _pick_messages(call: LLMCall) -> tuple[list[dict], str]:
    """Return (messages, source) where source is one of 'messages' | 'batch[0]' | 'none'."""
    prompts = call.prompts
    if not isinstance(prompts, dict):
        return [], "none"
    msgs = prompts.get("messages")
    if isinstance(msgs, list):
        return [m for m in msgs if isinstance(m, dict)], "messages"
    batches = prompts.get("batches")
    if isinstance(batches, list) and batches and isinstance(batches[0], list):
        return [m for m in batches[0] if isinstance(m, dict)], "batch[0]"
    return [], "none"


def segment_call(call: LLMCall, cfg: PromptDiffConfig) -> list[Segment]:
    """Split a single LLM call's assembled prompt into labeled segments."""
    messages, source = _pick_messages(call)
    if not messages:
        return []

    # Track tool_call_ids declared by earlier assistant messages so we can
    # upgrade tool results to high provenance.
    declared_tool_ids: set[str] = set()

    segments: list[Segment] = []
    for i, msg in enumerate(messages):
        role = _role_of(msg)
        content = _stringify(msg.get("content"))
        tool_call_id = msg.get("tool_call_id")
        declared_ids_in_msg: list[str] = []

        # Collect tool_call ids on the assistant side
        if role == "assistant":
            tcs = msg.get("tool_calls") or []
            if isinstance(tcs, list):
                for tc in tcs:
                    if isinstance(tc, dict):
                        tid = tc.get("id")
                        if isinstance(tid, str):
                            declared_ids_in_msg.append(tid)

        # Determine category + provenance
        category = "unknown"
        provenance = "none"
        if role in ("system", "user", "assistant"):
            category = role
            provenance = "low"
        elif role == "tool_result":
            if tool_call_id and tool_call_id in declared_tool_ids:
                category = "tool_result"
                provenance = "high"
            else:
                category = "tool_result"
                provenance = "low"

        # Heuristic reclassification: nothing to verify against, so low provenance.
        if role == "tool_result":
            if _looks_like_retrieval(content):
                category = "retrieved_chunk"
            elif _looks_like_summary(content):
                category = "summary_memory"
        elif role == "system" or role == "user":
            if _looks_like_summary(content):
                category = "summary_memory"

        normalized = _normalize_for_hash(content, cfg)
        seg = Segment(
            id=f"{call.run_id}#{i}",
            call_run_id=str(call.run_id),
            index=i,
            role=role,
            category=category,
            content=content,
            normalized_hash=_hash(normalized),
            char_count=len(content),
            approx_tokens=_approx_tokens(content),
            provenance=provenance,
            tool_call_id=tool_call_id if isinstance(tool_call_id, str) else None,
            detail=f"source={source}" if source != "messages" else "",
        )
        segments.append(seg)

        for tid in declared_ids_in_msg:
            declared_tool_ids.add(tid)

    return segments


def count_by_category(segments: list[Segment]) -> dict[str, dict[str, int]]:
    """Return {category: {'chars': int, 'approx_tokens': int, 'count': int}}."""
    out: dict[str, dict[str, int]] = {}
    for s in segments:
        row = out.setdefault(s.category, {"chars": 0, "approx_tokens": 0, "count": 0})
        row["chars"] += s.char_count
        row["approx_tokens"] += s.approx_tokens
        row["count"] += 1
    return out
