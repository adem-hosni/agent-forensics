from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from typing import Any
from uuid import UUID

from pydantic import BaseModel


# Matches ``key: value`` / ``key=value`` where key looks secret. Applies to
# strings (e.g. "Authorization: Bearer ...", "api_key=sk-...") so capture-time
# redaction can scrub values without needing structure. The key name is kept,
# only the value is replaced.
_SECRET_KV_RE = re.compile(
    r"(?i)\b(api[-_]?key|access[-_]?token|secret|password|passwd"
    r"|auth[-_]?token)\b"
    r"(\s*[:=]\s*|\s+)(\"[^\"]*\"|'[^']*'|[^\s,;\"']+)"
    r"|\b(authorization|bearer)\b"
    r"(\s*[:=]?\s*)(bearer\s+)?(\"[^\"]*\"|'[^']*'|[^\s,;\"']+)"
)
_SECRET_KEY_RE = re.compile(
    r"(?i)(api[-_]?key|token|secret|password|passwd|authorization|bearer"
    r"|credential|auth)"
)
REDACTION_PLACEHOLDER = "[REDACTED]"


def _iso_utc(dt: datetime) -> str:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


_JSON_SCALARS = (str, int, float, bool)


def jsonable_encoder(obj: Any) -> Any:
    # Fast path: plain scalars pass through without any work.
    if obj is None or isinstance(obj, _JSON_SCALARS):
        return obj
    if isinstance(obj, BaseModel):
        return obj.model_dump(mode="json")
    if isinstance(obj, UUID):
        return str(obj)
    if isinstance(obj, datetime):
        return _iso_utc(obj)
    if isinstance(obj, BaseException):
        return {"type": type(obj).__name__, "message": str(obj)}
    if isinstance(obj, dict):
        return {str(k): jsonable_encoder(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [jsonable_encoder(v) for v in obj]
    if hasattr(obj, "model_dump"):
        try:
            return obj.model_dump(mode="json")
        except Exception:
            pass
    if hasattr(obj, "dict"):
        try:
            return obj.dict()
        except Exception:
            pass
    return str(obj)


def _container_is_native(obj: Any) -> bool:
    """Cheaply test that a container holds only JSON-native values.

    Walks values but does not rebuild them; short-circuits on the first
    non-native element. Cost is proportional to the payload for native data
    (same as one encode pass) but never allocates copies.
    """
    stack = [obj]
    while stack:
        cur = stack.pop()
        if cur is None or isinstance(cur, _JSON_SCALARS):
            continue
        if isinstance(cur, dict):
            for k, v in cur.items():
                if not isinstance(k, str):
                    return False
                stack.append(v)
        elif isinstance(cur, list):
            stack.extend(cur)
        else:
            return False
    return True


def as_json_native(obj: Any) -> Any:
    """Return ``obj`` unchanged when already JSON-native; else encode it.

    Used by the storage writer on payloads the recorder captured through
    :func:`capture_value` (JSON-native). Hand-built traces may hold raw
    LangChain message objects, so non-native containers fall back to a full
    encode.
    """
    if obj is None or isinstance(obj, _JSON_SCALARS):
        return obj
    if isinstance(obj, (dict, list)) and _container_is_native(obj):
        return obj
    return jsonable_encoder(obj)


def _looks_secret_key(key: str) -> bool:
    return bool(_SECRET_KEY_RE.search(key))


def _redact_string(value: str) -> tuple[str, bool]:
    def _repl(m: "re.Match[str]") -> str:
        if m.group(1) is not None:
            return f"{m.group(1)}{m.group(2)}{REDACTION_PLACEHOLDER}"
        # Authorization / Bearer form: keep the scheme word, drop the token.
        scheme = m.group(4)
        bearer = m.group(6) or ""
        return f"{scheme}{m.group(5) or ''}{bearer}{REDACTION_PLACEHOLDER}"

    new, n = _SECRET_KV_RE.subn(_repl, value)
    return new, n > 0


def redact_value(obj: Any) -> tuple[Any, bool]:
    """Return ``(redacted_copy, changed)``.

    Walks a JSON-able structure (as produced by :func:`jsonable_encoder`) and
    replaces values whose *key* looks secret, plus the value half of
    ``key: value`` / ``key=value`` pairs inside strings. The raw event stream
    under ``raw_events`` is never passed through this: redaction applies only to
    the normalized records, and every redacted record is flagged so the
    forensic reader knows the value was masked at capture time.
    """
    if isinstance(obj, dict):
        out: dict = {}
        changed = False
        for k, v in obj.items():
            kk = str(k)
            if _looks_secret_key(kk) and not isinstance(v, (dict, list)):
                if v is None or v == "":
                    out[kk] = v
                else:
                    out[kk] = REDACTION_PLACEHOLDER
                    changed = True
                continue
            nv, c = redact_value(v)
            out[kk] = nv
            changed = changed or c
        return out, changed
    if isinstance(obj, (list, tuple)):
        changed = False
        out_list = []
        for item in obj:
            ni, c = redact_value(item)
            out_list.append(ni)
            changed = changed or c
        return out_list, changed
    if isinstance(obj, str):
        return _redact_string(obj)
    return obj, False


def truncate_value(obj: Any, max_chars: int) -> tuple[Any, bool]:
    """Return ``(value, truncated)`` capping the JSON-serialized size.

    ``None``/``max_chars<=0`` disables the cap. When the serialized form is
    larger than ``max_chars`` the value is replaced with a marker object that
    records the original size; ``truncated=True`` so the record can flag it.
    """
    if max_chars is None or max_chars <= 0 or obj is None:
        return obj, False
    try:
        blob = json.dumps(obj, default=str)
    except Exception:
        blob = str(obj)
    if len(blob) <= max_chars:
        return obj, False
    return (
        {
            "__truncated__": True,
            "original_size_chars": len(blob),
            "preview": blob[: max(0, max_chars)],
        },
        True,
    )


def capture_value(
    obj: Any,
    *,
    redact: bool = False,
    max_chars: int | None = None,
) -> tuple[Any, bool, bool]:
    """Snapshot ``obj`` into a detached JSON form, then redact/truncate.

    Returns ``(value, redacted, truncated)``. The snapshot is produced with
    :func:`jsonable_encoder`, so the result shares no reference with the caller's
    live object. This is the single entry point the recorder uses for every
    captured input/output so the snapshot is taken at event time.
    """
    snap = jsonable_encoder(obj)
    redacted = False
    if redact:
        snap, redacted = redact_value(snap)
    snap, truncated = truncate_value(snap, max_chars)
    return snap, redacted, truncated
