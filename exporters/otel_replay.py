"""Export canonical traces as OTLP/JSON span files for competitor replay.

Two profiles, each written against the attribute names and alias tables the
matching importer already reads, so export and import stay symmetric:

* ``otel_genai``     - OpenTelemetry GenAI conventions (``importers/otel_genai``)
* ``openinference``  - Arize OpenInference conventions (``importers/openinference``)

Fairness rules this module enforces:

* only fields the profile's convention carries are written; forensic-only
  fields (``raw_response``, ``block_reason_raw``, stream flags, parse errors,
  missing-data hints, findings) never become an attribute;
* a convention slot that exists is filled from canonical data: finish reason,
  the raw emitted tool-argument string, tool output, an explicit error on a
  tool span (span status ERROR), token usage;
* state transitions have no convention slot: they become plain child spans
  with ``state.changed_keys`` / ``state.hash_changed``, recorded in the
  manifest;
* neutral names only (``llm.call``, ``tool.call``, ``state.transition``) and an
  opaque ``run-<first 8 hex of sha256(run_id)>`` trace name, so a tool cannot
  read the answer from a label;
* one root span per run, child spans in step order, ``parentSpanId`` from the
  canonical ``parent_id``;
* deterministic ids and timestamps: ``trace_id = sha256(run_id)[:32]``,
  ``span_id = sha256(span_key)[:16]``, clocks synthesized from fixed constants.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Iterable

from agent_forensics.canonical.importers.otel_genai import ALIASES as OTEL_ALIASES
from agent_forensics.canonical.importers.otel_genai import PINNED_SEMCONV_VERSION
from agent_forensics.canonical.importers.openinference import ALIASES as OI_ALIASES
from agent_forensics.canonical.importers.openinference import (
    PINNED_SEMCONV_VERSION as OI_SEMCONV_VERSION,
)
from agent_forensics.canonical.schema import CanonicalToolCall, Message, Step, Trace

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

PROFILES = ("otel_genai", "openinference")

# Fixed clocks (no wall clock anywhere in the exporter).
BASE_EPOCH_NS = 1_700_000_000 * 1_000_000_000  # 2023-11-14T22:13:20Z
LLM_STEP_NS = 250 * 1_000_000  # 250 ms
TOOL_STEP_NS = 50 * 1_000_000  # 50 ms
OTHER_STEP_NS = 10 * 1_000_000  # 10 ms for state/error/reasoning spans

SPAN_NAMES = {
    "llm_call": "llm.call",
    "tool_call": "tool.call",
    "state_transition": "state.transition",
    "error": "error",
}
ROOT_SPAN_NAME = "run"

STATE_NOTE = (
    "State transitions have no slot in either semantic convention; they are "
    "emitted as plain child spans with state.changed_keys and state.hash_changed."
)


# ------------------------------------------------------------------ ids/time


def opaque_trace_name(run_id: str) -> str:
    return "run-" + hashlib.sha256(run_id.encode("utf-8")).hexdigest()[:8]


def trace_id_for(run_id: str) -> str:
    return hashlib.sha256(run_id.encode("utf-8")).hexdigest()[:32]


def span_id_for(run_id: str, step_id: str) -> str:
    return hashlib.sha256(f"{run_id}\x00{step_id}".encode("utf-8")).hexdigest()[:16]


def _step_duration_ns(step: Step) -> int:
    if step.type == "llm_call":
        return LLM_STEP_NS
    if step.type == "tool_call":
        return TOOL_STEP_NS
    return OTHER_STEP_NS


# ------------------------------------------------------------------ encoding


def _json_text(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False)


def _otlp_value(value: Any) -> dict:
    if isinstance(value, bool):
        return {"boolValue": value}
    if isinstance(value, int):
        return {"intValue": str(value)}
    if isinstance(value, float):
        return {"doubleValue": value}
    if isinstance(value, (list, tuple)):
        return {"arrayValue": {"values": [_otlp_value(v) for v in value]}}
    if isinstance(value, dict):
        return {"kvlistValue": {"values": _otlp_kvlist(value)}}
    return {"stringValue": "" if value is None else str(value)}


def _otlp_kvlist(attrs: dict[str, Any]) -> list[dict]:
    return [{"key": str(k), "value": _otlp_value(v)} for k, v in sorted(attrs.items())]


def _message_text(message: Message) -> str:
    if isinstance(message.content, str):
        return message.content
    if isinstance(message.content, list):
        return "".join(
            str(b.get("text", "")) for b in message.content if isinstance(b, dict)
        )
    return "" if message.content is None else str(message.content)


def _genai_messages(messages: Iterable[Message], *, with_tool_calls: bool) -> str:
    out: list[dict] = []
    for message in messages:
        parts: list[dict] = []
        text = _message_text(message)
        if text:
            parts.append({"type": "text", "content": text})
        entry: dict[str, Any] = {"role": message.role, "parts": parts}
        if with_tool_calls and message.tool_calls:
            entry["tool_calls"] = [
                {
                    "id": call.call_id,
                    "name": call.name,
                    "arguments": call.raw_arguments,
                }
                for call in message.tool_calls
            ]
        out.append(entry)
    return _json_text(out)


def _tool_definitions(step: Step) -> list[dict]:
    tools = step.llm_call.request.tools if step.llm_call else []
    out: list[dict] = []
    for tool in tools:
        entry: dict[str, Any] = {"name": tool.name}
        if tool.description:
            entry["description"] = tool.description
        if tool.parameters_schema:
            entry["parameters"] = tool.parameters_schema
        out.append(entry)
    return out


def _output_tool_calls(step: Step) -> list[CanonicalToolCall]:
    return list(step.llm_call.parsed_output.tool_calls) if step.llm_call else []


# ------------------------------------------------------------------ profile: otel_genai


def _otel_llm_attrs(step: Step) -> dict[str, Any]:
    llm = step.llm_call
    attrs: dict[str, Any] = {
        "gen_ai.operation.name": "chat",
        "gen_ai.provider.name": llm.provider,
    }
    if llm.model:
        attrs["gen_ai.request.model"] = llm.model
    system = [m for m in llm.request.messages if m.role == "system"]
    user = [m for m in llm.request.messages if m.role != "system"]
    if system:
        attrs["gen_ai.system_instructions"] = _genai_messages(system, with_tool_calls=False)
    if user:
        attrs["gen_ai.input.messages"] = _genai_messages(user, with_tool_calls=False)
    tools = _tool_definitions(step)
    if tools:
        attrs["gen_ai.tool.definitions"] = _json_text(tools)
    calls = _output_tool_calls(step)
    text = llm.parsed_output.text
    attrs["gen_ai.output.messages"] = _genai_messages(
        [
            Message(
                role="assistant",
                content=text,
                tool_calls=calls,
            )
        ],
        with_tool_calls=True,
    )
    if llm.finish_reason_raw is not None:
        attrs["gen_ai.response.finish_reasons"] = [llm.finish_reason_raw]
    if llm.usage is not None:
        if llm.usage.input_tokens is not None:
            attrs["gen_ai.usage.input_tokens"] = llm.usage.input_tokens
        if llm.usage.output_tokens is not None:
            attrs["gen_ai.usage.output_tokens"] = llm.usage.output_tokens
    return attrs


def _otel_tool_attrs(step: Step) -> tuple[dict[str, Any], bool]:
    tool = step.tool_call
    attrs: dict[str, Any] = {"gen_ai.operation.name": "execute_tool"}
    if tool.name:
        attrs["gen_ai.tool.name"] = tool.name
    if tool.call_id is not None:
        attrs["gen_ai.tool.call.id"] = tool.call_id
    if tool.arguments is not None:
        attrs["gen_ai.tool.call.arguments"] = (
            tool.arguments
            if isinstance(tool.arguments, str)
            else _json_text(tool.arguments)
        )
    if tool.raw_output is not None:
        attrs["gen_ai.tool.call.result"] = (
            tool.raw_output if isinstance(tool.raw_output, str) else _json_text(tool.raw_output)
        )
    return attrs, tool.error is not None


# ------------------------------------------------------------------ profile: openinference


def _oi_messages(messages: Iterable[Message], slot: str) -> str:
    out: list[dict] = []
    for message in messages:
        entry: dict[str, Any] = {
            "message.role": message.role,
            "message.content": _message_text(message),
        }
        if slot == "output" and message.tool_calls:
            entry["message.tool_calls"] = [
                {
                    "tool_call.id": call.call_id,
                    "tool_call.function.name": call.name,
                    "tool_call.function.arguments": call.raw_arguments,
                }
                for call in message.tool_calls
            ]
        out.append({"message": entry})
    # The importer reads ``llm.input_messages`` either as a JSON string (list of
    # message objects) or as flat ``llm.input_messages.N.*`` keys.
    return _json_text(out)


def _oi_llm_attrs(step: Step) -> dict[str, Any]:
    llm = step.llm_call
    attrs: dict[str, Any] = {
        "openinference.span.kind": "LLM",
        "llm.provider": llm.provider,
    }
    if llm.model:
        attrs["llm.model_name"] = llm.model
    if llm.request.messages:
        attrs["llm.input_messages"] = _oi_messages(llm.request.messages, "input")
    tools = _tool_definitions(step)
    if tools:
        attrs["llm.tools"] = _json_text(
            [
                {
                    "tool.json_schema": {
                        "name": t["name"],
                        **({"description": t["description"]} if "description" in t else {}),
                        **({"parameters": t["parameters"]} if "parameters" in t else {}),
                    }
                }
                for t in tools
            ]
        )
    attrs["llm.output_messages"] = _oi_messages(
        [
            Message(
                role="assistant",
                content=llm.parsed_output.text,
                tool_calls=_output_tool_calls(step),
            )
        ],
        "output",
    )
    if llm.finish_reason_raw is not None:
        attrs["llm.finish_reason"] = llm.finish_reason_raw
    if llm.usage is not None:
        if llm.usage.input_tokens is not None:
            attrs["llm.token_count.prompt"] = llm.usage.input_tokens
        if llm.usage.output_tokens is not None:
            attrs["llm.token_count.completion"] = llm.usage.output_tokens
    return attrs


def _oi_tool_attrs(step: Step) -> tuple[dict[str, Any], bool]:
    tool = step.tool_call
    attrs: dict[str, Any] = {"openinference.span.kind": "TOOL"}
    if tool.name:
        attrs["tool.name"] = tool.name
    if tool.call_id is not None:
        attrs["tool.id"] = tool.call_id
    if tool.arguments is not None:
        attrs["input.value"] = (
            tool.arguments if isinstance(tool.arguments, str) else _json_text(tool.arguments)
        )
        attrs["input.mime_type"] = "application/json"
    if tool.raw_output is not None:
        attrs["output.value"] = (
            tool.raw_output
            if isinstance(tool.raw_output, str)
            else _json_text(tool.raw_output)
        )
        attrs["output.mime_type"] = "application/json"
    return attrs, tool.error is not None


# ------------------------------------------------------------------ common


def _state_attrs(step: Step, profile: str) -> dict[str, Any]:
    state = step.state_transition
    attrs: dict[str, Any] = {
        "state.changed_keys": list(state.changed_keys),
        "state.hash_changed": bool(
            state.state_before_hash
            and state.state_after_hash
            and state.state_before_hash != state.state_after_hash
        ),
    }
    if profile == "openinference":
        attrs["openinference.span.kind"] = "CHAIN"
    return attrs


def _error_attrs(step: Step, profile: str) -> dict[str, Any]:
    error = step.error
    attrs: dict[str, Any] = {"error.type": error.error_type}
    if error.message:
        attrs["error.message"] = error.message
    if profile == "openinference":
        attrs["openinference.span.kind"] = "CHAIN"
    return attrs


def dropped_fields(trace: Trace, profile: str) -> list[str]:
    """Canonical fields with no slot under ``profile`` (manifest + report)."""
    dropped: list[str] = []
    for step in trace.ordered():
        if step.llm_call is not None:
            if step.llm_call.raw_response is not None:
                dropped.append("llm_call.raw_response")
            if step.llm_call.block_reason_raw is not None:
                dropped.append("llm_call.block_reason_raw")
            if step.llm_call.stream is not None:
                dropped.append("llm_call.stream")
            for call in step.llm_call.parsed_output.tool_calls:
                if call.parse_error:
                    dropped.append("tool_call.parse_error")
        if step.tool_call is not None and step.tool_call.duration_ms is not None:
            dropped.append("tool_call.duration_ms (timestamps are synthesized)")
        if step.started_at is not None or step.ended_at is not None:
            if "step.timestamps (synthesized from fixed constants)" not in dropped:
                dropped.append("step.timestamps (synthesized from fixed constants)")
    if trace.run_info.final_output is not None:
        dropped.append("run_info.final_output")
    if trace.missing_data_hints:
        dropped.append("missing_data_hints")
    if trace.import_warnings:
        dropped.append("import_warnings")
    return sorted(set(dropped))


def _append_oi_kind_attrs(spans: list[dict]) -> None:
    """Re-write ``openinference.span.kind`` from the computed span kind."""
    for span in spans:
        attrs = _attrs_to_dict(span["attributes"])
        attrs["openinference.span.kind"] = span["_kind"]
        span["attributes"] = _otlp_kvlist(attrs)


def _attrs_to_dict(items: list[dict]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for item in items:
        value = item.get("value") or {}
        if "intValue" in value:
            try:
                out[item["key"]] = int(value["intValue"])
            except (TypeError, ValueError):
                out[item["key"]] = value["intValue"]
            continue
        for kind in ("stringValue", "doubleValue", "boolValue"):
            if kind in value:
                out[item["key"]] = value[kind]
                break
        else:
            if "arrayValue" in value:
                out[item["key"]] = [
                    list(v.values())[0] for v in value["arrayValue"].get("values") or [] if v
                ]
            elif "kvlistValue" in value:
                out[item["key"]] = _attrs_to_dict(value["kvlistValue"].get("values") or [])
    return out


def export_trace(trace: Trace, profile: str) -> tuple[dict, dict]:
    """Return ``(otlp_payload, manifest_entry)`` for one canonical trace."""
    if profile not in PROFILES:
        raise ValueError(f"unknown profile {profile!r}; expected one of {PROFILES}")
    run_id = trace.run_id
    trace_id = trace_id_for(run_id)
    opaque = opaque_trace_name(run_id)

    root_span_id = span_id_for(run_id, "__run__")
    steps = trace.ordered()
    child_ids = {step.step_id: span_id_for(run_id, step.step_id) for step in steps}
    span_order = {child_ids[s.step_id]: i for i, s in enumerate(steps)}

    cursor = BASE_EPOCH_NS
    spans: list[dict] = []
    for step in steps:
        duration = _step_duration_ns(step)
        start, end = cursor, cursor + duration
        cursor = end
        attrs: dict[str, Any]
        status: dict[str, Any] = {"code": "STATUS_CODE_UNSET"}
        if step.type == "llm_call":
            attrs = _otel_llm_attrs(step) if profile == "otel_genai" else _oi_llm_attrs(step)
            kind = "LLM"
        elif step.type == "tool_call":
            attrs, failed = (
                _otel_tool_attrs(step) if profile == "otel_genai" else _oi_tool_attrs(step)
            )
            kind = "TOOL"
            if failed:
                status = {"code": "STATUS_CODE_ERROR"}
        elif step.type == "state_transition":
            attrs = _state_attrs(step, profile)
            kind = "CHAIN"
        elif step.type == "error":
            attrs = _error_attrs(step, profile)
            kind = "ERROR" if profile == "openinference" else "CHAIN"
            status = {"code": "STATUS_CODE_ERROR"}
        else:  # unknown step type: a neutral, attribute-less span
            attrs = {}
            kind = "CHAIN"
        # Children hang off their canonical parent when it is a step; the root
        # span parents every top-level step (one tree, one root).
        parent = root_span_id
        if step.parent_id and step.parent_id in child_ids:
            parent = child_ids[step.parent_id]
        spans.append(
            {
                "traceId": trace_id,
                "spanId": child_ids[step.step_id],
                "parentSpanId": parent,
                "name": SPAN_NAMES.get(step.type, "step"),
                "kind": 1,  # SPAN_KIND_INTERNAL
                "startTimeUnixNano": str(start),
                "endTimeUnixNano": str(end),
                "attributes": _otlp_kvlist(attrs),
                "status": status,
                "_order": span_order[child_ids[step.step_id]],
                "_kind": kind,
                "_duration": duration,
            }
        )

    # Stable order: canonical step order, then the root first when written out.
    spans.sort(key=lambda s: s["_order"])
    if profile == "openinference":
        # OTel's proto3-JSON rule "unset enum = omit" drops STATUS_CODE_ERROR (2)
        # and SPAN_KIND_INTERNAL (0). openinference.span.kind is a string and is
        # the convention's own slot for the span kind, so it also records errors.
        for span in spans:
            if span["status"]["code"] == "STATUS_CODE_ERROR":
                span["_kind"] = "ERROR"
        _append_oi_kind_attrs(spans)
    root_attrs: dict[str, Any] = {}
    if profile == "openinference":
        root_attrs["openinference.span.kind"] = "CHAIN"
    root = {
        "traceId": trace_id,
        "spanId": root_span_id,
        "parentSpanId": None,
        "name": ROOT_SPAN_NAME,
        "kind": 1,
        "startTimeUnixNano": str(BASE_EPOCH_NS),
        "endTimeUnixNano": str(cursor),
        "attributes": _otlp_kvlist(root_attrs),
        "status": {"code": "STATUS_CODE_UNSET"},
    }
    clean = []
    for span in [root, *spans]:
        entry = {k: v for k, v in span.items() if not k.startswith("_")}
        clean.append(entry)
    payload = {
        "resourceSpans": [
            {
                "resource": {
                    "attributes": _otlp_kvlist(
                        {"telemetry.sdk.name": "agent-forensics-otel-replay"}
                    )
                },
                "scopeSpans": [
                    {
                        "scope": {"name": "agent.forensics.replay"},
                        "spans": clean,
                    }
                ],
            }
        ]
    }
    kinds = [s.get("_kind", "CHAIN") for s in spans]
    manifest = {
        "opaque_name": opaque,
        "run_id": run_id,
        "profile": profile,
        "span_counts": {
            "llm": kinds.count("LLM"),
            "tool": kinds.count("TOOL"),
            "state": sum(1 for s in steps if s.type == "state_transition"),
            "error": sum(1 for s in steps if s.type == "error"),
        },
        "dropped_fields": dropped_fields(trace, profile),
        "notes": [STATE_NOTE],
    }
    return payload, manifest


# ------------------------------------------------------------------ driver


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _trace_paths(target: Path) -> list[Path]:
    if target.is_dir():
        paths = sorted(target.rglob("trace.json"))
        if not paths:
            paths = sorted(
                p for p in target.rglob("*.json") if p.name not in ("expected.json",)
            )
        return paths
    return [target]


def _load_trace_file(path: Path) -> Trace:
    """Canonical ``trace.json`` or a raw recorder payload."""
    from agent_forensics.canonical.recorder_export import export_recorder_trace

    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "llm_calls" in data and "trace_schema_version" not in data:
        return export_recorder_trace(data)
    return Trace.model_validate(data)


def _fixture_id(path: Path, target: Path) -> str:
    target = target.resolve()
    path = path.resolve()
    try:
        rel = path.relative_to(target if target.is_dir() else target.parent)
        return rel.parent.as_posix() if rel.name == "trace.json" else rel.as_posix()
    except ValueError:
        return path.parent.name or path.stem


def _expected_types(path: Path) -> list[str]:
    expected = path.parent / "expected.json"
    if not expected.exists():
        return []
    data = json.loads(expected.read_text(encoding="utf-8"))
    return sorted({f["failure_type"] for f in data.get("findings", [])})


def export_path(target: Path, profile: str, out_dir: Path) -> dict:
    """Export one fixture path or a directory; return the aggregated manifest."""
    out_dir.mkdir(parents=True, exist_ok=True)
    entries: list[dict] = []
    counter: dict[str, int] = {}
    for path in _trace_paths(target):
        trace = _load_trace_file(path)
        payload, manifest = export_trace(trace, profile)
        opaque = manifest["opaque_name"]
        counter[opaque] = counter.get(opaque, 0) + 1
        if counter[opaque] > 1:  # two traces with the same run_id in one export
            opaque = f"{opaque}-{counter[opaque]:02d}"
            manifest["opaque_name"] = opaque
        _write_json(out_dir / f"{opaque}.otlp.json", payload)
        manifest["fixture_id"] = _fixture_id(path, target)
        manifest["expected_failure_types"] = _expected_types(path)
        entries.append(manifest)
    manifest_payload = {
        "profile": profile,
        "semconv_version": (
            PINNED_SEMCONV_VERSION if profile == "otel_genai" else OI_SEMCONV_VERSION
        ),
        "aliases": dict(OTEL_ALIASES if profile == "otel_genai" else OI_ALIASES),
        "fairness_rules": [
            "only convention attributes are exported",
            "raw_response / block_reason_raw / stream flags are never exported",
            "state spans carry state.changed_keys / state.hash_changed only",
            "span status ERROR only for explicit canonical errors",
            "neutral span names and opaque trace names",
        ],
        "state_transitions": STATE_NOTE,
        "traces": sorted(entries, key=lambda e: e["opaque_name"]),
    }
    _write_json(out_dir / "MANIFEST.json", manifest_payload)
    return manifest_payload


def render_export_report(manifests: dict[str, dict]) -> str:
    lines = ["# OTel replay export report", ""]
    lines.append(
        "Fields below exist in the canonical trace but have no slot in the "
        "profile's convention, so a tool that only reads the exported spans "
        "cannot see them. Counts are across every exported fixture."
    )
    for profile in PROFILES:
        manifest = manifests.get(profile)
        if manifest is None:
            continue
        counts: dict[str, int] = {}
        for entry in manifest["traces"]:
            for field in entry["dropped_fields"]:
                counts[field] = counts.get(field, 0) + 1
        lines.append("")
        lines.append(f"## {profile}")
        lines.append("")
        lines.append(f"- semantic convention: `{manifest['semconv_version']}`")
        lines.append(f"- traces: {len(manifest['traces'])}")
        lines.append(f"- {manifest['state_transitions']}")
        lines.append("")
        lines.append("| forensic field not representable | traces affected |")
        lines.append("|---|---|")
        for field in sorted(counts):
            lines.append(f"| `{field}` | {counts[field]} |")
        if not counts:
            lines.append("| _none_ | 0 |")
    lines.append("")
    lines.append(
        "MANIFEST.json is written next to the spans and must never be sent to a tool."
    )
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ CLI


def _build_parser():
    import argparse

    parser = argparse.ArgumentParser(
        prog="export-otel",
        description="Export canonical traces as OTLP/JSON spans for competitor replay.",
    )
    parser.add_argument("target", help="a trace.json, a recorder run.json, or a directory")
    parser.add_argument("--profile", choices=list(PROFILES), required=False)
    parser.add_argument("--all-profiles", action="store_true", help="export both profiles")
    parser.add_argument("-o", "--out", required=True, help="output directory")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if not args.profile and not args.all_profiles:
        parser.error("pass --profile or --all-profiles")
    target = Path(args.target)
    if not target.exists():
        print(f"no such path: {target}", file=sys.stderr)
        return 2
    out_root = Path(args.out)
    profiles = list(PROFILES) if args.all_profiles else [args.profile]
    manifests: dict[str, dict] = {}
    for profile in profiles:
        out_dir = out_root / profile if len(profiles) > 1 else out_root
        manifests[profile] = export_path(target, profile, out_dir)
        print(f"{profile}: wrote {len(manifests[profile]['traces'])} trace(s) to {out_dir}")
    if len(profiles) > 1:
        report = render_export_report(manifests)
        out_root.mkdir(parents=True, exist_ok=True)
        (out_root / "export_report.md").write_text(report, encoding="utf-8")
        print(f"wrote {out_root / 'export_report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
