# Canonical trace format (schema version 1)

`whyfailed` analyses one file per run: a canonical trace. It is
framework-neutral, provider-neutral and versioned
(`trace_schema_version: "1"`). The Pydantic models are in
`whyfailed/canonical/schema.py`; this page is the human reference.

Design rules (from the module docstring):

- every field a detector needs is optional — missing data downgrades a
  finding to `suspected`/`unresolved`, it never crashes the analysis;
- `capture_level` says how complete the data behind a step is: `raw` (the
  provider body as received), `parsed_only` (only parsed fields are known, e.g.
  an imported OTel span) or `partial` (a raw body exists but part of it was
  lost);
- `finish_reason_raw` is the provider's own value, never a normalised one;
- no timestamps created at analysis time and no random ids: serialisation is
  canonical JSON (sorted keys, 2-space indent), so the same trace always
  produces byte-identical text.

## Top level

| Field | Type | Meaning |
| --- | --- | --- |
| `trace_schema_version` | `"1"` | required; any other value fails `whyfailed validate` |
| `run_id` | string | required; your run identifier. The CLI shows `trace-<sha256(run_id\|file path)[:8]>` |
| `framework` | `"langgraph"` \| `"other"` | default `"other"` |
| `source` | `"recorder"` \| `"otel"` \| `"openinference"` | default `"recorder"`; importers set their own |
| `steps` | list of steps | required, in increasing `index` order, `step_id` unique |
| `run_info` | object | `outcome` (`completed`/`failed`/`unknown`), `final_output`, `recursion_error` |
| `import_warnings` | list[string] | set by importers |
| `missing_data_hints` | list[string] | what the capture did not keep; printed under `CAPTURE QUALITY` |

Extra keys are allowed anywhere (`Extra` is preserved, never guessed).

## Steps

Every step has the shape below; `type` selects which payload object is read.

| Field | Type | Meaning |
| --- | --- | --- |
| `step_id` | string | unique within the trace; findings cite it (`call-1`, `tool-0`, ...) |
| `index` | int | position; must be strictly increasing |
| `type` | `llm_call` \| `tool_call` \| `state_transition` \| `error` | |
| `parent_id` | string \| null | optional step id; if set it must name a step |
| `started_at`, `ended_at` | ISO-8601 string \| null | optional |
| `capture_level` | `raw` \| `parsed_only` \| `partial` | default `partial`; only `raw` can give `confirmed` findings |
| `<payload>` | object | `llm_call`, `tool_call`, `state_transition` or `error` — the same name as `type` |

### `llm_call` payload (`LLMStep`)

| Field | Meaning |
| --- | --- |
| `provider` | `openai` \| `anthropic` \| `gemini` \| `mistral` \| `ollama` \| `other` (default) |
| `provider_raw`, `model` | optional strings |
| `request` | `messages[]` (`role`, `content`, `name`, `tool_call_id`, `tool_calls[]`), `tools[]` (`name`, `description`, `parameters_schema`), `params{}` — the tools offered to the model are what `invalid_tool_args` checks "unregistered tool" and "schema violation" against |
| `raw_response` | the provider response body as received; its presence is what makes the step `raw` in the recorder export |
| `parsed_output` | `text: str`, `tool_calls[]` (`call_id`, `name`, `raw_arguments` the exact emitted string, `parsed_arguments` the JSON parse or null, `parse_error` when the arguments were not valid JSON) |
| `finish_reason_raw`, `block_reason_raw` | the provider's own values (`length`, `max_tokens`, `MAX_TOKENS`, `content_filter`, ...) |
| `usage` | `input_tokens`, `output_tokens`, `total_tokens` |
| `stream` | `events_seen`, `ended_cleanly`, `open_tool_blocks_at_end` |

### `tool_call` payload (`ToolStep`)

| Field | Meaning |
| --- | --- |
| `name`, `call_id` | the tool name and the id linking it to the LLM step's `tool_calls[].call_id` |
| `arguments` | the arguments passed to the tool |
| `raw_output` | whatever the tool returned; non-error non-empty outputs feed `tool_output_drift` |
| `error` | error text when the tool failed (an explicit error is not `empty_tool_output`) |
| `duration_ms` | optional |

### `state_transition` payload

`state_before_hash`, `state_after_hash`, `changed_keys[]`, `node` — used by
`loop` to decide whether a repeated call made progress.

### `error` payload

`error_type` (required), `message`, `traceback`, `category`. An error whose
text mentions "recursion" (or `run_info.recursion_error`) becomes a `loop`
finding.

## Minimal example

A hand-written trace with one `raw` LLM step that was cut off mid tool call.
It validates with `whyfailed validate` (exit 0) and analyses to two confirmed
findings (`truncation`, `invalid_tool_args`) and one suspected
(`premature_termination`: the run ends there with no final text):

```json
{
  "trace_schema_version": "1",
  "run_id": "hand-built-1",
  "framework": "other",
  "source": "recorder",
  "steps": [
    {
      "step_id": "call-0",
      "index": 0,
      "type": "llm_call",
      "capture_level": "raw",
      "llm_call": {
        "provider": "openai",
        "model": "gpt-4o-mini",
        "request": {
          "messages": [{"role": "user", "content": "Issue a refund for O-1"}],
          "tools": [{"name": "issue_refund", "parameters_schema": {"type": "object", "required": ["order_id"]}}]
        },
        "raw_response": {"choices": [{"finish_reason": "length", "message": {"content": null, "tool_calls": [{"id": "c1", "function": {"name": "issue_refund", "arguments": "{\"order_id\": \"O-1\", \"amount\": 12"}}]}}]},
        "parsed_output": {
          "text": "",
          "tool_calls": [{"call_id": "c1", "name": "issue_refund", "raw_arguments": "{\"order_id\": \"O-1\", \"amount\": 12", "parse_error": "Unterminated string"}]
        },
        "finish_reason_raw": "length"
      }
    }
  ],
  "run_info": {"outcome": "completed"}
}
```

Output (`whyfailed analyze`):

```text
run trace-4cdb69f6
findings: 3 total, 2 confirmed, 1 suspected, 0 unresolved

ROOT CAUSES
  1. [suspected] Run ended without a final answer  (severity medium, id premature_termination:b13605175f)
  2. [confirmed] Invalid tool arguments (unparsable_json)  (severity high, id invalid_tool_args:7d4dd5985d)

CONFIRMED
  - truncation:97522ecd2c [confirmed] Model output truncated
  - invalid_tool_args:7d4dd5985d [confirmed] Invalid tool arguments (unparsable_json)

SUSPECTED
  - premature_termination:b13605175f [suspected] Run ended without a final answer
```

(A fuller, real trace is `examples/refund_trace.json`: 11 steps — 3 LLM calls,
1 tool call and 7 state transitions; it is generated from
`fixtures/recordings/A05_truncated_response/run.json`.)

## Validate

```bash
whyfailed validate trace.json
```

prints `path: message` for every error, e.g. `steps.2.index: index 2 is not
greater than 1 (steps must be listed in increasing index order)`, and exits
`1` on any error. On success it prints `<file>: ok (<n> steps, schema 1)` and
exits `0`.

## Producing a canonical trace

- LangGraph recorder: `export_recorder_trace(trace_or_dict)` (Python) or
  `whyfailed analyze run.json` (a recorder JSON is exported on the fly);
  see [usage.md](usage.md).
- OTel GenAI / OpenInference: `whyfailed import otel|openinference spans.json -o trace.json`.
- Hand-written: the model above. The fixtures under `fixtures/canonical/` are
  many small examples of each detector's trigger, including healthy runs that
  must produce no findings.
