# Capture Audit — recorder vs. four capture requirements

Scope: the LangGraph recorder (`agent_forensics/capture.py` +
`agent_forensics/processor.py`) audited against the four requirements that the
A08 real-world failure (tool call stuck in the reasoning channel) depends on.
This is an audit, not a rewrite: every gap below was tested against a real
recording before being listed. Re-run the evidence with:

```
python -m fixtures.agents run A08_empty_response_no_tool_call
python -m fixtures.agents evaluate
python -m pytest -q tests/test_fixture_agents.py tests/test_reasoning_channel_tool_call.py
```

All measurements below come from the committed golden
`fixtures/recordings/A08_empty_response_no_tool_call/run.json` (the recorded trace
before normalisation). "Verified" means the value was read out of that trace or
produced by a probe script, not inferred from code.

## Summary

| # | Requirement | Status | Evidence location |
| --- | --- | --- | --- |
| 1 | Fully assembled prompt exactly as sent | **Met** | `llm_calls[].prompts.messages` |
| 2 | LLM request + raw response, including provider extras | **Met** | `llm_calls[].responses...message.additional_kwargs` |
| 3 | State transitions and state diffs | **Met** | `state_history[].values`, `nodes[].state_updates` |
| 4 | Errors and exceptions | **Met** (no error on A08 by design) | `trace.errors`, `trace.had_error` |

No recorder code was changed for Task 1. The two facts that looked like
potential gaps were checked and were **not** gaps (details below). The one
analysis-layer defect found in this work — a CONFIRMED empty/shape finding being
silently downgraded to SUSPECTED — was fixed in `analysis/llm_response.py`
(see "Findings" §5).

## Requirement 1 — fully assembled prompt, exactly as sent

- Field: `llm_calls[].prompts.messages` (a list of recorded messages; the
  recorder stores the message list the model was called with, not a template).
- Verified on A08 step 0: **2** messages, roles `["system", "human"]`, the human
  content is the verbatim user request.
- The prompt is captured at `on_chat_model_start` from the event's `messages`
  (`processor._normalize_prompts`), so it is the assembled list the model
  received, including prior tool/system messages in multi-turn runs.
- **Gap: none.**

## Requirement 2 — LLM request and raw response, including provider extras

This is the requirement the forum case hinges on: the raw provider response must
keep `reasoning_content` even though the parsed `AIMessage` drops the call.

- Request fields present on `llm_calls[]`: `model_name`, `max_tokens`,
  `temperature`, `tool_choice`, `response_format`, `bound_tools`,
  `bound_tools_source`, `token_usage`, `generation_info`.
- Raw response: `llm_calls[].responses` is `jsonable_encoder` of the recorded
  output. For A08 step 0 the recorded message keeps
  `additional_kwargs.reasoning_content ==
  'to=functions.get_refund_policy {"policy_id": "standard"}'` **alongside**
  `content == ""` and `tool_calls == []`. So the parsed message and the raw
  provider extra are both present and distinguishable.
- The same string is also present verbatim in `trace.raw_events`
  (`on_chat_model_end` payload), the untruncated source of truth.
- Parsed message: `analysis/extract.py:get_primary_message` reads the nested
  (`generations[0][0].message`) or flat shape; `get_visible_text` /
  `get_tool_calls` read `content` / `tool_calls`.
- Finish reason and usage are recoverable:
  - `finish_reason == "stop"` resolves through `get_finish_reason`, which reads
    `generation_info`, then `message.response_metadata`, then `llm_output`.
    **Note:** the scripted model emits `finish_reason` in
    `message.response_metadata`, and `LLMCall.generation_info` is left `{}`
    because `processor._on_llm_end` only sets `generation_info` when the output
    is a `ChatResult` with `generations`; a flat message dict keeps it in
    `response_metadata`. `get_finish_reason` handles both, so this is not a gap.
  - `token_usage == {input_tokens: 12467, output_tokens: 428, total_tokens:
    12895}` is recorded.
- `bound_tools` is populated (`graph_tool_node`, 5 tools) **even when the model
  returns no tool_calls** — verified with a probe on a graph whose only turn is
  empty. R20 relies on this.
- **Gap: none.** `additional_kwargs` extras survive `model_dump(mode="json")`
  and are not stripped by the processor.

## Requirement 3 — state transitions and state diffs

- `trace.state_history[]`: **6** entries for A08, each a recorded checkpoint
  `StateSnapshot.values`.
- Per-node transition diff: `nodes[].state_updates` is recorded for the nodes
  that changed state (`context`, `agent`, `fallback`, `finalize`) and empty for
  routing nodes — i.e. the recorder stores the transition, not just the final
  values.
- `state_capture_status == "ok"`; `final_state` has the expected keys
  (`customer_id, messages, order_id, resolution, status`).
- **Gap: none.** (State *diffing* between snapshots is left to analysis; the
  recorder records each snapshot and each node's update, which is what the
  detectors consume.)

## Requirement 4 — errors and exceptions

- Fields: `trace.errors[]` (`ErrorRecord`), `trace.had_error`, and the terminal
  flags `completed` / `failed` / `incomplete` / `gap_reason`.
- A08 by design has **no error**: `had_error == False`, `errors == 0`,
  `completed == True`, `failed == False`, `incomplete == False`. That is the
  point — the failure is silent, so it must be inferred from the response shape,
  which is exactly what R05 and R20 do. The absence of an error record is
  itself signal that a run "completed" while producing an unusable answer.
- Accepted capture limits (already documented in `AGENTS.md`): an exception a
  user catches inside their own node produces no event and is not recorded; a
  node calling an LLM/HTTP client directly (bypassing LangChain) emits no
  callbacks beyond `on_chain_start/end`.
- **Gap: none** within the LangChain callback boundary.

## Findings (analysis/tooling defects surfaced by this work)

1. **CONFIRMED empty/shape findings were silently downgraded to SUSPECTED.**
   `analysis/llm_response.py:_make` escalates a CONFIRMED finding when the
   owning node recorded `state_updates` — any state update, regardless of
   whether it carries this output. Because an agent node always records
   `messages` with the (empty) model output, R05 came out `SUSPECTED` even
   though the empty message is directly recorded. Fix: the escalation now
   requires a non-blank evidence excerpt to literally appear in the recorded
   `state_updates`. Blank content cannot be "consumed downstream", so R05 on A08
   is now `CONFIRMED`. This also corrected the same latent downgrade on A05's
   truncation rules (now CONFIRMED). See `tests/test_fixture_agents.py::
   test_a08_caught_by_empty_and_reasoning_channel_rules`.

2. **`finish_reason` location varies by output shape.** `LLMCall.generation_info`
   is only populated for ChatResult-shaped output; flat message output keeps
   `finish_reason` in `message.response_metadata`. Readers must use
   `get_finish_reason` (which probes both). Not a capture gap, but a trap for
   anyone reading the raw field directly.

New rule coverage added with A08: **R20 `reasoning_channel_tool_call`**
(`analysis/llm_response.py`) — SUSPECTED when a configurable reasoning/analysis
extra (`AnomalyConfig.reasoning_call_fields`) contains a call-shaped substring
(`AnomalyConfig.reasoning_call_pattern`, named group `tool`) naming a declared
(bound) tool while the parsed message has no tool_calls; UNRESOLVED when the
named tool is not in `bound_tools` (the name may simply be unrecorded).
