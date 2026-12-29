# ADR 0003: A minimal `/v1/chat/completions` endpoint

Status: accepted (2026-11-20), amended 2026-12-29 (native messages and tool calls)

## Context

Clients such as [agent-harness](https://github.com/jorgitobg/agent-harness) already speak the OpenAI
chat-completions dialect. The gateway only offered `/v1/generate` (`{prompt, system}`), so putting it in
front of such a client meant writing a bespoke adapter on the client side.

## Decision

Add `POST /v1/chat/completions`, a deliberately small subset:

- accepts `messages` (roles `system`, `user`, `assistant`, `tool`; string content only), optional `tools`
  (`type: function`), `max_tokens`, and `model` (accepted for compatibility, ignored: the provider chain
  decides). The response `model` field names the provider that actually answered, so a fallback is visible.
- the provider port takes the native messages and tool definitions and returns text or tool calls. The
  OpenAI-compatible adapter forwards roles and tools unchanged. A flat `role: text` rendering travels
  alongside for providers that cannot use messages (the offline fake).
- tool calls come back with `finish_reason: "tool_calls"`; `arguments` is passed through as a string,
  neither parsed nor checked against the schema. The gateway never executes a tool.
- malformed upstream tool calls are a provider fault (no retry, next provider). Upstream tool names
  must match the same pattern as request tool names, and text that cannot be encoded as UTF-8 is a provider fault.
- tool calls cut off by the token budget (`finish_reason: "length"`) are never returned: `422 tool_calls_truncated`,
  attempt outcome `truncated`. No retry, no fallback and no circuit breaker count: the caller's `max_tokens`
  (or the output cap) causes it, so a healthy provider must not be taken out of rotation for it.
- explicit `null` `tool_call_id` / `tool_calls`, and an assistant's `refusal: null`, are accepted and not
  forwarded (assistant `content: null` is).
- `max_tokens` can lower, never raise, the configured output cap.
- bounds: message count (`LLM_GATEWAY_MAX_MESSAGES`, 100), number of tools (`LLM_GATEWAY_MAX_TOOLS`, 32)
  and total characters (`LLM_GATEWAY_MAX_PROMPT_CHARS`: all content, call ids, names, arguments and tool
  definitions) give `413`; JSON nested past 32 levels, non-finite numbers and unencodable text give `422`.
  A tool-call reply over `LLM_GATEWAY_MAX_OUTPUT_CHARS` is `502`, never truncated.
- it reuses the provider chain, circuit breaker and content-free logging (tests assert that a marker in
  message text or tool arguments appears in no log record).

## Refused on purpose

- `stream: true` -> `422 streaming_not_supported`, with or without tools. `tool_choice`,
  `parallel_tool_calls`, message `name`, content parts and every other unknown field fail validation.
  Nothing reaches a provider.
- No `usage` block: the gateway does not count tokens, and inventing numbers would be worse than none.

## Trade-offs

- One wire dialect (OpenAI) is the port's message format; a provider with another one must translate.
- The total-character bound covers the whole transcript (before, system and turns were bounded separately),
  so long tool loops need a larger `LLM_GATEWAY_MAX_PROMPT_CHARS`.
- A fallback mid-conversation hands one model's tool calls to another.
- Client-side token budgets in the harness see zero usage, so token and cost budgets cannot trip. Step and
  time budgets still apply.
- The breaker is still per process (ADR 0001): the demo shows one process learning that a provider is down.
