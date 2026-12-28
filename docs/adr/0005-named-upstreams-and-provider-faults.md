# ADR 0005: named upstreams and provider faults (amends ADR 0001)

Status: accepted.

## Context

Only one `openai-compatible` upstream could be configured, so hosted-to-local fallback was impossible. Every `4xx` also stopped the chain, so a revoked key on the first provider failed requests that a healthy backup could have served.

## Decision

- Any name in `LLM_GATEWAY_PROVIDERS` other than `fake` and `openai-compatible` is a named upstream, read from `LLM_GATEWAY_UPSTREAM_<NAME>_BASE_URL`, `_MODEL` and `_API_KEY`. The unnamed variables keep working.
- Names match `[a-z][a-z0-9_]{0,31}` and are unique. Bad or missing values stop startup; errors name the variable or list position, never the value.
- Each upstream has its own HTTP client and header. There is no key inheritance between entries.
- `401`, `403`, `404` are provider faults (`provider_fault`): try the next provider, count one breaker failure, never retry the same one.
- `400`, `413` and `422` stop the chain: they are about the request. By rule, so does every other `4xx` except `401`, `403`, `404` and `429`, including `402` and `408`, which need not be the request's fault.
- A base URL the HTTP client cannot use is rejected at startup; if one still fails at request time it is a provider fault.

## Consequences

- With a single upstream, `401`/`403`/`404` now return `503 providers_unavailable` instead of `502 upstream_rejected`.
- A misconfigured primary can be masked by a healthy backup, at the backup's cost. Watch for `provider_fault` in the logs.
- A `403` caused by the request itself (for example provider content moderation) also fails over: the content is sent to the next provider, and it counts towards the first provider's breaker, so repeated such requests can open it.
- A `404` caused by the requested resource rather than the provider's setup would also fail over; this adapter only calls one fixed path with a configured model.

Alternative considered: a config file listing providers. Rejected: a new format and parser for what environment variables already express.
