# ADR 0006: half-open circuit breaker (amends ADR 0001 and ADR 0004)

Status: accepted.

## Context

When the cooldown elapsed, the breaker simply closed again with a failure count of zero. Every concurrent request then reached a provider that might still be dead, each could wait a full timeout, and it took `threshold` new failures to open the breaker again.

## Decision

- Each provider's breaker is `closed`, `open` or `half_open`. It becomes `half_open` when the cooldown of an open breaker elapses.
- In `half_open` exactly one request, the probe, calls the provider. The others skip it with `circuit_open`; they do not wait for the probe.
- A probe that succeeds closes the breaker and resets the count. A probe that fails (timeout, retryable error or provider fault) reopens it for a full cooldown at once.
- The probe is a single try: it is never retried, but the retry deadline still caps it.
- A probe that ends without a verdict (rejected request, cancellation, unexpected exception) frees the slot and leaves the breaker `half_open`, so the next request probes. The slot is released in a `finally` block.
- Calls admitted before the breaker last opened or closed are ignored when they finish: a straggler cannot open, close or reset it.
- `/ready` reports each state under `breakers`. Reading it never probes, and `status` stays `ready` whatever the states are.

## Consequences

- A dead provider costs at most one waiting request per cooldown, in each process.
- A recovered provider gets no other traffic until its probe returns, which can take up to the provider timeout.
- A probe rejected as a bad request does not close the breaker, although the provider answered.
- Under repeated cancellations or client errors the provider is probed again each time, still one call at a time.
- The gateway does not stream. If it starts to, a probe must also release its slot when the stream is abandoned.

Alternative considered: admit a few probes, or ramp traffic back up. Rejected: more state and settings than the problem needs.
