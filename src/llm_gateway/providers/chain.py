from __future__ import annotations

import asyncio
import math
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, replace

from llm_gateway.errors import (
    GatewayError,
    ProviderError,
    ProviderFault,
    ProviderRejected,
    ProviderTimeout,
)
from llm_gateway.providers.base import CompletionRequest, Provider
from llm_gateway.providers.breaker import BreakerState, CircuitBreaker


@dataclass(frozen=True, slots=True)
class Attempt:
    provider: str
    outcome: str  # ok | timeout | unavailable | provider_fault | rejected | circuit_open


@dataclass(frozen=True, slots=True)
class ChainResult:
    text: str
    provider: str
    attempts: tuple[Attempt, ...]


MAX_RETRY_ATTEMPTS = 10


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    """Opt-in retry of the *same* provider for transient failures before failing over.

    ``max_attempts`` counts tries per provider per request (1 = no retry, the default).
    ``backoff_s`` is a fixed pause between tries. ``deadline_s`` bounds the total time spent on
    one provider for one request: no retry starts unless time remains after its pause, and every
    try's timeout is capped to what is left of the budget (the first try gets all of it).
    """

    max_attempts: int = 1
    backoff_s: float = 0.0
    deadline_s: float | None = None

    def __post_init__(self) -> None:
        attempts: object = self.max_attempts
        if (
            isinstance(attempts, bool)
            or not isinstance(attempts, int)  # pyright: ignore[reportUnnecessaryIsInstance]
            or not 1 <= attempts <= MAX_RETRY_ATTEMPTS
        ):
            raise ValueError(f"retry max_attempts must be an int in [1, {MAX_RETRY_ATTEMPTS}]")
        if not math.isfinite(self.backoff_s) or self.backoff_s < 0:
            raise ValueError("retry backoff_s must be finite and >= 0")
        if self.deadline_s is not None and (
            not math.isfinite(self.deadline_s) or self.deadline_s <= 0
        ):
            raise ValueError("retry deadline_s must be finite and > 0")


class ProviderChain:
    """Try providers in order with a per-call timeout and a per-provider circuit breaker.

    Retryable failures (timeout, 5xx, 429, bad response) move on to the next provider.
    So does a provider fault (401, 403, 404), which is never retried on the same provider.
    A rejection (400, 413, 422 and other 4xx) stops the chain: it is about the request itself.

    With a ``RetryPolicy`` of more than one attempt, a transient failure (timeout or retryable
    error) is first retried on the same provider, within the policy's attempt and deadline
    bounds; every try is recorded as its own ``Attempt``. The breaker counts the final outcome
    of a provider for a request (one failure after retries are exhausted, one success reset),
    not each individual try. Rejections and provider faults are never retried.

    After the cooldown the breaker is half-open: one request probes the provider with a single
    try (still capped by ``deadline_s``) and the others skip it until that probe ends.
    """

    def __init__(
        self,
        providers: Sequence[Provider],
        *,
        timeout_s: float,
        breaker_threshold: int = 3,
        breaker_cooldown_s: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
        retry: RetryPolicy | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        if not providers:
            raise ValueError("at least one provider is required")
        self._providers = tuple(providers)
        self._timeout_s = timeout_s
        self._clock = clock
        self._retry = retry or RetryPolicy()
        self._sleep = sleep
        self._breakers = {
            p.name: CircuitBreaker(
                threshold=breaker_threshold, cooldown_s=breaker_cooldown_s, clock=clock
            )
            for p in providers
        }

    @property
    def retry(self) -> RetryPolicy:
        return self._retry

    @property
    def provider_names(self) -> tuple[str, ...]:
        return tuple(p.name for p in self._providers)

    def breaker_states(self) -> dict[str, BreakerState]:
        return {name: breaker.state for name, breaker in self._breakers.items()}

    def _may_retry(self, started: float, policy: RetryPolicy) -> bool:
        if policy.deadline_s is None:
            return True
        return self._clock() + policy.backoff_s < started + policy.deadline_s

    async def run(self, request: CompletionRequest) -> ChainResult:
        attempts: list[Attempt] = []
        for provider in self._providers:
            name = provider.name
            breaker = self._breakers[name]
            permit = breaker.acquire()
            if permit is None:
                attempts.append(Attempt(name, "circuit_open"))
                continue
            try:
                policy = replace(self._retry, max_attempts=1) if permit.probe else self._retry
                started = self._clock()
                for attempt_no in range(1, policy.max_attempts + 1):
                    timeout_s = self._timeout_s
                    if policy.deadline_s is not None:
                        timeout_s = min(timeout_s, started + policy.deadline_s - self._clock())
                    try:
                        async with asyncio.timeout(timeout_s):
                            text = await provider.complete(request)
                    except (TimeoutError, ProviderTimeout):
                        outcome = "timeout"
                    except ProviderFault:
                        attempts.append(Attempt(name, "provider_fault"))
                        break
                    except ProviderError as error:
                        if isinstance(error, ProviderRejected) or not error.retryable:
                            attempts.append(Attempt(name, "rejected"))
                            raise _RejectedError(tuple(attempts)) from error
                        outcome = "unavailable"
                    else:
                        breaker.success(permit)
                        attempts.append(Attempt(name, "ok"))
                        return ChainResult(text, name, tuple(attempts))
                    attempts.append(Attempt(name, outcome))
                    if attempt_no == policy.max_attempts or not self._may_retry(started, policy):
                        break
                    if policy.backoff_s > 0:
                        await self._sleep(policy.backoff_s)
                breaker.failure(permit)
            finally:
                breaker.release(permit)  # no-op once success or failure has settled it
        raise AllProvidersFailed(tuple(attempts))

    async def aclose(self) -> None:
        for provider in self._providers:
            closer = getattr(provider, "aclose", None)
            if closer is not None:
                await closer()


class AllProvidersFailed(GatewayError):
    def __init__(self, attempts: tuple[Attempt, ...]) -> None:
        super().__init__(503, "providers_unavailable", "No provider could answer the request")
        self.attempts = attempts


class _RejectedError(GatewayError):
    def __init__(self, attempts: tuple[Attempt, ...]) -> None:
        super().__init__(502, "upstream_rejected", "The upstream provider rejected the request")
        self.attempts = attempts
