# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
"""Half-open circuit breaker: one probe after cooldown, and its slot is never leaked."""

from __future__ import annotations

import asyncio

import pytest
from fastapi.testclient import TestClient

from llm_gateway.errors import (
    ProviderFault,
    ProviderRejected,
    ProviderTimeout,
    ProviderUnavailable,
)
from llm_gateway.providers import (
    AllProvidersFailed,
    ChainResult,
    CompletionRequest,
    FakeProvider,
    ProviderChain,
    RetryPolicy,
)
from tests.conftest import Clock, MakeClient

REQ = CompletionRequest("hi")


class Gated:
    """Raises or returns ``next``; while ``gate`` is cleared, calls wait inside the provider."""

    def __init__(self, name: str = "primary") -> None:
        self.name = name
        self.calls = 0
        self.next: BaseException | str = ProviderUnavailable("down")
        self.gate = asyncio.Event()
        self.gate.set()

    async def complete(self, request: CompletionRequest) -> str:
        self.calls += 1
        step = self.next
        await self.gate.wait()
        if isinstance(step, BaseException):
            raise step
        return step


def make(
    primary: Gated, clock: Clock, *, threshold: int = 2, attempts: int = 1, timeout_s: float = 5.0
) -> ProviderChain:
    return ProviderChain(
        [primary, FakeProvider("backup")],
        timeout_s=timeout_s,
        breaker_threshold=threshold,
        breaker_cooldown_s=30.0,
        clock=clock,
        retry=RetryPolicy(attempts),
    )


def first(result: ChainResult) -> str:
    return result.attempts[0].outcome


async def trip(chain: ProviderChain, primary: Gated, clock: Clock) -> None:
    """Open the primary's breaker, then let the cooldown elapse."""
    for _ in range(2):
        await chain.run(REQ)
    clock.now += 31
    primary.calls = 0


async def settle() -> None:
    for _ in range(5):
        await asyncio.sleep(0)


async def start_probe(chain: ProviderChain, primary: Gated) -> asyncio.Task[ChainResult]:
    primary.gate.clear()
    task = asyncio.create_task(chain.run(REQ))
    await settle()
    return task


@pytest.mark.parametrize("attempts", [1, 3])
def test_exactly_one_of_fifty_reaches_a_dead_provider_after_cooldown(
    clock: Clock, attempts: int
) -> None:
    async def scenario() -> None:
        primary = Gated()
        chain = make(primary, clock, attempts=attempts)
        await trip(chain, primary, clock)
        primary.gate.clear()
        tasks = [asyncio.create_task(chain.run(REQ)) for _ in range(50)]
        await settle()
        assert primary.calls == 1
        assert sum(t.done() for t in tasks) == 49  # the others did not wait for the probe
        primary.gate.set()
        results = await asyncio.gather(*tasks)
        assert primary.calls == 1  # the probe is never retried
        assert sorted(first(r) for r in results) == ["circuit_open"] * 49 + ["unavailable"]
        assert all(r.provider == "backup" for r in results)

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "error", [ProviderUnavailable("x"), ProviderTimeout("x"), ProviderFault("x")]
)
def test_failed_probe_reopens_immediately(clock: Clock, error: Exception) -> None:
    async def scenario() -> None:
        primary = Gated()
        chain = make(primary, clock)
        await trip(chain, primary, clock)
        primary.next = error
        await chain.run(REQ)
        assert chain.breaker_states()["primary"] == "open"
        clock.now += 29
        assert first(await chain.run(REQ)) == "circuit_open"
        assert primary.calls == 1
        clock.now += 2
        await chain.run(REQ)
        assert primary.calls == 2

    asyncio.run(scenario())


def test_timed_out_probe_reopens(clock: Clock) -> None:
    async def scenario() -> None:
        primary = Gated()
        chain = make(primary, clock, timeout_s=0.01)
        await trip(chain, primary, clock)
        primary.gate.clear()
        assert first(await chain.run(REQ)) == "timeout"
        assert chain.breaker_states()["primary"] == "open"

    asyncio.run(scenario())


def test_successful_probe_closes_and_resets_the_count(clock: Clock) -> None:
    async def scenario() -> None:
        primary = Gated()
        chain = make(primary, clock)
        await trip(chain, primary, clock)
        primary.next = "back"
        assert (await chain.run(REQ)).provider == "primary"
        assert chain.breaker_states()["primary"] == "closed"
        primary.next = ProviderUnavailable("x")
        await chain.run(REQ)
        assert chain.breaker_states()["primary"] == "closed"  # 1 of 2, not 1 past a trip
        await chain.run(REQ)
        assert chain.breaker_states()["primary"] == "open"

    asyncio.run(scenario())


async def assert_slot_is_free(chain: ProviderChain, primary: Gated) -> None:
    assert chain.breaker_states()["primary"] == "half_open"
    primary.gate.set()
    primary.next = "back"
    primary.calls = 0
    assert (await chain.run(REQ)).provider == "primary"
    assert primary.calls == 1
    assert chain.breaker_states()["primary"] == "closed"


def test_cancelled_probe_releases_the_slot(clock: Clock) -> None:
    async def scenario() -> None:
        primary = Gated()
        chain = make(primary, clock)
        await trip(chain, primary, clock)
        probe = await start_probe(chain, primary)
        assert primary.calls == 1
        probe.cancel()
        with pytest.raises(asyncio.CancelledError):
            await probe
        await assert_slot_is_free(chain, primary)

    asyncio.run(scenario())


@pytest.mark.parametrize("error", [ProviderRejected("no"), RuntimeError("bug")])
def test_probe_ending_without_a_verdict_releases_the_slot(
    clock: Clock, error: BaseException
) -> None:
    """A client error or an unexpected exception says nothing about the provider's health."""

    async def scenario() -> None:
        primary = Gated()
        chain = make(primary, clock)
        await trip(chain, primary, clock)
        primary.next = error
        with pytest.raises(Exception):  # noqa: B017
            await chain.run(REQ)
        await assert_slot_is_free(chain, primary)

    asyncio.run(scenario())


@pytest.mark.parametrize("late", [ProviderUnavailable("late"), "late-ok"])
def test_results_of_calls_admitted_before_the_trip_are_ignored(
    clock: Clock, late: BaseException | str
) -> None:
    """A slow call from before the breaker opened must not decide in place of the probe."""

    async def scenario() -> None:
        primary = Gated()
        chain = make(primary, clock)
        primary.next = late
        stragglers = [await start_probe(chain, primary) for _ in range(2)]  # admitted while closed
        slow_gate, primary.gate = primary.gate, asyncio.Event()
        primary.gate.set()
        primary.next = ProviderUnavailable("x")
        await trip(chain, primary, clock)
        primary.next = "back"
        probe = await start_probe(chain, primary)
        slow_gate.set()
        await asyncio.gather(*stragglers)
        assert chain.breaker_states()["primary"] == "half_open"
        assert first(await chain.run(REQ)) == "circuit_open"  # probe still holds the slot
        primary.gate.set()
        assert (await probe).provider == "primary"
        assert chain.breaker_states()["primary"] == "closed"

    asyncio.run(scenario())


def test_late_success_from_before_an_outage_does_not_reset_the_new_count(clock: Clock) -> None:
    async def scenario() -> None:
        primary = Gated()
        chain = make(primary, clock)
        primary.next = "late-ok"
        straggler = await start_probe(chain, primary)
        slow_gate, primary.gate = primary.gate, asyncio.Event()
        primary.gate.set()
        primary.next = ProviderUnavailable("x")
        await trip(chain, primary, clock)
        primary.next = "back"
        await chain.run(REQ)  # successful probe
        primary.next = ProviderUnavailable("x")
        await chain.run(REQ)  # 1 of 2 since recovery
        slow_gate.set()
        await straggler
        await chain.run(REQ)
        assert chain.breaker_states()["primary"] == "open"

    asyncio.run(scenario())


def test_probe_cancelled_among_concurrent_requests(clock: Clock) -> None:
    async def scenario() -> None:
        primary = Gated()
        chain = make(primary, clock)
        await trip(chain, primary, clock)
        probe = await start_probe(chain, primary)
        assert first(await chain.run(REQ)) == "circuit_open"  # skipped, and frees nothing
        assert first(await chain.run(REQ)) == "circuit_open"
        probe.cancel()
        await asyncio.gather(probe, return_exceptions=True)
        await assert_slot_is_free(chain, primary)

    asyncio.run(scenario())


def test_all_providers_skipped_is_unavailable(clock: Clock) -> None:
    async def scenario() -> None:
        primary = Gated()
        chain = ProviderChain([primary], timeout_s=5, breaker_threshold=1, clock=clock)
        with pytest.raises(AllProvidersFailed):
            await chain.run(REQ)
        clock.now += 31
        probe = await start_probe(chain, primary)
        with pytest.raises(AllProvidersFailed) as info:
            await chain.run(REQ)
        assert [a.outcome for a in info.value.attempts] == ["circuit_open"]
        probe.cancel()
        await asyncio.gather(probe, return_exceptions=True)

    asyncio.run(scenario())


def breakers(client: TestClient) -> object:
    return client.get("/ready").json()["breakers"]


def generate(client: TestClient) -> None:
    assert client.post("/v1/generate", json={"prompt": "hi"}).status_code == 200


def test_ready_reports_each_breaker_state(make_client: MakeClient, clock: Clock) -> None:
    client, providers = make_client("unavailable", "ok")
    assert breakers(client) == {"p0": "closed", "p1": "closed"}
    generate(client)
    generate(client)
    assert breakers(client) == {"p0": "open", "p1": "closed"}
    clock.now += 31
    assert breakers(client) == {"p0": "half_open", "p1": "closed"}
    assert providers[0].calls == 2  # reading readiness never probes
    providers[0].mode = "ok"
    generate(client)
    assert breakers(client) == {"p0": "closed", "p1": "closed"}


def test_probe_is_capped_by_the_retry_deadline(clock: Clock) -> None:
    async def scenario() -> None:
        primary = Gated()
        primary.gate.clear()  # hangs
        chain = ProviderChain(
            [primary, FakeProvider("backup")],
            timeout_s=30.0,
            breaker_threshold=1,
            breaker_cooldown_s=30.0,
            clock=clock,
            retry=RetryPolicy(max_attempts=3, deadline_s=0.05),
        )
        async with asyncio.timeout(2.0):
            await chain.run(REQ)
            clock.now += 31
            primary.calls = 0
            result = await chain.run(REQ)
        assert primary.calls == 1
        assert [(a.provider, a.outcome) for a in result.attempts] == [
            ("primary", "timeout"),
            ("backup", "ok"),
        ]

    asyncio.run(scenario())
