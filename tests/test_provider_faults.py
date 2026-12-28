"""401/403/404 are the provider's fault (fail over); 400/413/422 are the request's (stop)."""

from __future__ import annotations

import asyncio

import httpx
import pytest

from llm_gateway.providers import (
    AllProvidersFailed,
    CompletionRequest,
    FakeProvider,
    OpenAICompatProvider,
    ProviderChain,
    RetryPolicy,
)


def upstream(status: int, calls: list[int]) -> OpenAICompatProvider:
    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(status)
        return httpx.Response(status, text="SECRET-BODY")

    return OpenAICompatProvider(
        base_url="http://primary/v1", model="m", api_key="SECRET-KEY", name="primary",
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )  # fmt: skip


@pytest.mark.parametrize("status", [401, 403, 404])
def test_provider_fault_fails_over_without_same_provider_retry(status: int) -> None:
    calls: list[int] = []
    chain = ProviderChain(
        [upstream(status, calls), FakeProvider("backup")],
        timeout_s=1,
        retry=RetryPolicy(3),
    )
    result = asyncio.run(chain.run(CompletionRequest("hi")))
    assert [(a.provider, a.outcome) for a in result.attempts] == [
        ("primary", "provider_fault"),
        ("backup", "ok"),
    ]
    assert len(calls) == 1
    assert "SECRET" not in repr(result)


@pytest.mark.parametrize("status", [401, 403, 404])
def test_provider_fault_counts_for_the_breaker(status: int) -> None:
    calls: list[int] = []
    chain = ProviderChain(
        [upstream(status, calls), FakeProvider("backup")], timeout_s=1, breaker_threshold=2
    )

    async def three() -> str:
        for _ in range(2):
            await chain.run(CompletionRequest("hi"))
        return (await chain.run(CompletionRequest("hi"))).attempts[0].outcome

    assert asyncio.run(three()) == "circuit_open"
    assert len(calls) == 2


def test_provider_fault_everywhere_is_providers_unavailable() -> None:
    chain = ProviderChain([upstream(401, [])], timeout_s=1)
    with pytest.raises(AllProvidersFailed) as info:
        asyncio.run(chain.run(CompletionRequest("hi")))
    assert "SECRET" not in str(info.value) + repr(info.value.attempts)


@pytest.mark.parametrize("status", [400, 413, 422])
def test_request_fault_stops_the_chain(status: int) -> None:
    backup = FakeProvider("backup")
    chain = ProviderChain([upstream(status, []), backup], timeout_s=1)
    with pytest.raises(Exception) as info:
        asyncio.run(chain.run(CompletionRequest("hi")))
    assert getattr(info.value, "code", None) == "upstream_rejected"
    assert backup.calls == 0


@pytest.mark.parametrize(
    "url",
    ["http://10.0.0.300/v1", "http://xn--a/v1", "http://xn--zz--/v1", "http://[v1.a]/v1"],
)
def test_unusable_url_at_request_time_fails_over_and_counts(url: str) -> None:
    primary = OpenAICompatProvider(base_url=url, model="m", name="primary")
    chain = ProviderChain([primary, FakeProvider("backup")], timeout_s=1, breaker_threshold=1)

    async def twice() -> list[str]:
        first = await chain.run(CompletionRequest("hi"))
        second = await chain.run(CompletionRequest("hi"))
        await chain.aclose()
        return [first.attempts[0].outcome, second.attempts[0].outcome]

    assert asyncio.run(twice()) == ["provider_fault", "circuit_open"]
