"""The configured provider timeout, not httpx's 5 s default, bounds an upstream call."""

from __future__ import annotations

import asyncio
import json

import pytest

from llm_gateway.providers import (
    AllProvidersFailed,
    CompletionRequest,
    OpenAICompatProvider,
    build_chain,
)
from llm_gateway.settings import Settings


async def _call(delay_s: float, timeout_s: float) -> tuple[str, float]:
    """Run the configured chain against a loopback upstream that answers after ``delay_s``."""
    body = json.dumps({"choices": [{"message": {"content": "pong"}}]}).encode()

    async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            await reader.read(65536)
            await asyncio.sleep(delay_s)
            head = f"HTTP/1.1 200 OK\r\ncontent-length: {len(body)}\r\nconnection: close\r\n\r\n"
            writer.write(head.encode() + body)
            await writer.drain()
        finally:
            writer.close()

    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    chain = build_chain(
        Settings.from_env(
            {
                "LLM_GATEWAY_PROVIDERS": "openai-compatible",
                "LLM_GATEWAY_UPSTREAM_BASE_URL": f"http://127.0.0.1:{port}/v1",
                "LLM_GATEWAY_UPSTREAM_MODEL": "m",
                "LLM_GATEWAY_PROVIDER_TIMEOUT_S": str(timeout_s),
            }
        )
    )
    loop = asyncio.get_running_loop()
    started = loop.time()
    try:
        outcome = (await chain.run(CompletionRequest("hi", None, 8))).attempts[-1].outcome
    except AllProvidersFailed as error:
        outcome = error.attempts[-1].outcome
    elapsed = loop.time() - started
    await chain.aclose()
    server.close()
    return outcome, elapsed


def test_upstream_slower_than_httpx_default_succeeds_within_the_configured_timeout() -> None:
    # One real 6 s wait: httpx cuts at 5 s unless the client is configured.
    outcome, elapsed = asyncio.run(_call(delay_s=6.0, timeout_s=30))
    assert outcome == "ok"
    assert 5.5 < elapsed < 30


def test_configured_timeout_below_the_upstream_delay_still_cuts_the_call() -> None:
    outcome, elapsed = asyncio.run(_call(delay_s=2.0, timeout_s=0.3))
    assert outcome == "timeout"
    assert elapsed < 1.5


def test_direct_use_keeps_a_finite_client_timeout() -> None:
    provider = OpenAICompatProvider(base_url="http://upstream/v1", model="m")
    timeout = provider._client.timeout  # pyright: ignore[reportPrivateUsage]
    assert timeout.read == 60.0 and timeout.connect == 5.0
    asyncio.run(provider.aclose())


@pytest.mark.parametrize(
    "env",
    [
        {
            "LLM_GATEWAY_PROVIDERS": "openai-compatible",
            "LLM_GATEWAY_UPSTREAM_BASE_URL": "http://upstream/v1",
            "LLM_GATEWAY_UPSTREAM_MODEL": "m",
        },
        {
            "LLM_GATEWAY_PROVIDERS": "local",
            "LLM_GATEWAY_UPSTREAM_LOCAL_BASE_URL": "http://upstream/v1",
            "LLM_GATEWAY_UPSTREAM_LOCAL_MODEL": "m",
        },
    ],
)
def test_build_chain_passes_the_configured_timeout_to_the_client(env: dict[str, str]) -> None:
    chain = build_chain(Settings.from_env({**env, "LLM_GATEWAY_PROVIDER_TIMEOUT_S": "600"}))
    provider = chain._providers[0]  # pyright: ignore[reportPrivateUsage]
    assert isinstance(provider, OpenAICompatProvider)
    timeout = provider._client.timeout  # pyright: ignore[reportPrivateUsage]
    assert timeout.read == 600.0 and timeout.connect == 5.0
    asyncio.run(chain.aclose())
