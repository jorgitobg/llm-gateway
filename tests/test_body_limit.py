"""The body limit holds while reading, so it does not depend on Content-Length (GW17).

Driven at the ASGI level: only there can receive calls and response messages be counted.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, MutableMapping
from typing import Any

import pytest
from fastapi.responses import StreamingResponse

from llm_gateway.app import create_app
from llm_gateway.providers import FakeProvider, ProviderChain
from llm_gateway.settings import Settings

CFG = Settings(max_prompt_chars=100)
CAP = CFG.max_body_bytes
CHUNK = 1000
Message = MutableMapping[str, Any]


def _app() -> Any:
    chain = ProviderChain(
        [FakeProvider("p0")], timeout_s=1.0, breaker_threshold=2, breaker_cooldown_s=30.0
    )
    return create_app(chain=chain, settings=CFG)


def _chunks(body: bytes, size: int = CHUNK) -> list[Message]:
    parts = [body[i : i + size] for i in range(0, len(body), size)] or [b""]
    return [
        {"type": "http.request", "body": part, "more_body": i < len(parts) - 1}
        for i, part in enumerate(parts)
    ]


def _call(
    app: Any, messages: list[Message], path: str = "/v1/generate", method: str = "POST"
) -> tuple[list[Message], int]:
    """Run one request without Content-Length; return what was sent and the receive count."""
    scope: dict[str, Any] = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "root_path": "",
        "query_string": b"",
        "headers": [(b"content-type", b"application/json")],
        "client": ("127.0.0.1", 1),
        "server": ("test", 80),
    }
    pending = iter(messages)
    received = 0
    sent: list[Message] = []

    async def receive() -> Message:
        nonlocal received
        message = next(pending, None)
        if message is None:
            await asyncio.Event().wait()  # a silent client: nothing more ever arrives
        assert message is not None
        received += 1
        return message

    async def send(message: Message) -> None:
        sent.append(message)

    async def run() -> None:
        await asyncio.wait_for(app(scope, receive, send), timeout=5)

    asyncio.run(run())
    return sent, received


def _status(sent: list[Message]) -> int:
    starts = [m for m in sent if m["type"] == "http.response.start"]
    assert len(starts) == 1
    return starts[0]["status"]


def _body(sent: list[Message]) -> bytes:
    return b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("POST", "/v1/generate"),
        ("POST", "/v1/summarize"),
        ("POST", "/v1/chat/completions"),
        ("GET", "/health"),
        ("GET", "/ready"),
        ("POST", "/nope"),
    ],
)
def test_over_cap_stops_reading_at_the_cap(method: str, path: str) -> None:
    messages = _chunks(b"a" * (CAP * 50))

    sent, received = _call(_app(), messages, path, method)

    assert _status(sent) == 413
    assert json.loads(_body(sent))["error"]["code"] == "payload_too_large"
    assert received == CAP // CHUNK + 1  # the chunk that passes the cap is the last one read
    headers = dict(sent[0]["headers"])
    assert headers[b"connection"] == b"close"
    assert headers[b"x-request-id"]


def test_under_cap_chunked_request_works() -> None:
    body = json.dumps({"prompt": "hello"}).encode()

    sent, _ = _call(_app(), _chunks(body, 3))

    assert _status(sent) == 200
    assert json.loads(_body(sent))["provider"] == "p0"


@pytest.mark.parametrize(("extra", "expected"), [(0, 200), (1, 413)])
def test_cap_is_inclusive(extra: int, expected: int) -> None:
    body = json.dumps({"prompt": "hello"}).encode()
    body += b" " * (CAP + extra - len(body))

    sent, _ = _call(_app(), _chunks(body))

    assert _status(sent) == expected


def test_disconnect_mid_body_does_not_run_the_request() -> None:
    body = json.dumps({"prompt": "hello"}).encode()  # complete JSON, but the body never ended
    messages: list[Message] = [
        {"type": "http.request", "body": body, "more_body": True},
        {"type": "http.disconnect"},
    ]

    sent, _ = _call(_app(), messages)

    assert _status(sent) == 400  # what the framework answers for an aborted body


def test_streaming_response_is_passed_through_chunk_by_chunk() -> None:
    app = _app()

    async def parts() -> AsyncIterator[bytes]:
        yield b"one"
        yield b"two"

    @app.get("/stream")
    async def stream() -> StreamingResponse:
        return StreamingResponse(parts())

    sent, _ = _call(app, _chunks(b""), "/stream", "GET")

    assert _status(sent) == 200
    assert [m["body"] for m in sent if m.get("body")] == [b"one", b"two"]
