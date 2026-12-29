"""Enforce the body limit on bytes received, not only on the declared Content-Length."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable

from starlette.types import ASGIApp, Message, Receive, Scope, Send


class BodyLimitMiddleware:
    """Read the body up to ``max_bytes`` before the app runs, then replay it.

    Reading first covers endpoints that never look at the body, and means the 413 can never
    collide with a response the app has already started. ``send`` is not wrapped, so responses
    stream as before. At most ``max_bytes`` plus one received chunk is held.
    """

    def __init__(
        self, app: ASGIApp, *, max_bytes: int, too_large: Callable[[Scope], ASGIApp]
    ) -> None:
        self.app = app
        self.max_bytes = max_bytes
        self.too_large = too_large

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        body = bytearray()
        more_body = True
        disconnect: Message | None = None
        while more_body:
            message = await receive()
            if message["type"] == "http.disconnect":
                disconnect = message
                break
            body += message.get("body", b"")
            if len(body) > self.max_bytes:
                await self.too_large(scope)(scope, receive, send)
                return
            more_body = message.get("more_body", False)

        payload = bytes(body)
        body.clear()  # do not keep a second copy while the app runs
        replay: deque[Message] = deque(
            [{"type": "http.request", "body": payload, "more_body": more_body}]
        )
        if disconnect is not None:
            replay.append(disconnect)

        async def replayed() -> Message:
            return replay.popleft() if replay else await receive()

        await self.app(scope, replayed, send)
