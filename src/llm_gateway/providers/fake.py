from __future__ import annotations

import asyncio
from typing import Literal

from llm_gateway.errors import ProviderRejected, ProviderUnavailable
from llm_gateway.providers.base import CompletionRequest, Reply, ToolCall, ToolCalls

Mode = Literal["ok", "hang", "unavailable", "rejected"]


class FakeProvider:
    """Deterministic offline provider with simulated failure modes. Keeps no request content."""

    def __init__(
        self, name: str = "fake", mode: Mode = "ok", *, tool_call: ToolCall | None = None
    ) -> None:
        self.name = name
        self.mode: Mode = mode
        self.calls = 0
        self._tool_call = tool_call  # scripted: returned once, to a request with tools

    async def complete(self, request: CompletionRequest) -> Reply:
        self.calls += 1
        if self.mode == "hang":
            await asyncio.sleep(3600)
        if self.mode == "unavailable":
            raise ProviderUnavailable("simulated outage")
        if self.mode == "rejected":
            raise ProviderRejected("simulated rejection")
        if self._tool_call and request.tools:
            call, self._tool_call = self._tool_call, None
            return ToolCalls((call,))
        return f"[{self.name}] completion for a {len(request.prompt)}-character prompt"
