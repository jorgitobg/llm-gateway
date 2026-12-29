from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol


@dataclass(frozen=True, slots=True)
class CompletionRequest:
    prompt: str
    system: str | None = None
    max_tokens: int = 512
    # Native chat transcript and tool definitions, OpenAI-shaped. When ``messages`` is set it
    # replaces ``prompt``/``system``, which remain as a flat rendering for text-only providers.
    messages: tuple[Mapping[str, Any], ...] | None = None
    tools: tuple[Mapping[str, Any], ...] | None = None


@dataclass(frozen=True, slots=True)
class ToolCall:
    id: str
    name: str
    arguments: str  # the JSON text the model produced, passed through unparsed


@dataclass(frozen=True, slots=True)
class ToolCalls:
    calls: tuple[ToolCall, ...]
    content: str | None = None


Reply = str | ToolCalls


class Provider(Protocol):
    """Provider port. Implementations raise ProviderError subclasses with content-free messages."""

    name: str

    async def complete(self, request: CompletionRequest) -> Reply: ...
