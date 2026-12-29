from __future__ import annotations

from llm_gateway.providers.base import (
    CompletionRequest,
    Provider,
    Reply,
    ToolCall,
    ToolCalls,
)
from llm_gateway.providers.chain import (
    AllProvidersFailed,
    Attempt,
    ChainResult,
    ProviderChain,
    RetryPolicy,
)
from llm_gateway.providers.fake import FakeProvider
from llm_gateway.providers.openai_compat import OpenAICompatProvider
from llm_gateway.settings import Settings

__all__ = [
    "AllProvidersFailed",
    "Attempt",
    "ChainResult",
    "CompletionRequest",
    "FakeProvider",
    "OpenAICompatProvider",
    "Provider",
    "ProviderChain",
    "Reply",
    "RetryPolicy",
    "ToolCall",
    "ToolCalls",
    "build_chain",
]


def build_chain(settings: Settings) -> ProviderChain:
    providers: list[Provider] = []
    upstreams = {u.name: u for u in settings.upstreams}
    for name in settings.providers:
        if name == "fake":
            providers.append(FakeProvider())
        elif name == "openai-compatible":
            providers.append(
                OpenAICompatProvider(
                    base_url=settings.upstream_base_url,
                    model=settings.upstream_model,
                    api_key=settings.upstream_api_key,
                    timeout_s=settings.provider_timeout_s,
                )
            )
        else:
            upstream = upstreams[name]
            providers.append(
                OpenAICompatProvider(
                    base_url=upstream.base_url,
                    model=upstream.model,
                    api_key=upstream.api_key,
                    name=name,
                    timeout_s=settings.provider_timeout_s,
                )
            )
    return ProviderChain(
        providers,
        timeout_s=settings.provider_timeout_s,
        breaker_threshold=settings.breaker_threshold,
        breaker_cooldown_s=settings.breaker_cooldown_s,
        retry=RetryPolicy(
            settings.retry_attempts,
            backoff_s=settings.retry_backoff_s,
            deadline_s=settings.retry_deadline_s,
        ),
    )
