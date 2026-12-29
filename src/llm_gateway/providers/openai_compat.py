from __future__ import annotations

import re
from typing import Any, cast

import httpx

from llm_gateway.errors import (
    ProviderFault,
    ProviderRejected,
    ProviderTimeout,
    ProviderTruncated,
    ProviderUnavailable,
)
from llm_gateway.providers.base import CompletionRequest, Reply, ToolCall, ToolCalls
from llm_gateway.schemas import TOOL_NAME


def _encodable(text: str) -> bool:
    """False for lone surrogates, which JSON can carry but no response can."""
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _parse_tool_calls(raw: object, content: object) -> ToolCalls:
    """Validate the upstream shape. Anything else is this provider's fault, not the caller's."""
    fault = ProviderFault("upstream returned malformed tool calls")
    if not isinstance(raw, list) or not (content is None or isinstance(content, str)):
        raise fault
    calls: list[ToolCall] = []
    for item in cast(list[object], raw):
        try:
            entry = cast(dict[str, Any], item)
            function = cast(dict[str, Any], entry["function"])
            kind = entry.get("type", "function")
            fields = (entry["id"], function["name"], function["arguments"])
        except (KeyError, TypeError, AttributeError):
            raise fault from None
        if kind != "function" or not all(isinstance(value, str) for value in fields):
            raise fault
        call = ToolCall(*fields)
        if not all(_encodable(value) for value in fields):
            raise fault
        if (
            not call.id
            or not re.fullmatch(TOOL_NAME, call.name)
            or any(call.id == other.id for other in calls)
        ):
            raise fault
        calls.append(call)
    if content is not None and not _encodable(content):
        raise fault
    return ToolCalls(tuple(calls), content)


class OpenAICompatProvider:
    """Chat-completions client for any OpenAI-compatible endpoint (hosted or local).

    Error messages carry the status code only: never the request or response body.
    """

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str | None = None,
        name: str = "openai-compatible",
        client: httpx.AsyncClient | None = None,
        timeout_s: float = 60.0,
    ) -> None:
        self.name = name
        self._url = base_url.rstrip("/") + "/chat/completions"
        self._model = model
        self._headers = {"authorization": f"Bearer {api_key}"} if api_key else {}
        # httpx would otherwise cut every call at its own 5 s default, below the chain's
        # deadline. ``timeout_s`` is ignored when a client is injected.
        # Connecting stays capped at 5 s so an unreachable upstream still fails over quickly.
        self._client = client or httpx.AsyncClient(
            timeout=httpx.Timeout(timeout_s, connect=min(5.0, timeout_s))
        )

    async def complete(self, request: CompletionRequest) -> Reply:
        messages: list[Any] = []
        if request.messages is not None:
            messages.extend(request.messages)
        else:
            if request.system:
                messages.append({"role": "system", "content": request.system})
            messages.append({"role": "user", "content": request.prompt})
        body: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "max_tokens": request.max_tokens,
            "stream": False,
        }
        if request.tools:
            body["tools"] = list(request.tools)
        try:
            response = await self._client.post(self._url, json=body, headers=self._headers)
        except httpx.TimeoutException as error:
            raise ProviderTimeout("upstream timed out") from error
        except httpx.HTTPError as error:
            raise ProviderUnavailable("upstream transport error") from error
        except (httpx.InvalidURL, UnicodeError) as error:
            # Not HTTPError subclasses: the configured URL cannot be used at all.
            raise ProviderFault("upstream URL is not usable") from error
        status = response.status_code
        if status == 429 or status >= 500:
            raise ProviderUnavailable(f"upstream status {status}")
        if status in (401, 403, 404):  # bad key, no access, wrong URL or model
            raise ProviderFault(f"upstream status {status}")
        if status >= 400:
            raise ProviderRejected(f"upstream status {status}")
        try:
            choice = response.json()["choices"][0]
            message = choice["message"]
            tool_calls = message.get("tool_calls") if request.tools else None
            has_calls = tool_calls not in (None, [])
            content = message.get("content") if has_calls else message["content"]
            finish = choice.get("finish_reason")
        except (ValueError, KeyError, IndexError, TypeError, AttributeError) as error:
            raise ProviderUnavailable("upstream returned an unusable response") from error
        if has_calls:
            if finish == "length":  # the arguments may be cut off: never hand them out
                raise ProviderTruncated("upstream cut tool calls (token budget exhausted)")
            return _parse_tool_calls(tool_calls, content)
        if content is None or (isinstance(content, str) and not content.strip()):
            # Reasoning models can spend the whole token budget thinking and return no text.
            reason = "token budget exhausted" if finish == "length" else "empty completion"
            raise ProviderUnavailable(f"upstream returned no text ({reason})")
        if not isinstance(content, str):
            raise ProviderUnavailable("upstream returned an unusable response")
        if not _encodable(content):
            raise ProviderFault("upstream returned unencodable text")
        return content

    async def aclose(self) -> None:
        await self._client.aclose()
