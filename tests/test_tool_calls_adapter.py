# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
"""Port and adapter contract for native messages and tool calls (mocked transport)."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
import pytest

from llm_gateway.errors import ProviderFault, ProviderTruncated, ProviderUnavailable
from llm_gateway.providers import (
    CompletionRequest,
    FakeProvider,
    OpenAICompatProvider,
    ToolCall,
    ToolCalls,
)

TOOL = {"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}
CALL: dict[str, Any] = {
    "id": "c1",
    "type": "function",
    "function": {"name": "lookup", "arguments": '{"q":1}'},
}
MESSAGES = (
    {"role": "system", "content": "s"},
    {"role": "user", "content": "u"},
    {"role": "assistant", "tool_calls": [CALL]},
    {"role": "tool", "tool_call_id": "c1", "content": "42"},
)


def run(message: Any, finish: str = "tool_calls", tools: bool = True) -> tuple[Any, Any]:
    sent: list[Any] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return httpx.Response(
            200,
            content=json.dumps({"choices": [{"message": message, "finish_reason": finish}]}),
        )

    provider = OpenAICompatProvider(
        base_url="http://upstream/v1",
        model="m",
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    request = CompletionRequest("p", None, 64, messages=MESSAGES, tools=(TOOL,) if tools else None)
    return asyncio.run(provider.complete(request)), sent[0]


def test_roles_and_tools_are_forwarded_unchanged() -> None:
    reply, sent = run({"content": "done"}, "stop")
    assert reply == "done"
    assert sent["messages"] == list(MESSAGES)
    assert sent["tools"] == [TOOL]


def test_no_tools_key_is_sent_without_tools() -> None:
    _, sent = run({"content": "done"}, "stop", tools=False)
    assert "tools" not in sent


@pytest.mark.parametrize("extra", [{"content": None}, {}, {"content": "thinking"}])
def test_tool_calls_are_parsed(extra: dict[str, Any]) -> None:
    reply, _ = run({**extra, "tool_calls": [CALL]})
    assert reply == ToolCalls((ToolCall("c1", "lookup", '{"q":1}'),), extra.get("content"))


def _fn(**changes: Any) -> dict[str, Any]:
    return {**CALL, "function": {**CALL["function"], **changes}}


@pytest.mark.parametrize(
    "calls",
    [
        "x",
        {},
        [1],
        [{**CALL, "id": ""}],
        [{**CALL, "id": 7}],
        [{**CALL, "type": "other"}],
        [{**CALL, "function": None}],
        [_fn(name="")],
        [_fn(arguments={"q": 1})],
        [CALL, CALL],
    ],
)
def test_malformed_tool_calls_are_a_provider_fault(calls: Any) -> None:
    with pytest.raises(ProviderFault):
        run({"content": None, "tool_calls": calls})


def test_non_text_content_beside_tool_calls_is_a_provider_fault() -> None:
    with pytest.raises(ProviderFault):
        run({"content": 5, "tool_calls": [CALL]})


def test_tool_calls_cut_by_the_token_budget_are_not_returned() -> None:
    with pytest.raises(ProviderTruncated):
        run({"content": None, "tool_calls": [CALL]}, "length")


def test_unrequested_tool_calls_keep_the_old_behaviour() -> None:
    with pytest.raises(ProviderUnavailable):
        run({"content": None, "tool_calls": [CALL]}, tools=False)


def test_fake_provider_scripts_exactly_one_tool_call() -> None:
    call = ToolCall("c1", "lookup", "{}")
    provider = FakeProvider(tool_call=call)
    plain = CompletionRequest("hi")
    with_tools = CompletionRequest("hi", tools=(TOOL,))
    assert isinstance(asyncio.run(provider.complete(plain)), str)
    assert asyncio.run(provider.complete(with_tools)) == ToolCalls((call,))
    assert isinstance(asyncio.run(provider.complete(with_tools)), str)


@pytest.mark.parametrize(
    "message",
    [
        {"tool_calls": [_fn(arguments="\ud800")]},
        {"tool_calls": [{**CALL, "id": "\ud800"}]},
        {"tool_calls": [CALL], "content": "\ud800"},
        {"content": "\ud800"},
        {"tool_calls": [_fn(name="bad name")]},
        {"tool_calls": [_fn(name="n" * 65)]},
        {"tool_calls": [_fn(name="lookup\n")]},
    ],
)
def test_unforwardable_upstream_replies_are_provider_faults(message: dict[str, Any]) -> None:
    with pytest.raises(ProviderFault):
        run(message)
