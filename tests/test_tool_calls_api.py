# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
"""Contract of tool calling on /v1/chat/completions."""

from __future__ import annotations

import json
import logging
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from llm_gateway.app import create_app
from llm_gateway.providers import (
    CompletionRequest,
    FakeProvider,
    OpenAICompatProvider,
    ProviderChain,
    ToolCall,
    ToolCalls,
)
from llm_gateway.providers.base import Reply
from llm_gateway.providers.chain import RetryPolicy
from llm_gateway.settings import Settings

MARKER = "ZX-TOOL-ARG-5519"
TOOL: dict[str, Any] = {
    "type": "function",
    "function": {"name": "lookup", "description": "d", "parameters": {"type": "object"}},
}
ARGS = json.dumps({"q": MARKER})
CALL = {"id": "c1", "type": "function", "function": {"name": "lookup", "arguments": ARGS}}
USER = {"role": "user", "content": "find it"}
ASSISTANT = {"role": "assistant", "content": None, "tool_calls": [CALL]}
RESULT = {"role": "tool", "tool_call_id": "c1", "content": "42"}


def client_for(*providers: Any, **settings: Any) -> TestClient:
    chain = ProviderChain(list(providers), timeout_s=1.0)
    return TestClient(create_app(chain=chain, settings=Settings(**settings)))


def post(client: TestClient, **body: Any) -> Any:
    body.setdefault("messages", [USER])
    return client.post("/v1/chat/completions", json=body)


def upstream(replies: list[Any], sent: list[Any]) -> OpenAICompatProvider:
    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [replies.pop(0)]})

    return OpenAICompatProvider(
        base_url="http://upstream/v1",
        model="m",
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )


def test_tool_round_trip_preserves_roles_upstream() -> None:
    sent: list[Any] = []
    replies = [
        {"message": {"content": None, "tool_calls": [CALL]}, "finish_reason": "tool_calls"},
        {"message": {"content": "it is 42"}, "finish_reason": "stop"},
    ]
    client = client_for(upstream(replies, sent))
    system = {"role": "system", "content": "s"}

    first = post(client, messages=[system, USER], tools=[TOOL]).json()["choices"][0]
    assert first["finish_reason"] == "tool_calls"
    assert first["message"] == {"role": "assistant", "content": None, "tool_calls": [CALL]}

    history = [system, USER, first["message"], RESULT]
    second = post(client, messages=history, tools=[TOOL]).json()["choices"][0]
    assert second == {
        "index": 0,
        "message": {"role": "assistant", "content": "it is 42"},
        "finish_reason": "stop",
    }
    assert sent[1]["messages"] == history
    assert sent[1]["tools"] == [TOOL]


def test_offline_provider_round_trip() -> None:
    client = client_for(FakeProvider(tool_call=ToolCall("c1", "lookup", ARGS)))
    first = post(client, tools=[TOOL]).json()["choices"][0]
    assert first["message"]["tool_calls"] == [CALL]
    second = post(client, messages=[USER, ASSISTANT, RESULT], tools=[TOOL]).json()
    assert second["choices"][0]["finish_reason"] == "stop"


def test_malformed_upstream_tool_calls_fall_back_as_a_provider_fault() -> None:
    bad = {"message": {"content": None, "tool_calls": [{}]}, "finish_reason": "tool_calls"}
    client = client_for(upstream([bad], []), FakeProvider("backup"))
    response = post(client, tools=[TOOL])
    assert response.status_code == 200 and response.json()["model"] == "backup"


def test_oversized_tool_call_reply_is_502_not_truncated() -> None:
    fake = FakeProvider(tool_call=ToolCall("c1", "lookup", "x" * 100))
    response = post(client_for(fake, max_output_chars=50), tools=[TOOL])
    assert response.status_code == 502
    assert response.json()["error"]["code"] == "upstream_response_too_large"


def test_streaming_with_tools_stays_rejected() -> None:
    fake = FakeProvider()
    response = post(client_for(fake), tools=[TOOL], stream=True)
    assert response.json()["error"]["code"] == "streaming_not_supported"
    assert fake.calls == 0


BIG = "x" * 300


@pytest.mark.parametrize(
    "body",
    [
        {"messages": [USER] * 4},
        {"tools": [TOOL, TOOL, TOOL]},
        {"messages": [{"role": "user", "content": "y" * 150}] * 2},
        {"messages": [USER, {**ASSISTANT, "tool_calls": [
            {**CALL, "function": {"name": "lookup", "arguments": BIG}}]}, RESULT]},
        {"tools": [{"type": "function", "function": {"name": "f", "description": BIG}}]},
        {"tools": [{"type": "function", "function": {"name": "f", "parameters": {"a": BIG}}}]},
    ],
)  # fmt: skip
def test_bounds_are_413_before_any_provider_call(body: dict[str, Any]) -> None:
    fake = FakeProvider()
    client = client_for(fake, max_prompt_chars=250, max_messages=3, max_tools=2)
    assert post(client, **body).status_code == 413
    assert fake.calls == 0


def _nested(depth: int) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for _ in range(depth):
        value = {"a": value}
    return value


def _tool(**function: Any) -> dict[str, Any]:
    return {"tools": [{"type": "function", "function": {"name": "f", **function}}]}


@pytest.mark.parametrize(
    "body",
    [
        {"tools": [{"type": "function"}]},
        {"tools": [{"type": "other", "function": {"name": "f"}}]},
        _tool(name="bad name"),
        _tool(extra=1),
        _tool(parameters=_nested(40)),
        {"messages": [USER, RESULT]},
        {"messages": [USER, ASSISTANT, {**RESULT, "tool_call_id": "zz"}]},
        {"messages": [USER, ASSISTANT, {"role": "tool", "content": "x"}]},
        {"messages": [USER, {"role": "assistant", "content": None}]},
        {"messages": [USER, {"role": "assistant", "tool_calls": []}]},
        {"messages": [{**USER, "tool_calls": [CALL]}]},
        {"messages": [{**USER, "tool_call_id": "c1"}]},
        {"messages": [{"role": "user", "content": None}]},
    ],
)
def test_invalid_tool_requests_are_422(body: dict[str, Any]) -> None:
    fake = FakeProvider()
    assert post(client_for(fake), **body).status_code == 422
    assert fake.calls == 0


@pytest.mark.parametrize("value", ["NaN", "Infinity", '"\\ud800"'])
def test_values_that_cannot_be_forwarded_are_422(value: str) -> None:
    fake = FakeProvider()
    raw = (
        '{"messages":[{"role":"user","content":"a"}],"tools":[{"type":"function",'
        '"function":{"name":"f","parameters":{"a":VALUE}}}]}'
    ).replace("VALUE", value)
    response = client_for(fake).post(
        "/v1/chat/completions", content=raw, headers={"content-type": "application/json"}
    )
    assert response.status_code == 422
    assert fake.calls == 0


@pytest.mark.parametrize("name", ["LLM_GATEWAY_MAX_MESSAGES", "LLM_GATEWAY_MAX_TOOLS"])
def test_new_limits_come_from_the_environment(name: str) -> None:
    field = name.removeprefix("LLM_GATEWAY_").lower()
    assert getattr(Settings.from_env({name: "7"}), field) == 7
    with pytest.raises(ValueError):
        Settings.from_env({name: "0"})


def test_tool_arguments_never_reach_any_log(caplog: pytest.LogCaptureFixture) -> None:
    sent: list[Any] = []
    replies = [{"message": {"content": None, "tool_calls": [CALL]}, "finish_reason": "tool_calls"}]
    client = client_for(upstream(replies, sent), FakeProvider("backup"))
    logger = logging.getLogger("llm_gateway.access")
    logger.propagate = True
    try:
        with caplog.at_level(logging.DEBUG):
            assert post(client, tools=[TOOL]).status_code == 200
            # second call: upstream has no reply left, fails, falls back
            post(client, messages=[USER, ASSISTANT, RESULT], tools=[TOOL])
            post(client, messages=[USER, {**ASSISTANT, "content": 1}])  # rejected
    finally:
        logger.propagate = False
    text = json.dumps([r.__dict__ for r in caplog.records], default=str)
    assert caplog.records and MARKER not in text


@pytest.mark.parametrize(
    "message",
    [
        {"role": "system", "content": "s", "tool_call_id": None, "tool_calls": None},
        {"role": "user", "content": "u", "tool_call_id": None},
        {"role": "assistant", "content": "a", "tool_calls": None, "refusal": None},
    ],
)
def test_explicit_nulls_are_accepted_and_not_forwarded(message: dict[str, Any]) -> None:
    sent: list[Any] = []
    client = client_for(upstream([{"message": {"content": "ok"}}], sent))
    assert post(client, messages=[message, USER]).status_code == 200
    expected = {"role": message["role"], "content": message["content"]}
    assert sent[0]["messages"] == [expected, USER]


def test_echoed_tool_call_message_keeps_null_content_and_drops_refusal() -> None:
    sent: list[Any] = []
    client = client_for(upstream([{"message": {"content": "ok"}}], sent))
    echoed = {**ASSISTANT, "refusal": None, "tool_call_id": None}
    assert post(client, messages=[USER, echoed, RESULT]).status_code == 200
    assert sent[0]["messages"] == [USER, ASSISTANT, RESULT]


@pytest.mark.parametrize(
    "message", [{**USER, "refusal": None}, {"role": "assistant", "content": "a", "refusal": "no"}]
)
def test_only_a_null_assistant_refusal_is_accepted(message: dict[str, Any]) -> None:
    assert post(client_for(FakeProvider()), messages=[message, USER]).status_code == 422


def test_cut_tool_calls_do_not_count_against_the_breaker() -> None:
    cut = {"message": {"content": None, "tool_calls": [CALL]}, "finish_reason": "length"}
    fine = {"message": {"content": "ok"}, "finish_reason": "stop"}
    sent: list[Any] = []
    backup = FakeProvider("backup")
    chain = ProviderChain(
        [upstream([cut, cut, fine], sent), backup], timeout_s=1.0, breaker_threshold=1,
        retry=RetryPolicy(max_attempts=3),
    )  # fmt: skip
    client = TestClient(create_app(chain=chain, settings=Settings()))
    for _ in range(2):
        response = post(client, tools=[TOOL], max_tokens=1)
        assert response.status_code == 422
        assert response.json()["error"]["code"] == "tool_calls_truncated"
    assert post(client, tools=[TOOL]).json()["model"] == "openai-compatible"
    assert len(sent) == 3 and backup.calls == 0


@pytest.mark.parametrize(
    ("reply", "code"),
    [
        (ToolCall("c1", "lookup", "x" * 100), "upstream_response_too_large"),
        (None, "upstream_invalid_response"),
    ],
)
def test_access_log_keeps_attempts_when_the_reply_is_refused(
    reply: ToolCall | None, code: str, caplog: pytest.LogCaptureFixture
) -> None:
    logger = logging.getLogger("llm_gateway.access")
    if reply:
        client = client_for(FakeProvider(tool_call=reply), max_output_chars=50)
        path, body = "/v1/chat/completions", {"messages": [USER], "tools": [TOOL]}
    else:

        class Unasked(FakeProvider):
            async def complete(self, request: CompletionRequest) -> Reply:
                return ToolCalls((ToolCall("c1", "lookup", ARGS),))

        client = client_for(Unasked())
        path, body = "/v1/generate", {"prompt": "p"}
    logger.propagate = True
    try:
        with caplog.at_level(logging.INFO, "llm_gateway.access"):
            assert client.post(path, json=body).json()["error"]["code"] == code
    finally:
        logger.propagate = False
    events = [r.__dict__["event"] for r in caplog.records if "event" in r.__dict__]
    assert events[-1]["attempts"] == ["ok"]
