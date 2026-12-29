from __future__ import annotations

import math
from typing import Any, Literal, cast

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    field_validator,
    model_serializer,
    model_validator,
)

MAX_JSON_DEPTH = 32
TOOL_NAME = r"^[A-Za-z0-9_-]{1,64}$"


def _not_blank(value: str) -> str:
    if not value.strip():
        raise ValueError("must not be blank")
    return value


class GenerateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    prompt: str = Field(min_length=1)
    system: str | None = None

    _check = field_validator("prompt")(_not_blank)


class SummarizeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1)

    _check = field_validator("text")(_not_blank)


class AttemptOut(BaseModel):
    provider: str
    outcome: str


class CompletionResponse(BaseModel):
    text: str
    provider: str
    truncated: bool
    prompt_version: str | None = None
    attempts: list[AttemptOut]


def _check_forwardable(body: object) -> None:
    """Refuse what could not be re-serialised upstream: deep nesting, NaN, lone surrogates."""
    pending: list[tuple[object, int]] = [(body, 0)]
    while pending:
        value, depth = pending.pop()
        if depth > MAX_JSON_DEPTH:
            raise ValueError("JSON is nested too deeply")
        if isinstance(value, str):
            value.encode("utf-8")  # UnicodeEncodeError is a ValueError
        elif isinstance(value, float) and not math.isfinite(value):
            raise ValueError("numbers must be finite")
        elif isinstance(value, dict):
            for key, item in cast(dict[object, object], value).items():
                pending += [(key, depth + 1), (item, depth + 1)]
        elif isinstance(value, list):
            pending += [(item, depth + 1) for item in cast(list[object], value)]


class FunctionCall(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1)
    arguments: str


class ToolCallMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(min_length=1)
    type: Literal["function"]
    function: FunctionCall


class FunctionDefinition(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(pattern=TOOL_NAME)
    description: str | None = None
    parameters: dict[str, Any] | None = None
    strict: bool | None = None


class ToolDefinition(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["function"]
    function: FunctionDefinition


class ChatMessage(BaseModel):
    """One chat turn: text, an assistant's tool calls, or a tool's result."""

    model_config = ConfigDict(extra="forbid")
    role: Literal["system", "user", "assistant", "tool"]
    content: str | None = None
    tool_calls: list[ToolCallMessage] | None = Field(default=None, min_length=1)
    tool_call_id: str | None = Field(default=None, min_length=1)
    # SDK messages echo ``"refusal": null``: accepted, never forwarded.
    refusal: None = Field(default=None, exclude=True)

    def forwardable(self) -> dict[str, Any]:
        """The message as sent upstream: what the caller set, minus null tool fields."""
        data = self.model_dump(exclude_unset=True)
        for key in ("tool_calls", "tool_call_id"):
            if data.get(key) is None:
                data.pop(key, None)
        return data

    @model_validator(mode="after")
    def _fields_match_the_role(self) -> ChatMessage:
        if self.tool_calls is not None and self.role != "assistant":
            raise ValueError("only assistant messages carry tool_calls")
        if "refusal" in self.model_fields_set and self.role != "assistant":
            raise ValueError("only assistant messages carry refusal")
        if (self.tool_call_id is not None) != (self.role == "tool"):
            raise ValueError("tool_call_id belongs to tool messages, which require it")
        if self.role == "tool":
            if self.content is None:
                raise ValueError("tool messages require content")
        elif self.tool_calls is None and not (self.content and self.content.strip()):
            raise ValueError("content must not be blank")
        return self


class ChatCompletionRequest(BaseModel):
    """Non-streaming subset of the OpenAI chat-completions request.

    ``model`` is accepted for client compatibility and ignored: the provider chain decides.
    ``stream`` is parsed only so that it can be refused with a clear code.
    """

    model_config = ConfigDict(extra="forbid")
    model: str | None = None
    messages: list[ChatMessage] = Field(min_length=1)
    max_tokens: int | None = Field(default=None, ge=1)
    stream: bool = False
    tools: list[ToolDefinition] | None = None

    @model_validator(mode="before")
    @classmethod
    def _forwardable(cls, data: Any) -> Any:
        _check_forwardable(data)
        return data

    @model_validator(mode="after")
    def _transcript_is_coherent(self) -> ChatCompletionRequest:
        if not any(m.role != "system" for m in self.messages):
            raise ValueError("at least one user or assistant message is required")
        called: set[str] = set()
        for message in self.messages:
            called.update(call.id for call in message.tool_calls or ())
            if message.tool_call_id is not None and message.tool_call_id not in called:
                raise ValueError("tool message does not answer an earlier tool call")
        return self


class ChatChoiceMessage(BaseModel):
    role: Literal["assistant"] = "assistant"
    content: str | None
    tool_calls: list[ToolCallMessage] | None = None

    @model_serializer(mode="wrap")
    def _omit_absent_tool_calls(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        data: dict[str, Any] = handler(self)
        if self.tool_calls is None:
            del data["tool_calls"]
        return data


class ChatChoice(BaseModel):
    index: int = 0
    message: ChatChoiceMessage
    finish_reason: Literal["stop", "length", "tool_calls"]


class ChatCompletionResponse(BaseModel):
    id: str
    object: Literal["chat.completion"] = "chat.completion"
    model: str
    choices: list[ChatChoice]
