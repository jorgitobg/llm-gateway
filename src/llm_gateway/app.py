from __future__ import annotations

import json
import logging
import os
import re
import time
import uuid
from collections.abc import AsyncGenerator, Awaitable, Callable, Sequence
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from llm_gateway import __version__
from llm_gateway.errors import GatewayError
from llm_gateway.logging_setup import ACCESS_LOGGER, configure_logging
from llm_gateway.prompts import SUMMARIZE_VERSION, render_summarize
from llm_gateway.providers import (
    AllProvidersFailed,
    CompletionRequest,
    ProviderChain,
    ToolCalls,
    build_chain,
)
from llm_gateway.providers.chain import Attempt, ChainResult
from llm_gateway.schemas import (
    AttemptOut,
    ChatChoice,
    ChatChoiceMessage,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    CompletionResponse,
    FunctionCall,
    GenerateRequest,
    SummarizeRequest,
    ToolCallMessage,
)
from llm_gateway.settings import Settings

_REQUEST_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
_log = logging.getLogger(ACCESS_LOGGER)


def _request_id(header: str | None) -> str:
    """Accept a caller-supplied id only if it is short and log-safe; otherwise mint one."""
    if header and _REQUEST_ID.fullmatch(header):
        return header
    return uuid.uuid4().hex


def _error(status: int, code: str, message: str, request_id: str, **extra: object) -> JSONResponse:
    body: dict[str, object] = {"code": code, "message": message, "request_id": request_id}
    body.update(extra)
    return JSONResponse({"error": body}, status_code=status)


def flatten_messages(messages: Sequence[ChatMessage]) -> tuple[str | None, str]:
    """Map a chat transcript onto the gateway's (system, prompt) pair.

    System messages are joined into ``system``. A lone user turn is passed through verbatim;
    longer transcripts become ``role: text`` lines. This flat rendering is only for providers
    that cannot use the native messages, which are passed alongside it.
    """
    system = "\n".join(m.content or "" for m in messages if m.role == "system") or None
    turns = [m for m in messages if m.role != "system"]
    if len(turns) == 1 and turns[0].role == "user":
        return system, turns[0].content or ""
    return system, "\n".join(f"{m.role}: {m.content or ''}" for m in turns)


def _transcript_chars(messages: Sequence[dict[str, Any]], tools: Sequence[dict[str, Any]]) -> int:
    """Characters a chat request would send upstream: text, call ids and arguments, schemas."""
    total = 0
    for message in messages:
        total += len(message.get("content") or "") + len(message.get("tool_call_id") or "")
        for call in message.get("tool_calls") or ():
            function = call["function"]
            total += len(call["id"]) + len(function["name"]) + len(function["arguments"])
    return total + sum(
        len(json.dumps(tool, ensure_ascii=False, separators=(",", ":"))) for tool in tools
    )


def create_app(*, chain: ProviderChain | None = None, settings: Settings | None = None) -> FastAPI:
    configure_logging()
    cfg = settings or Settings.from_env(os.environ)
    active = chain or build_chain(cfg)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncGenerator[None]:
        yield
        await active.aclose()

    app = FastAPI(title="LLM Gateway", version=__version__, lifespan=lifespan)

    @app.middleware("http")
    async def access(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        request_id = _request_id(request.headers.get("x-request-id"))
        request.state.request_id = request_id
        request.state.provider = None
        request.state.attempts = list[str]()
        started = time.perf_counter()
        declared = request.headers.get("content-length", "")
        if declared.isdigit() and int(declared) > cfg.max_body_bytes:
            response: Response = _error(
                413, "payload_too_large", "Request body is too large", request_id
            )
        else:
            try:
                response = await call_next(request)
            except Exception:
                response = _error(500, "internal_error", "Unexpected server error", request_id)
        response.headers["x-request-id"] = request_id
        attempts: list[str] = request.state.attempts
        _log.info(
            "request",
            extra={
                "event": {
                    "request_id": request_id,
                    "method": request.method,
                    "path": request.url.path,
                    "status": response.status_code,
                    "duration_ms": round((time.perf_counter() - started) * 1000, 1),
                    "provider": request.state.provider,
                    "attempts": attempts,
                }
            },
        )
        return response

    @app.exception_handler(RequestValidationError)
    async def _validation(request: Request, exc: RequestValidationError) -> JSONResponse:
        details = [{"loc": [str(p) for p in e["loc"]], "type": e["type"]} for e in exc.errors()]
        return _error(
            422, "invalid_request", "Request failed validation", request.state.request_id,
            details=details,
        )  # fmt: skip

    @app.exception_handler(GatewayError)
    async def _gateway(request: Request, exc: GatewayError) -> JSONResponse:
        # Errors raised after a provider answered carry none: keep what _run recorded.
        attempts: tuple[Attempt, ...] | None = getattr(exc, "attempts", None)
        if attempts is not None:
            request.state.attempts = [a.outcome for a in attempts]
        return _error(exc.status, exc.code, exc.message, request.state.request_id)

    async def _run(request: Request, completion: CompletionRequest) -> ChainResult:
        result = await active.run(completion)
        request.state.provider = result.provider
        request.state.attempts = [a.outcome for a in result.attempts]
        return result

    def _cap(max_tokens: int | None) -> int:
        return min(max_tokens or cfg.max_output_tokens, cfg.max_output_tokens)

    async def _complete(
        request: Request, prompt: str, system: str | None, version: str | None
    ) -> CompletionResponse:
        if len(prompt) > cfg.max_prompt_chars or (system and len(system) > cfg.max_prompt_chars):
            raise GatewayError(413, "payload_too_large", "Prompt exceeds the configured limit")
        result = await _run(request, CompletionRequest(prompt, system, _cap(None)))
        if isinstance(result.text, ToolCalls):  # no tools were offered: a provider bug
            raise GatewayError(502, "upstream_invalid_response", "Unexpected upstream response")
        text = result.text[: cfg.max_output_chars]
        return CompletionResponse(
            text=text,
            provider=result.provider,
            truncated=len(result.text) > len(text),
            prompt_version=version,
            attempts=[AttemptOut(provider=a.provider, outcome=a.outcome) for a in result.attempts],
        )

    def _choice(reply: str | ToolCalls) -> ChatChoice:
        if isinstance(reply, str):
            text = reply[: cfg.max_output_chars]
            return ChatChoice(
                message=ChatChoiceMessage(content=text),
                finish_reason="length" if len(reply) > len(text) else "stop",
            )
        size = len(reply.content or "") + sum(
            len(c.id) + len(c.name) + len(c.arguments) for c in reply.calls
        )
        if size > cfg.max_output_chars:  # truncated arguments would be worse than an error
            raise GatewayError(
                502, "upstream_response_too_large", "Tool calls exceed the configured limit"
            )
        calls = [
            ToolCallMessage(
                id=c.id, type="function", function=FunctionCall(name=c.name, arguments=c.arguments)
            )
            for c in reply.calls
        ]
        return ChatChoice(
            message=ChatChoiceMessage(content=reply.content, tool_calls=calls),
            finish_reason="tool_calls",
        )

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.get("/ready")
    async def ready() -> dict[str, object]:
        return {"status": "ready", "providers": list(active.provider_names)}

    @app.post("/v1/generate", response_model=CompletionResponse)
    async def generate(request: Request, body: GenerateRequest) -> CompletionResponse:
        return await _complete(request, body.prompt, body.system, None)

    @app.post("/v1/summarize", response_model=CompletionResponse)
    async def summarize(request: Request, body: SummarizeRequest) -> CompletionResponse:
        if len(body.text) > cfg.max_prompt_chars:
            raise GatewayError(413, "payload_too_large", "Text exceeds the configured limit")
        return await _complete(request, render_summarize(body.text), None, SUMMARIZE_VERSION)

    @app.post("/v1/chat/completions", response_model=ChatCompletionResponse)
    async def chat_completions(
        request: Request, body: ChatCompletionRequest
    ) -> ChatCompletionResponse:
        if body.stream:
            raise GatewayError(422, "streaming_not_supported", "Streaming is not supported")
        if len(body.messages) > cfg.max_messages or len(body.tools or ()) > cfg.max_tools:
            raise GatewayError(413, "payload_too_large", "Too many messages or tools")
        messages = tuple(m.forwardable() for m in body.messages)
        tools = tuple(t.model_dump(exclude_unset=True) for t in body.tools or ())
        if _transcript_chars(messages, tools) > cfg.max_prompt_chars:
            raise GatewayError(413, "payload_too_large", "Request exceeds the configured limit")
        system, prompt = flatten_messages(body.messages)
        result = await _run(
            request,
            CompletionRequest(
                prompt, system, _cap(body.max_tokens), messages=messages, tools=tools or None
            ),
        )
        return ChatCompletionResponse(
            id=f"chatcmpl-{request.state.request_id}",
            model=result.provider,
            choices=[_choice(result.text)],
        )

    return app


__all__ = ["AllProvidersFailed", "create_app"]
