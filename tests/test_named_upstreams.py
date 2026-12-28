# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
"""Named upstreams configured only through the environment, against local fake HTTP servers."""

from __future__ import annotations

import json
import logging
import socket
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest
from fastapi.testclient import TestClient

from llm_gateway.app import create_app
from llm_gateway.logging_setup import ACCESS_LOGGER
from llm_gateway.providers import build_chain
from llm_gateway.settings import Settings

PRIMARY_KEY = "SECRET-PRIMARY-KEY"
LOCAL_KEY = "SECRET-LOCAL-KEY"


class Upstream:
    def __init__(self) -> None:
        self.status = 200
        self.seen: list[tuple[str | None, str]] = []  # (authorization, model)
        upstream = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["content-length"])))
                upstream.seen.append((self.headers.get("authorization"), body["model"]))
                if upstream.status == 200:
                    reply: dict[str, Any] = {"choices": [{"message": {"content": "pong"}}]}
                else:
                    reply = {"error": "SECRET-BODY"}
                data = json.dumps(reply).encode()
                self.send_response(upstream.status)
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, format: str, *args: Any) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def servers() -> Iterator[tuple[Upstream, Upstream]]:
    pair = Upstream(), Upstream()
    yield pair
    for server in pair:
        server.close()


def env_for(primary_url: str, local_url: str) -> dict[str, str]:
    return {
        "LLM_GATEWAY_PROVIDERS": "primary,local",
        "LLM_GATEWAY_UPSTREAM_PRIMARY_BASE_URL": primary_url,
        "LLM_GATEWAY_UPSTREAM_PRIMARY_MODEL": "model-a",
        "LLM_GATEWAY_UPSTREAM_PRIMARY_API_KEY": PRIMARY_KEY,
        "LLM_GATEWAY_UPSTREAM_LOCAL_BASE_URL": local_url,
        "LLM_GATEWAY_UPSTREAM_LOCAL_MODEL": "model-b",
        "LLM_GATEWAY_UPSTREAM_LOCAL_API_KEY": LOCAL_KEY,
    }


def post(env: dict[str, str]) -> tuple[int, dict[str, Any]]:
    with TestClient(create_app(settings=Settings.from_env(env))) as client:
        response = client.post("/v1/generate", json={"prompt": "hi"})
    return response.status_code, response.json()


def outcomes(body: dict[str, Any]) -> list[tuple[str, str]]:
    return [(a["provider"], a["outcome"]) for a in body["attempts"]]


def test_primary_down_secondary_answers(servers: tuple[Upstream, Upstream]) -> None:
    _, local = servers
    with socket.socket() as sock:  # bound but not listening: connections are refused
        sock.bind(("127.0.0.1", 0))
        down = f"http://127.0.0.1:{sock.getsockname()[1]}/v1"
        status, body = post(env_for(down, local.url))
    assert status == 200 and body["provider"] == "local"
    assert outcomes(body) == [("primary", "unavailable"), ("local", "ok")]
    assert local.seen == [(f"Bearer {LOCAL_KEY}", "model-b")]


@pytest.mark.parametrize("fault", [401, 403, 404])
def test_fault_falls_back_without_leaking(
    servers: tuple[Upstream, Upstream], fault: int, caplog: pytest.LogCaptureFixture
) -> None:
    primary, local = servers
    primary.status = fault
    logger = logging.getLogger(ACCESS_LOGGER)
    logger.addHandler(caplog.handler)
    try:
        status, body = post(env_for(primary.url, local.url))
    finally:
        logger.removeHandler(caplog.handler)
    assert status == 200
    assert outcomes(body) == [("primary", "provider_fault"), ("local", "ok")]
    # each upstream only ever receives its own key
    assert primary.seen == [(f"Bearer {PRIMARY_KEY}", "model-a")]
    assert local.seen == [(f"Bearer {LOCAL_KEY}", "model-b")]
    events = str([getattr(r, "event", None) for r in caplog.records])
    assert "provider_fault" in events
    assert "SECRET" not in events + caplog.text + json.dumps(body)


def test_bad_request_does_not_call_the_backup(servers: tuple[Upstream, Upstream]) -> None:
    primary, local = servers
    primary.status = 400
    status, body = post(env_for(primary.url, local.url))
    assert status == 502 and body["error"]["code"] == "upstream_rejected"
    assert local.seen == []


def test_named_upstream_without_key_never_borrows_another(
    servers: tuple[Upstream, Upstream],
) -> None:
    primary, local = servers
    primary.status = 401
    env = env_for(primary.url, local.url)
    del env["LLM_GATEWAY_UPSTREAM_LOCAL_API_KEY"]
    env["LLM_GATEWAY_UPSTREAM_API_KEY"] = "SECRET-LEGACY-KEY"
    status, _ = post(env)
    assert status == 200 and local.seen == [(None, "model-b")]


def test_legacy_and_named_upstreams_mix(servers: tuple[Upstream, Upstream]) -> None:
    primary, local = servers
    primary.status = 401
    env = env_for(primary.url, local.url)
    env |= {
        "LLM_GATEWAY_PROVIDERS": "openai-compatible,local",
        "LLM_GATEWAY_UPSTREAM_BASE_URL": primary.url,
        "LLM_GATEWAY_UPSTREAM_MODEL": "legacy-model",
        "LLM_GATEWAY_UPSTREAM_API_KEY": "SECRET-LEGACY-KEY",
    }
    status, body = post(env)
    assert status == 200
    assert outcomes(body) == [("openai-compatible", "provider_fault"), ("local", "ok")]
    assert primary.seen == [("Bearer SECRET-LEGACY-KEY", "legacy-model")]
    assert local.seen == [(f"Bearer {LOCAL_KEY}", "model-b")]


def test_keys_are_not_in_repr() -> None:
    settings = Settings.from_env(env_for("http://a/v1", "http://b/v1"))
    chain = build_chain(settings)
    assert "SECRET" not in repr(settings) + repr(settings.upstreams) + repr(chain)


@pytest.mark.parametrize(
    "providers",
    [
        "Primary",
        "pri-mary",
        "1st",
        "_x",
        "a b",
        "a" * 33,
        "prímary",
        "primary,primary",
        ",",
        "SECRET-KEY-pasted-here",
    ],
)
def test_bad_provider_names_fail_closed(providers: str) -> None:
    env = env_for("http://a/v1", "http://b/v1") | {"LLM_GATEWAY_PROVIDERS": providers}
    with pytest.raises(ValueError) as info:
        Settings.from_env(env)
    assert "SECRET" not in str(info.value)


@pytest.mark.parametrize(
    ("suffix", "value"),
    [
        ("BASE_URL", "localhost:11434/v1"),
        ("BASE_URL", "ftp://host/v1"),
        ("BASE_URL", "http://"),
        ("BASE_URL", "http://user:SECRET@host/v1"),
        ("BASE_URL", "http://host:SECRET/v1"),
        ("BASE_URL", "http://host/v1?key=SECRET"),
        ("BASE_URL", "http://host/v1#SECRET"),
        ("BASE_URL", "http://ho st/v1"),
        ("MODEL", None),
        ("MODEL", "  "),
        ("API_KEY", "SECRET\n"),
        ("API_KEY", "SECRET KEY"),
        ("API_KEY", "SECRET-ñ"),
    ],
)
def test_bad_upstream_config_fails_closed_naming_the_variable(
    suffix: str, value: str | None
) -> None:
    key = f"LLM_GATEWAY_UPSTREAM_PRIMARY_{suffix}"
    env = env_for("http://a/v1", "http://b/v1")
    if value is None:
        del env[key]
    else:
        env[key] = value
    with pytest.raises(ValueError, match=key) as info:
        Settings.from_env(env)
    assert "SECRET" not in str(info.value)
    assert info.value.__context__ is None or info.value.__suppress_context__


UNUSABLE_URLS = [
    "http://10.0.0.300/v1",
    "http://999.999.999.999/v1",
    "http://xn--a/v1",
    "http://xn--zz--/v1",
    "http://[v1.a]/v1",
]


@pytest.mark.parametrize("url", UNUSABLE_URLS)
def test_url_the_client_cannot_use_fails_at_startup(url: str) -> None:
    with pytest.raises(ValueError, match="LLM_GATEWAY_UPSTREAM_PRIMARY_BASE_URL"):
        Settings.from_env(env_for(url, "http://b/v1"))
    legacy = {
        "LLM_GATEWAY_PROVIDERS": "openai-compatible",
        "LLM_GATEWAY_UPSTREAM_BASE_URL": url,
        "LLM_GATEWAY_UPSTREAM_MODEL": "m",
    }
    with pytest.raises(ValueError, match="LLM_GATEWAY_UPSTREAM_BASE_URL"):
        Settings.from_env(legacy)


@pytest.mark.parametrize("value", [None, ""])
def test_name_without_base_url_is_reported_by_position_only(value: str | None) -> None:
    env = {"LLM_GATEWAY_PROVIDERS": "fake,sk_secret_pasted_here"}
    if value is not None:
        env["LLM_GATEWAY_UPSTREAM_SK_SECRET_PASTED_HERE_BASE_URL"] = value
    with pytest.raises(ValueError, match="position 2") as info:
        Settings.from_env(env)
    assert "secret" not in str(info.value).lower()


def test_malformed_legacy_key_fails_at_startup_without_echo() -> None:
    env = {
        "LLM_GATEWAY_PROVIDERS": "openai-compatible",
        "LLM_GATEWAY_UPSTREAM_BASE_URL": "http://a/v1",
        "LLM_GATEWAY_UPSTREAM_MODEL": "m",
        "LLM_GATEWAY_UPSTREAM_API_KEY": "SECRET-ñ",
    }
    with pytest.raises(ValueError, match="LLM_GATEWAY_UPSTREAM_API_KEY") as info:
        Settings.from_env(env)
    assert "SECRET" not in str(info.value)
