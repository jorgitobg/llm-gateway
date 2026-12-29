from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from urllib.parse import urlsplit

import httpx

BUILTIN_PROVIDERS = ("fake", "openai-compatible")
# Lowercase only, so that each name maps to exactly one LLM_GATEWAY_UPSTREAM_<NAME>_* prefix.
_UPSTREAM_NAME = re.compile(r"[a-z][a-z0-9_]{0,31}")
_VISIBLE_ASCII = re.compile(r"[!-~]+")


_INT_FIELDS = (
    "max_prompt_chars",
    "max_output_chars",
    "max_output_tokens",
    "breaker_threshold",
    "max_messages",
    "max_tools",
)


def _env_float(env: Mapping[str, str], key: str, default: float) -> float:
    raw = env.get(key)
    if raw is None:
        return default
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"{key} must be a number") from None
    if not math.isfinite(value):
        raise ValueError(f"{key} must be finite")
    return value


def _env_int(env: Mapping[str, str], key: str, default: int) -> int:
    raw = env.get(key)
    if raw is not None:
        try:
            return int(raw)  # exact for large whole numbers; no float rounding
        except ValueError:
            pass
    value = _env_float(env, key, float(default))
    if not value.is_integer():
        raise ValueError(f"{key} must be a whole number")
    return int(value)


def _check_api_key(key: str | None, variable: str) -> None:
    # A key that cannot be sent as a header would fail per request, possibly quoting it.
    if key is not None and not _VISIBLE_ASCII.fullmatch(key):
        raise ValueError(f"{variable} must be printable ASCII without spaces")


def _client_can_parse(url: str) -> bool:
    """Whether httpx accepts the URL, including decoding its host (IPv4, IPv6, IDNA)."""
    try:
        _ = httpx.URL(url).host
    except (httpx.InvalidURL, UnicodeError):
        return False
    return True


def _valid_base_url(url: str) -> bool:
    if not _VISIBLE_ASCII.fullmatch(url) or not _client_can_parse(url):
        return False
    try:
        parts = urlsplit(url)
        _ = parts.port  # raises on a non-numeric or out-of-range port
    except ValueError:
        return False
    return (
        parts.scheme in ("http", "https")
        and bool(parts.hostname)
        and "@" not in parts.netloc
        and "?" not in url
        and "#" not in url
    )


@dataclass(frozen=True, slots=True)
class Upstream:
    """One named OpenAI-compatible endpoint. Errors name the variable, never its value."""

    name: str
    base_url: str
    model: str
    api_key: str | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if not _UPSTREAM_NAME.fullmatch(self.name) or self.name in BUILTIN_PROVIDERS:
            raise ValueError("invalid upstream name")
        prefix = f"LLM_GATEWAY_UPSTREAM_{self.name.upper()}"
        if not _valid_base_url(self.base_url):
            raise ValueError(
                f"{prefix}_BASE_URL must be an http(s) URL without credentials, query or fragment"
            )
        if not self.model.strip():
            raise ValueError(f"{prefix}_MODEL is required")
        _check_api_key(self.api_key, f"{prefix}_API_KEY")


@dataclass(frozen=True, slots=True)
class Settings:
    providers: tuple[str, ...] = ("fake",)
    max_prompt_chars: int = 8000
    max_output_chars: int = 4000
    max_output_tokens: int = 512
    max_messages: int = 100
    max_tools: int = 32
    provider_timeout_s: float = 10.0
    breaker_threshold: int = 3
    breaker_cooldown_s: float = 30.0
    retry_attempts: int = 1
    retry_backoff_s: float = 0.0
    retry_deadline_s: float | None = None
    upstream_base_url: str = ""
    upstream_model: str = ""
    upstream_api_key: str | None = field(default=None, repr=False)
    upstreams: tuple[Upstream, ...] = ()

    def __post_init__(self) -> None:
        if not self.providers:
            raise ValueError("at least one provider is required")
        named = [u.name for u in self.upstreams]
        for position, name in enumerate(self.providers, start=1):
            if name in BUILTIN_PROVIDERS:
                continue
            # The value is not echoed: it could be a secret pasted into the wrong variable.
            if name not in named:
                raise ValueError(f"unknown provider at position {position}")
            if self.providers.count(name) > 1 or named.count(name) > 1:
                raise ValueError(f"duplicate provider at position {position}")
        _check_api_key(self.upstream_api_key, "LLM_GATEWAY_UPSTREAM_API_KEY")
        if "openai-compatible" in self.providers and not _client_can_parse(self.upstream_base_url):
            raise ValueError("LLM_GATEWAY_UPSTREAM_BASE_URL is not a usable URL")
        for name in _INT_FIELDS:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{name} must be an integer")
        if self.max_prompt_chars < 1 or self.max_output_chars < 1 or self.max_output_tokens < 1:
            raise ValueError("limits must be positive")
        if self.max_messages < 1 or self.max_tools < 1:
            raise ValueError("limits must be positive")
        if not math.isfinite(self.provider_timeout_s) or not math.isfinite(self.breaker_cooldown_s):
            raise ValueError("timeouts must be finite")
        if self.provider_timeout_s <= 0 or self.breaker_cooldown_s < 0:
            raise ValueError("timeouts must be positive")
        # retry_* are validated by RetryPolicy when the chain is built
        if self.breaker_threshold < 1:
            raise ValueError("breaker_threshold must be at least 1")
        if "openai-compatible" in self.providers and not (
            self.upstream_base_url and self.upstream_model
        ):
            raise ValueError("openai-compatible requires upstream base URL and model")

    @property
    def max_body_bytes(self) -> int:
        """Largest accepted Content-Length: 4 UTF-8 bytes per character plus JSON overhead."""
        return self.max_prompt_chars * 4 + 4096

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> Settings:
        raw_providers = env.get("LLM_GATEWAY_PROVIDERS", "fake")
        providers = tuple(p.strip() for p in raw_providers.split(",") if p.strip())
        deadline_raw = env.get("LLM_GATEWAY_RETRY_DEADLINE_S")
        upstreams: dict[str, Upstream] = {}
        for position, name in enumerate(providers, start=1):
            if name in BUILTIN_PROVIDERS:
                continue
            if not _UPSTREAM_NAME.fullmatch(name):
                raise ValueError(
                    f"LLM_GATEWAY_PROVIDERS: invalid name at position {position} "
                    "(use fake, openai-compatible or [a-z][a-z0-9_]{0,31})"
                )
            prefix = f"LLM_GATEWAY_UPSTREAM_{name.upper()}"
            base_url = env.get(f"{prefix}_BASE_URL", "")
            if not base_url:
                # Do not echo the name: it may be a secret pasted into the provider list.
                raise ValueError(
                    f"LLM_GATEWAY_PROVIDERS: the name at position {position} has no "
                    "LLM_GATEWAY_UPSTREAM_<NAME>_BASE_URL"
                )
            upstreams[name] = Upstream(
                name,
                base_url,
                env.get(f"{prefix}_MODEL", ""),
                env.get(f"{prefix}_API_KEY") or None,
            )
        return cls(
            providers=providers,
            upstreams=tuple(upstreams.values()),
            max_prompt_chars=_env_int(env, "LLM_GATEWAY_MAX_PROMPT_CHARS", 8000),
            max_output_chars=_env_int(env, "LLM_GATEWAY_MAX_OUTPUT_CHARS", 4000),
            max_output_tokens=_env_int(env, "LLM_GATEWAY_MAX_OUTPUT_TOKENS", 512),
            max_messages=_env_int(env, "LLM_GATEWAY_MAX_MESSAGES", 100),
            max_tools=_env_int(env, "LLM_GATEWAY_MAX_TOOLS", 32),
            provider_timeout_s=_env_float(env, "LLM_GATEWAY_PROVIDER_TIMEOUT_S", 10.0),
            breaker_threshold=_env_int(env, "LLM_GATEWAY_BREAKER_THRESHOLD", 3),
            breaker_cooldown_s=_env_float(env, "LLM_GATEWAY_BREAKER_COOLDOWN_S", 30.0),
            retry_attempts=_env_int(env, "LLM_GATEWAY_RETRY_ATTEMPTS", 1),
            retry_backoff_s=_env_float(env, "LLM_GATEWAY_RETRY_BACKOFF_S", 0.0),
            retry_deadline_s=(
                _env_float(env, "LLM_GATEWAY_RETRY_DEADLINE_S", 0.0) if deadline_raw else None
            ),
            upstream_base_url=env.get("LLM_GATEWAY_UPSTREAM_BASE_URL", ""),
            upstream_model=env.get("LLM_GATEWAY_UPSTREAM_MODEL", ""),
            upstream_api_key=env.get("LLM_GATEWAY_UPSTREAM_API_KEY") or None,
        )
