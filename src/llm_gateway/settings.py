from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field

KNOWN_PROVIDERS = ("fake", "openai-compatible")


_INT_FIELDS = ("max_prompt_chars", "max_output_chars", "max_output_tokens", "breaker_threshold")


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


@dataclass(frozen=True, slots=True)
class Settings:
    providers: tuple[str, ...] = ("fake",)
    max_prompt_chars: int = 8000
    max_output_chars: int = 4000
    max_output_tokens: int = 512
    provider_timeout_s: float = 10.0
    breaker_threshold: int = 3
    breaker_cooldown_s: float = 30.0
    retry_attempts: int = 1
    retry_backoff_s: float = 0.0
    retry_deadline_s: float | None = None
    upstream_base_url: str = ""
    upstream_model: str = ""
    upstream_api_key: str | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if not self.providers:
            raise ValueError("at least one provider is required")
        for name in self.providers:
            if name not in KNOWN_PROVIDERS:
                raise ValueError(f"unknown provider: {name}")
        for name in _INT_FIELDS:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{name} must be an integer")
        if self.max_prompt_chars < 1 or self.max_output_chars < 1 or self.max_output_tokens < 1:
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
        return cls(
            providers=providers,
            max_prompt_chars=_env_int(env, "LLM_GATEWAY_MAX_PROMPT_CHARS", 8000),
            max_output_chars=_env_int(env, "LLM_GATEWAY_MAX_OUTPUT_CHARS", 4000),
            max_output_tokens=_env_int(env, "LLM_GATEWAY_MAX_OUTPUT_TOKENS", 512),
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
