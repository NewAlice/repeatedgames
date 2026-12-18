"""Configuration loading for repeated-game model backends.

The configuration file is deliberately JSON-only.  Keeping this module free of
provider imports means that importing the game package does not require any
SDK, model weights, or credentials.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import re
from typing import Any, Mapping
from urllib.parse import urlsplit


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "models.json"

_PROVIDER_ALIASES = {
    "anthropic": "anthropic",
    "openai_compatible": "openai_compatible",
    "openai-compatible": "openai_compatible",
    "openai": "openai_compatible",
    "local": "local",
    "hf": "local",
    "huggingface": "local",
    "mock": "mock",
}
_PROVIDERS = frozenset({"anthropic", "openai_compatible", "local", "mock"})
_EFFORTS = frozenset({"low", "medium", "high", "xhigh", "max"})
_REASONING_EFFORTS = frozenset({"none", "minimal", "low", "medium", "high"})
_DTYPE_NAMES = frozenset({"auto", "float32", "float16", "bfloat16"})
_ENV_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

# Fields which are part of the request envelope and must not be smuggled in
# through extra_body.  The config field names are included as well as wire
# aliases used by OpenAI-compatible endpoints.
_CORE_EXTRA_KEYS = frozenset(
    {
        "name",
        "provider",
        "model",
        "base_url",
        "api_key_env",
        "max_tokens",
        "max_completion_tokens",
        "token_limit_field",
        "effort",
        "thinking",
        "fallback",
        "temperature",
        "reasoning_effort",
        "extra_body",
        "device",
        "dtype",
        "revision",
        "timeout",
        "max_retries",
        "messages",
        "system",
        "prompt",
        "stream",
        "timeout",
        "max_retries",
        "tools",
        "tool_choice",
        "output_config",
        "fallbacks",
        "betas",
        "api_key",
        "auth_token",
    }
)


class ConfigError(ValueError):
    """Raised when a model configuration is malformed or unsafe."""


@dataclass(frozen=True)
class ModelConfig:
    """Validated settings for one model provider.

    ``None`` means "do not infer a provider capability" for optional request
    controls.  In particular, a custom endpoint never inherits Anthropic's
    thinking or fallback defaults merely because its model string contains
    ``claude``.
    """

    name: str
    provider: str
    model: str
    base_url: str | None = None
    api_key_env: str | None = None
    max_tokens: int = 4096
    effort: str | None = None
    thinking: str | Mapping[str, Any] | None = None
    fallback: Any = None
    token_limit_field: str = "max_tokens"
    temperature: float | None = None
    reasoning_effort: str | None = None
    extra_body: Mapping[str, Any] = field(default_factory=dict)
    device: str | None = None
    dtype: str | None = None
    revision: str | None = None
    timeout: float = 120.0
    max_retries: int = 2

    def __post_init__(self) -> None:
        # Do this here too (rather than only in load_models) because callers
        # commonly construct ModelConfig directly in tests and applications.
        if not isinstance(self.name, str) or not self.name.strip():
            raise ConfigError("name must be a non-empty string")
        if not isinstance(self.model, str) or not self.model.strip():
            raise ConfigError(f"model for {self.name!r} must be a non-empty string")
        if not isinstance(self.provider, str):
            raise ConfigError(f"provider for {self.name!r} must be a string")
        canonical = _canonical_provider(self.provider)
        object.__setattr__(self, "provider", canonical)

        if isinstance(self.max_tokens, bool) or not isinstance(self.max_tokens, int):
            raise ConfigError(f"max_tokens for {self.name!r} must be an integer")
        if self.max_tokens <= 0:
            raise ConfigError(f"max_tokens for {self.name!r} must be greater than zero")

        if isinstance(self.timeout, bool) or not isinstance(self.timeout, (int, float)) or not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ConfigError("timeout must be a finite positive number of seconds")
        if isinstance(self.max_retries, bool) or not isinstance(self.max_retries, int) or not 0 <= self.max_retries <= 2:
            raise ConfigError("max_retries must be an integer between 0 and 2")

        if self.effort is not None:
            _validate_choice(self.effort, _EFFORTS, "effort", self.name)
        if self.reasoning_effort is not None:
            _validate_choice(
                self.reasoning_effort,
                _REASONING_EFFORTS,
                "reasoning_effort",
                self.name,
            )
        if not isinstance(self.token_limit_field, str) or self.token_limit_field not in {"max_tokens", "max_completion_tokens"}:
            raise ConfigError(
                f"token_limit_field for {self.name!r} must be 'max_tokens' or "
                "'max_completion_tokens'"
            )
        if self.temperature is not None:
            if isinstance(self.temperature, bool) or not isinstance(self.temperature, (int, float)):
                raise ConfigError(f"temperature for {self.name!r} must be a number")
            if not math.isfinite(float(self.temperature)) or float(self.temperature) < 0:
                raise ConfigError(f"temperature for {self.name!r} must be finite and non-negative")

        if self.thinking is not None:
            _validate_thinking(self.thinking, self.name)
        _validate_fallback(self.fallback, self.name)

        if self.extra_body is None:
            object.__setattr__(self, "extra_body", {})
        elif not isinstance(self.extra_body, Mapping):
            raise ConfigError(f"extra_body for {self.name!r} must be an object")
        else:
            bad = sorted(str(k) for k in self.extra_body if str(k) in _CORE_EXTRA_KEYS)
            if bad:
                raise ConfigError(
                    f"extra_body for {self.name!r} cannot override core field(s): "
                    + ", ".join(bad)
                )
            try:
                copied = json.loads(json.dumps(dict(self.extra_body), allow_nan=False))
            except (TypeError, ValueError) as exc:
                raise ConfigError(f"extra_body for {self.name!r} must contain JSON values") from exc
            object.__setattr__(self, "extra_body", copied)

        if self.api_key_env is not None:
            if not isinstance(self.api_key_env, str) or not _ENV_NAME.fullmatch(self.api_key_env):
                raise ConfigError(
                    f"api_key_env for {self.name!r} must be an environment variable name"
                )
        if self.base_url is not None:
            _validate_url(self.base_url, self.name)

        if self.provider in {"anthropic", "openai_compatible"} and self.base_url is not None:
            if not self.api_key_env:
                raise ConfigError(
                    f"{self.provider} model {self.name!r} uses a custom base_url; "
                    "set api_key_env explicitly so official credentials are not leaked"
                )
        if self.provider == "local":
            if self.base_url is not None or self.api_key_env is not None:
                raise ConfigError("local/HF models do not accept base_url or api_key_env")
            if self.dtype is not None:
                if not isinstance(self.dtype, str) or self.dtype not in _DTYPE_NAMES:
                    raise ConfigError(
                        f"dtype for local model {self.name!r} must be one of "
                        + ", ".join(sorted(_DTYPE_NAMES))
                    )
        elif self.provider == "mock":
            for field_name in ("base_url", "api_key_env", "device", "dtype", "revision"):
                if getattr(self, field_name) is not None:
                    raise ConfigError(f"mock model {self.name!r} does not accept {field_name}")
        if self.provider == "anthropic" and self.temperature is not None:
            raise ConfigError("temperature is not supported by this Anthropic backend")
        if self.provider == "local" and self.temperature not in (None, 0):
            raise ConfigError("local sampling is not supported; temperature must be zero or omitted")
        if self.provider == "anthropic" and self.base_url is None and self.model == "claude-haiku-5-5" and self.fallback not in (None, False):
            raise ConfigError("Haiku 5.5 does not support server-side fallback")
        if self.provider != "anthropic":
            if self.effort is not None or self.thinking is not None or self.fallback not in (None, False):
                raise ConfigError("effort, thinking, and fallback are Anthropic-only settings")
        if self.provider != "openai_compatible":
            if self.reasoning_effort is not None or self.extra_body or self.token_limit_field != "max_tokens":
                raise ConfigError("reasoning_effort, extra_body, and token_limit_field are OpenAI-compatible-only settings")
        if self.provider in {"anthropic", "openai_compatible"}:
            if any(value is not None for value in (self.device, self.dtype, self.revision)):
                raise ConfigError("device, dtype, and revision are local/HF-only settings")
        if self.provider == "anthropic" and self.base_url is None and self.model in {"claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5"}:
            kind = self.thinking.get("type") if isinstance(self.thinking, Mapping) else self.thinking
            if self.temperature is not None:
                raise ConfigError("temperature is not supported by the official 5.5 presets")
            if kind == "disabled" and self.model != "claude-haiku-5-5":
                raise ConfigError("thinking cannot be disabled on official Opus/Sonnet 5.5")
            if kind == "between_tools" and self.model != "claude-sonnet-5-5":
                raise ConfigError("between_tools is only supported by Sonnet 5.5")
            if kind in {"disabled", "between_tools"} and self.effort in {"xhigh", "max"}:
                raise ConfigError("disabled/between_tools thinking requires effort high or below")
        if self.device is not None and not isinstance(self.device, str):
            raise ConfigError(f"device for {self.name!r} must be a string")
        if self.revision is not None and not isinstance(self.revision, str):
            raise ConfigError(f"revision for {self.name!r} must be a string")


def _canonical_provider(provider: str) -> str:
    canonical = _PROVIDER_ALIASES.get(provider.strip().lower())
    if canonical is None:
        allowed = ", ".join(sorted(_PROVIDERS))
        raise ConfigError(f"unknown provider {provider!r}; expected one of {allowed}")
    return canonical


def _validate_choice(value: Any, choices: frozenset[str], field_name: str, model_name: str) -> None:
    if not isinstance(value, str) or value not in choices:
        raise ConfigError(
            f"{field_name} for {model_name!r} must be one of {', '.join(sorted(choices))}"
        )


def _validate_thinking(value: Any, model_name: str) -> None:
    if isinstance(value, str):
        if value not in {"adaptive", "disabled", "between_tools"}:
            raise ConfigError(
                f"thinking for {model_name!r} must be adaptive, disabled, between_tools, or an object"
            )
        return
    if not isinstance(value, Mapping):
        raise ConfigError(f"thinking for {model_name!r} must be a string or object")
    if set(value) - {"type", "display"}:
        unknown = ", ".join(sorted(str(x) for x in set(value) - {"type", "display"}))
        raise ConfigError(f"unknown thinking field(s) for {model_name!r}: {unknown}")
    kind = value.get("type")
    if not isinstance(kind, str) or kind not in {"adaptive", "disabled", "between_tools"}:
        raise ConfigError(
            f"thinking.type for {model_name!r} must be adaptive, disabled, or between_tools"
        )
    if "display" in value and (not isinstance(value["display"], str) or value["display"] not in {"omitted", "summarized"}):
        raise ConfigError(f"thinking.display for {model_name!r} must be omitted or summarized")
    if kind != "adaptive" and "display" in value:
        raise ConfigError(f"thinking.display for {model_name!r} requires adaptive thinking")


def _validate_fallback(value: Any, model_name: str) -> None:
    if value is None or isinstance(value, bool):
        return
    if isinstance(value, str) and value == "default":
        return
    raise ConfigError(f"fallback for {model_name!r} must be null, boolean, or 'default'")


def _validate_url(value: Any, model_name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"base_url for {model_name!r} must be a non-empty URL")
    if any(char.isspace() for char in value) or "\\" in value:
        raise ConfigError(f"base_url for {model_name!r} must not contain whitespace or backslashes")
    try:
        parts = urlsplit(value)
    except ValueError as exc:
        raise ConfigError(f"base_url for {model_name!r} is malformed") from exc
    if parts.scheme not in {"http", "https"} or not parts.netloc:
        raise ConfigError(f"base_url for {model_name!r} must be an http(s) URL")
    if parts.username is not None or parts.password is not None:
        raise ConfigError(f"base_url for {model_name!r} must not contain userinfo")
    if "?" in value or "#" in value:
        raise ConfigError(f"base_url for {model_name!r} must not contain a query or fragment")
    try:
        if parts.hostname is None:
            raise ValueError
        # Accessing port catches malformed values such as :not-a-port.
        _ = parts.port
    except ValueError as exc:
        raise ConfigError(f"base_url for {model_name!r} has an invalid host or port") from exc


def _model_entries(raw: Any) -> list[tuple[str | None, Mapping[str, Any]]]:
    if not isinstance(raw, Mapping):
        raise ConfigError("configuration root must be a JSON object")
    if "models" in raw:
        unknown_root = set(raw) - {"models"}
        if unknown_root:
            raise ConfigError("unknown top-level field(s): " + ", ".join(sorted(map(str, unknown_root))))
        raw_models = raw["models"]
    else:
        # Accept a direct mapping as a convenience for small test configs, but
        # do not mistake a single model object for a model collection.
        raw_models = raw
    if isinstance(raw_models, Mapping):
        entries: list[tuple[str | None, Mapping[str, Any]]] = []
        for key, value in raw_models.items():
            if not isinstance(key, str) or not isinstance(value, Mapping):
                raise ConfigError("models must map names to JSON objects")
            entries.append((key, value))
        return entries
    if isinstance(raw_models, list):
        entries = []
        for index, value in enumerate(raw_models):
            if not isinstance(value, Mapping):
                raise ConfigError(f"models[{index}] must be a JSON object")
            entries.append((None, value))
        return entries
    raise ConfigError("models must be an object or list")


def _make_config(entry_name: str | None, data: Mapping[str, Any], index: int) -> ModelConfig:
    allowed = {field_name for field_name in ModelConfig.__dataclass_fields__}
    unknown = set(data) - allowed
    if unknown:
        location = entry_name or f"models[{index}]"
        raise ConfigError(
            f"unknown field(s) for {location}: " + ", ".join(sorted(map(str, unknown)))
        )
    values = dict(data)
    if entry_name is not None:
        if "name" in values and values["name"] != entry_name:
            raise ConfigError(
                f"model mapping key {entry_name!r} does not match name {values['name']!r}"
            )
        values["name"] = entry_name
    elif "name" not in values:
        raise ConfigError(f"models[{index}] requires a name")
    try:
        return ModelConfig(**values)
    except TypeError as exc:
        # Dataclass's error is technically clear, but adding the model location
        # makes malformed JSON considerably easier to diagnose.
        raise ConfigError(f"invalid fields for model {entry_name or values.get('name')!r}: {exc}") from exc


def load_models(path: str | os.PathLike[str] | None = None) -> dict[str, ModelConfig]:
    """Load and validate named model configurations from a JSON file.

    The default is ``configs/models.json`` at the repository root.  No SDK or
    environment credential is touched while loading configuration.
    """

    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    try:
        with config_path.open("r", encoding="utf-8") as handle:
            raw = json.load(handle)
    except FileNotFoundError:
        raise FileNotFoundError(f"model configuration not found: {config_path}") from None
    except json.JSONDecodeError as exc:
        raise ConfigError(f"invalid JSON in {config_path}: {exc}") from exc
    entries = _model_entries(raw)
    result: dict[str, ModelConfig] = {}
    for index, (entry_name, data) in enumerate(entries):
        config = _make_config(entry_name, data, index)
        if config.name in result:
            raise ConfigError(f"duplicate model name: {config.name!r}")
        result[config.name] = config
    if not result:
        raise ConfigError(f"model configuration {config_path} contains no models")
    return result


__all__ = ["ConfigError", "DEFAULT_CONFIG_PATH", "ModelConfig", "load_models"]
