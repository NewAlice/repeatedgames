"""Lazy model backends used by repeated-game experiments.

Provider SDKs and local model libraries are imported only when a backend is
first asked to make a decision.  This keeps configuration inspection and the
mock backend usable on machines with no network access, credentials, or GPU.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import os
import re
from typing import Any, Mapping, Sequence

from .config import ModelConfig


class ModelResponseError(RuntimeError):
    """The provider returned an unusable response.

    ``diagnostics`` is intentionally a plain dictionary so callers can log it
    without knowing which provider SDK produced the response.  It must never
    contain credentials; backends only put model/stop/usage metadata in it.
    """

    def __init__(
        self,
        message: str,
        *,
        diagnostics: Mapping[str, Any] | None = None,
        text: str | None = None,
        requested_model: str | None = None,
        served_model: str | None = None,
        usage: Mapping[str, Any] | None = None,
        stop_reason: str | None = None,
        fallback: bool = False,
    ) -> None:
        super().__init__(message)
        self.diagnostics = dict(diagnostics or {})
        self.text = text if text is not None else self.diagnostics.get("response_text")
        self.requested_model = requested_model
        self.served_model = served_model
        self.usage = dict(usage or {})
        self.stop_reason = stop_reason
        self.fallback = fallback


@dataclass(frozen=True)
class Decision:
    """A parsed action and the provider metadata that produced it."""

    action: str
    text: str
    requested_model: str
    served_model: str
    usage: dict[str, Any] = field(default_factory=dict)
    stop_reason: str | None = None
    fallback: bool = False


_ACTION = re.compile(
    r"(?:(?:Option|Recipe|Approach)\s+)?([A-Za-z])\s*[.!?。！？]?",
    re.IGNORECASE | re.ASCII,
)


def parse_action(text: str, options: tuple[str, str]) -> str:
    """Full-match one allowed letter or Option/Recipe/Approach plus a letter."""
    diagnostics: dict[str, Any] = {"response_text": text, "options": options}
    if not isinstance(text, str):
        raise ModelResponseError("model response must be text", diagnostics=diagnostics)
    if not isinstance(options, tuple) or len(options) != 2 or any(
        not isinstance(item, str) or re.fullmatch(r"[A-Za-z]", item) is None
        for item in options
    ):
        raise ModelResponseError("options must be a tuple of two letters", diagnostics=diagnostics)
    if options[0].upper() == options[1].upper():
        raise ModelResponseError("options must be distinct", diagnostics=diagnostics)
    match = _ACTION.fullmatch(text.strip())
    if match:
        for option in options:
            if match.group(1).upper() == option.upper():
                return option
    raise ModelResponseError("response is not a single allowed action", diagnostics=diagnostics)


def _get(value: Any, key: str, default: Any = None) -> Any:
    if isinstance(value, Mapping):
        return value.get(key, default)
    return getattr(value, key, default)


def _as_plain(value: Any) -> Any:
    if value is None:
        return {}
    for method_name in ("model_dump", "to_dict"):
        method = getattr(value, method_name, None)
        if callable(method):
            try:
                result = method()
                if isinstance(result, Mapping):
                    return dict(result)
            except Exception:
                pass
    if isinstance(value, Mapping):
        return dict(value)
    # SDK usage objects are generally small typed objects.  Keep only public
    # scalar attributes; this also avoids serializing client internals.
    result: dict[str, Any] = {}
    for key in ("input_tokens", "output_tokens", "prompt_tokens", "completion_tokens", "cache_creation_input_tokens", "cache_read_input_tokens", "total_tokens"):
        item = getattr(value, key, None)
        if item is not None:
            result[key] = item
    if result:
        return result
    return {}


def _error(
    message: str,
    config: ModelConfig,
    *,
    stop_reason: str | None = None,
    served_model: str | None = None,
    usage: Mapping[str, Any] | None = None,
    fallback: bool = False,
    **extra: Any,
) -> ModelResponseError:
    diagnostics: dict[str, Any] = {
        "requested_model": config.model,
        "served_model": served_model or config.model,
        "stop_reason": stop_reason,
        "usage": dict(usage or {}),
        "fallback": fallback,
    }
    diagnostics.update(extra)
    return ModelResponseError(
        message,
        diagnostics=diagnostics,
        requested_model=config.model,
        served_model=served_model or config.model,
        usage=usage,
        stop_reason=stop_reason,
        fallback=fallback,
    )


class ModelBackend:
    """Common lazy backend implementation."""

    def __init__(self, config: ModelConfig, *, allow_download: bool = False) -> None:
        self.config = config
        self.allow_download = allow_download
        self._client: Any = None
        self._model: Any = None
        self._tokenizer: Any = None

    def choose(self, prompt: str, options: tuple[str, str]) -> Decision:
        raise NotImplementedError

    def close(self) -> None:
        client = self._client
        self._client = None
        if client is not None:
            close = getattr(client, "close", None)
            if callable(close):
                close()
        model = self._model
        self._model = None
        close = getattr(model, "close", None) if model is not None else None
        if callable(close):
            close()
        self._tokenizer = None

    def _validate_prompt_options(self, prompt: str, options: tuple[str, str]) -> None:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        # Validate the shape before making any provider call.  This does not
        # parse a response, but catches malformed game choices early.
        if not isinstance(options, tuple) or len(options) != 2:
            raise ValueError("options must be a tuple of two strings")
        if any(not isinstance(item, str) or re.fullmatch(r"[A-Za-z]", item) is None for item in options):
            raise ValueError("options must contain two single letters")
        if options[0].upper() == options[1].upper():
            raise ValueError("options must be distinct")

    def _decision(self, text: str, options: tuple[str, str], *, served_model: str, usage: Mapping[str, Any] | None, stop_reason: str | None, fallback: bool) -> Decision:
        try:
            action = parse_action(text, options)
        except ModelResponseError as exc:
            exc.requested_model = self.config.model
            exc.served_model = served_model
            exc.usage = dict(usage or {})
            exc.stop_reason = stop_reason
            exc.fallback = fallback
            exc.diagnostics.update(
                {
                    "requested_model": self.config.model,
                    "served_model": served_model,
                    "usage": dict(usage or {}),
                    "stop_reason": stop_reason,
                    "fallback": fallback,
                }
            )
            raise
        return Decision(
            action=action,
            text=text,
            requested_model=self.config.model,
            served_model=served_model,
            usage=dict(usage or {}),
            stop_reason=stop_reason,
            fallback=fallback,
        )


class _MockBackend(ModelBackend):
    def choose(self, prompt: str, options: tuple[str, str]) -> Decision:
        self._validate_prompt_options(prompt, options)
        action = options[0]
        # Keep the text deliberately visible in logs: a mock must never look
        # like an actual model decision.
        text = f"MOCK FIRST OPTION: {action}"
        return Decision(
            action=action,
            text=text,
            requested_model=self.config.model,
            served_model="mock:first-option",
            usage={"mock": True},
            stop_reason="end_turn",
            fallback=False,
        )


class _AnthropicBackend(ModelBackend):
    _OFFICIAL_MODELS = {
        "claude-opus-5-5",
        "claude-sonnet-5-5",
        "claude-haiku-5-5",
    }

    def _make_client(self) -> Any:
        try:
            import anthropic
        except ImportError as exc:
            raise RuntimeError(
                "Anthropic backend requires the official 'anthropic' package; "
                "install it or use provider='mock'"
            ) from exc
        kwargs: dict[str, Any] = {
            "max_retries": self.config.max_retries,
            "timeout": self.config.timeout,
            "base_url": self.config.base_url or "https://api.anthropic.com",
        }
        if self.config.base_url is not None:
            # Config validation guarantees an explicit key environment for a
            # remote endpoint.  Never let the SDK fall through to an official
            # profile/key when talking to a custom host.
            key = os.environ.get(self.config.api_key_env or "")
            if not key:
                raise RuntimeError(
                    f"environment variable {self.config.api_key_env!r} is required for custom endpoint"
                )
            kwargs["api_key"] = key
        elif self.config.api_key_env:
            key = os.environ.get(self.config.api_key_env)
            if key:
                kwargs["api_key"] = key
            elif self.config.api_key_env != "ANTHROPIC_API_KEY":
                raise RuntimeError(f"environment variable {self.config.api_key_env!r} is required")
        if "api_key" in kwargs:
            # Explicit API keys disable ambient OAuth/profile resolution in
            # the supported SDK (2.x).
            kwargs["auth_token"] = None
        self._client = anthropic.Anthropic(**kwargs)
        return self._client

    def _request_params(self, prompt: str) -> dict[str, Any]:
        params: dict[str, Any] = {
            "model": self.config.model,
            "max_tokens": self.config.max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
        official = self.config.base_url is None and self.config.model in self._OFFICIAL_MODELS
        thinking = self.config.thinking
        if thinking is None and official:
            thinking = "adaptive"
        if thinking is not None:
            params["thinking"] = {"type": thinking} if isinstance(thinking, str) else dict(thinking)

        effort = self.config.effort
        if effort is None and official:
            effort = "medium"
        if effort is not None:
            params["output_config"] = {"effort": effort}

        fallback = self.config.fallback
        if fallback is None and official and self.config.model in {
            "claude-opus-5-5",
            "claude-sonnet-5-5",
        }:
            fallback = "default"
        if fallback not in (None, False):
            params["betas"] = ["server-side-fallback-2026-07-01"]
            params["fallbacks"] = "default"
        return params

    @staticmethod
    def _text_from_response(response: Any, config: ModelConfig) -> tuple[str, dict[str, Any], str | None, bool]:
        stop_reason = _get(response, "stop_reason")
        raw_usage = _get(response, "usage")
        usage = _as_plain(raw_usage)
        served_model = _get(response, "model") or config.model
        iterations = _get(raw_usage, "iterations", None) or []
        fallback = bool(served_model != config.model) or any(
            _get(entry, "type") == "fallback_message" for entry in iterations
        )
        if stop_reason != "end_turn":
            details = _get(response, "stop_details") if stop_reason == "refusal" else None
            raise _error(
                f"Anthropic response stopped with unsupported reason {stop_reason!r}",
                config,
                stop_reason=stop_reason,
                served_model=served_model,
                usage=usage,
                fallback=fallback,
                stop_details=_as_plain(details),
            )
        blocks = _get(response, "content", None)
        if not isinstance(blocks, Sequence) or isinstance(blocks, (str, bytes)):
            raise _error("Anthropic response has no content blocks", config, stop_reason=stop_reason, served_model=served_model, usage=usage, fallback=fallback)
        texts: list[str] = []
        for block in blocks:
            if _get(block, "type") == "fallback":
                fallback = True
            if _get(block, "type") == "text":
                value = _get(block, "text")
                if isinstance(value, str):
                    texts.append(value)
        text = "".join(texts).strip()
        if not text:
            raise _error("Anthropic response contains no text block", config, stop_reason=stop_reason, served_model=served_model, usage=usage, fallback=fallback)
        return text, usage, str(served_model), fallback

    def choose(self, prompt: str, options: tuple[str, str]) -> Decision:
        self._validate_prompt_options(prompt, options)
        client = self._client or self._make_client()
        params = self._request_params(prompt)
        try:
            messages = client.beta.messages if "betas" in params else client.messages
            stream = messages.stream(**params)
            if hasattr(stream, "__enter__"):
                with stream as active_stream:
                    response = active_stream.get_final_message()
            elif callable(getattr(stream, "get_final_message", None)):
                response = stream.get_final_message()
            else:
                response = stream
        except ModelResponseError:
            raise
        except Exception as exc:
            raise _error(
                f"Anthropic request failed ({type(exc).__name__})",
                self.config,
                status_code=getattr(exc, "status_code", None),
                request_id=getattr(exc, "request_id", None),
            ) from exc
        text, usage, served_model, fallback = self._text_from_response(response, self.config)
        return self._decision(text, options, served_model=served_model, usage=usage, stop_reason=_get(response, "stop_reason"), fallback=fallback)


class _OpenAICompatibleBackend(ModelBackend):
    def _make_client(self) -> Any:
        try:
            import openai
        except ImportError as exc:
            raise RuntimeError(
                "OpenAI-compatible backend requires the official 'openai' package; "
                "install it or use provider='mock'"
            ) from exc
        kwargs: dict[str, Any] = {
            "max_retries": self.config.max_retries,
            "timeout": self.config.timeout,
            "base_url": self.config.base_url or "https://api.openai.com/v1",
        }
        if self.config.base_url is not None:
            kwargs["base_url"] = self.config.base_url
            key = os.environ.get(self.config.api_key_env or "")
            if not key:
                raise RuntimeError(
                    f"environment variable {self.config.api_key_env!r} is required for custom endpoint"
                )
            kwargs["api_key"] = key
        elif self.config.api_key_env:
            key = os.environ.get(self.config.api_key_env)
            if not key:
                raise RuntimeError(f"environment variable {self.config.api_key_env!r} is required")
            kwargs["api_key"] = key
        self._client = openai.OpenAI(**kwargs)
        return self._client

    def choose(self, prompt: str, options: tuple[str, str]) -> Decision:
        self._validate_prompt_options(prompt, options)
        client = self._client or self._make_client()
        params: dict[str, Any] = {
            "model": self.config.model,
            "messages": [{"role": "user", "content": prompt}],
            self.config.token_limit_field: self.config.max_tokens,
        }
        if self.config.temperature is not None:
            params["temperature"] = self.config.temperature
        if self.config.reasoning_effort is not None:
            params["reasoning_effort"] = self.config.reasoning_effort
        if self.config.extra_body:
            params["extra_body"] = dict(self.config.extra_body)
        try:
            response = client.chat.completions.create(**params)
        except Exception as exc:
            raise _error(
                f"OpenAI-compatible request failed ({type(exc).__name__})",
                self.config,
                status_code=getattr(exc, "status_code", None),
                request_id=getattr(exc, "request_id", None),
            ) from exc

        choices = _get(response, "choices", None)
        usage = _as_plain(_get(response, "usage"))
        served_model = str(_get(response, "model") or self.config.model)
        fallback = served_model != self.config.model
        if not isinstance(choices, Sequence) or isinstance(choices, (str, bytes)) or not choices:
            raise _error("OpenAI-compatible response contains no choices", self.config, served_model=served_model, usage=usage, fallback=fallback)
        choice = choices[0]
        finish_reason = _get(choice, "finish_reason")
        message = _get(choice, "message", None)
        refusal = _get(message, "refusal") if message is not None else None
        if refusal:
            raise _error("OpenAI-compatible response was refused", self.config, stop_reason="refusal", served_model=served_model, usage=usage, fallback=fallback, refusal=refusal)
        if finish_reason in {"refusal", "length", "content_filter"}:
            raise _error(
                f"OpenAI-compatible response stopped with unsupported reason {finish_reason!r}",
                self.config,
                stop_reason=finish_reason,
                served_model=served_model,
                usage=usage,
                fallback=fallback,
            )
        if finish_reason not in (None, "stop", "end_turn"):
            raise _error(
                f"OpenAI-compatible response stopped with unsupported reason {finish_reason!r}",
                self.config,
                stop_reason=finish_reason,
                served_model=served_model,
                usage=usage,
                fallback=fallback,
            )
        text = _get(message, "content") if message is not None else None
        if not isinstance(text, str) or not text.strip():
            raise _error("OpenAI-compatible response has empty content", self.config, stop_reason=finish_reason, served_model=served_model, usage=usage, fallback=fallback)
        return self._decision(text.strip(), options, served_model=served_model, usage=usage, stop_reason=finish_reason, fallback=fallback)


class _LocalHFBackend(ModelBackend):
    def _load(self) -> tuple[Any, Any, Any]:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "local backend requires torch and transformers; install them or use provider='mock'"
            ) from exc
        kwargs: dict[str, Any] = {
            "local_files_only": not self.allow_download,
            "trust_remote_code": False,
        }
        if self.config.revision is not None:
            kwargs["revision"] = self.config.revision
        tokenizer = AutoTokenizer.from_pretrained(self.config.model, **kwargs)
        model_kwargs = dict(kwargs)
        if self.config.dtype is not None:
            if self.config.dtype == "auto":
                model_kwargs["torch_dtype"] = "auto"
            else:
                model_kwargs["torch_dtype"] = getattr(torch, self.config.dtype)
        model = AutoModelForCausalLM.from_pretrained(self.config.model, **model_kwargs)
        model.to(self.config.device or "cpu")
        model.eval()
        self._tokenizer = tokenizer
        self._model = model
        return torch, tokenizer, model

    @staticmethod
    def _input_length(input_ids: Any) -> int:
        shape = getattr(input_ids, "shape", None)
        if shape is not None and len(shape) >= 2:
            return int(shape[-1])
        try:
            return len(input_ids[0])
        except Exception:
            return len(input_ids)

    def choose(self, prompt: str, options: tuple[str, str]) -> Decision:
        self._validate_prompt_options(prompt, options)
        torch, tokenizer, model = self._load() if self._model is None else (__import__("torch"), self._tokenizer, self._model)
        messages = [{"role": "user", "content": prompt}]
        encoded: Any
        chat_template = getattr(tokenizer, "apply_chat_template", None)
        if callable(chat_template):
            encoded = chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors="pt")
        else:
            encoded = tokenizer(prompt, return_tensors="pt")
        if isinstance(encoded, Mapping):
            model_inputs = dict(encoded)
            input_ids = model_inputs.get("input_ids")
        else:
            model_inputs = {"input_ids": encoded}
            input_ids = encoded
        if input_ids is None:
            raise _error("local tokenizer returned no input_ids", self.config)
        if self.config.device:
            for key, value in list(model_inputs.items()):
                move = getattr(value, "to", None)
                if callable(move):
                    model_inputs[key] = move(self.config.device)
            input_ids = model_inputs.get("input_ids", input_ids)
        input_length = self._input_length(input_ids)
        context_limit = getattr(getattr(model, "config", None), "max_position_embeddings", None)
        if isinstance(context_limit, int) and input_length + self.config.max_tokens > context_limit:
            raise _error("local prompt and output budget exceed the model context window; input was not truncated", self.config)
        generation_kwargs: dict[str, Any] = {
            **model_inputs,
            "max_new_tokens": self.config.max_tokens,
            "do_sample": bool(self.config.temperature is not None and self.config.temperature > 0),
        }
        if self.config.temperature is not None and self.config.temperature > 0:
            generation_kwargs["temperature"] = self.config.temperature
        try:
            with torch.no_grad():
                generated = model.generate(**generation_kwargs)
        except Exception as exc:
            raise _error(f"local model generation failed: {exc}", self.config) from exc
        try:
            generated_tokens = generated[0][input_length:]
        except Exception as exc:
            raise _error("local model returned malformed generated tokens", self.config) from exc
        output_count = len(generated_tokens)
        eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
        if eos is None:
            eos = getattr(tokenizer, "eos_token_id", None)
        eos_ids = eos if isinstance(eos, (list, tuple)) else [eos]
        last_token = generated_tokens[-1] if output_count else None
        if callable(getattr(last_token, "item", None)):
            last_token = last_token.item()
        if output_count >= self.config.max_tokens and last_token not in eos_ids:
            raise _error("local generation reached max_tokens", self.config, stop_reason="max_tokens", usage={"input_tokens": input_length, "output_tokens": output_count})
        try:
            text = tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()
        except Exception as exc:
            raise _error(f"local tokenizer failed to decode output: {exc}", self.config) from exc
        if not text:
            raise _error("local model generated empty content", self.config)
        output_count = len(generated_tokens) if hasattr(generated_tokens, "__len__") else None
        usage = {"input_tokens": input_length}
        if output_count is not None:
            usage["output_tokens"] = output_count
        return self._decision(text, options, served_model=self.config.model, usage=usage, stop_reason="end_turn", fallback=False)


def create_backend(config: ModelConfig, allow_download: bool = False) -> ModelBackend:
    """Create a backend without importing or initializing its provider."""

    if not isinstance(config, ModelConfig):
        raise TypeError("create_backend expects a ModelConfig")
    if config.provider == "mock":
        return _MockBackend(config, allow_download=allow_download)
    if config.provider == "anthropic":
        return _AnthropicBackend(config, allow_download=allow_download)
    if config.provider == "openai_compatible":
        return _OpenAICompatibleBackend(config, allow_download=allow_download)
    if config.provider == "local":
        return _LocalHFBackend(config, allow_download=allow_download)
    # ModelConfig currently makes this unreachable, but retain a clear error if
    # a future deserialization path bypasses validation.
    raise ValueError(f"unsupported provider: {config.provider!r}")


__all__ = [
    "Decision",
    "ModelBackend",
    "ModelResponseError",
    "create_backend",
    "parse_action",
]
