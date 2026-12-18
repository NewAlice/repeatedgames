"""Offline tests: provider modules are replaced with tiny stdlib fakes."""

from contextlib import nullcontext
import builtins
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

from repeatedgames.config import ConfigError, ModelConfig, load_models
from repeatedgames.models import ModelResponseError, create_backend, parse_action


OPTIONS = ("J", "F")


def anthropic_response(text="J", stop_reason="end_turn", model="claude-opus-5-5", **extra):
    return NS(
        content=[NS(type="thinking", thinking="not a game action"), NS(type="text", text=text)],
        stop_reason=stop_reason,
        model=model,
        usage={"input_tokens": 10, "output_tokens": 2},
        **extra,
    )


def anthropic_client(response):
    stream = NS(get_final_message=lambda: response)
    client = NS(
        messages=NS(stream=Mock(return_value=nullcontext(stream))),
        beta=NS(messages=NS(stream=Mock(return_value=nullcontext(stream)))),
        close=Mock(),
    )
    return client


def openai_response(text="F", finish_reason="stop", refusal=None):
    return NS(
        choices=[NS(finish_reason=finish_reason, message=NS(content=text, refusal=refusal))],
        usage={"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
        model="remote-model",
    )


class ConfigTests(unittest.TestCase):
    def load(self, data):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "models.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            return load_models(path)

    def test_named_json_and_defaults(self):
        configs = self.load({"models": {"small": {"provider": "openai", "model": "custom"}}})
        self.assertEqual(configs["small"].provider, "openai_compatible")
        self.assertEqual(configs["small"].name, "small")
        self.assertEqual(configs["small"].max_tokens, 4096)
        self.assertEqual(configs["small"].timeout, 120)
        self.assertEqual(configs["small"].max_retries, 2)

    def test_default_presets(self):
        configs = load_models()
        for name in ("opus", "sonnet", "haiku"):
            self.assertEqual(configs[name].model, f"claude-{name}-5-5")
            self.assertEqual(configs[name].provider, "anthropic")

    def test_list_and_duplicate_names(self):
        item = {"name": "mock", "provider": "mock", "model": "mock"}
        self.assertIn("mock", self.load({"models": [item]}))
        with self.assertRaisesRegex(ConfigError, "duplicate"):
            self.load({"models": [item, item]})

    def test_unknown_fields_and_mismatched_name(self):
        for changes in ({"typo": 1}, {"name": "wrong"}):
            with self.subTest(changes=changes), self.assertRaises(ConfigError):
                self.load({"models": {"m": {"provider": "mock", "model": "mock", **changes}}})
        with self.assertRaisesRegex(ConfigError, "unknown top-level"):
            self.load({"models": {}, "secret": "no"})

    def test_invalid_values(self):
        for changes in (
            {"provider": "unknown"}, {"model": ""}, {"max_tokens": True},
            {"max_tokens": 0}, {"temperature": -1}, {"temperature": float("nan")},
            {"timeout": 0}, {"max_retries": 3}, {"max_retries": True},
            {"token_limit_field": "limit"}, {"api_key_env": "a key"},
        ):
            with self.subTest(changes=changes), self.assertRaises(ConfigError):
                ModelConfig(**{"name": "m", "provider": "openai", "model": "m", **changes})

    def test_custom_endpoint_requires_explicit_key_environment(self):
        for provider in ("anthropic", "openai"):
            with self.subTest(provider=provider), self.assertRaisesRegex(ConfigError, "api_key_env"):
                ModelConfig("m", provider, "m", base_url="https://gateway.example/v1")

    def test_endpoint_rejects_credentials_queries_and_fragments(self):
        for url in ("https://u:p@host.example", "https://host.example?key=secret", "https://host.example/#fragment", "ftp://host.example", "https://host.example:bad"):
            with self.subTest(url=url), self.assertRaises(ConfigError):
                ModelConfig("m", "openai", "m", base_url=url, api_key_env="CUSTOM_KEY")

    def test_extra_body_cannot_override_core_fields(self):
        for key in ("model", "messages", "max_tokens", "max_completion_tokens", "temperature", "reasoning_effort", "stream", "base_url", "api_key_env"):
            with self.subTest(key=key), self.assertRaisesRegex(ConfigError, "core field"):
                ModelConfig("m", "openai", "m", extra_body={key: "override"})
        cfg = ModelConfig("m", "openai", "m", extra_body={"top_k": 4}, reasoning_effort="minimal")
        self.assertEqual(cfg.extra_body, {"top_k": 4})

    def test_provider_only_fields_are_not_silently_ignored(self):
        for provider, fields in (
            ("anthropic", {"extra_body": {"top_k": 4}}),
            ("openai", {"thinking": "adaptive"}),
            ("local", {"reasoning_effort": "low"}),
            ("anthropic", {"device": "cpu"}),
        ):
            with self.subTest(provider=provider, fields=fields), self.assertRaises(ConfigError):
                ModelConfig("m", provider, "m", **fields)

    def test_unsupported_controls_fail_before_any_sdk_call(self):
        for provider, model, fields in (
            ("anthropic", "claude-haiku-5-5", {"fallback": "default"}),
            ("anthropic", "claude-opus-5-5", {"fallback": "not-a-mode"}),
            ("anthropic", "custom", {"thinking": {"type": "adaptive", "display": "updates"}}),
            ("anthropic", "custom", {"thinking": {"type": "between_tools", "display": "omitted"}}),
            ("local", "weights", {"temperature": 0.5}),
        ):
            with self.subTest(fields=fields), self.assertRaises(ConfigError):
                ModelConfig("m", provider, model, **fields)

    def test_invalid_official_thinking_is_rejected(self):
        for model, fields in (
            ("claude-opus-5-5", {"thinking": "disabled"}),
            ("claude-sonnet-5-5", {"thinking": "between_tools", "effort": "max"}),
            ("claude-haiku-5-5", {"temperature": 0}),
        ):
            with self.subTest(model=model), self.assertRaises(ConfigError):
                ModelConfig("m", "anthropic", model, **fields)


class ParsingTests(unittest.TestCase):
    def test_narrow_valid_forms(self):
        for text in ("J", " J\n", "J.", "Option J", "Recipe J!", "Approach J.", "option j"):
            with self.subTest(text=text):
                self.assertEqual(parse_action(text, OPTIONS), "J")
        self.assertEqual(parse_action("Option F", OPTIONS), "F")

    def test_rejects_prose_ambiguous_or_thinking_text(self):
        for text in ("", "JF", "J or F", "I choose J", "Option J because it wins", "<think>F</think>J", "**J**", '"J"', "J..", "Option K", "J\nF"):
            with self.subTest(text=text), self.assertRaises(ModelResponseError):
                parse_action(text, OPTIONS)

    def test_mock_does_not_import_any_provider(self):
        real_import = builtins.__import__
        def forbid(name, *args, **kwargs):
            if name.split(".")[0] in {"anthropic", "openai", "transformers", "torch"}:
                raise AssertionError(f"unexpected import: {name}")
            return real_import(name, *args, **kwargs)
        with patch("builtins.__import__", side_effect=forbid):
            backend = create_backend(ModelConfig("offline", "mock", "mock"))
            decision = backend.choose("Choose", OPTIONS)
            self.assertEqual(decision.action, "J")
            self.assertEqual(decision.served_model, "mock:first-option")
            self.assertIn("MOCK", decision.text)
            backend.close()
            for provider in ("anthropic", "openai", "hf"):
                create_backend(ModelConfig("lazy", provider, "m")).close()


class AnthropicTests(unittest.TestCase):
    def test_official_fallback_stream_and_metadata(self):
        response = anthropic_response(text="Option F.", model="fallback-model")
        client = anthropic_client(response)
        constructor = Mock(return_value=client)
        config = ModelConfig("opus", "anthropic", "claude-opus-5-5")
        with patch.dict(sys.modules, {"anthropic": NS(Anthropic=constructor)}), patch.dict(os.environ, {"ANTHROPIC_BASE_URL": "https://unapproved.example"}):
            backend = create_backend(config)
            constructor.assert_not_called()
            decision = backend.choose("Choose", OPTIONS)
            params = client.beta.messages.stream.call_args.kwargs
            self.assertEqual(params["betas"], ["server-side-fallback-2026-07-01"])
            self.assertEqual(params["fallbacks"], "default")
            self.assertEqual(params["thinking"], {"type": "adaptive"})
            self.assertEqual(params["output_config"], {"effort": "medium"})
            self.assertEqual(params["max_tokens"], 4096)
            client.messages.stream.assert_not_called()
            self.assertEqual(constructor.call_args.kwargs["base_url"], "https://api.anthropic.com")
            self.assertEqual(constructor.call_args.kwargs["max_retries"], 2)
            self.assertEqual(constructor.call_args.kwargs["timeout"], 120)
            self.assertEqual(decision.action, "F")
            self.assertTrue(decision.fallback)
            self.assertEqual(decision.requested_model, config.model)
            self.assertEqual(decision.served_model, "fallback-model")
            self.assertEqual(decision.usage["output_tokens"], 2)
            backend.close()
            backend.close()
            client.close.assert_called_once()

    def test_haiku_or_disabled_fallback_uses_regular_stream(self):
        for model, fallback in (("claude-haiku-5-5", None), ("claude-opus-5-5", False)):
            with self.subTest(model=model):
                client = anthropic_client(anthropic_response(model=model))
                backend = create_backend(ModelConfig("m", "anthropic", model, fallback=fallback))
                backend._client = client
                backend.choose("Choose", OPTIONS)
                client.messages.stream.assert_called_once()
                client.beta.messages.stream.assert_not_called()

    def test_custom_endpoint_has_no_inferred_features_or_official_key(self):
        client = anthropic_client(anthropic_response())
        constructor = Mock(return_value=client)
        config = ModelConfig("third", "anthropic", "claude-opus-5-5", base_url="https://gateway.example", api_key_env="CUSTOM_KEY")
        with patch.dict(sys.modules, {"anthropic": NS(Anthropic=constructor)}), patch.dict(os.environ, {"CUSTOM_KEY": "custom", "ANTHROPIC_API_KEY": "official", "ANTHROPIC_AUTH_TOKEN": "oauth"}):
            create_backend(config).choose("Choose", OPTIONS)
            self.assertEqual(constructor.call_args.kwargs["api_key"], "custom")
            self.assertIsNone(constructor.call_args.kwargs["auth_token"])
            self.assertEqual(set(client.messages.stream.call_args.kwargs), {"model", "max_tokens", "messages"})
            client.beta.messages.stream.assert_not_called()
        with patch.dict(sys.modules, {"anthropic": NS(Anthropic=constructor)}), patch.dict(os.environ, {"ANTHROPIC_API_KEY": "official"}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "CUSTOM_KEY"):
                create_backend(config).choose("Choose", OPTIONS)

    def test_bad_stop_reason_checked_before_content(self):
        class Response:
            model = "claude-opus-5-5"
            usage = {"input_tokens": 7}
            stop_details = None
            @property
            def content(self):
                raise AssertionError("content must not be inspected")
        for reason in ("refusal", "max_tokens", "tool_use", "pause_turn", "stop_sequence", None):
            with self.subTest(reason=reason):
                response = Response()
                response.stop_reason = reason
                backend = create_backend(ModelConfig("m", "anthropic", "claude-opus-5-5"))
                backend._client = anthropic_client(response)
                with self.assertRaises(ModelResponseError) as caught:
                    backend.choose("Choose", OPTIONS)
                self.assertEqual(caught.exception.stop_reason, reason)
                self.assertEqual(caught.exception.usage, {"input_tokens": 7})

    def test_invalid_text_and_empty_text_diagnostics(self):
        for text in ("", "J because it wins"):
            with self.subTest(text=text):
                backend = create_backend(ModelConfig("m", "anthropic", "claude-opus-5-5"))
                backend._client = anthropic_client(anthropic_response(text=text))
                with self.assertRaises(ModelResponseError) as caught:
                    backend.choose("Choose", OPTIONS)
                self.assertEqual(caught.exception.requested_model, "claude-opus-5-5")
                self.assertEqual(caught.exception.stop_reason, "end_turn")

    def test_no_nested_retries_or_raw_exception_text(self):
        client = anthropic_client(None)
        client.messages.stream.side_effect = RuntimeError("secret-credential")
        backend = create_backend(ModelConfig("m", "anthropic", "claude-haiku-5-5"))
        backend._client = client
        with self.assertRaises(ModelResponseError) as caught:
            backend.choose("Choose", OPTIONS)
        client.messages.stream.assert_called_once()
        self.assertNotIn("secret-credential", str(caught.exception))


class OpenAICompatibleTests(unittest.TestCase):
    def backend(self, response=None, **config):
        client = NS(chat=NS(completions=NS(create=Mock(return_value=response or openai_response()))), close=Mock())
        backend = create_backend(ModelConfig("third", "openai", "remote-model", **config))
        backend._client = client
        return backend, client

    def test_minimal_and_explicit_optional_params(self):
        backend, client = self.backend()
        decision = backend.choose("Choose", OPTIONS)
        self.assertEqual(set(client.chat.completions.create.call_args.kwargs), {"model", "messages", "max_tokens"})
        self.assertEqual(decision.action, "F")
        self.assertEqual(decision.usage["total_tokens"], 12)
        backend, client = self.backend(token_limit_field="max_completion_tokens", temperature=0.2, reasoning_effort="minimal", extra_body={"top_k": 3})
        backend.choose("Choose", OPTIONS)
        params = client.chat.completions.create.call_args.kwargs
        self.assertNotIn("max_tokens", params)
        self.assertEqual(params["max_completion_tokens"], 4096)
        self.assertEqual(params["reasoning_effort"], "minimal")
        self.assertEqual(params["extra_body"], {"top_k": 3})

    def test_rejects_refusal_length_filter_empty_and_tool_calls(self):
        for response in (
            openai_response(refusal="declined"), openai_response(finish_reason="length"),
            openai_response(finish_reason="content_filter"), openai_response(finish_reason="tool_calls"),
            openai_response(text=""), openai_response(text=None), NS(choices=[], model="remote-model"),
        ):
            with self.subTest(response=response):
                backend, _ = self.backend(response)
                with self.assertRaises(ModelResponseError):
                    backend.choose("Choose", OPTIONS)

    def test_third_party_claude_uses_openai_sdk_only(self):
        backend, client = self.backend()
        constructor = Mock(return_value=client)
        config = ModelConfig("claude-proxy", "openai_compatible", "claude-platform-id", base_url="https://gateway.example/v1", api_key_env="CUSTOM_KEY")
        with patch.dict(sys.modules, {"openai": NS(OpenAI=constructor), "anthropic": None}), patch.dict(os.environ, {"CUSTOM_KEY": "custom", "OPENAI_API_KEY": "official"}):
            create_backend(config).choose("Choose", OPTIONS)
        kwargs = constructor.call_args.kwargs
        self.assertEqual(kwargs["api_key"], "custom")
        self.assertEqual(kwargs["base_url"], "https://gateway.example/v1")
        self.assertEqual(kwargs["timeout"], 120)
        self.assertEqual(kwargs["max_retries"], 2)

    def test_official_endpoint_pinned_against_environment_override(self):
        _, client = self.backend()
        constructor = Mock(return_value=client)
        with patch.dict(sys.modules, {"openai": NS(OpenAI=constructor)}), patch.dict(os.environ, {"OPENAI_BASE_URL": "https://unapproved.example"}):
            create_backend(ModelConfig("m", "openai", "m")).choose("Choose", OPTIONS)
        self.assertEqual(constructor.call_args.kwargs["base_url"], "https://api.openai.com/v1")


class LocalTests(unittest.TestCase):
    def fakes(self, output=None, text="J"):
        tokenizer = NS(
            apply_chat_template=Mock(return_value=[[11, 12, 13]]),
            decode=Mock(return_value=text),
            eos_token_id=2,
        )
        model = NS(
            to=Mock(), eval=Mock(),
            generate=Mock(return_value=output if output is not None else [[11, 12, 13, 21, 2]]),
            config=NS(max_position_embeddings=8192),
            generation_config=NS(eos_token_id=2),
        )
        tokenizer_loader = Mock(return_value=tokenizer)
        model_loader = Mock(return_value=model)
        modules = {
            "torch": NS(no_grad=nullcontext, float32="float32", float16="float16", bfloat16="bfloat16"),
            "transformers": NS(AutoTokenizer=NS(from_pretrained=tokenizer_loader), AutoModelForCausalLM=NS(from_pretrained=model_loader)),
        }
        return modules, tokenizer, model, tokenizer_loader, model_loader

    def test_cached_chat_template_generated_tokens_only(self):
        modules, tokenizer, model, tokenizer_loader, model_loader = self.fakes()
        config = ModelConfig("local", "hf", "weights", dtype="float32", device="cpu", revision="r1")
        with patch.dict(sys.modules, modules):
            backend = create_backend(config)
            tokenizer_loader.assert_not_called()
            decision = backend.choose("Choose", OPTIONS)
            backend.choose("Choose again", OPTIONS)
        self.assertEqual(decision.action, "J")
        self.assertEqual(decision.usage, {"input_tokens": 3, "output_tokens": 2})
        tokenizer_loader.assert_called_once_with("weights", local_files_only=True, trust_remote_code=False, revision="r1")
        self.assertEqual(model_loader.call_args.kwargs["torch_dtype"], "float32")
        self.assertFalse(model_loader.call_args.kwargs["trust_remote_code"])
        self.assertTrue(model_loader.call_args.kwargs["local_files_only"])
        model.eval.assert_called_once()
        model.to.assert_called_once_with("cpu")
        self.assertEqual(tokenizer.decode.call_args.args[0], [21, 2])
        self.assertTrue(tokenizer.apply_chat_template.call_args.kwargs["add_generation_prompt"])
        self.assertFalse(model.generate.call_args.kwargs["do_sample"])

    def test_download_requires_opt_in(self):
        modules, _, _, tokenizer_loader, model_loader = self.fakes()
        with patch.dict(sys.modules, modules):
            create_backend(ModelConfig("local", "local", "weights"), allow_download=True).choose("Choose", OPTIONS)
        self.assertFalse(tokenizer_loader.call_args.kwargs["local_files_only"])
        self.assertFalse(model_loader.call_args.kwargs["local_files_only"])
        self.assertFalse(model_loader.call_args.kwargs["trust_remote_code"])

    def test_cap_rejected_before_decode_unless_eos(self):
        for final_token, should_fail in ((21, True), (2, False)):
            modules, tokenizer, _, _, _ = self.fakes(output=[[11, 12, 13, final_token]])
            with self.subTest(final_token=final_token), patch.dict(sys.modules, modules):
                backend = create_backend(ModelConfig("local", "local", "weights", max_tokens=1))
                if should_fail:
                    with self.assertRaises(ModelResponseError) as caught:
                        backend.choose("Choose", OPTIONS)
                    self.assertEqual(caught.exception.stop_reason, "max_tokens")
                    tokenizer.decode.assert_not_called()
                else:
                    self.assertEqual(backend.choose("Choose", OPTIONS).action, "J")

    def test_context_not_silently_truncated_and_thinking_not_stripped(self):
        modules, _, model, _, _ = self.fakes()
        model.config.max_position_embeddings = 2
        with patch.dict(sys.modules, modules), self.assertRaisesRegex(ModelResponseError, "not truncated"):
            create_backend(ModelConfig("local", "local", "weights")).choose("Choose", OPTIONS)
        model.generate.assert_not_called()
        modules, _, _, _, _ = self.fakes(text="<think>F</think>J")
        with patch.dict(sys.modules, modules), self.assertRaises(ModelResponseError):
            create_backend(ModelConfig("local", "local", "weights")).choose("Choose", OPTIONS)


if __name__ == "__main__":
    unittest.main()
