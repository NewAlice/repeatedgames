"""Exercise installed SDK serialization against in-memory HTTP transports."""
import importlib.util
import importlib.metadata
import json
import unittest

from repeatedgames.config import ModelConfig
from repeatedgames.models import create_backend


SDK_READY = all(importlib.util.find_spec(name) for name in ('anthropic', 'openai', 'httpx2'))
if SDK_READY:
    SDK_READY = tuple(int(p) for p in importlib.metadata.version('anthropic').split('.')[:2]) >= (2, 22)


@unittest.skipUnless(SDK_READY, 'Requires current API SDKs and httpx2')
class SDKTransportTests(unittest.TestCase):
    def test_openai_third_party_claude_wire_request(self):
        import httpx
        import openai
        captured = []

        def respond(request):
            captured.append((str(request.url), json.loads(request.content)))
            return httpx.Response(200, json={
                'id': 'offline-test', 'object': 'chat.completion', 'created': 0,
                'model': 'gateway-claude',
                'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': 'J'},
                             'finish_reason': 'stop'}],
                'usage': {'prompt_tokens': 5, 'completion_tokens': 1, 'total_tokens': 6}})

        cfg = ModelConfig(name='third', provider='openai_compatible', model='gateway-claude',
                          base_url='https://gateway.example.invalid/v1', api_key_env='TEST_KEY',
                          token_limit_field='max_completion_tokens', max_tokens=2048)
        backend = create_backend(cfg)
        backend._client = openai.OpenAI(api_key='offline-placeholder', base_url=cfg.base_url,
                                       http_client=httpx.Client(transport=httpx.MockTransport(respond)))
        try:
            decision = backend.choose('Choose J or F.', ('J', 'F'))
        finally:
            backend.close()
        self.assertEqual(decision.action, 'J')
        self.assertEqual(captured[0][0], 'https://gateway.example.invalid/v1/chat/completions')
        self.assertEqual(captured[0][1]['max_completion_tokens'], 2048)
        self.assertNotIn('temperature', captured[0][1])
        self.assertNotIn('thinking', captured[0][1])

    def test_anthropic_stream_with_and_without_fallback(self):
        import anthropic
        import httpx2
        for fallback in (False, 'default'):
            with self.subTest(fallback=fallback):
                captured = []

                def respond(request):
                    captured.append((dict(request.headers), json.loads(request.content)))
                    events = [
                        ('message_start', {'type': 'message_start', 'message': {
                            'id': 'offline-test', 'type': 'message', 'role': 'assistant',
                            'model': 'claude-opus-5-5', 'content': [], 'stop_reason': None,
                            'stop_sequence': None, 'usage': {'input_tokens': 5, 'output_tokens': 0}}}),
                        ('content_block_start', {'type': 'content_block_start', 'index': 0,
                                                 'content_block': {'type': 'text', 'text': ''}}),
                        ('content_block_delta', {'type': 'content_block_delta', 'index': 0,
                                                 'delta': {'type': 'text_delta', 'text': 'J'}}),
                        ('content_block_stop', {'type': 'content_block_stop', 'index': 0}),
                        ('message_delta', {'type': 'message_delta', 'delta': {
                            'stop_reason': 'end_turn', 'stop_sequence': None}, 'usage': {'output_tokens': 1}}),
                        ('message_stop', {'type': 'message_stop'}),
                    ]
                    content = ''.join(f'event: {name}\ndata: {json.dumps(data)}\n\n' for name, data in events)
                    return httpx2.Response(200, headers={'content-type': 'text/event-stream'}, content=content)

                cfg = ModelConfig(name='opus', provider='anthropic', model='claude-opus-5-5',
                                  fallback=fallback)
                backend = create_backend(cfg)
                backend._client = anthropic.Anthropic(api_key='offline-placeholder',
                    http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(respond)))
                try:
                    decision = backend.choose('Choose J or F.', ('J', 'F'))
                finally:
                    backend.close()
                self.assertEqual(decision.action, 'J')
                headers, body = captured[0]
                self.assertTrue(body['stream'])
                self.assertEqual(body['thinking']['type'], 'adaptive')
                if fallback:
                    self.assertEqual(body['fallbacks'], 'default')
                    self.assertIn('server-side-fallback-2026-07-01', headers['anthropic-beta'])
                else:
                    self.assertNotIn('fallbacks', body)


if __name__ == '__main__':
    unittest.main()
