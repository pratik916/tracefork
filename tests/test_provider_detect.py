"""`providers.detect_provider`: which wire format one recorded exchange used."""

from __future__ import annotations

import json

import pytest

from tracefork.providers import detect_provider, get_adapter, register_adapter
from tracefork.providers.base import _REGISTRY, NormalizedResponse

_MESSAGE = b'{"type":"message","content":[],"usage":{"input_tokens":1,"output_tokens":1}}'


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://h/v1beta/models/gemini-1.5-flash:generateContent?key=K", "gemini"),
        ("http://127.0.0.1:1/v1beta/models/m:streamGenerateContent?alt=sse", "gemini"),
        ("https://h/model/anthropic.claude-haiku-4-5-20251001-v1%3A0/invoke", "bedrock"),
        ("https://h/model/us.anthropic.claude-opus-4-8/converse-stream", "bedrock"),
        ("http://127.0.0.1:1/v1/chat/completions", "openai"),
        ("https://h/openai/deployments/d/completions?api-version=1", "openai"),
        ("https://h/v1/responses", "openai"),
        ("http://127.0.0.1:1/v1/messages", "anthropic"),
    ],
)
def test_url_path_wins(url, expected):
    assert detect_provider(b"{}", b"{}", url) == expected


@pytest.mark.parametrize(
    ("request_bytes", "response_bytes", "expected"),
    [
        # Bedrock markers come before the Anthropic response shape.
        (b'{"anthropic_version":"bedrock-2023-05-31"}', _MESSAGE, "bedrock"),
        (b'{"model":"us.anthropic.claude-opus-4-8"}', _MESSAGE, "bedrock"),
        (b"{}", b'{"output":{"message":{"content":[]}},"stopReason":"end_turn"}', "bedrock"),
        # OpenAI Responses has an `output` LIST, not a Converse dict.
        (b"{}", b'{"object":"response","output":[{"type":"message"}]}', "openai"),
        (b"{}", b'{"candidates":[]}', "gemini"),
        (b"{}", b'[{"usageMetadata":{"promptTokenCount":1}}]', "gemini"),
        (b"{}", b'data: {"modelVersion":"gemini-1.5-pro"}\n\n', "gemini"),
        (b"{}", b'{"choices":[]}', "openai"),
        (b"{}", b'data: {"object":"chat.completion.chunk"}\n\n', "openai"),
        (b"{}", b'data: {"type":"response.created"}\n\n', "openai"),
        (b"{}", _MESSAGE, "anthropic"),
        (b"{}", b'data: {"type":"message_start","message":{}}\n\n', "anthropic"),
        (b"{}", b'{"type":"error","error":{}}', "anthropic"),
        (b'{"contents":[]}', b"{}", "gemini"),
        (b'{"model":"gpt-4o-mini"}', b"{}", "openai"),
        (b'{"model":"claude-not-in-the-snapshot"}', b"{}", "anthropic"),
    ],
)
def test_body_rules(request_bytes, response_bytes, expected):
    assert detect_provider(request_bytes, response_bytes) == expected


@pytest.mark.parametrize(
    ("request_bytes", "response_bytes"),
    [
        (b"\xff\x00garbage", b"\xff\x00garbage"),
        (b"[]", b"[]"),
        (b"{}", b"{}"),
        (b'{"model":5}', b'{"type":["message"],"object":7,"output":"x"}'),
        (b"null", b"not json"),
    ],
)
def test_unrecognised_is_none(request_bytes, response_bytes):
    assert detect_provider(request_bytes, response_bytes, "http://[::bad") is None


def test_plugin_adapter_claims_its_own_format():
    class Plugin(type(get_adapter("anthropic"))):
        name = "detect_plugin"

        def parse_response(self, response_bytes):
            data = json.loads(response_bytes)
            return NormalizedResponse(model=data.get("engine"))

    register_adapter(Plugin())
    try:
        assert detect_provider(b"{}", b'{"engine":"e1"}') == "detect_plugin"
        assert detect_provider(b"{}", b"{}") is None
    finally:
        _REGISTRY.pop("detect_plugin", None)
