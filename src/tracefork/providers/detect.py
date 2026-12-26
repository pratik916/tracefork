"""Which provider's wire format one recorded exchange used.

A tape does not record its provider, and one tape can mix several, so the
consumers that price or export an exchange ask here rather than assuming
Anthropic. The signals are the recorded URL path and the raw bytes.

Deliberately a free function, not a `ProviderAdapter` method: adding one to the
Protocol would break existing plugins.
"""

from __future__ import annotations

import json
import re
from typing import Any
from urllib.parse import urlsplit

from .. import eventstream, pricing
from .base import get_adapter, registered_providers

__all__ = ["detect_provider"]


_BUILTIN = frozenset({"anthropic", "openai", "gemini", "bedrock"})
_BEDROCK_PATH_RE = re.compile(r"/model/[^/]+/(?:invoke|converse)")


def detect_provider(
    request_bytes: bytes, response_bytes: bytes, request_url: str | None = None
) -> str | None:
    """The provider name for one exchange, or ``None`` if nothing identifies it.

    First match wins: URL path, Bedrock markers, response shape, request
    shape, then registered plugin adapters. Never raises.
    """
    try:
        request = _json_object(request_bytes)
        return (
            _from_url(request_url)
            or _from_bedrock_markers(request, response_bytes)
            or _from_response(response_bytes)
            or _from_request(request)
            or _from_plugins(response_bytes)
        )
    except Exception:
        return None


def _json_object(body: bytes) -> dict[str, Any]:
    try:
        parsed = json.loads(body)
    except (ValueError, RecursionError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _from_url(url: str | None) -> str | None:
    """Matches on the path, never the host, so proxies work."""
    if not url:
        return None
    try:
        path = urlsplit(url).path
    except ValueError:
        return None
    if ":generateContent" in path or ":streamGenerateContent" in path:
        return "gemini"
    if _BEDROCK_PATH_RE.search(path):
        return "bedrock"
    if path.endswith(("/chat/completions", "/completions", "/responses")):
        return "openai"
    if path.endswith("/v1/messages"):
        return "anthropic"
    return None


def _from_bedrock_markers(request: dict[str, Any], response: bytes) -> str | None:
    """Checked before the response shape: InvokeModel responses are identical
    to Anthropic's."""
    version = request.get("anthropic_version")
    model = request.get("model")
    output = _json_object(response).get("output")
    if (
        (isinstance(version, str) and version.startswith("bedrock-"))
        or (isinstance(model, str) and "anthropic.claude" in model)
        or eventstream.has_valid_prelude(response)
        # OpenAI Responses bodies also have `output`, but it is a list.
        or (isinstance(output, dict) and "message" in output)
    ):
        return "bedrock"
    return None


def _from_response(response: bytes) -> str | None:
    for event in pricing._objects(response):
        if not isinstance(event, dict):
            continue
        if any(key in event for key in ("candidates", "usageMetadata", "modelVersion")):
            return "gemini"
        kind, shape = event.get("type"), event.get("object")
        if (
            "choices" in event
            or (isinstance(shape, str) and shape.startswith("chat.completion"))
            or shape == "response"
            or (isinstance(kind, str) and kind.startswith("response."))
        ):
            return "openai"
        if kind in ("message", "message_start", "error"):
            return "anthropic"
    return None


def _from_request(request: dict[str, Any]) -> str | None:
    if isinstance(request.get("contents"), list):
        return "gemini"
    model = request.get("model")
    if not isinstance(model, str):
        return None
    for provider in pricing.registered_providers():
        if model in pricing.registered_models(provider):
            return provider
    return "anthropic" if model.startswith("claude-") else None


def _from_plugins(response: bytes) -> str | None:
    for name in registered_providers():
        if name in _BUILTIN:
            continue
        try:
            norm = get_adapter(name).parse_response(response)
        except Exception:
            continue
        if norm.model or norm.content or (norm.input_tokens, norm.output_tokens) != (None, None):
            return name
    return None
