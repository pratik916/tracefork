"""Record-mode routing for adapters that bind more than one client.

Every bound client keeps its own network settings (proxy, client certificate,
TLS, custom transport) while all of them record through ONE shared capture
transport, so exchange order and async batch detection still span them. Each
installed client tags its requests with the client it replaced, and the shared
transport's inner sends each request out through that client.
"""

from __future__ import annotations

from typing import Any

from ..transport import AsyncTraceforkTransport, TraceforkTransport

__all__ = ["UpstreamRouter", "routed_client", "is_tracefork_client", "original_client"]

_UPSTREAM = "tracefork_upstream"
# Client settings the replaced client would have applied to every request.
_CLIENT_SETTINGS = ("headers", "auth", "timeout", "follow_redirects", "event_hooks")


class UpstreamRouter:
    """The shared transports' inner: forward each request via its tagged client."""

    def handle_request(self, request: Any) -> Any:
        return _route(request, "sync").handle_request(request)

    async def handle_async_request(self, request: Any) -> Any:
        return await _route(request, "async").handle_async_request(request)


def _route(request: Any, side: str) -> Any:
    client = request.extensions.get(_UPSTREAM)
    # `_transport_for_url` honours the client's proxy mounts; `_transport` alone does not.
    pick = getattr(client, "_transport_for_url", None)
    transport = pick(request.url) if callable(pick) else getattr(client, "_transport", None)
    if transport is None:
        raise RuntimeError(
            f"record mode: the bound target has no {side} client transport to record through"
        )
    return transport


class _Tagged:
    """Sync and async transport that marks requests with their upstream client."""

    def __init__(self, shared: Any, upstream: Any) -> None:
        self._shared = shared
        self._upstream = upstream

    def handle_request(self, request: Any) -> Any:
        request.extensions[_UPSTREAM] = self._upstream
        return self._shared.handle_request(request)

    async def handle_async_request(self, request: Any) -> Any:
        request.extensions[_UPSTREAM] = self._upstream
        return await self._shared.handle_async_request(request)

    def __enter__(self) -> _Tagged:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    async def __aenter__(self) -> _Tagged:
        return self

    async def __aexit__(self, *exc: object) -> None:
        return None

    def close(self) -> None:
        return None

    async def aclose(self) -> None:
        return None


def routed_client(client_cls: Any, shared: Any, upstream: Any) -> Any:
    """A ``client_cls`` recording through ``shared`` and sending via ``upstream``."""
    settings = {n: getattr(upstream, n) for n in _CLIENT_SETTINGS if hasattr(upstream, n)}
    return client_cls(transport=_Tagged(shared, upstream), **settings)


def is_tracefork_client(client: Any) -> bool:
    """Whether an earlier ``bind`` installed ``client``."""
    transport = getattr(client, "_transport", None)
    return isinstance(transport, (_Tagged, TraceforkTransport, AsyncTraceforkTransport))


def original_client(owner: Any, name: str, current: Any) -> Any:
    """The client ``owner.<name>`` held before any ``bind``; ``current`` is what it
    holds now. Remembered on ``owner`` so a later record does not wrap a tracefork
    client and send its traffic into the earlier tape."""
    key = f"_tracefork_original{name}"
    if is_tracefork_client(current):
        return getattr(owner, "__dict__", {}).get(key)
    object.__setattr__(owner, key, current)
    return current
