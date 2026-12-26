"""Host and Origin checks for the servers that bind 127.0.0.1.

Binding loopback keeps other machines out, not the user's own browser. A page
whose name is rebound to 127.0.0.1 is same-origin with the server, so only the
`Host` header gives it away; a cross-site page can also POST without reading the
answer, so the live server checks `Origin` on state-changing requests too.

Not Starlette's `TrustedHostMiddleware`: it splits `Host` at the first ``:``, so
``[::1]:7777`` can never match. Pure ASGI, so streamed responses (the SSE tail)
pass through untouched.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from urllib.parse import urlsplit

from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

__all__ = ["LocalGuard", "LOOPBACK_HOSTS"]

LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "[::1]"})
_HOST = re.compile(r"(\[[0-9a-fA-F:.]+\]|[^\[\]:/@\s]+)(?::\d{1,5})?")
_SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})


def _bracketed(name: str) -> str:
    """A host name as it appears in a `Host` header."""
    name = name.lower()
    return f"[{name}]" if ":" in name and not name.startswith("[") else name


class LocalGuard:
    """Answer 403 to a request whose `Host` is neither a loopback name nor one
    of `extra_hosts` (any port). With `check_origin`, also to a state-changing
    request whose `Origin` is not the `Host` it was sent to; a request without
    `Origin` passes, since browsers always send it on those and curl never does.
    """

    def __init__(
        self,
        app: ASGIApp,
        *,
        extra_hosts: Iterable[str] = (),
        check_origin: bool = False,
        hint: str = "",
    ) -> None:
        self.app = app
        self.hosts = LOOPBACK_HOSTS | {_bracketed(h) for h in extra_hosts}
        self.check_origin = check_origin
        self.hint = hint

    def _refusal(self, scope: Scope) -> str:
        headers = scope["headers"]
        hosts = [value.decode("latin-1") for name, value in headers if name == b"host"]
        match = _HOST.fullmatch(hosts[0]) if len(hosts) == 1 else None
        if match is None or match[1].lower() not in self.hosts:
            return f"Host {', '.join(hosts)!r} is not allowed{self.hint}"
        if self.check_origin and scope["method"] not in _SAFE_METHODS:
            for name, value in headers:
                if name != b"origin":
                    continue
                origin = value.decode("latin-1")
                parts = urlsplit(origin)
                if (
                    parts.scheme not in ("http", "https")
                    or parts.netloc.lower() != hosts[0].lower()
                ):
                    return f"cross-origin request refused (Origin {origin!r})"
        return ""

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and (why := self._refusal(scope)):
            await JSONResponse({"error": why}, status_code=403)(scope, receive, send)
            return
        await self.app(scope, receive, send)
