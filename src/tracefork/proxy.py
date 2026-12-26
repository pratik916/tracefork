"""Localhost base-URL record/replay proxy — for clients tracefork's in-process
httpx2 seam can't reach: curl, Node, Go, or any Python code you don't control.

**Shape**: the client points its ``base_url``/endpoint at
``http://127.0.0.1:<port>`` instead of the provider directly. Record mode
forwards each request to the real upstream (over TLS, real network) and tees
request+response bytes into a ``Tape``; replay mode serves recorded bytes back
with **no upstream at all** — an unrecorded request (another method, another
path or a real request-body change) is a hard error, mirroring
``transport.py``'s replay contract at this layer. This is a **base-URL proxy,
not a transparent TLS MITM**: it does not
generate a CA or intercept a client's ``CONNECT`` tunnel, so a client must be
able to set its own base URL (every major provider SDK, curl, and any HTTP
client can) — see the module's honest-scope note below for exactly what this
does and does not cover.

**Host check.** Both apps refuse (403) a `Host` header that is not a loopback
name or one of `allowed_hosts` (``--allow-host``), so a page rebound to
127.0.0.1 cannot read recorded responses (``local_guard.py``). `Origin` is not
checked: desktop clients send odd ones, and the proxy adds no credentials.

**Outside the full determinism boundary.** Everywhere else in tracefork, the
agent reads time/ids/random draws through an in-process ``NondetSource``
(``nondet.py``) that a ``Recorder`` can capture and a ``ReplayNondet`` can
serve back bit-exact. A non-Python client on the other side of a TCP socket
has no such seam — tracefork cannot see, let alone virtualize, whatever
timestamp/UUID/random material the client folds into its own request bodies
or headers. So bit-exact replay through this proxy depends entirely on the
client sending a **canonically-identical request** on both the record and the
replay run; if the client bakes in something that changes call-to-call (a
fresh idempotency key, a client-side timestamp), configure a
``RequestMatcher`` (``matcher.py``) that normalizes it away, the same seam
``transport.py`` uses for Gemini/Bedrock's volatile fields. This proxy also
does not record or replay the async concurrency-completion ordering that
``AsyncTraceforkTransport`` does for in-process ``asyncio.gather``/``TaskGroup``
fan-out — each incoming request is matched to its recorded exchange
independently, by fingerprint, not by a reconstructed schedule.

**Reused, not duplicated.** Storage/hashing is ``tape.py``'s ``Tape``,
completely unchanged; request matching for the replay-time divergence check is
``matcher.py``'s existing ``RequestMatcher`` protocol (default: the identity
matcher, i.e. raw ``sha256`` of the request body — byte-for-byte the same
contract as the in-process transport).

**Method and path** are checked on top of the matcher's fingerprint, against
what the tape recorded per exchange; an exchange with no recorded method or URL
(a pre-v9 or hand-built tape) is not checked for what it lacks. The host is
never compared. A URL recorded by this proxy must have the same
(percent-decoded) path; one recorded by the in-process transport may differ by
a leading prefix such as ``/v1``, since clients split base URL and path
differently. A matcher with ``match_url=False`` skips the path check only. The
**query string is not checked** under body-only matchers: it is never stored,
because it can carry credentials (``--matcher gemini`` or ``redacting`` checks
it).

**Streaming (SSE).** Record mode tees the upstream response chunk-by-chunk
*while forwarding* it (``httpx2``'s ``stream=True`` + ``aiter_bytes()``, wired
into a ``StreamingResponse``) rather than buffering the whole body before the
client sees the first byte, so a real streaming exchange is captured
correctly without adding latency. The response's status and content
type are recorded and replayed. A tape recorded before that holds neither: it
replays as 200, and ``_sniff_content_type`` tells SSE from JSON by its framing.

**Browsers.** Both proxies refuse requests another web page makes (see
``local_guard.py``). They never add credentials, so such a request carries none
of the user's, but it could still pollute a recording or use up a recorded reply.
"""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import AsyncIterator, Iterable
from pathlib import Path
from urllib.parse import unquote, urlsplit

import httpx2
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.datastructures import Headers

from .constants import PROXY_BOUNDARY
from .errors import TraceforkError
from .local_guard import LocalGuard
from .matcher import IDENTITY_MATCHER, RequestMatcher
from .nondet import DivergenceError
from .redact import RedactingMatcher, stored_response, stored_url
from .tape import Tape
from .transport import fingerprint_queues

_log = logging.getLogger(__name__)

__all__ = ["RecordProxy", "ReplayProxy", "build_record_app", "build_replay_app"]


# Headers that are connection-scoped or body-framing and must never be forwarded
# verbatim from an incoming request to the outgoing (upstream, or matcher-facing)
# one — a bog-standard reverse-proxy hop-by-hop list plus `host`/`content-length`,
# which the outgoing client recomputes for its own destination/body.
_HOP_BY_HOP_HEADERS = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
        "host",
        "content-length",
    }
)

# A fixed placeholder origin used only to build the `httpx2.Request` object the
# matcher fingerprints a request against — never dialed. It keeps the matcher's
# view of "the request" (method, path, query, headers, body) independent of
# whatever literal host:port the client happened to connect to (e.g. the ASGI
# test transport's `http://testserver` vs a real `http://127.0.0.1:8899`), so
# the SAME client request fingerprints identically whether it arrived during a
# record run or a replay run — the only thing that must match for this proxy's
# divergence check to mean anything.
_MATCHER_ORIGIN = "http://tracefork-proxy"


def _forwardable_headers(headers: Headers) -> list[tuple[str, str]]:
    return [(k, v) for k, v in headers.items() if k.lower() not in _HOP_BY_HOP_HEADERS]


def _path_and_query(request: Request) -> str:
    path = request.url.path
    if request.url.query:
        path += "?" + request.url.query
    return path


def _raw_path_and_query(request: Request) -> str:
    """The path as the client sent it, for the upstream: `request.url.path` is
    percent-decoded, which would turn an encoded slash into a separator."""
    raw = request.scope.get("raw_path")
    if not raw:
        return _path_and_query(request)
    path = str(raw.decode("latin-1")).partition("?")[0]
    return path + ("?" + request.url.query if request.url.query else "")


def _matcher_request_view(request: Request, body: bytes) -> httpx2.Request:
    """The `httpx2.Request` the matcher fingerprints — see `_MATCHER_ORIGIN`."""
    return httpx2.Request(
        request.method,
        _MATCHER_ORIGIN + _path_and_query(request),
        headers=_forwardable_headers(request.headers),
        content=body,
    )


def _host_and_path(url: str) -> tuple[str, str]:
    """(host, percent-decoded path) of a stored URL; path `""` when unknown."""
    if not url:
        return "", ""
    parts = urlsplit(url)
    return parts.netloc, unquote(parts.path) or "/"


def _checks_url(matcher: RequestMatcher) -> bool:
    """False only for a matcher that says URLs are not part of the identity."""
    while isinstance(matcher, RedactingMatcher):
        matcher = matcher.inner
    return getattr(matcher, "match_url", True)


def _paths_match(recorded_host: str, recorded: str, live: str) -> bool:
    if not recorded or recorded == live:
        return True
    if recorded_host == urlsplit(_MATCHER_ORIGIN).netloc:
        return False
    # An in-process tape: the client's base URL may have held a path prefix.
    shorter, longer = sorted((recorded, live), key=len)
    return shorter != "/" and longer.endswith(shorter)


def _sniff_content_type(body: bytes) -> str:
    """Infer a response content-type from stored bytes, for a tape that did not
    record one."""
    head = body[:16].lstrip()
    if head.startswith(b"event:") or head.startswith(b"data:"):
        return "text/event-stream"
    return "application/json"


class RecordProxy:
    """Record-mode proxy body: forwards each request to `upstream_base_url` and
    tees request+response bytes into `tape`.

    `transport` is the injectable upstream seam — a synthetic fake
    (`synthetic.py`) in tests, or omitted (real network) in production. The
    *client-facing* request (method/path/query/headers/body, built against a
    fixed placeholder origin — see `_matcher_request_view`) is what gets
    fingerprinted/stored via `matcher`, not the outgoing upstream request, so
    record and a later replay of the same client traffic fingerprint
    identically regardless of what upstream host record mode happened to talk
    to.

    With `tape_path`, each exchange is appended to that file before the client
    sees the end of its response (`Tape.append_to_file`), so a killed proxy
    loses at most the exchanges still in flight. A file that already exists
    must be the one `tape` was loaded from.
    """

    def __init__(
        self,
        tape: Tape,
        upstream_base_url: str,
        *,
        matcher: RequestMatcher | None = None,
        transport: httpx2.AsyncBaseTransport | None = None,
        tape_path: str | None = None,
    ) -> None:
        self.tape = tape
        self.tape_path = tape_path
        #: How many of the tape's exchanges `tape_path` already holds.
        self._saved = len(tape.exchanges) if tape_path and Path(tape_path).exists() else 0
        self.tape.boundary = PROXY_BOUNDARY
        self.matcher: RequestMatcher = matcher or IDENTITY_MATCHER
        self._client = httpx2.AsyncClient(base_url=upstream_base_url, transport=transport)

    def save(self) -> None:
        """Append what `tape_path` does not hold yet (see `Tape.append_to_file`)."""
        if self.tape_path is None:
            return
        self.tape.append_to_file(self.tape_path, self._saved)
        self._saved = len(self.tape.exchanges)

    async def handle(self, request: Request) -> Response:
        body = await request.body()
        arrival = self.tape.next_arrival()
        client_req = _matcher_request_view(request, body)

        upstream_req = self._client.build_request(
            request.method,
            _raw_path_and_query(request),
            headers=_forwardable_headers(request.headers),
            content=body,
        )
        upstream_resp = await self._client.send(upstream_req, stream=True)
        status_code = upstream_resp.status_code
        content_type = upstream_resp.headers.get("content-type", "application/octet-stream")

        tape = self.tape
        matcher = self.matcher

        async def body_iterator() -> AsyncIterator[bytes]:
            chunks: list[bytes] = []
            try:
                async for chunk in upstream_resp.aiter_bytes():
                    chunks.append(chunk)
                    yield chunk
            finally:
                await upstream_resp.aclose()
            # Only reached if the stream above ran to completion (not on a
            # client disconnect / cancellation) — a partial capture is never
            # written to the tape.
            if not tape.exchanges:
                tape.provenance.setdefault("matcher_name", matcher.name)
            tape.append_exchange(
                matcher.stored_request(client_req),
                stored_response(tape, b"".join(chunks), matcher, content_type=content_type),
                arrival=arrival,
                # The client-facing URL, never the upstream one: replay sees
                # the client's path, without any upstream base path.
                request_url=stored_url(str(client_req.url), matcher),
                request_method=client_req.method,
                response_status=status_code,
                response_content_type=content_type,
            )
            try:
                self.save()
            except (OSError, sqlite3.Error, TraceforkError) as exc:
                # The client still gets its response; the next save retries.
                _log.warning("tracefork proxy could not save the tape: %s", exc)

        return StreamingResponse(body_iterator(), status_code=status_code, media_type=content_type)

    async def aclose(self) -> None:
        await self._client.aclose()


class ReplayProxy:
    """Replay-mode proxy body: serves recorded bytes for each request from
    `tape`, with NO upstream.

    Requests are correlated to their recorded exchange by matcher fingerprint,
    not position, since an HTTP server can see independent client connections
    arrive in any order, and then by method and path (see the module
    docstring). Identical requests are served in the order they arrived
    at record time (see `transport.fingerprint_queues`); separate connections
    can still arrive in a different order at replay, which the proxy cannot
    detect, and completion order is not reproduced. A proxy tape recorded before
    format v8 holds neither arrival order nor a concurrency log, so its identical
    requests are served in completion order with no warning. A
    request with no (remaining) recorded match — an
    unrecorded request, another method or path, or a real body/field change the matcher does not
    normalize away — is a hard error (`DivergenceError`, surfaced as HTTP 502).
    A change the matcher normalizes away (e.g. a volatile header/field via a
    `CanonicalizingMatcher`) is tolerated, matching `transport.py`'s existing
    divergence contract.
    """

    def __init__(self, tape: Tape, *, matcher: RequestMatcher | None = None) -> None:
        self.tape = tape
        self.matcher: RequestMatcher = matcher or IDENTITY_MATCHER
        self.matched = 0
        self._fp_queue = fingerprint_queues(tape, self.matcher)
        self._check_url = _checks_url(self.matcher)
        self._recorded = [
            (
                tape.exchange_method(i),
                *_host_and_path(tape.request_urls[i] if i < len(tape.request_urls) else ""),
            )
            for i in range(len(tape.exchanges))
        ]
        #: Exchanges lacking a method or URL, which are not checked for it.
        self.unchecked = sum(1 for method, _host, path in self._recorded if not (method and path))

    def _compatible(self, idx: int, method: str, path: str) -> bool:
        recorded_method, host, recorded_path = self._recorded[idx]
        if recorded_method and recorded_method != method:
            return False
        return not self._check_url or _paths_match(host, recorded_path, path)

    async def handle(self, request: Request) -> Response:
        body = await request.body()
        client_req = _matcher_request_view(request, body)
        live_fp = self.matcher.live_fingerprint(client_req)
        queue = self._fp_queue.get(live_fp)
        # Scrubbed like the recorded URL, so a redacting matcher compares like with like.
        _host, path = _host_and_path(stored_url(str(client_req.url), self.matcher))
        idx = next(
            (i for i in queue or () if self._compatible(i, client_req.method, path)),
            None,
        )
        if queue is None or idx is None:
            why = "; that body was recorded, but for another method or path" if queue else ""
            raise DivergenceError(
                f"proxy replay: no recorded exchange matches request "
                f"{request.method} {request.url.path} (fingerprint {live_fp[:12]}; "
                f"served {self.matched}/{len(self.tape.exchanges)}){why}"
            )
        queue.remove(idx)
        _rec_req, rec_resp = self.tape.exchange(idx)
        self.matched += 1
        content_type = self.tape.exchange_content_type(idx)
        if content_type == "application/json":  # also what a tape that recorded none reports
            content_type = _sniff_content_type(rec_resp)
        return Response(
            content=rec_resp,
            status_code=self.tape.exchange_status(idx),
            media_type=content_type,
        )

    def fully_consumed(self) -> bool:
        return self.matched == len(self.tape.exchanges)


async def _divergence_handler(request: Request, exc: Exception) -> JSONResponse:
    # Registered only for `DivergenceError` below (Starlette's exception-handler
    # type is `Exception`-typed for any handler, not the specific subclass).
    return JSONResponse(status_code=502, content={"error": str(exc)})


_METHODS = ["GET", "POST", "PUT", "PATCH", "DELETE"]


def _guard_host(app: FastAPI, allowed_hosts: Iterable[str]) -> None:
    app.add_middleware(
        LocalGuard,
        extra_hosts=tuple(allowed_hosts),
        refuse_cross_site=True,
        hint="; allow it with `tracefork proxy --allow-host NAME`",
    )


def build_record_app(
    tape: Tape,
    upstream_base_url: str,
    *,
    matcher: RequestMatcher | None = None,
    transport: httpx2.AsyncBaseTransport | None = None,
    tape_path: str | None = None,
    allowed_hosts: Iterable[str] = (),
) -> FastAPI:
    """A FastAPI ASGI app implementing the record-mode proxy over `tape`.

    `transport` is the injectable upstream seam (see `RecordProxy`). The
    returned app's `state.proxy` is the underlying `RecordProxy` — callers
    should `await app.state.proxy.aclose()` when done (the CLI's `proxy record`
    command does this after `uvicorn.run` returns).
    """
    proxy = RecordProxy(
        tape, upstream_base_url, matcher=matcher, transport=transport, tape_path=tape_path
    )
    app = FastAPI(title="tracefork-proxy-record", docs_url=None, redoc_url=None)
    app.state.proxy = proxy
    _guard_host(app, allowed_hosts)

    @app.api_route("/{full_path:path}", methods=_METHODS)
    async def _forward(request: Request, full_path: str) -> Response:
        return await proxy.handle(request)

    return app


def build_replay_app(
    tape: Tape, *, matcher: RequestMatcher | None = None, allowed_hosts: Iterable[str] = ()
) -> FastAPI:
    """A FastAPI ASGI app implementing the replay-mode proxy over `tape`. The
    returned app's `state.proxy` is the underlying `ReplayProxy` (its
    `fully_consumed()` reports whether every recorded exchange was served)."""
    proxy = ReplayProxy(tape, matcher=matcher)
    app = FastAPI(title="tracefork-proxy-replay", docs_url=None, redoc_url=None)
    app.state.proxy = proxy
    _guard_host(app, allowed_hosts)
    app.add_exception_handler(DivergenceError, _divergence_handler)

    @app.api_route("/{full_path:path}", methods=_METHODS)
    async def _serve(request: Request, full_path: str) -> Response:
        return await proxy.handle(request)

    return app
