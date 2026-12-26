"""proxy.py tests — localhost base-URL record/replay proxy.

Everything here drives the FastAPI apps in-process via `httpx2.ASGITransport`
(both as the *client* side hitting the proxy, and — for record mode — as the
injected fake *upstream* the proxy forwards to via `synthetic.py`'s
`AsyncScriptedFakeLLM`/`AsyncStreamingFakeLLM`). No real network, no key.
"""

import asyncio
import json

import httpx2
import pytest
from fastapi import FastAPI
from typer.testing import CliRunner

from tracefork.cli import app as cli_app
from tracefork.constants import PROXY_BOUNDARY
from tracefork.matcher import CanonicalizingMatcher, redacting_matcher
from tracefork.proxy import build_record_app, build_replay_app
from tracefork.tape import Tape

from .fakes import AsyncScriptedFakeLLM, AsyncStreamingFakeLLM

runner = CliRunner()


def _client_for(app: FastAPI) -> httpx2.AsyncClient:
    transport = httpx2.ASGITransport(app=app)
    return httpx2.AsyncClient(transport=transport, base_url="http://127.0.0.1")


# ── record -> replay round trip ──────────────────────────────────────────────


async def test_record_then_replay_roundtrip_is_bit_exact():
    tape = Tape()
    upstream = AsyncScriptedFakeLLM([b'{"id":"resp-1"}', b'{"id":"resp-2"}'])
    record_app = build_record_app(tape, "https://upstream.example", transport=upstream)

    req1 = b'{"model":"m","messages":[{"role":"user","content":"hi"}]}'
    req2 = b'{"model":"m","messages":[{"role":"user","content":"again"}]}'

    async with _client_for(record_app) as client:
        r1 = await client.post("/v1/messages", content=req1)
        r2 = await client.post("/v1/messages", content=req2)
    await record_app.state.proxy.aclose()

    assert r1.status_code == 200
    assert r1.content == b'{"id":"resp-1"}'
    assert r2.content == b'{"id":"resp-2"}'
    assert tape.exchanges == [
        (req1, b'{"id":"resp-1"}'),
        (req2, b'{"id":"resp-2"}'),
    ]
    # a proxy-recorded tape is flagged as outside the full determinism boundary
    assert tape.boundary == PROXY_BOUNDARY

    replay_app = build_replay_app(tape)
    async with _client_for(replay_app) as client:
        rr1 = await client.post("/v1/messages", content=req1)
        rr2 = await client.post("/v1/messages", content=req2)

    assert rr1.status_code == 200
    assert rr1.content == r1.content
    assert rr2.content == r2.content
    assert replay_app.state.proxy.fully_consumed()


class _ByArrivalUpstream(httpx2.AsyncBaseTransport):
    def __init__(self, delays: list[float]) -> None:
        self._delays, self._n = delays, 0

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        n = self._n
        self._n += 1
        await asyncio.sleep(self._delays[n])
        return httpx2.Response(200, content=f"sample-{n}".encode())


async def test_identical_concurrent_requests_replay_to_the_same_callers():
    async def three(app: FastAPI) -> list[bytes]:
        async with _client_for(app) as client:

            async def one() -> bytes:
                return (await client.post("/v1/messages", content=b"{}")).content

            return await asyncio.gather(one(), one(), one())

    tape = Tape()
    upstream = _ByArrivalUpstream([0.06, 0.01, 0.03])
    recorded = await three(build_record_app(tape, "https://upstream.example", transport=upstream))

    assert await three(build_replay_app(tape)) == recorded


async def test_replay_serves_recorded_bytes_with_no_upstream():
    """Replay mode needs no upstream transport/base_url at all — the app is
    built from a tape alone and still serves the exact recorded response."""
    tape = Tape()
    tape.append_exchange(b'{"model":"m"}', b'{"id":"resp-only"}')
    replay_app = build_replay_app(tape)

    async with _client_for(replay_app) as client:
        resp = await client.post("/v1/messages", content=b'{"model":"m"}')

    assert resp.status_code == 200
    assert resp.content == b'{"id":"resp-only"}'
    assert replay_app.state.proxy.fully_consumed()


# ── divergence / hard-error contract ────────────────────────────────────────


async def test_replay_unrecorded_request_hard_errors():
    tape = Tape()
    tape.append_exchange(b'{"model":"m"}', b'{"id":"resp-1"}')
    replay_app = build_replay_app(tape)

    async with _client_for(replay_app) as client:
        ok = await client.post("/v1/messages", content=b'{"model":"m"}')
        assert ok.status_code == 200

        # a request whose body was never recorded
        unrecorded = await client.post("/v1/messages", content=b'{"model":"totally-different"}')
        assert unrecorded.status_code == 502
        assert "error" in unrecorded.json()

        # the recorded exchange is already consumed -- a second copy of the
        # SAME body is *also* unrecorded now
        exhausted = await client.post("/v1/messages", content=b'{"model":"m"}')
        assert exhausted.status_code == 502


async def test_record_replay_with_matcher_tolerates_volatile_diff_detects_real_diff():
    """`redacting_matcher()` drops a rotating `idempotency_key` body field and
    `authorization`/`x-api-key` headers. A curl/Node client that mints a fresh
    idempotency key and re-sends its bearer token on every call must still
    replay bit-exact under this matcher; a genuine model/content change must
    still hard-error."""
    m = redacting_matcher()
    tape = Tape()
    upstream = AsyncScriptedFakeLLM([b'{"id":"resp-1"}'])
    record_app = build_record_app(tape, "https://upstream.example", matcher=m, transport=upstream)

    record_body = json.dumps({"model": "m", "idempotency_key": "rec-key"}).encode()
    async with _client_for(record_app) as client:
        rec = await client.post(
            "/v1/messages", content=record_body, headers={"authorization": "Bearer rec-secret"}
        )
    await record_app.state.proxy.aclose()
    assert rec.status_code == 200
    assert len(tape.exchanges) == 1

    # volatile-only difference (idempotency key + bearer token both rotated)
    tolerant_replay_app = build_replay_app(tape, matcher=m)
    replay_body = json.dumps({"model": "m", "idempotency_key": "replay-key-different"}).encode()
    async with _client_for(tolerant_replay_app) as client:
        ok = await client.post(
            "/v1/messages", content=replay_body, headers={"authorization": "Bearer replay-secret"}
        )
    assert ok.status_code == 200
    assert ok.content == b'{"id":"resp-1"}'
    assert tolerant_replay_app.state.proxy.fully_consumed()

    # a genuine field change (the model itself) is still a hard divergence
    strict_replay_app = build_replay_app(tape, matcher=m)
    changed_body = json.dumps({"model": "different-model", "idempotency_key": "rec-key"}).encode()
    async with _client_for(strict_replay_app) as client:
        bad = await client.post("/v1/messages", content=changed_body)
    assert bad.status_code == 502
    assert "error" in bad.json()


# ── streaming (SSE) ──────────────────────────────────────────────────────────


async def test_streaming_exchange_records_and_replays():
    tape = Tape()
    chunks = [
        b'event: message_start\ndata: {"a":1}\n\n',
        b'event: content_block_delta\ndata: {"b":2}\n\n',
        b"event: message_stop\ndata: {}\n\n",
    ]
    upstream = AsyncStreamingFakeLLM([chunks])
    record_app = build_record_app(tape, "https://upstream.example", transport=upstream)

    req_body = b'{"model":"m","stream":true}'
    async with (
        _client_for(record_app) as client,
        client.stream("POST", "/v1/messages", content=req_body) as resp,
    ):
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")
        received = b""
        async for chunk in resp.aiter_bytes():
            received += chunk
    await record_app.state.proxy.aclose()

    full_body = b"".join(chunks)
    assert received == full_body
    assert tape.exchanges == [(req_body, full_body)]

    replay_app = build_replay_app(tape)
    async with _client_for(replay_app) as client:
        replayed = await client.post("/v1/messages", content=req_body)

    assert replayed.status_code == 200
    assert replayed.content == full_body
    assert replayed.headers["content-type"].startswith("text/event-stream")
    assert replay_app.state.proxy.fully_consumed()


# ── CLI wiring (argument validation only -- no uvicorn.run in tests) ────────


def test_cli_proxy_rejects_invalid_mode(tmp_path):
    result = runner.invoke(cli_app, ["proxy", "bogus", "--tape", str(tmp_path / "t.tape.sqlite")])
    assert result.exit_code == 1
    assert "record" in result.output and "replay" in result.output


def test_cli_proxy_record_requires_upstream(tmp_path):
    result = runner.invoke(cli_app, ["proxy", "record", "--tape", str(tmp_path / "t.tape.sqlite")])
    assert result.exit_code == 1
    assert "--upstream" in result.output


def test_cli_proxy_replay_requires_existing_tape(tmp_path):
    missing = tmp_path / "missing.tape.sqlite"
    result = runner.invoke(cli_app, ["proxy", "replay", "--tape", str(missing)])
    assert result.exit_code == 1
    assert "No tape found" in result.output


def test_cli_proxy_rejects_unknown_matcher(tmp_path):
    result = runner.invoke(
        cli_app,
        [
            "proxy",
            "record",
            "--tape",
            str(tmp_path / "t.tape.sqlite"),
            "--upstream",
            "https://x.example",
            "--matcher",
            "does-not-exist",
        ],
    )
    assert result.exit_code != 0


# ── method and path are part of the match ───────────────────────────────────

_GEMINI = "/v1beta/models/{}:generateContent"


class _EchoUpstream(httpx2.AsyncBaseTransport):
    """Answers with the method and path it was asked for."""

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, content=f"{request.method} {request.url.path}".encode())


async def _record(tape: Tape, requests, upstream: str = "https://upstream.example", **kwargs):
    app = build_record_app(tape, upstream, transport=_EchoUpstream(), **kwargs)
    async with _client_for(app) as client:
        responses = [await client.request(m, p, content=b) for m, p, b in requests]
    await app.state.proxy.aclose()
    return responses


async def _replay(tape: Tape, requests, **kwargs):
    app = build_replay_app(tape, **kwargs)
    async with _client_for(app) as client:
        return [await client.request(m, p, content=b) for m, p, b in requests]


async def test_replay_rejects_another_method_or_path_with_the_same_body():
    tape = Tape()
    flash = ("POST", _GEMINI.format("flash"), b'{"contents":1}')
    await _record(tape, [flash])
    assert tape.request_methods == ["POST"]

    other_model = ("POST", _GEMINI.format("pro"), flash[2])
    other_method = ("PUT", flash[1], flash[2])
    elsewhere = ("DELETE", "/v1/files/zzz", flash[2])
    *wrong, right = await _replay(tape, [other_model, other_method, elsewhere, flash])

    assert [r.status_code for r in wrong] == [502, 502, 502]
    assert "another method or path" in wrong[0].json()["error"]
    assert right.status_code == 200  # still available after the rejections


async def test_empty_body_requests_are_told_apart_by_path():
    tape = Tape()
    alpha, beta = ("GET", "/v1/models/alpha", b""), ("GET", "/v1/models/beta", b"")
    await _record(tape, [alpha, beta])

    replayed = await _replay(tape, [beta, alpha])

    assert [r.content for r in replayed] == [b"GET /v1/models/beta", b"GET /v1/models/alpha"]


@pytest.mark.parametrize(
    "upstream", ["https://gw.example/anthropic", "https://another-host.example"]
)
async def test_upstream_host_and_base_path_do_not_affect_replay(upstream):
    tape = Tape()
    call = ("POST", "/v1/messages", b"{}")
    await _record(tape, [call], upstream=upstream)

    (replayed,) = await _replay(tape, [call])

    assert replayed.status_code == 200
    assert tape.request_urls == ["http://tracefork-proxy/v1/messages"]


@pytest.mark.parametrize(
    "live,status",
    [
        ("/v1/messages", 200),
        ("/messages", 200),  # client base URL already held the /v1 prefix
        ("/anthropic/v1/messages", 200),
        ("/", 502),
        ("/v1/complete", 502),
        ("/xmessages", 502),
    ],
)
async def test_an_in_process_tape_replays_with_or_without_a_base_prefix(live, status):
    tape = Tape()
    tape.append_exchange(
        b"{}",
        b'{"id":"r"}',
        request_url="https://api.anthropic.com/v1/messages",
        request_method="POST",
    )

    (replayed,) = await _replay(tape, [("POST", live, b"{}")])

    assert replayed.status_code == status


async def test_a_tape_without_method_or_url_still_replays_on_the_body():
    tape = Tape()
    tape.append_exchange(b"{}", b'{"id":"old"}')

    (replayed,) = await _replay(tape, [("DELETE", "/anything", b"{}")])

    assert replayed.status_code == 200


async def test_match_url_false_ignores_the_path_but_not_the_method():
    matcher = CanonicalizingMatcher(match_url=False, name="no-url")
    tape = Tape()
    await _record(tape, [("POST", "/v1/messages", b"{}")], matcher=matcher)

    other_method, other_path = await _replay(
        tape, [("PUT", "/v1/messages", b"{}"), ("POST", "/elsewhere", b"{}")], matcher=matcher
    )

    assert other_path.status_code == 200
    assert other_method.status_code == 502


async def test_a_percent_encoded_path_matches():
    tape = Tape()
    call = ("POST", "/model/anthropic.claude-v2%3A1/invoke", b"{}")
    await _record(tape, [call])

    (replayed,) = await _replay(tape, [call])

    assert replayed.status_code == 200


def _replay_cli(tmp_path, monkeypatch, tape: Tape):
    monkeypatch.setattr("uvicorn.run", lambda *a, **k: None)
    path = str(tmp_path / "t.tape.sqlite")
    tape.save(path)
    result = runner.invoke(cli_app, ["proxy", "replay", "--tape", path])
    assert result.exit_code == 0, result.output
    return result.output


def test_cli_replay_says_what_an_old_tape_cannot_check(tmp_path, monkeypatch):
    tape = Tape()
    tape.append_exchange(b"{}", b"{}")

    assert "1 of 1 exchange(s) record no request method or URL" in _replay_cli(
        tmp_path, monkeypatch, tape
    )


def test_cli_replay_prints_no_note_when_method_and_url_are_recorded(tmp_path, monkeypatch):
    tape = Tape()
    tape.append_exchange(b"{}", b"{}", request_method="POST", request_url="http://h/v1")

    assert "record no request method" not in _replay_cli(tmp_path, monkeypatch, tape)


async def test_replay_serves_the_recorded_status_and_content_type():
    def upstream(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/limited":
            return httpx2.Response(429, json={"error": "slow down"})
        return httpx2.Response(200, content=b"plain", headers={"content-type": "text/plain"})

    tape = Tape()
    requests = [("POST", "/limited"), ("POST", "/text")]
    for app, client_app in (
        (build_record_app(tape, "https://u.example", transport=httpx2.MockTransport(upstream)), 0),
        (None, 1),
    ):
        async with _client_for(app or build_replay_app(tape)) as client:
            limited, text = [await client.request(m, p, content=b"{}") for m, p in requests]
        assert limited.status_code == 429, client_app
        assert text.headers["content-type"].startswith("text/plain")


async def test_an_old_proxy_tape_still_replays_a_stream_as_a_stream():
    tape = Tape()
    tape.append_exchange(b"{}", b"event: x\ndata: {}\n\n")
    async with _client_for(build_replay_app(tape)) as client:
        response = await client.post("/v1/messages", content=b"{}")
    assert response.headers["content-type"].startswith("text/event-stream")


async def test_an_encoded_slash_reaches_the_upstream_still_encoded():
    seen = []

    def upstream(request: httpx2.Request) -> httpx2.Response:
        seen.append(request.url.raw_path)
        return httpx2.Response(200, content=b"{}")

    record = build_record_app(Tape(), "https://u.example", transport=httpx2.MockTransport(upstream))
    async with _client_for(record) as client:
        await client.post("/model/arn%3Aaws%2Fx/invoke?a=b%2Fc", content=b"{}")
    assert seen == [b"/model/arn%3Aaws%2Fx/invoke?a=b%2Fc"]
