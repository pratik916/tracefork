"""Host allowlist (live server and proxies) and Origin check (live server):
binding 127.0.0.1 alone does not stop a rebound or cross-site browser page."""

from __future__ import annotations

import base64

import httpx2
import pytest
from fastapi.testclient import TestClient

from tracefork.proxy import build_record_app, build_replay_app
from tracefork.server import app, init_fork_allowlist, init_store
from tracefork.store import TapeStore
from tracefork.tape import Tape

BAD_HOSTS = [
    "evil.example",
    "",
    "127.0.0.1.evil.com",
    "localhost.evil.com",
    "testserver",
    "127.0.0.1:80@evil.com",
    "[::2]:7777",
]
GOOD_HOSTS = [
    "localhost",
    "LocalHost:7777",
    "127.0.0.1",
    "127.0.0.1:7777",
    "[::1]",
    "[::1]:7777",
]


@pytest.fixture
def client(tmp_path):
    db = str(tmp_path / "store.db")
    store = TapeStore(db)
    tape = Tape()
    tape.append_exchange(b'{"model":"claude-haiku-4-5"}', b"{}")
    store.save_tape(tape, run_id="run-a")
    store.close()
    init_store(db)
    init_fork_allowlist({"agent": "tracefork.fixtures:single_turn_agent"})
    yield TestClient(app)
    init_fork_allowlist({})


def _fork(client: TestClient, path: str, origin: str | None):
    body = {
        "agent_name": "agent",
        "step": 0,
        "mutated_response_b64": base64.b64encode(b"{}").decode(),
        "confirm": False,
    }
    headers = {} if origin is None else {"origin": origin}
    return client.post(f"/api/run/run-a/{path}", json=body, headers=headers)


@pytest.mark.parametrize("host", BAD_HOSTS)
def test_server_refuses_a_foreign_host(client, host):
    headers = {"host": host}

    assert client.get("/", headers=headers).status_code == 403
    assert client.get("/api/runs", headers=headers).status_code == 403
    assert client.post("/api/run/run-a/fork", json={}, headers=headers).status_code == 403


@pytest.mark.parametrize("host", GOOD_HOSTS)
def test_server_accepts_loopback_hosts(client, host):
    assert client.get("/api/runs", headers={"host": host}).status_code == 200


@pytest.mark.parametrize(
    "origin",
    [
        "https://evil.example",
        "null",
        "http://127.0.0.1:9999",
        "http://localhost",
        "file://",
        "http://[",
    ],
)
def test_server_refuses_a_cross_origin_post(client, origin):
    for path in ("fork", "fork/estimate"):
        response = _fork(client, path, origin)
        assert response.status_code == 403
        assert "origin" in response.json()["error"].lower()


@pytest.mark.parametrize("origin", [None, "http://127.0.0.1"])
def test_server_accepts_a_same_origin_or_originless_post(client, origin):
    assert _fork(client, "fork/estimate", origin).status_code == 200


async def _post(app, host: str, origin: str | None = None) -> httpx2.Response:
    headers = {"host": host}
    if origin:
        headers["origin"] = origin
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
        return await client.post("/v1/messages", content=b"{}", headers=headers)


class _CountingUpstream(httpx2.AsyncBaseTransport):
    calls = 0

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        self.calls += 1
        return httpx2.Response(200, content=b"{}")


async def test_record_proxy_refuses_a_foreign_host_without_forwarding_or_recording():
    tape, upstream = Tape(), _CountingUpstream()
    record = build_record_app(tape, "https://upstream.example", transport=upstream)

    response = await _post(record, "evil.example")

    assert response.status_code == 403
    assert "--allow-host" in response.json()["error"]
    assert upstream.calls == 0
    assert tape.exchanges == []


async def test_replay_proxy_refuses_a_foreign_host():
    tape = Tape()
    tape.append_exchange(b"{}", b"secret")
    replay = build_replay_app(tape)

    assert (await _post(replay, "evil.example")).status_code == 403
    assert replay.state.proxy.matched == 0


_CROSS_SITE = [
    {"origin": "https://evil.example"},
    {"origin": "null"},
    {"origin": "http://["},
    {"origin": "http://127.0.0.1:1234"},
    {"sec-fetch-site": "cross-site"},
    {"sec-fetch-site": "same-site"},
    {"sec-fetch-site": "cross-site", "origin": "app://desktop"},
]


@pytest.mark.parametrize("headers", _CROSS_SITE, ids=str)
@pytest.mark.parametrize("method", ["GET", "POST"])
async def test_proxies_refuse_a_request_from_another_site(headers, method):
    tape, upstream = Tape(), _CountingUpstream()
    recorded = Tape()
    recorded.append_exchange(b"", b"secret")
    record = build_record_app(tape, "https://upstream.example", transport=upstream)
    replay = build_replay_app(recorded)
    for proxy_app in (record, replay):
        transport = httpx2.ASGITransport(app=proxy_app)
        async with httpx2.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
            assert (await client.request(method, "/v1/x", headers=headers)).status_code == 403
    assert (upstream.calls, tape.exchanges, replay.state.proxy.matched) == (0, [], 0)


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"origin": "app://desktop"},
        {"origin": "http://127.0.0.1"},
        {"sec-fetch-site": "same-origin"},
        {"sec-fetch-site": "none"},
    ],
    ids=str,
)
async def test_proxies_accept_tools_and_desktop_clients(headers):
    record = build_record_app(Tape(), "https://upstream.example", transport=_CountingUpstream())
    transport = httpx2.ASGITransport(app=record)
    async with httpx2.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
        assert (await client.post("/v1/x", content=b"{}", headers=headers)).status_code == 200


async def test_an_allowed_host_may_be_given_with_a_port():
    record = build_record_app(
        Tape(),
        "https://upstream.example",
        transport=_CountingUpstream(),
        allowed_hosts=["dev.internal:8080", "[fd00::1]:8080"],
    )
    assert (await _post(record, "dev.internal:8080")).status_code == 200
    assert (await _post(record, "[fd00::1]:9")).status_code == 200


async def test_proxy_accepts_an_allowed_host_and_a_desktop_origin():
    tape = Tape()
    record = build_record_app(
        tape,
        "https://upstream.example",
        transport=_CountingUpstream(),
        allowed_hosts=["host.docker.internal", "fd00::1"],
    )

    for host in ("host.docker.internal:8899", "[fd00::1]:8899", "localhost"):
        assert (await _post(record, host, origin="app://desktop")).status_code == 200
    assert len(tape.exchanges) == 3


def test_cli_passes_allow_host_to_the_proxy(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from tracefork.cli import app as cli_app

    served = []
    monkeypatch.setattr("uvicorn.run", lambda a, **k: served.append(a))
    path = str(tmp_path / "t.tape.sqlite")
    tape = Tape()
    tape.append_exchange(b"{}", b"{}")
    tape.save(path)

    result = CliRunner().invoke(
        cli_app, ["proxy", "replay", "--tape", path, "--allow-host", "host.docker.internal"]
    )

    assert result.exit_code == 0, result.output
    response = TestClient(served[0]).post(
        "/v1/messages", content=b"{}", headers={"host": "host.docker.internal"}
    )
    assert response.status_code == 200
