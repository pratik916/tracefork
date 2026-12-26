"""The live tail of a fork uses the caller's own credentials (tracefork-68m.14).

Every test points `ANTHROPIC_BASE_URL` at a loopback server that records what
it was sent: `httpx2.HTTPTransport()` ignores proxy variables, so this is what
keeps a live tail on this machine.
"""

from __future__ import annotations

import base64
import contextlib
import logging
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import anthropic
import httpx2
import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from tracefork.blame import BlameEngine, StringMatchOracle
from tracefork.cli import app
from tracefork.fork import (
    BranchSpec,
    CoalitionSpec,
    ForkEngine,
    MissingCredentialError,
    StepIntervention,
)
from tracefork.server import app as fastapi_app
from tracefork.server import init_fork_allowlist, init_store
from tracefork.store import TapeStore
from tracefork.tape import Tape
from tracefork.transport import TraceforkTransport
from tracefork.wire import make_text_response

runner = CliRunner()

KEY = "sk-ant-test-user-key-0001"
TOKEN = "sk-ant-test-user-token-0002"
AGENT = "tests.test_fork_credentials:three_turn_agent"
WRAPPING = "tests.test_fork_credentials:wrapping_agent"
SWALLOWING = "tests.test_fork_credentials:swallowing_agent"


def _turns(client: anthropic.Anthropic, n: int = 3) -> None:
    messages: list = []
    for i in range(n):
        messages.append({"role": "user", "content": f"q{i}"})
        reply = client.messages.create(model="claude-sonnet-4-6", max_tokens=100, messages=messages)
        text = reply.content[0].text
        if "STOP" in text:
            return
        messages.append({"role": "assistant", "content": text})


def three_turn_agent(client: anthropic.Anthropic) -> None:
    _turns(client)


def wrapping_agent(client: anthropic.Anthropic) -> None:
    try:
        _turns(client)
    except anthropic.APIError as exc:
        raise RuntimeError("agent gave up") from exc


def swallowing_agent(client: anthropic.Anthropic) -> None:
    with contextlib.suppress(Exception):
        _turns(client)


class _Model(HTTPServer):
    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _Handler)
        self.seen: list[dict[str, str]] = []
        self.status = 200


class _Handler(BaseHTTPRequestHandler):
    server: _Model

    def do_POST(self) -> None:
        self.rfile.read(int(self.headers["content-length"]))
        headers = {k.lower(): v for k, v in self.headers.items()}
        self.server.seen.append(headers)
        if self.server.status == 200:
            body = make_text_response("REMOTE SUCCESS")
        else:
            # A hostile/careless upstream that echoes the credential back.
            echoed = headers.get("authorization", "") + headers.get("x-api-key", "")
            body = (
                '{"type":"error","error":{"type":"authentication_error",'
                f'"message":"bad credential {echoed}"}}}}'
            ).encode()
        self.send_response(self.server.status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args: object) -> None:
        pass


@pytest.fixture(autouse=True)
def model(monkeypatch, tmp_path):
    server = _Model()
    thread = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
    thread.start()
    monkeypatch.delenv("ANTHROPIC_CUSTOM_HEADERS", raising=False)
    monkeypatch.setenv("ANTHROPIC_BASE_URL", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.chdir(tmp_path)  # blame/tournament write reports into the cwd
    init_fork_allowlist({})
    yield server
    init_fork_allowlist({})
    server.shutdown()
    server.server_close()
    thread.join()


def _creds(headers: dict[str, str]) -> str:
    return " ".join(headers.get(h, "") for h in ("authorization", "x-api-key")).strip()


def _record() -> Tape:
    replies = iter([make_text_response(f"SUCCESS {i}") for i in range(3)])
    fake = httpx2.MockTransport(
        lambda _r: httpx2.Response(
            200, headers={"content-type": "application/json"}, content=next(replies)
        )
    )
    tape = Tape(agent_name="three_turn_agent")
    client = anthropic.Anthropic(
        api_key="sk-ant-fake",
        http_client=httpx2.Client(transport=TraceforkTransport("record", tape, fake)),
        max_retries=0,
    )
    three_turn_agent(client)
    return tape


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "store.db"
    store = TapeStore(str(path))
    store.save_tape(_record(), run_id="run1")
    store.close()
    return path


def _branches(db) -> list:
    store = TapeStore(str(db))
    try:
        return store.list_branches("run1")
    finally:
        store.close()


def _response_file(tmp_path, text: str = "FAIL changed"):
    path = tmp_path / "mutated.bytes"
    path.write_bytes(make_text_response(text))
    return str(path)


def _fork_args(tmp_path, db, *extra, step: int = 0, agent: str = AGENT) -> list[str]:
    return [
        "fork",
        "run1",
        "--step",
        str(step),
        "-r",
        _response_file(tmp_path),
        "-a",
        agent,
        "--store",
        str(db),
        *extra,
    ]


def _coalition_args(tmp_path, db, *steps: int, extra=()) -> list[str]:
    path = _response_file(tmp_path)
    interventions = [a for s in steps for a in ("--intervene", f"{s}:{path}")]
    return ["coalition-fork", "run1", *interventions, "-a", AGENT, "--store", str(db), *extra]


def _session_fork_args(tmp_path, db, *extra, step: int = 0) -> list[str]:
    store = TapeStore(str(db))
    store.create_session(root_run_id="run1", session_id="s1")
    store.close()
    return ["session", "fork", "s1", *_fork_args(tmp_path, db, *extra, step=step)[1:]]


def _blame_args(db, command: str = "blame") -> list[str]:
    args = [command, "run1", "-a", AGENT, "--store", str(db), "--k", "1"]
    if command == "tournament":
        args += ["--candidate", "a:FAIL", "--step", "0"]
    return args


def _server_fork(db, agent: str = AGENT, step: int = 0):
    init_store(str(db))
    init_fork_allowlist({"a": agent})
    return TestClient(fastapi_app).post(
        "/api/run/run1/fork",
        json={
            "agent_name": "a",
            "step": step,
            "mutated_response_b64": base64.b64encode(make_text_response("FAIL")).decode(),
            "confirm": True,
        },
    )


# ── the user's credential reaches the live tail ─────────────────────────────


@pytest.mark.parametrize("command", ["fork", "coalition", "session", "blame", "tournament"])
def test_cli_live_tail_sends_the_environment_key(tmp_path, db, model, monkeypatch, command):
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
    args = {
        "fork": lambda: _fork_args(tmp_path, db),
        "coalition": lambda: _coalition_args(tmp_path, db, 0),
        "session": lambda: _session_fork_args(tmp_path, db),
        "blame": lambda: _blame_args(db),
        "tournament": lambda: _blame_args(db, "tournament"),
    }[command]()

    result = runner.invoke(app, args)

    assert result.exit_code == 0, result.output
    assert model.seen
    assert {_creds(h) for h in model.seen} == {f"Bearer {KEY}"}


@pytest.mark.parametrize("command", ["fork", "blame", "tournament", "server"])
def test_live_tail_with_only_an_auth_token_sends_the_token(
    tmp_path, db, model, monkeypatch, command
):
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", TOKEN)
    if command == "server":
        assert _server_fork(db).status_code == 200
    else:
        args = _fork_args(tmp_path, db) if command == "fork" else _blame_args(db, command)
        result = runner.invoke(app, args)
        assert result.exit_code == 0, result.output
    assert model.seen
    assert {_creds(h) for h in model.seen} == {f"Bearer {TOKEN}"}


def test_server_fork_sends_the_environment_key(db, model, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
    resp = _server_fork(db)
    assert resp.status_code == 200, resp.text
    assert [_creds(h) for h in model.seen] == [f"Bearer {KEY}"] * 2


def _scripted(text: str) -> httpx2.MockTransport:
    return httpx2.MockTransport(
        lambda _r: httpx2.Response(
            200, headers={"content-type": "application/json"}, content=make_text_response(text)
        )
    )


def _engine_fork(**kwargs):
    return ForkEngine.fork(
        _record(),
        BranchSpec(divergence_step=0, mutated_response=make_text_response("x")),
        three_turn_agent,
        **kwargs,
    )


def test_an_explicit_api_key_wins(model, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
    _engine_fork(api_key="sk-ant-explicit")
    assert {_creds(h) for h in model.seen} == {"Bearer sk-ant-explicit"}


def test_a_custom_authorization_header_works_with_no_key(model, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_CUSTOM_HEADERS", "Authorization: Bearer gateway-token")
    assert _engine_fork().tail_recorded == 2
    assert {_creds(h) for h in model.seen} == {"Bearer gateway-token"}


def test_a_custom_api_key_header_works_with_no_key(model, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_CUSTOM_HEADERS", "x-api-key: gateway-key")
    assert _engine_fork().tail_recorded == 2
    assert {h.get("x-api-key") for h in model.seen} == {"gateway-key"}
    assert all("authorization" not in h for h in model.seen)


def test_a_supplied_transport_never_sees_the_environment_key(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", TOKEN)
    seen: list[str] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(str(dict(request.headers)))
        return httpx2.Response(
            200,
            headers={"content-type": "application/json"},
            content=make_text_response("ok"),
        )

    _engine_fork(post_fork_transport=httpx2.MockTransport(handler))

    assert seen
    assert not [s for s in seen if KEY in s or TOKEN in s]


def test_shapley_rank_sends_the_exact_key_in_both_phases(model):
    BlameEngine.shapley_rank(
        _record(),
        three_turn_agent,
        StringMatchOracle(success_re="SUCCESS", failure_re="FAIL"),
        perturb_factory=lambda _s: (make_text_response("FAIL"), None),
        k=1,
        m_samples=1,
        api_key=KEY,
    )
    assert model.seen
    assert {_creds(h) for h in model.seen} == {f"Bearer {KEY}"}


# ── no credential: refused before anything leaves the machine ───────────────


@pytest.mark.parametrize("agent", [AGENT, SWALLOWING])
def test_no_credential_non_final_fork_is_refused(tmp_path, db, model, agent):
    agent_fn = swallowing_agent if agent == SWALLOWING else three_turn_agent
    spec = BranchSpec(divergence_step=0, mutated_response=make_text_response("x"))
    with pytest.raises(MissingCredentialError, match="ANTHROPIC_API_KEY"):
        ForkEngine.fork(_record(), spec, agent_fn)
    with pytest.raises(MissingCredentialError):
        ForkEngine.fork_coalition(
            _record(),
            CoalitionSpec((StepIntervention(0, make_text_response("x")),)),
            agent_fn,
        )

    result = runner.invoke(app, _fork_args(tmp_path, db, agent=agent))

    assert result.exit_code == 1, result.output
    assert "ANTHROPIC_API_KEY" in result.output
    assert "Traceback" not in result.output
    assert model.seen == []
    assert _branches(db) == []


@pytest.mark.parametrize("command", ["coalition", "session", "blame", "tournament"])
def test_no_credential_cli_commands_exit_1_without_a_call(tmp_path, db, model, command):
    args = {
        "coalition": lambda: _coalition_args(tmp_path, db, 0),
        "session": lambda: _session_fork_args(tmp_path, db),
        "blame": lambda: _blame_args(db),
        "tournament": lambda: _blame_args(db, "tournament"),
    }[command]()

    result = runner.invoke(app, args)

    assert result.exit_code == 1, result.output
    assert "ANTHROPIC_API_KEY" in result.output
    assert model.seen == []
    assert _branches(db) == []


def test_no_credential_server_fork_is_503(db, model):
    resp = _server_fork(db)
    assert resp.status_code == 503, resp.text
    assert "ANTHROPIC_API_KEY" in resp.json()["detail"]
    assert model.seen == []
    assert _branches(db) == []


def test_no_credential_final_step_fork_succeeds(tmp_path, db, model):
    result = runner.invoke(app, _fork_args(tmp_path, db, step=2))
    assert result.exit_code == 0, result.output
    assert model.seen == []
    assert len(_branches(db)) == 1


def test_no_credential_fork_whose_agent_stops_early_succeeds(model):
    spec = BranchSpec(divergence_step=0, mutated_response=make_text_response("STOP"))
    branch = ForkEngine.fork(_record(), spec, three_turn_agent)
    assert branch.tail_recorded == 0
    assert model.seen == []


def test_no_credential_rebase_that_needs_a_live_call_is_refused(model):
    old = _engine_fork(post_fork_transport=_scripted("REUSABLE"))
    old.delta_tape.exchanges[1:] = []  # nothing left to reuse for the tail
    with pytest.raises(MissingCredentialError):
        ForkEngine.rebase(old, _record(), three_turn_agent)
    assert model.seen == []


# ── the key never leaks through an upstream error ───────────────────────────


@pytest.mark.parametrize("command", ["fork", "coalition"])
def test_cli_401_does_not_leak_the_key(tmp_path, db, model, monkeypatch, caplog, command):
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
    model.status = 401
    caplog.set_level(logging.DEBUG, logger="tracefork")
    args = _fork_args(tmp_path, db) if command == "fork" else _coalition_args(tmp_path, db, 0)

    result = runner.invoke(app, args)

    assert result.exit_code == 1, result.output
    assert "live tail failed: AuthenticationError (HTTP 401)" in result.output
    assert KEY not in result.output
    assert KEY not in caplog.text
    assert KEY.encode() not in db.read_bytes()
    assert _branches(db) == []


def test_server_401_is_502_and_does_not_leak_the_key(db, model, monkeypatch, caplog):
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
    model.status = 401
    resp = _server_fork(db)
    assert resp.status_code == 502, resp.text
    assert resp.json()["detail"] == "live tail failed: AuthenticationError (HTTP 401)"
    assert KEY not in caplog.text
    assert _branches(db) == []


def test_an_agent_that_wraps_the_api_error_does_not_leak_the_key(
    tmp_path, db, model, monkeypatch, caplog
):
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
    model.status = 401
    result = runner.invoke(app, _fork_args(tmp_path, db, agent=WRAPPING))
    assert result.exit_code == 1
    assert "live tail failed: AuthenticationError (HTTP 401)" in result.output
    assert isinstance(result.exception, SystemExit)

    resp = _server_fork(db, agent=WRAPPING)
    assert resp.status_code == 502, resp.text
    assert KEY not in resp.text + result.output + caplog.text


# ── the spend cap ───────────────────────────────────────────────────────────


@pytest.mark.parametrize("command", ["fork", "coalition", "session"])
def test_budget_blocks_a_non_final_fork_before_any_call(tmp_path, db, model, monkeypatch, command):
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
    extra = ("--budget", "0")
    args = {
        "fork": lambda: _fork_args(tmp_path, db, *extra),
        "coalition": lambda: _coalition_args(tmp_path, db, 0, extra=extra),
        "session": lambda: _session_fork_args(tmp_path, db, *extra),
    }[command]()

    result = runner.invoke(app, args)

    assert result.exit_code == 1, result.output
    assert "Fork estimate: 2 live call(s)" in result.output
    assert model.seen == []
    assert _branches(db) == []


@pytest.mark.parametrize("command", ["fork", "coalition", "session"])
def test_budget_zero_allows_a_fork_with_no_live_call(tmp_path, db, model, command):
    extra = ("--budget", "0")
    args = {
        "fork": lambda: _fork_args(tmp_path, db, *extra, step=2),
        "coalition": lambda: _coalition_args(tmp_path, db, 1, 2, extra=extra),
        "session": lambda: _session_fork_args(tmp_path, db, *extra, step=2),
    }[command]()

    result = runner.invoke(app, args)

    assert result.exit_code == 0, result.output
    assert model.seen == []


@pytest.mark.parametrize(("steps", "calls"), [((0, 2), 1), ((0, 1), 1), ((0,), 2), ((1,), 1)])
def test_coalition_estimate_counts_only_live_calls(tmp_path, db, model, monkeypatch, steps, calls):
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
    args = _coalition_args(tmp_path, db, *steps)

    result = runner.invoke(app, args)

    assert result.exit_code == 0, result.output
    assert f"Fork estimate: {calls} live call(s)" in result.output
    assert len(model.seen) == calls


@pytest.mark.parametrize("command", ["fork", "coalition"])
def test_out_of_range_step_is_a_usage_error(tmp_path, db, command):
    args = (
        _fork_args(tmp_path, db, step=99)
        if command == "fork"
        else _coalition_args(tmp_path, db, 99)
    )
    result = runner.invoke(app, args)
    assert result.exit_code == 2, result.output
    assert "out of range" in result.output
