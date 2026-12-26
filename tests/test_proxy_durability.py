"""`proxy record` keeps its recording through a signal or a kill.

The signal tests run the real CLI in a subprocess against a loopback upstream;
no key, no network."""

from __future__ import annotations

import contextlib
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx2
import pytest

from tracefork.tape import Tape, TapeChangedError

_needs_signals = pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")


class _Upstream(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        body = b"echo:" + self.rfile.read(int(self.headers["content-length"]))
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args: object) -> None:
        pass


@pytest.fixture
def upstream():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Upstream)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def start_proxy(upstream):
    children: list[subprocess.Popen] = []

    def start(tape_path) -> tuple[subprocess.Popen, str]:
        port = _free_port()
        env = {k: v for k, v in os.environ.items() if not k.endswith("_API_KEY")}
        env.update(
            NO_PROXY="127.0.0.1",
            HTTP_PROXY="http://127.0.0.1:9",
            HTTPS_PROXY="http://127.0.0.1:9",
        )
        env.pop("ANTHROPIC_AUTH_TOKEN", None)
        args = ["proxy", "record", "--tape", str(tape_path), "--upstream", upstream]
        child = subprocess.Popen(
            [sys.executable, "-c", "from tracefork.cli import app; app()", *args, "-p", str(port)],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        children.append(child)
        deadline = time.monotonic() + 30
        while True:
            assert child.poll() is None, child.stdout.read().decode()
            try:
                socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
                return child, f"http://127.0.0.1:{port}"
            except OSError:
                assert time.monotonic() < deadline, "proxy did not start"
                time.sleep(0.05)

    yield start
    for child in children:
        if child.poll() is None:
            child.kill()
        child.wait()


def _post(url: str, body: bytes) -> None:
    with httpx2.Client(trust_env=False) as client:
        assert client.post(f"{url}/v1/messages", content=body).content == b"echo:" + body


def _bodies(path) -> list[bytes]:
    return [req for req, _resp in Tape.load(str(path)).exchanges]


@_needs_signals
@pytest.mark.parametrize("sig,returncode", [(signal.SIGTERM, -signal.SIGTERM), (signal.SIGINT, 0)])
def test_a_signal_saves_the_recording(start_proxy, tmp_path, sig, returncode):
    path = tmp_path / "t.tape.sqlite"
    child, url = start_proxy(path)
    _post(url, b"one")
    child.send_signal(sig)
    output = child.communicate(timeout=30)[0].decode()

    assert child.returncode == returncode, output
    assert "Tape saved" in output
    assert _bodies(path) == [b"one"]


@_needs_signals
def test_a_completed_exchange_survives_sigkill(start_proxy, tmp_path):
    path = tmp_path / "t.tape.sqlite"
    child, url = start_proxy(path)
    _post(url, b"one")
    child.kill()
    child.wait(timeout=30)

    assert _bodies(path) == [b"one"]


@_needs_signals
def test_resuming_a_tape_keeps_the_old_exchanges(start_proxy, tmp_path):
    path = tmp_path / "t.tape.sqlite"
    old = Tape()
    old.append_exchange(b"old", b"kept")
    old.save(str(path))
    child, url = start_proxy(path)
    _post(url, b"new")
    child.terminate()
    child.communicate(timeout=30)

    assert _bodies(path) == [b"old", b"new"]


def test_cli_fails_at_startup_on_an_unwritable_tape_path(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from tracefork.cli import app

    served = []
    monkeypatch.setattr("uvicorn.run", lambda *a, **k: served.append(1))
    path = tmp_path / "missing-dir" / "t.tape.sqlite"
    result = CliRunner().invoke(
        app, ["proxy", "record", "--tape", str(path), "--upstream", "http://127.0.0.1:9"]
    )

    assert result.exit_code == 1
    assert served == []


def test_a_tape_changed_by_someone_else_is_left_alone(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from tracefork.cli import app

    path = tmp_path / "t.tape.sqlite"
    other = Tape()
    other.append_exchange(b"theirs", b"resp")

    def serve(record_app, **kwargs):
        record_app.state.proxy.tape.append_exchange(b"mine", b"resp")
        other.save(str(path))

    monkeypatch.setattr("uvicorn.run", serve)
    result = CliRunner().invoke(
        app, ["proxy", "record", "--tape", str(path), "--upstream", "http://127.0.0.1:9"]
    )

    assert result.exit_code == 1, result.output
    assert _bodies(path) == [b"theirs"]
    (sibling,) = tmp_path.glob("t.tape.sqlite.*.tape.sqlite")
    assert _bodies(sibling) == [b"mine"]
    assert sibling.name in result.output.replace("\n", "")


def test_incremental_appends_load_the_same_as_one_full_save(tmp_path):
    whole, stepwise = str(tmp_path / "a.sqlite"), str(tmp_path / "b.sqlite")
    tape = Tape(agent_name="a", draws=[("clock", "t")])
    saved = 0
    for i in range(3):
        tape.append_exchange(
            b"same-request",
            f"resp-{i}".encode(),
            request_url=f"http://h/{i}",
            request_method="POST",
            response_status=200 + i,
            response_headers={"x-amzn-errortype": str(i)},
            arrival=i,
        )
        tape.provenance["matcher_name"] = "identity"
        tape.append_to_file(stepwise, saved)
        saved = len(tape.exchanges)
    tape.save(whole)

    a, b = Tape.load(whole), Tape.load(stepwise)
    assert a == b == tape
    assert b.digest() == tape.digest()


@pytest.mark.parametrize("damage", ["replaced", "deleted"])
def test_append_to_file_refuses_a_file_it_did_not_write(tmp_path, damage):
    path = str(tmp_path / "t.sqlite")
    tape = Tape()
    tape.append_exchange(b"a", b"1")
    tape.append_to_file(path, 0)
    if damage == "replaced":
        other = Tape()
        other.append_exchange(b"b", b"2")
        other.save(path)
    else:
        os.remove(path)
    tape.append_exchange(b"c", b"3")

    with pytest.raises(TapeChangedError):
        tape.append_to_file(path, 1)
    assert os.path.exists(path) == (damage == "replaced")


@_needs_signals
def test_a_failed_save_on_sigterm_exits_1_not_by_the_signal(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from tracefork.cli import app

    path = tmp_path / "t.tape.sqlite"
    raised = []
    real_raise = signal.raise_signal

    def serve(record_app, **kwargs):
        record_app.state.proxy.tape.append_exchange(b"mine", b"resp")
        other = Tape()
        other.append_exchange(b"theirs", b"resp")
        other.save(str(path))
        with contextlib.suppress(KeyboardInterrupt):  # as `uvicorn.run` does
            # Otherwise the signal would kill the whole test run.
            assert signal.getsignal(signal.SIGTERM) is not signal.SIG_DFL
            real_raise(signal.SIGTERM)

    monkeypatch.setattr("uvicorn.run", serve)
    monkeypatch.setattr("signal.raise_signal", raised.append)
    result = CliRunner().invoke(
        app, ["proxy", "record", "--tape", str(path), "--upstream", "http://127.0.0.1:9"]
    )

    assert result.exit_code == 1, result.output
    assert raised == []
