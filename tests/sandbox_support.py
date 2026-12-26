"""Shared helpers for the OS-sandbox tests."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import anthropic
import httpx2
import pytest

from tests.fakes import ScriptedFakeLLM, make_text_response
from tests.sandbox_agents import conversation_agent
from tracefork import sandbox
from tracefork.tape import Tape
from tracefork.transport import TraceforkTransport

RESPONSES = [make_text_response(f"Response {i}") for i in range(3)]
MUTATED = make_text_response("Response mutated")
TAIL = [make_text_response(f"Tail {i}") for i in range(3)]


def require_backend() -> sandbox.ConfinementBackend:
    """The platform backend. On a CI runner an unavailable one is a failure, not
    a skip: the OS tier would otherwise go untested without anyone noticing."""
    backend = sandbox.default_backend()
    reason = backend.unavailable_reason()
    if reason is None:
        return backend
    if os.environ.get("CI") and sys.platform in ("linux", "darwin"):
        pytest.fail(f"OS sandbox backend unavailable on CI: {reason}")
    pytest.skip(reason)


def build_tape() -> Tape:
    tape = Tape()
    transport = TraceforkTransport("record", tape, ScriptedFakeLLM(list(RESPONSES)))
    client = anthropic.Anthropic(
        api_key="sk-ant-fake", http_client=httpx2.Client(transport=transport), max_retries=0
    )
    conversation_agent(client)
    return tape


def track_processes(monkeypatch) -> list[subprocess.Popen]:
    """Record every child the broker starts."""
    started: list[subprocess.Popen] = []
    real = subprocess.Popen

    class Tracked(real):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            started.append(self)

    monkeypatch.setattr(sandbox.subprocess, "Popen", Tracked)
    return started


def assert_all_reaped(started: list[subprocess.Popen]) -> None:
    for proc in started:
        assert proc.returncode is not None, f"child {proc.pid} was not reaped"
        with pytest.raises(ProcessLookupError):
            os.killpg(proc.pid, 0)


class StandIn:
    """A backend that runs `sandbox_hostile.py` in place of the child: the
    parent's half is what is under test, and nothing needs confining."""

    name = "stand-in"
    tier = "os-stand-in"

    def unavailable_reason(self) -> None:
        return None

    def command(self, plan: sandbox.SandboxPlan, argv: list[str]) -> list[str]:
        script = os.path.join(os.path.dirname(__file__), "sandbox_hostile.py")
        return [plan.python, "-I", "-S", script, *argv[-2:]]


class ModelServer:
    """A loopback stand-in for the Messages API that records what reaches it."""

    def __init__(self) -> None:
        self.requests: list[tuple[str, dict[str, str], bytes]] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = self.rfile.read(int(self.headers.get("content-length", 0)))
                headers = {k.lower(): v for k, v in self.headers.items()}
                outer.requests.append((self.path, headers, body))
                payload = TAIL[0]
                self.send_response(200)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args):
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}"
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


def read_json(path) -> dict:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)
