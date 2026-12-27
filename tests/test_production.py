"""The production SDK contract (`docs/production-sdk-contract.md`), offline."""

from __future__ import annotations

import asyncio
import errno
import gzip
import json
import logging
import os
import random
import signal
import subprocess
import sys
import threading
import time
import tracemalloc
import uuid
import warnings
import zlib
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import anthropic
import httpx2
import pytest
import zstandard
from httpx2._decoders import SUPPORTED_DECODERS

from tracefork import production
from tracefork.checkpoint import CheckpointWriter
from tracefork.production import DirectoryExporter, ProductionSDK, replay_capability
from tracefork.redact import Redactor, safe_defaults, with_content_redaction
from tracefork.replay import ReplayVerifier
from tracefork.tape import Tape, sha256_hex
from tracefork.wire import make_text_response

ROOT = Path(__file__).resolve().parents[1]
REPLY = make_text_response("done")
ASK = {
    "model": "claude-sonnet-4-6",
    "max_tokens": 16,
    "messages": [{"role": "user", "content": "q"}],
}


def _sse(events: list[tuple[str, dict]]) -> list[bytes]:
    return [f"event: {n}\ndata: {json.dumps(d)}\n\n".encode() for n, d in events]


_MESSAGE = {
    "id": "msg_1",
    "type": "message",
    "role": "assistant",
    "model": "claude-sonnet-4-6",
    "content": [],
    "stop_reason": None,
    "stop_sequence": None,
    "usage": {"input_tokens": 1, "output_tokens": 1},
}
EVENTS = _sse(
    [
        ("message_start", {"type": "message_start", "message": _MESSAGE}),
        (
            "content_block_start",
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "text", "text": ""},
            },
        ),
        (
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": "hi"},
            },
        ),
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        (
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                "usage": {"output_tokens": 1},
            },
        ),
        ("message_stop", {"type": "message_stop"}),
    ]
)


class Server:
    """A loopback Messages API. `script` holds the next replies' kinds."""

    def __init__(self) -> None:
        self.script: list[str] = []
        self.release = threading.Event()
        self.release.set()
        self.reply = REPLY
        server = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.0"

            def log_message(self, *args: object) -> None:
                pass

            def do_POST(self) -> None:
                self.rfile.read(int(self.headers["content-length"]))
                kind = server.script.pop(0) if server.script else "json"
                status, body, headers = 200, server.reply, {}
                if kind == "429":
                    status, headers = 429, {"retry-after-ms": "1"}
                    body = b'{"type":"error","error":{"type":"rate_limit_error","message":"slow"}}'
                if kind == "gzip":
                    body, headers = gzip.compress(body), {"content-encoding": "gzip"}
                self.send_response(status)
                self.send_header("request-id", "req_1")
                self.send_header(
                    "content-type", "text/event-stream" if kind == "sse" else "application/json"
                )
                for name, value in headers.items():
                    self.send_header(name, value)
                self.end_headers()
                if kind != "sse":
                    self.wfile.write(body)
                    return
                self.wfile.write(EVENTS[0])
                self.wfile.flush()
                server.release.wait(10)
                self.wfile.write(b"".join(EVENTS[1:]))

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_port}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def client(self, **kwargs: object) -> anthropic.Anthropic:
        kwargs.setdefault("base_url", self.url)
        return anthropic.Anthropic(
            api_key="sk-ant-fake", http_client=httpx2.Client(trust_env=False), **kwargs
        )

    def async_client(self, **kwargs: object) -> anthropic.AsyncAnthropic:
        kwargs.setdefault("base_url", self.url)
        return anthropic.AsyncAnthropic(
            api_key="sk-ant-fake", http_client=httpx2.AsyncClient(trust_env=False), **kwargs
        )


@pytest.fixture
def server():
    s = Server()
    yield s
    s.release.set()
    s.httpd.shutdown()
    s.httpd.server_close()


class Fake(httpx2.BaseTransport):
    def __init__(self, reply: bytes = REPLY) -> None:
        self.reply = reply

    def handle_request(self, request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            200, headers={"content-type": "application/json"}, content=self.reply
        )


def fake_client(reply: bytes = REPLY) -> anthropic.Anthropic:
    return anthropic.Anthropic(
        api_key="sk-ant-fake", http_client=httpx2.Client(transport=Fake(reply)), max_retries=0
    )


class Memory:
    """An exporter that keeps what it was given."""

    def __init__(self) -> None:
        self.items: list[production.ExportItem] = []
        self.batches: list[int] = []

    def export(self, batch) -> None:
        self.batches.append(len(batch))
        self.items.extend(batch)

    def tapes(self) -> list[Tape]:
        return [Tape.from_bytes(i.blob) for i in self.items]


class Gate(Memory):
    """Blocks in `export` until `open` is set."""

    def __init__(self) -> None:
        super().__init__()
        self.open = threading.Event()
        self.entered = threading.Event()

    def export(self, batch) -> None:
        self.entered.set()
        self.open.wait(20)
        super().export(batch)


@contextmanager
def sdk_for(tmp_path: Path, exporter, *, close_s: float = 5, **kwargs: object):
    """`close_s` is short where the exporter can never drain."""
    kwargs.setdefault("retry_base_s", 0.01)
    kwargs.setdefault("retry_max_s", 0.05)
    sdk = ProductionSDK(tmp_path / "spool", exporter, **kwargs)
    try:
        yield sdk
    finally:
        if isinstance(exporter, Gate):
            exporter.open.set()
        sdk.shutdown(timeout=close_s)


def ask(client, text: str = "q"):
    return client.messages.create(**{**ASK, "messages": [{"role": "user", "content": text}]})


def one_run(sdk: ProductionSDK, client=None, calls: int = 1, text: str = "q") -> None:
    with sdk.run(client or fake_client()) as run:
        for i in range(calls):
            ask(run.client, f"{text}{i}")


def spool_bytes(tmp_path: Path) -> bytes:
    return b"".join(p.read_bytes() for p in (tmp_path / "spool").rglob("*") if p.is_file())


# ── 1. host parity ──────────────────────────────────────────────────────────


def _observe(client: anthropic.Anthropic, server: Server) -> list[object]:
    seen: list[object] = []
    server.script = ["json"]
    message = ask(client)
    seen += [message.model_dump(), message._request_id]
    server.script = ["429", "json"]
    seen.append(ask(client).model_dump())
    server.script = ["sse"]
    server.release.clear()
    with client.messages.stream(**ASK) as stream:
        events = iter(stream)
        seen.append(next(events).type)
        # The server still holds the rest: the first event was not buffered.
        assert not server.release.is_set()
        server.release.set()
        seen += [e.type for e in events]
    server.script = ["429", "429", "429"]
    with pytest.raises(anthropic.RateLimitError) as limited:
        ask(client)
    seen += [limited.value.status_code, limited.value.response.headers["request-id"]]
    return seen


def test_host_parity_sync(tmp_path, server):
    raw = _observe(server.client(), server)
    with sdk_for(tmp_path, Memory()) as sdk:
        with sdk.run(server.client()) as run:
            assert _observe(run.client, server) == raw
        assert run.recording
        for client in (server.client(base_url="http://127.0.0.1:9", max_retries=0),):
            with sdk.run(client) as broken, pytest.raises(anthropic.APIConnectionError):
                ask(broken.client)
        assert sdk.flush(5)
        assert sdk.stats()["runs_exported"] == 2


async def test_host_parity_async(tmp_path, server):
    async def observe(client) -> list[object]:
        server.script = ["429", "json"]
        message = await client.messages.create(**ASK)
        seen: list[object] = [message.model_dump(), message._request_id]
        server.script = ["sse"]
        server.release.clear()
        async with client.messages.stream(**ASK) as stream:
            events = stream.__aiter__()
            seen.append((await events.__anext__()).type)
            server.release.set()
            seen += [e.type async for e in events]
        return seen

    raw = await observe(server.async_client())
    memory = Memory()
    with sdk_for(tmp_path, memory) as sdk:
        with sdk.run(server.async_client()) as run:
            assert await observe(run.client) == raw
        assert sdk.flush(5)
    [tape] = memory.tapes()
    # A fully read stream is not reported as partial.
    assert replay_capability(tape)["reasons"] == ["sdk_retry"]
    assert [tape.exchange_status(i) for i in range(len(tape.exchanges))] == [429, 200, 200]
    assert b"message_stop" in tape.exchanges[2][1]


# ── 2-3. fail-open and hangs ────────────────────────────────────────────────


def _enospc(*args: object, **kwargs: object) -> None:
    raise OSError(errno.ENOSPC, "No space left on device")


def _boom(data: bytes) -> bytes:
    raise RuntimeError("redactor bug")


class Failing(Memory):
    def export(self, batch) -> None:
        raise SystemExit("exporter crash")


@pytest.mark.parametrize(
    ("fault", "counter"),
    [
        ("spool_is_a_file", "spool_errors"),
        ("disk_full", "spool_errors"),
        ("redactor", "redact_errors"),
        ("exporter", "export_errors"),
        ("setup", "setup_errors"),
    ],
)
def test_fail_open(tmp_path, monkeypatch, fault, counter):
    exporter = Failing() if fault == "exporter" else Memory()
    options: dict[str, object] = {}
    if fault == "spool_is_a_file":
        (tmp_path / "spool").write_text("not a directory")
    if fault == "disk_full":
        monkeypatch.setattr(CheckpointWriter, "append_exchange", _enospc)
        monkeypatch.setattr(production, "_write_atomic", _enospc)
    if fault == "redactor":
        options["redactor"] = Redactor(response_filters=(_boom,))
    if fault == "setup":
        monkeypatch.setattr(production, "_wrap_client", _enospc)
    expected = ask(fake_client()).model_dump()
    with sdk_for(tmp_path, exporter, close_s=0.5, **options) as sdk:
        with sdk.run(fake_client()) as run:
            assert ask(run.client).model_dump() == expected
            assert ask(run.client).model_dump() == expected
        sdk.flush(0.5)
        assert sdk.stats()[counter] > 0


def test_a_hung_exporter_never_blocks_the_host(tmp_path):
    gate = Gate()
    with sdk_for(tmp_path, gate, close_s=0.1) as sdk:
        one_run(sdk)
        assert gate.entered.wait(5)
        one_run(sdk)
        done = threading.Event()
        threading.Thread(target=lambda: (sdk.shutdown(0.2), done.set()), daemon=True).start()
        assert done.wait(3)
        assert not sdk.flush(0.05)
        assert len(list((tmp_path / "spool").rglob("*.run"))) == 2


def test_shutdown_reports_the_deadline_and_removes_a_drained_directory(tmp_path):
    with sdk_for(tmp_path, Memory()) as sdk:
        one_run(sdk)
        assert sdk.shutdown(5)
        assert list((tmp_path / "spool").iterdir()) == []
        with sdk.run(fake_client()) as run:
            ask(run.client)
        assert sdk.stats()["runs_closed"] == 1


def test_a_logging_filter_that_raises_does_not_reach_the_host(tmp_path, monkeypatch):
    class Raising(logging.Filter):
        def filter(self, record):
            raise RuntimeError("filter bug")

    log, bad = logging.getLogger("tracefork.production"), Raising()
    log.addFilter(bad)
    monkeypatch.setattr(production, "_wrap_client", _enospc)
    try:
        with sdk_for(tmp_path, Memory()) as sdk:
            one_run(sdk)
            assert sdk.stats()["setup_errors"] == 1
    finally:
        log.removeFilter(bad)


# ── 4-6. bounds, batching, idempotency ──────────────────────────────────────


@pytest.mark.parametrize(
    "options",
    [
        {"max_queue_bytes": 1},
        {"max_exchange_bytes": 10},
        {"max_spool_bytes": 1},
    ],
)
def test_caps_drop_count_and_mark_the_run(tmp_path, options):
    memory = Memory()
    with sdk_for(tmp_path, memory, **options) as sdk:
        one_run(sdk, calls=3)
        assert sdk.flush(5)
        stats = sdk.stats()
    assert stats["exchanges_dropped"] == 3
    for tape in memory.tapes():
        assert tape.exchanges == []
        assert "exchanges_dropped" in replay_capability(tape)["reasons"]
    if "max_spool_bytes" in options:
        assert stats["spool_full"] > 0


def test_a_full_queue_refuses_new_runs(tmp_path, monkeypatch):
    stuck = threading.Event()
    release = threading.Event()
    real = CheckpointWriter.append_exchange

    def slow(self, req, resp):
        stuck.set()
        release.wait(10)
        real(self, req, resp)

    monkeypatch.setattr(CheckpointWriter, "append_exchange", slow)
    memory = Memory()
    with sdk_for(tmp_path, memory, max_queue_items=1) as sdk:
        with sdk.run(fake_client()) as run:
            ask(run.client)
            assert stuck.wait(5)
            ask(run.client)
            ask(run.client)  # over the cap: dropped, and capture ends
        with sdk.run(fake_client()) as refused:
            ask(refused.client)
        assert not refused.recording
        release.set()
        assert sdk.flush(5)
        assert sdk.stats()["runs_refused"] == 1
    [tape] = memory.tapes()
    assert len(tape.exchanges) == 2
    assert "exchanges_dropped" in replay_capability(tape)["reasons"]


class Flaky(Memory):
    def __init__(self, failures: int) -> None:
        super().__init__()
        self.failures = failures

    def export(self, batch) -> None:
        if self.failures:
            self.failures -= 1
            raise ConnectionError("down")
        super().export(batch)


def test_batches_retry_and_a_poison_item_does_not_block(tmp_path):
    class Poison(Memory):
        ready = threading.Event()

        def export(self, batch) -> None:
            self.ready.wait(10)
            if any(i.manifest["agent_name"] == "poison" for i in batch):
                raise ValueError("cannot take this one")
            super().export(batch)

    poison = Poison()
    with sdk_for(tmp_path, poison, batch_size=2, close_s=0.1) as sdk:
        with sdk.run(fake_client(), agent_name="poison") as run:
            ask(run.client)
        for _ in range(5):
            one_run(sdk)
        poison.ready.set()
        assert not sdk.flush(1)
        assert len(poison.items) == 5
        assert max(poison.batches) <= 2
    flaky = Flaky(2)
    with sdk_for(tmp_path / "b", flaky) as sdk:
        one_run(sdk)
        assert sdk.flush(5)
        assert sdk.stats()["export_errors"] == 2
    assert len(flaky.items) == 1


def test_redelivery_is_idempotent(tmp_path):
    class WritesThenFails(DirectoryExporter):
        calls = 0

        def export(self, batch) -> None:
            super().export(batch)
            self.calls += 1
            if self.calls == 1:
                raise ConnectionError("the acknowledgement was lost")

    exporter = WritesThenFails(tmp_path / "out")
    with sdk_for(tmp_path, exporter) as sdk:
        one_run(sdk)
        assert sdk.flush(5)
    assert exporter.calls == 2
    [blob] = (tmp_path / "out" / "blobs").iterdir()
    [record] = (tmp_path / "out" / "runs").iterdir()
    manifest = json.loads(record.read_text())
    assert blob.name == f"{manifest['sha256']}.tape" == f"{sha256_hex(blob.read_bytes())}.tape"
    assert Tape.from_bytes(blob.read_bytes()).digest() == manifest["tape_digest"]


# ── 7. sampling ─────────────────────────────────────────────────────────────


def test_sampling_is_first_stable_and_free_when_off(tmp_path):
    keys = [f"trace-{i}" for i in range(40)]
    with sdk_for(tmp_path, Memory(), sample_rate=0.5) as sdk:
        here = [sdk.sampled(k) for k in keys]
    code = (
        "import sys; from tracefork.production import ProductionSDK, DirectoryExporter as D\n"
        "s = ProductionSDK(sys.argv[1], D(sys.argv[1]), sample_rate=0.5)\n"
        "print([s.sampled(k) for k in sys.argv[2:]])"
    )
    out = subprocess.run(
        [sys.executable, "-c", code, str(tmp_path / "x"), *keys],
        capture_output=True,
        text=True,
        check=True,
        cwd=ROOT,
    )
    assert out.stdout.strip() == str(here)
    assert 5 < sum(here) < 35
    with sdk_for(tmp_path, Memory(), sample_rate=1.0) as sdk:
        assert all(sdk.sampled(k) for k in keys)

    client = fake_client()
    before = threading.active_count()
    never = Redactor(request_filters=(_boom,), response_filters=(_boom,))
    with sdk_for(tmp_path / "off", Memory(), sample_rate=0.0, redactor=never) as sdk:
        with sdk.run(client, run_key="k") as run:
            assert run.client is client
            assert not run.recording
            ask(run.client)
            assert run.nondet.get_env("HOME") == os.environ.get("HOME")
            assert run.nondet.draws == []
        assert threading.active_count() == before
        assert sdk.stats()["runs_unsampled"] == 1
    assert not (tmp_path / "off").exists()


@pytest.mark.parametrize(
    "options", [{"sample_rate": 1.5}, {"sample_rate": -0.1}, {"batch_size": 0}]
)
def test_bad_configuration_raises_at_startup(tmp_path, options):
    with pytest.raises(ValueError):
        ProductionSDK(tmp_path, Memory(), **options)


# ── 8-9. redaction and replay capability ────────────────────────────────────


def test_a_secret_never_reaches_disk(tmp_path, monkeypatch):
    secret = "sk-ant-SECRET-0123456789"
    monkeypatch.setenv("ANTHROPIC_API_KEY", secret)
    gate = Gate()
    reply = make_text_response(f"the key is {secret}")
    client = anthropic.Anthropic(
        api_key="sk-ant-fake",
        base_url=f"https://api.anthropic.com/{secret}/?key={secret}",
        http_client=httpx2.Client(transport=Fake(reply)),
        max_retries=0,
    )
    with sdk_for(tmp_path, gate) as sdk:
        one_run(sdk)  # keeps the exporter inside `export`
        assert gate.entered.wait(5)
        with sdk.run(client) as run:
            ask(run.client, secret)
            assert run.nondet.get_env("ANTHROPIC_API_KEY") == secret
            sdk.flush(1)
            assert any((tmp_path / "spool").rglob("*.ckpt-wal")) or any(
                (tmp_path / "spool").rglob("*.ckpt")
            )
            assert secret.encode() not in spool_bytes(tmp_path)
        sdk.flush(1)
        assert secret.encode() not in spool_bytes(tmp_path)
        gate.open.set()
        assert sdk.flush(5)
    for item, tape in zip(gate.items, gate.tapes(), strict=True):
        stored = [b for pair in tape.exchanges for b in pair]
        stored += [v.encode() for _, v in tape.draws] + [u.encode() for u in tape.request_urls]
        assert not any(secret.encode() in b for b in stored)
        assert secret not in json.dumps(item.manifest)
    assert {"response_redacted", "draw_redacted"} <= set(
        replay_capability(gate.tapes()[1])["reasons"]
    )


def _agent(client, nondet):
    ask(client, nondet.new_uuid_hex())


def test_an_unredacted_run_is_unverified_and_replays(tmp_path):
    memory = Memory()
    with sdk_for(tmp_path, memory) as sdk:
        with sdk.run(fake_client()) as run:
            _agent(run.client, run.nondet)
        assert sdk.flush(5)
    [tape] = memory.tapes()
    assert replay_capability(tape) == {"bit_exact": "unverified", "reasons": []}
    assert memory.items[0].manifest["replay"] == replay_capability(tape)
    result = ReplayVerifier(tape, _agent, matcher=safe_defaults().matcher()).verify()
    assert result.bit_exact


def test_lost_reasons(tmp_path, server, monkeypatch):
    monkeypatch.setenv("TF_PROD_SECRET", "hunter2-hunter2")

    def lost(sdk, memory, use, client=None) -> list[str]:
        with sdk.run(client or fake_client()) as run:
            use(run)
        assert sdk.flush(5)
        capability = replay_capability(memory.tapes()[-1])
        assert capability["bit_exact"] == "lost"
        return capability["reasons"]

    memory = Memory()
    content = with_content_redaction(safe_defaults(), capture_message_content=False)
    with sdk_for(tmp_path / "content", memory, redactor=content) as sdk:
        assert "content_redacted" in lost(sdk, memory, lambda r: ask(r.client))

    def draw(run):
        assert run.nondet.get_env("TF_PROD_SECRET") == "hunter2-hunter2"

    with sdk_for(tmp_path / "draw", memory, redactor=Redactor(request_filters=(_boom,))) as sdk:
        assert lost(sdk, memory, draw) == ["redactor_failed"]

    with sdk_for(tmp_path / "http", memory) as sdk:
        server.script = ["429", "json"]
        assert "sdk_retry" in lost(sdk, memory, lambda r: ask(r.client), server.client())

        def early_close(run):
            server.script = ["sse"]
            server.release.clear()
            with run.client.messages.stream(**ASK) as stream:
                next(iter(stream))

        assert lost(sdk, memory, early_close, server.client()) == ["partial_response"]

        def unreachable(run):
            with pytest.raises(anthropic.APIConnectionError):
                ask(run.client)

        down = server.client(base_url="http://127.0.0.1:9", max_retries=0)
        assert lost(sdk, memory, unreachable, down) == ["transport_error"]


def test_a_gzip_response_is_stored_decoded(tmp_path, server):
    memory = Memory()
    server.script = ["gzip"]
    with sdk_for(tmp_path, memory) as sdk:
        one_run(sdk, server.client())
        assert sdk.flush(5)
    [tape] = memory.tapes()
    assert tape.exchanges[0][1] == REPLY
    assert replay_capability(tape)["bit_exact"] == "unverified"


# ── 10-12. crashes, fork, corruption ────────────────────────────────────────

_CHILD = """
import sys, time, threading
import anthropic, httpx2
from tests.test_production import ask, fake_client
from tracefork.production import DirectoryExporter, ProductionSDK

sdk = ProductionSDK(sys.argv[1], DirectoryExporter(sys.argv[2]))
with sdk.run(fake_client(), agent_name="doomed") as run:
    ask(run.client, "a")
    ask(run.client, "b")
    assert sdk.flush(10)
    print("spooled", flush=True)
    threading.Event().wait(60)
"""


def test_a_killed_process_is_recovered_and_a_live_one_is_left_alone(tmp_path):
    spool = tmp_path / "spool"
    child = subprocess.Popen(
        [sys.executable, "-c", _CHILD, str(spool), str(tmp_path / "child-out")],
        stdout=subprocess.PIPE,
        text=True,
        cwd=ROOT,
    )
    memory = Memory()
    try:
        assert child.stdout.readline().strip() == "spooled"
        with sdk_for(tmp_path, memory) as sdk:
            one_run(sdk)
            assert sdk.flush(5)
        assert [i.manifest["status"] for i in memory.items] == ["ok"]
        assert list(spool.rglob("*.ckpt"))
    finally:
        child.send_signal(signal.SIGKILL)
        child.wait(10)
        child.stdout.close()
    memory = Memory()
    with sdk_for(tmp_path, memory) as sdk:
        one_run(sdk)
        assert sdk.flush(5)
        assert sdk.stats()["runs_recovered"] == 1
    [crashed] = [i for i in memory.items if i.manifest["status"] == "crashed"]
    assert crashed.manifest["agent_name"] == "doomed"
    tape = Tape.from_bytes(crashed.blob)
    assert len(tape.exchanges) == 2
    assert b'"a"' in tape.exchanges[0][0] and b'"b"' in tape.exchanges[1][0]
    assert "not_finalized" in replay_capability(tape)["reasons"]
    assert list(spool.iterdir()) == []


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
def test_fork_safety(tmp_path):
    out = tmp_path / "out"
    with sdk_for(tmp_path, DirectoryExporter(out)) as sdk:
        with sdk.run(fake_client(), agent_name="parent") as run:
            ask(run.client, "before")
            assert sdk.flush(5)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                pid = os.fork()
            if pid == 0:
                code = 1
                try:
                    ask(run.client, "in-child")
                    run.__exit__(None, None, None)
                    with sdk.run(fake_client(), agent_name="child") as mine:
                        ask(mine.client, "child-own")
                    code = 0 if sdk.shutdown(5) and mine.recording else 2
                finally:
                    os._exit(code)
            assert os.waitpid(pid, 0)[1] == 0
            assert not (out / "runs" / f"{run.run_id}.json").exists()
            ask(run.client, "after")
        assert sdk.flush(5)
    records = [json.loads(p.read_text()) for p in (out / "runs").iterdir()]
    assert sorted((r["agent_name"], r["exchanges"]) for r in records) == [
        ("child", 1),
        ("parent", 2),
    ]


def test_corrupt_files_are_quarantined(tmp_path):
    dead = tmp_path / "spool" / "dead"
    dead.mkdir(parents=True)
    (tmp_path / "spool" / "dead.lock").touch()
    (dead / f"{'a' * 32}.run").write_bytes(b"not a run")
    (dead / f"{'b' * 32}.ckpt").write_bytes(b"not a database at all, " * 100)
    memory = Memory()
    with sdk_for(tmp_path, memory) as sdk:
        one_run(sdk)
        assert sdk.flush(5)
        assert sdk.stats()["quarantined"] == 2
    assert len(memory.items) == 1
    assert len(list((tmp_path / "spool" / "quarantine").iterdir())) == 2


def test_an_exchange_still_in_flight_at_exit_is_dropped_not_invented(tmp_path):
    entered, release = threading.Event(), threading.Event()

    class Slow(Fake):
        def handle_request(self, request):
            entered.set()
            release.wait(10)
            return super().handle_request(request)

    client = anthropic.Anthropic(
        api_key="sk-ant-fake", http_client=httpx2.Client(transport=Slow()), max_retries=0
    )
    memory = Memory()
    with sdk_for(tmp_path, memory) as sdk:
        replies: list[object] = []
        with sdk.run(client) as run:
            late = threading.Thread(target=lambda: replies.append(ask(run.client)))
            late.start()
            assert entered.wait(5)
        release.set()
        late.join(5)
        assert len(replies) == 1
        assert sdk.flush(5)
        assert sdk.shutdown(5)
    [tape] = memory.tapes()
    assert tape.exchanges == []
    assert replay_capability(tape)["reasons"] == ["exchanges_dropped"]
    assert list((tmp_path / "spool").iterdir()) == []


# ── 13. the host is left alone ──────────────────────────────────────────────


def test_the_host_client_and_globals_are_untouched(tmp_path):
    client = fake_client()
    transport = client._client._transport
    state = random.getstate()
    real_uuid4 = uuid.uuid4
    with sdk_for(tmp_path, Memory()) as sdk:
        with sdk.run(client) as run:
            assert uuid.uuid4 is real_uuid4
            ask(run.client)
        del run
        import gc

        gc.collect()
        assert sdk.flush(5)
    assert client._client._transport is transport
    assert not client._client.is_closed
    ask(client)
    assert random.getstate() == state
    assert uuid.uuid4 is real_uuid4


def test_concurrent_runs_do_not_mix(tmp_path, server):
    memory = Memory()

    async def agent(sdk, client, name: str) -> None:
        with sdk.run(client, agent_name=name) as run:
            for i in range(3):
                await run.client.messages.create(
                    **{**ASK, "messages": [{"role": "user", "content": f"{name}{i}"}]}
                )

    async def main(sdk) -> None:
        client = server.async_client()
        await asyncio.gather(*(agent(sdk, client, n) for n in ("x", "y", "z")))

    with sdk_for(tmp_path, memory) as sdk:
        asyncio.run(main(sdk))
        assert sdk.flush(5)
    for item, tape in zip(memory.items, memory.tapes(), strict=True):
        name = item.manifest["agent_name"]
        assert len(tape.exchanges) == 3
        assert all(f'"{name}{i}"'.encode() in tape.exchanges[i][0] for i in range(3))


# ── retries, deadlines and accounting ───────────────────────────────────────


@contextmanager
def load(sdk, interval: float = 0.01):
    """Keep finishing runs until the block ends."""
    stop = threading.Event()

    def produce() -> None:
        client = fake_client()
        while not stop.wait(interval):
            one_run(sdk, client)

    thread = threading.Thread(target=produce)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(10)


def until(condition, timeout: float = 5.0) -> bool:
    deadline = time.perf_counter() + timeout
    while not condition():
        if time.perf_counter() > deadline:
            return False
        time.sleep(0.005)
    return True


class Slow(Memory):
    """Slower than the load, and fails once."""

    def __init__(self, failures: int = 1) -> None:
        super().__init__()
        self.failures = failures
        self.failed: set[str] = set()

    def export(self, batch) -> None:
        time.sleep(0.05)
        if self.failures:
            self.failures -= 1
            self.failed = {i.run_id for i in batch}
            raise ConnectionError("down")
        super().export(batch)


def test_a_failed_run_is_retried_while_new_runs_keep_arriving(tmp_path):
    exporter = Slow()
    with sdk_for(tmp_path, exporter, batch_size=2) as sdk, load(sdk):
        assert until(lambda: exporter.failed)
        assert until(lambda: exporter.failed <= {i.run_id for i in list(exporter.items)})


def test_flush_waits_only_for_what_had_finished(tmp_path):
    exporter = Slow(failures=0)
    with sdk_for(tmp_path, exporter, batch_size=2) as sdk, load(sdk):
        time.sleep(0.2)  # a backlog that never empties
        with sdk.run(fake_client()) as run:
            ask(run.client)
        assert sdk.flush(5)
        assert run.run_id in {i.run_id for i in list(exporter.items)}


def test_an_outage_is_not_hammered(tmp_path):
    class Down(Memory):
        attempts = 0

        def export(self, batch) -> None:
            self.attempts += 1
            raise ConnectionError("down")

    down = Down()
    with sdk_for(tmp_path, down, retry_base_s=0.5, retry_max_s=5, close_s=0.1) as sdk:
        for _ in range(20):
            one_run(sdk)
            time.sleep(0.02)
        assert 1 <= down.attempts <= 3
        sdk.shutdown(0.1)


@pytest.mark.parametrize("hung", ["mkdir", "rmdir"])
def test_shutdown_keeps_its_deadline_when_the_spool_disk_hangs(tmp_path, monkeypatch, hung):
    release, entered = threading.Event(), threading.Event()
    real = getattr(Path, hung)

    def stuck(self, *args, **kwargs):
        if tmp_path in (self, *self.parents):
            entered.set()
            release.wait(20)
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, hung, stuck)
    try:
        with sdk_for(tmp_path, Memory(), close_s=0.1) as sdk:
            one_run(sdk)
            if hung == "mkdir":
                assert entered.wait(5)
            done = threading.Event()
            threading.Thread(target=lambda: (sdk.shutdown(1), done.set()), daemon=True).start()
            assert done.wait(3)
            assert entered.is_set()
            release.set()
    finally:
        release.set()


def test_a_thread_that_failed_to_start_is_the_only_one_started_again(tmp_path, monkeypatch):
    started: list[str] = []
    real = threading.Thread.start
    failures = [True]

    def start(self) -> None:
        if self.name.startswith("tracefork-production"):
            if started and failures:
                failures.pop()
                raise RuntimeError("can't start new thread")
            started.append(self.name)
        real(self)

    monkeypatch.setattr(threading.Thread, "start", start)
    memory = Memory()
    with sdk_for(tmp_path, memory) as sdk:
        one_run(sdk)
        one_run(sdk)
        assert sdk.flush(5)
        assert sdk.stats()["setup_errors"] == 1
    assert len(started) == len(set(started)) == 2
    assert len(memory.items) == 1


def test_a_run_file_that_cannot_be_written_keeps_its_checkpoint_counted(tmp_path, monkeypatch):
    monkeypatch.setattr(production, "_write_atomic", _enospc)
    with sdk_for(tmp_path, Memory(), max_spool_bytes=5000) as sdk:
        for _ in range(40):
            one_run(sdk)
        sdk.flush(5)
        stats = sdk.stats()
        sdk.shutdown(0.1)
    kept = len(list((tmp_path / "spool").rglob("*.ckpt")))
    assert 0 < kept < 40  # the cap stops further checkpoints
    assert 0 < stats["spool_bytes"] <= 5000
    assert stats["runs_dropped"] == 40


def test_a_run_that_cannot_be_serialized_is_counted_as_dropped(tmp_path, monkeypatch):
    monkeypatch.setattr(production, "_run_file", _enospc)
    with sdk_for(tmp_path, Memory()) as sdk:
        one_run(sdk)
        assert sdk.flush(5)
        stats = sdk.stats()
    assert stats["runs_dropped"] == 1
    assert stats["spool_bytes"] > 0  # its checkpoint is still on disk


def test_the_first_drop_ends_capture_even_when_the_next_call_fits(tmp_path):
    memory = Memory()
    with sdk_for(tmp_path, memory, max_exchange_bytes=2000) as sdk:
        with sdk.run(fake_client()) as run:
            ask(run.client, "x" * 4000)
            ask(run.client, "fits")
        assert sdk.flush(5)
        assert sdk.stats()["exchanges_dropped"] == 2
    [tape] = memory.tapes()
    assert tape.exchanges == []


# ── compressed responses ────────────────────────────────────────────────────


def _gzip(data: bytes) -> bytes:
    return gzip.compress(data, 9)


def _zstd(data: bytes) -> bytes:
    return zstandard.ZstdCompressor().compress(data)


@pytest.mark.parametrize(
    ("encoding", "compress"),
    [
        ("gzip", _gzip),
        ("deflate", zlib.compress),
        ("zstd", _zstd),
    ],
)
def test_a_high_ratio_body_is_decoded_in_bounded_memory(tmp_path, encoding, compress):
    if "zstd" in encoding and "zstd" not in SUPPORTED_DECODERS:
        pytest.skip("httpx2 passes zstd through here")
    size = 100 * 1024 * 1024
    body = compress(bytes(size))
    assert len(body) < 1024 * 1024

    class Bomb(httpx2.BaseTransport):
        def handle_request(self, request):
            headers = {"content-encoding": encoding}
            return httpx2.Response(200, headers=headers, stream=Raw(body))

    class Raw(httpx2.SyncByteStream):
        def __init__(self, data: bytes) -> None:
            self.data = data

        def __iter__(self):
            yield self.data

    client = anthropic.Anthropic(api_key="sk-ant-fake", http_client=httpx2.Client(transport=Bomb()))
    memory = Memory()
    with sdk_for(tmp_path, memory, max_exchange_bytes=1024 * 1024) as sdk:
        tracemalloc.start()
        try:
            # `iter_raw`, so that only the SDK decodes anything.
            with (
                sdk.run(client) as run,
                run.client._client.stream("POST", "http://host/v1", content=b"{}") as reply,
            ):
                assert b"".join(reply.iter_raw()) == body
            assert sdk.flush(20)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        stats = sdk.stats()
    assert peak < 20 * 1024 * 1024
    assert stats["exchanges_dropped"] == 1
    assert stats["exchanges_spooled"] == 0
    [tape] = memory.tapes()
    assert tape.exchanges == []
    assert replay_capability(tape)["reasons"] == ["exchanges_dropped"]


@pytest.mark.parametrize(
    ("encoding", "bounded"), [("x-unknown", True), ("gzip", False)], ids=["unknown", "old_httpx2"]
)
def test_an_undecodable_body_stays_capped(tmp_path, monkeypatch, encoding, bounded):
    monkeypatch.setattr(production, "_BOUNDED_DECODERS", bounded)
    body = gzip.compress(random.Random(0).randbytes(4000))

    class Raw(httpx2.SyncByteStream):
        def __iter__(self):
            yield body

    class Encoded(httpx2.BaseTransport):
        def handle_request(self, request):
            return httpx2.Response(200, headers={"content-encoding": encoding}, stream=Raw())

    client = anthropic.Anthropic(
        api_key="sk-ant-fake", http_client=httpx2.Client(transport=Encoded())
    )
    with sdk_for(tmp_path, Memory(), max_exchange_bytes=2000) as sdk:
        with (
            sdk.run(client) as run,
            run.client._client.stream("POST", "http://host/v1", content=b"{}") as reply,
        ):
            assert b"".join(reply.iter_raw()) == body
        assert sdk.flush(5)
        assert sdk.stats()["exchanges_dropped"] == 1


def test_export_keeps_working_while_the_host_guards_time_monotonic(tmp_path, monkeypatch):
    def guarded() -> float:
        raise RuntimeError("BoundaryGuard: time.monotonic")

    exporter = Flaky(1)
    with sdk_for(tmp_path, exporter) as sdk:
        monkeypatch.setattr(time, "monotonic", guarded)
        one_run(sdk)
        assert until(lambda: exporter.items)
        monkeypatch.undo()


@pytest.mark.parametrize("encoding", ["gzip, gzip", "gzip,deflate", "GZIP , identity, gzip"])
def test_stacked_encodings_are_dropped_before_any_decoding(encoding, monkeypatch):
    """An inner layer that ends early makes zlib keep all later input, which no
    output cap can see."""
    body = _gzip(_gzip(b"hi") + bytes(50 * 1024 * 1024))
    monkeypatch.setattr(production.httpx2, "Response", None)  # decoding would fail loudly
    with pytest.raises(production._TooBig):
        production._decoded(200, httpx2.Headers({"content-encoding": encoding}), [body], 1 << 20)


def test_a_flush_during_a_failing_export_retries_at_once(tmp_path):
    started, fail = threading.Event(), threading.Event()

    class Recovering(Memory):
        failed = False

        def export(self, batch) -> None:
            if not self.failed:
                started.set()
                assert fail.wait(5)
                self.failed = True
                raise ConnectionError("down")
            super().export(batch)

    exporter = Recovering()
    with sdk_for(tmp_path, exporter, retry_base_s=30, retry_max_s=30) as sdk:
        one_run(sdk)
        assert started.wait(5)
        threading.Timer(0.2, fail.set).start()
        assert sdk.flush(5)
