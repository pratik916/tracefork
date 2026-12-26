"""Offline tests for tracefork-bge.61: `tail_checkpoint()` in isolation
(asyncio.run, no server) plus a TestClient-level test of the new
`/api/checkpoint/tail` route on the real server.py app."""

from __future__ import annotations

import asyncio
import threading

import pytest
from fastapi.testclient import TestClient

from tracefork import live
from tracefork.checkpoint import CheckpointWriter
from tracefork.live import tail_checkpoint
from tracefork.server import app as fastapi_app
from tracefork.server import init_checkpoint_dirs
from tracefork.tape import Tape


async def _collect(agen):
    return [frame async for frame in agen]


def test_tail_checkpoint_yields_existing_rows_then_done_when_finalized(tmp_path):
    path = str(tmp_path / "checkpoint.sqlite")
    writer = CheckpointWriter(path, agent_name="a")
    writer.append_exchange(b"req1", b"resp1")
    writer.append_exchange(b"req2", b"resp2")
    writer.finalize(Tape(agent_name="a"))

    frames = asyncio.run(_collect(tail_checkpoint(path)))
    exchange_frames = [f for f in frames if f.startswith("event: exchange")]
    done_frames = [f for f in frames if f.startswith("event: done")]
    assert len(exchange_frames) == 2
    assert '"seq": 1' in exchange_frames[0]
    assert '"seq": 2' in exchange_frames[1]
    assert len(done_frames) == 1
    assert frames[-1] == done_frames[0]


def test_tail_checkpoint_resumes_from_since_seq(tmp_path):
    path = str(tmp_path / "checkpoint.sqlite")
    writer = CheckpointWriter(path, agent_name="a")
    writer.append_exchange(b"req1", b"resp1")
    writer.append_exchange(b"req2", b"resp2")
    writer.append_exchange(b"req3", b"resp3")
    writer.finalize(Tape(agent_name="a"))

    frames = asyncio.run(_collect(tail_checkpoint(path, since_seq=1)))
    exchange_frames = [f for f in frames if f.startswith("event: exchange")]
    assert len(exchange_frames) == 2
    assert '"seq": 2' in exchange_frames[0]
    assert '"seq": 3' in exchange_frames[1]
    assert any(f.startswith("event: done") for f in frames)


def test_tail_checkpoint_stops_after_max_polls_when_not_finalized(tmp_path):
    path = str(tmp_path / "checkpoint.sqlite")
    writer = CheckpointWriter(path, agent_name="a")
    writer.append_exchange(b"req1", b"resp1")
    # NOT finalized -- must not hang.

    frames = asyncio.run(_collect(tail_checkpoint(path, max_polls=1, poll_interval=0)))
    exchange_frames = [f for f in frames if f.startswith("event: exchange")]
    done_frames = [f for f in frames if f.startswith("event: done")]
    assert len(exchange_frames) == 1
    assert len(done_frames) == 0


def test_tail_checkpoint_raises_file_not_found_for_missing_path(tmp_path):
    path = str(tmp_path / "never-existed.sqlite")

    async def _consume():
        async for _ in tail_checkpoint(path):
            pass

    with pytest.raises(FileNotFoundError):
        asyncio.run(_consume())


def test_server_tail_checkpoint_endpoint_streams_sse_and_404s_on_missing_path(tmp_path):
    path = str(tmp_path / "checkpoint.sqlite")
    writer = CheckpointWriter(path, agent_name="a")
    writer.append_exchange(b"req1", b"resp1")
    writer.finalize(Tape(agent_name="a"))

    init_checkpoint_dirs([str(tmp_path)])
    client = TestClient(fastapi_app)
    resp = client.get("/api/checkpoint/tail", params={"path": path})
    assert resp.status_code == 200
    assert "text/event-stream" in resp.headers["content-type"]
    assert "event: exchange" in resp.text
    assert "event: done" in resp.text

    missing_resp = client.get(
        "/api/checkpoint/tail", params={"path": str(tmp_path / "nope.sqlite")}
    )
    assert missing_resp.status_code == 404
    init_checkpoint_dirs([])  # reset default-deny for later tests


def test_exchange_committed_and_finalized_mid_poll_is_sent_before_done(tmp_path, monkeypatch):
    """A row appended and finalized between a poll's two reads must still
    arrive: reading rows before status would send `done` and drop it."""
    path = str(tmp_path / "checkpoint.sqlite")
    writer = CheckpointWriter(path, agent_name="a")
    writer.append_exchange(b"req1", b"resp1")
    real_read = live.read_new_exchanges
    calls = []

    def read_then_finish(p, since_seq=0):
        rows = real_read(p, since_seq=since_seq)
        if not calls:
            writer.append_exchange(b"req2", b"resp2")
            writer.finalize(Tape(agent_name="a"))
        calls.append(since_seq)
        return rows

    monkeypatch.setattr(live, "read_new_exchanges", read_then_finish)
    frames = asyncio.run(_collect(tail_checkpoint(path, poll_interval=0, max_polls=5)))
    assert [f.split("\n")[0] for f in frames] == [
        "event: exchange",
        "event: exchange",
        "event: done",
    ]
    assert '"seq": 2' in frames[1]


def test_sqlite_reads_run_off_the_event_loop_thread(tmp_path, monkeypatch):
    path = str(tmp_path / "checkpoint.sqlite")
    writer = CheckpointWriter(path, agent_name="a")
    writer.append_exchange(b"req1", b"resp1")
    writer.finalize(Tape(agent_name="a"))
    threads = []
    for name in ("checkpoint_status", "read_new_exchanges"):
        real = getattr(live, name)

        def spy(*args, _real=real, **kwargs):
            threads.append(threading.get_ident())
            return _real(*args, **kwargs)

        monkeypatch.setattr(live, name, spy)

    async def run():
        await _collect(tail_checkpoint(path))
        return threading.get_ident()

    loop_thread = asyncio.run(run())
    assert len(threads) == 2
    assert loop_thread not in threads
