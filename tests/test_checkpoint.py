"""CheckpointWriter / recover_checkpoint tests: crash-safe incremental recording.

Scope (see checkpoint.py's module docstring): exchanges only, not draws/nondet
— a narrower-than-ideal but honest boundary rather than a silent gap.
"""

import asyncio
import contextlib
import os
import sqlite3

import anthropic
import httpx2
import pytest

from tests.fakes import AsyncScriptedFakeLLM, ScriptedFakeLLM, make_text_response
from tracefork import AsyncRecorder, Recorder
from tracefork.checkpoint import (
    CheckpointInUseError,
    CheckpointPathNotAllowedError,
    CheckpointWriter,
    checkpoint_status,
    parse_checkpoint_dirs_env,
    read_new_exchanges,
    recover_checkpoint,
    resolve_confined_checkpoint_path,
)
from tracefork.redact import safe_defaults, with_content_redaction
from tracefork.tape import Tape
from tracefork.transport import AsyncTraceforkTransport

TEXT_RESP = make_text_response("hi")
CALL = {
    "model": "claude-haiku-4-5",
    "max_tokens": 5,
    "messages": [{"role": "user", "content": "hello"}],
}


def test_append_without_finalize_recovers_prefix_not_finalized(tmp_path):
    path = str(tmp_path / "ckpt.db")
    writer = CheckpointWriter(path, agent_name="agent-a")
    writer.append_exchange(b"req-1", b"resp-1")
    writer.append_exchange(b"req-2", b"resp-2")
    writer.append_exchange(b"req-3", b"resp-3")

    tape, was_finalized = recover_checkpoint(path)
    assert was_finalized is False
    assert len(tape.exchanges) == 3
    assert tape.exchanges == [
        (b"req-1", b"resp-1"),
        (b"req-2", b"resp-2"),
        (b"req-3", b"resp-3"),
    ]
    assert tape.agent_name == "agent-a"


def test_finalize_marks_finalized_and_digest_matches_original(tmp_path):
    path = str(tmp_path / "ckpt.db")
    writer = CheckpointWriter(path, agent_name="agent-b")
    original = Tape(agent_name="agent-b")
    for req, resp in [(b"req-1", b"resp-1"), (b"req-2", b"resp-2")]:
        writer.append_exchange(req, resp)
        original.append_exchange(req, resp)

    writer.finalize(original)

    tape, was_finalized = recover_checkpoint(path)
    assert was_finalized is True
    assert tape.digest() == original.digest()


def test_recovered_nonfinalized_digest_matches_manual_build(tmp_path):
    path = str(tmp_path / "ckpt.db")
    writer = CheckpointWriter(path)
    pairs = [(b"a", b"1"), (b"b", b"2"), (b"c", b"3")]
    for req, resp in pairs:
        writer.append_exchange(req, resp)

    tape, was_finalized = recover_checkpoint(path)
    assert was_finalized is False

    manual = Tape()
    for req, resp in pairs:
        manual.append_exchange(req, resp)
    assert tape.digest() == manual.digest()


def test_recover_checkpoint_missing_file_raises(tmp_path):
    path = str(tmp_path / "does-not-exist.db")
    with pytest.raises(FileNotFoundError):
        recover_checkpoint(path)


def _sync_client(fake: ScriptedFakeLLM) -> "httpx2.Client":
    import anthropic

    return anthropic.Anthropic(
        api_key="sk-ant-fake",
        http_client=httpx2.Client(transport=fake),
        max_retries=0,
    )


def test_recorder_checkpoint_path_durable_before_exit(tmp_path):
    """Every create() call durably commits to the checkpoint file before the
    with-block exits — the crash-safety property under test."""
    ckpt_path = str(tmp_path / "live.db")
    fake = ScriptedFakeLLM([TEXT_RESP, TEXT_RESP, TEXT_RESP])
    client = _sync_client(fake)

    seen_counts = []
    with Recorder(client, agent_name="ckpt-test", checkpoint_path=ckpt_path) as rec:
        for _ in range(3):
            rec.client.messages.create(
                model="claude-sonnet-4-6",
                max_tokens=100,
                messages=[{"role": "user", "content": "hi"}],
            )
            mid_tape, mid_finalized = recover_checkpoint(ckpt_path)
            seen_counts.append((len(mid_tape.exchanges), mid_finalized))

    # After each create() call (before the with-block exits), the checkpoint
    # file already durably has that many exchanges and is not yet finalized.
    assert seen_counts == [(1, False), (2, False), (3, False)]

    # After clean __exit__, the checkpoint is finalized and matches the tape.
    final_tape, was_finalized = recover_checkpoint(ckpt_path)
    assert was_finalized is True
    assert final_tape.digest() == rec.tape.digest()


def test_recorder_without_checkpoint_path_is_unaffected(tmp_path):
    """checkpoint_path defaults to None: zero-kwarg call sites are unchanged."""
    fake = ScriptedFakeLLM([TEXT_RESP])
    client = _sync_client(fake)
    with Recorder(client, agent_name="no-ckpt") as rec:
        rec.client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=100,
            messages=[{"role": "user", "content": "hi"}],
        )
    assert len(rec.tape.exchanges) == 1


def _async_client(fake: AsyncScriptedFakeLLM) -> "httpx2.AsyncClient":
    import anthropic

    return anthropic.AsyncAnthropic(
        api_key="sk-ant-fake",
        http_client=httpx2.AsyncClient(transport=fake),
        max_retries=0,
    )


@pytest.mark.asyncio
async def test_async_recorder_checkpoint_path_durable_before_exit(tmp_path):
    ckpt_path = str(tmp_path / "async-live.db")
    fake = AsyncScriptedFakeLLM([TEXT_RESP, TEXT_RESP])
    client = _async_client(fake)

    async with AsyncRecorder(client, agent_name="async-ckpt", checkpoint_path=ckpt_path) as rec:
        await rec.client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=100,
            messages=[{"role": "user", "content": "hi"}],
        )
        mid_tape, mid_finalized = recover_checkpoint(ckpt_path)
        assert (len(mid_tape.exchanges), mid_finalized) == (1, False)

    final_tape, was_finalized = recover_checkpoint(ckpt_path)
    assert was_finalized is True
    assert final_tape.digest() == rec.tape.digest()


# ── resolve_confined_checkpoint_path / parse_checkpoint_dirs_env ────────────
# Security fix: `GET /api/checkpoint/tail?path=` used to take an unvalidated
# filesystem path on an unauthenticated GET and — via `open_sqlite`'s
# `PRAGMA journal_mode=WAL` plus the read helpers' `executescript` — WRITE to
# it. These are the confinement primitives that gate it (see server.py).


def test_resolve_confined_checkpoint_path_denies_by_default_no_allowlist(tmp_path):
    target = tmp_path / "ckpt.db"
    target.write_bytes(b"")
    with pytest.raises(CheckpointPathNotAllowedError, match="no checkpoint directories"):
        resolve_confined_checkpoint_path(str(target), [])


def test_resolve_confined_checkpoint_path_allows_path_inside_allowed_dir(tmp_path):
    allowed = tmp_path / "checkpoints"
    allowed.mkdir()
    target = allowed / "ckpt.db"
    target.write_bytes(b"")
    resolved = resolve_confined_checkpoint_path(str(target), [str(allowed)])
    assert resolved == os.path.realpath(str(target))


def test_resolve_confined_checkpoint_path_denies_path_outside_allowed_dir(tmp_path):
    allowed = tmp_path / "checkpoints"
    allowed.mkdir()
    third_party = tmp_path / "someone-elses.db"
    third_party.write_bytes(b"")
    with pytest.raises(CheckpointPathNotAllowedError, match="not inside an allowlisted"):
        resolve_confined_checkpoint_path(str(third_party), [str(allowed)])


def test_resolve_confined_checkpoint_path_denies_sibling_dir_with_shared_prefix(tmp_path):
    """`/tmp/checkpoints-evil` must not pass a naive `startswith('/tmp/checkpoints')`
    prefix check against allowed dir `/tmp/checkpoints`."""
    allowed = tmp_path / "checkpoints"
    allowed.mkdir()
    sibling = tmp_path / "checkpoints-evil"
    sibling.mkdir()
    target = sibling / "ckpt.db"
    target.write_bytes(b"")
    with pytest.raises(CheckpointPathNotAllowedError):
        resolve_confined_checkpoint_path(str(target), [str(allowed)])


def test_resolve_confined_checkpoint_path_blocks_symlink_escape(tmp_path):
    allowed = tmp_path / "checkpoints"
    allowed.mkdir()
    outside = tmp_path / "outside.db"
    outside.write_bytes(b"")
    link = allowed / "escape.db"
    link.symlink_to(outside)
    with pytest.raises(CheckpointPathNotAllowedError):
        resolve_confined_checkpoint_path(str(link), [str(allowed)])


def test_parse_checkpoint_dirs_env_unset_is_empty_default_deny():
    assert parse_checkpoint_dirs_env("") == []


def test_parse_checkpoint_dirs_env_parses_comma_separated_trimmed():
    assert parse_checkpoint_dirs_env(" /a/b , /c/d ,, ") == ["/a/b", "/c/d"]


# ── checkpoint.py: read_new_exchanges ────────────────────────────────────────


def test_read_new_exchanges_since_seq_zero_returns_all_rows_in_order(tmp_path):
    path = str(tmp_path / "ckpt.db")
    writer = CheckpointWriter(path, agent_name="agent-a")
    writer.append_exchange(b"req-1", b"resp-1")
    writer.append_exchange(b"req-2", b"resp-2")
    writer.append_exchange(b"req-3", b"resp-3")

    rows = read_new_exchanges(path, since_seq=0)
    assert [seq for seq, _req, _resp in rows] == [1, 2, 3]
    assert rows == [
        (1, b"req-1", b"resp-1"),
        (2, b"req-2", b"resp-2"),
        (3, b"req-3", b"resp-3"),
    ]


def test_read_new_exchanges_since_seq_filters_to_newer_rows_only(tmp_path):
    path = str(tmp_path / "ckpt.db")
    writer = CheckpointWriter(path)
    writer.append_exchange(b"req-1", b"resp-1")
    writer.append_exchange(b"req-2", b"resp-2")
    writer.append_exchange(b"req-3", b"resp-3")

    rows = read_new_exchanges(path, since_seq=1)
    assert [seq for seq, _req, _resp in rows] == [2, 3]
    assert rows == [(2, b"req-2", b"resp-2"), (3, b"req-3", b"resp-3")]


def test_read_new_exchanges_since_seq_default_is_zero(tmp_path):
    path = str(tmp_path / "ckpt.db")
    writer = CheckpointWriter(path)
    writer.append_exchange(b"req-1", b"resp-1")

    assert read_new_exchanges(path) == [(1, b"req-1", b"resp-1")]


def test_read_new_exchanges_missing_file_raises(tmp_path):
    path = str(tmp_path / "does-not-exist.db")
    with pytest.raises(FileNotFoundError):
        read_new_exchanges(path)


# ── checkpoint.py: checkpoint_status ─────────────────────────────────────────


def test_checkpoint_status_before_finalize(tmp_path):
    path = str(tmp_path / "ckpt.db")
    writer = CheckpointWriter(path, agent_name="agent-b")
    writer.append_exchange(b"req-1", b"resp-1")
    writer.append_exchange(b"req-2", b"resp-2")

    status = checkpoint_status(path)
    assert status["was_finalized"] is False
    assert status["agent_name"] == "agent-b"
    assert status["exchange_count"] == 2


def test_checkpoint_status_after_finalize(tmp_path):
    path = str(tmp_path / "ckpt.db")
    writer = CheckpointWriter(path, agent_name="agent-c")
    tape = Tape(agent_name="agent-c")
    for req, resp in [(b"req-1", b"resp-1"), (b"req-2", b"resp-2")]:
        writer.append_exchange(req, resp)
        tape.append_exchange(req, resp)
    writer.finalize(tape)

    status = checkpoint_status(path)
    assert status["was_finalized"] is True
    assert status["exchange_count"] == 2


def test_checkpoint_status_missing_file_raises(tmp_path):
    path = str(tmp_path / "does-not-exist.db")
    with pytest.raises(FileNotFoundError):
        checkpoint_status(path)


# ── content_redacted survives crash recovery ────────────────────────────────


@pytest.fixture
def _content_capture_off(monkeypatch):
    monkeypatch.delenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", raising=False)


def _crash_after_one_exchange(path, redactor):
    client = anthropic.Anthropic(
        api_key="sk-ant-fake",
        http_client=httpx2.Client(transport=ScriptedFakeLLM([TEXT_RESP])),
    )
    recorder = Recorder(client, redactor=redactor, checkpoint_path=path)
    with pytest.raises(KeyboardInterrupt), recorder as rec:
        rec.client.messages.create(**CALL)
        raise KeyboardInterrupt


@pytest.mark.usefixtures("_content_capture_off")
def test_recovered_checkpoint_keeps_content_redacted(tmp_path):
    path = str(tmp_path / "ckpt.db")
    _crash_after_one_exchange(path, with_content_redaction())
    tape, finalized = recover_checkpoint(path)
    assert finalized is False
    assert tape.content_redacted is True


async def _async_crash(path):
    client = anthropic.AsyncAnthropic(
        api_key="sk-ant-fake",
        http_client=httpx2.AsyncClient(transport=AsyncScriptedFakeLLM([TEXT_RESP])),
    )
    async with AsyncRecorder(
        client, redactor=with_content_redaction(), checkpoint_path=path
    ) as rec:
        await rec.client.messages.create(**CALL)
        raise KeyboardInterrupt


def test_async_recovered_checkpoint_keeps_content_redacted(tmp_path, monkeypatch):
    monkeypatch.delenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", raising=False)
    path = str(tmp_path / "ckpt.db")
    with pytest.raises(KeyboardInterrupt):
        asyncio.run(_async_crash(path))
    assert recover_checkpoint(path)[0].content_redacted is True


@pytest.mark.parametrize("redactor_factory", [safe_defaults, lambda: None])
def test_recovered_checkpoint_without_content_redaction_is_false(tmp_path, redactor_factory):
    path = str(tmp_path / "ckpt.db")
    _crash_after_one_exchange(path, redactor_factory())
    assert recover_checkpoint(path)[0].content_redacted is False


def test_checkpoint_without_the_flag_row_recovers_as_false(tmp_path):
    path = str(tmp_path / "ckpt.db")
    CheckpointWriter(path, content_redacted=True).append_exchange(b"q", b"r")
    con = sqlite3.connect(path)
    con.execute("DELETE FROM checkpoint_meta WHERE key='content_redacted'")
    con.commit()
    con.close()
    assert recover_checkpoint(path)[0].content_redacted is False


# ── a reused path never mixes runs ──────────────────────────────────────────


def _finished_run(path, *requests, **kwargs):
    writer = CheckpointWriter(path, **kwargs)
    tape = Tape()
    for request in requests:
        writer.append_exchange(request, b"r")
        tape.append_exchange(request, b"r")
    writer.finalize(tape)
    return tape


def test_a_crash_after_reusing_a_finalized_path_recovers_only_the_new_run(tmp_path):
    path = str(tmp_path / "ckpt.db")
    old = _finished_run(path, b"old1", b"old2")
    writer = CheckpointWriter(path)
    # The finished recording stays readable until the new run finalizes.
    assert Tape.load(path).digest() == old.digest()
    writer.append_exchange(b"new1", b"r")

    tape, finalized = recover_checkpoint(path)

    assert finalized is False
    assert tape.exchanges == [(b"new1", b"r")]


def test_reusing_an_unrecovered_checkpoint_path_is_refused(tmp_path):
    path = str(tmp_path / "ckpt.db")
    CheckpointWriter(path, agent_name="first").append_exchange(b"one", b"r")

    with pytest.raises(CheckpointInUseError, match="recover_checkpoint"):
        CheckpointWriter(path, agent_name="second")

    tape, finalized = recover_checkpoint(path)
    assert (tape.agent_name, tape.exchanges, finalized) == ("first", [(b"one", b"r")], False)


def test_a_run_that_recorded_nothing_can_be_reused(tmp_path):
    path = str(tmp_path / "ckpt.db")
    CheckpointWriter(path, agent_name="first")
    CheckpointWriter(path, agent_name="second").append_exchange(b"q", b"r")

    assert recover_checkpoint(path)[0].agent_name == "second"


def test_a_redacted_run_does_not_mark_the_next_one(tmp_path):
    path = str(tmp_path / "ckpt.db")
    _finished_run(path, b"q", content_redacted=True)
    CheckpointWriter(path).append_exchange(b"q2", b"r2")

    assert recover_checkpoint(path)[0].content_redacted is False


def test_a_superseded_writer_cannot_append_or_finalize(tmp_path):
    path = str(tmp_path / "ckpt.db")
    first = CheckpointWriter(path)
    second = CheckpointWriter(path)
    second.append_exchange(b"q", b"r")

    with pytest.raises(CheckpointInUseError):
        first.append_exchange(b"x", b"y")
    with pytest.raises(CheckpointInUseError):
        first.finalize(Tape())

    assert recover_checkpoint(path)[0].exchanges == [(b"q", b"r")]


def test_a_live_tail_position_stays_valid_after_reuse(tmp_path):
    path = str(tmp_path / "ckpt.db")
    _finished_run(path, b"a", b"b")
    last = read_new_exchanges(path)[-1][0]
    CheckpointWriter(path).append_exchange(b"c", b"d")

    assert [row[1:] for row in read_new_exchanges(path, since_seq=last)] == [(b"c", b"d")]


def test_async_recorder_refuses_an_unrecovered_path(tmp_path):
    path = str(tmp_path / "ckpt.db")
    CheckpointWriter(path).append_exchange(b"q", b"r")

    with pytest.raises(CheckpointInUseError):
        asyncio.run(_async_crash(path))


# ── arrival order survives a crash (identical concurrent requests) ───────────


class _ByArrival(httpx2.AsyncBaseTransport):
    def __init__(self, delays):
        self._delays, self._n = delays, 0

    async def handle_async_request(self, request):
        n = self._n
        self._n += 1
        await asyncio.sleep(self._delays[n])
        return httpx2.Response(200, content=f"sample-{n}".encode())


async def _three(transport):
    client = httpx2.AsyncClient(transport=transport)

    async def one():
        return (await client.post("http://x/v1", content=b"{}")).content

    return await asyncio.gather(one(), one(), one())


def _record_fan_out(path):
    writer = CheckpointWriter(path)
    tape = Tape()
    transport = AsyncTraceforkTransport(
        "record",
        tape,
        _ByArrival([0.06, 0.01, 0.03]),
        on_exchange=writer.append_exchange,
    )
    return asyncio.run(_three(transport))


def test_crash_recovered_duplicate_fan_out_replays_correctly(tmp_path):
    path = str(tmp_path / "ckpt.db")
    recorded = _record_fan_out(path)

    tape, was_finalized = recover_checkpoint(path)

    assert was_finalized is False
    assert asyncio.run(_three(AsyncTraceforkTransport("replay", tape))) == recorded


def test_checkpoint_file_without_the_arrival_column_still_opens(tmp_path):
    path = str(tmp_path / "ckpt.db")
    con = sqlite3.connect(path)
    con.executescript(
        "CREATE TABLE checkpoint_exchanges (seq INTEGER PRIMARY KEY AUTOINCREMENT,"
        " req BLOB NOT NULL, resp BLOB NOT NULL);"
        "CREATE TABLE checkpoint_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);"
        "INSERT INTO checkpoint_exchanges (req, resp) VALUES (x'61', x'62');"
    )
    con.commit()
    con.close()
    assert recover_checkpoint(path)[0].arrival_order == [None]

    # Marked finished but holding no saved tape: its rows are unrecovered.
    con = sqlite3.connect(path)
    con.execute("INSERT INTO checkpoint_meta VALUES ('was_finalized', '1')")
    con.commit()
    with pytest.raises(CheckpointInUseError):
        CheckpointWriter(path)
    con.execute("DELETE FROM checkpoint_meta")
    con.commit()
    con.close()

    # A finished file of that age can be reused: the writer adds the column.
    Tape(exchanges=[(b"a", b"b")]).save(path)
    con = sqlite3.connect(path)
    con.execute("INSERT INTO checkpoint_meta VALUES ('was_finalized', '1')")
    con.commit()
    con.close()
    CheckpointWriter(path).append_exchange(b"c", b"d")

    tape, _ = recover_checkpoint(path)
    assert tape.exchanges == [(b"c", b"d")]
    assert tape.arrival_order == [None]


def test_an_old_finalized_file_with_a_later_crashed_run_is_refused(tmp_path):
    """Files from before the `writer` key could mix a finished run with rows of a
    crashed one, which nothing has recovered."""
    path = str(tmp_path / "old.sqlite")
    writer = CheckpointWriter(path)
    writer.append_exchange(b"req", b"resp")
    tape = Tape(exchanges=[(b"req", b"resp")])
    writer.finalize(tape)
    con = sqlite3.connect(path)
    con.execute("DELETE FROM checkpoint_meta WHERE key = 'writer'")
    con.commit()
    CheckpointWriter(path).finalize(Tape())  # nothing extra: reusable

    writer = CheckpointWriter(path)
    writer.append_exchange(b"req", b"resp")
    writer.finalize(tape)
    con.execute("DELETE FROM checkpoint_meta WHERE key = 'writer'")
    con.execute(
        "INSERT INTO checkpoint_exchanges (req, resp) SELECT req, resp FROM checkpoint_exchanges"
    )
    con.commit()
    con.close()
    with pytest.raises(CheckpointInUseError):
        CheckpointWriter(path)


@pytest.mark.parametrize("cls", [Recorder, AsyncRecorder])
def test_a_refused_checkpoint_closes_the_recording_span(tmp_path, monkeypatch, cls):
    path = str(tmp_path / "used.sqlite")
    CheckpointWriter(path).append_exchange(b"req", b"resp")
    open_spans = []

    @contextlib.contextmanager
    def span(name, **_kwargs):
        open_spans.append(name)
        try:
            yield
        finally:
            open_spans.remove(name)

    monkeypatch.setattr("tracefork.recorder.traced_span", span)
    sdk = anthropic.Anthropic if cls is Recorder else anthropic.AsyncAnthropic
    recorder = cls(sdk(api_key="sk-fake"), checkpoint_path=path)
    with pytest.raises(CheckpointInUseError):
        if cls is Recorder:
            recorder.__enter__()
        else:
            asyncio.run(recorder.__aenter__())
    assert open_spans == []


def test_request_method_and_url_survive_a_crash(tmp_path):
    path = str(tmp_path / "ckpt.db")
    writer = CheckpointWriter(path)
    tape = Tape()
    tape.append_exchange(b"req", b"resp", request_method="GET", request_url="http://host/v1/models")
    writer.mark_tape(tape)
    writer.append_exchange(b"req", b"resp")

    recovered, was_finalized = recover_checkpoint(path)
    assert was_finalized is False
    assert recovered.request_methods == ["GET"]
    assert recovered.request_urls == ["http://host/v1/models"]


def test_checkpoint_file_without_the_request_columns_still_opens_and_writes(tmp_path):
    path = str(tmp_path / "old.db")
    con = sqlite3.connect(path)
    con.executescript(
        "CREATE TABLE checkpoint_exchanges (seq INTEGER PRIMARY KEY AUTOINCREMENT, "
        "req BLOB NOT NULL, resp BLOB NOT NULL, arrival INTEGER);"
        "CREATE TABLE checkpoint_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);"
        "INSERT INTO checkpoint_exchanges (req, resp) VALUES (x'01', x'02');"
    )
    con.commit()
    con.close()

    tape, _ = recover_checkpoint(path)
    assert tape.request_methods == [""]
    assert tape.request_urls == [""]

    con = sqlite3.connect(path)
    con.execute("DELETE FROM checkpoint_exchanges")
    con.commit()
    con.close()
    writer = CheckpointWriter(path)
    writer.append_exchange(b"a", b"b")
    assert recover_checkpoint(path)[0].exchanges == [(b"a", b"b")]


def test_response_metadata_survives_a_crash(tmp_path):
    path = str(tmp_path / "ckpt.db")
    writer, tape = CheckpointWriter(path), Tape()
    tape.append_exchange(
        b"q",
        b"r",
        response_status=429,
        response_content_type="text/plain",
        response_headers={"x-amzn-errortype": "Throttled"},
    )
    writer.mark_tape(tape)
    writer.append_exchange(b"q", b"r")
    writer.append_exchange(b"q2", b"r2")  # nothing marked: defaults

    recovered, _ = recover_checkpoint(path)

    assert recovered.response_status == [429, 200]
    assert recovered.response_content_type == ["text/plain", "application/json"]
    assert recovered.response_headers == [{"x-amzn-errortype": "Throttled"}, {}]
