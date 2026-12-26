"""Damaged and tampered tape files: blob hash checks, atomic `save`, thread
safety of the codec, and closing connections on a failed open. Offline/$0."""

from __future__ import annotations

import json
import sqlite3
import struct
import subprocess
import sys
import threading
from pathlib import Path

import pytest
import zstandard
from typer.testing import CliRunner

from tracefork.bundle import export_bundle, import_bundle
from tracefork.cli import app
from tracefork.constants import TAPE_MAGIC
from tracefork.fsck import store_fsck
from tracefork.store import TapeStore
from tracefork.tape import CorruptTapeError, Tape, open_sqlite, sha256_hex

ROOT = Path(__file__).resolve().parent.parent
BLOBS = {"request": b"request-body", "response": b"response-body", "tool": b"tool-response"}


def _tape(tag: str = "") -> Tape:
    tape = Tape(agent_name="a" + tag)
    tape.append_exchange(BLOBS["request"] + tag.encode(), BLOBS["response"] + tag.encode())
    tape.append_tool_exchange(b"tool-request" + tag.encode(), BLOBS["tool"] + tag.encode())
    return tape


def _forged() -> bytes:
    return zstandard.ZstdCompressor().compress(b"forged-body")


def _swap_blob(envelope: bytes, original: bytes) -> bytes:
    """`envelope` with the stored blob of `original` replaced, its key untouched."""
    start = len(TAPE_MAGIC) + 2
    (header_len,) = struct.unpack_from(">I", envelope, start)
    header = json.loads(envelope[start + 4 : start + 4 + header_len])
    off = start + 4 + header_len
    out = [envelope[:off]]
    for key in header["blob_hashes"]:
        (size,) = struct.unpack_from(">I", envelope, off)
        blob = envelope[off + 4 : off + 4 + size]
        off += 4 + size
        if key == sha256_hex(original):
            blob = _forged()
        out.append(struct.pack(">I", len(blob)) + blob)
    return b"".join(out)


def _update(db: Path, sql: str, params: tuple) -> None:
    con = sqlite3.connect(db)
    assert con.execute(sql, params).rowcount == 1
    con.commit()
    con.close()


# ── blob hash checks ────────────────────────────────────────────────────────


@pytest.mark.parametrize("which", sorted(BLOBS))
def test_tampered_blob_is_rejected_by_load(tmp_path, which):
    path = tmp_path / "t.tape.sqlite"
    _tape().save(str(path))
    _update(path, "UPDATE blobs SET data=? WHERE hash=?", (_forged(), sha256_hex(BLOBS[which])))

    with pytest.raises(CorruptTapeError, match="does not match its sha256"):
        Tape.load(str(path))


@pytest.mark.parametrize("which", sorted(BLOBS))
def test_tampered_blob_is_rejected_by_from_bytes(which):
    with pytest.raises(CorruptTapeError, match="does not match its sha256"):
        Tape.from_bytes(_swap_blob(_tape().to_bytes(), BLOBS[which]))


def test_tampered_store_rows_are_rejected_and_fail_fsck(tmp_path):
    db = tmp_path / "store.db"
    store = TapeStore(str(db))
    run_id = store.save_tape(_tape(), run_id="run")
    branch_id = store.save_branch(parent_run_id=run_id, divergence_step=0, delta_tape=_tape())
    store.close()
    bad = _swap_blob(_tape().to_bytes(), BLOBS["response"])
    _update(db, "UPDATE tapes SET tape_bytes=? WHERE run_id=?", (bad, run_id))
    _update(db, "UPDATE branches SET delta_tape_bytes=? WHERE branch_id=?", (bad, branch_id))

    store = TapeStore(str(db))
    try:
        with pytest.raises(CorruptTapeError):
            store.load_tape(run_id)
        with pytest.raises(CorruptTapeError):
            store.load_branch(branch_id)
        assert [r.passed for r in store_fsck(store).rows] == [False, False]
    finally:
        store.close()
    result = CliRunner().invoke(app, ["verify", "--store", str(db)])
    assert result.exit_code == 1
    assert "does not match its sha256" in result.output


def test_importing_a_tampered_bundle_writes_nothing(tmp_path):
    source = TapeStore(str(tmp_path / "src.db"))
    source.save_tape(_tape(), run_id="run")
    bundle = tmp_path / "bundle.db"
    export_bundle(source, "run", str(bundle))
    source.close()
    bad = _swap_blob(_tape().to_bytes(), BLOBS["response"])
    _update(bundle, "UPDATE tapes SET tape_bytes=? WHERE run_id=?", (bad, "run"))

    target = TapeStore(str(tmp_path / "dst.db"))
    try:
        with pytest.raises(CorruptTapeError):
            import_bundle(target, str(bundle))
        assert target.list_runs() == []
    finally:
        target.close()


def test_header_missing_a_key_is_a_corrupt_tape_not_a_key_error():
    header = json.dumps({"blob_hashes": []}).encode()
    data = TAPE_MAGIC + struct.pack(">HI", 8, len(header)) + header

    with pytest.raises(CorruptTapeError):
        Tape.from_bytes(data)


@pytest.mark.parametrize("version", [2, 3, 4, 5, 6, 7])
def test_older_envelope_versions_still_load_with_the_hash_check(version):
    # The container is the same from v2 on; older decoders ignore the newer keys.
    data = bytearray(_tape().to_bytes())
    struct.pack_into(">H", data, len(TAPE_MAGIC), version)

    assert Tape.from_bytes(bytes(data)).exchanges == _tape().exchanges


def test_committed_replay_fixtures_still_load():
    for path in sorted((ROOT / "experiments" / "replay_fixtures").glob("*.tape.sqlite")):
        assert Tape.load(str(path)).exchanges


# ── connections are closed on a failed open ─────────────────────────────────


@pytest.fixture
def closed(monkeypatch):
    """Every connection opened, mapped to whether it was closed."""
    state: dict[int, bool] = {}

    class Tracked(sqlite3.Connection):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            state[id(self)] = False

        def close(self):
            state[id(self)] = True
            super().close()

    real = sqlite3.connect
    monkeypatch.setattr(sqlite3, "connect", lambda *a, **k: real(*a, factory=Tracked, **k))
    return state


def test_open_sqlite_closes_the_connection_when_a_pragma_fails(tmp_path, closed):
    junk = tmp_path / "junk"
    junk.write_bytes(b"not a database" * 100)

    with pytest.raises(sqlite3.DatabaseError):
        open_sqlite(str(junk))

    assert list(closed.values()) == [True]


def test_tape_store_closes_the_connection_when_its_schema_setup_fails(tmp_path, closed):
    db = tmp_path / "other.db"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE branches (something_else TEXT)")
    con.commit()
    con.close()
    closed.clear()

    with pytest.raises(sqlite3.OperationalError):
        TapeStore(str(db))

    assert list(closed.values()) == [True]


# ── save is atomic ──────────────────────────────────────────────────────────


def test_a_failed_save_leaves_the_previous_tape(tmp_path):
    path = str(tmp_path / "t.tape.sqlite")
    good = _tape()
    good.save(path)
    bad = _tape("2")
    bad.draws = [("x", object())]

    with pytest.raises(sqlite3.Error):
        bad.save(path)

    assert Tape.load(path).digest() == good.digest()


def test_save_keeps_unrelated_tables(tmp_path):
    path = str(tmp_path / "t.tape.sqlite")
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE mine (x)")
    con.commit()
    con.close()

    _tape().save(path)
    _tape("2").save(path)

    con = sqlite3.connect(path)
    assert con.execute("SELECT COUNT(*) FROM mine").fetchone() == (0,)
    con.close()


def test_readers_see_only_whole_tapes_during_saves(tmp_path):
    path = str(tmp_path / "t.tape.sqlite")
    first, second = _tape("1"), _tape("2")
    valid = {first.digest(), second.digest()}
    first.save(path)
    stop = threading.Event()
    bad: list[str] = []

    def read() -> None:
        while not stop.is_set():
            try:
                if Tape.load(path).digest() not in valid:
                    bad.append("mixed")
            except Exception as exc:  # collected: an assert in a thread is lost
                bad.append(repr(exc))

    readers = [threading.Thread(target=read) for _ in range(3)]
    for reader in readers:
        reader.start()
    try:
        for _ in range(100):
            second.save(path)
            first.save(path)
    finally:
        stop.set()
        for reader in readers:
            reader.join()

    assert bad[:3] == []


_THREADED_CODEC = """
import os, threading
from tracefork.tape import Tape

tape = Tape()
for i in range(30):
    tape.append_exchange(str(i).encode() * 2000, os.urandom(300).hex().encode() * 30)
raw, digest = tape.to_bytes(), tape.digest()
failures = []

def work():
    for _ in range(150):
        try:
            assert Tape.from_bytes(raw).digest() == digest
            assert Tape.from_bytes(tape.to_bytes()).digest() == digest
        except Exception as exc:
            failures.append(repr(exc))

threads = [threading.Thread(target=work) for _ in range(4)]
for t in threads:
    t.start()
for t in threads:
    t.join()
assert not failures, failures[:3]
"""


def test_the_codec_is_safe_across_threads():
    # A subprocess: a shared zstd context segfaults rather than raising.
    done = subprocess.run(
        [sys.executable, "-c", _THREADED_CODEC], capture_output=True, text=True, timeout=300
    )
    assert done.returncode == 0, (done.returncode, done.stderr[-2000:])
