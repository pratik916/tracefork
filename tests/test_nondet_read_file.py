"""nondet.py — direct class tests for the file channel (`read_file`),
mirroring tests/test_nondet.py's pattern for the random channel: record/
replay round-trip, kind- and path-mismatch divergence, size-cap enforcement,
DriftingNondet freshness, interleaving with the other four kinds, and
coverage.py's tally of the new "read_file" draw kind."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import random
import subprocess
import sys

import pytest

from tracefork.coverage import tape_draw_coverage
from tracefork.nondet import (
    DivergenceError,
    DriftingNondet,
    ReadFileTooLargeError,
    RecordingNondet,
    ReplayNondet,
)
from tracefork.tape import Tape

# ── Direct class tests ──────────────────────────────────────────────────────


def test_recording_nondet_read_file_logs_path_size_sha256_and_returns_real_bytes(
    tmp_path,
):
    p = tmp_path / "config.json"
    p.write_bytes(b'{"key": "value"}')

    nd = RecordingNondet()
    data = nd.read_file(str(p))

    assert data == b'{"key": "value"}'
    assert len(nd.draws) == 1
    kind, packed = nd.draws[0]
    assert kind == "read_file"
    envelope = json.loads(packed)
    assert envelope["path"] == str(p)
    assert envelope["size"] == len(data)
    assert envelope["sha256"] == hashlib.sha256(data).hexdigest()
    assert base64.b64decode(envelope["content_b64"]) == data


def test_read_file_record_replay_round_trip_is_exact(tmp_path):
    p = tmp_path / "state.bin"
    p.write_bytes(b"\x00\x01\xff\xfe binary content here")

    nd = RecordingNondet()
    recorded = nd.read_file(str(p))

    replay = ReplayNondet(nd.draws)
    replayed = replay.read_file(str(p))

    assert replayed == recorded
    assert replay.fully_consumed()


def test_read_file_replay_does_not_touch_filesystem(tmp_path, monkeypatch):
    p = tmp_path / "gone.txt"
    p.write_bytes(b"will be deleted before replay")

    nd = RecordingNondet()
    recorded = nd.read_file(str(p))

    p.unlink()  # prove replay never reads the real file again
    replay = ReplayNondet(nd.draws)
    assert replay.read_file(str(p)) == recorded


def test_replay_read_file_rejects_kind_mismatch():
    replay = ReplayNondet([("uuid", "deadbeef")])
    with pytest.raises(DivergenceError, match="read_file"):
        replay.read_file("/any/path")


def test_replay_read_file_exhausted_tape_raises():
    replay = ReplayNondet([])
    with pytest.raises(DivergenceError, match="exhausted"):
        replay.read_file("/any/path")


def test_replay_read_file_rejects_path_mismatch(tmp_path):
    """Only get_env and read_file take an argument, so replay must
    additionally assert the requested path matches the recorded one -- a
    stronger check than clock/uuid/random need."""
    p = tmp_path / "recorded.txt"
    p.write_bytes(b"content")

    nd = RecordingNondet()
    nd.read_file(str(p))

    replay = ReplayNondet(nd.draws)
    with pytest.raises(DivergenceError, match="other/path"):
        replay.read_file("/other/path")


def test_read_file_over_cap_raises_and_appends_nothing(tmp_path):
    p = tmp_path / "big.bin"
    p.write_bytes(b"x" * 100)

    nd = RecordingNondet(max_read_file_bytes=50)
    with pytest.raises(ReadFileTooLargeError, match=r"100.*50"):
        nd.read_file(str(p))
    assert nd.draws == []


def test_read_file_at_exactly_cap_succeeds(tmp_path):
    p = tmp_path / "exact.bin"
    p.write_bytes(b"x" * 50)

    nd = RecordingNondet(max_read_file_bytes=50)
    data = nd.read_file(str(p))
    assert data == b"x" * 50
    assert len(nd.draws) == 1


def test_drifting_nondet_read_file_reads_fresh_content(tmp_path):
    """DriftingNondet inherits RecordingNondet.read_file -- it must re-read
    the real file fresh, not replay a fixed/recorded one."""
    p = tmp_path / "drift.txt"
    p.write_bytes(b"recorded content")
    recorded = RecordingNondet().read_file(str(p))

    p.write_bytes(b"changed content")
    drifted = DriftingNondet().read_file(str(p))

    assert drifted != recorded
    assert drifted == b"changed content"


def test_interleaved_all_five_kinds_round_trip_in_order(tmp_path, monkeypatch):
    """All five draw kinds share one ordered log; replay must serve each
    kind back in the order it was recorded, regardless of interleaving."""
    p = tmp_path / "interleave.txt"
    p.write_bytes(b"file payload")
    monkeypatch.setenv("TF_RF_INTERLEAVE", "env_value")
    random.seed(1)

    nd = RecordingNondet()
    clock1 = nd.now_iso()
    rand1 = nd.random_float()
    uuid1 = nd.new_uuid_hex()
    env1 = nd.get_env("TF_RF_INTERLEAVE")
    file1 = nd.read_file(str(p))
    rand2 = nd.random_float()

    assert [k for k, _ in nd.draws] == [
        "clock",
        "random",
        "uuid",
        "env",
        "read_file",
        "random",
    ]

    replay = ReplayNondet(nd.draws)
    assert replay.now_iso() == clock1
    assert replay.random_float() == rand1
    assert replay.new_uuid_hex() == uuid1
    assert replay.get_env("TF_RF_INTERLEAVE") == env1
    assert replay.read_file(str(p)) == file1
    assert replay.random_float() == rand2
    assert replay.fully_consumed()


# ── redact_fn: read_file draws route through the Redactor too ──────────────


def test_read_file_without_redact_fn_is_untouched(tmp_path):
    """Default `redact_fn=None` is byte-identical to before this parameter
    existed."""
    p = tmp_path / "plain.txt"
    p.write_bytes(b"plain content")

    nd = RecordingNondet()
    data = nd.read_file(str(p))

    assert data == b"plain content"
    envelope = json.loads(nd.draws[0][1])
    assert base64.b64decode(envelope["content_b64"]) == b"plain content"
    assert envelope["sha256"] == hashlib.sha256(b"plain content").hexdigest()


def test_recording_nondet_read_file_applies_redact_fn_to_stored_envelope_only(tmp_path):
    """The live caller still gets the real bytes (recording must not lie
    about what's actually on disk); only the STORED envelope is transformed,
    and size/sha256 describe the redacted bytes so the envelope stays
    internally self-consistent."""
    p = tmp_path / "secret.txt"
    p.write_bytes(b"the secret is sk-ant-super-secret-value here")

    def redact_fn(data: bytes) -> bytes:
        return data.replace(b"sk-ant-super-secret-value", b"REDACTED")

    nd = RecordingNondet(redact_fn=redact_fn)
    data = nd.read_file(str(p))

    assert data == b"the secret is sk-ant-super-secret-value here"

    envelope = json.loads(nd.draws[0][1])
    stored = base64.b64decode(envelope["content_b64"])
    assert stored == b"the secret is REDACTED here"
    assert b"sk-ant-super-secret-value" not in stored
    assert envelope["sha256"] == hashlib.sha256(stored).hexdigest()
    assert envelope["size"] == len(stored)


def test_read_file_redaction_replays_the_placeholder_never_the_live_file(tmp_path):
    """Same replay-time trade-off as get_env: redaction is deterministic and
    replay-safe, but replay hands back the placeholder, never the live
    content -- it was never stored in the first place."""
    p = tmp_path / "secret2.txt"
    p.write_bytes(b"leak-me")

    nd = RecordingNondet(redact_fn=lambda d: b"REDACTED")
    nd.read_file(str(p))

    replay = ReplayNondet(nd.draws)
    assert replay.read_file(str(p)) == b"REDACTED"
    assert replay.fully_consumed()


def test_read_file_redact_fn_does_not_affect_the_size_cap_check(tmp_path):
    """The size-cap pre-check runs against the REAL file size (before any
    redaction), never the redacted/stored size -- redaction is a
    stored-bytes transform, not a cap-evasion mechanism."""
    p = tmp_path / "big.bin"
    p.write_bytes(b"x" * 100)

    nd = RecordingNondet(max_read_file_bytes=50, redact_fn=lambda d: b"")
    with pytest.raises(ReadFileTooLargeError, match=r"100.*50"):
        nd.read_file(str(p))
    assert nd.draws == []


# ── coverage.py: tape_draw_coverage tallies the new "read_file" kind ───────


def test_tape_draw_coverage_reports_nonzero_read_file_count():
    tape = Tape(
        draws=[
            ("read_file", json.dumps({"path": "a", "size": 1})),
            ("read_file", json.dumps({"path": "b", "size": 2})),
        ]
    )
    draw_counts, _concurrency, _guard = tape_draw_coverage(tape)
    assert draw_counts == {"read_file": 2}


def test_tape_draw_coverage_pre_existing_tape_has_no_zero_filled_read_file_entry():
    tape = Tape(draws=[("clock", "a"), ("uuid", "b"), ("random", "c")])
    draw_counts, _concurrency, _guard = tape_draw_coverage(tape)
    assert draw_counts == {"clock": 1, "uuid": 1, "random": 1}
    assert "read_file" not in draw_counts


# ── non-regular files and stale sizes: the read itself is bounded ───────────


def _read_in_subprocess(path: str) -> str:
    """Name of the exception `read_file(path)` raises. A subprocess with a
    timeout: an unbounded read or a blocking open would hang pytest."""
    code = (
        "import sys\n"
        "from tracefork.nondet import RecordingNondet\n"
        "n = RecordingNondet()\n"
        "try:\n"
        "    n.read_file(sys.argv[1])\n"
        "except Exception as exc:\n"
        "    print(type(exc).__name__, len(n.draws))\n"
        "else:\n"
        "    print('read', len(n.draws))\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code, path], capture_output=True, text=True, timeout=30
    )
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs POSIX FIFOs")
def test_read_file_refuses_a_fifo_without_waiting_for_a_writer(tmp_path):
    fifo = str(tmp_path / "fifo")
    os.mkfifo(fifo)

    assert _read_in_subprocess(fifo) == "ReadFileNotRegularError 0"


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs POSIX FIFOs")
def test_read_file_refuses_a_fifo_with_a_writer(tmp_path):
    fifo = str(tmp_path / "fifo")
    os.mkfifo(fifo)
    # Holding it open read-write keeps a writer present with data queued.
    fd = os.open(fifo, os.O_RDWR)
    try:
        os.write(fd, b"x" * 100)
        assert _read_in_subprocess(fifo) == "ReadFileNotRegularError 0"
    finally:
        os.close(fd)


@pytest.mark.skipif(os.devnull != "/dev/null", reason="needs a POSIX device")
def test_read_file_refuses_a_device():
    # Not /dev/zero: a regression would read memory full before the timeout.
    assert _read_in_subprocess(os.devnull) == "ReadFileNotRegularError 0"


def test_read_file_bounds_the_read_when_the_reported_size_is_stale(tmp_path, monkeypatch):
    path = tmp_path / "grows"
    path.write_bytes(b"x" * 100)
    real = os.fstat

    def small(fd):
        info = real(fd)
        return os.stat_result((*info[:6], 0, *info[7:10]))

    monkeypatch.setattr(os, "fstat", small)
    monkeypatch.setattr(os.path, "getsize", lambda _: 0)
    recorder = RecordingNondet(max_read_file_bytes=10)

    with pytest.raises(ReadFileTooLargeError):
        recorder.read_file(str(path))
    assert recorder.draws == []


def test_read_file_follows_a_symlink_and_still_rejects_a_directory(tmp_path):
    (tmp_path / "target").write_bytes(b"hello")
    link = tmp_path / "link"
    link.symlink_to(tmp_path / "target")
    recorder = RecordingNondet()

    assert recorder.read_file(str(link)) == b"hello"
    with pytest.raises(IsADirectoryError):
        recorder.read_file(str(tmp_path))
