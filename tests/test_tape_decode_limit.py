"""Tape decoding is bounded: a small envelope cannot decode without limit."""

from __future__ import annotations

import struct

import pytest

from tracefork.bundle import export_bundle, import_bundle
from tracefork.checkpoint import CheckpointWriter, recover_checkpoint
from tracefork.constants import TAPE_FORMAT_VERSION, TAPE_MAGIC
from tracefork.store import TapeStore
from tracefork.tape import CorruptTapeError, Tape, TapeTooLargeError, sha256_hex

_ENV = "TRACEFORK_MAX_DECODED_TAPE_BYTES"


def _tape(*sizes: int) -> Tape:
    tape = Tape()
    for i, size in enumerate(sizes):
        tape.append_exchange(bytes([i]) * size, b"{}")
    return tape


def _envelope_declaring(size: int) -> bytes:
    """A version-9 envelope whose one zstd frame declares `size` decoded bytes."""
    # magic, descriptor (8-byte content size, single segment), size, empty last block
    frame = b"\x28\xb5\x2f\xfd" + b"\xe0" + struct.pack("<Q", size) + b"\x01\x00\x00"
    header = b'{"blob_hashes": ["' + sha256_hex(b"").encode() + b'"]}'
    prefix = TAPE_MAGIC + struct.pack(">HI", TAPE_FORMAT_VERSION, len(header))
    return prefix + header + struct.pack(">I", len(frame)) + frame


def test_default_limit_refuses_a_frame_declaring_terabytes():
    with pytest.raises(TapeTooLargeError, match=_ENV):
        Tape.from_bytes(_envelope_declaring(1 << 40))


def test_too_large_is_a_corrupt_tape_error():
    assert issubclass(TapeTooLargeError, CorruptTapeError)


def test_the_limit_counts_every_blob_together():
    data = _tape(600, 600).to_bytes()
    with pytest.raises(TapeTooLargeError):
        Tape.from_bytes(data, max_decoded_bytes=1000)
    assert Tape.from_bytes(data, max_decoded_bytes=1202).exchanges == _tape(600, 600).exchanges


def test_load_takes_the_same_limit(tmp_path):
    path = str(tmp_path / "t.sqlite")
    _tape(600, 600).save(path)
    with pytest.raises(TapeTooLargeError):
        Tape.load(path, max_decoded_bytes=1000)
    assert len(Tape.load(path, max_decoded_bytes=1202).exchanges) == 2


def test_the_environment_variable_reaches_every_loader(tmp_path, monkeypatch):
    path = str(tmp_path / "t.sqlite")
    _tape(5000).save(path)
    store = TapeStore(str(tmp_path / "store.db"))
    target = TapeStore(str(tmp_path / "target.db"))
    store.save_tape(_tape(5000), run_id="r")
    branch = store.save_branch(parent_run_id="r", divergence_step=0, delta_tape=_tape(5000))
    bundle = str(tmp_path / "bundle.db")
    export_bundle(store, "r", bundle)
    writer = CheckpointWriter(str(tmp_path / "ck.sqlite"))
    writer.finalize(_tape(5000))

    monkeypatch.setenv(_ENV, "100")
    loaders = [
        lambda: Tape.load(path),
        lambda: store.load_tape("r"),
        lambda: store.load_branch(branch),
        lambda: import_bundle(target, bundle),
        lambda: recover_checkpoint(str(tmp_path / "ck.sqlite")),
    ]
    for load in loaders:
        with pytest.raises(TapeTooLargeError):
            load()
    assert target.list_runs() == []

    monkeypatch.setenv(_ENV, "100000")
    for load in loaders:
        load()


def test_the_environment_variable_can_raise_the_default(monkeypatch):
    monkeypatch.setattr("tracefork.tape.MAX_DECODED_TAPE_BYTES", 100)
    data = _tape(5000).to_bytes()
    with pytest.raises(TapeTooLargeError):
        Tape.from_bytes(data)
    monkeypatch.setenv(_ENV, "100000")
    assert len(Tape.from_bytes(data).exchanges) == 1


@pytest.mark.parametrize("raw", ["lots", "0", "-1"])
def test_a_bad_limit_is_reported_as_itself_not_as_corruption(monkeypatch, raw):
    monkeypatch.setenv(_ENV, raw)
    with pytest.raises(ValueError, match=_ENV) as caught:
        Tape.from_bytes(_tape(1).to_bytes())
    assert not isinstance(caught.value, CorruptTapeError)
