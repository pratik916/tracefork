"""Pins the tracefork column of docs/comparison.md (examples/comparison).

Only the tracefork side runs here, against the scripted model on loopback. The other two
tools are third-party code that needs the network to fetch, so `examples/comparison/run.sh`
runs them by hand inside containers.
"""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import pytest

from tracefork import ReplayVerifier, Tape
from tracefork.tape import CorruptTapeError

_EXAMPLE = Path(__file__).resolve().parent.parent / "examples" / "comparison"


@pytest.fixture
def example(monkeypatch):
    # The scenario files import each other by bare name, as they do inside the container.
    monkeypatch.syspath_prepend(str(_EXAMPLE))
    for name in ("agent", "fake_model", "run_tracefork"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    yield importlib.import_module("run_tracefork")
    for name in ("agent", "fake_model", "run_tracefork"):
        sys.modules.pop(name, None)


@pytest.fixture
def recorded(example):
    with example.FakeModel() as model:
        answer, tape = example.record(model.url)
        assert (answer, len(tape.exchanges), model.calls) == ("REFUND DENIED", 3, 3)
        yield model, tape


def test_replay_is_bit_exact_without_model_calls(example, recorded):
    model, tape = recorded
    result = ReplayVerifier(tape, example.agent).verify()
    assert (result.bit_exact, result.matched, result.total) == (True, 3, 3)
    assert model.calls == 3


def test_drift_and_early_stop_are_reported(example, recorded):
    _, tape = recorded
    drifted = ReplayVerifier(tape, example.drifted_agent).verify()
    assert not drifted.bit_exact
    assert drifted.divergence.step_index == 1  # the second request
    stopped = ReplayVerifier(tape, example.early_stop_agent).verify()
    assert (stopped.bit_exact, stopped.matched, stopped.total) == (False, 2, 3)


def test_edit_that_leaves_the_hash_alone_fails_on_load(example, recorded, tmp_path):
    _, tape = recorded
    path = tmp_path / "run.db"
    tape.save(str(path))
    assert example.edit_blobs(path, b"30 days", b"90 days") == 1
    with pytest.raises(CorruptTapeError):
        Tape.load(str(path))


def test_rehashed_final_response_replays_and_only_the_digest_differs(example, recorded):
    """A stated limit: the hashes are not a signature."""
    _, tape = recorded
    forged = example.rehash(tape, 2, b"REFUND DENIED", b"REFUND APPROVED")
    assert ReplayVerifier(forged, example.agent).verify().bit_exact
    assert forged.digest() != tape.digest()


def test_fork_changes_the_outcome_with_one_new_call(example, recorded):
    model, tape = recorded
    branch = example.fork_step_two(tape, model.url)
    final = json.loads(branch.delta_tape.exchanges[-1][1])["content"][0]["text"]
    assert (branch.prefix_replayed, branch.tail_recorded, final) == (1, 1, "REFUND APPROVED")
    assert model.calls == 4


def test_blame_credits_step_two_and_not_step_one(example, recorded):
    model, tape = recorded
    report = example.blame(tape, model.url)
    by_step = {r.step_index: r for r in report.results}
    assert by_step[1].responsible and by_step[1].flip_rate == 1.0
    assert not by_step[0].responsible and by_step[0].flip_rate == 0.0
    assert model.calls == 3 + 30
