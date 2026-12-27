"""A save that matches by digest but differs in metadata keeps the stored row and says so."""

from __future__ import annotations

import warnings

import pytest

from tracefork.bundle import export_bundle, import_bundle
from tracefork.store import TapeMetadataWarning, TapeStore
from tracefork.tape import Tape


def _tape(status: int = 200, url: str = "https://api.test/v1/messages") -> Tape:
    tape = Tape()
    tape.append_exchange(b"req", b"resp", request_url=url, response_status=status)
    return tape


@pytest.fixture
def store(tmp_path):
    return TapeStore(str(tmp_path / "store.db"))


def test_save_tape_warns_and_keeps_the_stored_tape(store):
    store.save_tape(_tape(), run_id="r")
    other = _tape(status=429, url="https://other.test/v1/messages")
    assert other.digest() == _tape().digest()
    with pytest.warns(TapeMetadataWarning, match="request_urls, response_status"):
        assert store.save_tape(other, run_id="r") == "r"
    assert store.load_tape("r").response_status == [200]


def test_save_branch_warns_on_tape_and_column_differences(store):
    store.save_tape(_tape(), run_id="r")
    save = {"parent_run_id": "r", "divergence_step": 0, "branch_id": "b"}
    store.save_branch(delta_tape=_tape(), mutation_desc="one", **save)
    with pytest.warns(TapeMetadataWarning, match="response_status, mutation_desc"):
        store.save_branch(delta_tape=_tape(status=429), mutation_desc="two", **save)
    assert store.load_branch("b")["mutation_desc"] == "one"


def test_equal_content_in_another_spelling_is_silent(store):
    store.save_tape(_tape(url=""), run_id="r")
    bare = Tape(exchanges=[(b"req", b"resp")])  # no witness logs at all
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        store.save_tape(bare, run_id="r")
        store.save_tape(_tape(url=""), run_id="r", created_at="2000-01-01")


def test_reimporting_a_bundle_is_silent(store, tmp_path):
    store.save_tape(_tape(status=429), run_id="r")
    store.save_branch(
        parent_run_id="r",
        divergence_step=0,
        delta_tape=_tape(),
        intervened_steps=(0,),
    )
    bundle = str(tmp_path / "bundle.db")
    export_bundle(store, "r", bundle)
    target = TapeStore(str(tmp_path / "target.db"))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        import_bundle(target, bundle)
        import_bundle(target, bundle)


def test_a_warning_turned_into_an_error_stays_that_error(tmp_path):
    store = TapeStore(str(tmp_path / "s.db"))
    tape = Tape(exchanges=[(b"q", b"r")])
    other = Tape(exchanges=[(b"q", b"r")], response_status=[429])
    store.save_tape(tape, run_id="r")
    store.save_branch(parent_run_id="r", divergence_step=0, delta_tape=tape, branch_id="b")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(TapeMetadataWarning):
            store.save_tape(other, run_id="r")
        with pytest.raises(TapeMetadataWarning):
            store.save_branch(parent_run_id="r", divergence_step=0, delta_tape=other, branch_id="b")
    store.save_tape(tape, run_id="r2")  # still usable
    store.close()
