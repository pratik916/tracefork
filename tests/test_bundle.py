"""bundle.py tests: lossless tape+branch export/import (portable bundle,
tracefork-bge.16). A bundle is a second, smaller store.db — export copies
`tapes`/`branches` BLOB columns byte-for-byte (never Tape.from_bytes/to_bytes
round-tripped) and import goes through the CAS-guarded save_tape/save_branch
write path (never raw INSERT), so a genuine content collision on import is
caught, not silently clobbered. All offline/$0."""

from __future__ import annotations

import sqlite3

import pytest
from typer.testing import CliRunner

from tracefork.bundle import export_bundle, import_bundle
from tracefork.cli import app
from tracefork.replay import ReplayVerifier
from tracefork.store import ForkPointDriftError, TapeConflictError, TapeStore
from tracefork.tape import Tape
from tracefork.validate import _record_clean_tape, synthetic_agent


def _tape(tag: str = "x") -> Tape:
    t = Tape(agent_name=f"agent-{tag}")
    t.append_exchange(f"req-{tag}".encode(), f"resp-{tag}".encode())
    return t


def _seeded_store_with_branches(tmp_path) -> tuple[TapeStore, str, list[str]]:
    db = tmp_path / "store.db"
    store = TapeStore(str(db))
    run_id = store.save_tape(_tape("run"), run_id="run-a")
    branch_ids = [
        store.save_branch(
            parent_run_id=run_id,
            divergence_step=0,
            delta_tape=_tape("branch-1"),
            mutation_desc="mutation one",
        ),
        store.save_branch(
            parent_run_id=run_id,
            divergence_step=0,
            delta_tape=_tape("branch-2"),
            mutation_desc="mutation two",
        ),
    ]
    return store, run_id, branch_ids


def _raw_blob(db_path, table: str, id_col: str, id_val: str, blob_col: str) -> bytes:
    con = sqlite3.connect(str(db_path))
    try:
        row = con.execute(f"SELECT {blob_col} FROM {table} WHERE {id_col}=?", (id_val,)).fetchone()
        return bytes(row[0])
    finally:
        con.close()


def test_export_bundle_produces_a_store_a_plain_tapestore_can_open(tmp_path):
    store, run_id, branch_ids = _seeded_store_with_branches(tmp_path)
    try:
        bundle_path = tmp_path / "bundle.db"
        result = export_bundle(store, run_id, str(bundle_path))
        assert result.run_id == run_id
        assert sorted(result.branch_ids) == sorted(branch_ids)
    finally:
        store.close()

    assert bundle_path.exists()
    bundle = TapeStore(str(bundle_path))
    try:
        assert [r["run_id"] for r in bundle.list_runs()] == [run_id]
        bundle_branch_ids = {b["branch_id"] for b in bundle.list_branches(run_id)}
        assert bundle_branch_ids == set(branch_ids)
    finally:
        bundle.close()


def test_export_bundle_list_runs_and_branches_match_originals_digest_equal(tmp_path):
    store, run_id, branch_ids = _seeded_store_with_branches(tmp_path)
    try:
        original_tape_digest = store.load_tape(run_id).digest()
        original_branch_digests = {
            bid: store.load_branch(bid)["delta_tape"].digest() for bid in branch_ids
        }
        bundle_path = tmp_path / "bundle.db"
        export_bundle(store, run_id, str(bundle_path))
    finally:
        store.close()

    bundle = TapeStore(str(bundle_path))
    try:
        assert bundle.load_tape(run_id).digest() == original_tape_digest
        for bid, digest in original_branch_digests.items():
            assert bundle.load_branch(bid)["delta_tape"].digest() == digest
    finally:
        bundle.close()


def test_export_bundle_copies_raw_blob_bytes_verbatim_no_reencode(tmp_path):
    """The bundle's stored tape_bytes/delta_tape_bytes must be the exact same
    bytes as the source store's — a raw-byte compare, not just a digest
    compare, proving no decode/re-encode round trip happened on export."""
    store, run_id, branch_ids = _seeded_store_with_branches(tmp_path)
    source_db = tmp_path / "store.db"
    store.close()

    bundle_path = tmp_path / "bundle.db"
    store = TapeStore(str(source_db))
    try:
        export_bundle(store, run_id, str(bundle_path))
    finally:
        store.close()

    source_tape_bytes = _raw_blob(source_db, "tapes", "run_id", run_id, "tape_bytes")
    bundle_tape_bytes = _raw_blob(bundle_path, "tapes", "run_id", run_id, "tape_bytes")
    assert source_tape_bytes == bundle_tape_bytes

    for bid in branch_ids:
        source_bytes = _raw_blob(source_db, "branches", "branch_id", bid, "delta_tape_bytes")
        bundle_bytes = _raw_blob(bundle_path, "branches", "branch_id", bid, "delta_tape_bytes")
        assert source_bytes == bundle_bytes


def test_export_bundle_unknown_run_id_raises_key_error(tmp_path):
    store = TapeStore(str(tmp_path / "store.db"))
    try:
        with pytest.raises(KeyError):
            export_bundle(store, "does-not-exist", str(tmp_path / "bundle.db"))
    finally:
        store.close()


def test_import_bundle_into_fresh_store_recreates_identical_ids_byte_identical(tmp_path):
    store, run_id, branch_ids = _seeded_store_with_branches(tmp_path)
    bundle_path = tmp_path / "bundle.db"
    export_bundle(store, run_id, str(bundle_path))
    store.close()

    target_path = tmp_path / "target.db"
    target = TapeStore(str(target_path))
    try:
        result = import_bundle(target, str(bundle_path))
        assert result.run_ids == [run_id]
        assert sorted(result.branch_ids) == sorted(branch_ids)
    finally:
        target.close()

    bundle_tape_bytes = _raw_blob(bundle_path, "tapes", "run_id", run_id, "tape_bytes")
    target_tape_bytes = _raw_blob(target_path, "tapes", "run_id", run_id, "tape_bytes")
    assert bundle_tape_bytes == target_tape_bytes

    for bid in branch_ids:
        bundle_bytes = _raw_blob(bundle_path, "branches", "branch_id", bid, "delta_tape_bytes")
        target_bytes = _raw_blob(target_path, "branches", "branch_id", bid, "delta_tape_bytes")
        assert bundle_bytes == target_bytes


def test_import_bundle_same_run_id_identical_content_is_idempotent(tmp_path):
    store, run_id, branch_ids = _seeded_store_with_branches(tmp_path)
    bundle_path = tmp_path / "bundle.db"
    export_bundle(store, run_id, str(bundle_path))

    # Import into the SAME store that already has this exact run_id/branches.
    result = import_bundle(store, str(bundle_path))
    store.close()

    assert result.run_ids == [run_id]
    assert sorted(result.branch_ids) == sorted(branch_ids)


def test_import_bundle_same_run_id_different_content_raises_conflict(tmp_path):
    store, run_id, _branch_ids = _seeded_store_with_branches(tmp_path)
    bundle_path = tmp_path / "bundle.db"
    export_bundle(store, run_id, str(bundle_path))
    store.close()

    # A second store that already has run_id but with DIFFERENT content.
    target_path = tmp_path / "target.db"
    target = TapeStore(str(target_path))
    try:
        target.save_tape(_tape("conflicting-content"), run_id=run_id)
        with pytest.raises(TapeConflictError):
            import_bundle(target, str(bundle_path))
    finally:
        target.close()


def test_bundle_round_trip_then_replay_verifier_is_bit_exact(tmp_path):
    """export then import into a brand-new store, then ReplayVerifier against
    the imported tape -> bit_exact=True."""
    store = TapeStore(str(tmp_path / "store.db"))
    run_id = store.save_tape(_record_clean_tape(), run_id="clean-run")

    bundle_path = tmp_path / "bundle.db"
    export_bundle(store, run_id, str(bundle_path))
    store.close()

    target = TapeStore(str(tmp_path / "target.db"))
    try:
        import_bundle(target, str(bundle_path))
        imported_tape = target.load_tape(run_id)
    finally:
        target.close()

    result = ReplayVerifier(imported_tape, synthetic_agent).verify()
    assert result.bit_exact is True


_BRANCH_METADATA = {
    "branch_digest": "b" * 64,
    "divergence_exchange_digest": "d" * 64,
    "intervened_steps": (0, 2),
    "confinement_tier": "declared",
}


def _store_with_metadata_branch(tmp_path) -> tuple[TapeStore, str, str, dict]:
    store = TapeStore(str(tmp_path / "store.db"))
    parent = _tape("run")
    run_id = store.save_tape(parent, run_id="run-a")
    metadata = {**_BRANCH_METADATA, "parent_tape_digest": parent.digest()}
    branch_id = store.save_branch(
        parent_run_id=run_id, divergence_step=0, delta_tape=_tape("branch"), **metadata
    )
    return store, run_id, branch_id, metadata


def test_bundle_round_trip_preserves_all_branch_metadata(tmp_path):
    store, run_id, branch_id, metadata = _store_with_metadata_branch(tmp_path)
    bundle_path = tmp_path / "bundle.db"
    target = TapeStore(str(tmp_path / "target.db"))
    try:
        export_bundle(store, run_id, str(bundle_path))
        bundle = TapeStore(str(bundle_path))
        try:
            exported = bundle.load_branch(branch_id)
        finally:
            bundle.close()
        import_bundle(target, str(bundle_path))
        imported = target.load_branch(branch_id)
        found = target.find_branch_by_digest(metadata["branch_digest"])
    finally:
        store.close()
        target.close()

    assert {k: exported[k] for k in metadata} == metadata
    assert {k: imported[k] for k in metadata} == metadata
    assert found is not None and found["branch_id"] == branch_id


def test_import_bundle_with_drifted_fork_point_raises_and_writes_nothing(tmp_path):
    """The parent was overwritten after the fork: import must report the drift
    instead of accepting the branch, and must not leave a half-imported run."""
    store, run_id, _branch_id, _metadata = _store_with_metadata_branch(tmp_path)
    bundle_path = tmp_path / "bundle.db"
    target = TapeStore(str(tmp_path / "target.db"))
    try:
        store.save_tape(_tape("rewritten"), run_id=run_id, overwrite=True)
        export_bundle(store, run_id, str(bundle_path))
        with pytest.raises(ForkPointDriftError):
            import_bundle(target, str(bundle_path))
        assert target.list_runs() == []
    finally:
        store.close()
        target.close()


def test_bundle_import_cli_reports_drift_cleanly(tmp_path):
    store, run_id, _branch_id, _metadata = _store_with_metadata_branch(tmp_path)
    bundle_path = tmp_path / "bundle.db"
    try:
        store.save_tape(_tape("rewritten"), run_id=run_id, overwrite=True)
        export_bundle(store, run_id, str(bundle_path))
    finally:
        store.close()

    result = CliRunner().invoke(
        app, ["bundle-import", str(bundle_path), "--store", str(tmp_path / "target.db")]
    )
    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)
    assert "drifted" in result.output


# ── export never overwrites or half-writes an existing output ────────────────


def _cli_export(source, run_id, output):
    return CliRunner().invoke(
        app, ["bundle-export", run_id, "--store", str(source), "-o", str(output)]
    )


def _assert_refused(tmp_path, output) -> None:
    before = output.read_bytes()
    result = _cli_export(tmp_path / "store.db", "run-a", output)
    assert result.exit_code == 1, result.output
    assert isinstance(result.exception, SystemExit), result.exception
    assert str(output) in result.output
    assert output.read_bytes() == before


def _sql(db_path, statement: str) -> None:
    con = sqlite3.connect(str(db_path))
    try:
        con.execute(statement)
        con.commit()
    finally:
        con.close()


def test_export_refuses_a_store_with_the_same_run_id_and_other_content(tmp_path):
    _seeded_store_with_branches(tmp_path)[0].close()
    victim = tmp_path / "victim.db"
    store = TapeStore(str(victim))
    store.save_tape(_tape("victim"), run_id="run-a")
    digest = store.load_tape("run-a").digest()
    store.close()

    _assert_refused(tmp_path, victim)

    store = TapeStore(str(victim))
    try:
        assert store.load_tape("run-a").digest() == digest
    finally:
        store.close()


@pytest.mark.parametrize("case", ["other-run", "no-rows", "text-file"])
def test_export_refuses_unrelated_existing_files(tmp_path, case):
    _seeded_store_with_branches(tmp_path)[0].close()
    output = tmp_path / "output.db"
    if case == "text-file":
        output.write_text("important notes, not a database\n" * 200)
    else:
        store = TapeStore(str(output))
        if case == "other-run":
            store.save_tape(_tape("other"), run_id="other")
        store.close()

    _assert_refused(tmp_path, output)


@pytest.mark.parametrize(
    "statement",
    [
        "INSERT INTO tapes VALUES('extra', 'a', x'00', '')",
        "DELETE FROM branches WHERE mutation_desc='mutation two'",
        "UPDATE branches SET confinement_tier='x'",
        "INSERT INTO sessions VALUES('s', 'run-a', '')",
        "INSERT INTO causal_edges(edge_id, run_id, step_index, method, created_at) "
        "VALUES('e', 'run-a', 0, 'blame', '')",
    ],
    ids=["superset", "missing-branch", "branch-metadata", "session", "causal-edge"],
)
def test_export_refuses_a_bundle_that_is_not_exactly_this_one(tmp_path, statement):
    _seeded_store_with_branches(tmp_path)[0].close()
    output = tmp_path / "bundle.db"
    assert _cli_export(tmp_path / "store.db", "run-a", output).exit_code == 0
    _sql(output, statement)

    _assert_refused(tmp_path, output)


def test_repeating_an_identical_export_is_a_no_op(tmp_path):
    _seeded_store_with_branches(tmp_path)[0].close()
    output = tmp_path / "bundle.db"
    assert _cli_export(tmp_path / "store.db", "run-a", output).exit_code == 0
    before = output.read_bytes()

    again = _cli_export(tmp_path / "store.db", "run-a", output)
    target = TapeStore(str(tmp_path / "target.db"))
    import_bundle(target, str(output))
    target.close()
    after_import = _cli_export(tmp_path / "store.db", "run-a", output)

    assert again.exit_code == 0, again.output
    assert after_import.exit_code == 0, after_import.output
    assert output.read_bytes() == before


def test_export_leaves_only_the_bundle_file(tmp_path):
    _seeded_store_with_branches(tmp_path)[0].close()
    out_dir = tmp_path / "out"
    out_dir.mkdir()

    assert _cli_export(tmp_path / "store.db", "run-a", out_dir / "b.db").exit_code == 0

    assert [p.name for p in out_dir.iterdir()] == ["b.db"]


def test_export_fills_a_zero_byte_output_and_keeps_its_mode(tmp_path):
    _seeded_store_with_branches(tmp_path)[0].close()
    output = tmp_path / "bundle.db"
    output.touch()
    output.chmod(0o600)

    assert _cli_export(tmp_path / "store.db", "run-a", output).exit_code == 0

    assert output.stat().st_size > 0
    assert output.stat().st_mode & 0o777 == 0o600


@pytest.mark.parametrize("suffix", ["-wal", "-journal"])
def test_export_refuses_a_leftover_sqlite_sidecar(tmp_path, suffix):
    _seeded_store_with_branches(tmp_path)[0].close()
    output = tmp_path / "bundle.db"
    sidecar = tmp_path / f"bundle.db{suffix}"
    sidecar.write_bytes(b"leftover")

    result = _cli_export(tmp_path / "store.db", "run-a", output)

    assert result.exit_code == 1, result.output
    assert not output.exists()
    assert sidecar.read_bytes() == b"leftover"


@pytest.mark.parametrize("case", ["directory", "missing-parent"])
def test_export_to_an_unwritable_path_exits_one_without_a_traceback(tmp_path, case):
    _seeded_store_with_branches(tmp_path)[0].close()
    output = tmp_path if case == "directory" else tmp_path / "no" / "such" / "b.db"

    result = _cli_export(tmp_path / "store.db", "run-a", output)

    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit), result.exception
    assert str(output) in result.output
    assert not (tmp_path / "no").exists()


@pytest.mark.parametrize("zero_byte", [False, True], ids=["missing", "zero-byte"])
def test_failed_export_leaves_no_partial_file(tmp_path, monkeypatch, zero_byte):
    store, run_id, _ = _seeded_store_with_branches(tmp_path)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    output = out_dir / "bundle.db"
    if zero_byte:
        output.touch()

    def boom(self, row):
        raise RuntimeError("boom")

    monkeypatch.setattr(TapeStore, "install_raw_branch_row", boom)
    try:
        with pytest.raises(RuntimeError, match="boom"):
            export_bundle(store, run_id, str(output))
    finally:
        store.close()

    assert [(p.name, p.stat().st_size) for p in out_dir.iterdir()] == (
        [("bundle.db", 0)] if zero_byte else []
    )


def test_bundle_keeps_request_method_and_response_headers(tmp_path):
    store = TapeStore(str(tmp_path / "store.db"))
    tape = Tape()
    headers = {"x-amzn-errortype": "ThrottlingException"}
    tape.append_exchange(b"req", b"resp", request_method="POST", response_headers=headers)
    run_id = store.save_tape(tape, run_id="run-m")
    out = str(tmp_path / "bundle.db")
    export_bundle(store, run_id, out)
    target = TapeStore(str(tmp_path / "target.db"))
    import_bundle(target, out)

    loaded = target.load_tape(run_id)
    assert loaded.request_methods == ["POST"]
    assert loaded.response_headers == [headers]
