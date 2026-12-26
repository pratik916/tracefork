"""Orchestration session model tests (tracefork-bge.12): `sessions`/`spawn_edges`
persist the cross-agent spawn-lineage/delegation graph as its OWN schema,
distinct from `Tape.async_batches` (per-agent asyncio fan-out — unrelated).
`create_session`/`add_spawn_edge`/`session_tapes`/`spawn_children`/
`spawn_parent` mirror `save_tape`/`save_branch`'s BEGIN IMMEDIATE +
`self._write_lock` write discipline; `SessionStore` is a NEW, separate
runtime_checkable Protocol so `StorageBackend` itself stays unchanged. All
offline/$0."""

from __future__ import annotations

import sqlite3

import pytest
from typer.testing import CliRunner

from tracefork.cli import app
from tracefork.cross_tape_blame import session_topological_order
from tracefork.report_session import _session_to_data
from tracefork.session_chaos import session_sibling_chaos_order
from tracefork.session_cost import plan_session_fork
from tracefork.session_ops import session_deep_link_path
from tracefork.store import SessionStore, StorageBackend, TapeStore
from tracefork.tape import Tape

runner = CliRunner()


def _small_tape(tag: bytes = b"x") -> Tape:
    t = Tape(agent_name="w")
    t.append_exchange(b"req-" + tag, b"resp-" + tag)
    return t


# ── create_session / add_spawn_edge round-trip ──────────────────────────────


def test_create_session_and_add_spawn_edge_round_trip(tmp_path):
    store = TapeStore(str(tmp_path / "store.db"))
    try:
        store.save_tape(_small_tape(b"root"), run_id="root")
        store.save_tape(_small_tape(b"child"), run_id="child")

        session_id = store.create_session(root_run_id="root")
        session = store.get_session(session_id)
        assert session == {
            "session_id": session_id,
            "root_run_id": "root",
            "created_at": session["created_at"],
        }

        edge_id = store.add_spawn_edge(
            session_id=session_id,
            parent_run_id="root",
            child_run_id="child",
            spawn_reason="delegate",
        )
        assert isinstance(edge_id, str) and edge_id

        assert store.spawn_children("root") == ["child"]
        assert store.spawn_parent("child") == "root"
    finally:
        store.close()


# ── session_tapes BFS over a diamond spawn graph ────────────────────────────


def test_session_tapes_bfs_over_diamond_returns_all_reachable(tmp_path):
    store = TapeStore(str(tmp_path / "store.db"))
    try:
        for rid in ("root", "a", "b", "c"):
            store.save_tape(_small_tape(rid.encode()), run_id=rid)

        session_id = store.create_session(root_run_id="root")
        # Diamond: root -> a, root -> b, a -> c, b -> c.
        store.add_spawn_edge(session_id=session_id, parent_run_id="root", child_run_id="a")
        store.add_spawn_edge(session_id=session_id, parent_run_id="root", child_run_id="b")
        store.add_spawn_edge(session_id=session_id, parent_run_id="a", child_run_id="c")
        store.add_spawn_edge(session_id=session_id, parent_run_id="b", child_run_id="c")

        tapes = store.session_tapes(session_id)
        assert set(tapes) == {"root", "a", "b", "c"}
        assert len(tapes) == 4  # "c" reached via two paths, still deduplicated
    finally:
        store.close()


# ── spawn_parent / spawn_children on root and leaf tapes ────────────────────


def test_spawn_parent_and_children_correct_on_root_and_leaf(tmp_path):
    store = TapeStore(str(tmp_path / "store.db"))
    try:
        for rid in ("root", "mid", "leaf"):
            store.save_tape(_small_tape(rid.encode()), run_id=rid)

        session_id = store.create_session(root_run_id="root")
        store.add_spawn_edge(session_id=session_id, parent_run_id="root", child_run_id="mid")
        store.add_spawn_edge(session_id=session_id, parent_run_id="mid", child_run_id="leaf")

        # Root: has a child, no parent.
        assert store.spawn_children("root") == ["mid"]
        assert store.spawn_parent("root") is None

        # Leaf: has a parent, no children.
        assert store.spawn_children("leaf") == []
        assert store.spawn_parent("leaf") == "mid"
    finally:
        store.close()


# ── FK violation on an unknown child_run_id ─────────────────────────────────


def test_add_spawn_edge_fk_violation_on_unknown_child_run_id(tmp_path):
    store = TapeStore(str(tmp_path / "store.db"))
    try:
        store.save_tape(_small_tape(b"root"), run_id="root")
        session_id = store.create_session(root_run_id="root")

        with pytest.raises(sqlite3.IntegrityError):
            store.add_spawn_edge(
                session_id=session_id, parent_run_id="root", child_run_id="does-not-exist"
            )
    finally:
        store.close()


def test_create_session_fk_violation_on_unknown_root_run_id(tmp_path):
    store = TapeStore(str(tmp_path / "store.db"))
    try:
        with pytest.raises(sqlite3.IntegrityError):
            store.create_session(root_run_id="does-not-exist")
    finally:
        store.close()


# ── StorageBackend stays unchanged; SessionStore is a NEW, separate protocol ─


def test_storage_backend_unchanged_session_store_is_separate_protocol(tmp_path):
    store = TapeStore(str(tmp_path / "store.db"))
    try:
        assert isinstance(store, StorageBackend)
        assert isinstance(store, SessionStore)
        assert not hasattr(StorageBackend, "create_session")
        assert not hasattr(StorageBackend, "add_spawn_edge")
    finally:
        store.close()


# ── CLI: session create / spawn / show ───────────────────────────────────────


def test_cli_session_create_spawn_show_exit_codes(tmp_path):
    db = tmp_path / "store.db"
    store = TapeStore(str(db))
    try:
        store.save_tape(_small_tape(b"root"), run_id="root")
        store.save_tape(_small_tape(b"child"), run_id="child")
    finally:
        store.close()

    create_result = runner.invoke(app, ["session", "create", "root", "--store", str(db)])
    assert create_result.exit_code == 0, create_result.output
    session_id = None
    for line in create_result.output.splitlines():
        if "session_id" in line:
            session_id = line.split()[-1]
            break
    assert session_id

    spawn_result = runner.invoke(
        app,
        [
            "session",
            "spawn",
            session_id,
            "root",
            "child",
            "--reason",
            "delegated subtask",
            "--store",
            str(db),
        ],
    )
    assert spawn_result.exit_code == 0, spawn_result.output

    show_result = runner.invoke(app, ["session", "show", session_id, "--store", str(db)])
    assert show_result.exit_code == 0, show_result.output
    assert session_id in show_result.output
    assert "root" in show_result.output
    assert "child" in show_result.output


def test_cli_session_show_unknown_session_exits_nonzero(tmp_path):
    db = tmp_path / "store.db"
    TapeStore(str(db)).close()

    result = runner.invoke(app, ["session", "show", "no-such-session", "--store", str(db)])
    assert result.exit_code != 0


# ── server.py: GET /api/session/{session_id} ────────────────────────────────


def test_server_get_session_returns_json_and_404s_on_unknown_session(tmp_path):
    """The additive `/api/session/{id}` surface: 200 with root_run_id +
    reachable tapes on a known session, 404 (via the same KeyError -> 404
    pattern as `get_run`/`get_branch`) on an unknown one."""
    from fastapi.testclient import TestClient

    from tracefork.server import app as fastapi_app
    from tracefork.server import init_store

    db = tmp_path / "store.db"
    store = TapeStore(str(db))
    store.save_tape(_small_tape(b"root"), run_id="root")
    store.save_tape(_small_tape(b"child"), run_id="child")
    session_id = store.create_session(root_run_id="root")
    store.add_spawn_edge(session_id=session_id, parent_run_id="root", child_run_id="child")
    store.close()

    init_store(str(db))
    client = TestClient(fastapi_app)

    ok = client.get(f"/api/session/{session_id}")
    assert ok.status_code == 200
    body = ok.json()
    assert body["session_id"] == session_id
    assert body["root_run_id"] == "root"
    assert set(body["tapes"]) == {"root", "child"}

    missing = client.get("/api/session/does-not-exist")
    assert missing.status_code == 404


# ── creation timestamps and the oldest edge ──────────────────────────────────


def _store_with(tmp_path, *run_ids: str) -> tuple[TapeStore, str]:
    path = str(tmp_path / "store.db")
    store = TapeStore(path)
    for rid in run_ids:
        store.save_tape(_small_tape(rid.encode()), run_id=rid)
    return store, path


def test_sessions_and_edges_get_a_creation_time_unless_one_is_given(tmp_path):
    store, _ = _store_with(tmp_path, "root", "a", "b")
    try:
        sid = store.create_session(root_run_id="root")
        store.add_spawn_edge(session_id=sid, parent_run_id="root", child_run_id="a")
        store.add_spawn_edge(
            session_id=sid, parent_run_id="root", child_run_id="b", created_at="2020-01-01"
        )
        assert store.get_session(sid)["created_at"]
        stamps = {e["child_run_id"]: e["created_at"] for e in store.spawn_edges_for_session(sid)}
        assert stamps["a"] and stamps["b"] == "2020-01-01"
        kept = store.create_session(root_run_id="root", created_at="2020-01-02")
        assert store.get_session(kept)["created_at"] == "2020-01-02"
    finally:
        store.close()


@pytest.mark.parametrize("blank_timestamps", [False, True])
def test_spawn_parent_of_a_diamond_child_is_the_oldest_edge(tmp_path, blank_timestamps):
    for attempt in range(8):
        sub = tmp_path / str(attempt)
        sub.mkdir()
        store, path = _store_with(sub, "root", "a", "b", "c")
        try:
            args = ["session", "record", "root", "--store", path]
            for spec in ("root:b", "root:a", "b:c", "a:c"):
                args += ["--spawn", spec]
            assert runner.invoke(app, args).exit_code == 0
            sid = store._con.execute("SELECT session_id FROM sessions").fetchone()[0]
            if blank_timestamps:  # rows written before edges were timestamped
                store._con.execute("UPDATE spawn_edges SET created_at=''")

            def parents(store=store, sid=sid) -> tuple[str | None, str | None]:
                lanes = _session_to_data(store, sid)["lanes"]
                board = {lane["run_id"]: lane["spawn_parent"] for lane in lanes}
                return store.spawn_parent("c"), board["c"]

            assert parents() == ("b", "b")
            store.vacuum()
            assert parents() == ("b", "b")
        finally:
            store.close()


# ── duplicate edges ──────────────────────────────────────────────────────────


def test_duplicate_spawn_edges_are_stored_but_read_once(tmp_path):
    store, _ = _store_with(tmp_path, "c", "d", "e")
    try:
        sid = store.create_session(root_run_id="c")
        for _ in range(2):
            store.add_spawn_edge(session_id=sid, parent_run_id="c", child_run_id="d")

        assert store.session_spawn_children(sid, "c") == ["d"]
        assert store.spawn_children("c") == ["d"]
        assert len(store.spawn_edges_for_session(sid)) == 2
        lanes = _session_to_data(store, sid)["lanes"]
        assert lanes[0]["spawn_children"] == ["d"]
        assert session_sibling_chaos_order(store, sid, 1) == {}

        store.add_spawn_edge(session_id=sid, parent_run_id="c", child_run_id="e")
        assert sorted(session_sibling_chaos_order(store, sid, 1)["c"]) == ["d", "e"]
    finally:
        store.close()


def test_a_second_edge_can_supply_a_missing_spawn_step(tmp_path):
    store = TapeStore(str(tmp_path / "store.db"))
    try:
        root = Tape(agent_name="w")
        root.append_exchange(b"req-0", b"resp-0")
        root.append_exchange(b"req-1", b"resp-1")
        store.save_tape(root, run_id="root")
        store.save_tape(_small_tape(b"child"), run_id="child")
        sid = store.create_session(root_run_id="root")
        for step in (None, 0):
            store.add_spawn_edge(
                session_id=sid,
                parent_run_id="root",
                child_run_id="child",
                spawn_step_index=step,
            )
        order = [(r.run_id, r.step_index) for r in session_topological_order(store, sid)]
        assert order == [("root", 0), ("child", 0), ("root", 1)]
    finally:
        store.close()


# ── cycles and self-edges ────────────────────────────────────────────────────


def test_cycles_and_self_edges_visit_every_run_once(tmp_path):
    store, path = _store_with(tmp_path, "r", "a", "b")
    try:
        sid = store.create_session(root_run_id="r")
        for parent, child in ("rr", "ra", "ab", "br", "aa", "ba"):
            store.add_spawn_edge(
                session_id=sid,
                parent_run_id=parent,
                child_run_id=child,
                spawn_step_index=0,
            )
        assert store.session_tapes(sid) == ["r", "a", "b"]
        assert sorted(r.run_id for r in session_topological_order(store, sid)) == ["a", "b", "r"]
        plan = plan_session_fork(store, sid, "a", cost_per_fork_usd=1.0)
        assert sorted(plan.recompute_run_ids) == ["a", "b", "r"]
        assert set(session_sibling_chaos_order(store, sid, 1)) <= {"r", "a", "b"}
        assert [lane["run_id"] for lane in _session_to_data(store, sid)["lanes"]] == ["r", "a", "b"]
        board = str(tmp_path / "board.html")
        for verb in (["show"], ["board", "-o", board], ["cross-blame"]):
            result = runner.invoke(app, ["session", verb[0], sid, *verb[1:], "--store", path])
            assert result.exit_code == 0, result.output
    finally:
        store.close()


@pytest.mark.parametrize("step", ["99999999999999999999", "-99999999999999999999"])
def test_cli_session_spawn_rejects_a_step_sqlite_cannot_hold(tmp_path, step):
    store, db = _store_with(tmp_path, "a", "b")
    sid = store.create_session(root_run_id="a")
    store.close()
    result = CliRunner().invoke(
        app, ["session", "spawn", sid, "a", "b", "--store", db, "--spawn-step", step]
    )
    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)
    assert "out of range" in result.output


def test_the_session_deep_link_encodes_the_id():
    assert session_deep_link_path("a/b#1") == "/api/session/a%2Fb%231"
