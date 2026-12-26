"""Persisted branch metadata and the drift check it turns on (GitHub #68).
Every fork here that succeeds is at the last step, so none makes a live call."""

from __future__ import annotations

import base64

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from tests.test_fork_credentials import AGENT, _record, three_turn_agent
from tracefork.cli import app
from tracefork.fork import CoalitionSpec, ForkEngine, StepIntervention
from tracefork.query import QueryError, dispatch
from tracefork.server import app as fastapi_app
from tracefork.server import init_fork_allowlist, init_store
from tracefork.store import TapeStore
from tracefork.wire import make_text_response

runner = CliRunner()
GOOD_B64 = base64.b64encode(make_text_response("FAIL changed")).decode()


@pytest.fixture(autouse=True)
def _allowlist():
    init_fork_allowlist({"a": AGENT})
    yield
    init_fork_allowlist({})


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "store.db"
    store = TapeStore(str(path))
    store.save_tape(_record(), run_id="run1")
    store.close()
    init_store(str(path))
    return path


def _post(suffix: str, step: int = 2, b64: str = GOOD_B64, agent: str = "a", run: str = "run1"):
    return TestClient(fastapi_app, raise_server_exceptions=False).post(
        f"/api/run/{run}/fork{suffix}",
        json={"agent_name": agent, "step": step, "mutated_response_b64": b64, "confirm": True},
    )


def _branches(db) -> list:
    store = TapeStore(str(db))
    try:
        return store.list_branches("run1")
    finally:
        store.close()


# ── branch metadata is persisted ───────────────────────────────────────

FIELDS = (
    "branch_digest",
    "parent_tape_digest",
    "divergence_exchange_digest",
    "intervened_steps",
    "confinement_tier",
)


def _capture(monkeypatch, name: str) -> list:
    made: list = []
    real = getattr(ForkEngine, name)

    def wrapper(*args, **kwargs):
        made.append(real(*args, **kwargs))
        return made[-1]

    monkeypatch.setattr(ForkEngine, name, staticmethod(wrapper))
    return made


def _assert_stored(db, made: list) -> str:
    (branch,) = made
    (row,) = _branches(db)
    store = TapeStore(str(db))
    loaded = store.load_branch(row["branch_id"])
    store.close()
    assert {f: loaded[f] for f in FIELDS} == {f: getattr(branch, f) for f in FIELDS}
    return row["branch_id"]


def _response_file(tmp_path) -> str:
    path = tmp_path / "mutated.bytes"
    path.write_bytes(make_text_response("FAIL changed"))
    return str(path)


def _cli_fork(tmp_path, db, *extra):
    result = runner.invoke(
        app,
        ["fork", "run1", "--step", "2", "-r", _response_file(tmp_path), "-a", AGENT]
        + ["--store", str(db), *extra],
    )
    assert result.exit_code == 0, result.output


@pytest.mark.parametrize("confined", [False, True])
def test_cli_fork_persists_metadata(tmp_path, db, monkeypatch, confined):
    made = _capture(monkeypatch, "fork")
    _cli_fork(tmp_path, db, *(["--allowed-host", "x.invalid"] if confined else []))
    _assert_stored(db, made)


def test_cli_coalition_fork_persists_every_step(tmp_path, db, monkeypatch):
    made = _capture(monkeypatch, "fork_coalition")
    path = _response_file(tmp_path)
    result = runner.invoke(
        app,
        ["coalition-fork", "run1", "--intervene", f"1:{path}", "--intervene", f"2:{path}"]
        + ["-a", AGENT, "--store", str(db)],
    )
    assert result.exit_code == 0, result.output
    assert made[0].intervened_steps == (1, 2)
    _assert_stored(db, made)


def test_server_fork_persists_metadata(db, monkeypatch):
    made = _capture(monkeypatch, "fork")
    resp = _post("")
    assert resp.status_code == 200, resp.text
    assert _assert_stored(db, made) == resp.json()["branch_id"]


@pytest.fixture
def drifted(tmp_path, db) -> str:
    """A CLI-made branch whose parent tape is then overwritten."""
    _cli_fork(tmp_path, db)
    (row,) = _branches(db)
    other = _record()
    other.append_exchange(b"{}", b"{}")
    store = TapeStore(str(db))
    store.save_tape(other, run_id="run1", overwrite=True)
    store.close()
    return row["branch_id"]


def test_drifted_branch_is_409_on_the_server(db, drifted):
    resp = TestClient(fastapi_app).get(f"/api/branch/{drifted}")
    assert resp.status_code == 409, resp.text


@pytest.mark.parametrize(
    "args",
    [
        ("diff", "run1", "{b}"),
        ("converge", "{b}", "{b}"),
        ("conflicts", "run1", "{b}", "{b}"),
        ("settlement-diff", "run1", "{b}"),
        ("locate", "FAIL", "run1"),
        ("query", "--cmd", "diff run1 {b}"),
    ],
)
def test_drifted_branch_fails_cleanly_in_the_cli(db, drifted, args):
    argv = [a.format(b=drifted) for a in args]
    result = runner.invoke(app, [*argv, "--store", str(db)])
    assert isinstance(result.exception, SystemExit) or result.exception is None, result.exception
    assert "has drifted" in result.output
    if argv[0] != "query":
        assert result.exit_code == 1, result.output


def test_drifted_branch_is_a_query_error(db, drifted):
    store = TapeStore(str(db))
    try:
        with pytest.raises(QueryError, match="has drifted"):
            dispatch(store, f"diff run1 {drifted}")
    finally:
        store.close()


def test_a_legacy_branch_without_a_parent_digest_still_loads(db):
    spec = CoalitionSpec((StepIntervention(2, make_text_response("x")),))
    branch = ForkEngine.fork_coalition(_record(), spec, three_turn_agent)
    store = TapeStore(str(db))
    branch_id = store.save_branch(
        parent_run_id="run1", divergence_step=2, delta_tape=branch.delta_tape
    )
    other = _record()
    other.append_exchange(b"{}", b"{}")
    store.save_tape(other, run_id="run1", overwrite=True)
    assert store.load_branch(branch_id)["parent_tape_digest"] == ""
    store.close()
