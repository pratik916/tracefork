"""Damaged, foreign and missing tape or store files at the CLI: one line and
exit 1, and nothing created. Offline/$0."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest
import typer
from typer.testing import CliRunner

from tracefork.cli import app
from tracefork.store import TapeStore
from tracefork.tape import Tape

runner = CliRunner()
AGENT = "tracefork.validate:synthetic_agent"


@pytest.fixture(autouse=True)
def _no_server(monkeypatch):
    """A command that wrongly accepts a bad file must not bind a port."""
    monkeypatch.setattr("uvicorn.run", lambda *args, **kwargs: None)


def _tape() -> Tape:
    tape = Tape(agent_name="x" * 100)
    for i in range(50):
        tape.append_exchange(f"req-{i}".encode() * 100, f"resp-{i}".encode() * 100)
    return tape


def _other_app_db(path: Path, ddl: str = "CREATE TABLE theirs (x)") -> None:
    con = sqlite3.connect(path)
    con.execute(ddl)
    con.commit()
    con.close()


def _bad_file(kind: str, tmp_path: Path) -> Path:
    path = tmp_path / f"{kind}.db"
    if kind in ("truncated", "header-only"):
        store = TapeStore(str(tmp_path / "good.db"))
        store.save_tape(_tape(), run_id="run")
        store.close()
        data = (tmp_path / "good.db").read_bytes()
        path.write_bytes(data[: 200 if kind == "header-only" else len(data) // 2])
    elif kind == "garbage":
        path.write_bytes(b"not a database" * 100)
    elif kind == "empty":
        path.write_bytes(b"")
    elif kind == "other-app":
        _other_app_db(path)
    elif kind == "wrong-shape":
        _other_app_db(path, "CREATE TABLE tapes (something_else TEXT)")
    else:
        path.mkdir()
    return path


BAD_KINDS = [
    "truncated",
    "header-only",
    "garbage",
    "empty",
    "other-app",
    "wrong-shape",
    "directory",
]
COMMANDS = {
    "replay": ["replay", "{bad}", "-a", AGENT],
    "coverage": ["coverage", "{bad}"],
    "proxy-replay": ["proxy", "replay", "--tape", "{bad}"],
    "verify-store": ["verify", "--store", "{bad}"],
    "bundle-import": ["bundle-import", "{bad}", "--store", "{dest}"],
    "bundle-import-into": ["bundle-import", "{good}", "--store", "{bad}"],
    "serve": ["serve", "--store", "{bad}"],
    "fork": ["fork", "run", "--step", "0", "-r", "{resp}", "-a", AGENT, "--store", "{bad}"],
    "report": ["report", "run", "--store", "{bad}", "-o", "{dest}.html"],
    "branch-siblings": ["branch", "siblings", "run", "--store", "{bad}"],
    "session-show": ["session", "show", "s", "--store", "{bad}"],
    "query": ["query", "--store", "{bad}", "--cmd", "tree run"],
}


def _assert_one_line(result) -> None:
    assert result.exit_code == 1, (result.exit_code, result.output, result.exception)
    assert isinstance(result.exception, SystemExit), repr(result.exception)
    lines = result.stderr.strip().splitlines()
    assert len(lines) == 1, result.stderr
    assert "Traceback" not in result.output


def test_proxy_command_spelling_is_current():
    assert runner.invoke(app, ["proxy", "--help"]).exit_code == 0


@pytest.mark.parametrize("kind", BAD_KINDS)
@pytest.mark.parametrize("command", sorted(COMMANDS))
def test_bad_file_is_one_line(tmp_path, command, kind):
    bad = _bad_file(kind, tmp_path)
    resp = tmp_path / "resp.bytes"
    resp.write_bytes(b"{}")
    good = tmp_path / "bundle.db"
    TapeStore(str(good)).close()
    values = {
        "bad": str(bad),
        "good": str(good),
        "dest": str(tmp_path / "dest.db"),
        "resp": str(resp),
    }

    result = runner.invoke(app, [arg.format(**values) for arg in COMMANDS[command]])

    _assert_one_line(result)
    assert not (tmp_path / "dest.db").exists()


def _store_commands() -> list[list[str]]:
    """Every command path with a `--store` option, with dummy required values."""
    found: list[list[str]] = []

    def walk(command, path: list[str]) -> None:
        for name, child in sorted(getattr(command, "commands", {}).items()):
            walk(child, [*path, name])
        if not any("--store" in p.opts for p in command.params):
            return
        args = list(path)
        for param in command.params:
            if param.param_type_name == "argument":
                if param.required or param.name in ("run_id", "bundle_path"):
                    args += ["run"] * max(param.nargs, 1)
            elif param.required and "--store" not in param.opts:
                value = "0" if param.type.name in ("integer", "float") else "x"
                args += [param.opts[0], value]
        found.append(args)

    walk(typer.main.get_command(app), [])
    return found


#: `serve` works without a store (checkpoint tail only); `bundle-import` creates one.
MAY_CREATE = {"serve", "bundle-import"}


@pytest.mark.parametrize(
    "args", [a for a in _store_commands() if a[0] not in MAY_CREATE], ids=" ".join
)
def test_a_missing_store_is_not_created(tmp_path, args):
    db = tmp_path / "missing.db"

    result = runner.invoke(app, [*args, "--store", str(db)])

    assert result.exit_code != 0, result.output
    assert not db.exists()


@pytest.mark.parametrize("command", ["query", "prune", "branch siblings run"])
def test_another_apps_database_gains_no_tables(tmp_path, command):
    db = tmp_path / "theirs.db"
    _other_app_db(db)
    extra = ["--cmd", "tree run"] if command == "query" else []

    result = runner.invoke(app, [*command.split(), *extra, "--store", str(db)])

    _assert_one_line(result)
    con = sqlite3.connect(db)
    assert con.execute("SELECT name FROM sqlite_master").fetchall() == [("theirs",)]
    con.close()


def test_a_damaged_tape_row_is_one_line(tmp_path):
    db = tmp_path / "store.db"
    store = TapeStore(str(db))
    store.save_tape(_tape(), run_id="run")
    store.close()
    con = sqlite3.connect(db)
    con.execute("UPDATE tapes SET tape_bytes=x'00'")
    con.commit()
    con.close()

    for args in (["query", "--cmd", "state run 0"], ["prune", "--run-id", "run", "--dry-run"]):
        result = runner.invoke(app, [*args, "--store", str(db)])
        assert "Traceback" not in result.output
    _assert_one_line(runner.invoke(app, ["report", "run", "--store", str(db)]))


def test_replay_check_with_a_junk_fixture_is_one_line(tmp_path):
    (tmp_path / "junk.tape.sqlite").write_bytes(b"junk" * 100)
    (tmp_path / "manifest.json").write_text(
        json.dumps([{"name": "j", "tape": "junk.tape.sqlite", "agent": AGENT, "digest": ""}])
    )

    _assert_one_line(runner.invoke(app, ["replay", "--check", str(tmp_path)]))


def test_an_agents_own_sqlite_error_keeps_its_traceback(tmp_path, monkeypatch):
    path = tmp_path / "t.tape.sqlite"
    _tape().save(str(path))
    (tmp_path / "agent_with_a_bug.py").write_text(
        "import sqlite3\n\n"
        "def run(client):\n"
        "    sqlite3.connect(':memory:').execute('SELECT * FROM nothing')\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))

    result = runner.invoke(app, ["replay", str(path), "-a", "agent_with_a_bug:run"])

    assert isinstance(result.exception, sqlite3.OperationalError), repr(result.exception)


def test_an_unknown_run_id_error_lists_the_runs_there_are(tmp_path):
    from tracefork.store import TapeStore
    from tracefork.tape import Tape

    store = TapeStore(str(tmp_path / "s.db"))
    for i in range(7):
        store.save_tape(Tape(exchanges=[(b"q", str(i).encode())]), run_id=f"run{i}")
    store.close()
    args = ["report", "nope", "--store", str(tmp_path / "s.db"), "-o", str(tmp_path / "r.html")]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 1
    assert "it holds" in result.output and "2 more" in result.output
