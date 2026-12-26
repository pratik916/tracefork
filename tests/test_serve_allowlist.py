"""`tracefork serve` honours the env-var allowlists as well as the flags (GitHub #69)."""

from __future__ import annotations

import pytest
import uvicorn
from typer.testing import CliRunner

from tracefork import server
from tracefork.cli import app
from tracefork.fork_allowlist import parse_allowlist_env

runner = CliRunner()


@pytest.fixture(autouse=True)
def served(monkeypatch):
    calls: list = []
    monkeypatch.setattr(uvicorn, "run", lambda *a, **k: calls.append(a))
    monkeypatch.delenv("TRACEFORK_FORK_AGENTS", raising=False)
    monkeypatch.delenv("TRACEFORK_CHECKPOINT_DIRS", raising=False)
    server.init_fork_allowlist({})
    server.init_checkpoint_dirs([])
    yield calls
    server.init_fork_allowlist({})
    server.init_checkpoint_dirs([])


def _serve(tmp_path, *args: str):
    return runner.invoke(app, ["serve", "--store", str(tmp_path / "store.db"), *args])


@pytest.mark.parametrize(
    ("env", "flags", "expected"),
    [
        ("a=m.sub:f, b=m:g,", [], {"a": "m.sub:f", "b": "m:g"}),
        (None, ["a=m:f"], {"a": "m:f"}),
        ("a=env:f,b=env:g", ["a=flag:f"], {"a": "flag:f", "b": "env:g"}),
        (None, [], {}),
    ],
)
def test_serve_merges_env_and_flag_allowlists(tmp_path, monkeypatch, served, env, flags, expected):
    if env is not None:
        monkeypatch.setenv("TRACEFORK_FORK_AGENTS", env)
    result = _serve(tmp_path, *[a for f in flags for a in ("--allow-fork-agent", f)])
    assert result.exit_code == 0, result.output
    assert server._fork_allowlist == expected
    assert len(served) == 1


BAD = ["noequals", "=m:f", "a=", "a=m", "a=:f", "a=m:", "a=m:f.g", "a=m-x:f", "a=.m:f"]


@pytest.mark.parametrize("entry", BAD)
@pytest.mark.parametrize("source", ["TRACEFORK_FORK_AGENTS", "--allow-fork-agent"])
def test_serve_rejects_a_malformed_entry(tmp_path, monkeypatch, served, source, entry):
    args: list[str] = []
    if source.startswith("--"):
        args = [source, entry]
    else:
        monkeypatch.setenv(source, f"ok=m:f,{entry}")
    result = _serve(tmp_path, *args)
    assert result.exit_code == 1, result.output
    assert source in result.output
    assert entry in result.output
    assert "name=module:fn" in result.output
    assert served == []


def test_parse_allowlist_env_raises_on_a_malformed_entry():
    with pytest.raises(ValueError, match="name=module:fn"):
        parse_allowlist_env("foo=pkg.mod:fn,bar")


def test_serve_reads_the_checkpoint_dirs_variable(tmp_path, monkeypatch):
    monkeypatch.setenv("TRACEFORK_CHECKPOINT_DIRS", "/env-dir")
    result = _serve(tmp_path, "--allow-checkpoint-dir", "/flag-dir")
    assert result.exit_code == 0, result.output
    assert server._checkpoint_dirs == ["/env-dir", "/flag-dir"]
