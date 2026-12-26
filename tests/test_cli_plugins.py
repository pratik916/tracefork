"""The CLI loads exactly the plugins `TRACEFORK_ALLOW_PLUGINS` names."""

from __future__ import annotations

import sys

import pytest
from typer.testing import CliRunner

from tracefork import adapters, tape
from tracefork.blame import ORACLE_REGISTRY
from tracefork.cli import app
from tracefork.matcher import MATCHER_REGISTRY
from tracefork.plugins import ALLOW_PLUGINS_ENV
from tracefork.providers import base as providers_base
from tracefork.store import TapeStore
from tracefork.tape import Tape

runner = CliRunner()

_REGISTRIES = (
    MATCHER_REGISTRY,
    ORACLE_REGISTRY,
    tape.SERIALIZER_REGISTRY,
    providers_base._REGISTRY,
    adapters.base._REGISTRY,
)
_MODULES = ("cliplug_good", "cliplug_boom", "cliplug_exit", "cliplug_ctor")

_SOURCES = {
    "cliplug_good": """
from tracefork.matcher import IdentityMatcher
class Matcher(IdentityMatcher):
    name = "good_matcher"
class Oracle:
    def __init__(self, *, success_re, failure_re): pass
class Named:
    name = "good_named"
""",
    "cliplug_boom": "raise RuntimeError('boom at\\nimport')\n",
    "cliplug_exit": "import sys\nsys.exit(0)\n",
    "cliplug_ctor": "class Matcher:\n    def __init__(self, required): pass\n",
}

_ENTRY_POINTS = """
[tracefork.matchers]
good_matcher = cliplug_good:Matcher
boom_matcher = cliplug_boom:Matcher
exit_matcher = cliplug_exit:Matcher
ctor_matcher = cliplug_ctor:Matcher
[tracefork.oracles]
good_oracle = cliplug_good:Oracle
[tracefork.providers]
good_named = cliplug_good:Named
[tracefork.serializers]
good_serializer = cliplug_good:Named
[tracefork.adapters]
good_adapter = cliplug_good:Named
"""


@pytest.fixture
def dist(tmp_path, monkeypatch):
    """An installed-looking distribution on `sys.path`; returns a function that
    rewrites its entry points."""
    root = tmp_path / "site"
    info = root / "cliplug-0.1.dist-info"
    info.mkdir(parents=True)
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: cliplug\nVersion: 0.1\n")
    for module, source in _SOURCES.items():
        (root / f"{module}.py").write_text(source)

    def install(entry_points: str = _ENTRY_POINTS) -> None:
        (info / "entry_points.txt").write_text(entry_points)

    install()
    monkeypatch.syspath_prepend(str(root))
    monkeypatch.delenv(ALLOW_PLUGINS_ENV, raising=False)
    saved = [(r, dict(r), set(r.loaded_entry_points)) for r in _REGISTRIES]
    yield install
    for registry, items, loaded in saved:
        registry.clear()
        registry.update(items)
        registry.loaded_entry_points = loaded
    for module in _MODULES:
        sys.modules.pop(module, None)


def _store(tmp_path):
    db = tmp_path / "store.db"
    store = TapeStore(str(db))
    store.save_tape(Tape(agent_name="t"), run_id="r1")
    store.create_session(root_run_id="r1", session_id="s1")
    store.close()
    return str(db)


def _commands(tmp_path) -> dict[str, list[str]]:
    tape_path = tmp_path / "t.tape.sqlite"
    Tape(agent_name="t").save(str(tape_path))
    db = _store(tmp_path)
    proxy = ["--tape", str(tape_path), "--matcher", "good_matcher"]
    return {
        "proxy replay": ["proxy", "replay", *proxy],
        "proxy record": ["proxy", "record", *proxy, "--upstream", "http://127.0.0.1:9"],
        "serve": ["serve", "--store", db],
        "session serve": ["session", "serve", "s1", "--store", db],
        "replay": ["replay", str(tape_path), "--agent", "no:agent", "--matcher", "good_matcher"],
        "eval run": ["eval", "run", str(tmp_path / "none"), "--agent", "no:agent"],
    }


@pytest.mark.parametrize(
    "command",
    ["proxy replay", "proxy record", "serve", "session serve", "replay", "eval run"],
)
def test_commands_load_the_allowlisted_plugin(dist, tmp_path, monkeypatch, command):
    monkeypatch.setattr("uvicorn.run", lambda *a, **k: None)
    monkeypatch.setenv(ALLOW_PLUGINS_ENV, "good_matcher")
    result = runner.invoke(app, _commands(tmp_path)[command])
    assert "good_matcher" in MATCHER_REGISTRY.loaded_entry_points, result.output
    assert "no request matcher registered" not in result.output
    if command.startswith(("proxy", "serve", "session")):
        assert result.exit_code == 0, result.output


def test_nothing_is_imported_without_the_variable(dist, tmp_path):
    result = runner.invoke(app, ["report", "r1", "--store", _store(tmp_path), "-o", "/dev/null"])
    assert result.exit_code == 0, result.output
    assert not [m for m in _MODULES if m in sys.modules]


def test_only_listed_entry_points_are_imported(dist, tmp_path, monkeypatch):
    monkeypatch.setenv(ALLOW_PLUGINS_ENV, "good_oracle")
    result = runner.invoke(app, ["coverage", "--help"])
    assert result.exit_code == 0, result.output
    # A name found in only one group is not missing from the others.
    assert ORACLE_REGISTRY["good_oracle"].__name__ == "Oracle"
    assert [m for m in _MODULES if m in sys.modules] == ["cliplug_good"]
    assert "good_matcher" not in MATCHER_REGISTRY


@pytest.mark.parametrize("name", ["not_installed", "boom_matcher", "ctor_matcher", "exit_matcher"])
def test_a_missing_or_broken_plugin_fails_clearly(dist, tmp_path, monkeypatch, name):
    monkeypatch.setenv(ALLOW_PLUGINS_ENV, name)
    result = runner.invoke(
        app, ["report", "r1", "--store", _store(tmp_path), "-o", str(tmp_path / "r.html")]
    )
    assert result.exit_code == 1, result.output
    assert isinstance(result.exception, SystemExit)
    lines = [line for line in result.stderr.splitlines() if line.strip()]
    assert len(lines) == 1 and name in lines[0], result.stderr


def test_version_still_works_with_a_broken_plugin(dist, monkeypatch):
    monkeypatch.setenv(ALLOW_PLUGINS_ENV, "not_installed")
    assert runner.invoke(app, ["--version"]).exit_code == 0


def test_star_loads_every_group(dist, monkeypatch):
    dist(_ENTRY_POINTS.replace("boom_", "#").replace("exit_", "#").replace("ctor_", "#"))
    monkeypatch.setenv(ALLOW_PLUGINS_ENV, "*")
    result = runner.invoke(app, ["coverage", "--help"])
    assert result.exit_code == 0, result.output
    for registry, name in zip(
        _REGISTRIES,
        ["good_matcher", "good_oracle", "good_serializer", "good_named", "good_adapter"],
        strict=True,
    ):
        assert name in registry.loaded_entry_points

    monkeypatch.setenv(ALLOW_PLUGINS_ENV, "*,not_installed")
    result = runner.invoke(app, ["coverage", "--help"])
    assert result.exit_code == 1
    assert "not_installed" in result.stderr
