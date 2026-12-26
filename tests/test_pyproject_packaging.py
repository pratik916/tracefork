"""Packaging-config regression tests over pyproject.toml's build targets.

Runs a REAL `uv build` (not a mock) and inspects the resulting wheel/sdist
contents directly -- these are config-only changes (no importable behavior),
so the build artifact itself is the thing under test. Session-scoped: one
build is shared by every test in this module, since `uv build` is the
expensive part and none of these tests mutate the artifacts they inspect.

See pyproject.toml's `[tool.hatch.build.targets.wheel]`/`[tool.hatch.build.
targets.sdist]` and CLAUDE.md's packaging invariants.
"""

from __future__ import annotations

import subprocess
import tarfile
import tomllib
import zipfile
from pathlib import Path

import pytest

from tests import uv_support
from tests.uv_support import require_uv_build

REPO_ROOT = Path(__file__).resolve().parent.parent
PYPROJECT_PATH = REPO_ROOT / "pyproject.toml"


@pytest.fixture(scope="module")
def built_dist(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Build both the wheel and the sdist into a scratch --out-dir."""
    require_uv_build()
    out_dir = tmp_path_factory.mktemp("dist")
    subprocess.run(
        ["uv", "build", "--out-dir", str(out_dir), "--clear"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return out_dir


def _wheel_path(dist_dir: Path) -> Path:
    matches = sorted(dist_dir.glob("tracefork-*.whl"))
    assert matches, f"no wheel found in {dist_dir}"
    return matches[0]


def _sdist_path(dist_dir: Path) -> Path:
    matches = sorted(dist_dir.glob("tracefork-*.tar.gz"))
    assert matches, f"no sdist found in {dist_dir}"
    return matches[0]


def test_wheel_does_not_ship_tracefork_spike(built_dist: Path):
    """src/tracefork_spike is the retired Spike 0 -- it must never install as
    a second top-level package (name-collision risk: its own Tape class is
    an incompatible type from tracefork.Tape). It stays runnable from a
    source checkout via pytest's `pythonpath = ["src", "."]` and uv's
    editable .pth, neither of which route through the wheel's packages list.
    """
    wheel = _wheel_path(built_dist)
    with zipfile.ZipFile(wheel) as zf:
        names = zf.namelist()
    spike_entries = [n for n in names if "tracefork_spike" in n]
    assert spike_entries == [], f"wheel must not contain tracefork_spike, found: {spike_entries}"


def test_wheel_still_ships_tracefork_package(built_dist: Path):
    """Sanity check the fix didn't also drop the real package."""
    wheel = _wheel_path(built_dist)
    with zipfile.ZipFile(wheel) as zf:
        names = zf.namelist()
    assert any(n.startswith("tracefork/__init__.py") for n in names)
    assert any(n.endswith("tracefork/web/report.html") for n in names)


def test_sdist_excludes_untracked_and_local_dev_scaffolding(built_dist: Path):
    """docs/shepherd-gap-analysis.md is deliberately untracked (the project's
    naming policy relies on it never landing in a shipped artifact); the
    default hatchling sdist sweeps by .gitignore pattern, not git-tracking
    status, and matched none before this fix. .hypothesis/ (pytest-cache
    noise) and .claude/ (private dev-tool hooks) must not ship either.
    """
    sdist = _sdist_path(built_dist)
    with tarfile.open(sdist, mode="r:gz") as tf:
        names = tf.getnames()
    offenders = [
        n for n in names if "shepherd-gap-analysis" in n or "/.hypothesis/" in n or "/.claude/" in n
    ]
    assert offenders == [], f"sdist must not contain these paths, found: {offenders[:10]}"


def test_sdist_still_contains_source_and_readme(built_dist: Path):
    """Sanity check the exclude allowlist didn't also swallow real content."""
    sdist = _sdist_path(built_dist)
    with tarfile.open(sdist, mode="r:gz") as tf:
        names = tf.getnames()
    assert any(n.endswith("src/tracefork/__init__.py") for n in names)
    assert any(n.endswith("README.md") for n in names)
    assert any(n.endswith("pyproject.toml") for n in names)


def test_sdist_has_explicit_include_allowlist_not_just_excludes():
    """tracefork-sis.44: the file-selection must be an explicit, reviewable
    INCLUDE allowlist -- not only an exclude denylist layered on hatchling's
    default "sweep the whole git-tracked tree" behavior. A non-empty
    `include` is what makes a future untracked stray file excluded BY
    CONSTRUCTION (it matches no listed pattern), rather than relying on
    someone remembering to extend .gitignore/exclude for it.
    """
    with PYPROJECT_PATH.open("rb") as f:
        sdist_config = tomllib.load(f)["tool"]["hatch"]["build"]["targets"]["sdist"]
    assert sdist_config.get("include"), (
        "[tool.hatch.build.targets.sdist] must declare a non-empty `include` allowlist"
    )
    # The prior denylist-only excludes (tracefork-sis.13) must still hold too --
    # belt AND suspenders, not either/or (see the pyproject.toml comment).
    assert sdist_config.get("exclude"), "the tracefork-sis.13 excludes must not be dropped"


def test_sdist_file_list_is_identical_across_two_consecutive_builds(
    tmp_path_factory: pytest.TempPathFactory,
):
    """The acceptance criterion this item exists to satisfy: two INDEPENDENT
    `uv build`s (not the shared `built_dist` fixture above) with no source
    changes between them must list identical files -- an explicit allowlist
    makes this a guarantee, not an accident of whatever happened to be
    gitignore-clean at build time.
    """
    require_uv_build()
    out_a = tmp_path_factory.mktemp("dist_repro_a")
    out_b = tmp_path_factory.mktemp("dist_repro_b")
    for out_dir in (out_a, out_b):
        subprocess.run(
            ["uv", "build", "--out-dir", str(out_dir), "--clear"],
            cwd=REPO_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
    with tarfile.open(_sdist_path(out_a), mode="r:gz") as tf:
        names_a = sorted(tf.getnames())
    with tarfile.open(_sdist_path(out_b), mode="r:gz") as tf:
        names_b = sorted(tf.getnames())
    assert names_a == names_b
    assert len(names_a) > 0


# --- the uv skip guard itself (tests/uv_support.py) -------------------------


def _fake_uv(monkeypatch: pytest.MonkeyPatch, version_output: str | None) -> None:
    """Make the guard see no uv (None) or one printing `version_output`."""
    path = None if version_output is None else "/fake/uv"
    monkeypatch.setattr(uv_support.shutil, "which", lambda name: path)
    monkeypatch.setattr(
        uv_support.subprocess,
        "run",
        lambda args, **kwargs: subprocess.CompletedProcess(args, 0, stdout=version_output),
    )


@pytest.mark.parametrize(
    "version_output",
    [None, "uv 0.8.4 (e176e1714 2025-07-30)", "uv 0.9.5 (d5f39331a 2025-10-21)", "garbage"],
)
def test_uv_guard_gives_a_reason_when_uv_is_unusable(
    monkeypatch: pytest.MonkeyPatch, version_output: str | None
):
    _fake_uv(monkeypatch, version_output)
    reason = uv_support.uv_build_skip_reason()
    assert reason is not None
    assert "0.9.6" in reason


@pytest.mark.parametrize(
    "version_output",
    ["uv 0.9.6", "uv 0.9.10", "uv 0.10.0", "uv 0.11.7+3 (9d177269e 2026-04-15)"],
)
def test_uv_guard_accepts_new_enough_uv(monkeypatch: pytest.MonkeyPatch, version_output: str):
    _fake_uv(monkeypatch, version_output)
    assert uv_support.uv_build_skip_reason() is None


def test_require_uv_build_skips_when_uv_is_absent(monkeypatch: pytest.MonkeyPatch):
    _fake_uv(monkeypatch, None)
    with pytest.raises(pytest.skip.Exception):
        require_uv_build()
