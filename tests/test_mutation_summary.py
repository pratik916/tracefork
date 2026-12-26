"""Tests for scripts/mutation_summary.py, the offline summarizer of
`mutmut export-cicd-stats` (tracefork-bge.49), and for the wiring around it —
all offline, $0, pure local file parsing. Never invokes real mutmut.
"""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

import pytest
from scripts.mutation_summary import (
    MutationSummaryError,
    main,
    summarize_mutmut_stats,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

_COUNTS = (
    "killed",
    "survived",
    "total",
    "no_tests",
    "skipped",
    "suspicious",
    "timeout",
    "check_was_interrupted_by_user",
    "segfault",
)


def _write_stats(tmp_path: Path, **counts: int) -> Path:
    path = tmp_path / "mutmut-cicd-stats.json"
    path.write_text(json.dumps({**dict.fromkeys(_COUNTS, 0), **counts}), encoding="utf-8")
    return path


def test_summarize_reads_counts_and_derives_not_checked_and_score(tmp_path: Path) -> None:
    stats = _write_stats(
        tmp_path,
        total=20,
        killed=6,
        survived=2,
        no_tests=1,
        timeout=1,
        suspicious=1,
        segfault=1,
        skipped=3,
    )

    summary = summarize_mutmut_stats(stats)

    assert summary.killed == 6
    assert summary.not_checked == 5
    # killed / checked, where checked leaves out skipped and not-checked: 6 / 12.
    assert summary.score == pytest.approx(0.5)


@pytest.mark.parametrize(
    "counts",
    [{}, {"total": 40}, {"total": 4, "no_tests": 4}, {"total": 2, "skipped": 2}],
    ids=["nothing", "never-run", "no-tests-only", "skipped-only"],
)
def test_cli_exits_1_when_no_mutant_was_tested(tmp_path: Path, counts, capsys) -> None:
    assert main(["--stats", str(_write_stats(tmp_path, **counts))]) == 1
    assert "no mutant was tested" in capsys.readouterr().err


def test_cli_prints_every_count_and_exits_0_with_survivors(tmp_path: Path, capsys) -> None:
    stats = _write_stats(tmp_path, total=5, killed=1, survived=2, timeout=1)

    assert main(["--stats", str(stats)]) == 0
    out = capsys.readouterr().out
    for part in (
        "killed=1",
        "survived=2",
        "no tests=0",
        "timeout=1",
        "suspicious=0",
        "segfault=0",
        "not checked=1",
        "score=25.00%",
    ):
        assert part in out


@pytest.mark.parametrize(
    "content",
    [None, "{not json", "[]", '{"killed": 1}', json.dumps(dict.fromkeys(_COUNTS, "1"))],
    ids=["missing", "bad-json", "array", "missing-keys", "non-integer"],
)
def test_missing_or_malformed_stats_are_a_failure(tmp_path: Path, content, capsys) -> None:
    path = tmp_path / "mutmut-cicd-stats.json"
    if content is not None:
        path.write_text(content, encoding="utf-8")

    with pytest.raises(MutationSummaryError):
        summarize_mutmut_stats(path)
    assert main(["--stats", str(path)]) == 1


@pytest.mark.parametrize(("floor", "code"), [("0.5", 0), ("0.9", 1)])
def test_cli_fail_under(tmp_path: Path, floor: str, code: int) -> None:
    stats = _write_stats(tmp_path, total=2, killed=1, survived=1)

    assert main(["--stats", str(stats), "--fail-under", floor]) == code


def _mutmut_config() -> dict:
    data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    return data["tool"]["mutmut"]


def test_pyproject_mutates_the_four_named_modules_with_tests_that_exist() -> None:
    """Maintenance tripwire: a rename of a mutated module or a selected test
    file must update `[tool.mutmut]` in the same change."""
    config = _mutmut_config()
    assert set(config["only_mutate"]) == {
        f"src/tracefork/{m}.py" for m in ("transport", "tape", "matcher", "blame")
    }
    selected = config["pytest_add_cli_args_test_selection"]
    assert selected
    for path in [*config["only_mutate"], *selected]:
        assert (REPO_ROOT / path).is_file(), f"missing: {path}"


def test_mutmut_pin_is_exact_and_matches_the_lock() -> None:
    data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    lock = tomllib.loads((REPO_ROOT / "uv.lock").read_text(encoding="utf-8"))
    locked = next(p["version"] for p in lock["package"] if p["name"] == "mutmut")
    assert data["project"]["optional-dependencies"]["mutation"] == [f"mutmut=={locked}"]


@pytest.mark.parametrize("path", ["scripts/mutation.sh", ".github/workflows/mutation.yml"])
def test_mutation_wiring_hides_no_failure(path: str) -> None:
    lines = (REPO_ROOT / path).read_text(encoding="utf-8").splitlines()
    commands = "\n".join(line for line in lines if not line.lstrip().startswith("#"))
    for banned in ("|| true", "junitxml", "--use-coverage", "continue-on-error"):
        assert banned not in commands
