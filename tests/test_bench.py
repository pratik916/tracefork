"""`tracefork bench` / `tracefork.bench` tests — all offline, zero API keys."""

import json

from typer.testing import CliRunner

from tracefork.bench import KNOWN_LIMITATION_CASES, run_bench
from tracefork.cli import app

runner = CliRunner()


def test_run_bench_scores_eleven_cases():
    report = run_bench(k=3, m_samples=2)
    assert report.n_cases == 11
    assert len(report.cases) == 11


def test_run_bench_resolves_every_planted_case():
    report = run_bench(k=3, m_samples=2)
    assert [c.name for c in report.cases if not c.resolved] == []
    assert report.n_resolved == 11
    assert report.accuracy == 1.0
    assert report.unexpected_failures() == []


def test_an_unresolved_gate_case_is_reported_as_unexpected():
    """No case is excused any more: if the gate half stops being credited,
    `unexpected_failures()` must say so."""
    assert frozenset() == KNOWN_LIMITATION_CASES
    report = run_bench(k=3, m_samples=2)
    gate = next(c for c in report.cases if c.name == "gate_half_of_conjunction")
    gate.resolved = False
    assert report.unexpected_failures() == [gate]


def test_bench_report_is_a_plain_fixture_tally_not_a_wilson_ci():
    """The 11 cases are hand-authored fixtures, not a sample from a population --
    a binomial confidence interval implies a sampling process that doesn't exist
    here. `BenchReport` must report a plain N/M tally (already `n_resolved`/
    `n_cases`/`accuracy`) and must NOT carry Wilson-CI fields."""
    report = run_bench(k=3, m_samples=2)
    assert report.accuracy == report.n_resolved / report.n_cases
    assert not hasattr(report, "ci_lo")
    assert not hasattr(report, "ci_hi")


def test_bench_cites_the_who_and_when_anchor_without_claiming_it_was_run():
    report = run_bench(k=3, m_samples=2)
    assert report.who_and_when_anchor == 0.142


# ── CLI ──────────────────────────────────────────────────────────────────


def test_bench_cli_runs_offline_and_exits_zero(tmp_path):
    out = tmp_path / "bench_report.json"
    result = runner.invoke(app, ["bench", "--k", "2", "--m-samples", "1", "--output", str(out)])
    assert result.exit_code == 0, result.output
    assert "competing-fault discrimination" in result.output
    assert "LIMITATION" not in result.output
    assert "MISS" not in result.output

    data = json.loads(out.read_text())
    assert data["n_cases"] == 11
    assert data["n_resolved"] == 11
    assert all(c["resolved"] for c in data["cases"])
