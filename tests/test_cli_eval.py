"""`tracefork eval` CLI and exit codes. Offline, $0."""

from __future__ import annotations

import json

import httpx2
import pytest
from click import unstyle  # Typer styles usage errors on GitHub Actions
from typer.testing import CliRunner

from tests.fakes import ScriptedFakeLLM
from tests.test_evals import (
    FAILURE,
    ORACLE,
    SUCCESS,
    case_dict,
    make_dataset,
    record,
    recorded_tape,
    rewrite,
    two_step_agent,
)
from tracefork.blame import BlameReport, FlipRateResult
from tracefork.cli import app
from tracefork.store import TapeStore
from tracefork.wire import make_text_response

runner = CliRunner()
good_agent = two_step_agent


def good_transport(case_id, trial):
    return ScriptedFakeLLM([SUCCESS])


def bad_transport(case_id, trial):
    return ScriptedFakeLLM([FAILURE])


AGENT = "tests.test_cli_eval:good_agent"
GOOD = ["--transport", "tests.test_cli_eval:good_transport"]
BAD = ["--transport", "tests.test_cli_eval:bad_transport"]


def run_cli(dataset, *args, agent=AGENT):
    return runner.invoke(app, ["eval", "run", str(dataset), "--agent", agent, *args])


@pytest.fixture
def dataset(tmp_path):
    return make_dataset(tmp_path / "ds")


@pytest.mark.parametrize("args", [[], [*GOOD, "--live"]])
def test_mode_is_exactly_one(dataset, args):
    assert run_cli(dataset, *args).exit_code == 2


def test_report_only_and_output(dataset, tmp_path):
    out = tmp_path / "report.json"
    result = run_cli(dataset, *BAD, "--output", str(out))
    assert result.exit_code == 0, result.output
    assert "report only" in result.output
    assert json.loads(out.read_text())["cases"][0]["successes"] == 0


def test_threshold_exit_codes(tmp_path):
    cases = [case_dict(id=f"c{i}") for i in range(4)]
    dataset = make_dataset(tmp_path, *cases)
    assert run_cli(dataset, *GOOD, "--min-pass-rate", "0.5").exit_code == 0
    failed = run_cli(dataset, *BAD, "--min-pass-rate", "0.5")
    assert failed.exit_code == 1 and "is below" in failed.output
    impossible = run_cli(dataset, *GOOD, "--min-pass-rate", "0.99")
    assert impossible.exit_code == 3 and "sample too small" in impossible.output


def test_untrustworthy_case_is_inconclusive(dataset):
    result = run_cli(dataset, *GOOD, agent="tests.test_evals:_raises")
    assert result.exit_code == 3 and "too few valid trials" in result.output


def test_baseline_regression_and_mismatches(dataset, tmp_path):
    base = tmp_path / "base.json"
    assert run_cli(dataset, *GOOD, "--output", str(base)).exit_code == 0

    same = run_cli(dataset, *GOOD, "--baseline", str(base))
    assert same.exit_code == 0 and "no significant regression detected" in same.output
    worse = run_cli(dataset, *BAD, "--baseline", str(base))
    assert worse.exit_code == 1 and "significant regression" in worse.output

    k = run_cli(dataset, *GOOD, "--baseline", str(base), "--k", "6")
    assert k.exit_code == 1 and "baseline k differs" in k.output
    live = run_cli(dataset, "--live", "--baseline", str(base))
    assert live.exit_code == 1 and "baseline mode differs" in live.output
    rewrite(dataset, lambda d: d["cases"][0].__setitem__("start_step", 0))
    changed = run_cli(dataset, *GOOD, "--baseline", str(base))
    assert changed.exit_code == 1 and "fingerprint differs" in changed.output

    base.write_text('{"kind": "tracefork.eval-report", "format_version": 1}')
    bad = run_cli(dataset, *GOOD, "--baseline", str(base))
    assert bad.exit_code == 1 and "malformed" in bad.output


def test_bad_transport_spec_names_its_flag(dataset):
    result = run_cli(dataset, "--transport", "nocolon")
    assert result.exit_code == 1 and "invalid --transport" in result.output


def test_live_over_budget_and_missing_key(dataset, monkeypatch):
    def never(*a, **k):
        raise AssertionError("network transport constructed")

    monkeypatch.setattr(httpx2, "HTTPTransport", never)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    missing = run_cli(dataset, "--live")
    assert missing.exit_code == 1 and "ANTHROPIC_API_KEY" in missing.output
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-fake")
    over = run_cli(dataset, "--live", "--budget", "0")
    assert over.exit_code == 1 and "exceeds budget" in over.output


_calls: list[int] = []


def flaky_agent(client):
    _calls.append(1)
    if len(_calls) % 2 == 0:
        raise RuntimeError("crashed")
    return two_step_agent(client)


def test_partial_crashes_against_a_clean_baseline_fail_the_gate(dataset, tmp_path):
    base = tmp_path / "base.json"
    assert run_cli(dataset, *GOOD, "--k", "10", "--output", str(base)).exit_code == 0
    _calls.clear()
    args = [*GOOD, "--k", "10", "--baseline", str(base)]
    result = run_cli(dataset, *args, agent="tests.test_cli_eval:flaky_agent")
    assert result.exit_code == 1, result.output
    assert "significant regression" in result.output


def test_straddling_threshold_is_inconclusive(tmp_path):
    dataset = make_dataset(tmp_path, *[case_dict(id=f"c{i}") for i in range(4)])
    args = ["--transport", "tests.test_cli_eval:one_bad_transport", "--min-pass-rate", "0.5"]
    result = run_cli(dataset, *args)
    assert result.exit_code == 3 and "straddles" in result.output


def one_bad_transport(case_id, trial):
    return ScriptedFakeLLM([FAILURE if case_id == "c0" else SUCCESS])


def test_a_rejected_live_call_never_puts_the_key_in_the_report(dataset, tmp_path, monkeypatch):
    key = "sk-ant-secret-user-key"
    monkeypatch.setenv("ANTHROPIC_API_KEY", key)

    def refuse(request):
        echoed = {"error": {"type": "authentication_error", "message": f"bad key {key}"}}
        return httpx2.Response(401, json=echoed)

    monkeypatch.setattr(httpx2, "HTTPTransport", lambda: httpx2.MockTransport(refuse))
    out = tmp_path / "live.json"
    result = run_cli(dataset, "--live", "--output", str(out))
    assert result.exit_code == 3, result.output
    assert "AuthenticationError (HTTP 401)" in out.read_text()
    assert key not in out.read_text() + result.output


def test_live_accepts_an_auth_token(dataset, monkeypatch, fake_live):
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "token-1")
    result = run_cli(dataset, "--live")
    assert result.exit_code == 0, result.output
    assert len(fake_live) == 5


@pytest.fixture
def fake_live(monkeypatch):
    """A fake HTTP transport for --live; returns the transports constructed."""
    built: list[ScriptedFakeLLM] = []

    def transport():
        built.append(ScriptedFakeLLM([SUCCESS]))
        return built[-1]

    monkeypatch.setattr(httpx2, "HTTPTransport", transport)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-fake")
    return built


def test_live_run(dataset, tmp_path, fake_live):
    out = tmp_path / "live.json"
    result = run_cli(dataset, "--live", "--output", str(out))
    assert result.exit_code == 0, result.output
    assert "Eval estimate" in result.output
    report = json.loads(out.read_text())
    assert (report["mode"], report["cases_passed"]) == ("live", 1)
    assert report["spend_usd"] > 0
    assert [len(t.requests_received) for t in fake_live] == [1] * 5


@pytest.mark.parametrize("where", ["missing/report.json", "."])
def test_unwritable_output_stops_before_any_trial(dataset, tmp_path, fake_live, where):
    result = run_cli(dataset, "--live", "--output", str(tmp_path / where))
    assert result.exit_code == 2 and "--output" in unstyle(result.output)
    assert not fake_live


@pytest.mark.parametrize("budget", ["nan", "inf", "-1"])
def test_bad_budget_is_a_usage_error(dataset, fake_live, budget):
    result = run_cli(dataset, "--live", "--budget", budget)
    assert result.exit_code == 2 and "--budget" in unstyle(result.output)
    assert not fake_live


# ── propose ─────────────────────────────────────────────────────────────────


def seed_store(tmp_path, *, responsible=True, blame=True, tape=None):
    db = tmp_path / "store.db"
    store = TapeStore(str(db))
    store.save_tape(tape or recorded_tape(), run_id="run1")
    if blame:
        results = [
            FlipRateResult(
                step_index=i,
                flip_rate=rate,
                ci_lo=0.5,
                ci_hi=1.0,
                flips=5,
                trials=5,
                responsible=responsible,
            )
            for i, rate in enumerate([0.4, 1.0])
        ]
        store.save_blame_report("run1", BlameReport(results=results, k=5, total_forks=10))
    store.close()
    return db


def propose(db, dataset, *args):
    return runner.invoke(
        app, ["eval", "propose", "run1", "--store", str(db), "--dataset", str(dataset), *args]
    )


def test_end_to_end(tmp_path):
    db = seed_store(tmp_path)
    dataset = tmp_path / "ds"
    result = propose(db, dataset)
    assert result.exit_code == 0, result.output
    assert "secrets" in result.output
    case = json.loads((dataset / "dataset.json").read_text())["cases"][0]
    assert (case["status"], case["start_step"], case["recorded_verdict"]) == ("draft", 1, False)
    assert case["oracle"] == ORACLE
    assert case["provenance"]["method"] == "blame"

    skipped = run_cli(dataset, *GOOD)
    assert skipped.exit_code == 1 and "Skipping 1 draft" in skipped.output

    def confirm(document):
        document["cases"][0].update(status="confirmed", expected_behavior="ends in SUCCESS")

    rewrite(dataset, confirm)
    base = tmp_path / "base.json"
    assert run_cli(dataset, *GOOD, "--output", str(base)).exit_code == 0
    assert run_cli(dataset, *BAD, "--baseline", str(base)).exit_code == 1

    duplicate = propose(db, dataset)
    assert duplicate.exit_code == 1 and "already exists" in duplicate.output


def test_propose_without_blame(tmp_path):
    result = propose(seed_store(tmp_path, blame=False), tmp_path / "ds", "--step", "0")
    assert result.exit_code == 1 and "tracefork blame" in result.output


def test_propose_none_responsible_then_step_override(tmp_path):
    db = seed_store(tmp_path, responsible=False)
    dataset = tmp_path / "ds"
    refused = propose(db, dataset)
    assert refused.exit_code == 1 and "--step" in refused.output
    assert propose(db, dataset, "--step", "0").exit_code == 0
    case = json.loads((dataset / "dataset.json").read_text())["cases"][0]
    assert (case["start_step"], case["provenance"]["method"]) == (0, "manual")


def test_propose_refuses_ambiguous_and_warns_on_passing(tmp_path):
    db = seed_store(tmp_path)
    ambiguous = propose(db, tmp_path / "ds", "--failure-re", "NOPE")
    assert ambiguous.exit_code == 1 and "ambiguous" in ambiguous.output
    assert not (tmp_path / "ds").exists()

    passing_dir = tmp_path / "passing"
    passing_dir.mkdir()
    db = seed_store(passing_dir, tape=record([make_text_response("plan"), SUCCESS]))
    result = propose(db, passing_dir / "ds", "--input-json", '{"a": 1}')
    assert result.exit_code == 0 and "PASSES" in result.output
