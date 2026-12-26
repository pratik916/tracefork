"""`tracefork.evals`: dataset format, engine, statistics and budget. Offline, $0."""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
from pathlib import Path

import httpx2
import pytest
import zstandard as zstd

from tests.fakes import ScriptedFakeLLM, make_text_response
from tracefork import evals
from tracefork.blame import BudgetExceededError
from tracefork.tape import Tape
from tracefork.transport import TraceforkTransport

SUCCESS = make_text_response("SUCCESS done")
FAILURE = make_text_response("FAIL done")
REPO = Path(__file__).resolve().parents[1]
ORACLE = {"type": "string_match", "success_re": "SUCCESS", "failure_re": "FAIL"}


def _ask(client, content):
    reply = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=50,
        messages=[{"role": "user", "content": content}],
    )
    return reply.content[0].text


def two_step_agent(client, task="task"):
    first = _ask(client, task)
    return _ask(client, f"next after {first}")


def record(responses, agent=two_step_agent) -> Tape:
    tape = Tape()
    transport = TraceforkTransport("record", tape, ScriptedFakeLLM(responses))
    import anthropic

    agent(
        anthropic.Anthropic(
            api_key="sk-ant-test", http_client=httpx2.Client(transport=transport), max_retries=0
        )
    )
    return tape


def recorded_tape() -> Tape:
    return record([make_text_response("plan"), FAILURE])


def case_dict(**overrides):
    return {
        "id": "c1",
        "status": "confirmed",
        "start_step": 1,
        "expected_behavior": "succeeds",
        "oracle": ORACLE,
        "input": None,
        "recorded_verdict": False,
        "provenance": {"run_id": "r", "method": "manual"},
        **overrides,
    }


def make_dataset(path: Path, *cases, tape=None) -> Path:
    for case in cases or (case_dict(),):
        evals.add_case(path, case, tape or recorded_tape())
    return path


def rewrite(path: Path, change) -> None:
    target = path / "dataset.json"
    document = json.loads(target.read_text())
    change(document)
    target.write_text(json.dumps(document))


def scripted(*responses):
    return lambda case_id, trial: ScriptedFakeLLM(list(responses))


def run(path, agent=two_step_agent, factory=None, **kwargs):
    kwargs.setdefault("k", 3)
    return evals.run_dataset(
        evals.load_dataset(path), agent, factory or scripted(SUCCESS), **kwargs
    )


# ── format ──────────────────────────────────────────────────────────────────


def test_round_trip(tmp_path):
    tape = recorded_tape()
    make_dataset(tmp_path, case_dict(), case_dict(id="c2", status="draft"), tape=tape)
    dataset = evals.load_dataset(tmp_path)
    assert [c.id for c in dataset.cases] == ["c1", "c2"]
    assert [c.id for c in dataset.confirmed()] == ["c1"]
    assert dataset.cases[0].tape.digest() == tape.digest()
    assert len(list((tmp_path / "tapes").iterdir())) == 1


def _set(key, value):
    return lambda doc: doc["cases"][0].__setitem__(key, value)


@pytest.mark.parametrize(
    "change,message",
    [
        (lambda d: d.__setitem__("kind", "x"), "not an eval dataset"),
        (lambda d: d.__setitem__("format_version", 2), "format_version"),
        (lambda d: d.__setitem__("format_version", True), "format_version"),
        (lambda d: d.__setitem__("extra", 1), "unknown keys"),
        (_set("agent", "os:system"), "unknown keys"),
        (lambda d: d["cases"][0].pop("oracle"), "missing keys"),
        (_set("start_step", True), "start_step must be an integer"),
        (_set("start_step", 2), "out of range"),
        (_set("start_step", -1), "out of range"),
        (lambda d: d["cases"].append(d["cases"][0]), "duplicate case ids"),
        (_set("status", "maybe"), "status must be"),
        (_set("expected_behavior", "  "), "non-blank expected_behavior"),
        (_set("tape", "/etc/passwd"), "must be relative"),
        (_set("tape", "../outside.sqlite"), "leaves the dataset"),
        (_set("tape", "tapes/none.sqlite"), "is missing"),
        (_set("tape_digest", "0" * 64), "does not match"),
        (_set("oracle", {**ORACLE, "success_re": "("}), "invalid regex"),
        (_set("oracle", {"type": "llm_judge"}), "not priced"),
        (_set("oracle", {"type": "other"}), "unknown oracle type"),
        (_set("provenance", {"agent": "x"}), "provenance"),
    ],
)
def test_load_rejects(tmp_path, change, message):
    make_dataset(tmp_path)
    rewrite(tmp_path, change)
    with pytest.raises(evals.EvalDatasetError, match=message):
        evals.load_dataset(tmp_path)


def test_load_rejects_symlink_escape_and_corrupt_tape(tmp_path):
    root = tmp_path / "ds"
    make_dataset(root)
    tape_file = next((root / "tapes").iterdir())
    outside = tmp_path / "outside.sqlite"
    os.replace(tape_file, outside)
    tape_file.symlink_to(outside)
    with pytest.raises(evals.EvalDatasetError, match="leaves the dataset"):
        evals.load_dataset(root)
    tape_file.unlink()
    tape_file.write_bytes(b"not a database at all" * 20)
    with pytest.raises(evals.EvalDatasetError, match="corrupt tape"):
        evals.load_dataset(root)


@pytest.mark.parametrize(
    "tape,message",
    [
        (Tape(), "no exchanges"),
        (
            Tape(exchanges=[(b"{}", b"{}")] * 2, provenance={"matcher_name": "nope"}),
            "unregistered matcher",
        ),
    ],
)
def test_add_rejects_unusable_tape(tmp_path, tape, message):
    with pytest.raises(evals.EvalDatasetError, match=message):
        evals.add_case(tmp_path, case_dict(), tape)
    assert not (tmp_path / "dataset.json").exists()


def test_add_never_clobbers_invalid_dataset(tmp_path):
    (tmp_path / "dataset.json").write_text("{broken")
    with pytest.raises(evals.EvalDatasetError):
        evals.add_case(tmp_path, case_dict(), recorded_tape())
    assert (tmp_path / "dataset.json").read_text() == "{broken"


# ── engine ──────────────────────────────────────────────────────────────────


def test_prefix_from_tape_tail_fresh_and_tape_untouched(tmp_path):
    make_dataset(tmp_path)
    dataset = evals.load_dataset(tmp_path)
    before = dataset.cases[0].tape.digest()
    fakes = []

    def factory(case_id, trial):
        fakes.append(ScriptedFakeLLM([SUCCESS]))
        return fakes[-1]

    report = evals.run_dataset(dataset, two_step_agent, factory, k=3)
    assert [len(f.requests_received) for f in fakes] == [1, 1, 1]
    assert (report.cases[0].successes, report.cases_passed) == (3, 1)
    assert dataset.cases[0].tape.digest() == before
    assert len(dataset.cases[0].tape.exchanges) == 2


def test_start_step_zero_and_input_passed_through(tmp_path):
    seen = []

    def agent(client, value):
        seen.append(value)
        return two_step_agent(client)

    make_dataset(tmp_path, case_dict(start_step=0, input={"a": 1}))
    report = run(tmp_path, agent, scripted(make_text_response("plan"), SUCCESS))
    assert seen == [{"a": 1}] * 3
    assert report.cases[0].passed


def _changed(client):
    return two_step_agent(client, "a different task")


def _raises(client):
    raise RuntimeError("boom")


def _early(client):
    return _ask(client, "task")


@pytest.mark.parametrize(
    "agent,response,divergences,error",
    [
        (_changed, SUCCESS, 3, "prefix divergence"),
        (_raises, SUCCESS, 0, "RuntimeError: boom"),
        (_early, SUCCESS, 0, "no call past"),
        (two_step_agent, make_text_response("unclear"), 0, "ambiguous"),
    ],
)
def test_undefined_trials(tmp_path, agent, response, divergences, error):
    make_dataset(tmp_path)
    case = run(tmp_path, agent, scripted(response)).cases[0]
    assert (case.valid, case.undefined, case.divergences) == (0, 3, divergences)
    assert error in case.first_error
    assert ("start_step 0" in case.first_error) == bool(divergences)
    assert not case.passed and not case.trustworthy


def test_undefined_trial_blocks_a_case_pass(tmp_path):
    make_dataset(tmp_path)
    factory = lambda case_id, trial: ScriptedFakeLLM([] if trial == 0 else [SUCCESS])  # noqa: E731
    case = run(tmp_path, factory=factory).cases[0]
    assert (case.successes, case.valid, case.passed, case.trustworthy) == (2, 2, False, True)


def test_no_confirmed_cases(tmp_path):
    make_dataset(tmp_path, case_dict(status="draft"))
    with pytest.raises(evals.EvalDatasetError, match="no confirmed"):
        run(tmp_path)


# ── statistics ──────────────────────────────────────────────────────────────


def test_fisher_values():
    assert evals._fisher_worse(5, 5, 0, 5) == pytest.approx(1 / 252)
    assert evals._fisher_worse(0, 5, 5, 5) == 1.0
    assert evals._fisher_worse(5, 5, 5, 5) == 1.0
    assert evals._fisher_worse(0, 5, 0, 5) == 1.0
    # 3/3 vs 1/3: (C(3,0)C(3,4) is impossible, so only x=1) 3 * 1 / C(6,4)
    assert evals._fisher_worse(3, 3, 1, 3) == pytest.approx(3 / 15)


def report_of(successes: list[int], k: int = 5, valid: int | None = None) -> evals.EvalReport:
    cases = [
        evals.CaseResult(
            id=f"c{i}",
            k=k,
            successes=s,
            valid=k if valid is None else valid,
            undefined=0 if valid is None else k - valid,
            divergences=0,
            pass_rate=0.0,
            ci_lo=0.0,
            ci_hi=1.0,
            trustworthy=True,
            passed=s == k,
        )
        for i, s in enumerate(successes)
    ]
    return evals.EvalReport("fp", k, "transport", "wilson", 0.95, cases, 0, len(cases), 0, 0, 1)


def test_identical_versions_show_no_regression():
    result = evals.compare_reports(report_of([5, 0, 3]), report_of([5, 0, 3]), fdr_q=0.1)
    assert not result.regressed
    assert (result.worse, result.better, result.overall_p) == (0, 0, 1.0)


def test_single_case_regression_and_family_membership():
    result = evals.compare_reports(report_of([5, 5]), report_of([0, 5]), fdr_q=0.1)
    assert [c.regressed for c in result.cases] == [True, False]
    assert result.cases[0].q_value == pytest.approx(2 / 252)
    assert not result.overall_in_family  # 0.5**2 > 0.1
    # k=1: smallest Fisher p is 1/2, so neither case test joins the family.
    small = evals.compare_reports(report_of([1] * 4, k=1), report_of([0] * 4, k=1), fdr_q=0.1)
    assert not any(c.in_family for c in small.cases)
    assert small.overall_p == pytest.approx(1 / 16)
    assert small.overall_regressed and small.regressed


def test_untrustworthy_case_is_excluded():
    candidate = report_of([0], valid=2)
    candidate.cases[0].successes = 0
    result = evals.compare_reports(report_of([5]), candidate, fdr_q=0.1)
    assert result.excluded == ["c0"] and not result.cases
    assert evals.gate(candidate, result).exit_code == 3


@pytest.mark.parametrize("field_name,value", [("k", 6), ("mode", "live")])
def test_incomparable_baseline(field_name, value):
    baseline = report_of([5])
    setattr(baseline, field_name, value)
    with pytest.raises(evals.EvalDatasetError, match="differs"):
        evals.compare_reports(baseline, report_of([5]), fdr_q=0.1)


def test_sample_size_problem_and_warning():
    args = {"min_pass_rate": None, "fdr_q": 0.1}
    message = evals.sample_size_problem(n_cases=1, k=2, baseline=report_of([2], k=2), **args)
    assert "k>=3" in message
    assert evals.sample_size_problem(n_cases=1, k=5, baseline=report_of([5]), **args) is None
    message = evals.sample_size_problem(n_cases=1, k=5, baseline=None, min_pass_rate=0.9, fdr_q=0.1)
    assert "at least" in message
    big = report_of([5] * 30)
    assert "undetectable" in evals.detection_warning(evals.compare_reports(big, big, fdr_q=0.1))


def test_undefined_trials_count_against_their_version():
    broken = report_of([5], k=10, valid=5)
    result = evals.compare_reports(report_of([10], k=10), broken, fdr_q=0.1)
    assert result.cases[0].candidate == "5/10"
    assert result.cases[0].regressed
    # the same rule on the baseline side: its crashes are not held against the candidate
    fixed = evals.compare_reports(broken, report_of([10], k=10), fdr_q=0.1)
    assert fixed.cases[0].baseline == "5/10" and not fixed.regressed


def test_sample_size_uses_k_not_valid_trials():
    baseline = report_of([2], k=3, valid=2)
    assert (
        evals.sample_size_problem(n_cases=1, k=3, baseline=baseline, min_pass_rate=None, fdr_q=0.06)
        is None
    )


def test_case_verdict_uses_the_q_value_not_the_raw_p():
    result = evals.compare_reports(report_of([5, 5, 5]), report_of([2, 5, 5]), fdr_q=0.1)
    worse = result.cases[0]
    assert worse.in_family and worse.p_value <= 0.1 < worse.q_value
    assert not worse.regressed and not result.regressed


# ── what a saved case holds ─────────────────────────────────────────────────


def _saved_content(root: Path) -> bytes:
    """Every byte a dataset holds, including SQLite cells and decompressed blobs."""
    chunks = []
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        raw = path.read_bytes()
        chunks.append(raw)
        if not raw.startswith(b"SQLite format 3"):
            continue
        con = sqlite3.connect(path)
        try:
            for (table,) in con.execute("SELECT name FROM sqlite_master WHERE type='table'"):
                for row in con.execute(f'SELECT * FROM "{table}"'):
                    for cell in row:
                        data = cell if isinstance(cell, bytes) else str(cell).encode()
                        if data.startswith(zstd.FRAME_HEADER):
                            data = zstd.ZstdDecompressor().decompress(data)
                        chunks.append(data)
        finally:
            con.close()
    return b"\n".join(chunks)


def test_saved_case_holds_only_what_a_run_uses(tmp_path):
    tape = recorded_tape()
    tape.draws = [("env", "SECRET-env"), ("read_file", "SECRET-file")]
    tape.tool_exchanges = [(b"SECRET-tool-request", b"SECRET-tool-response")]
    tape.request_urls = [
        "https://SECRET-user:SECRET-password@api.example.test:8443/v1/messages"
        "?key=SECRET-query#SECRET-fragment"
    ] * 2
    tape.agent_name = "SECRET-agent"
    tape.provenance = {"matcher_name": "identity", "git_sha": "SECRET-provenance"}
    make_dataset(tmp_path, tape=tape)

    content = _saved_content(tmp_path)
    assert b"next after plan" in content  # the check does see inside compressed blobs
    assert b"SECRET" not in content
    saved = evals.load_dataset(tmp_path).cases[0].tape
    assert saved.exchanges == tape.exchanges
    assert saved.request_urls == ["https://api.example.test:8443/v1/messages"] * 2
    assert saved.provenance == {"matcher_name": "identity"}
    assert not saved.draws and not saved.tool_exchanges
    assert run(tmp_path).cases[0].passed


def test_add_refuses_a_content_redacted_tape(tmp_path):
    tape = recorded_tape()
    tape.content_redacted = True
    with pytest.raises(evals.EvalDatasetError, match="content-redacted"):
        evals.add_case(tmp_path, case_dict(), tape)
    assert not (tmp_path / "dataset.json").exists()


def test_add_shares_a_tape_only_when_its_metadata_matches(tmp_path):
    make_dataset(tmp_path)
    case = evals.load_dataset(tmp_path).cases[0]
    evals.add_case(tmp_path, {**case_dict(), "id": "same"}, case.tape)
    before = (tmp_path / "dataset.json").read_bytes()
    different = Tape.from_bytes(case.tape.to_bytes())
    different.response_status = [500] * len(different.exchanges)
    assert different.digest() == case.tape.digest()
    with pytest.raises(evals.EvalDatasetError, match="different response status"):
        evals.add_case(tmp_path, {**case_dict(), "id": "other"}, different)
    assert (tmp_path / "dataset.json").read_bytes() == before


def test_an_empty_tape_file_is_called_corrupt(tmp_path):
    make_dataset(tmp_path)
    next((tmp_path / "tapes").iterdir()).write_bytes(b"")
    with pytest.raises(evals.EvalDatasetError, match="corrupt tape"):
        evals.load_dataset(tmp_path)


@pytest.mark.skipif(not hasattr(os, "geteuid") or os.geteuid() == 0, reason="needs file modes")
def test_unopenable_tape_is_not_called_corrupt(tmp_path):
    make_dataset(tmp_path)
    tapes = tmp_path / "tapes"
    tapes.chmod(0o500)
    try:
        with pytest.raises(evals.EvalDatasetError, match="cannot open tape") as caught:
            evals.load_dataset(tmp_path)
    finally:
        tapes.chmod(0o700)
    assert "corrupt" not in str(caught.value)


def test_saved_tapes_are_not_git_ignored(tmp_path):
    make_dataset(tmp_path / "evals")
    (tmp_path / ".gitignore").write_text((REPO / ".gitignore").read_text())
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    saved = [str(p) for p in (tmp_path / "evals").rglob("*") if p.is_file()]
    assert len(saved) == 2
    ignored = subprocess.run(
        ["git", "-C", str(tmp_path), "check-ignore", *saved], capture_output=True, text=True
    )
    assert (ignored.returncode, ignored.stdout) == (1, "")


# ── budget ──────────────────────────────────────────────────────────────────


def test_estimate_matches_hand_computed_total(tmp_path):
    make_dataset(tmp_path)
    # one fresh call per trial: 100 input + 20 output tokens at Sonnet $3/$15 per MTok
    expected = 4 * (100 * 3 + 20 * 15) / 1_000_000
    assert evals.estimate_cost(evals.load_dataset(tmp_path), k=4) == pytest.approx(expected)


def test_over_budget_refuses_before_any_trial(tmp_path):
    make_dataset(tmp_path)
    called = []
    with pytest.raises(BudgetExceededError, match="estimated"):
        run(tmp_path, factory=lambda c, t: called.append(t), priced=True, budget_usd=0.0)
    assert not called


def test_between_trial_stop_when_new_version_makes_more_calls(tmp_path):
    make_dataset(tmp_path)

    def chatty(client):
        two_step_agent(client)
        for i in range(20):
            _ask(client, f"extra {i}")

    estimate = evals.estimate_cost(evals.load_dataset(tmp_path), k=3)
    with pytest.raises(BudgetExceededError, match="stopped after 1 trial"):
        run(
            tmp_path,
            chatty,
            scripted(*[SUCCESS] * 21),
            priced=True,
            budget_usd=estimate * 2,
        )
