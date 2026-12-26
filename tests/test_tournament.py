"""Tournament engine tests — all offline, zero API spend.

`TournamentEngine.run()` compares N candidate continuations at ONE fixed step
(a different axis from `blame.py`'s per-step-across-runs comparison): each
variant is forked `k` times at the same `step_index` with its own scripted
response/tail, graded by an `Oracle`, and ranked by success rate with a
reused Wilson CI and a reused Benjamini-Hochberg significance test of the
top variant against every runner-up.
"""

from __future__ import annotations

import itertools
import json
import math
import random

import anthropic
import httpx2
import pytest

from tests.fakes import ScriptedFakeLLM, make_text_response
from tracefork import pricing
from tracefork.blame import BudgetExceededError, StringMatchOracle
from tracefork.tape import Tape
from tracefork.tournament import TournamentEngine, Variant, VariantResult
from tracefork.transport import TraceforkTransport

SUCCESS_RESP = make_text_response("SUCCESS — booking confirmed")
FAIL_RESP = make_text_response("FAIL — no flights available")
NEUTRAL_RESP = make_text_response("Checking availability")


def _final_answer_agent(client: anthropic.Anthropic) -> str:
    """Two-turn agent; the SECOND turn is the fixed step a tournament compares
    candidate continuations at (the tape's last exchange, so a fork at that
    step has an empty tail — no post-fork network call, ever)."""
    r1 = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=100,
        messages=[{"role": "user", "content": "book a flight"}],
    )
    first = r1.content[0].text
    r2 = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=100,
        messages=[
            {"role": "user", "content": "book a flight"},
            {"role": "assistant", "content": first},
            {"role": "user", "content": "confirm"},
        ],
    )
    return r2.content[0].text


def _record_tape() -> Tape:
    fake = ScriptedFakeLLM([NEUTRAL_RESP, NEUTRAL_RESP])
    tape = Tape()
    transport = TraceforkTransport("record", tape, fake)
    client = anthropic.Anthropic(
        api_key="sk-ant-fake",
        http_client=httpx2.Client(transport=transport),
        max_retries=0,
    )
    _final_answer_agent(client)
    return tape


def test_tournament_picks_the_clearly_better_variant_with_excluding_ci():
    """3 variants at the same (last) step, one clearly better -> run() picks
    it with a Wilson CI excluding the runner-up's mean."""
    tape = _record_tape()
    oracle = StringMatchOracle(success_re=r"SUCCESS", failure_re=r"FAIL")

    variants = [
        Variant(name="always-fail", response=FAIL_RESP),
        Variant(name="mostly-fail", response=FAIL_RESP),
        Variant(name="always-success", response=SUCCESS_RESP),
    ]

    report = TournamentEngine.run(
        tape,
        step_index=1,
        variants=variants,
        agent_fn=_final_answer_agent,
        oracle=oracle,
        k=8,
        budget_usd=100.0,
    )

    assert report.step_index == 1
    top = report.results[0]
    runner_up = report.results[1]
    assert top.name == "always-success"
    assert top.score == 1.0
    assert runner_up.score == 0.0
    assert top.ci_lo > runner_up.score
    assert report.winner() is not None
    assert report.winner().name == "always-success"


def test_run_emits_progress_once_per_completed_trial(tmp_path):
    """tracefork-sis.51: a real (offline, $0) tournament sweep must call
    `progress` exactly once per completed trial -- FLIP/success, failure, or
    undefined all count -- with `total` equal to `est.n_forks` throughout, so
    a caller can distinguish real progress from a silent hang."""
    tape = _record_tape()
    oracle = StringMatchOracle(success_re=r"SUCCESS", failure_re=r"FAIL")
    variants = [
        Variant(name="always-fail", response=FAIL_RESP),
        Variant(name="always-success", response=SUCCESS_RESP),
    ]
    calls: list[tuple[int, int]] = []

    report = TournamentEngine.run(
        tape,
        step_index=1,
        variants=variants,
        agent_fn=_final_answer_agent,
        oracle=oracle,
        k=4,
        budget_usd=100.0,
        progress=lambda completed, total: calls.append((completed, total)),
    )

    # 2 variants * k=4 = 8 trials.
    assert report.total_forks == 8
    assert calls == [(i, 8) for i in range(1, 9)]


def test_run_progress_defaults_to_none_and_is_byte_identical_when_omitted():
    """Omitting `progress` (the default) must not change behavior -- the same
    additive-parameter discipline every other opt-in kwarg in this codebase
    follows."""
    tape = _record_tape()
    oracle = StringMatchOracle(success_re=r"SUCCESS", failure_re=r"FAIL")
    variants = [
        Variant(name="always-fail", response=FAIL_RESP),
        Variant(name="always-success", response=SUCCESS_RESP),
    ]

    report = TournamentEngine.run(
        tape,
        step_index=1,
        variants=variants,
        agent_fn=_final_answer_agent,
        oracle=oracle,
        k=4,
        budget_usd=100.0,
    )
    assert report.total_forks == 8


def test_budget_governor_estimate_raises_before_any_trial_runs():
    """A BudgetGovernor-style estimate raises BudgetExceededError before any
    fork trial when N*k exceeds budget_usd — checked via a flat
    cost_per_fork_usd so the boundary is exactly N*k dollars."""
    tape = _record_tape()
    oracle = StringMatchOracle(success_re=r"SUCCESS", failure_re=r"FAIL")

    calls = 0
    real_response = FAIL_RESP

    class _CountingTransport(httpx2.BaseTransport):
        def handle_request(self, request: httpx2.Request) -> httpx2.Response:
            nonlocal calls
            calls += 1
            return httpx2.Response(200, content=real_response, request=request)

    variants = [
        Variant(name="a", response=FAIL_RESP, tail_transport=_CountingTransport()),
        Variant(name="b", response=SUCCESS_RESP, tail_transport=_CountingTransport()),
    ]
    n_variants, k = len(variants), 5  # N*k = 10 dollars at cost_per_fork_usd=1.0

    with pytest.raises(BudgetExceededError, match="exceeds budget"):
        TournamentEngine.run(
            tape,
            step_index=0,  # tail exists (step 0 of a 2-exchange tape) -> billable
            variants=variants,
            agent_fn=_final_answer_agent,
            oracle=oracle,
            k=k,
            budget_usd=(n_variants * k) - 1.0,
            cost_per_fork_usd=1.0,
        )
    assert calls == 0


def _three_turn_agent(client: anthropic.Anthropic) -> str:
    """Three-turn agent; forking the MIDDLE step (index 1) leaves a one-call
    tail (index 2) whose response is what gets graded."""
    r1 = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=100,
        messages=[{"role": "user", "content": "book a flight"}],
    )
    first = r1.content[0].text
    r2 = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=100,
        messages=[
            {"role": "user", "content": "book a flight"},
            {"role": "assistant", "content": first},
            {"role": "user", "content": "any preference?"},
        ],
    )
    second = r2.content[0].text
    r3 = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=100,
        messages=[
            {"role": "user", "content": "book a flight"},
            {"role": "assistant", "content": first},
            {"role": "user", "content": "any preference?"},
            {"role": "assistant", "content": second},
            {"role": "user", "content": "confirm"},
        ],
    )
    return r3.content[0].text


def _record_three_turn_tape() -> Tape:
    fake = ScriptedFakeLLM([NEUTRAL_RESP, NEUTRAL_RESP, NEUTRAL_RESP])
    tape = Tape()
    transport = TraceforkTransport("record", tape, fake)
    client = anthropic.Anthropic(
        api_key="sk-ant-fake",
        http_client=httpx2.Client(transport=transport),
        max_retries=0,
    )
    _three_turn_agent(client)
    return tape


def test_indistinguishable_variants_do_not_get_a_spurious_winner():
    """Two variants whose tails are scripted to the SAME alternating
    success/failure pattern (identical underlying probability) must not have
    a winner declared at the configured fdr_q/confidence."""
    tape = _record_three_turn_tape()
    oracle = StringMatchOracle(success_re=r"SUCCESS", failure_re=r"FAIL")

    k = 6
    pattern = [SUCCESS_RESP, FAIL_RESP, SUCCESS_RESP, FAIL_RESP, SUCCESS_RESP, FAIL_RESP]
    variants = [
        Variant(name="v1", response=NEUTRAL_RESP, tail_transport=ScriptedFakeLLM(list(pattern))),
        Variant(name="v2", response=NEUTRAL_RESP, tail_transport=ScriptedFakeLLM(list(pattern))),
    ]

    report = TournamentEngine.run(
        tape,
        step_index=1,
        variants=variants,
        agent_fn=_three_turn_agent,
        oracle=oracle,
        k=k,
        budget_usd=100.0,
        fdr_q=0.10,
    )

    assert report.winner() is None
    assert report.results[0].score == report.results[1].score == 0.5


def test_tournament_cli_command_against_fixture_store_exits_zero(tmp_path):
    """New `tournament` CLI command against a fixture store, real exit code 0."""
    from typer.testing import CliRunner

    from tracefork.cli import app
    from tracefork.store import TapeStore

    db_path = tmp_path / "store.db"
    db = TapeStore(str(db_path))
    tape = _record_tape()
    run_id = db.save_tape(tape, run_id="tourney-run")

    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "tournament",
            run_id,
            "--agent",
            "tests.test_tournament:_final_answer_agent",
            "--store",
            str(db_path),
            "--step",
            "1",
            "--candidate",
            "success:SUCCESS all done",
            "--candidate",
            "fail:FAIL nothing worked",
            "--success-re",
            "SUCCESS",
            "--failure-re",
            "FAIL",
            "--k",
            "3",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "success" in result.output


@pytest.mark.parametrize("k,noted", [(2, True), (3, False)])
def test_tournament_cli_says_when_k_is_too_small_to_ever_win(tmp_path, k, noted):
    from typer.testing import CliRunner

    from tracefork.cli import app
    from tracefork.store import TapeStore

    db_path = tmp_path / "store.db"
    run_id = TapeStore(str(db_path)).save_tape(_record_tape(), run_id="small-k")
    result = CliRunner().invoke(
        app,
        [
            "tournament",
            run_id,
            "--agent",
            "tests.test_tournament:_final_answer_agent",
            "--store",
            str(db_path),
            "--candidate",
            "a:SUCCESS",
            "--candidate",
            "b:FAIL",
            "--k",
            str(k),
        ],
    )
    assert result.exit_code == 0, result.output
    assert ("no winner is possible" in result.output) is noted
    if noted:
        assert "--k 3" in result.output


# ── False-winner rate (the winner test must count the top's own noise) ───────


def _result(name: str, successes: int, valid: int, trials: int | None = None) -> VariantResult:
    trials = valid if trials is None else trials
    return VariantResult(
        name=name,
        score=successes / valid if valid else 0.0,
        ci_lo=0.0,
        ci_hi=1.0,
        successes=successes,
        trials=trials,
        valid_trials=valid,
        undefined=trials - valid,
    )


def _has_winner(cells: list[tuple[int, int, int]], q: float) -> bool:
    """Run the real winner test over `(successes, valid_trials, trials)` cells,
    sorted the way `run()` sorts."""
    results = [_result(f"v{i}", *cell) for i, cell in enumerate(cells)]
    results.sort(key=lambda r: (-r.score, r.name))
    TournamentEngine._mark_significant_winner(results, q)
    return results[0].significant_winner


def _binom_pmf(n: int, p: float) -> list[float]:
    return [math.comb(n, s) * p**s * (1 - p) ** (n - s) for s in range(n + 1)]


def _exact_winner_rate(probs: list[float], k: int, q: float) -> float:
    """Exact P(a winner is declared), by enumerating every success-count outcome."""
    pmfs = [_binom_pmf(k, p) for p in probs]
    cache: dict[tuple[int, ...], bool] = {}
    total = 0.0
    for outcome in itertools.product(range(k + 1), repeat=len(probs)):
        key = tuple(sorted(outcome))
        if key not in cache:
            cache[key] = _has_winner([(s, k, k) for s in key], q)
        if cache[key]:
            total += math.prod(pmf[s] for pmf, s in zip(pmfs, outcome, strict=True))
    return total


@pytest.mark.parametrize(
    "top,runner_up",
    [((3, 3), (2, 3)), ((10, 10), (9, 10)), ((1, 1), (9, 10)), ((2, 2), (1, 2))],
)
def test_one_trial_of_difference_is_not_a_winner(top, runner_up):
    cells = [(*top, top[1]), (*runner_up, runner_up[1])]
    assert not _has_winner(cells, 0.10)


def test_a_clear_difference_is_a_winner():
    assert _has_winner([(10, 10, 10), (5, 10, 10)], 0.10)


@pytest.mark.parametrize("q", [0.05, 0.10])
@pytest.mark.parametrize("n,k", [(2, 3), (2, 5), (2, 10), (2, 20), (3, 5), (3, 10)])
def test_false_winner_rate_of_identical_variants_is_at_most_q_exactly(n, k, q):
    for p in (0.1, 0.3, 0.5, 0.7, 0.9, 0.97):
        assert _exact_winner_rate([p] * n, k, q) <= q, p


@pytest.mark.parametrize("trials", [[10] * 5, [5, 20, 40], [3, 30]])
def test_false_winner_rate_simulated_for_five_variants_and_unequal_k(trials):
    q, runs, rng = 0.10, 3000, random.Random(20261226)
    bound = q + 3 * math.sqrt(q * (1 - q) / runs)
    for p in (0.3, 0.5, 0.9):
        wins = 0
        for _ in range(runs):
            cells = [(sum(rng.random() < p for _ in range(k)), k, k) for k in trials]
            wins += _has_winner(cells, q)
        assert wins / runs <= bound, p


def test_a_real_difference_still_has_power():
    assert _exact_winner_rate([0.9, 0.3], 10, 0.10) > 0.8
    assert _exact_winner_rate([0.9, 0.5], 50, 0.10) > 0.95


@pytest.mark.parametrize(
    "top,runner_up,wins",
    [
        # (successes, valid_trials, trials)
        ((3, 3, 10), (0, 10, 10), False),  # too little graded evidence on top
        ((10, 10, 10), (0, 1, 10), False),  # 9 ungraded could all be successes
        ((10, 10, 10), (0, 8, 10), True),  # wins however the 2 ungraded grade
        ((10, 10, 10), (0, 0, 10), False),  # an all-undefined runner-up blocks
    ],
)
def test_undefined_trials_are_imputed_against_the_winner(top, runner_up, wins):
    assert _has_winner([top, runner_up], 0.10) is wins


def test_false_winner_rate_with_differential_undefined_rates_is_at_most_q():
    """Identical underlying success probability, different grading failure rates."""
    k, q = 6, 0.10

    def cells(p: float, u: float) -> list[tuple[tuple[int, int, int], float]]:
        out = []
        for s in range(k + 1):
            for f in range(k + 1 - s):
                und = k - s - f
                ways = math.comb(k, s) * math.comb(k - s, f)
                prob = ways * ((1 - u) * p) ** s * ((1 - u) * (1 - p)) ** f * u**und
                out.append(((s, s + f, k), prob))
        return out

    cache: dict[tuple[tuple[int, int, int], ...], bool] = {}
    for p in (0.5, 0.9):
        for u_a, u_b in ((0.0, 0.5), (0.2, 0.6), (0.4, 0.0)):
            rate = 0.0
            for (a, pa), (b, pb) in itertools.product(cells(p, u_a), cells(p, u_b)):
                if (a, b) not in cache:
                    cache[a, b] = _has_winner([a, b], q)
                rate += pa * pb * cache[a, b]
            assert rate <= q, (p, u_a, u_b)


def test_winner_decision_has_no_float_boundary_error():
    # Doubled p is exactly 0.1 for each of 3 runner-ups; BH's 0.1*3/3 is not.
    assert _has_winner([(3, 3, 3)] + [(0, 3, 3)] * 3, 0.10)


def test_end_to_end_false_winner_rate_with_coin_flip_tails():
    """Real `run()`: two variants whose tails succeed with the same p=0.9."""
    tape = _record_tape()
    rng = random.Random(0)

    class CoinTail(httpx2.BaseTransport):
        def handle_request(self, request: httpx2.Request) -> httpx2.Response:
            content = SUCCESS_RESP if rng.random() < 0.9 else FAIL_RESP
            return httpx2.Response(
                200, headers={"content-type": "application/json"}, content=content
            )

    runs, wins = 40, 0
    oracle = StringMatchOracle(success_re=r"SUCCESS", failure_re=r"FAIL")
    for _ in range(runs):
        report = TournamentEngine.run(
            tape,
            step_index=0,
            variants=[
                Variant(name="a", response=NEUTRAL_RESP, tail_transport=CoinTail()),
                Variant(name="b", response=NEUTRAL_RESP, tail_transport=CoinTail()),
            ],
            agent_fn=_final_answer_agent,
            oracle=oracle,
            k=10,
            budget_usd=100.0,
        )
        wins += report.winner() is not None
    # P(more than 10 of 40 | rate 0.10) is below 0.2%.
    assert wins <= 10


# ── Pre-flight estimate: each tail step priced by its own recorded usage ─────

_GROWING_STEPS = 20


def _growing_agent(client: anthropic.Anthropic) -> None:
    for i in range(_GROWING_STEPS):
        client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=16,
            messages=[{"role": "user", "content": str(i)}],
        )


class _UsageTransport(httpx2.BaseTransport):
    """Context grows with the step index; sums what a real run would bill."""

    def __init__(self) -> None:
        self.calls = 0
        self.billed = 0.0

    def handle_request(self, request: httpx2.Request) -> httpx2.Response:
        step = int(json.loads(request.content)["messages"][0]["content"])
        tokens = 1000 * (1 + 10 * step)
        in_rate, out_rate = pricing.get_rates("claude-sonnet-4-6")
        self.calls += 1
        self.billed += tokens * in_rate + 20 * out_rate
        return httpx2.Response(
            200,
            headers={"content-type": "application/json"},
            content=make_text_response("SUCCESS", input_tokens=tokens, output_tokens=20),
        )


def _record_growing_tape() -> Tape:
    tape = Tape()
    client = anthropic.Anthropic(
        api_key="sk-ant-fake",
        http_client=httpx2.Client(transport=TraceforkTransport("record", tape, _UsageTransport())),
        max_retries=0,
    )
    _growing_agent(client)
    return tape


def _growing_run(tape: Tape, tail: _UsageTransport, budget_usd: float):
    return TournamentEngine.run(
        tape,
        step_index=0,
        variants=[
            Variant(name=name, response=NEUTRAL_RESP, tail_transport=tail) for name in ("a", "b")
        ],
        agent_fn=_growing_agent,
        oracle=StringMatchOracle(success_re=r"SUCCESS", failure_re=r"FAIL"),
        k=10,
        budget_usd=budget_usd,
    )


def test_growing_context_is_refused_before_any_trial():
    tail = _UsageTransport()
    with pytest.raises(BudgetExceededError):
        _growing_run(_record_growing_tape(), tail, 10.0)
    assert tail.calls == 0


def test_estimate_matches_the_bill_when_the_tail_matches_the_recording():
    tail = _UsageTransport()
    report = _growing_run(_record_growing_tape(), tail, 1000.0)
    assert tail.calls == 2 * 10 * (_GROWING_STEPS - 1)
    assert report.est_cost_usd == pytest.approx(tail.billed)
