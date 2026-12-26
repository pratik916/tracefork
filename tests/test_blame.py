"""Blame engine tests — all offline, zero API spend."""

import itertools
import json
import math
import threading
import uuid

import anthropic
import httpx2
import pytest

from tests.fakes import FaultAwareFakeLLM, ScriptedFakeLLM, make_text_response
from tracefork import pricing
from tracefork.blame import (
    BlameEngine,
    BudgetExceededError,
    BudgetGovernor,
    CIMethod,
    StringMatchOracle,
    _batch_blocks,
    _block_orderings,
    _normal_ci,
    benjamini_hochberg,
    binom_sf_ge,
    proportion_ci,
    t_from_confidence,
    wilson_ci,
    z_from_confidence,
)
from tracefork.constants import OPUS, SONNET
from tracefork.faults import FAULT_MARKER, FAULT_MARKER_BYTES
from tracefork.matcher import redacting_matcher
from tracefork.tape import Tape
from tracefork.transport import TraceforkTransport

# ── Wilson CI ────────────────────────────────────────────────────────────────


def test_wilson_ci_all_flips():
    lo, hi = wilson_ci(10, 10)
    assert lo > 0.6
    assert hi <= 1.0


def test_wilson_ci_no_flips():
    lo, hi = wilson_ci(0, 10)
    assert lo == 0.0
    assert hi < 0.4


def test_wilson_ci_half():
    lo, hi = wilson_ci(5, 10)
    assert 0.2 < lo < 0.5
    assert 0.5 < hi < 0.8


def test_wilson_ci_single_trial():
    lo, hi = wilson_ci(1, 1)
    assert lo >= 0.0
    assert hi <= 1.0


# ── StringMatchOracle ────────────────────────────────────────────────────────


def test_oracle_success():
    oracle = StringMatchOracle(success_re=r"SUCCESS", failure_re=r"FAIL")
    assert oracle.grade("the agent said SUCCESS and nothing else") is True


def test_oracle_failure():
    oracle = StringMatchOracle(success_re=r"SUCCESS", failure_re=r"FAIL")
    assert oracle.grade("FAIL — something went wrong") is False


def test_oracle_no_match_returns_none():
    oracle = StringMatchOracle(success_re=r"SUCCESS", failure_re=r"FAIL")
    assert oracle.grade("ambiguous output") is None


# ── BlameEngine ───────────────────────────────────────────────────────────────

SUCCESS_RESP = make_text_response("SUCCESS — booking confirmed")
FAIL_RESP = make_text_response("FAIL — no flights available")
NEUTRAL_RESP = make_text_response("Checking availability")


def _booking_agent(client: anthropic.Anthropic) -> str:
    """Two-turn agent; turn2's history embeds turn1's reply text, so a mutation
    at turn1 changes what turn2 asks (and thus the counterfactual tail)."""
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


def _record_booking(resp1: bytes, resp2: bytes) -> Tape:
    fake = ScriptedFakeLLM([resp1, resp2])
    tape = Tape()
    transport = TraceforkTransport("record", tape, fake)
    client = anthropic.Anthropic(
        api_key="sk-ant-fake",
        http_client=httpx2.Client(transport=transport),
        max_retries=0,
    )
    _booking_agent(client)
    return tape


def test_blame_engine_ranks_causal_step_highest():
    """The decisive final step (step 1) should have the highest flip-rate."""
    # Parent run: turn1=NEUTRAL, turn2=SUCCESS → outcome SUCCESS.
    tape = _record_booking(NEUTRAL_RESP, SUCCESS_RESP)
    oracle = StringMatchOracle(success_re=r"SUCCESS", failure_re=r"FAIL")

    # Perturb every step with FAIL; the tail (only reached when the perturbed
    # step is NOT final) returns SUCCESS, so only perturbing the final step
    # flips the graded outcome.
    def perturb_factory(step_idx: int) -> tuple[bytes, object]:
        return FAIL_RESP, ScriptedFakeLLM([SUCCESS_RESP])

    report = BlameEngine.rank(
        tape,
        _booking_agent,
        oracle,
        perturb_factory=perturb_factory,
        k=3,
        budget_usd=100.0,
    )

    assert report is not None
    assert report.parent_outcome is True
    assert len(report.results) == 2  # 2 exchanges → 2 candidates
    top = max(report.results, key=lambda r: r.flip_rate)
    assert top.step_index == 1
    assert top.flip_rate == 1.0
    step0 = next(r for r in report.results if r.step_index == 0)
    assert step0.flip_rate == 0.0


def test_blame_engine_returns_wilson_ci():
    tape = _record_booking(NEUTRAL_RESP, SUCCESS_RESP)
    oracle = StringMatchOracle(success_re=r"SUCCESS", failure_re=r"FAIL")

    def perturb_factory(step_idx: int) -> tuple[bytes, object]:
        return FAIL_RESP, ScriptedFakeLLM([SUCCESS_RESP])

    report = BlameEngine.rank(
        tape,
        _booking_agent,
        oracle,
        perturb_factory=perturb_factory,
        k=3,
        budget_usd=100.0,
    )
    for r in report.results:
        assert 0.0 <= r.ci_lo <= r.flip_rate <= r.ci_hi <= 1.0


def test_blame_engine_total_forks_counts_all_trials():
    tape = _record_booking(NEUTRAL_RESP, SUCCESS_RESP)
    oracle = StringMatchOracle(success_re=r"SUCCESS", failure_re=r"FAIL")

    def perturb_factory(step_idx: int) -> tuple[bytes, object]:
        return FAIL_RESP, ScriptedFakeLLM([SUCCESS_RESP])

    report = BlameEngine.rank(
        tape,
        _booking_agent,
        oracle,
        perturb_factory=perturb_factory,
        k=4,
        budget_usd=100.0,
    )
    assert report.total_forks == 2 * 4  # n_candidates * k


def test_budget_governor_estimates():
    tape = _record_booking(NEUTRAL_RESP, SUCCESS_RESP)
    est = BudgetGovernor.estimate(tape, k=10, cost_per_fork_usd=0.01)
    assert est.n_candidates == 2
    assert est.n_forks == 20
    assert abs(est.est_usd - 0.20) < 0.01


# ── proportion CI backends ────────────────────────────────────────────────────

ALL_METHODS = [
    CIMethod.WILSON,
    CIMethod.JEFFREYS,
    CIMethod.CLOPPER_PEARSON,
    CIMethod.AGRESTI_COULL,
]


@pytest.mark.parametrize("method", ALL_METHODS)
def test_ci_zero_flip_boundary(method):
    """0 successes: lower bound pinned at 0, upper strictly inside (0, 1)."""
    lo, hi = proportion_ci(0, 10, method=method)
    assert lo == 0.0
    assert 0.0 < hi < 1.0


@pytest.mark.parametrize("method", ALL_METHODS)
def test_ci_all_flip_boundary(method):
    """n successes: upper bound pinned at 1, lower strictly inside (0, 1)."""
    lo, hi = proportion_ci(10, 10, method=method)
    assert hi == 1.0
    assert 0.0 < lo < 1.0


@pytest.mark.parametrize("method", ALL_METHODS)
def test_ci_brackets_point_estimate(method):
    lo, hi = proportion_ci(5, 10, method=method)
    assert 0.0 <= lo <= 0.5 <= hi <= 1.0


@pytest.mark.parametrize("method", ALL_METHODS)
def test_ci_empty_sample_is_maximally_uncertain(method):
    assert proportion_ci(0, 0, method=method) == (0.0, 1.0)


def test_ci_clopper_pearson_matches_known_values():
    # Textbook exact (95%): 5/10 → (0.1871, 0.8129); 0/10 upper → 0.3085.
    lo, hi = proportion_ci(5, 10, method=CIMethod.CLOPPER_PEARSON)
    assert abs(lo - 0.187086) < 1e-4
    assert abs(hi - 0.812914) < 1e-4
    _, hi0 = proportion_ci(0, 10, method=CIMethod.CLOPPER_PEARSON)
    assert abs(hi0 - 0.308497) < 1e-4


def test_ci_confidence_level_widens_interval():
    lo95, hi95 = proportion_ci(5, 20, method=CIMethod.WILSON, confidence=0.95)
    lo99, hi99 = proportion_ci(5, 20, method=CIMethod.WILSON, confidence=0.99)
    assert lo99 < lo95 and hi99 > hi95


def test_ci_explicit_z_override():
    # z=1.96 reproduces the legacy wilson_ci default exactly.
    assert proportion_ci(3, 10, method=CIMethod.WILSON, z=1.96) == wilson_ci(3, 10, 1.96)


def test_z_from_confidence():
    assert abs(z_from_confidence(0.95) - 1.959964) < 1e-4
    with pytest.raises(ValueError):
        z_from_confidence(1.5)


def test_proportion_ci_rejects_out_of_range():
    with pytest.raises(ValueError):
        proportion_ci(11, 10, method=CIMethod.WILSON)


# ── Student-t quantile for the Shapley CI (tracefork-sis.37) ───────────────


def test_t_from_confidence_matches_known_table_values():
    # Standard two-sided Student-t critical values (e.g. any stats table).
    assert abs(t_from_confidence(0.95, df=1) - 12.706205) < 1e-4
    assert abs(t_from_confidence(0.95, df=2) - 4.302653) < 1e-4
    assert abs(t_from_confidence(0.95, df=29) - 2.045230) < 1e-4
    assert abs(t_from_confidence(0.99, df=2) - 9.924843) < 1e-4


def test_t_from_confidence_converges_to_z_for_large_df():
    # The t distribution's normal limit as df -> infinity.
    assert abs(t_from_confidence(0.95, df=100_000) - z_from_confidence(0.95)) < 1e-3


def test_t_from_confidence_exceeds_z_at_small_df():
    # The whole point of this fix: at small df, t is strictly wider than z.
    z = z_from_confidence(0.95)
    for df in (1, 2, 3, 5, 10):
        assert t_from_confidence(0.95, df=df) > z


def test_t_from_confidence_rejects_bad_inputs():
    with pytest.raises(ValueError):
        t_from_confidence(1.5, df=2)
    with pytest.raises(ValueError):
        t_from_confidence(0.95, df=0)
    with pytest.raises(ValueError):
        t_from_confidence(0.95, df=-1)


def test_normal_ci_at_m_samples_3_matches_t_distribution_not_normal():
    """The bead's own literal acceptance test: at m_samples=3 (df=2),
    `_normal_ci`'s interval width must match the Student-t calculation
    (t(2, .975) ≈ 4.303), not the normal z calculation (z ≈ 1.96) -- the
    normal approximation is roughly 2.2x too narrow at this sample size."""
    values = [0.10, 0.30, 0.50]  # m_samples=3
    n = len(values)
    mean = sum(values) / n
    variance = sum((v - mean) ** 2 for v in values) / (n - 1)
    stderr = math.sqrt(variance / n)

    lo, hi = _normal_ci(values, confidence=0.95)

    t_expected = t_from_confidence(0.95, df=n - 1)
    z_wrong = z_from_confidence(0.95)
    assert abs((hi - lo) - 2 * t_expected * stderr) < 1e-9
    # The old (incorrect) normal-quantile width must NOT match.
    assert abs((hi - lo) - 2 * z_wrong * stderr) > 1e-3
    assert lo == pytest.approx(max(-1.0, mean - t_expected * stderr))
    assert hi == pytest.approx(min(1.0, mean + t_expected * stderr))


def test_normal_ci_degenerate_cases_unchanged():
    """n=0, n=1, and zero-variance samples must still degenerate to a point
    interval exactly as before this fix -- the t-quantile path is only
    reached once there are >=2 samples with nonzero variance."""
    assert _normal_ci([], confidence=0.95) == (0.0, 0.0)
    assert _normal_ci([0.4], confidence=0.95) == (0.4, 0.4)
    # Genuinely-identical repeats degenerate to (near-)zero-width intervals
    # regardless of quantile -- pre-existing float noise (mean/variance
    # arithmetic on repeated 0.2s isn't bit-exact zero) means this is
    # approx, not exact, unchanged from before this fix.
    lo, hi = _normal_ci([0.2, 0.2, 0.2], confidence=0.95)
    assert lo == pytest.approx(0.2, abs=1e-6)
    assert hi == pytest.approx(0.2, abs=1e-6)


def test_shapley_ci_wiring_calls_normal_ci_with_m_samples_length_and_confidence(monkeypatch):
    """End-to-end: `BlameEngine.shapley_rank` at m_samples=3 must actually
    invoke `_normal_ci` (the function whose internals this item fixes) once
    per step, each time with exactly `m_samples` marginal-contribution
    values and the run's `confidence` -- confirming the fix is wired into
    the real Shapley path, not just correct in isolation. (The booking
    fixture's fully-scripted, deterministic perturb path means a step's 3
    repeats can come out with zero variance across them, in which case
    `_normal_ci` legitimately short-circuits before ever reaching
    `t_from_confidence` -- see `test_normal_ci_degenerate_cases_unchanged`
    -- so this test asserts the call shape, not that the t-quantile branch
    specifically fires; the exact t-vs-z math is proven directly by
    `test_normal_ci_at_m_samples_3_matches_t_distribution_not_normal`.)
    """
    import tracefork.blame as blame_mod

    real_normal_ci = blame_mod._normal_ci
    calls: list[tuple[int, float]] = []

    def spy(values: list[float], confidence: float) -> tuple[float, float]:
        calls.append((len(values), confidence))
        return real_normal_ci(values, confidence)

    monkeypatch.setattr(blame_mod, "_normal_ci", spy)

    tape = _record_booking(NEUTRAL_RESP, SUCCESS_RESP)
    oracle = StringMatchOracle(success_re=r"SUCCESS", failure_re=r"FAIL")

    def perturb_factory(step_idx: int) -> tuple[bytes, object]:
        return FAIL_RESP, ScriptedFakeLLM([SUCCESS_RESP])

    report = BlameEngine.shapley_rank(
        tape, _booking_agent, oracle, perturb_factory=perturb_factory, k=3, m_samples=3
    )
    assert len(report.results) == 2
    assert all(r.n_samples == 3 for r in report.results)
    assert calls == [(3, 0.95), (3, 0.95)]  # one call per step, m_samples values each


# ── binomial tail + Benjamini-Hochberg ────────────────────────────────────────


def test_binom_sf_ge_boundaries():
    assert binom_sf_ge(0, 5, 0.05) == 1.0  # P(X>=0) == 1
    assert binom_sf_ge(6, 5, 0.05) == 0.0  # impossible
    assert abs(binom_sf_ge(5, 5, 0.05) - 0.05**5) < 1e-12
    assert abs(binom_sf_ge(3, 5, 0.5) - 0.5) < 1e-12  # symmetric


def test_bh_selects_only_significant_step():
    # A decisive step (tiny p) among inert steps (p=1) is the responsible set.
    selected, qvals = benjamini_hochberg([3e-7, 1.0, 1.0, 1.0], q=0.10)
    assert selected == {0}
    assert qvals[0] <= 0.10
    assert all(qvals[i] > 0.10 for i in (1, 2, 3))


def test_bh_empty_and_all_null():
    assert benjamini_hochberg([], 0.1) == (set(), [])
    selected, _ = benjamini_hochberg([1.0, 1.0, 1.0], 0.1)
    assert selected == set()


def test_bh_qvalues_are_monotone_in_pvalue_order():
    pvals = [0.001, 0.002, 0.5, 0.9]
    _, qvals = benjamini_hochberg(pvals, 0.05)
    ordered = [qvals[i] for i in sorted(range(len(pvals)), key=lambda i: pvals[i])]
    assert ordered == sorted(ordered)


# ── three-valued (UNDEFINED) accounting ───────────────────────────────────────


class _RaisingTransport(httpx2.BaseTransport):
    """A tail transport that errors on use — turns a fork into an errored trial."""

    def handle_request(self, request: httpx2.Request) -> httpx2.Response:
        raise RuntimeError("tail transport unavailable")


def test_undefined_ambiguous_grade_not_counted_as_no_flip():
    """A tail whose outcome the oracle cannot grade is UNDEFINED, not a non-flip:
    it leaves the flip-rate denominator (valid_trials), and the divergence/UNDEFINED
    rate is surfaced as a trust flag."""
    tape = _record_booking(NEUTRAL_RESP, SUCCESS_RESP)
    oracle = StringMatchOracle(success_re=r"SUCCESS", failure_re=r"FAIL")

    # Perturb the FINAL step with an ungradeable response every trial.
    def perturb_factory(step_idx: int) -> tuple[bytes, object]:
        if step_idx == 1:
            return NEUTRAL_RESP, ScriptedFakeLLM([SUCCESS_RESP])
        return SUCCESS_RESP, ScriptedFakeLLM([SUCCESS_RESP])

    report = BlameEngine.rank(
        tape, _booking_agent, oracle, perturb_factory=perturb_factory, k=4, budget_usd=100.0
    )
    step1 = next(r for r in report.results if r.step_index == 1)
    assert step1.valid_trials == 0
    assert step1.undefined == 4
    assert step1.flip_rate == 0.0  # 0 / 0 → 0, NOT counted as 4 non-flips
    assert step1.divergence_rate == 1.0
    assert step1.trustworthy is False
    assert report.total_forks == 2 * 4  # every attempt still counted


def test_flip_rate_is_over_valid_trials_only():
    """Mixed FLIP + UNDEFINED trials: flip-rate uses valid trials as denominator."""
    tape = _record_booking(NEUTRAL_RESP, SUCCESS_RESP)
    oracle = StringMatchOracle(success_re=r"SUCCESS", failure_re=r"FAIL")

    calls = {"n": 0}

    def perturb_factory(step_idx: int) -> tuple[bytes, object]:
        if step_idx == 1:
            i = calls["n"]
            calls["n"] += 1
            # even trials flip (FAIL), odd trials ungradeable (UNDEFINED)
            resp = FAIL_RESP if i % 2 == 0 else NEUTRAL_RESP
            return resp, ScriptedFakeLLM([SUCCESS_RESP])
        return SUCCESS_RESP, ScriptedFakeLLM([SUCCESS_RESP])

    report = BlameEngine.rank(
        tape, _booking_agent, oracle, perturb_factory=perturb_factory, k=4, budget_usd=100.0
    )
    step1 = next(r for r in report.results if r.step_index == 1)
    assert step1.flips == 2
    assert step1.valid_trials == 2
    assert step1.undefined == 2
    assert step1.flip_rate == 1.0  # 2/2, not 2/4


def test_errored_fork_is_undefined_and_counted():
    """A fork whose tail transport raises is recorded as UNDEFINED (not swallowed
    into a non-flip); the trial is still counted in total_forks."""
    tape = _record_booking(NEUTRAL_RESP, SUCCESS_RESP)
    oracle = StringMatchOracle(success_re=r"SUCCESS", failure_re=r"FAIL")

    # Perturb the NON-final step so the agent must make a tail call — which errors.
    def perturb_factory(step_idx: int) -> tuple[bytes, object]:
        if step_idx == 0:
            return FAIL_RESP, _RaisingTransport()
        return SUCCESS_RESP, ScriptedFakeLLM([SUCCESS_RESP])

    report = BlameEngine.rank(
        tape, _booking_agent, oracle, perturb_factory=perturb_factory, k=3, budget_usd=100.0
    )
    step0 = next(r for r in report.results if r.step_index == 0)
    assert step0.undefined == 3
    assert step0.valid_trials == 0
    assert report.total_forks == 2 * 3


# ── FDR responsible set at the engine level ────────────────────────────────────


def test_responsible_set_fingers_causal_step():
    tape = _record_booking(NEUTRAL_RESP, SUCCESS_RESP)
    oracle = StringMatchOracle(success_re=r"SUCCESS", failure_re=r"FAIL")

    def perturb_factory(step_idx: int) -> tuple[bytes, object]:
        return FAIL_RESP, ScriptedFakeLLM([SUCCESS_RESP])

    report = BlameEngine.rank(
        tape, _booking_agent, oracle, perturb_factory=perturb_factory, k=5, budget_usd=100.0
    )
    assert report.responsible_set == [1]
    step1 = next(r for r in report.results if r.step_index == 1)
    step0 = next(r for r in report.results if r.step_index == 0)
    assert step1.responsible is True and step1.q_value <= report.fdr_q
    assert step0.responsible is False
    assert [r.step_index for r in report.responsible()] == [1]
    # top() stays a back-compat argmax accessor.
    assert report.top().step_index == 1


def test_untrustworthy_step_with_spurious_low_pvalue_never_responsible():
    """A step with too few valid trials (untrustworthy) but a spuriously tiny
    raw p-value (all-flip among a handful of valid trials) must NEVER enter the
    responsible set, even though its p-value alone would clear fdr_q — an
    untrustworthy step is excluded from BH's candidate set entirely, never
    occupying a correction slot."""
    tape = _record_booking(NEUTRAL_RESP, SUCCESS_RESP)
    oracle = StringMatchOracle(success_re=r"SUCCESS", failure_re=r"FAIL")

    calls = {"n": 0}

    def perturb_factory(step_idx: int) -> tuple[bytes, object]:
        if step_idx == 0:
            i = calls["n"]
            calls["n"] += 1
            # 2/10 trials flip, 8/10 are ungradeable (UNDEFINED): valid_trials=2,
            # trustworthy=False (valid/k=0.2 < default min_valid_fraction=0.5),
            # but p_value=binom_sf_ge(2, 2, 0.05) is spuriously tiny.
            tail_resp = FAIL_RESP if i < 2 else NEUTRAL_RESP
            return NEUTRAL_RESP, ScriptedFakeLLM([tail_resp])
        # step 1 (final): never flips -> p_value == 1.0, genuinely trustworthy.
        return SUCCESS_RESP, ScriptedFakeLLM([SUCCESS_RESP])

    report = BlameEngine.rank(
        tape, _booking_agent, oracle, perturb_factory=perturb_factory, k=10, budget_usd=100.0
    )
    step0 = next(r for r in report.results if r.step_index == 0)
    step1 = next(r for r in report.results if r.step_index == 1)

    assert step0.trustworthy is False
    assert step0.valid_trials == 2
    assert step0.p_value < 0.01  # spuriously low despite untrustworthy
    assert step0.responsible is False
    assert step0.q_value == 1.0
    assert 0 not in report.responsible_set
    assert step1.trustworthy is True


def test_excluding_untrustworthy_pvalue_tightens_neighbor_q_value():
    """Excluding an untrustworthy step's p-value from BH's input changes the
    actual candidate count `m`, not just a post-hoc field overwrite: the
    neighboring trustworthy step's recomputed q-value is strictly tighter than
    what naive whole-list BH (the pre-fix behavior) would have produced."""
    tape = _record_booking(NEUTRAL_RESP, SUCCESS_RESP)
    oracle = StringMatchOracle(success_re=r"SUCCESS", failure_re=r"FAIL")

    calls = {"n0": 0, "n1": 0}

    def perturb_factory(step_idx: int) -> tuple[bytes, object]:
        if step_idx == 0:
            i = calls["n0"]
            calls["n0"] += 1
            # 2/10 valid (NO_FLIP), 8/10 UNDEFINED -> untrustworthy, p_value=1.0.
            tail_resp = SUCCESS_RESP if i < 2 else NEUTRAL_RESP
            return NEUTRAL_RESP, ScriptedFakeLLM([tail_resp])
        # step 1 (final): 2/10 flip -> a genuine, non-trivial p-value < 1.0.
        j = calls["n1"]
        calls["n1"] += 1
        resp = FAIL_RESP if j < 2 else SUCCESS_RESP
        return resp, ScriptedFakeLLM([SUCCESS_RESP])

    report = BlameEngine.rank(
        tape, _booking_agent, oracle, perturb_factory=perturb_factory, k=10, budget_usd=100.0
    )
    step0 = next(r for r in report.results if r.step_index == 0)
    step1 = next(r for r in report.results if r.step_index == 1)
    assert step0.trustworthy is False
    assert step1.trustworthy is True
    assert step0.p_value == 1.0
    assert 0.0 < step1.p_value < 1.0

    # What naive whole-list BH (pre-fix behavior) would have produced.
    _, naive_qvals = benjamini_hochberg([step0.p_value, step1.p_value], report.fdr_q)
    naive_q_for_step1 = naive_qvals[1]

    assert step1.q_value < naive_q_for_step1


def test_all_trustworthy_rank_matches_naive_whole_list_bh():
    """Regression pin: when every step is trustworthy (today's common path),
    rank()'s BH output is byte-identical to naive whole-list BH — a no-op
    relative to the pre-fix behavior."""
    tape = _record_booking(NEUTRAL_RESP, SUCCESS_RESP)
    oracle = StringMatchOracle(success_re=r"SUCCESS", failure_re=r"FAIL")

    def perturb_factory(step_idx: int) -> tuple[bytes, object]:
        return FAIL_RESP, ScriptedFakeLLM([SUCCESS_RESP])

    report = BlameEngine.rank(
        tape, _booking_agent, oracle, perturb_factory=perturb_factory, k=5, budget_usd=100.0
    )
    assert all(r.trustworthy for r in report.results)
    by_step = sorted(report.results, key=lambda r: r.step_index)
    naive_selected, naive_qvals = benjamini_hochberg([r.p_value for r in by_step], report.fdr_q)
    for r in by_step:
        assert r.q_value == naive_qvals[r.step_index]
        assert r.responsible == (r.step_index in naive_selected)


# ── temporal (order-restricted) Shapley blame ─────────────────────────────────


def test_shapley_rank_basic_shape():
    """Two-step tape, both steps flip-capable: shapley values are within [-1, 1],
    each CI brackets its point estimate, and the run reports correct bookkeeping."""
    tape = _record_booking(NEUTRAL_RESP, SUCCESS_RESP)
    oracle = StringMatchOracle(success_re=r"SUCCESS", failure_re=r"FAIL")

    def perturb_factory(step_idx: int) -> tuple[bytes, object]:
        return FAIL_RESP, ScriptedFakeLLM([SUCCESS_RESP])

    report = BlameEngine.shapley_rank(
        tape, _booking_agent, oracle, perturb_factory=perturb_factory, k=3, m_samples=2
    )

    assert report.parent_outcome is True
    assert report.n_permutation_samples == 2
    assert len(report.results) == 2
    for r in report.results:
        assert -1.0 <= r.ci_lo <= r.shapley_value <= r.ci_hi <= 1.0
        assert r.n_samples == 2
    # step1 (the flip-decisive final step) should have the highest shapley value.
    assert report.top().step_index == 1


def test_shapley_rank_efficiency_axiom():
    """sum(shapley values) == v(full coalition) - v(empty coalition) == v(full),
    since v(empty) is definitionally 0 (no perturbation == the parent run)."""
    tape = _record_booking(NEUTRAL_RESP, SUCCESS_RESP)
    oracle = StringMatchOracle(success_re=r"SUCCESS", failure_re=r"FAIL")

    def perturb_factory(step_idx: int) -> tuple[bytes, object]:
        return FAIL_RESP, ScriptedFakeLLM([SUCCESS_RESP])

    report = BlameEngine.shapley_rank(
        tape, _booking_agent, oracle, perturb_factory=perturb_factory, k=3, m_samples=1
    )
    total = sum(r.shapley_value for r in report.results)
    last = next(r for r in report.results if r.step_index == 1)
    assert abs(total - last.coalition_flip_rate) < 1e-9


def test_shapley_rank_total_forks_matches_budget_formula():
    tape = _record_booking(NEUTRAL_RESP, SUCCESS_RESP)
    oracle = StringMatchOracle(success_re=r"SUCCESS", failure_re=r"FAIL")

    def perturb_factory(step_idx: int) -> tuple[bytes, object]:
        return FAIL_RESP, ScriptedFakeLLM([SUCCESS_RESP])

    k, m_samples = 4, 3
    report = BlameEngine.shapley_rank(
        tape, _booking_agent, oracle, perturb_factory=perturb_factory, k=k, m_samples=m_samples
    )
    # n_candidates * k * (1 + m_samples): one rank() pass (sufficiency) + m_samples
    # coalition-walk passes, each costing exactly as much as one rank() pass.
    assert report.total_forks == 2 * k * (1 + m_samples)


def test_shapley_rank_budget_exceeded_raises():
    tape = _record_booking(NEUTRAL_RESP, SUCCESS_RESP)
    oracle = StringMatchOracle(success_re=r"SUCCESS", failure_re=r"FAIL")

    def perturb_factory(step_idx: int) -> tuple[bytes, object]:
        return FAIL_RESP, ScriptedFakeLLM([SUCCESS_RESP])

    with pytest.raises(BudgetExceededError):
        BlameEngine.shapley_rank(
            tape,
            _booking_agent,
            oracle,
            perturb_factory=perturb_factory,
            k=100,
            m_samples=50,
            budget_usd=0.0,
        )


def test_budget_governor_coalition_samples_multiplies_estimate():
    tape = _record_booking(NEUTRAL_RESP, SUCCESS_RESP)
    base = BudgetGovernor.estimate(tape, k=10, cost_per_fork_usd=0.01)
    with_coalitions = BudgetGovernor.estimate(
        tape, k=10, cost_per_fork_usd=0.01, coalition_samples=3
    )
    assert with_coalitions.n_forks == base.n_forks * 4  # 1 + 3
    assert abs(with_coalitions.est_usd - base.est_usd * 4) < 1e-9
    # coalition_samples=0 is byte-for-byte the pre-existing estimate (back-compat).
    default = BudgetGovernor.estimate(tape, k=10, cost_per_fork_usd=0.01, coalition_samples=0)
    assert default == base


def test_budget_governor_async_batches_inflates_by_block_factorial():
    """A recorded batch of size b costs b! more per coalition_samples repeat
    (see BudgetGovernor.estimate's docstring); a falsy async_batches (the
    default) is byte-for-byte the pre-existing estimate."""
    tape = _record_booking(NEUTRAL_RESP, SUCCESS_RESP)
    base = BudgetGovernor.estimate(tape, k=10, cost_per_fork_usd=0.01, coalition_samples=3)
    with_batch = BudgetGovernor.estimate(
        tape, k=10, cost_per_fork_usd=0.01, coalition_samples=3, async_batches=[[0, 1]]
    )
    # multiplier goes from (1 + 3) = 4 to (1 + 3 * 2!) = 7.
    assert with_batch.n_forks == base.n_forks / 4 * 7
    assert with_batch.est_usd == pytest.approx(base.est_usd / 4 * 7)
    assert (
        BudgetGovernor.estimate(
            tape, k=10, cost_per_fork_usd=0.01, coalition_samples=3, async_batches=None
        )
        == base
    )
    assert (
        BudgetGovernor.estimate(
            tape, k=10, cost_per_fork_usd=0.01, coalition_samples=3, async_batches=[]
        )
        == base
    )


# ── the echo-fault discrimination test (the point of this PR) ────────────────
#
# Independent single-step flip-rate cannot separate a true root cause from a
# downstream step that merely re-expresses it: forking step 0 (the root fault)
# alone flips the outcome via the agent's own echo mechanism, but forking step 1
# alone — with step 0 left CLEAN — flips it too, because step 1's own forced
# response is itself gradeable as the flipped outcome. Both look equally causal
# under `rank()`. Coalition/Shapley asks the joint question instead: once step
# 0's perturbation is already in the coalition, does ALSO forcing step 1 raise
# the flip-rate any further? It does not (both alone already saturate at a full
# flip), so step 1's marginal contribution collapses to ~0 while step 0's stays
# at the full flip-rate — the temporal-Shapley value strictly discriminates the
# root cause from its downstream echo where single-step flip-rate ties them.


FAULT_RESP = make_text_response(f"FAIL — cancelled {FAULT_MARKER}")


def _echo_fault_perturb_factory(step_idx: int) -> tuple[bytes, object]:
    """Every candidate step's perturbation is *independently* flip-capable: the
    forced response is directly gradeable as FAIL (if it's the terminal
    exchange) AND carries FAULT_MARKER (if it's echoed into a later request,
    the fault-aware tail detects the marker and fails too). This is what makes
    steps 0 and 1 TIE under single-step flip-rate — the fixture proving the
    problem the coalition/Shapley engine exists to solve.
    """
    return FAULT_RESP, FaultAwareFakeLLM(
        normal_responses=[SUCCESS_RESP] * 10,
        fault_responses=[FAIL_RESP] * 10,
        fault_marker=FAULT_MARKER_BYTES,
    )


def test_single_step_flip_rate_ties_root_and_downstream_echo():
    """Ground truth for the fixture: `rank()` blames step0 (the root) and step1
    (which merely re-expresses it) with an IDENTICAL flip-rate — the tie."""
    tape = _record_booking(NEUTRAL_RESP, SUCCESS_RESP)
    oracle = StringMatchOracle(success_re=r"SUCCESS", failure_re=r"FAIL")

    report = BlameEngine.rank(
        tape,
        _booking_agent,
        oracle,
        perturb_factory=_echo_fault_perturb_factory,
        k=3,
        budget_usd=100.0,
    )
    step0 = next(r for r in report.results if r.step_index == 0)
    step1 = next(r for r in report.results if r.step_index == 1)
    assert step0.flip_rate == 1.0
    assert step1.flip_rate == 1.0
    assert step0.flip_rate == step1.flip_rate  # the tie single-step blame cannot break


def test_temporal_shapley_discriminates_root_from_echo():
    """The fix: coalition/temporal-Shapley credits step0 strictly higher than
    step1, even though `rank()` ties them (previous test)."""
    tape = _record_booking(NEUTRAL_RESP, SUCCESS_RESP)
    oracle = StringMatchOracle(success_re=r"SUCCESS", failure_re=r"FAIL")

    report = BlameEngine.shapley_rank(
        tape,
        _booking_agent,
        oracle,
        perturb_factory=_echo_fault_perturb_factory,
        k=3,
        m_samples=2,
        budget_usd=100.0,
    )
    step0 = next(r for r in report.results if r.step_index == 0)
    step1 = next(r for r in report.results if r.step_index == 1)

    # The root cause (step0) is fully credited; the downstream echo (step1)'s
    # marginal contribution collapses to ~0 once step0 is already perturbed.
    assert step0.shapley_value == 1.0
    assert step1.shapley_value == 0.0
    assert step0.shapley_value > step1.shapley_value  # the strict discrimination

    # Sufficiency alone does NOT discriminate (both are independently
    # flip-capable, matching the single-step tie) — only necessity does.
    assert step0.sufficiency is True
    assert step1.sufficiency is True
    assert step0.sufficiency_score == step1.sufficiency_score == 1.0

    # Necessity DOES discriminate: reverting step0 (dropping {0} back to {})
    # would undo the flip; reverting step1 (dropping {0,1} back to {0}) would not,
    # since step0 alone already saturates the flip-rate.
    assert step0.necessity is True
    assert step1.necessity is False

    assert report.top().step_index == 0


# ── boundary_guard confinement (tracefork-bge.1) ────────────────────────────


def _thread_spawning_agent(client: anthropic.Anthropic) -> str:
    """Spawns a thread before making any request — a boundary violation that
    trips only when `boundary_guard=True` is threaded down into ForkEngine."""
    threading.Thread(target=lambda: None).start()
    return _booking_agent(client)


def test_blame_rank_default_off_matches_existing_flip_rate_results():
    """Leaving boundary_guard at its default (False) must reproduce the exact
    flip-rate result `test_blame_engine_ranks_causal_step_highest` asserts —
    zero behavior change for existing callers that never pass the kwarg."""
    tape = _record_booking(NEUTRAL_RESP, SUCCESS_RESP)
    oracle = StringMatchOracle(success_re=r"SUCCESS", failure_re=r"FAIL")

    def perturb_factory(step_idx: int) -> tuple[bytes, object]:
        return FAIL_RESP, ScriptedFakeLLM([SUCCESS_RESP])

    report = BlameEngine.rank(
        tape,
        _booking_agent,
        oracle,
        perturb_factory=perturb_factory,
        k=3,
        budget_usd=100.0,
    )
    top = max(report.results, key=lambda r: r.flip_rate)
    assert top.step_index == 1
    assert top.flip_rate == 1.0
    step0 = next(r for r in report.results if r.step_index == 0)
    assert step0.flip_rate == 0.0


def test_blame_rank_boundary_guard_true_counts_violation_as_undefined():
    """A trial whose agent trips BoundaryGuard must be tallied UNDEFINED, never
    a silent NO_FLIP: every trial for every step is a violation here, so every
    step's flip_rate is 0.0 with zero valid trials (not a false "no effect")."""
    tape = _record_booking(NEUTRAL_RESP, SUCCESS_RESP)
    oracle = StringMatchOracle(success_re=r"SUCCESS", failure_re=r"FAIL")

    def perturb_factory(step_idx: int) -> tuple[bytes, object]:
        return FAIL_RESP, ScriptedFakeLLM([SUCCESS_RESP])

    report = BlameEngine.rank(
        tape,
        _thread_spawning_agent,
        oracle,
        perturb_factory=perturb_factory,
        k=3,
        budget_usd=100.0,
        boundary_guard=True,
    )
    assert report.total_forks == 2 * 3
    for r in report.results:
        assert r.valid_trials == 0
        assert r.undefined == r.trials == 3
        assert r.flip_rate == 0.0


def _stray_thread_booking_agent(client: anthropic.Anthropic) -> str:
    """Spawns a harmless stray thread, then behaves exactly like
    `_booking_agent` — unguarded, the thread spawn changes nothing observable."""
    threading.Thread(target=lambda: None).start()
    return _booking_agent(client)


def test_shapley_rank_forwards_boundary_guard_to_sufficiency_pass():
    """`shapley_rank`'s internal sufficiency pass is a `rank()` call on the
    SAME agent_fn as the coalition walk; boundary_guard must reach both. An
    unguarded run with a stray-thread agent reproduces the normal (nonzero)
    sufficiency_score baseline; the guarded run must drive it to 0.0 for every
    step, proving the sufficiency pass — not just the coalition walk — is
    actually guarded."""
    tape = _record_booking(NEUTRAL_RESP, SUCCESS_RESP)
    oracle = StringMatchOracle(success_re=r"SUCCESS", failure_re=r"FAIL")

    def perturb_factory(step_idx: int) -> tuple[bytes, object]:
        return FAIL_RESP, ScriptedFakeLLM([SUCCESS_RESP])

    baseline = BlameEngine.shapley_rank(
        tape,
        _stray_thread_booking_agent,
        oracle,
        perturb_factory=perturb_factory,
        k=2,
        m_samples=1,
    )
    step1_baseline = next(r for r in baseline.results if r.step_index == 1)
    assert step1_baseline.sufficiency_score == 1.0  # unguarded: the stray thread is harmless

    guarded = BlameEngine.shapley_rank(
        tape,
        _stray_thread_booking_agent,
        oracle,
        perturb_factory=perturb_factory,
        k=2,
        m_samples=1,
        boundary_guard=True,
    )
    for r in guarded.results:
        assert r.sufficiency_score == 0.0
        assert r.shapley_value == 0.0


# ── async_batches-aware coalition ordering (tracefork-bge.10) ──────────────


def test_shapley_rank_async_batches_none_matches_pre_existing_behavior():
    """Regression pin: leaving `async_batches` at its default (`None`), or
    passing it explicitly, must reproduce the EXACT numbers
    `test_temporal_shapley_discriminates_root_from_echo` already pins — the
    single-ordering algorithm is completely unchanged on this path."""
    tape = _record_booking(NEUTRAL_RESP, SUCCESS_RESP)
    oracle = StringMatchOracle(success_re=r"SUCCESS", failure_re=r"FAIL")

    for async_batches in (None, []):
        report = BlameEngine.shapley_rank(
            tape,
            _booking_agent,
            oracle,
            perturb_factory=_echo_fault_perturb_factory,
            k=3,
            m_samples=2,
            budget_usd=100.0,
            async_batches=async_batches,
        )
        step0 = next(r for r in report.results if r.step_index == 0)
        step1 = next(r for r in report.results if r.step_index == 1)
        assert step0.shapley_value == 1.0
        assert step1.shapley_value == 0.0
        assert step0.necessity is True
        assert step1.necessity is False
        assert report.top().step_index == 0


# ── _batch_blocks / _block_orderings (pure helpers) ─────────────────────────


def test_batch_blocks_all_singletons_when_no_batches():
    assert _batch_blocks(4, None) == [[0], [1], [2], [3]]
    assert _batch_blocks(4, []) == [[0], [1], [2], [3]]


def test_batch_blocks_orders_by_smallest_member():
    assert _batch_blocks(7, [[3, 4]]) == [[0], [1], [2], [3, 4], [5], [6]]
    assert _batch_blocks(5, [[1, 2]]) == [[0], [1, 2], [3], [4]]


def test_batch_blocks_rejects_overlapping_batches():
    with pytest.raises(ValueError, match="more than one"):
        _batch_blocks(5, [[0, 1], [1, 2]])


def test_batch_blocks_rejects_out_of_range_step():
    with pytest.raises(ValueError, match="out of range"):
        _batch_blocks(3, [[1, 5]])


def test_batch_blocks_rejects_single_member_batch():
    with pytest.raises(ValueError, match=">=2 distinct members"):
        _batch_blocks(3, [[1]])


def test_block_orderings_singleton_has_one_trivial_ordering():
    assert _block_orderings([2]) == [(2,)]


def test_block_orderings_covers_every_permutation_of_a_batch():
    assert set(_block_orderings([0, 1])) == {(0, 1), (1, 0)}
    assert set(_block_orderings([2, 5, 9])) == set(itertools.permutations([2, 5, 9]))


def test_coalition_trials_respect_the_batch_partial_order(monkeypatch):
    """Property: every coalition SET `shapley_rank` actually evaluates (spied
    directly off the real `_run_coalition_trials` calls a run makes) is
    consistent with the batch partial order — a step from a STRICTLY LATER
    block never appears in a coalition unless every member of every STRICTLY
    EARLIER block is already present too."""
    blocks = _batch_blocks(3, [[0, 1]])  # block0={0,1} (batch), block1={2}
    seen: list[tuple[int, ...]] = []
    original = BlameEngine._run_coalition_trials

    def _spy(tape, steps, *args, **kwargs):
        seen.append(tuple(sorted(steps)))
        return original(tape, steps, *args, **kwargs)

    monkeypatch.setattr(BlameEngine, "_run_coalition_trials", staticmethod(_spy))

    tape = _record_and_conjunction()
    oracle = StringMatchOracle(success_re=r"SUCCESS", failure_re=r"FAIL")
    BlameEngine.shapley_rank(
        tape,
        _and_conjunction_agent,
        oracle,
        perturb_factory=_and_conjunction_perturb_factory,
        k=1,
        m_samples=1,
        async_batches=[[0, 1]],
    )
    assert blocks == [[0, 1], [2]]  # the fixture this property is checked against
    assert seen  # the spy actually fired
    for coalition in seen:
        if 2 in coalition:
            assert 0 in coalition and 1 in coalition, (
                f"step2 (later block) present without both of block0's members: {coalition}"
            )


# ── the synthetic 2-member-batch conjunction fixture ────────────────────────
#
# A 3-exchange tape: steps 0 and 1 form ONE concurrent batch (an AND-
# conjunction — the terminal step 2 only fails once BOTH markers are in its
# accumulated request); step 2 is never asserted on (same caveat as
# `competing_faults.py`'s FINAL role — forcing the terminal exchange directly
# bypasses the tail's own adjudication). Without `async_batches`, the single
# fixed ordering `(0, 1, 2)` under-credits step 0 exactly like
# `competing_faults.py`'s documented GATE limitation; with it, both halves
# converge to equal (0.5) credit — the fix this bead ships.

_AND_GATE_MARKER = b"AND_GATE_MARK"
_AND_PAYLOAD_MARKER = b"AND_PAYLOAD_MARK"


def _and_conjunction_agent(client: anthropic.Anthropic) -> str:
    r0 = client.messages.create(
        model="claude-sonnet-4-6", max_tokens=100, messages=[{"role": "user", "content": "start"}]
    )
    text0 = r0.content[0].text
    r1 = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=100,
        messages=[
            {"role": "user", "content": "start"},
            {"role": "assistant", "content": text0},
            {"role": "user", "content": "next"},
        ],
    )
    text1 = r1.content[0].text
    r2 = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=100,
        messages=[
            {"role": "user", "content": "start"},
            {"role": "assistant", "content": text0},
            {"role": "user", "content": "next"},
            {"role": "assistant", "content": text1},
            {"role": "user", "content": "finish"},
        ],
    )
    return r2.content[0].text


def _record_and_conjunction() -> Tape:
    fake = ScriptedFakeLLM([NEUTRAL_RESP, NEUTRAL_RESP, SUCCESS_RESP])
    tape = Tape()
    transport = TraceforkTransport("record", tape, fake)
    client = anthropic.Anthropic(
        api_key="sk-ant-fake",
        http_client=httpx2.Client(transport=transport),
        max_retries=0,
    )
    _and_conjunction_agent(client)
    return tape


class _AndConjunctionTail(httpx2.BaseTransport):
    """The one failure rule: FAIL iff BOTH markers are present anywhere in the
    (already-cumulative) request body — a genuine AND, never anything else."""

    def handle_request(self, request: httpx2.Request) -> httpx2.Response:
        body = request.content
        fails = _AND_GATE_MARKER in body and _AND_PAYLOAD_MARKER in body
        content = FAIL_RESP if fails else SUCCESS_RESP
        return httpx2.Response(200, headers={"content-type": "application/json"}, content=content)


def _and_conjunction_perturb_factory(step_idx: int) -> tuple[bytes, object]:
    if step_idx == 0:
        return make_text_response(f"gate {_AND_GATE_MARKER.decode()}"), _AndConjunctionTail()
    if step_idx == 1:
        return make_text_response(f"payload {_AND_PAYLOAD_MARKER.decode()}"), _AndConjunctionTail()
    return NEUTRAL_RESP, _AndConjunctionTail()


def test_single_ordering_undercredits_the_earlier_half_of_a_conjunction():
    """Baseline (no async_batches): the fixed (0, 1, 2) walk credits ONLY the
    later-joining half (step 1), exactly the documented limitation."""
    tape = _record_and_conjunction()
    oracle = StringMatchOracle(success_re=r"SUCCESS", failure_re=r"FAIL")

    report = BlameEngine.shapley_rank(
        tape,
        _and_conjunction_agent,
        oracle,
        perturb_factory=_and_conjunction_perturb_factory,
        k=1,
        m_samples=2,
    )
    gate = next(r for r in report.results if r.step_index == 0)
    payload = next(r for r in report.results if r.step_index == 1)
    assert gate.necessity is False
    assert payload.necessity is True


@pytest.mark.parametrize("m_samples", [1, 2, 4])
def test_async_batches_credits_both_halves_of_a_symmetric_conjunction(m_samples):
    """The fix: telling `shapley_rank` steps 0 and 1 raced (`async_batches=
    [[0, 1]]`) makes it average BOTH join orders EXACTLY every repeat,
    converging both halves to equal (0.5) necessity credit — unlike the
    sequential case above, and — unlike a round-robin-across-repeats design
    would be — regardless of `m_samples`, including `m_samples=1`."""
    tape = _record_and_conjunction()
    oracle = StringMatchOracle(success_re=r"SUCCESS", failure_re=r"FAIL")

    report = BlameEngine.shapley_rank(
        tape,
        _and_conjunction_agent,
        oracle,
        perturb_factory=_and_conjunction_perturb_factory,
        k=1,
        m_samples=m_samples,
        async_batches=[[0, 1]],
    )
    gate = next(r for r in report.results if r.step_index == 0)
    payload = next(r for r in report.results if r.step_index == 1)
    assert gate.necessity is True
    assert payload.necessity is True
    assert gate.shapley_value == pytest.approx(0.5)
    assert payload.shapley_value == pytest.approx(0.5)


# ── detect_conjunctions: the opt-in but-for check ──────────────────────────


def _conjunction_report(**kwargs):
    kwargs.setdefault("perturb_factory", _and_conjunction_perturb_factory)
    kwargs.setdefault("k", 1)
    kwargs.setdefault("m_samples", 2)
    return BlameEngine.shapley_rank(
        _record_and_conjunction(),
        _and_conjunction_agent,
        StringMatchOracle(success_re=r"SUCCESS", failure_re=r"FAIL"),
        **kwargs,
    )


def _step(report, i):
    return next(r for r in report.results if r.step_index == i)


@pytest.mark.parametrize("m_samples", [1, 2, 4])
def test_conjunction_check_credits_both_halves_on_a_sequential_tape(m_samples):
    report = _conjunction_report(m_samples=m_samples, detect_conjunctions=True)
    gate = _step(report, 0)
    assert gate.necessity is True
    assert _step(report, 1).necessity is True
    assert gate.shapley_value == 0.0
    assert gate.but_for_score == 1.0
    assert gate.necessity_score == 1.0
    assert "not the cause" not in gate.interpretation
    assert report.conjunction == (0, 1)


def test_conjunction_check_is_off_by_default():
    omitted = _conjunction_report()
    off = _conjunction_report(detect_conjunctions=False)
    assert omitted == off
    assert omitted.conjunction == ()
    assert all(r.but_for_score is None for r in omitted.results)
    tape = _record_and_conjunction()
    assert BudgetGovernor.estimate(tape, k=2, coalition_samples=2) == BudgetGovernor.estimate(
        tape, k=2, coalition_samples=2, detect_conjunctions=False
    )


def _chain_agent(n: int):
    def agent(client: anthropic.Anthropic) -> str:
        messages: list[dict] = [{"role": "user", "content": "start"}]
        text = ""
        for turn in range(n):
            resp = client.messages.create(
                model="claude-sonnet-4-6", max_tokens=100, messages=list(messages)
            )
            text = resp.content[0].text
            messages.append({"role": "assistant", "content": text})
            if turn < n - 1:
                messages.append({"role": "user", "content": "next"})
        return text

    return agent


def _record_chain(n: int) -> Tape:
    tape = Tape()
    fake = ScriptedFakeLLM([NEUTRAL_RESP] * (n - 1) + [SUCCESS_RESP])
    client = anthropic.Anthropic(
        api_key="sk-ant-fake",
        http_client=httpx2.Client(transport=TraceforkTransport("record", tape, fake)),
        max_retries=0,
    )
    _chain_agent(n)(client)
    return tape


class _RuleTail(httpx2.BaseTransport):
    """FAIL iff `fails(request body)`; counts every real (billed) tail call."""

    def __init__(self, fails, calls: list[int]) -> None:
        self._fails = fails
        self._calls = calls

    def handle_request(self, request: httpx2.Request) -> httpx2.Response:
        messages = json.loads(request.content)["messages"]
        self._calls.append(sum(m["role"] == "assistant" for m in messages))  # turn index
        content = FAIL_RESP if self._fails(request.content) else SUCCESS_RESP
        return httpx2.Response(200, headers={"content-type": "application/json"}, content=content)


def _chain_factory(marked: tuple[int, ...], fails, calls: list[int]):
    def factory(step_idx: int) -> tuple[bytes, object]:
        resp = make_text_response(f"<m{step_idx}>") if step_idx in marked else NEUTRAL_RESP
        return resp, _RuleTail(fails, calls)

    return factory


def _all_marks(*steps: int):
    return lambda body: all(f"<m{s}>".encode() in body for s in steps)


def _chain_report(n: int, marked: tuple[int, ...], fails, calls: list[int], **kwargs):
    kwargs.setdefault("k", 1)
    kwargs.setdefault("m_samples", 2)
    tape = kwargs.pop("tape", None) or _record_chain(n)
    return BlameEngine.shapley_rank(
        tape,
        _chain_agent(n),
        StringMatchOracle(success_re=r"SUCCESS", failure_re=r"FAIL"),
        perturb_factory=_chain_factory(marked, fails, calls),
        budget_usd=1_000_000.0,
        **kwargs,
    )


def test_conjunction_estimate_is_an_upper_bound_on_real_tail_calls():
    n = 8
    tape = _record_chain(n)
    price = BudgetGovernor.estimate(tape, k=1).est_usd / sum(n - 1 - i for i in range(n))
    exceeded_default = False
    cases = [((0, p), None) for p in range(1, n - 1)]
    cases += [((0, 3), [[2, 3]]), ((0, 1, 2, 3), [[2, 3, 4]])]
    for marked, batches in cases:
        calls: list[int] = []
        report = _chain_report(
            n,
            marked,
            _all_marks(*marked),
            calls,
            k=2,
            async_batches=batches,
            detect_conjunctions=True,
        )
        on = BudgetGovernor.estimate(
            tape,
            k=2,
            coalition_samples=2,
            async_batches=batches,
            detect_conjunctions=True,
        )
        off = BudgetGovernor.estimate(tape, k=2, coalition_samples=2, async_batches=batches)
        assert set(marked) <= set(report.conjunction)
        assert len(calls) <= round(on.est_usd / price), (marked, batches)
        assert report.total_forks <= on.n_forks
        exceeded_default |= len(calls) > round(off.est_usd / price)
    assert exceeded_default  # the new term is needed, not just slack


def test_conjunction_check_pins_the_recorded_bytes_without_extra_tail_calls(monkeypatch):
    from tracefork.fork import ForkEngine

    seen: list[dict[int, bytes]] = []
    original = ForkEngine.fork_coalition

    def _spy(tape, spec, *args, **kwargs):
        branch = original(tape, spec, *args, **kwargs)
        seen.append({iv.step: iv.mutated_response for iv in spec.interventions})
        assert len(branch.delta_tape.exchanges) == len(tape.exchanges) - spec.first_step
        assert branch.tail_recorded == len(tape.exchanges) - spec.first_step - len(seen[-1])
        return branch

    monkeypatch.setattr(ForkEngine, "fork_coalition", staticmethod(_spy))
    _conjunction_report(m_samples=1, detect_conjunctions=True)
    reverted = seen[-1]  # walk, then control, then one reverted trial
    assert sorted(reverted) == [0, 1]
    assert reverted[0] == _record_and_conjunction().exchange(0)[1] == NEUTRAL_RESP
    assert reverted[1] != NEUTRAL_RESP
    assert seen[-2][0] != NEUTRAL_RESP


def test_conjunction_check_budget_raises_before_any_trial():
    tape = _record_and_conjunction()
    off = BudgetGovernor.estimate(tape, k=1, coalition_samples=2)
    on = BudgetGovernor.estimate(tape, k=1, coalition_samples=2, detect_conjunctions=True)
    assert off.est_usd < on.est_usd
    budget = (off.est_usd + on.est_usd) / 2
    _conjunction_report(budget_usd=budget)

    def _never(step_idx: int) -> tuple[bytes, object]:
        raise AssertionError("no trial may run")

    with pytest.raises(BudgetExceededError):
        _conjunction_report(budget_usd=budget, detect_conjunctions=True, perturb_factory=_never)


@pytest.mark.parametrize("broken", ["control", "reverted"])
def test_conjunction_check_gives_no_credit_on_undefined_trials(monkeypatch, broken):
    original = BlameEngine._run_coalition_trials
    walk_calls = 3  # one per step per repeat, m_samples=1
    seen: list[int] = []

    def _spy(*args, **kwargs):
        tally = original(*args, **kwargs)
        seen.append(1)
        is_control = len(seen) == walk_calls + 1
        is_reverted = bool(kwargs.get("pinned"))
        if (broken == "control" and is_control) or (broken == "reverted" and is_reverted):
            return type(tally)(undefined=1)
        return tally

    monkeypatch.setattr(BlameEngine, "_run_coalition_trials", staticmethod(_spy))
    report = _conjunction_report(m_samples=1, detect_conjunctions=True)
    assert _step(report, 0).but_for_score is None
    assert _step(report, 0).necessity is False
    assert report.conjunction == ()


def test_conjunction_check_measures_against_a_fresh_control(monkeypatch):
    """The walk's failing value was selected for being high, so a control that
    comes back clean must cancel the credit (not be replaced by the walk's 1.0)."""
    original = BlameEngine._run_coalition_trials
    calls: list[frozenset[int]] = []

    def _spy(*args, **kwargs):
        tally = original(*args, **kwargs)
        calls.append(kwargs.get("pinned") or frozenset())
        if len(calls) == 4:  # after the walk's 3 calls: the control
            return type(tally)(no_flips=1)
        return tally

    monkeypatch.setattr(BlameEngine, "_run_coalition_trials", staticmethod(_spy))
    report = _conjunction_report(m_samples=1, detect_conjunctions=True)
    assert calls[3] == frozenset()
    assert calls[4] == frozenset({0})
    assert _step(report, 0).but_for_score == 0.0
    assert _step(report, 0).necessity is False
    assert report.conjunction == ()


def test_conjunction_check_leaves_interchangeable_causes_uncredited():
    def fails(body: bytes) -> bool:
        return (b"<m0>" in body or b"<m1>" in body) and b"<m2>" in body

    report = _chain_report(4, (0, 1, 2), fails, [], detect_conjunctions=True)
    assert _step(report, 0).necessity is False
    assert _step(report, 1).necessity is False
    assert _step(report, 2).necessity is True
    assert report.conjunction == ()


def test_conjunction_check_credits_an_earlier_step_before_an_async_batch():
    report = _chain_report(
        5, (0, 2), _all_marks(0, 2), [], async_batches=[[2, 3]], detect_conjunctions=True
    )
    assert _step(report, 0).necessity is True
    assert _step(report, 0).but_for_score == 1.0
    assert _step(report, 1).necessity is False
    assert _step(report, 3).necessity is False
    assert report.conjunction == (0, 2)


def test_conjunction_check_progress_ticks_match_total_forks():
    ticks: list[tuple[int, int]] = []
    report = _conjunction_report(
        k=2, detect_conjunctions=True, progress=lambda c, t: ticks.append((c, t))
    )
    assert [c for c, _ in ticks] == list(range(1, report.total_forks + 1))
    assert all(c <= t for c, t in ticks)


# ── request matcher (canonicalizing / redacting parent tapes) ────────────────
#
# `BlameEngine.rank()`/`shapley_rank()` fork every candidate step through
# `ForkEngine`. A tape recorded through a non-identity `RequestMatcher` (e.g.
# `redacting_matcher()`) stores the CANONICAL form of each request; if the
# engine doesn't thread that same matcher into its own fork calls, every
# trial diverges and the step's `flip_rate` silently reads as 0.0 -- a
# deceptive non-flip reading is what `trustworthy`/`divergence_rate` exist to
# catch, but a caller that only glances at `flip_rate` would be misled.

SINGLE_STEP_SUCCESS = make_text_response("SUCCESS — booking confirmed")
SINGLE_STEP_FAIL = make_text_response("FAIL — no flights available")


def _single_step_agent_rotating_key(client: anthropic.Anthropic) -> str:
    """One-turn agent whose only per-call variation is a fresh idempotency
    key on every real invocation -- exactly the volatile body field
    `redacting_matcher()` is built to strip before hashing."""
    r = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=100,
        messages=[{"role": "user", "content": "book a flight"}],
        extra_body={"idempotency_key": uuid.uuid4().hex},
    )
    return r.content[0].text


def _record_single_step_redacting_tape(resp: bytes) -> Tape:
    """Record with `redacting_matcher()` so the tape stores the CANONICAL
    (idempotency-key-stripped) request form, not the raw body."""
    fake = ScriptedFakeLLM([resp])
    tape = Tape()
    transport = TraceforkTransport("record", tape, fake, matcher=redacting_matcher())
    client = anthropic.Anthropic(
        api_key="sk-ant-fake",
        http_client=httpx2.Client(transport=transport),
        max_retries=0,
    )
    _single_step_agent_rotating_key(client)
    return tape


def test_blame_rank_without_matcher_silently_reads_zero_on_a_redacting_tape():
    """Negative control: `BlameEngine.rank()` with no `matcher=` against a
    tape recorded through `redacting_matcher()` cannot compare fingerprints
    correctly, so every trial diverges. The step's `flip_rate` reads as a
    deceptive 0.0 -- only `trustworthy=False`/`divergence_rate=1.0` reveal
    this is total data loss, not a measured non-flip."""
    tape = _record_single_step_redacting_tape(SINGLE_STEP_SUCCESS)
    oracle = StringMatchOracle(success_re=r"SUCCESS", failure_re=r"FAIL")

    def perturb_factory(step_idx: int) -> tuple[bytes, object]:
        return SINGLE_STEP_FAIL, ScriptedFakeLLM([])

    report = BlameEngine.rank(
        tape,
        _single_step_agent_rotating_key,
        oracle,
        perturb_factory=perturb_factory,
        k=3,
        budget_usd=100.0,
    )

    assert len(report.results) == 1
    step0 = report.results[0]
    assert step0.flip_rate == 0.0
    assert step0.valid_trials == 0
    assert step0.trustworthy is False
    assert step0.divergence_rate == 1.0


def test_blame_rank_honors_matcher_and_recovers_the_true_flip_rate():
    """The fix: threading the SAME matcher the tape was recorded with lets
    every trial's fork succeed, recovering the genuine flip-rate (perturbing
    the tape's only step to FAIL always flips SUCCESS -> FAIL) instead of
    the silent 0.0/all-UNDEFINED reading above."""
    tape = _record_single_step_redacting_tape(SINGLE_STEP_SUCCESS)
    oracle = StringMatchOracle(success_re=r"SUCCESS", failure_re=r"FAIL")

    def perturb_factory(step_idx: int) -> tuple[bytes, object]:
        return SINGLE_STEP_FAIL, ScriptedFakeLLM([])

    report = BlameEngine.rank(
        tape,
        _single_step_agent_rotating_key,
        oracle,
        perturb_factory=perturb_factory,
        k=3,
        budget_usd=100.0,
        matcher=redacting_matcher(),
    )

    assert len(report.results) == 1
    step0 = report.results[0]
    assert step0.flip_rate == 1.0
    assert step0.valid_trials == 3
    assert step0.trustworthy is True
    assert step0.divergence_rate == 0.0


def test_blame_rank_matcher_none_default_preserves_existing_behavior():
    """`matcher=None` (the implicit default) must leave `rank()`'s behavior
    byte-identical to every pre-existing test_blame.py case (all recorded
    with the implicit identity matcher)."""
    tape = _record_booking(NEUTRAL_RESP, SUCCESS_RESP)
    oracle = StringMatchOracle(success_re=r"SUCCESS", failure_re=r"FAIL")

    def perturb_factory(step_idx: int) -> tuple[bytes, object]:
        return FAIL_RESP, ScriptedFakeLLM([SUCCESS_RESP])

    report = BlameEngine.rank(
        tape,
        _booking_agent,
        oracle,
        perturb_factory=perturb_factory,
        k=3,
        budget_usd=100.0,
        matcher=None,
    )
    top = max(report.results, key=lambda r: r.flip_rate)
    assert top.step_index == 1
    assert top.flip_rate == 1.0


# ── estimates price each tail call by its own recorded usage ────────────────


def _usage_tape(inputs: list[int], models: list[str] | None = None) -> Tape:
    tape = Tape()
    for i, tokens in enumerate(inputs):
        model = models[i] if models else SONNET
        tape.append_exchange(
            json.dumps({"model": model}).encode(),
            make_text_response("x", input_tokens=tokens, output_tokens=0),
        )
    return tape


@pytest.mark.parametrize(
    "inputs", [[1000 * (1 + 10 * i) for i in range(20)], [1000 * (20 - i) for i in range(20)]]
)
def test_estimate_weights_each_tail_call_by_its_own_usage(inputs):
    """Forking step i bills steps after i, so step j is billed j times per k."""
    in_rate, _ = pricing.get_rates(SONNET)
    expected = 3 * sum(j * tokens * in_rate for j, tokens in enumerate(inputs))
    assert BudgetGovernor.estimate(_usage_tape(inputs), k=3).est_usd == pytest.approx(expected)


def test_estimate_prices_each_step_by_its_own_model():
    tape = _usage_tape([1000, 1000, 1000], models=[SONNET, SONNET, OPUS])
    sonnet, _ = pricing.get_rates(SONNET)
    opus, _ = pricing.get_rates(OPUS)
    expected = 1000 * sonnet + 2 * 1000 * opus
    assert BudgetGovernor.estimate(tape, k=1).est_usd == pytest.approx(expected)


def test_a_recorded_zero_is_not_replaced_by_a_byte_estimate():
    assert BudgetGovernor.estimate(_usage_tape([0, 0, 0]), k=1).est_usd == 0.0


@pytest.mark.parametrize(
    "inputs,batches",
    [
        ([5000, 100, 100, 100, 90_000, 100], None),
        ([100, 90_000, 100, 100, 100, 100], [[1, 2]]),  # expensive first member
        ([100, 100, 100, 100, 100, 90_000], [[2, 3, 4]]),
        ([90_000, 100, 100, 100, 100, 100], [[0, 1]]),
        ([100, 90_000, 100, 80_000, 100, 100], [[1, 3]]),
    ],
)
def test_shapley_estimate_covers_billed_cost_with_uneven_usage(inputs, batches):
    """Price every real tail call at its own step's cost, for the sufficiency
    pass, the (batch-averaged) walk and the but-for phase together."""
    n = len(inputs)
    tape = _record_chain(n)
    for i, tokens in enumerate(inputs):  # same content, different recorded usage
        req, resp = tape.exchange(i)
        data = json.loads(resp)
        data["usage"] = {"input_tokens": tokens, "output_tokens": 0}
        tape.exchanges[i] = (req, json.dumps(data).encode())
    in_rate, _ = pricing.get_rates(SONNET)

    calls: list[int] = []
    _chain_report(
        n,
        (0, 3),
        _all_marks(0, 3),
        calls,
        k=2,
        tape=tape,
        async_batches=batches,
        detect_conjunctions=True,
    )
    billed = sum(inputs[turn] * in_rate for turn in calls)
    estimate = BudgetGovernor.estimate(
        tape, k=2, coalition_samples=2, async_batches=batches, detect_conjunctions=True
    )
    assert billed <= estimate.est_usd * (1 + 1e-9)
