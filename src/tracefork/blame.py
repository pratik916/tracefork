"""Blame engine: rank each exchange by causal flip-rate with confidence intervals.

The causal question is "if step *i* had gone differently, how often would the
run's *outcome* change?" Answering it honestly requires re-running the agent,
not just rewriting the tape: perturbing step *i*'s response changes every
request the agent makes afterward. So for each candidate step we:

  1. fork the recorded run at *i* with a perturbed response — the prefix is
     replayed from the parent tape for $0 and the agent is re-run from there
     (`ForkEngine.fork`);
  2. grade the resulting outcome with an `Oracle`;
  3. classify the trial as **FLIP** (graded outcome differs from the parent
     run's), **NO_FLIP** (same, determinate outcome), or **UNDEFINED** (the fork
     diverged, errored, or produced an ungradeable outcome).

`flip_rate = flips / valid_trials` is computed over *valid* trials only — a fork
that diverged or errored is **not** a silent non-flip, because divergence
probability grows with tape depth and would otherwise under-blame deep steps.
Each step surfaces its per-step divergence/UNDEFINED rate as a trust flag.

Confidence intervals for the flip-rate proportion are pluggable
(`proportion_ci`): Wilson (default), Jeffreys, Clopper-Pearson, and
Agresti-Coull, all with correct 0-flip / all-flip boundary handling and a
configurable confidence level. Instead of a raw argmax over noisy proportions,
the "responsible set" is chosen by a Benjamini-Hochberg FDR-controlled,
one-sided binomial test of each step's flip-rate against a chance-flip null —
run only over TRUSTWORTHY steps' p-values (BH's FDR guarantee requires a
fixed candidate set; an untrustworthy step, with too few valid trials to be a
meaningful estimate, never occupies a correction slot and keeps
`q_value=1.0`/`responsible=False` unconditionally, however low its raw
p-value happens to be).

`BudgetGovernor` estimates the fork count and dollar cost before any spend.

The engine is agent- and domain-agnostic: the caller supplies `agent_fn` (the
same agent that produced the tape) and a `perturb_factory(step) -> (response,
tail_transport)`. In tests and the offline validation suite, `tail_transport`
is a scripted fake (zero cost); for a live run it is `None`, so the
counterfactual tail hits the real API under the budget cap.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum, StrEnum
from statistics import NormalDist
from typing import Any, Protocol, cast

import httpx2

from . import pricing
from .boundary_guard import ConfinementSpec
from .constants import SONNET
from .errors import TraceforkError
from .fork import (
    BranchSpec,
    CoalitionSpec,
    ForkEngine,
    MissingCredentialError,
    StepIntervention,
)
from .matcher import RequestMatcher
from .nondet import find_divergence
from .observability import instrument
from .plugins import ORACLE_GROUP, Registry
from .providers import (
    ProviderAdapter,
    default_adapter,
    detect_provider,
    get_adapter,
    registered_providers,
)
from .tape import Tape

__all__ = [
    "z_from_confidence",
    "t_from_confidence",
    "binom_sf_ge",
    "fisher_worse",
    "fisher_min_p",
    "benjamini_hochberg",
    "CIMethod",
    "wilson_ci",
    "proportion_ci",
    "Oracle",
    "StringMatchOracle",
    "ORACLE_REGISTRY",
    "register_oracle",
    "get_oracle",
    "registered_oracles",
    "load_oracle_entry_points",
    "TrialOutcome",
    "FlipRateResult",
    "BlameReport",
    "ShapleyResult",
    "ShapleyReport",
    "BlameEstimate",
    "ConfinementRisk",
    "BudgetExceededError",
    "BudgetGovernor",
    "PricedExchange",
    "priced_exchanges",
    "exchange_costs",
    "BlameEngine",
]


# ── Statistical primitives (pure-python, no scipy) ──────────────────────────


def z_from_confidence(confidence: float) -> float:
    """Two-sided critical z for a confidence level, e.g. 0.95 → ≈1.95996."""
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    return NormalDist().inv_cdf(1.0 - (1.0 - confidence) / 2.0)


def _betacf(a: float, b: float, x: float) -> float:
    """Continued-fraction expansion for the incomplete beta (Lentz's method)."""
    maxit = 300
    eps = 1e-15
    fpmin = 1e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, maxit + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _reg_incomplete_beta(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b) ∈ [0, 1]."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    front = math.exp(lbeta + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def _beta_ppf(q: float, a: float, b: float) -> float:
    """Inverse CDF (quantile) of a Beta(a, b) via monotone bisection."""
    if q <= 0.0:
        return 0.0
    if q >= 1.0:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(128):
        mid = 0.5 * (lo + hi)
        if _reg_incomplete_beta(a, b, mid) < q:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def t_from_confidence(confidence: float, df: int) -> float:
    """Two-sided critical t for a confidence level at `df` degrees of freedom,
    e.g. `t_from_confidence(0.95, df=2)` → ≈4.303. Converges to
    `z_from_confidence` as `df` grows large (the t distribution's normal
    limit) -- at the small sample counts `_normal_ci` actually sees
    (`m_samples` repeats, typically 2-3), using the normal z-quantile instead
    understates the interval width by roughly 2x.

    Derived from the standard two-sided-tail identity relating the
    Student-t distribution to the regularized incomplete beta function
    (Abramowitz & Stegun 26.7.1):

        P(|T| > t) = I_{df/(df+t^2)}(df/2, 1/2)   for t >= 0

    so the critical t solving `P(|T| > t_crit) = 1 - confidence` is
    recovered by inverting the incomplete beta at `x = df/(df+t_crit^2)` via
    the SAME `_beta_ppf` bisection `proportion_ci`'s Jeffreys/Clopper-Pearson
    backends above already use (reuse, not a new numerical method), then
    solving `x = df/(df+t^2)` for `t`.
    """
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    if df < 1:
        raise ValueError(f"t distribution requires df >= 1, got {df}")
    alpha = 1.0 - confidence
    x = _beta_ppf(alpha, df / 2.0, 0.5)
    if x <= 0.0:
        return math.inf
    return math.sqrt(df * (1.0 - x) / x)


def binom_sf_ge(k: int, n: int, p: float) -> float:
    """Upper-tail binomial probability P(X ≥ k) for X ~ Binomial(n, p).

    Exact summation — blame trial counts (``n`` = valid trials) are small.
    """
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    total = 0.0
    for j in range(k, n + 1):
        total += math.comb(n, j) * (p**j) * ((1.0 - p) ** (n - j))
    return min(1.0, max(0.0, total))


def fisher_worse(base_successes: int, base_n: int, cand_successes: int, cand_n: int) -> float:
    """One-sided Fisher exact p-value for H1 "the candidate succeeds less often"."""
    total = base_successes + cand_successes
    ways = math.comb(base_n + cand_n, total)
    tail = sum(
        math.comb(cand_n, x) * math.comb(base_n, total - x)
        for x in range(max(0, total - base_n), cand_successes + 1)
    )
    return tail / ways


def fisher_min_p(base_n: int, cand_n: int) -> float:
    """The smallest p ``fisher_worse`` can return at these sample sizes."""
    return 1 / math.comb(base_n + cand_n, base_n)


def benjamini_hochberg(pvalues: list[float], q: float) -> tuple[set[int], list[float]]:
    """Benjamini-Hochberg FDR procedure.

    Returns ``(selected_indices, qvalues)`` where ``qvalues`` are the
    step-up-adjusted p-values (monotone) and ``selected_indices`` is the blamed
    set at false-discovery-rate ``q`` (equivalently ``{i : qvalue_i ≤ q}``).
    """
    m = len(pvalues)
    if m == 0:
        return (set(), [])
    order = sorted(range(m), key=lambda i: pvalues[i])
    qvals = [1.0] * m
    prev = 1.0
    for rank in range(m, 0, -1):
        idx = order[rank - 1]
        adj = min(prev, pvalues[idx] * m / rank)
        qvals[idx] = min(1.0, adj)
        prev = qvals[idx]
    selected = {i for i in range(m) if qvals[i] <= q}
    return (selected, qvals)


# ── Proportion confidence intervals (pluggable) ─────────────────────────────


class CIMethod(StrEnum):
    """Backend for the flip-rate proportion confidence interval."""

    WILSON = "wilson"
    JEFFREYS = "jeffreys"
    CLOPPER_PEARSON = "clopper_pearson"
    AGRESTI_COULL = "agresti_coull"


def wilson_ci(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score confidence interval for a proportion (default 95%)."""
    if n == 0:
        return (0.0, 1.0)
    p = successes / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    spread = (z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))) / denom
    # Snap the analytically-exact boundaries (x=0 -> lo=0, x=n -> hi=1); the
    # closed form yields ~1e-17 float dust there that differs across platforms.
    lo = 0.0 if successes == 0 else max(0.0, centre - spread)
    hi = 1.0 if successes == n else min(1.0, centre + spread)
    return (lo, hi)


def proportion_ci(
    successes: int,
    n: int,
    *,
    method: CIMethod = CIMethod.WILSON,
    confidence: float = 0.95,
    z: float | None = None,
) -> tuple[float, float]:
    """Confidence interval for a binomial proportion.

    ``method`` selects the backend; ``confidence`` (or an explicit critical
    ``z``) sets the level. All backends handle the 0-flip / all-flip boundary
    counts where blame trials cluster: Wilson, Jeffreys and Clopper-Pearson pin
    the touched end to 0 or 1 exactly (the opposite end stays strictly inside
    (0, 1)); Agresti-Coull only clips its bounds to [0, 1], so its touched end
    can land slightly off 0 or 1.
    """
    if n <= 0:
        return (0.0, 1.0)
    if successes < 0 or successes > n:
        raise ValueError(f"successes {successes} out of range [0, {n}]")

    if z is not None:
        zz = z
        conf = 2.0 * NormalDist().cdf(zz) - 1.0
    else:
        conf = confidence
        zz = z_from_confidence(conf)
    alpha = 1.0 - conf

    if method is CIMethod.WILSON:
        return wilson_ci(successes, n, zz)

    if method is CIMethod.AGRESTI_COULL:
        n_t = n + zz * zz
        p_t = (successes + zz * zz / 2.0) / n_t
        margin = zz * math.sqrt(p_t * (1.0 - p_t) / n_t)
        return (max(0.0, p_t - margin), min(1.0, p_t + margin))

    if method is CIMethod.JEFFREYS:
        a = successes + 0.5
        b = n - successes + 0.5
        lo = 0.0 if successes == 0 else _beta_ppf(alpha / 2.0, a, b)
        hi = 1.0 if successes == n else _beta_ppf(1.0 - alpha / 2.0, a, b)
        return (lo, hi)

    # CLOPPER_PEARSON (exact, conservative)
    lo = 0.0 if successes == 0 else _beta_ppf(alpha / 2.0, successes, n - successes + 1)
    hi = 1.0 if successes == n else _beta_ppf(1.0 - alpha / 2.0, successes + 1, n - successes)
    return (lo, hi)


def _normal_ci(values: list[float], confidence: float) -> tuple[float, float]:
    """Mean ± t·(sample standard error) confidence interval over repeated
    estimates of a quantity bounded to ``[-1, 1]`` (a Shapley marginal
    contribution is the difference of two flip-rate proportions, each in
    ``[0, 1]``). Degenerates to a point interval at ``[mean, mean]`` when there
    are fewer than two samples or the samples have zero variance — an honest
    reflection of a deterministic estimator (e.g. a fully-scripted offline
    trial), not a bug.

    Uses the Student-t quantile at ``df = n - 1`` (``t_from_confidence``),
    not the normal z-quantile: at the small ``m_samples`` repeat counts this
    is actually called with (typically 2-3), the sample standard error
    itself is a noisy estimate of the true standard error, and the t
    distribution's heavier tails correctly widen the interval to account for
    that extra uncertainty (e.g. t(2, .975) ≈ 4.303 vs z ≈ 1.96 — the normal
    approximation understates this interval by roughly 2.2x). The name
    ``_normal_ci`` is legacy (kept so the one caller below and this item's
    own acceptance criteria don't need renaming); despite the name, this has
    never used a literal normal quantile since this fix.
    """
    n = len(values)
    if n == 0:
        return (0.0, 0.0)
    mean = sum(values) / n
    if n < 2:
        return (max(-1.0, mean), min(1.0, mean))
    variance = sum((v - mean) ** 2 for v in values) / (n - 1)
    stderr = math.sqrt(variance / n)
    if stderr == 0.0:
        return (max(-1.0, mean), min(1.0, mean))
    t = t_from_confidence(confidence, df=n - 1)
    return (max(-1.0, mean - t * stderr), min(1.0, mean + t * stderr))


# ── Oracle protocol ─────────────────────────────────────────────────────────


class Oracle(Protocol):
    def grade(self, output: str) -> bool | None: ...


class StringMatchOracle:
    """Grades by regex match: True=success, False=failure, None=ambiguous."""

    def __init__(self, *, success_re: str, failure_re: str) -> None:
        import re

        self._success = re.compile(success_re)
        self._failure = re.compile(failure_re)

    def grade(self, output: str) -> bool | None:
        if self._success.search(output):
            return True
        if self._failure.search(output):
            return False
        return None


# ── Oracle registry ─────────────────────────────────────────────────────────
#
# Stores *classes* (factories), not ready instances: unlike a provider adapter
# or a request matcher, every Oracle implementation so far (`StringMatchOracle`)
# needs domain-specific constructor arguments (the success/failure regexes),
# so there is no sensible zero-arg default instance to register. A caller
# does `get_oracle("string_match")(success_re=..., failure_re=...)`.

ORACLE_REGISTRY: Registry[type[Oracle]] = Registry(ORACLE_GROUP, kind="oracle", stores_classes=True)
ORACLE_REGISTRY.register("string_match", StringMatchOracle)


def register_oracle(name: str, oracle_cls: type[Oracle]) -> None:
    """Register an ``Oracle`` factory (a class) under ``name``."""
    ORACLE_REGISTRY.register(name, oracle_cls)


def get_oracle(name: str = "string_match") -> type[Oracle]:
    """Look up a registered ``Oracle`` factory by name (default: ``StringMatchOracle``)."""
    return ORACLE_REGISTRY.get_or_raise(name)


def registered_oracles() -> list[str]:
    """Sorted names of all registered ``Oracle`` factories."""
    return ORACLE_REGISTRY.names()


def load_oracle_entry_points(
    *, allow: frozenset[str] | set[str] | None = None, allow_all: bool = False
) -> list[str]:
    """Opt-in: discover third-party oracles advertised under the
    ``tracefork.oracles`` entry-point group (see ``plugins.py`` for the
    security-gating contract — nothing loads unless explicitly allowlisted).
    """
    return ORACLE_REGISTRY.load_entry_points(allow=allow, allow_all=allow_all)


# ── Trial outcomes ───────────────────────────────────────────────────────────


class TrialOutcome(Enum):
    """Three-valued result of a single blame fork trial."""

    FLIP = "flip"
    NO_FLIP = "no_flip"
    UNDEFINED = "undefined"


# ── Result types ────────────────────────────────────────────────────────────


@dataclass
class FlipRateResult:
    step_index: int
    flip_rate: float
    ci_lo: float
    ci_hi: float
    flips: int
    trials: int  # total trials attempted (k) — kept for back-compat
    interpretation: str = ""
    # Three-valued accounting: the CI/flip-rate denominator is ``valid_trials``.
    valid_trials: int = 0
    undefined: int = 0
    divergences: int = 0
    divergence_rate: float = 0.0  # undefined / trials — the per-step trust flag
    trustworthy: bool = True
    # FDR responsible-set membership.
    p_value: float = 1.0
    q_value: float = 1.0
    responsible: bool = False


@dataclass
class BlameReport:
    results: list[FlipRateResult]
    k: int
    total_forks: int
    parent_outcome: bool | None = None
    est_cost_usd: float = 0.0
    ci_method: CIMethod = CIMethod.WILSON
    confidence: float = 0.95
    null_flip_rate: float = 0.05
    fdr_q: float = 0.10
    responsible_set: list[int] = field(default_factory=list)
    confinement_risk: ConfinementRisk | None = None

    def top(self) -> FlipRateResult | None:
        """Highest-flip-rate step (back-compat argmax accessor)."""
        if not self.results:
            return None
        return max(self.results, key=lambda r: r.flip_rate)

    def responsible(self) -> list[FlipRateResult]:
        """FDR-controlled blamed set, ordered by ascending q-value."""
        chosen = [r for r in self.results if r.responsible]
        chosen.sort(key=lambda r: (r.q_value, -r.flip_rate))
        return chosen


@dataclass
class ShapleyResult:
    """One step's temporal-Shapley causal credit, plus necessity/sufficiency."""

    step_index: int
    shapley_value: float
    ci_lo: float
    ci_hi: float
    n_samples: int
    # v({0..i}) and v({0..i-1}) — the "full"/"base" coalition flip-rates the
    # marginal contribution is the difference of (averaged over n_samples).
    coalition_flip_rate: float = 0.0
    base_flip_rate: float = 0.0
    interpretation: str = ""
    # Necessity: would reverting step i's perturbation (dropping the coalition
    # back to the smaller prefix) restore the parent outcome? Read off the same
    # marginal jump: necessity_score IS the shapley_value (how much the
    # coalition's flip-rate falls if step i is reverted). Under
    # `detect_conjunctions=True`, a step tested by the but-for check instead
    # gets max(shapley_value, but_for_score).
    necessity: bool = False
    necessity_score: float = 0.0
    # Sufficiency: does injecting ONLY step i into an otherwise-clean run flip
    # it? This is exactly the classic single-step flip-rate (`rank()`'s
    # per-step trial, reused rather than recomputed).
    sufficiency: bool = False
    sufficiency_score: float = 0.0
    # How much the failing prefix's flip-rate falls when ONLY this step is put
    # back to its recorded response. `None` means not tested.
    but_for_score: float | None = None


@dataclass
class ShapleyReport:
    results: list[ShapleyResult]
    n_permutation_samples: int
    k: int
    total_forks: int
    parent_outcome: bool | None = None
    est_cost_usd: float = 0.0
    confidence: float = 0.95
    confinement_risk: ConfinementRisk | None = None
    # "Conjunction detected": the credited conjuncts plus the pivot block's
    # necessary members, sorted. Empty if the but-for check credited nothing.
    conjunction: tuple[int, ...] = ()

    def top(self) -> ShapleyResult | None:
        """Highest-Shapley-value step (argmax accessor, mirrors BlameReport.top())."""
        if not self.results:
            return None
        return max(self.results, key=lambda r: r.shapley_value)


@dataclass
class BlameEstimate:
    n_candidates: int
    n_forks: int
    est_usd: float


@dataclass(frozen=True)
class ConfinementRisk:
    """Pure disclosure of a prospective blame run's trial count and whether it
    will run under a `ConfinementSpec` (see `boundary_guard.py`) — never a gate,
    unlike `BlameEstimate`'s dollar cost (which `rank()`/`shapley_rank()` DO
    raise `BudgetExceededError` against). Surfaced by
    `BudgetGovernor.confinement_risk()` and attached to `BlameReport`/
    `ShapleyReport` so a caller sees, before or alongside spend, exactly how
    many re-executed-agent trials ran unconfined."""

    projected_trials: int
    confined: bool
    note: str


# ── BudgetGovernor ──────────────────────────────────────────────────────────


class BudgetExceededError(RuntimeError, TraceforkError):
    """Raised when a blame run's estimated cost exceeds the caller's budget."""


def _adapters() -> list[ProviderAdapter]:
    """Every registered provider adapter, the default (Anthropic) one first."""
    default = default_adapter()
    others = [get_adapter(name) for name in registered_providers() if name != default.name]
    return [default, *others]


def _request_model(tape: Tape, i: int, adapter: ProviderAdapter) -> str | None:
    """The model ``adapter`` reads from exchange ``i``'s request body or URL."""
    url = tape.request_urls[i] if i < len(tape.request_urls) else None
    return adapter.detect_model(tape.exchanges[i][0], request_url=url)


def _detect_model(tape: Tape) -> str:
    """Best-effort model id from the recorded requests (defaults to Sonnet).

    Tries the default (Anthropic) adapter first, across every exchange
    (paired with that exchange's recorded `request_urls[i]`, though Anthropic
    ignores it) — the EXACT pre-existing order/result, so every Anthropic-tape
    caller is unaffected. Only when the default adapter finds nothing on any
    exchange does this fall through to every OTHER registered adapter (each
    tried with the same paired URL), so a Bedrock/Gemini tape — whose model id
    lives in the URL, not the body — can auto-resolve its real model instead
    of silently defaulting to Sonnet pricing."""
    for adapter in _adapters():
        for i in range(len(tape.exchanges)):
            if m := _request_model(tape, i, adapter):
                return m
    return SONNET


@dataclass(frozen=True)
class PricedExchange:
    """One recorded exchange as priced: who served it, which model, the tokens
    it reported (estimated when it reported none) and what they cost."""

    provider: str | None
    model: str
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    cache_write_tokens: int
    cache_cost_usd: float
    cost_usd: float


def priced_exchanges(
    tape: Tape, model: str | None = None, *, provider: str | None = None
) -> list[PricedExchange]:
    """Price each recorded exchange by its own provider, model and usage.

    The provider is ``provider``, else the one ``detect_provider`` reads. The
    model is ``model`` if given; else the first candidate with a listed rate
    (or, failing that, the first) among the one named by the request body or
    URL, then by the response; else a model another exchange of the same
    provider resolved; else a default that never names another vendor's model.
    A token count the response never reported falls back to ~4 bytes per token
    (a recorded 0 stays 0). Cache reads and writes are priced as recorded.
    """
    if provider is not None:
        get_adapter(provider)  # an unknown name raises before any work
    adapters = _adapters()
    rows: list[tuple[str | None, str | None, pricing.RecordedUsage, int, int]] = []
    for i, (req, resp) in enumerate(tape.exchanges):
        url = tape.request_urls[i] if i < len(tape.request_urls) else None
        served_by = provider or detect_provider(req, resp, url)
        ordered = sorted(adapters, key=lambda a: a.name != served_by)  # stable
        usage = pricing.parse_usage(resp)
        in_tok, out_tok = usage.input_tokens, usage.output_tokens
        resolved = model
        if resolved is None:
            named: list[Any] = [_request_model(tape, i, a) for a in ordered]
            named.append(pricing.parse_response_model(resp))
            candidates = [m for m in named if isinstance(m, str) and m]
        else:
            candidates = [resolved]
        if not candidates or in_tok is None or out_tok is None:
            # Adapters read what `parse_usage` does not know (plugin formats).
            for adapter in ordered:
                try:
                    norm = adapter.parse_response(resp)
                except Exception:
                    continue
                if isinstance(norm.model, str) and norm.model:
                    candidates.append(norm.model)
                in_tok = norm.input_tokens if in_tok is None else in_tok
                out_tok = norm.output_tokens if out_tok is None else out_tok
        if resolved is None and candidates:
            listed = (m for m in candidates if not pricing.is_fallback_model(m))
            resolved = next(listed, candidates[0])
        in_tok = max(1, len(req) // 4) if in_tok is None else in_tok
        out_tok = max(1, len(resp) // 4) if out_tok is None else out_tok
        rows.append((served_by, resolved, usage, in_tok, out_tok))

    by_provider: dict[str | None, str] = {}
    for served_by, resolved, *_ in rows:
        if resolved is not None:
            by_provider.setdefault(served_by, resolved)

    priced: list[PricedExchange] = []
    for served_by, resolved, usage, in_tok, out_tok in rows:
        resolved = resolved or by_provider.get(served_by)
        if resolved is None:
            if served_by is None:
                resolved = _detect_model(tape)
            else:
                resolved = SONNET if served_by == default_adapter().name else "unknown"

        in_rate, out_rate = pricing.get_rates(resolved)
        read_rate, write_rate = pricing.get_cache_rates(resolved)
        one_hour = usage.cache_write_1h_tokens
        cost = (
            in_tok * in_rate
            + out_tok * out_rate
            + usage.cache_read_tokens * read_rate
            + (usage.cache_write_tokens - one_hour) * write_rate
            + one_hour * in_rate * pricing.CACHE_WRITE_MULTIPLIER_1H
        )
        cache_cost = (
            usage.cache_read_tokens * read_rate
            + (usage.cache_write_tokens - one_hour) * write_rate
            + one_hour * in_rate * pricing.CACHE_WRITE_MULTIPLIER_1H
        )
        priced.append(
            PricedExchange(
                provider=served_by,
                model=resolved,
                input_tokens=in_tok,
                output_tokens=out_tok,
                cache_read_tokens=usage.cache_read_tokens,
                cache_write_tokens=usage.cache_write_tokens,
                cache_cost_usd=cache_cost,
                cost_usd=cost,
            )
        )
    return priced


def exchange_costs(tape: Tape, model: str | None = None) -> list[float]:
    """USD to make each recorded call again, one figure per exchange -- see
    ``priced_exchanges`` for how the model and tokens are resolved."""
    return [p.cost_usd for p in priced_exchanges(tape, model)]


def _pass_costs(costs: list[float], blocks: list[list[int]]) -> tuple[float, float]:
    """``(one walk, worst but-for repeat)`` in USD over ``blocks``.

    The walk bills, for each member joining a block's coalition, every later
    block plus the block's not-yet-joined members (on average half of the
    others), for one join order; `_block_cost_factor` accounts for the rest.
    All-singleton blocks give ``sum_i`` of the cost of the steps after ``i``,
    which is also one `rank()` pass. A but-for repeat makes at most ``c + 1``
    evaluations over a failing prefix of ``c >= 2`` steps, each billing at
    most the steps after it.
    """
    after = total = worst = 0.0
    seen = len(costs)
    for block in reversed(blocks):
        own = sum(costs[s] for s in block)
        total += len(block) * after + (len(block) - 1) / 2 * own
        if seen >= 2:
            worst = max(worst, (seen + 1) * after)
        after += own
        seen -= len(block)
    return total, worst


class BudgetGovernor:
    @staticmethod
    def estimate(
        tape: Tape,
        *,
        k: int,
        model: str | None = None,
        cost_per_fork_usd: float | None = None,
        coalition_samples: int = 0,
        async_batches: list[list[int]] | None = None,
        detect_conjunctions: bool = False,
    ) -> BlameEstimate:
        """Estimate the dollar cost of a blame run.

        Only the counterfactual *tail* hits the API — the replayed prefix and the
        mutated step itself cost $0. Forking step ``i`` records ``n-1-i`` tail
        calls, and each is priced by what ITS OWN step recorded
        (`exchange_costs`), so step ``j`` is billed ``j * k`` times. Pass
        ``cost_per_fork_usd`` to override with a flat per-fork figure instead.

        This is an upper-leaning estimate from the recording, not a hard cap. A
        counterfactual tail can make more calls, write longer outputs or grow
        larger contexts than were recorded, and nothing re-checks spend mid-run.
        Cache reads are priced as recorded, though a fork's first live call may
        find a cold cache and pay the write rate. Long-context price tiers,
        regional surcharges and server-tool fees are not modelled, and an
        exchange with no recorded usage is sized at ~4 bytes per token.

        ``coalition_samples`` prices ``BlameEngine.shapley_rank``'s temporal
        Shapley walk: each of its ``m_samples`` repeats re-evaluates a prefix
        coalition ``{0..i}`` for every step ``i`` — the SAME ``sum_i (n-1-i)``
        tail-cost shape as a single-step ``rank()`` pass — plus one more pass for
        the single-step sufficiency check, so the total multiplies the base
        estimate by ``(1 + coalition_samples)``. The default ``0`` reproduces the
        exact pre-existing estimate (``rank()``'s callers are unaffected).

        ``async_batches`` (default ``None``, pass ``shapley_rank``'s own
        parameter of the same name straight through) prices its exact-average
        walk over an unordered batch (see ``_block_orderings``): a batch of
        size ``b`` is walked ``b!`` times instead of once, inflating JUST that
        batch's own positions' billed cost by ``b!``. `_block_cost_factor`
        returns the largest such factor across every batch (``1`` if
        `async_batches` is falsy); the code multiplies the whole
        ``coalition_samples`` term (the Shapley-walk passes, not the single
        sufficiency pass) by it — a safe, if loose, upper
        bound on the true per-position-varying total — every individual
        position's own inflation is at most this maximum, so the true total
        (a sum of individually-inflated terms) is never larger than this
        formula's own (uniformly-inflated) sum. Real spend never outruns this
        pre-flight estimate.

        ``detect_conjunctions`` adds ``shapley_rank``'s but-for phase. It tests
        one pivot: with ``c`` steps in the failing prefix, each repeat makes at
        most ``c + 1`` coalition evaluations (a control plus one per candidate),
        each with at most ``n - c`` tail calls. The pivot is unknown before the
        run, so the term takes the worst ``c``: ``(n + 1)`` evaluations for the
        fork count and, for cost, the largest ``(c + 1)`` times the cost of the
        steps after the prefix, both times ``coalition_samples * k``.
        It is not multiplied by the batch factor.
        """
        n_candidates = len(tape.exchanges)
        multiplier = 1 + max(0, coalition_samples) * _block_cost_factor(async_batches)
        n_forks = n_candidates * k * multiplier
        but_for_trials = 0
        if detect_conjunctions and coalition_samples > 0 and n_candidates >= 2:
            but_for_trials = coalition_samples * k
        n_forks += but_for_trials * (n_candidates + 1)
        if cost_per_fork_usd is not None:
            est_usd = n_forks * cost_per_fork_usd
        else:
            costs = exchange_costs(tape, model)
            single, _ = _pass_costs(costs, _batch_blocks(n_candidates, None))
            est_usd = k * single
            if coalition_samples > 0:
                walk, worst = _pass_costs(costs, _batch_blocks(n_candidates, async_batches))
                est_usd += k * coalition_samples * _block_cost_factor(async_batches) * walk
                est_usd += but_for_trials * worst
        return BlameEstimate(n_candidates=n_candidates, n_forks=n_forks, est_usd=est_usd)

    @staticmethod
    def confinement_risk(
        tape: Tape,
        *,
        k: int,
        coalition_samples: int = 0,
        async_batches: list[list[int]] | None = None,
        confinement: ConfinementSpec | None = None,
        detect_conjunctions: bool = False,
    ) -> ConfinementRisk:
        """Disclose the projected trial count and confinement status of a
        prospective blame run — pure disclosure, never a gate: unlike
        `estimate()`'s `est_usd > budget_usd` -> `BudgetExceededError` cost
        check, this never raises.

        `projected_trials` reuses `estimate(...).n_forks` — the exact real
        trial count `rank()` will run (`n_candidates * k`), and a documented
        loose upper bound for `shapley_rank()` (the temporal-Shapley walk's
        true per-repeat/per-block trial count varies; see `estimate`'s own
        `coalition_samples`/`async_batches` multiplier docs). `confined` is
        simply whether a `ConfinementSpec` was passed; `note` is a short,
        CLI-echoable phrase spelling out the risk.
        """
        projected_trials = BudgetGovernor.estimate(
            tape,
            k=k,
            coalition_samples=coalition_samples,
            async_batches=async_batches,
            detect_conjunctions=detect_conjunctions,
        ).n_forks
        confined = confinement is not None
        if confined:
            assert confinement is not None  # narrows for mypy; confined implies not-None
            note = (
                f"CONFINED: {projected_trials} projected trial(s) will run under "
                f"ConfinementSpec(writable_roots={confinement.writable_roots!r}, "
                f"allowed_hosts={confinement.allowed_hosts!r})."
            )
        else:
            note = (
                f"UNCONFINED: {projected_trials} projected trial(s) will run with no "
                "filesystem-write or network-egress restriction — pass confinement= "
                "to declare a writable-roots/allowed-hosts surface."
            )
        return ConfinementRisk(projected_trials=projected_trials, confined=confined, note=note)


# ── outcome extraction ────────────────────────────────────────────────────────


def _outcome_text(resp_bytes: bytes) -> str:
    """Extract the assistant's text from a recorded response via the provider
    adapter, falling back to the decoded raw bytes when it is not parseable JSON."""
    try:
        norm = get_adapter().parse_response(resp_bytes)
    except Exception:
        return resp_bytes.decode(errors="replace")
    return norm.first_text()


def _interpret(flip_rate: float) -> str:
    if flip_rate >= 0.7:
        return "decisive — this step caused it"
    if flip_rate >= 0.3:
        return "suggestive"
    return "diffuse — not the cause"


# ── async_batches-aware coalition ordering ──────────────────────────────────
#
# `shapley_rank`'s temporal-Shapley walk collapses to one valid permutation
# `(0, 1, ..., n-1)` when the tape is a strict causal chain (every step's
# predecessor set is exactly its full prefix). `tape.async_batches` (see
# `transport.py`) records the ONE place that assumption is too strong: a
# genuinely-concurrent, fully-overlapping asyncio fan-out, whose members have
# no causal order relative to EACH OTHER (though every one of them still
# causally follows everything strictly before the batch, and precedes
# everything strictly after it). `_batch_blocks` turns that recorded metadata
# into an ordered partition — "blocks" — of step indices: a batch becomes one
# block whose members may appear in ANY relative order; every other step is
# its own singleton block, pinned exactly where the tape puts it.
#
# `shapley_rank`'s per-repeat walk resolves the blocks in that fixed (tape-
# respecting) sequence. A singleton block extends the coalition by its one
# member exactly as the pre-existing algorithm always has. A multi-member
# block computes the EXACT marginal contribution of each of its members by
# averaging over EVERY ONE of `_block_orderings(block)`'s `len(block)!`
# internal join orders (holding everything outside the block fixed) — the
# local Shapley value of that small sub-game (Castro et al.'s permutation-
# sampling estimator generalized to a DAG's partial order, but computed
# exactly rather than Monte-Carlo-sampled, since a recorded concurrency batch
# is small in every fixture this engine is exercised against). This is
# DELIBERATELY not "sample one random/round-robin order per `m_samples`
# repeat": that would make correctness depend on `m_samples` being large (or
# even) enough to balance across orders by chance, which a caller choosing
# `m_samples=1` for speed would silently break. Exact averaging makes the
# result identical regardless of `m_samples` — matching every OTHER existing
# case in this engine, whose correctness has never depended on `m_samples`
# for these deterministic fixtures; `m_samples` only ever adds independent
# repeats to build a genuine confidence interval from real trial noise.
#
# Whenever `async_batches` is falsy (`None`/empty — every existing caller),
# `_batch_blocks` returns all-singleton blocks, so every block in the walk is
# a singleton and this reduces to the exact `(0, ..., n-1)` walk every
# repeat, unconditionally — the byte-for-byte pre-existing behavior.


def _batch_blocks(n: int, async_batches: list[list[int]] | None) -> list[list[int]]:
    """Partition step indices ``0..n-1`` into order-respecting blocks: each
    entry of ``async_batches`` becomes one block (its members are mutually
    unordered); every step not covered by any batch is its own singleton
    block. Blocks are returned in ascending order of their smallest member,
    matching tape order.

    Raises ``ValueError`` if a batch index is out of range, a batch has fewer
    than two members or repeats a member, or two batches share a step — `async_batches`
    is meant to be `Tape.async_batches` (whose entries `transport.py` already
    only ever logs as non-overlapping, >=2-member, fully-concurrent spans),
    but this is a public parameter, so a caller-supplied list is validated
    defensively too, the same way `CoalitionSpec.__post_init__` validates its
    own input rather than trusting the caller.
    """
    if not async_batches:
        return [[i] for i in range(n)]
    covered: dict[int, int] = {}
    for batch_idx, batch in enumerate(async_batches):
        members = sorted(set(batch))
        if len(members) < 2 or len(members) != len(batch):
            raise ValueError(f"async_batches[{batch_idx}] must have >=2 distinct members: {batch}")
        for step in members:
            if not 0 <= step < n:
                raise ValueError(f"async_batches[{batch_idx}] step {step} out of range [0, {n})")
            if step in covered:
                raise ValueError(
                    f"step {step} appears in more than one async_batches entry "
                    f"({covered[step]} and {batch_idx})"
                )
            covered[step] = batch_idx
    blocks: list[list[int]] = [[i] for i in range(n) if i not in covered]
    blocks.extend(sorted(set(batch)) for batch in async_batches)
    blocks.sort(key=lambda block: block[0])
    return blocks


def _block_orderings(block: list[int]) -> list[tuple[int, ...]]:
    """All join orders whose telescoping marginals get averaged for one
    block's EXACT local Shapley value: a singleton block has exactly one
    (trivial) ordering; a multi-member (unordered async-batch) block has
    every one of its ``math.factorial(len(block))`` permutations.
    """
    if len(block) == 1:
        return [tuple(block)]
    return list(itertools.permutations(block))


def _block_cost_factor(async_batches: list[list[int]] | None) -> int:
    """Worst-case per-repeat cost multiplier `shapley_rank`'s exact-average
    walk introduces over the pre-existing single-order algorithm: a
    multi-member block of size ``b`` is walked ``b!`` times (once per
    internal ordering, see `_block_orderings`) instead of once, so its own
    positions' billed cost is inflated by exactly ``b!``. Returns the LARGEST
    such factor across every batch (or ``1`` if `async_batches` is falsy) —
    a single conservative multiplier applied to the whole ``coalition_samples``
    (Shapley-walk) term of the estimate is a safe (if loose) upper bound on the true,
    per-position-varying total, since every individual position's own
    inflation is at most this maximum (see `BudgetGovernor.estimate`).
    """
    if not async_batches:
        return 1
    return max(math.factorial(len(set(batch))) for batch in async_batches)


# ── BlameEngine ─────────────────────────────────────────────────────────────


@dataclass
class _StepTally:
    """Per-step three-valued trial accounting."""

    flips: int = 0
    no_flips: int = 0
    undefined: int = 0
    divergences: int = 0

    @property
    def valid(self) -> int:
        return self.flips + self.no_flips


#: Runs one coalition somewhere other than `ForkEngine` (`joint_blame.py`) and
#: returns the tape whose last response is graded.
_CoalitionFork = Callable[[CoalitionSpec, "httpx2.BaseTransport | None"], Tape]


def _check_coalition_fork(
    coalition_fork: _CoalitionFork | None,
    boundary_guard: bool,
    confinement: ConfinementSpec | None,
) -> None:
    if coalition_fork is not None and (boundary_guard or confinement is not None):
        raise ValueError("boundary_guard and confinement do not apply to a coalition_fork")


class BlameEngine:
    """Ranks exchanges by causal flip-rate."""

    @staticmethod
    @instrument("tracefork.blame.rank")
    def rank(
        tape: Tape,
        agent_fn: Callable[..., Any],  # the SAME agent
        oracle: Oracle,
        *,
        perturb_factory: Callable[[int], tuple[bytes, object]],
        k: int = 10,
        budget_usd: float = 5.0,
        api_key: str | None = None,
        ci_method: CIMethod = CIMethod.WILSON,
        confidence: float = 0.95,
        ci_z: float | None = None,
        null_flip_rate: float = 0.05,
        fdr_q: float = 0.10,
        min_valid_fraction: float = 0.5,
        boundary_guard: bool = False,
        confinement: ConfinementSpec | None = None,
        matcher: RequestMatcher | None = None,
        progress: Callable[[int, int], None] | None = None,
        coalition_fork: _CoalitionFork | None = None,
    ) -> BlameReport:
        """Fork each exchange `k` times with a perturbed response and measure how
        often the graded outcome flips relative to the parent run.

        `perturb_factory(step_idx)` returns `(mutated_response_bytes,
        tail_transport)`, where `tail_transport` serves the counterfactual tail
        (a scripted fake offline, or `None` to use the real API).

        Each trial is FLIP / NO_FLIP / UNDEFINED; the flip-rate and its
        confidence interval are computed over *valid* (non-UNDEFINED) trials
        only. ``ci_method``/``confidence``/``ci_z`` pick the proportion-CI
        backend and level. The FDR-controlled responsible set is chosen by a
        one-sided binomial test of each step's flip-rate against
        ``null_flip_rate`` at false-discovery-rate ``fdr_q``, over only the
        steps that are *trustworthy* (``valid_trials / k >= min_valid_fraction``,
        default 0.5, and at least one valid trial).

        `boundary_guard` (default `False`, byte-identical to before when left
        off) is forwarded to every `ForkEngine.fork()` trial call — confining
        each re-executed agent trial's own tool-call/thread/random/subprocess
        surface (see `boundary_guard.py`). A trial that trips the guard raises
        and is counted UNDEFINED by `_run_trial`'s existing exception handling,
        never a silent NO_FLIP.

        `confinement` (default `None`, byte-identical to before when left off)
        is forwarded to every `ForkEngine.fork()` trial call exactly like
        `fork()`'s own `confinement=` kwarg — it FORCES the guard active for
        each re-executed agent trial even when `boundary_guard` is left
        `False`. The returned report's `confinement_risk` field discloses the
        projected trial count and whether it ran confined (see
        `BudgetGovernor.confinement_risk`); this is pure disclosure and never
        raises on its own.

        `matcher` (default `None`, byte-identical to before when left off) is
        forwarded to every `ForkEngine.fork()` trial call exactly like
        `fork()`'s own `matcher=` kwarg (see `matcher.py`) — pass the SAME
        `RequestMatcher` `tape` was recorded with so a canonicalizing/
        redacting tape's prefix/mutation-point comparisons match the tape's
        actual stored fingerprints instead of raw bytes it never stored,
        which would otherwise make every trial diverge (UNDEFINED, not a
        genuine NO_FLIP) and silently read as `flip_rate=0.0`.

        `progress` (default `None`, byte-identical to before when left off) is
        called exactly once per COMPLETED trial (any outcome — FLIP, NO_FLIP,
        or UNDEFINED all count) as `progress(completed, total)`, where `total`
        is `BudgetGovernor.estimate(tape, k=k).n_forks` — the exact real trial
        count this call will run (`n_candidates * k`), so `completed` reaches
        `total` exactly at the end. A silent, sequential, potentially
        real-money `n x k` loop otherwise gives the caller no way to tell
        progress from a hang.

        `coalition_fork` (default `None`: `ForkEngine`) runs each trial somewhere
        else and returns the tape whose last response is graded. Everything here
        (grading, intervals, FDR, budget from `tape`) is unchanged; `agent_fn`,
        `api_key` and `matcher` are then not used.
        """
        _check_coalition_fork(coalition_fork, boundary_guard, confinement)
        est = BudgetGovernor.estimate(tape, k=k)
        if est.est_usd > budget_usd:
            raise BudgetExceededError(
                f"estimated blame cost ${est.est_usd:.2f} exceeds budget "
                f"${budget_usd:.2f} ({est.n_forks} forks at k={k}); raise the budget "
                f"or lower k"
            )
        risk = BudgetGovernor.confinement_risk(tape, k=k, confinement=confinement)

        parent_outcome: bool | None = None
        if tape.exchanges:
            parent_outcome = oracle.grade(_outcome_text(tape.exchanges[-1][1]))

        results: list[FlipRateResult] = []
        total_forks = 0

        for step_idx in range(len(tape.exchanges)):
            tally = _StepTally()
            for _trial in range(k):
                outcome, diverged = BlameEngine._run_trial(
                    tape,
                    step_idx,
                    perturb_factory,
                    agent_fn,
                    oracle,
                    parent_outcome,
                    api_key,
                    boundary_guard,
                    confinement,
                    matcher,
                    coalition_fork,
                )
                total_forks += 1
                if outcome is TrialOutcome.FLIP:
                    tally.flips += 1
                elif outcome is TrialOutcome.NO_FLIP:
                    tally.no_flips += 1
                else:
                    tally.undefined += 1
                    if diverged:
                        tally.divergences += 1
                if progress is not None:
                    progress(total_forks, est.n_forks)

            valid = tally.valid
            flip_rate = tally.flips / valid if valid > 0 else 0.0
            ci_lo, ci_hi = proportion_ci(
                tally.flips, valid, method=ci_method, confidence=confidence, z=ci_z
            )
            div_rate = tally.undefined / k if k > 0 else 0.0
            results.append(
                FlipRateResult(
                    step_index=step_idx,
                    flip_rate=flip_rate,
                    ci_lo=ci_lo,
                    ci_hi=ci_hi,
                    flips=tally.flips,
                    trials=k,
                    interpretation=_interpret(flip_rate),
                    valid_trials=valid,
                    undefined=tally.undefined,
                    divergences=tally.divergences,
                    divergence_rate=div_rate,
                    trustworthy=(valid > 0 and (k == 0 or valid / k >= min_valid_fraction)),
                    p_value=binom_sf_ge(tally.flips, valid, null_flip_rate),
                )
            )

        # Benjamini-Hochberg FDR over TRUSTWORTHY steps' p-values only. BH's FDR
        # guarantee requires the candidate set to be fixed before correction
        # (Benjamini & Hochberg 1995); silently letting an untrustworthy step's
        # p-value (too few valid trials to be a meaningful estimate — see
        # `trustworthy` above) occupy a correction slot would shrink every
        # OTHER step's effective significance budget. An untrustworthy step
        # therefore never enters `benjamini_hochberg`'s input at all and keeps
        # its `FlipRateResult` defaults (`q_value=1.0`, `responsible=False`)
        # unconditionally, regardless of how low its raw `p_value` happens to be.
        trustworthy_idx = [i for i, r in enumerate(results) if r.trustworthy]
        pvals = [results[i].p_value for i in trustworthy_idx]
        selected, qvals = benjamini_hochberg(pvals, fdr_q)
        for local_i, global_i in enumerate(trustworthy_idx):
            results[global_i].q_value = qvals[local_i]
            results[global_i].responsible = local_i in selected
        responsible_set = sorted(r.step_index for r in results if r.responsible)

        results.sort(key=lambda r: (-r.flip_rate, r.step_index))
        return BlameReport(
            results=results,
            k=k,
            total_forks=total_forks,
            parent_outcome=parent_outcome,
            est_cost_usd=est.est_usd,
            ci_method=ci_method,
            confidence=confidence,
            null_flip_rate=null_flip_rate,
            fdr_q=fdr_q,
            responsible_set=responsible_set,
            confinement_risk=risk,
        )

    @staticmethod
    def _run_trial(
        tape: Tape,
        step_idx: int,
        perturb_factory: Callable[[int], tuple[bytes, object]],
        agent_fn: Callable[..., Any],
        oracle: Oracle,
        parent_outcome: bool | None,
        api_key: str | None,
        boundary_guard: bool = False,
        confinement: ConfinementSpec | None = None,
        matcher: RequestMatcher | None = None,
        coalition_fork: _CoalitionFork | None = None,
    ) -> tuple[TrialOutcome, bool]:
        """Run one fork trial; return ``(outcome, diverged)``.

        A diverged or errored fork is UNDEFINED (not a silent non-flip); the
        caller counts it. ``diverged`` is True only when the failure is a genuine
        `DivergenceError` (recovered from the SDK's exception wrapping), so the
        per-step divergence rate is surfaced rather than swallowed. A
        `BoundaryViolationError` (raised only when `boundary_guard=True`, or
        always when `confinement` is not `None`) is caught by the same broad
        ``except Exception`` below and counted UNDEFINED — never a silent
        NO_FLIP — but is not itself a `DivergenceError`, so ``diverged`` stays
        False for it.

        `matcher` (default `None`, forwarded straight to `ForkEngine.fork()`)
        is the SAME `RequestMatcher` `tape` was recorded with — see `rank()`'s
        own `matcher` doc for why this must not stay raw-sha256-only.
        """
        mutated_resp, tail_transport_obj = perturb_factory(step_idx)
        tail_transport = cast("httpx2.BaseTransport | None", tail_transport_obj)
        spec = BranchSpec(divergence_step=step_idx, mutated_response=mutated_resp)
        try:
            if coalition_fork is not None:
                single = CoalitionSpec.single(step_idx, mutated_resp)
                delta = coalition_fork(single, tail_transport)
            else:
                delta = ForkEngine.fork(
                    tape,
                    spec,
                    agent_fn,
                    post_fork_transport=tail_transport,
                    api_key=api_key,
                    boundary_guard=boundary_guard,
                    confinement=confinement,
                    matcher=matcher,
                ).delta_tape
        except MissingCredentialError:
            raise  # not a trial outcome: every live trial would fail the same way
        except Exception as exc:
            # A diverged (agent not deterministic up to the step) or otherwise
            # errored fork is UNDEFINED — never counted as a non-flip. Divergence
            # probability grows with depth, so folding it into NO_FLIP would
            # systematically under-blame deep steps.
            return TrialOutcome.UNDEFINED, find_divergence(exc) is not None

        graded = None
        if delta.exchanges:
            graded = oracle.grade(_outcome_text(delta.exchanges[-1][1]))
        if graded is None or parent_outcome is None:
            return TrialOutcome.UNDEFINED, False
        outcome = TrialOutcome.FLIP if graded != parent_outcome else TrialOutcome.NO_FLIP
        return outcome, False

    @staticmethod
    def _run_coalition_trials(
        tape: Tape,
        steps: tuple[int, ...],
        perturb_factory: Callable[[int], tuple[bytes, object]],
        agent_fn: Callable[..., Any],
        oracle: Oracle,
        parent_outcome: bool | None,
        api_key: str | None,
        k: int,
        boundary_guard: bool = False,
        confinement: ConfinementSpec | None = None,
        matcher: RequestMatcher | None = None,
        on_trial: Callable[[], None] | None = None,
        pinned: frozenset[int] = frozenset(),
        coalition_fork: _CoalitionFork | None = None,
    ) -> _StepTally:
        """Run ``k`` coalition-fork trials for ``steps`` (a joint intervention
        set) and tally FLIP/NO_FLIP/UNDEFINED exactly like ``_run_trial``,
        generalized to a coalition — this is what computes ``v(S)``.

        ``perturb_factory`` is called once per coalition member per trial (the
        same one-call-per-trial contract ``_run_trial`` uses for a single step),
        so stateful factories (e.g. a counter-based script) see exactly the calls
        they would for an equivalent sequence of single-step trials. The tail
        transport is the one associated with the *highest-indexed* coalition
        member — for a one-element coalition this reduces to exactly
        ``_run_trial``'s behaviour. ``boundary_guard``/``confinement``/``matcher``
        are forwarded to `ForkEngine.fork_coalition()` exactly like ``_run_trial``
        forwards them to `ForkEngine.fork()`; a violation is caught below and
        counted UNDEFINED.

        ``on_trial`` (default `None`), if given, is called exactly once per
        COMPLETED trial (every outcome, including an exception/UNDEFINED path)
        — a zero-argument tick, since the running-count/total bookkeeping
        belongs to the caller (`shapley_rank`), which spans many
        `_run_coalition_trials` calls under one shared total.

        A member in ``pinned`` stays in the coalition but is forced to its
        RECORDED response. Dropping it instead would send it to the live tail:
        an extra billed call, and a regenerated reply that could itself change
        the outcome. ``perturb_factory`` is still called for it.
        """
        tally = _StepTally()
        ordered = tuple(sorted(steps))
        top_step = ordered[-1]
        for _trial in range(k):
            try:
                per_step = {s: perturb_factory(s) for s in ordered}
                interventions = tuple(
                    StepIntervention(s, tape.exchange(s)[1] if s in pinned else per_step[s][0])
                    for s in ordered
                )
                tail_transport = cast("httpx2.BaseTransport | None", per_step[top_step][1])
                spec = CoalitionSpec(interventions=interventions)
                try:
                    if coalition_fork is not None:
                        delta = coalition_fork(spec, tail_transport)
                    else:
                        delta = ForkEngine.fork_coalition(
                            tape,
                            spec,
                            agent_fn,
                            post_fork_transport=tail_transport,
                            api_key=api_key,
                            boundary_guard=boundary_guard,
                            confinement=confinement,
                            matcher=matcher,
                        ).delta_tape
                except MissingCredentialError:
                    raise
                except Exception as exc:
                    tally.undefined += 1
                    if find_divergence(exc) is not None:
                        tally.divergences += 1
                    continue

                if delta.exchanges:
                    graded = oracle.grade(_outcome_text(delta.exchanges[-1][1]))
                else:
                    graded = None
                if graded is None or parent_outcome is None:
                    tally.undefined += 1
                    continue
                if graded != parent_outcome:
                    tally.flips += 1
                else:
                    tally.no_flips += 1
            finally:
                if on_trial is not None:
                    on_trial()
        return tally

    @staticmethod
    @instrument("tracefork.blame.shapley_rank")
    def shapley_rank(
        tape: Tape,
        agent_fn: Callable[..., Any],  # the SAME agent
        oracle: Oracle,
        *,
        perturb_factory: Callable[[int], tuple[bytes, object]],
        k: int = 5,
        m_samples: int = 3,
        budget_usd: float = 5.0,
        api_key: str | None = None,
        confidence: float = 0.95,
        necessity_threshold: float = 0.5,
        sufficiency_threshold: float = 0.5,
        boundary_guard: bool = False,
        async_batches: list[list[int]] | None = None,
        confinement: ConfinementSpec | None = None,
        matcher: RequestMatcher | None = None,
        progress: Callable[[int, int], None] | None = None,
        detect_conjunctions: bool = False,
        coalition_fork: _CoalitionFork | None = None,
    ) -> ShapleyReport:
        """Temporal (order-restricted) Shapley blame — additive to `rank()`.

        Independent single-step flip-rate can't separate a true root cause from
        a downstream step that merely re-expresses it: if step *i*'s fault
        echoes forward, forking *i+1* alone (with an unperturbed prefix) can look
        just as causal as forking *i*, because removing *either* one breaks the
        propagation chain. Coalition/Shapley attribution fixes this by asking a
        joint question instead: given that step *i*'s perturbation is ALREADY in
        play, how much MORE does the outcome flip when step *i+1* is added?

        Each step's Shapley value is its expected marginal contribution
        `v(S∪{i}) − v(S)` to the coalition flip-rate, estimated by PERMUTATION
        SAMPLING but restricted to orderings consistent with temporal order (a
        step is only added after its predecessors — asymmetric/causal Shapley,
        Frye et al. 2020) so a downstream echo isn't credited for its upstream
        cause. For a strictly SEQUENTIAL (sync, or single-request-at-a-time
        async) tape, every step's predecessor set is exactly the full prefix
        before it (any earlier response can in principle be echoed into any
        later request), so that restriction admits exactly ONE valid ordering
        — `(0, 1, ..., n-1)` — collapsing the usual multi-permutation
        Monte-Carlo estimator to a telescoping walk: `phi_i = v({0..i}) −
        v({0..i-1})`. This is the ONE documented blind spot of that default
        walk: for a SYMMETRIC two-part AND-conjunction, it can only detect the
        marginal contribution of the LATER-joining half (see
        `competing_faults.py`'s module docstring for the concrete case).
        `detect_conjunctions=True` (below) closes it.

        `detect_conjunctions` (default `False`: results and cost unchanged)
        adds a second phase after the walk, a but-for check. The PIVOT is the
        block with the largest jump in flip-rate (earliest on ties); nothing
        runs if that jump is below `necessity_threshold`. With `S` = every step
        up to and including the pivot, each repeat evaluates a fresh control
        `v(S)` (never the walk's value, which was selected for being high) and
        then `v(S)` with one candidate step at a time put back to its recorded
        response. Candidates are the steps of `S` whose `phi` is below the
        threshold. A step whose reversion lowers the flip-rate by at least
        `necessity_threshold` (`but_for_score`) is marked necessary, and listed
        in `ShapleyReport.conjunction`.

        What that measures: but-for necessity relative to the failing prefix.
        It is NOT a Shapley value: `shapley_value`, its CI and the efficiency
        axiom stay temporal, so only `necessity`/`necessity_score` widen.
        Interchangeable causes stay uncredited (in `(a OR b) AND c`, reverting
        `a` alone does not restore the run), only one pivot is tested, and the
        threshold applies to a point estimate, so a stochastic agent with very
        small `k`/`m_samples` can be noisy: keep at least the defaults there.

        `async_batches` (default `None`, pass `tape.async_batches`) closes that
        gap for tapes recorded through `AsyncTraceforkTransport`: a batch's
        members genuinely raced (see `transport.py`) and so have NO causal
        order relative to each other, only relative to everything strictly
        before/after the batch. `_batch_blocks` turns that into an admissible
        PARTIAL order; for each unordered batch, every repeat computes the
        EXACT marginal contribution of each member by averaging over ALL of
        `_block_orderings(block)`'s internal join orders (holding the rest of
        the coalition fixed) — the local Shapley value of that small sub-game
        — so a step inside a batch is credited its marginal contribution
        under EVERY relative position, converging a symmetric conjunction's
        two halves to equal credit instead of one being structurally locked
        at zero, and doing so REGARDLESS of `m_samples` (never relying on
        enough repeats landing on both orders by chance). A falsy
        `async_batches` (the default, and every pre-existing caller) makes
        every block a singleton, reducing this to the exact `(0, ..., n-1)`
        walk every repeat — byte-for-byte the pre-existing single-ordering
        behavior, not an approximation of it.

        Regardless of ordering, each repeat's marginal contribution `phi_i =
        v(S∪{i}) − v(S)` is estimated exactly as before, and `m_samples`
        repeats independently (a fresh k-trial estimate of every `v(S)` each
        time) build a genuine permutation-sampling confidence interval on each
        step's value from real trial-to-trial noise, rather than reporting one
        point estimate. (`sum_i phi_i = v({0..n-1}) − v(∅) = v(full) − 0`, the
        Shapley efficiency axiom, since `v(∅)` is defined to be `0` — no
        intervention anywhere is definitionally the parent run — and this
        holds for ANY topological order of a fixed underlying DAG, not just
        the sequential one.)

        Necessity ("would reverting step i's perturbation restore the parent
        outcome?"; flagged when `phi_i >= necessity_threshold`, default 0.5)
        is read off the SAME walk: it's exactly the marginal jump
        `phi_i`, since dropping the coalition from `{0..i}` back to `{0..i-1}`
        *is* reverting step i specifically (steps `0..i-1` are held fixed either
        way). Sufficiency ("does injecting only step i into an otherwise-clean
        run flip it?") reuses `rank()`'s existing, independently-tested
        single-step trial — computed once, shared across every step, rather than
        re-derived (flagged when its flip-rate is `>= sufficiency_threshold`,
        default 0.5).

        Cost is `(1 + m_samples)` times a single `rank()` pass (one pass for
        sufficiency, `m_samples` for the coalition walk; the walk term is
        further multiplied by the largest `b!` over `async_batches` as a loose
        upper bound), plus, under `detect_conjunctions`, the but-for term (see
        `estimate`); `BudgetGovernor.estimate(
        ..., coalition_samples=m_samples)` prices the whole run before any spend,
        and this raises the same `BudgetExceededError` `rank()` does if it's over
        `budget_usd`.

        `boundary_guard` (default `False`) is forwarded both to the internal
        sufficiency pass (the `rank()` call below) and to every coalition-walk
        trial (`_run_coalition_trials`), so it confines the re-executed agent's
        surface across every fork this method issues, not just some of them.
        `confinement` (default `None`) is forwarded the same way, to both the
        sufficiency pass and every coalition-walk trial. The returned report's
        `confinement_risk` field discloses the projected trial count (a loose
        upper bound here, see `BudgetGovernor.confinement_risk`) and whether it
        ran confined; pure disclosure, never a gate on its own.

        `matcher` (default `None`) is forwarded the same way, to both the
        sufficiency pass and every coalition-walk trial — see `rank()`'s own
        `matcher` doc for why this must be the SAME `RequestMatcher` `tape`
        was recorded with.

        Reuses `_run_coalition_trials`/`CoalitionSpec` completely unchanged for
        every coalition evaluation, `async_batches` or not — a coalition is
        always just the SET of steps forced so far; only the SEQUENCE of sets
        visited along the walk (and thus which step gets credited each
        marginal jump) is affected by ordering. No `fork.py` code changes.

        `progress` (default `None`) is called once per COMPLETED trial across
        BOTH phases this method runs — the internal sufficiency `rank()` pass
        and every coalition-walk trial — as `progress(completed, total)`,
        where `total` is this call's own `BudgetGovernor.estimate(...,
        coalition_samples=m_samples, async_batches=async_batches).n_forks`
        (exact for the common `async_batches=None` case; a documented loose
        upper bound otherwise or under `detect_conjunctions`, same as
        `confinement_risk`'s `projected_trials`
        — see `estimate`'s own docstring). A single shared counter against one
        shared total, not two separately-scaled progress bars.

        `coalition_fork` runs every trial of both phases, as in `rank()`.
        """
        _check_coalition_fork(coalition_fork, boundary_guard, confinement)
        n = len(tape.exchanges)
        if n == 0:
            return ShapleyReport(results=[], n_permutation_samples=m_samples, k=k, total_forks=0)

        est = BudgetGovernor.estimate(
            tape,
            k=k,
            coalition_samples=m_samples,
            async_batches=async_batches,
            detect_conjunctions=detect_conjunctions,
        )
        if est.est_usd > budget_usd:
            raise BudgetExceededError(
                f"estimated shapley blame cost ${est.est_usd:.2f} exceeds budget "
                f"${budget_usd:.2f} ({est.n_forks} forks at k={k}, m_samples={m_samples}); "
                f"raise the budget or lower k/m_samples"
            )
        risk = BudgetGovernor.confinement_risk(
            tape,
            k=k,
            coalition_samples=m_samples,
            async_batches=async_batches,
            confinement=confinement,
            detect_conjunctions=detect_conjunctions,
        )

        # A single running counter shared by BOTH phases below (the
        # sufficiency `rank()` pass and every coalition-walk trial), reported
        # against this call's OWN grand-total estimate (`est.n_forks`) rather
        # than each phase's smaller local total.
        completed = 0

        def _tick() -> None:
            nonlocal completed
            completed += 1
            if progress is not None:
                progress(completed, est.n_forks)

        # Sufficiency reuses the existing, independently-tested single-step path.
        # budget_usd=inf: the combined cost was already cleared above, so this
        # inner call must not re-raise on its own (smaller) slice of the budget.
        single_step = BlameEngine.rank(
            tape,
            agent_fn,
            oracle,
            perturb_factory=perturb_factory,
            k=k,
            budget_usd=math.inf,
            api_key=api_key,
            boundary_guard=boundary_guard,
            confinement=confinement,
            matcher=matcher,
            progress=(lambda _c, _t: _tick()) if progress is not None else None,
            coalition_fork=coalition_fork,
        )
        sufficiency_by_step = {r.step_index: r for r in single_step.results}
        parent_outcome = single_step.parent_outcome

        marginal_samples: list[list[float]] = [[] for _ in range(n)]
        full_samples: list[list[float]] = [[] for _ in range(n)]
        base_samples: list[list[float]] = [[] for _ in range(n)]
        coalition_forks = 0

        # `blocks` is all-singleton (in tape order) when `async_batches` is
        # falsy, so the walk below reduces to `(0, ..., n-1)` every repeat —
        # the exact pre-existing behavior, unconditionally.
        blocks = _batch_blocks(n, async_batches)

        def _v(steps: tuple[int, ...], pinned: frozenset[int] = frozenset()) -> float:
            """`_run_coalition_trials`'s flip-rate for coalition `steps`,
            counting its forks toward the run's total. Reused unchanged; the
            SET is all that matters (it sorts its own argument internally)."""
            nonlocal coalition_forks
            tally = BlameEngine._run_coalition_trials(
                tape,
                steps,
                perturb_factory,
                agent_fn,
                oracle,
                parent_outcome,
                api_key,
                k,
                boundary_guard,
                confinement,
                matcher,
                on_trial=_tick if progress is not None else None,
                pinned=pinned,
                coalition_fork=coalition_fork,
            )
            coalition_forks += k
            return tally.flips / tally.valid if tally.valid > 0 else math.nan

        for _repeat in range(m_samples):
            base_flip_rate = 0.0  # v(∅) — no intervention, axiomatically the parent
            coalition: set[int] = set()
            for block in blocks:
                if len(block) == 1:
                    step = block[0]
                    coalition.add(step)
                    full_flip_rate = _v(tuple(coalition))
                    # An all-UNDEFINED coalition trial (NaN) carries no
                    # information about this repeat's marginal step; hold the
                    # walk at its prior value rather than injecting a
                    # spurious 0-flip-rate reading.
                    if math.isnan(full_flip_rate):
                        full_flip_rate = base_flip_rate
                    marginal_samples[step].append(full_flip_rate - base_flip_rate)
                    full_samples[step].append(full_flip_rate)
                    base_samples[step].append(base_flip_rate)
                    base_flip_rate = full_flip_rate
                    continue

                # Multi-member (unordered) block: the EXACT marginal
                # contribution of each member, averaged over every one of
                # `_block_orderings(block)`'s internal join orders — the
                # local Shapley value of this small sub-game, independent of
                # `m_samples` (see the module note above `_block_orderings`).
                per_step_marginals: dict[int, list[float]] = {s: [] for s in block}
                block_full_flip_rate = base_flip_rate
                for ordering in _block_orderings(block):
                    local_coalition = set(coalition)
                    local_base = base_flip_rate
                    for step in ordering:
                        local_coalition.add(step)
                        local_full = _v(tuple(local_coalition))
                        if math.isnan(local_full):
                            local_full = local_base
                        per_step_marginals[step].append(local_full - local_base)
                        local_base = local_full
                    block_full_flip_rate = local_base  # v(coalition ∪ block) — order-independent
                for step in block:
                    vals = per_step_marginals[step]
                    marginal_samples[step].append(sum(vals) / len(vals))
                    full_samples[step].append(block_full_flip_rate)
                    base_samples[step].append(base_flip_rate)
                coalition |= set(block)
                base_flip_rate = block_full_flip_rate

        but_for: dict[int, float] = {}
        pivot_block: list[int] = []
        if detect_conjunctions and m_samples > 0:

            def _jump(block: list[int]) -> float:
                s = block[0]
                return (sum(full_samples[s]) - sum(base_samples[s])) / len(full_samples[s])

            # `max` keeps the first of equal jumps, i.e. the earliest block.
            pivot = max(range(len(blocks)), key=lambda b: _jump(blocks[b]))
            if _jump(blocks[pivot]) >= necessity_threshold:
                pivot_block = blocks[pivot]
                prefix = tuple(sorted(s for block in blocks[: pivot + 1] for s in block))
                candidates = [
                    s
                    for s in prefix
                    if sum(marginal_samples[s]) / len(marginal_samples[s]) < necessity_threshold
                    and pivot_block != [s]
                ]
                drops: dict[int, list[float]] = {s: [] for s in candidates}
                for _repeat in range(m_samples if candidates else 0):
                    control = _v(prefix)
                    for s in candidates:
                        drop = control - _v(prefix, frozenset({s}))
                        if not math.isnan(drop):
                            drops[s].append(drop)
                but_for = {s: sum(d) / len(d) for s, d in drops.items() if d}
        credited = {s for s, score in but_for.items() if score >= necessity_threshold}

        results: list[ShapleyResult] = []
        for i in range(n):
            m_vals = marginal_samples[i]
            shapley_value = sum(m_vals) / len(m_vals) if m_vals else 0.0
            ci_lo, ci_hi = _normal_ci(m_vals, confidence)
            suff = sufficiency_by_step.get(i)
            sufficiency_score = suff.flip_rate if suff is not None else 0.0
            results.append(
                ShapleyResult(
                    step_index=i,
                    shapley_value=shapley_value,
                    ci_lo=ci_lo,
                    ci_hi=ci_hi,
                    n_samples=len(m_vals),
                    coalition_flip_rate=(
                        sum(full_samples[i]) / len(full_samples[i]) if full_samples[i] else 0.0
                    ),
                    base_flip_rate=(
                        sum(base_samples[i]) / len(base_samples[i]) if base_samples[i] else 0.0
                    ),
                    interpretation=(
                        "necessary conjunct — reverting it restores the parent outcome"
                        if i in credited
                        else _interpret(shapley_value)
                    ),
                    necessity=shapley_value >= necessity_threshold or i in credited,
                    necessity_score=max(shapley_value, but_for.get(i, shapley_value)),
                    but_for_score=but_for.get(i),
                    sufficiency=sufficiency_score >= sufficiency_threshold,
                    sufficiency_score=sufficiency_score,
                )
            )

        conjunction: tuple[int, ...] = ()
        if credited:
            necessary = {r.step_index for r in results if r.necessity}
            conjunction = tuple(sorted(credited | (necessary & set(pivot_block))))

        results.sort(key=lambda r: (-r.shapley_value, r.step_index))
        return ShapleyReport(
            results=results,
            n_permutation_samples=m_samples,
            k=k,
            total_forks=single_step.total_forks + coalition_forks,
            parent_outcome=parent_outcome,
            est_cost_usd=est.est_usd,
            confidence=confidence,
            confinement_risk=risk,
            conjunction=conjunction,
        )
