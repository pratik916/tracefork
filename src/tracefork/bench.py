"""Offline benchmark harness: runs `blame.py`'s coalition/temporal-Shapley
engine (`BlameEngine.shapley_rank`) over the long-tape competing-fault fixture
(`competing_faults.py`) and reports, per planted causal archetype, whether the
engine's (necessity, sufficiency) classification matches ground truth. The
three sequential scenarios run with `detect_conjunctions=True`, the opt-in
but-for check that resolves `gate_half_of_conjunction`; the default temporal
walk still misses that case (see `competing_faults.py`'s module docstring),
and the echo, decoy and over-determined negatives run under the same mode.
Two more cases (`concurrent_gate_completes_conjunction` /
`concurrent_payload_completes_conjunction`, `tracefork-bge.10`) run the SAME
GATE/PAYLOAD conjunction over a genuinely-concurrent tape and both resolve
through `async_batches` alone, without the but-for check.

This is contextualized against the published Who&When (ICML 2025) log-based
step-attribution anchor (~14.2% top-1) as scale-of-the-gap CONTEXT ONLY. It is
NOT a re-run of that benchmark: no external dataset is downloaded anywhere in
this repository (the offline/$0 invariant is non-negotiable -- see CLAUDE.md),
so there is no tracefork score on Who&When's actual data to report. The
`WHO_AND_WHEN_LOG_BASED_TOP1_ANCHOR` constant is the published number, cited,
not reproduced -- see README -> Validation scope for the exact citation and
scope of this comparison.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .blame import ShapleyReport
from .competing_faults import (
    SCENARIO_ALL,
    SCENARIO_GATE_PAYLOAD,
    SCENARIO_ROOT_ECHO,
    StepRole,
    run_shapley,
    run_shapley_concurrent,
)

__all__ = [
    "WHO_AND_WHEN_LOG_BASED_TOP1_ANCHOR",
    "KNOWN_LIMITATION_CASES",
    "CaseResult",
    "BenchReport",
    "run_bench",
]


# Published anchor: Zhang et al., "Who&When: Uncover the Whodunit and When of
# LLM Multi-Agent Failures" (ICML 2025) reports ~14.2% top-1 accuracy for
# log-based (single-pass, no re-execution) step attribution on their
# multi-agent failure benchmark. Cited here as CONTEXT for the scale of the
# attribution gap tracefork's causal (fork-and-remeasure) approach targets --
# tracefork has not been run on Who&When's actual data (see module docstring).
WHO_AND_WHEN_LOG_BASED_TOP1_ANCHOR = 0.142

KNOWN_LIMITATION_CASES: frozenset[str] = frozenset()


@dataclass
class CaseResult:
    """One planted causal archetype's ground truth vs. the engine's reading."""

    name: str
    step_index: int
    role: StepRole
    expected_necessity: bool
    expected_sufficiency: bool
    actual_necessity: bool
    actual_sufficiency: bool
    resolved: bool
    note: str = ""


@dataclass
class BenchReport:
    cases: list[CaseResult] = field(default_factory=list)
    n_resolved: int = 0
    n_cases: int = 0
    accuracy: float = 0.0
    who_and_when_anchor: float = WHO_AND_WHEN_LOG_BASED_TOP1_ANCHOR

    def unexpected_failures(self) -> list[CaseResult]:
        """Cases that did NOT resolve and are not a documented known limitation
        (there are none today) -- a genuine regression if this is non-empty."""
        return [c for c in self.cases if not c.resolved and c.name not in KNOWN_LIMITATION_CASES]


def _case(
    name: str,
    report: ShapleyReport,
    step_index: int,
    role: StepRole,
    expected_necessity: bool,
    expected_sufficiency: bool,
    *,
    note: str = "",
) -> CaseResult:
    r = next(x for x in report.results if x.step_index == step_index)
    resolved = r.necessity == expected_necessity and r.sufficiency == expected_sufficiency
    return CaseResult(
        name=name,
        step_index=step_index,
        role=role,
        expected_necessity=expected_necessity,
        expected_sufficiency=expected_sufficiency,
        actual_necessity=r.necessity,
        actual_sufficiency=r.sufficiency,
        resolved=resolved,
        note=note,
    )


def run_bench(*, k: int = 3, m_samples: int = 2) -> BenchReport:
    """Run the competing-fault scenarios and score every case against its
    planted ground truth, including the genuinely-concurrent GATE/PAYLOAD
    fixture (`tracefork-bge.10`) that closes the sequential scenario's one
    default-walk limitation a second way. See `competing_faults.py`'s module
    docstring for exactly why each case is expected to resolve the way it
    does."""
    root_echo, gate_payload, all_active = (
        run_shapley(scenario, k=k, m_samples=m_samples, detect_conjunctions=True)
        for scenario in (SCENARIO_ROOT_ECHO, SCENARIO_GATE_PAYLOAD, SCENARIO_ALL)
    )
    concurrent_gate_payload = run_shapley_concurrent(
        SCENARIO_GATE_PAYLOAD, k=k, m_samples=m_samples
    )

    cases = [
        _case("root", root_echo, 0, StepRole.ROOT, True, True),
        _case("downstream_echo", root_echo, 1, StepRole.ECHO, False, True),
        _case("neutral_decoy_root_echo_run", root_echo, 2, StepRole.NEUTRAL, False, False),
        _case(
            "gate_half_of_conjunction",
            gate_payload,
            3,
            StepRole.GATE,
            True,
            False,
            note=(
                "Resolved by the opt-in but-for check (detect_conjunctions=True): with "
                "the failing prefix held, putting only step3 back to its recording "
                "restores success. Its temporal shapley_value is still 0.0, and the "
                "default walk still reads necessity False here."
            ),
        ),
        _case("payload_completes_conjunction", gate_payload, 4, StepRole.PAYLOAD, True, False),
        _case("neutral_decoy_gate_payload_run", gate_payload, 2, StepRole.NEUTRAL, False, False),
        _case(
            "overdetermined_gate",
            all_active,
            3,
            StepRole.GATE,
            False,
            False,
            note=(
                "Correctly NOT necessary here: step0's independent fault already "
                "determines failure, so removing step3's fault alone would not "
                "restore success -- an over-determined run, correctly attributed."
            ),
        ),
        _case("overdetermined_payload", all_active, 4, StepRole.PAYLOAD, False, False),
        _case("root_under_competing_load", all_active, 0, StepRole.ROOT, True, True),
        _case(
            "concurrent_gate_completes_conjunction",
            concurrent_gate_payload,
            3,
            StepRole.GATE,
            True,
            False,
            note=(
                "tracefork-bge.10: recorded through a REAL asyncio.gather (see "
                "competing_faults.py's build_concurrent_gate_payload_tape), so "
                "tape.async_batches lets shapley_rank average over BOTH join orders of "
                "the GATE/PAYLOAD pair, so the earlier-joining half is credited without "
                "the but-for check."
            ),
        ),
        _case(
            "concurrent_payload_completes_conjunction",
            concurrent_gate_payload,
            4,
            StepRole.PAYLOAD,
            True,
            False,
        ),
    ]

    n_resolved = sum(1 for c in cases if c.resolved)
    n = len(cases)
    accuracy = n_resolved / n if n else 0.0
    return BenchReport(cases=cases, n_resolved=n_resolved, n_cases=n, accuracy=accuracy)
