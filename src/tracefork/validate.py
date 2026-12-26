"""Self-validation: run the blame engine on fault-injected runs with known
ground truth and measure how often it fingers the right step.

Fully offline and $0. Each run:
  1. record a clean three-step tape with a synthetic agent;
  2. for each position in ``_FAULT_STEPS`` (step 0 and step 1), inject a known
     fault into that step (the "root cause");
  3. run the blame engine — forking re-runs the synthetic agent, which carries
     every response forward in its message history, so the fault marker reaches
     the fault-aware tail and flips the outcome;
  4. score the run as a hit only if, at every position, blame ranks the planted
     step #1 AND that step's flip rate is above zero (top-1 precision).

Both conditions matter: ``BlameReport.top()`` is an argmax that returns step 0
on an all-zero tie, and a single fault position cannot tell a causal engine from
one that always credits the same slot.

A negative control runs blame with a no-op perturbation and records the
maximum flip-rate seen (``negative_control_max_flip``); it is reported, not
asserted here — callers must check it stays near zero, otherwise a high
"precision" would be meaningless.

The synthetic agent is the same callable during recording and every fork, so
the fork prefix replays bit-for-bit (the determinism contract blame relies on).
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import anthropic
import httpx2

from .blame import BlameEngine, StringMatchOracle
from .faults import FAULT_MARKER_BYTES, FaultClass, FaultInjector
from .synthetic import FaultAwareFakeLLM, ScriptedFakeLLM
from .tape import Tape
from .transport import TraceforkTransport
from .wire import make_text_response, make_tool_use_response

__all__ = [
    "SUCCESS_RESP",
    "FAIL_RESP",
    "TOOL_RESP",
    "synthetic_agent",
    "ValidationReport",
    "ValidationRunner",
    "run_all_fault_classes",
]


SUCCESS_RESP = make_text_response("SUCCESS — confirmed")
FAIL_RESP = make_text_response("FAIL — cancelled")
TOOL_RESP = make_tool_use_response("check_availability", {"seats": 3, "destination": "Tokyo"})

# Positions the validation plants each fault at. The last step is left out: a
# marked response there is the final answer, which carries neither SUCCESS nor
# FAIL, so it grades undefined rather than as a flip.
_FAULT_STEPS = (0, 1)


def _serialize_response(msg: Any) -> str:
    """Flatten an Anthropic message's content to a deterministic string, so the
    agent can echo it (markers and all) into its next request.

    Typed `Any` (not `anthropic.types.Message`) on purpose: the real SDK type
    is a large discriminated content-block union whose members don't all
    share `.text`/`.name`/`.input`, and this helper's `getattr(..., None)`
    probe is exactly the dynamic, block-shape-agnostic walk that makes a
    precise union type fight the code instead of describing it.
    """
    parts: list[str] = []
    for block in msg.content:
        t = getattr(block, "type", None)
        if t == "text":
            parts.append(block.text)
        elif t == "tool_use":
            parts.append(f"{block.name} {json.dumps(block.input, sort_keys=True)}")
    return " | ".join(parts) or "(empty)"


def synthetic_agent(client: anthropic.Anthropic) -> str:
    """Two-turn agent: ask, then confirm — echoing turn 1's response into the
    turn-2 request so an injected fault propagates to the outcome."""
    r1 = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=100,
        messages=[{"role": "user", "content": "book a flight to Tokyo"}],
    )
    echoed = _serialize_response(r1)
    r2 = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=100,
        messages=[
            {"role": "user", "content": "book a flight to Tokyo"},
            {"role": "assistant", "content": echoed},
            {"role": "user", "content": "confirm"},
        ],
    )
    return _serialize_response(r2)


def _validation_agent(client: anthropic.Anthropic) -> str:
    """Three-turn agent for `ValidationRunner`: it keeps the full history, so a
    fault at either of the first two steps reaches a later request."""
    messages: list[anthropic.types.MessageParam] = []
    reply = ""
    for prompt in ("book a flight to Tokyo", "compare the options", "confirm"):
        messages.append({"role": "user", "content": prompt})
        response = client.messages.create(
            model="claude-sonnet-4-6", max_tokens=100, messages=messages
        )
        reply = _serialize_response(response)
        messages.append({"role": "assistant", "content": reply})
    return reply


def _record_clean_tape(
    agent: Callable[[anthropic.Anthropic], str] = synthetic_agent,
    responses: Sequence[bytes] = (TOOL_RESP, SUCCESS_RESP),
) -> Tape:
    fake = ScriptedFakeLLM(list(responses))
    tape = Tape(agent_name="synthetic_booking_agent")
    transport = TraceforkTransport("record", tape, fake)
    client = anthropic.Anthropic(
        api_key="sk-ant-fake",
        http_client=httpx2.Client(transport=transport),
        max_retries=0,
    )
    agent(client)
    return tape


@dataclass
class ValidationReport:
    fault_class: FaultClass
    n_runs: int
    top1_correct: int
    top1_precision: float
    negative_control_max_flip: float = 0.0


class ValidationRunner:
    """Runs offline fault-injection validation for a single fault class."""

    def __init__(self, fault_class: FaultClass, *, k: int = 3, n_runs: int = 5) -> None:
        self._fault_class = fault_class
        self._k = k
        self._n_runs = n_runs

    def run(self) -> ValidationReport:
        oracle = StringMatchOracle(success_re=r"SUCCESS", failure_re=r"FAIL")
        top1_correct = 0
        max_flip_control = 0.0

        for _run in range(self._n_runs):
            tape = _record_clean_tape(_validation_agent, (TOOL_RESP, TOOL_RESP, SUCCESS_RESP))
            run_is_hit = True

            for fault_step in _FAULT_STEPS:
                mutated_resp = FaultInjector.inject(tape, fault_step, self._fault_class)

                # Scope note: this is a positive-vs-inert control — the faulted step gets
                # a flip-capable tail, every other step an inert one. It proves the engine
                # ranks a genuinely outcome-flipping step first at more than one position
                # (not a fixed slot), not that it discriminates among multiple competing
                # causes on a long tape. See README → Validation scope.
                def perturb_factory(
                    step_idx: int, _mutated: bytes = mutated_resp, _fault: int = fault_step
                ) -> tuple[bytes, FaultAwareFakeLLM | ScriptedFakeLLM]:
                    if step_idx == _fault:
                        # Inject the fault; the tail flips when it sees the marker.
                        return _mutated, FaultAwareFakeLLM(
                            normal_responses=[SUCCESS_RESP] * 10,
                            fault_responses=[FAIL_RESP] * 10,
                            fault_marker=FAULT_MARKER_BYTES,
                        )
                    # Other steps: a benign perturbation that should not flip.
                    return SUCCESS_RESP, ScriptedFakeLLM([SUCCESS_RESP] * 10)

                report = BlameEngine.rank(
                    tape,
                    _validation_agent,
                    oracle,
                    perturb_factory=perturb_factory,
                    k=self._k,
                    budget_usd=100.0,
                )
                top = report.top()
                if top is None or top.step_index != fault_step or top.flip_rate <= 0:
                    run_is_hit = False

            if run_is_hit:
                top1_correct += 1

            # Negative control: no real perturbation anywhere → expect no flips.
            def null_perturb_factory(step_idx: int) -> tuple[bytes, ScriptedFakeLLM]:
                return SUCCESS_RESP, ScriptedFakeLLM([SUCCESS_RESP] * 10)

            ctrl = BlameEngine.rank(
                tape,
                _validation_agent,
                oracle,
                perturb_factory=null_perturb_factory,
                k=self._k,
                budget_usd=100.0,
            )
            for r in ctrl.results:
                max_flip_control = max(max_flip_control, r.flip_rate)

        precision = top1_correct / self._n_runs if self._n_runs > 0 else 0.0
        return ValidationReport(
            fault_class=self._fault_class,
            n_runs=self._n_runs,
            top1_correct=top1_correct,
            top1_precision=precision,
            negative_control_max_flip=max_flip_control,
        )


def run_all_fault_classes(k: int = 3, n_runs: int = 5) -> dict[str, Any]:
    """Run validation for all five fault classes; return a report dict."""
    results = {}
    for fc in FaultClass:
        report = ValidationRunner(fc, k=k, n_runs=n_runs).run()
        results[fc.value] = {
            "top1_precision": report.top1_precision,
            "top1_correct": report.top1_correct,
            "n_runs": report.n_runs,
            "negative_control_max_flip": report.negative_control_max_flip,
        }
    return results
