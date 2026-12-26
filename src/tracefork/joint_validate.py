"""Planted-cause fixture for `joint_blame.py`, in the style of
`concurrent_validate.py`. Offline, $0.

The parent plans (P0), spawns the child with that plan, reads the child's report
(P1) and answers (P2). The child takes a working note (C0) and writes a report
(C1); it returns only replies that start with ``report:``. Both runs are
recorded through `TraceforkTransport` into a `TapeStore`.

The tail grades only the final request: FAIL if it holds the fault marker, or
both the gate and the payload marker. A perturbation that plants nothing still
differs from the recording, so the true negatives are not vacuous. A scenario
passes only if the credited steps equal the planted ones.
"""

from __future__ import annotations

import os
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import anthropic
import httpx2

from .blame import StringMatchOracle
from .cross_tape_blame import RunRef
from .faults import FAULT_MARKER_BYTES
from .joint_blame import JointBlameReport, JointSession, joint_shapley_rank, load_joint_session
from .store import TapeStore
from .tape import Tape
from .transport import TraceforkTransport
from .wire import make_text_response

__all__ = [
    "PARENT_ID",
    "CHILD_ID",
    "SCENARIOS",
    "parent_agent",
    "child_agent",
    "JointFixtureTail",
    "build_joint_session",
    "make_joint_perturb_factory",
    "run_joint_scenario",
    "ScenarioResult",
    "JointValidationReport",
    "run_joint_validation",
]

PARENT_ID = "joint-parent"
CHILD_ID = "joint-child"

_FAULT = FAULT_MARKER_BYTES.decode()
_GATE = "[[GATE]]"
_PAYLOAD = "[[PAYLOAD]]"
_P0, _P1 = RunRef(PARENT_ID, 0), RunRef(PARENT_ID, 1)
_C0, _C1 = RunRef(CHILD_ID, 0), RunRef(CHILD_ID, 1)

#: name -> (planted replies, steps that must be credited).
SCENARIOS: dict[str, tuple[dict[RunRef, str], frozenset[RunRef]]] = {
    "none": ({}, frozenset()),
    "child_note": ({_C0: f"report: {_FAULT}"}, frozenset({_C0})),
    "child_report": ({_C1: f"report: {_FAULT}"}, frozenset({_C1})),
    "parent_plan": ({_P0: _FAULT}, frozenset({_P0})),
    "parent_reply": ({_P1: _FAULT}, frozenset({_P1})),
    "conjunction_child_then_parent": (
        {_C0: f"report: {_GATE}", _P1: _PAYLOAD},
        frozenset({_C0, _P1}),
    ),
    "conjunction_parent_then_child": (
        {_P0: _GATE, _C1: f"report: {_PAYLOAD}"},
        frozenset({_P0, _C1}),
    ),
    "half_conjunction": ({_C0: f"report: {_GATE}"}, frozenset()),
    # The child never reports it, so it must not reach the parent.
    "contained_fault": ({_C0: _FAULT}, frozenset()),
}


def _ask(client: anthropic.Anthropic, messages: list[Any], content: str) -> str:
    messages.append({"role": "user", "content": content})
    reply = client.messages.create(
        model="claude-sonnet-4-6", max_tokens=100, messages=list(messages)
    )
    text = "".join(b.text for b in reply.content if b.type == "text")
    messages.append({"role": "assistant", "content": text})
    return text


def child_agent(client: anthropic.Anthropic, task: str) -> str:
    messages: list[Any] = []
    replies = [_ask(client, messages, f"take a note on: {task}")]
    if "[[RETRY]]" in replies[0]:
        replies.append(_ask(client, messages, "retry"))
    replies.append(_ask(client, messages, "write your report"))
    return " | ".join(r for r in replies if r.startswith("report:")) or "nothing to report"


def parent_agent(client: anthropic.Anthropic, spawn: Callable[[str], str]) -> str:
    messages: list[Any] = []
    plan = _ask(client, messages, "plan the task")
    result = spawn(plan)
    _ask(client, messages, f"the child said: {result}")
    return _ask(client, messages, "give the FINAL answer")


class JointFixtureTail(httpx2.BaseTransport):
    """Serves every unforced call of either agent, when recording and after a
    divergence. Only the final request is graded."""

    def handle_request(self, request: httpx2.Request) -> httpx2.Response:
        body = request.content
        if b"give the FINAL answer" in body:
            failed = FAULT_MARKER_BYTES in body or (
                _GATE.encode() in body and _PAYLOAD.encode() in body
            )
            text = "FAIL" if failed else "SUCCESS"
        elif b"write your report" in body:
            text = "report: all clear"
        else:
            text = "ok, continuing"
        return httpx2.Response(
            200, headers={"content-type": "application/json"}, content=make_text_response(text)
        )


def _recording_client(tape: Tape) -> anthropic.Anthropic:
    transport = TraceforkTransport("record", tape, JointFixtureTail())
    return anthropic.Anthropic(
        api_key="sk-ant-fake", http_client=httpx2.Client(transport=transport), max_retries=0
    )


def build_joint_session(store: TapeStore) -> str:
    """Record the clean two-run session into `store`; return its session id."""
    parent, child = Tape(agent_name="joint_parent"), Tape(agent_name="joint_child")

    def spawn(task: str) -> str:
        return child_agent(_recording_client(child), task)

    parent_agent(_recording_client(parent), spawn)
    store.save_tape(parent, run_id=PARENT_ID)
    store.save_tape(child, run_id=CHILD_ID)
    session_id = store.create_session(root_run_id=PARENT_ID)
    store.add_spawn_edge(
        session_id=session_id, parent_run_id=PARENT_ID, child_run_id=CHILD_ID, spawn_step_index=0
    )
    return session_id


def make_joint_perturb_factory(
    planted: Mapping[RunRef, str],
) -> Callable[[RunRef], tuple[bytes, httpx2.BaseTransport]]:
    """`planted` replies where given, an inert one everywhere else. An inert
    child reply is still reported, so it changes what the parent receives."""

    def factory(ref: RunRef) -> tuple[bytes, httpx2.BaseTransport]:
        inert = "report: inert note" if ref.run_id == CHILD_ID else "inert note"
        return make_text_response(planted.get(ref, inert)), JointFixtureTail()

    return factory


def _load(directory: str) -> JointSession:
    store = TapeStore(os.path.join(directory, "joint.db"))
    agents: dict[str, Callable[..., Any]] = {PARENT_ID: parent_agent, CHILD_ID: child_agent}
    try:
        return load_joint_session(store, build_joint_session(store), agents)
    finally:
        store.close()


def run_joint_scenario(name: str, *, k: int = 2, m_samples: int = 2) -> JointBlameReport:
    """Record a fresh session and blame scenario `name` over both tapes."""
    planted, _ = SCENARIOS[name]
    with tempfile.TemporaryDirectory() as directory:
        session = _load(directory)
    return joint_shapley_rank(
        session,
        StringMatchOracle(success_re="SUCCESS", failure_re="FAIL"),
        perturb_factory=make_joint_perturb_factory(planted),
        k=k,
        m_samples=m_samples,
    )


@dataclass
class ScenarioResult:
    name: str
    planted: frozenset[RunRef]
    credited: frozenset[RunRef]

    @property
    def passed(self) -> bool:
        return self.credited == self.planted


@dataclass
class JointValidationReport:
    scenarios: list[ScenarioResult]

    @property
    def all_passed(self) -> bool:
        return bool(self.scenarios) and all(s.passed for s in self.scenarios)


def run_joint_validation(*, k: int = 2, m_samples: int = 2) -> JointValidationReport:
    """Every scenario in `SCENARIOS`."""
    return JointValidationReport(
        [
            ScenarioResult(
                name,
                planted,
                frozenset(run_joint_scenario(name, k=k, m_samples=m_samples).credited()),
            )
            for name, (_, planted) in SCENARIOS.items()
        ]
    )
