"""Prototype: joint coalition blame over a two-tape session.

One parent run spawns one child run, once, and waits for it. A step is a
`RunRef(run_id, step_index)`, and a coalition may force steps of both tapes at
once. The specification, the assumptions of `fork.CoalitionForkTransport` that
this relaxes and what remains are in `docs/cross-tape-blame-spec.md`. It is
validated on one synthetic fixture (`joint_validate.py`), not a general engine.

**Agent contract.** ``parent(client, spawn)``, ``spawn(task) -> str``,
``child(client, task) -> str``, each plus ``nondet=`` on the same rule as
replay. ``task`` and the returned ``str`` are the only values that may pass
between the two runs.

**Divergence.** Each run follows its recording (requests checked, responses and
draws served, $0) until its own forced response differs from the recorded one,
or the value arriving over the spawn edge changed. From then on it is live: the
forced responses, then `tail`.

The walk, intervals, but-for check and budget are `blame.BlameEngine`'s, run
over the session's steps in `session_topological_order` through its
``coalition_fork`` hook. Offline only: there is no live tail.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import anthropic
import httpx2

from .blame import BlameEngine, Oracle, ShapleyReport
from .cross_tape_blame import RunRef, session_topological_order
from .fork import CoalitionSpec, MissingCredentialError
from .matcher import IDENTITY_MATCHER
from .nondet import (
    SDK_IDS_PROVENANCE_KEY,
    BranchNondet,
    DivergenceError,
    RecordingNondet,
    UuidPatch,
    run_with_nondet,
)
from .redact import shows_redaction
from .replay import matcher_for_tape
from .tape import Tape

if TYPE_CHECKING:
    from .store import TapeStore

__all__ = [
    "JointSession",
    "JointBranch",
    "JointBlameReport",
    "load_joint_session",
    "replay_joint",
    "fork_joint",
    "joint_shapley_rank",
]


@dataclass(frozen=True)
class JointSession:
    parent_id: str
    child_id: str
    tapes: dict[str, Tape]
    agents: dict[str, Callable[..., Any]]
    spawn_step: int  # the parent call whose response precedes the spawn
    order: tuple[RunRef, ...]


@dataclass
class JointBranch:
    tapes: dict[str, Tape]  # each run's whole counterfactual tape
    live_calls: dict[str, int]  # calls that reached `tail`
    task: str | None  # None: the parent never spawned
    result: str | None


@dataclass
class JointBlameReport:
    """`report` is over the flattened steps; `refs[i]` names its step `i`."""

    report: ShapleyReport
    refs: tuple[RunRef, ...]

    def credited(self) -> set[RunRef]:
        return {self.refs[r.step_index] for r in self.report.results if r.necessity}

    def conjunction(self) -> set[RunRef]:
        return {self.refs[i] for i in self.report.conjunction}


def load_joint_session(
    store: TapeStore, session_id: str, agents: Mapping[str, Callable[..., Any]]
) -> JointSession:
    """The two-tape session `session_id`, or `ValueError` for any other shape."""
    runs = store.session_tapes(session_id)
    edges = store.spawn_edges_for_session(session_id)
    if len(runs) != 2 or len(edges) != 1:
        raise ValueError(
            f"joint blame needs exactly two runs and one spawn edge, got {len(runs)} "
            f"run(s) and {len(edges)} edge(s)"
        )
    parent_id, child_id = edges[0]["parent_run_id"], edges[0]["child_run_id"]
    spawn_step = edges[0]["spawn_step_index"]
    if spawn_step is None:
        raise ValueError("the spawn edge has no recorded spawn_step_index")
    tapes = {run_id: store.load_tape(run_id) for run_id in (parent_id, child_id)}
    if not 0 <= spawn_step < len(tapes[parent_id].exchanges) - 1:
        raise ValueError(
            f"spawn_step_index {spawn_step} must name a parent call with at least one after it"
        )
    for run_id, tape in tapes.items():
        if shows_redaction(tape):
            raise ValueError(f"run {run_id!r} is redacted; joint blame does not support that")
        if run_id not in agents:
            raise ValueError(f"no agent given for run {run_id!r}")
    return JointSession(
        parent_id=parent_id,
        child_id=child_id,
        tapes=tapes,
        agents=dict(agents),
        spawn_step=spawn_step,
        order=tuple(session_topological_order(store, session_id)),
    )


class _Run(httpx2.BaseTransport):
    """One run of a joint trial: replays its tape until it diverges."""

    def __init__(
        self,
        run_id: str,
        tape: Tape,
        forced: Mapping[int, bytes],
        tail: httpx2.BaseTransport | None,
        errors: list[DivergenceError],
    ) -> None:
        self.run_id = run_id
        self.tape = tape
        self.forced = forced
        self.tail = tail
        self.errors = errors  # shared by both runs: an agent may swallow one
        self.matcher = matcher_for_tape(tape)[0] or IDENTITY_MATCHER
        self.out = Tape(boundary=tape.boundary, agent_name=tape.agent_name)
        self.calls = 0
        self.live = 0
        self.diverged = False
        # Both built before any patch, so each captures the real `uuid4`.
        self.nondet = BranchNondet(tape.draws, tape.provenance, diverged=lambda: self.diverged)
        self.real = RecordingNondet()

    def fail(self, message: str) -> DivergenceError:
        error = DivergenceError(message)
        self.errors.append(error)
        return error

    def handle_request(self, request: httpx2.Request) -> httpx2.Response:
        i = self.calls
        self.calls += 1
        recorded = self.tape.exchanges[i] if i < len(self.tape.exchanges) else None
        if not self.diverged and (
            recorded is None
            or self.matcher.stored_fingerprint(recorded[0])
            != self.matcher.live_fingerprint(request)
        ):
            raise self.fail(
                f"joint: request #{i} of run {self.run_id!r} moved without a cause: "
                "no forced response and nothing changed on the spawn edge"
            )
        body = self.forced.get(i)
        if body is None and not self.diverged and recorded is not None:
            body = recorded[1]
        status, content_type = 200, "application/json"
        if body is None:
            if self.tail is None:  # unreachable while forced runs require a tail
                raise self.fail(f"joint: request #{i} is live but there is no tail")
            response = self.tail.handle_request(request)
            body = response.read()
            status = response.status_code
            content_type = response.headers.get("content-type", content_type)
            self.live += 1
        elif recorded is not None and body == recorded[1]:
            status = self.tape.exchange_status(i)
            content_type = self.tape.exchange_content_type(i)
        else:
            self.diverged = True
        self.out.append_exchange(
            self.matcher.stored_request(request),
            body,
            request_url=str(request.url),
            response_status=status,
            response_content_type=content_type,
        )
        return httpx2.Response(
            status, headers={"content-type": content_type}, content=body, request=request
        )

    def call(self, agent: Callable[..., Any], argument: Any) -> Any:
        """Run `agent` on this run's client and draws."""
        client = anthropic.Anthropic(
            api_key="sk-ant-joint", http_client=httpx2.Client(transport=self), max_retries=0
        )
        marked = self.nondet.sdk_ids_excluded
        # An unmarked run keeps the real `uuid4`, not the other run's patch.
        mask = None if marked else UuidPatch(self.real, scoped=True)
        if mask is not None:
            mask.install()
        try:
            return run_with_nondet(
                agent,
                client,
                argument,
                nondet=self.nondet,
                patch_uuid=marked,
                scoped=True,
            )
        finally:
            if mask is not None:
                mask.restore()
            served = self.nondet.prefix_draws
            self.out.draws = [*self.tape.draws[:served], *self.nondet.draws]
            if marked:
                self.out.provenance[SDK_IDS_PROVENANCE_KEY] = "true"


def _forced_for(forced: Mapping[RunRef, bytes], run_id: str) -> dict[int, bytes]:
    return {ref.step_index: body for ref, body in forced.items() if ref.run_id == run_id}


def _deliver(result: str, baseline: JointBranch | None) -> str:
    """What the parent receives over the spawn edge."""
    return result


def _trial(
    session: JointSession,
    forced: Mapping[RunRef, bytes],
    tail: httpx2.BaseTransport | None,
    baseline: JointBranch | None,
) -> JointBranch:
    errors: list[DivergenceError] = []
    parent, child = (
        _Run(run_id, session.tapes[run_id], _forced_for(forced, run_id), tail, errors)
        for run_id in (session.parent_id, session.child_id)
    )
    tasks: list[str] = []
    results: list[str] = []

    def spawn(task: str) -> str:
        if tasks:
            raise parent.fail("joint: a second spawn is not supported")
        tasks.append(task)
        if not parent.diverged and parent.calls != session.spawn_step + 1:
            raise parent.fail(
                f"joint: spawned after parent call #{parent.calls - 1}, "
                f"recorded after #{session.spawn_step}"
            )
        if baseline is not None and task != baseline.task:
            child.diverged = True
        result = _deliver(child.call(session.agents[session.child_id], task), baseline)
        results.append(result)
        if baseline is not None and result != baseline.result:
            parent.diverged = True
        return result

    try:
        parent.call(session.agents[session.parent_id], spawn)
    except Exception as exc:
        if errors:
            raise errors[0] from exc
        raise
    if errors:
        raise errors[0]
    for run in (parent, child):
        unspawned = run is child and parent.diverged and not tasks
        if not (run.diverged or unspawned) and run.calls != len(run.tape.exchanges):
            raise DivergenceError(
                f"joint: run {run.run_id!r} made {run.calls} of its "
                f"{len(run.tape.exchanges)} recorded calls without a cause"
            )
    return JointBranch(
        tapes={session.parent_id: parent.out, session.child_id: child.out},
        live_calls={session.parent_id: parent.live, session.child_id: child.live},
        task=tasks[0] if tasks else None,
        result=results[0] if results else None,
    )


def replay_joint(session: JointSession) -> JointBranch:
    """Replay both runs through the spawn edge with no intervention. Raises
    `DivergenceError` unless every request matches and the spawn is where it
    was recorded."""
    return _trial(session, {}, None, None)


def fork_joint(
    session: JointSession,
    forced: Mapping[RunRef, bytes],
    tail: httpx2.BaseTransport | None,
    baseline: JointBranch | None = None,
) -> JointBranch:
    """Force `forced` responses, on either tape, in one joint re-run. `tail`
    serves the calls of a diverged run. `baseline` is `replay_joint(session)`,
    computed if not given."""
    for ref in forced:
        tape = session.tapes.get(ref.run_id)
        if tape is None or not 0 <= ref.step_index < len(tape.exchanges):
            raise ValueError(f"{ref} is not a step of this session")
    if forced and tail is None:
        raise MissingCredentialError("joint blame is offline only: give it a tail transport")
    return _trial(session, forced, tail, baseline or replay_joint(session))


def _flatten(session: JointSession) -> Tape:
    """The session's steps as one tape, for the walk and the price estimate."""
    linear = Tape()
    for ref in session.order:
        tape, i = session.tapes[ref.run_id], ref.step_index
        url = tape.request_urls[i] if i < len(tape.request_urls) else None
        linear.append_exchange(
            *tape.exchange(i),
            request_url=url,
            response_status=tape.exchange_status(i),
            response_content_type=tape.exchange_content_type(i),
        )
    return linear


def joint_shapley_rank(
    session: JointSession,
    oracle: Oracle,
    *,
    perturb_factory: Callable[[RunRef], tuple[bytes, httpx2.BaseTransport]],
    k: int = 5,
    m_samples: int = 3,
    budget_usd: float = 5.0,
) -> JointBlameReport:
    """`BlameEngine.shapley_rank`, with the conjunction check, over both tapes.
    The parent's final response is what gets graded. Refuses a session that does
    not replay (see `replay_joint`)."""
    baseline = replay_joint(session)

    def coalition_fork(spec: CoalitionSpec, tail: httpx2.BaseTransport | None) -> Tape:
        forced = {session.order[iv.step]: iv.mutated_response for iv in spec.interventions}
        return fork_joint(session, forced, tail, baseline).tapes[session.parent_id]

    report = BlameEngine.shapley_rank(
        _flatten(session),
        session.agents[session.parent_id],
        oracle,
        perturb_factory=lambda i: perturb_factory(session.order[i]),
        k=k,
        m_samples=m_samples,
        budget_usd=budget_usd,
        detect_conjunctions=True,
        coalition_fork=coalition_fork,
    )
    return JointBlameReport(report=report, refs=session.order)
