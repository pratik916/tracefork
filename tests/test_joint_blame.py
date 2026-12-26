"""`joint_blame.py`: joint coalition blame over a two-tape session. Offline, $0."""

from __future__ import annotations

import contextlib
import uuid

import anthropic
import httpx2
import pytest

from tracefork import joint_blame, joint_validate
from tracefork.blame import (
    BlameEngine,
    BudgetExceededError,
    StringMatchOracle,
    exchange_costs,
)
from tracefork.cross_tape_blame import RunRef
from tracefork.fork import CoalitionSpec, ForkEngine, MissingCredentialError, StepIntervention
from tracefork.joint_blame import (
    fork_joint,
    joint_shapley_rank,
    load_joint_session,
    replay_joint,
)
from tracefork.joint_validate import (
    CHILD_ID,
    PARENT_ID,
    JointFixtureTail,
    build_joint_session,
    child_agent,
    make_joint_perturb_factory,
    parent_agent,
    run_joint_validation,
)
from tracefork.nondet import DivergenceError
from tracefork.recorder import Recorder
from tracefork.store import TapeStore
from tracefork.tape import Tape
from tracefork.wire import make_text_response

P0, P1 = RunRef(PARENT_ID, 0), RunRef(PARENT_ID, 1)
C0, C1 = RunRef(CHILD_ID, 0), RunRef(CHILD_ID, 1)
ORACLE = StringMatchOracle(success_re="SUCCESS", failure_re="FAIL")
AGENTS = {PARENT_ID: parent_agent, CHILD_ID: child_agent}


def reply(text):
    return make_text_response(text)


@pytest.fixture
def store(tmp_path):
    opened = TapeStore(str(tmp_path / "joint.db"))
    yield opened
    opened.close()


@pytest.fixture
def session(store):
    return load_joint_session(store, build_joint_session(store), AGENTS)


# ── validation ───────────────────────────────────────────────────────────────


def test_every_planted_cause_is_credited_and_nothing_else():
    report = run_joint_validation()
    wrong = {s.name: (s.planted, s.credited) for s in report.scenarios if not s.passed}
    assert report.all_passed, wrong
    assert len(report.scenarios) == len(joint_validate.SCENARIOS)


def _drop_child_result(monkeypatch):
    monkeypatch.setattr(
        joint_blame,
        "_deliver",
        lambda result, baseline: result if baseline is None else baseline.result,
    )


def _ignore_child_interventions(monkeypatch):
    real = joint_blame._forced_for
    monkeypatch.setattr(
        joint_blame,
        "_forced_for",
        lambda forced, run_id: {} if run_id == CHILD_ID else real(forced, run_id),
    )


def _disable_conjunction_check(monkeypatch):
    real = BlameEngine.shapley_rank
    monkeypatch.setattr(
        BlameEngine,
        "shapley_rank",
        lambda *a, **kw: real(*a, **{**kw, "detect_conjunctions": False}),
    )


def test_validation_fails_when_the_engine_is_broken(monkeypatch):
    for break_engine in (
        _drop_child_result,
        _ignore_child_interventions,
        _disable_conjunction_check,
    ):
        with monkeypatch.context() as patched:
            break_engine(patched)
            assert not run_joint_validation().all_passed, break_engine.__name__


# ── divergence semantics ─────────────────────────────────────────────────────


def test_no_intervention_replays_both_tapes_for_free(session):
    branch = replay_joint(session)
    assert branch.live_calls == {PARENT_ID: 0, CHILD_ID: 0}
    for run_id, tape in session.tapes.items():
        assert branch.tapes[run_id].digest() == tape.digest()


def test_a_contained_child_fault_costs_the_parent_nothing(session):
    branch = fork_joint(session, {C0: reply("unreported")}, JointFixtureTail())
    assert branch.live_calls == {PARENT_ID: 0, CHILD_ID: 1}
    assert branch.tapes[PARENT_ID].digest() == session.tapes[PARENT_ID].digest()


def test_an_extra_child_call_does_not_shift_the_parent_steps(session):
    forced = {C0: reply("report: [[RETRY]]"), P1: reply("forced parent reply")}

    branch = fork_joint(session, forced, JointFixtureTail())

    assert len(branch.tapes[CHILD_ID].exchanges) == 3
    assert branch.tapes[PARENT_ID].exchange(1)[1] == forced[P1]

    # The same coalition on the flattened tape counts positions, and misses P1.
    def flat_agent(client):
        parent_agent(client, lambda task: child_agent(client, task))

    flat = ForkEngine.fork_coalition(
        joint_blame._flatten(session),
        CoalitionSpec(
            tuple(StepIntervention(session.order.index(ref), body) for ref, body in forced.items())
        ),
        flat_agent,
        post_fork_transport=JointFixtureTail(),
    )
    hit = next(req for req, resp in flat.delta_tape.exchanges if resp == forced[P1])
    assert b"the child said" not in hit


def test_a_value_passed_outside_the_spawn_edge_is_a_divergence(store):
    side_channel: list[str] = []

    def leaky_child(client, task):
        messages = [{"role": "user", "content": f"take a note on: {task}"}]
        first = client.messages.create(model="m", max_tokens=9, messages=messages)
        side_channel[:] = [first.content[0].text]
        messages = [{"role": "user", "content": "write your report"}]
        return client.messages.create(model="m", max_tokens=9, messages=messages).content[0].text

    def leaky_parent(client, spawn):
        ask = joint_validate._ask
        messages: list = []
        result = spawn(ask(client, messages, "plan the task"))
        ask(client, messages, f"the child said: {result} {side_channel[0]}")
        return ask(client, messages, "give the FINAL answer")

    session = _record_session(store, leaky_parent, leaky_child)
    replay_joint(session)
    with pytest.raises(DivergenceError, match="without a cause"):
        fork_joint(session, {C0: reply("changed")}, JointFixtureTail())


def test_a_swallowed_divergence_still_fails_the_trial(store):
    state = {"prompt": "one"}

    def parent(client, spawn):
        with contextlib.suppress(Exception):
            joint_validate._ask(client, [], state["prompt"])
        spawn("task")
        joint_validate._ask(client, [], "two")

    session = _record_session(store, parent, child_agent, task="task")
    state["prompt"] = "changed"
    with pytest.raises(DivergenceError):
        replay_joint(session)


def test_a_second_spawn_is_refused(store):
    state = {"spawns": 1}

    def parent(client, spawn):
        joint_validate._ask(client, [], "one")
        for _ in range(state["spawns"]):
            spawn("task")
        joint_validate._ask(client, [], "two")

    session = _record_session(store, parent, child_agent, task="task")
    state["spawns"] = 2
    with pytest.raises(DivergenceError, match="second spawn"):
        replay_joint(session)


def test_forks_need_a_tail_and_known_steps(session):
    with pytest.raises(MissingCredentialError):
        fork_joint(session, {C0: reply("x")}, None)
    with pytest.raises(ValueError, match="not a step"):
        fork_joint(session, {RunRef(CHILD_ID, 9): reply("x")}, JointFixtureTail())
    with pytest.raises(MissingCredentialError):
        joint_shapley_rank(
            session, ORACLE, perturb_factory=lambda ref: (reply("x"), None), k=1, m_samples=1
        )


# ── draws ────────────────────────────────────────────────────────────────────


def _record_session(store, parent, child, task="ok, continuing"):
    """Record the two runs separately, each with its own `Recorder` (nesting two
    would log the child's ids on the parent tape too). `task` is what `parent`
    hands `spawn`."""

    def client():
        return anthropic.Anthropic(
            api_key="sk-ant-test",
            http_client=httpx2.Client(transport=JointFixtureTail()),
            max_retries=0,
        )

    def run(agent, argument):
        with Recorder(client()) as rec:
            takes = "nondet" in agent.__code__.co_varnames[: agent.__code__.co_argcount]
            extra = {"nondet": rec.nondet} if takes else {}
            result = agent(rec.client, argument, **extra)
        return rec.tape, result

    child_tape, result = run(child, task)
    tasks: list[str] = []

    def capture(handed):
        tasks.append(handed)
        return result

    parent_tape = run(parent, capture)[0]
    assert tasks == [task]

    store.save_tape(parent_tape, run_id=PARENT_ID)
    store.save_tape(child_tape, run_id=CHILD_ID)
    session_id = store.create_session(root_run_id=PARENT_ID)
    store.add_spawn_edge(
        session_id=session_id, parent_run_id=PARENT_ID, child_run_id=CHILD_ID, spawn_step_index=0
    )
    return load_joint_session(store, session_id, {PARENT_ID: parent, CHILD_ID: child})


def test_each_run_gets_its_own_draws(store):
    def child(client, task, nondet):
        first = joint_validate._ask(client, [], f"{task} {nondet.now_iso()} {uuid.uuid4()}")
        return "report: " + joint_validate._ask(client, [], f"{first} {uuid.uuid4()}")

    def parent(client, spawn):
        result = spawn(joint_validate._ask(client, [], f"plan {uuid.uuid4()}"))
        return joint_validate._ask(client, [], f"{result} {uuid.uuid4()}")

    session = _record_session(store, parent, child)
    assert replay_joint(session).live_calls == {PARENT_ID: 0, CHILD_ID: 0}

    branch = fork_joint(session, {C0: reply("changed"), C1: reply("new")}, JointFixtureTail())

    for run_id, tape in session.tapes.items():
        draws = branch.tapes[run_id].draws
        assert len(draws) == len(tape.draws)
        assert draws[0] == tape.draws[0]  # prefix: its own recorded draws
        assert draws[-1] != tape.draws[-1]  # after its divergence: fresh


def test_an_unmarked_child_does_not_consume_the_parent_draws(store):
    def child(client, task):
        uuid.uuid4()  # not in any request
        return "report: " + joint_validate._ask(client, [], task)

    def parent(client, spawn):
        result = spawn(joint_validate._ask(client, [], f"plan {uuid.uuid4()}"))
        return joint_validate._ask(client, [], f"{result} {uuid.uuid4()}")

    session = _record_session(store, parent, child)
    plain = session.tapes[CHILD_ID]
    plain.draws, plain.provenance = [], {}

    replay_joint(session)


# ── session shape ────────────────────────────────────────────────────────────


def _store_session(store, runs, edges, parent_steps=2):
    for run_id in runs:
        tape = Tape()
        for i in range(parent_steps):
            tape.append_exchange(f"{run_id}{i}".encode(), reply("ok"))
        store.save_tape(tape, run_id=run_id)
    session_id = store.create_session(root_run_id=runs[0])
    for parent, child, step in edges:
        store.add_spawn_edge(
            session_id=session_id,
            parent_run_id=parent,
            child_run_id=child,
            spawn_step_index=step,
        )
    return session_id


@pytest.mark.parametrize(
    ("runs", "edges", "message"),
    [
        (["p"], [], "exactly two runs"),
        (["p", "c", "d"], [("p", "c", 0), ("p", "d", 0)], "exactly two runs"),
        (["p", "c"], [("p", "c", 0), ("p", "c", 0)], "one spawn edge"),
        (["p", "c"], [("p", "c", None)], "no recorded spawn_step_index"),
        (["p", "c"], [("p", "c", 1)], "at least one after it"),
    ],
)
def test_other_session_shapes_are_refused(store, runs, edges, message):
    session_id = _store_session(store, runs, edges)
    with pytest.raises(ValueError, match=message):
        load_joint_session(store, session_id, dict.fromkeys(runs, parent_agent))


def test_a_missing_agent_or_a_redacted_tape_is_refused(store):
    session_id = _store_session(store, ["p", "c"], [("p", "c", 0)])
    with pytest.raises(ValueError, match="no agent"):
        load_joint_session(store, session_id, {"p": parent_agent})
    redacted = store.load_tape("c")
    redacted.content_redacted = True
    store.save_tape(redacted, run_id="c", overwrite=True)
    with pytest.raises(ValueError, match="redacted"):
        load_joint_session(store, session_id, {"p": parent_agent, "c": child_agent})


# ── budget and the blame.py hook ─────────────────────────────────────────────


def test_over_budget_raises_before_any_trial(session):
    calls: list[RunRef] = []

    def factory(ref):
        calls.append(ref)
        return reply("x"), JointFixtureTail()

    with pytest.raises(BudgetExceededError):
        joint_shapley_rank(session, ORACLE, perturb_factory=factory, budget_usd=0.0)
    assert calls == []


def test_live_calls_stay_within_the_estimate(session):
    live = []

    class Counting(JointFixtureTail):
        def handle_request(self, request):
            live.append(1)
            return super().handle_request(request)

    inner = make_joint_perturb_factory({C0: f"report: {joint_validate._GATE}"})
    joint = joint_shapley_rank(
        session,
        ORACLE,
        perturb_factory=lambda ref: (inner(ref)[0], Counting()),
        k=2,
        m_samples=2,
    )
    per_call = exchange_costs(joint_blame._flatten(session))[0]
    assert 0 < len(live) * per_call <= joint.report.est_cost_usd


def test_a_coalition_fork_hook_reports_like_the_default(session):
    tape = joint_blame._flatten(session)

    def flat_agent(client):
        parent_agent(client, lambda task: child_agent(client, task))

    def hook(spec, tail):
        return ForkEngine.fork_coalition(
            tape, spec, flat_agent, post_fork_transport=tail
        ).delta_tape

    def rank(**kw):
        return BlameEngine.shapley_rank(
            tape,
            flat_agent,
            ORACLE,
            perturb_factory=lambda i: (reply("inert note"), JointFixtureTail()),
            k=2,
            m_samples=1,
            detect_conjunctions=True,
            **kw,
        )

    assert rank(coalition_fork=hook).results == rank().results
    with pytest.raises(ValueError, match="do not apply"):
        rank(coalition_fork=hook, boundary_guard=True)
