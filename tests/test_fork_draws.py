"""Fork, coalition, rebase, blame, tournament and eval serve the agent's own
nondeterminism draws the way `ReplayVerifier` does. Offline, $0."""

from __future__ import annotations

import threading
import uuid

import anthropic
import httpx2
import pytest

from tests.fakes import make_text_response
from tracefork import evals
from tracefork.blame import BlameEngine, StringMatchOracle
from tracefork.fork import BranchSpec, CoalitionSpec, ForkEngine, compute_branch_digest
from tracefork.matcher import IDENTITY_MATCHER
from tracefork.nondet import DivergenceError, find_divergence
from tracefork.recorder import Recorder
from tracefork.redact import RedactingMatcher, Redactor, secret_value_redactor
from tracefork.replay import ReplayVerifier
from tracefork.store import TapeStore
from tracefork.tape import Tape
from tracefork.tournament import TournamentEngine, Variant
from tracefork.transport import TraceforkTransport

REPLY = make_text_response("SUCCESS ok")
MUTATED = make_text_response("SUCCESS mutated")
ORACLE = StringMatchOracle(success_re="SUCCESS", failure_re="FAIL")
ORACLE_SPEC = {"type": "string_match", "success_re": "SUCCESS", "failure_re": "FAIL"}


class _Fake(httpx2.BaseTransport):
    def __init__(self, reply=REPLY):
        self.reply = reply

    def handle_request(self, request):
        return httpx2.Response(
            200, headers={"content-type": "application/json"}, content=self.reply
        )


def _client(transport):
    return anthropic.Anthropic(
        api_key="sk-ant-test", http_client=httpx2.Client(transport=transport), max_retries=0
    )


def _ask(client, content):
    reply = client.messages.create(
        model="claude-sonnet-4-6", max_tokens=5, messages=[{"role": "user", "content": content}]
    )
    return reply.content[0].text


def _uuid_agent(client):
    a = _ask(client, f"id {uuid.uuid4()}")
    b = _ask(client, f"{a} {uuid.uuid4()}")
    return _ask(client, f"{b} {uuid.uuid4()}")


def _nondet_agent_for(path):
    def agent(client, nondet):
        def draws():
            return (
                f"{nondet.now_iso()} {nondet.random_float()} "
                f"{nondet.get_env('TF_DRAW')} {nondet.read_file(str(path)).decode()}"
            )

        a = _ask(client, draws())
        b = _ask(client, a + draws())
        return _ask(client, b + draws())

    return agent


@pytest.fixture(params=["uuid", "nondet"])
def agent(request, tmp_path, monkeypatch):
    if request.param == "uuid":
        return _uuid_agent
    monkeypatch.setenv("TF_DRAW", "env-value")
    config = tmp_path / "config.txt"
    config.write_text("cfg")
    return _nondet_agent_for(config)


def _record(agent_fn, matcher=None) -> Tape:
    with Recorder(_client(_Fake()), matcher=matcher) as rec:
        if "nondet" in agent_fn.__code__.co_varnames[: agent_fn.__code__.co_argcount]:
            agent_fn(rec.client, nondet=rec.nondet)
        else:
            agent_fn(rec.client)
    return rec.tape


def _full_run(parent: Tape, branch) -> Tape:
    """Parent prefix plus delta: the counterfactual run as one tape."""
    full = Tape()
    for i in range(branch.divergence_step):
        full.append_exchange(*parent.exchange(i))
    for request, response in branch.delta_tape.exchanges:
        full.append_exchange(request, response)
    served = int(branch.delta_tape.provenance["fork_prefix_draws"])
    full.draws = [*parent.draws[:served], *branch.delta_tape.draws]
    full.provenance.update(branch.delta_tape.provenance)
    return full


def _fork(tape, agent_fn, step=1, response=MUTATED, **kw):
    return ForkEngine.fork(
        tape, BranchSpec(step, response), agent_fn, post_fork_transport=_Fake(), **kw
    )


def _coalition(tape, agent_fn, step=1, response=MUTATED):
    return ForkEngine.fork_coalition(
        tape, CoalitionSpec.single(step, response), agent_fn, post_fork_transport=_Fake()
    )


# ── fork / coalition / rebase ────────────────────────────────────────────────


@pytest.mark.parametrize("op", [_fork, _coalition])
def test_fork_serves_recorded_draws_then_records_fresh_ones_on_the_delta(agent, op):
    tape = _record(agent)
    branch = op(tape, agent)

    assert branch.prefix_replayed == 1
    assert branch.tail_recorded == 1
    served = int(branch.delta_tape.provenance["fork_prefix_draws"])
    assert served > 0
    assert branch.delta_tape.draws
    assert branch.delta_tape.draws != tape.draws[served:]  # fresh, not the parent's
    assert ReplayVerifier(_full_run(tape, branch), agent).verify().bit_exact
    assert ReplayVerifier(tape, agent).verify().bit_exact  # parent untouched


def test_promoted_step_zero_branch_replays_bit_exact(agent):
    tape = _record(agent)
    branch = _fork(tape, agent, step=0)

    assert branch.delta_tape.provenance["fork_prefix_draws"] == "0"
    assert ReplayVerifier(branch.delta_tape, agent).verify().bit_exact


def test_forks_differing_only_in_fresh_draws_are_different_branches(agent):
    tape = _record(agent)
    first, second = _fork(tape, agent), _fork(tape, agent)

    assert first.branch_digest != second.branch_digest
    assert first.branch_digest == compute_branch_digest(tape, first.delta_tape, (1,))


@pytest.mark.parametrize("step", [0, 1])
def test_rebase_reuses_the_old_tail_although_ids_are_in_the_prompt(agent, step):
    tape = _record(agent)
    old = _fork(tape, agent, step=step)

    rebased = ForkEngine.rebase(old, tape, agent, post_fork_transport=_Fake())

    assert (rebased.tail_reused, rebased.tail_recorded) == (2 - step, 0)
    assert rebased.delta_tape.draws == old.delta_tape.draws
    assert rebased.branch_digest == old.branch_digest


def test_stored_branch_round_trips_its_draws(tmp_path, agent):
    tape = _record(agent)
    branch = _fork(tape, agent)
    store = TapeStore(str(tmp_path / "store.db"))
    store.save_tape(tape, run_id="p")
    branch_id = store.save_branch(
        parent_run_id="p",
        divergence_step=1,
        delta_tape=branch.delta_tape,
        parent_tape_digest=branch.parent_tape_digest,
        branch_digest=branch.branch_digest,
    )

    loaded = store.load_branch(branch_id)["delta_tape"]

    assert loaded.draws == branch.delta_tape.draws
    assert compute_branch_digest(tape, loaded, (1,)) == branch.branch_digest
    store.close()


def _clock_agent(draws_per_turn, kind="now_iso"):
    """Draws that never reach a request, so only the draw log can object."""

    def agent(client, nondet):
        for _ in range(draws_per_turn):
            getattr(nondet, kind)()
        a = _ask(client, "one")
        _ask(client, a)

    return agent


@pytest.mark.parametrize("changed", [_clock_agent(2), _clock_agent(1, "random_float")])
def test_prefix_over_draw_or_wrong_kind_raises_divergence(changed):
    tape = _record(_clock_agent(1))
    with pytest.raises(DivergenceError):
        _fork(tape, changed)


def test_prefix_under_draw_is_allowed_and_counted():
    tape = _record(_clock_agent(2))
    branch = _fork(tape, _clock_agent(1))
    assert branch.delta_tape.provenance["fork_prefix_draws"] == "1"
    assert branch.delta_tape.draws == []


def test_unmarked_tape_gives_the_same_delta_as_before():
    def agent(client):
        _ask(client, _ask(client, "one"))

    tape = Tape()
    agent(_client(TraceforkTransport("record", tape, _Fake())))

    branch = _fork(tape, agent)

    expected = Tape()
    for request, response in branch.delta_tape.exchanges:
        expected.append_exchange(request, response)
    assert branch.delta_tape.to_bytes() == expected.to_bytes()


def test_marked_tape_without_draws_records_tail_draws():
    def agent(client):
        first = _ask(client, "one")
        _ask(client, f"{first} {uuid.uuid4()}" if "mutated" in first else first)

    tape = _record(agent)
    assert tape.draws == []

    branch = _fork(tape, agent, step=0)

    assert [kind for kind, _ in branch.delta_tape.draws] == ["uuid"]
    assert ReplayVerifier(branch.delta_tape, agent).verify().bit_exact


def test_redacting_matcher_keeps_a_tail_env_secret_off_the_delta(monkeypatch):
    monkeypatch.setenv("TF_SECRET", "hunter2-hunter2")
    matcher = RedactingMatcher(
        IDENTITY_MATCHER, Redactor(request_filters=(secret_value_redactor(["TF_SECRET"]),))
    )
    seen = []

    def agent(client, nondet):
        first = _ask(client, "one")
        if "mutated" in first:
            seen.append(nondet.get_env("TF_SECRET"))
        _ask(client, first)

    tape = _record(agent, matcher=matcher)
    branch = _fork(tape, agent, step=0, matcher=matcher)

    assert seen == ["hunter2-hunter2"]  # the live agent gets the real value
    assert branch.delta_tape.draws
    assert "hunter2" not in str(branch.delta_tape.draws)


# ── concurrency ──────────────────────────────────────────────────────────────


def test_concurrent_forks_each_get_their_own_draws():
    """ "left" installs its patch, then "right" does, and "left" draws again
    while the later patch is still installed."""
    real = uuid.uuid4
    left_ready, right_ready, left_done = (threading.Event() for _ in range(3))
    results: dict[str, object] = {}

    def make_agent(name, before_second_draw=lambda: None):
        def agent(client):
            a = _ask(client, f"{name} {uuid.uuid4()}")
            before_second_draw()
            _ask(client, f"{a} {uuid.uuid4()}")

        return agent

    def left_pause():
        left_ready.set()
        assert right_ready.wait(10)

    def right_pause():
        right_ready.set()
        assert left_done.wait(10)

    tapes = {name: _record(make_agent(name)) for name in ("left", "right")}

    def run(name, pause):
        try:
            results[name] = _fork(tapes[name], make_agent(name, pause))
        except BaseException as exc:
            results[name] = exc
        finally:
            if name == "left":
                left_done.set()

    left = threading.Thread(target=run, args=("left", left_pause))
    right = threading.Thread(target=run, args=("right", right_pause))
    left.start()
    assert left_ready.wait(10)
    right.start()
    left.join(20)
    right.join(20)

    assert uuid.uuid4 is real
    assert set(results) == {"left", "right"}
    for name, branch in results.items():
        assert not isinstance(branch, BaseException), find_divergence(branch) or branch
        replay = ReplayVerifier(_full_run(tapes[name], branch), make_agent(name)).verify()
        assert replay.bit_exact


# ── blame / Shapley / tournament ─────────────────────────────────────────────


def _perturb(_step):
    return MUTATED, _Fake()


def test_blame_has_no_undefined_trials(agent):
    tape = _record(agent)
    report = BlameEngine.rank(tape, agent, ORACLE, perturb_factory=_perturb, k=2)
    assert [r.valid_trials for r in report.results] == [2, 2, 2]


def test_shapley_has_no_undefined_trials(agent):
    tape = _record(agent)
    failing = make_text_response("FAIL")
    report = BlameEngine.shapley_rank(
        tape,
        agent,
        ORACLE,
        perturb_factory=lambda _: (failing, _Fake(failing)),
        k=2,
        m_samples=1,
    )
    assert [r.sufficiency_score for r in report.results] == [1.0, 1.0, 1.0]
    assert report.results[0].coalition_flip_rate == 1.0


def test_tournament_has_no_undefined_trials(agent):
    tape = _record(agent)
    variants = [Variant("a", MUTATED, _Fake()), Variant("b", REPLY, _Fake())]
    report = TournamentEngine.run(
        tape, step_index=1, variants=variants, agent_fn=agent, oracle=ORACLE, k=2
    )
    assert [r.valid_trials for r in report.results] == [2, 2]


# ── evals ────────────────────────────────────────────────────────────────────


def _case(tape_dir, tape, start_step):
    evals.add_case(
        tape_dir,
        {
            "id": "c",
            "status": "confirmed",
            "start_step": start_step,
            "expected_behavior": "succeeds",
            "oracle": ORACLE_SPEC,
            "input": None,
            "recorded_verdict": True,
            "provenance": {"run_id": "r", "method": "manual"},
        },
        tape,
    )
    return evals.load_dataset(tape_dir)


def _run(dataset, agent_fn):
    return evals.run_dataset(dataset, agent_fn, lambda *_: _Fake(), k=2).cases[0]


def test_eval_from_a_later_step_serves_the_recorded_draws(tmp_path, monkeypatch):
    def nondet_agent(client, nondet):
        a = _ask(client, f"{nondet.now_iso()} {nondet.random_float()}")
        _ask(client, f"{a} {nondet.now_iso()}")

    for i, agent_fn in enumerate((_uuid_agent, nondet_agent)):
        dataset = _case(tmp_path / str(i), _record(agent_fn), 1)
        case = _run(dataset, agent_fn)
        assert (case.undefined, case.successes) == (0, 2), case.first_error


def test_eval_dataset_never_stores_env_or_file_draws(tmp_path, agent):
    tape = _record(agent)
    stored = _case(tmp_path / "d", tape, 1).cases[0].tape
    if any(kind in ("env", "read_file") for kind, _ in tape.draws):
        assert stored.draws == []
        assert "sdk_ids_excluded" not in stored.provenance
    else:
        assert stored.draws == tape.draws


def test_eval_from_step_zero_supplies_a_required_nondet(tmp_path):
    def agent_fn(client, nondet):
        _ask(client, nondet.now_iso())

    dataset = _case(tmp_path, _record(agent_fn), 0)
    assert dataset.cases[0].tape.draws == []
    case = _run(dataset, agent_fn)
    assert (case.undefined, case.successes) == (0, 2), case.first_error


def test_an_eval_of_a_changed_agent_may_draw_differently_in_the_prefix(tmp_path):
    """Evals compare versions of an agent: the requests are what must match."""

    def recorded(client):
        a = _ask(client, "q")
        _ask(client, f"{a} {uuid.uuid4().hex}")

    def changed(client):
        for _ in range(3):  # ids that never reach a request
            uuid.uuid4()
        a = _ask(client, "q")
        _ask(client, f"{a} {uuid.uuid4().hex}")

    dataset = _case(tmp_path, _record(recorded), 1)
    case = _run(dataset, changed)
    assert (case.undefined, case.successes) == (0, 2), case.first_error

    def changed_prefix(client):
        _ask(client, "other")

    assert _run(dataset, changed_prefix).undefined == 2
