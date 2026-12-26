"""Settlement-diff export tests -- offline, no API keys.

`settlement.py` decodes a winning fork's post-divergence
`delta_tape.tool_exchanges` into `SettlementOp`s and renders them as a
portable, in-toto-Statement-shaped JSON artifact. These tests exercise both
halves of the dual-input contract (`diff.py`'s pattern: a live `fork.Branch`
vs. a plain store-reloaded `Tape` + `divergence_step`), the empty/degenerate
cases, the JSON round-trip, and a `Tape.digest()` byte-stability regression
guard (this module must never feed anything into `digest()`).
"""

from __future__ import annotations

import json

import anthropic
import httpx2
import pytest

from tests.fakes import ScriptedFakeLLM, make_text_response
from tests.toolwire import anthropic_events, sse
from tracefork.fork import Branch, BranchSpec, CoalitionSpec, ForkEngine, StepIntervention
from tracefork.settlement import (
    SETTLEMENT_DIFF_KIND,
    SettlementDiff,
    SettlementOp,
    branch_settlement_diff,
    to_settlement_json,
)
from tracefork.tape import Tape
from tracefork.tools import (
    NativeToolSeam,
    make_request_frame,
    make_result_frame,
    make_tool_call_frame,
)
from tracefork.transport import TraceforkTransport
from tracefork.wire import make_tool_use_response


def _build_parent_tape() -> Tape:
    tape = Tape()
    tape.append_exchange(b'{"model":"claude-sonnet-4-6"}', b'{"text":"hi"}')
    return tape


def _build_delta_tape_with_tool_calls(parent: Tape) -> Tape:
    """A delta_tape carrying two synthetic `tools/call` exchanges -- built
    from `tools.py`'s own frame constructors, never a hand-rolled JSON
    string, so this test exercises the real wire shape."""
    delta = Tape(boundary=parent.boundary, agent_name=parent.agent_name)
    delta.append_tool_exchange(
        make_tool_call_frame(1, "read_file", {"path": "/etc/hosts"}),
        make_result_frame(1, {"content": "127.0.0.1 localhost"}),
    )
    delta.append_tool_exchange(
        make_tool_call_frame(2, "write_file", {"path": "/tmp/out.txt", "content": "done"}),
        make_result_frame(2, {"ok": True}),
    )
    return delta


def _expected_ops() -> tuple[SettlementOp, ...]:
    return (
        SettlementOp(
            tool_name="read_file",
            arguments={"path": "/etc/hosts"},
            result={"content": "127.0.0.1 localhost"},
            step_index=0,
        ),
        SettlementOp(
            tool_name="write_file",
            arguments={"path": "/tmp/out.txt", "content": "done"},
            result={"ok": True},
            step_index=1,
        ),
    )


# ── branch_settlement_diff: live fork.Branch input ───────────────────────────


def test_branch_settlement_diff_live_branch_ops_match_in_order():
    parent_tape = _build_parent_tape()
    delta_tape = _build_delta_tape_with_tool_calls(parent_tape)
    branch = Branch(
        parent_tape=parent_tape,
        divergence_step=0,
        delta_tape=delta_tape,
        branch_digest="branchdigest123",
    )

    diff = branch_settlement_diff(parent_tape, branch)

    assert isinstance(diff, SettlementDiff)
    assert diff.parent_tape_digest == parent_tape.digest()
    assert diff.branch_digest == "branchdigest123"
    assert diff.divergence_step == 0
    assert diff.ops == _expected_ops()


# ── branch_settlement_diff: plain store-reloaded Tape input ──────────────────


def test_branch_settlement_diff_plain_tape_produces_byte_identical_ops():
    parent_tape = _build_parent_tape()
    delta_tape = _build_delta_tape_with_tool_calls(parent_tape)

    diff = branch_settlement_diff(parent_tape, delta_tape, divergence_step=0)

    assert diff.ops == _expected_ops()
    # No branch object here -- branch_digest defaults to "" unless supplied.
    assert diff.branch_digest == ""


def test_branch_settlement_diff_plain_tape_accepts_explicit_branch_digest():
    parent_tape = _build_parent_tape()
    delta_tape = _build_delta_tape_with_tool_calls(parent_tape)

    diff = branch_settlement_diff(
        parent_tape, delta_tape, divergence_step=0, branch_digest="stored-digest"
    )

    assert diff.branch_digest == "stored-digest"
    assert diff.ops == _expected_ops()


def test_branch_settlement_diff_plain_tape_without_divergence_step_raises():
    parent_tape = _build_parent_tape()
    delta_tape = _build_delta_tape_with_tool_calls(parent_tape)

    try:
        branch_settlement_diff(parent_tape, delta_tape)
        raise AssertionError("expected ValueError")
    except ValueError as exc:
        assert "divergence_step" in str(exc)


# ── empty / degenerate tool_exchanges ─────────────────────────────────────────


def test_branch_settlement_diff_empty_tool_exchanges_yields_empty_ops():
    parent_tape = _build_parent_tape()
    delta_tape = Tape(boundary=parent_tape.boundary, agent_name=parent_tape.agent_name)

    diff = branch_settlement_diff(parent_tape, delta_tape, divergence_step=0)

    assert diff.ops == ()


def test_branch_settlement_diff_skips_non_tool_call_frames_without_crashing():
    """A tool_exchanges entry that isn't a `tools/call` request (e.g. a
    plain JSON-RPC result frame with no `method`) is skipped, not a crash --
    mirrors `effects.py`'s own best-effort decode discipline."""
    parent_tape = _build_parent_tape()
    delta_tape = Tape(boundary=parent_tape.boundary, agent_name=parent_tape.agent_name)
    delta_tape.append_tool_exchange(
        make_request_frame(1, "not_a_tool_call", {"foo": "bar"}),
        make_result_frame(1, {"ignored": True}),
    )
    delta_tape.append_tool_exchange(
        make_tool_call_frame(2, "read_file", {"path": "/etc/hosts"}),
        make_result_frame(2, {"content": "127.0.0.1 localhost"}),
    )

    diff = branch_settlement_diff(parent_tape, delta_tape, divergence_step=0)

    assert len(diff.ops) == 1
    assert diff.ops[0].tool_name == "read_file"
    assert diff.ops[0].step_index == 1  # position within tool_exchanges, unshifted


# ── to_settlement_json ────────────────────────────────────────────────────────


def test_to_settlement_json_round_trips_and_preserves_every_field():
    parent_tape = _build_parent_tape()
    delta_tape = _build_delta_tape_with_tool_calls(parent_tape)
    diff = branch_settlement_diff(
        parent_tape, delta_tape, divergence_step=3, branch_digest="abc123"
    )

    payload = to_settlement_json(diff)
    round_tripped = json.loads(json.dumps(payload))

    assert round_tripped["kind"] == SETTLEMENT_DIFF_KIND == "tracefork.settlement_diff/v1"
    assert round_tripped["subject"]["parent_tape_digest"] == diff.parent_tape_digest
    assert round_tripped["subject"]["branch_digest"] == "abc123"
    assert round_tripped["predicate"]["divergence_step"] == 3
    ops_json = round_tripped["predicate"]["ops"]
    assert len(ops_json) == len(diff.ops)
    for op_json, op in zip(ops_json, diff.ops, strict=True):
        assert op_json["tool_name"] == op.tool_name
        assert op_json["arguments"] == op.arguments
        assert op_json["result"] == op.result
        assert op_json["step_index"] == op.step_index


def test_to_settlement_json_empty_ops_round_trips_cleanly():
    parent_tape = _build_parent_tape()
    delta_tape = Tape(boundary=parent_tape.boundary, agent_name=parent_tape.agent_name)
    diff = branch_settlement_diff(parent_tape, delta_tape, divergence_step=0)

    round_tripped = json.loads(json.dumps(to_settlement_json(diff)))

    assert round_tripped["predicate"]["ops"] == []


# ── digest()-byte-stability regression guard ─────────────────────────────────


def test_branch_settlement_diff_never_changes_parent_tape_digest():
    """This module must never feed anything into `Tape.digest()` -- a
    regression here would silently break the hash chain byte-stability
    invariant every existing tape/replay/fork test depends on."""
    parent_tape = _build_parent_tape()
    delta_tape = _build_delta_tape_with_tool_calls(parent_tape)
    digest_before = parent_tape.digest()

    branch_settlement_diff(parent_tape, delta_tape, divergence_step=0)

    assert parent_tape.digest() == digest_before


# ── requested calls: tool_use blocks in the branch tail ─────────────────────

_ARGS = {"path": "/x/y", "content": "hi"}


def _agent(client: anthropic.Anthropic) -> None:
    for turn in ("one", "two"):
        client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=10,
            messages=[{"role": "user", "content": turn}],
        )


def _parent() -> Tape:
    tape = Tape()
    fake = ScriptedFakeLLM([make_text_response("a"), make_text_response("b")])
    transport = TraceforkTransport("record", tape, fake)
    client = httpx2.Client(transport=transport)
    _agent(anthropic.Anthropic(api_key="sk-ant-fake", http_client=client))
    return tape


def _requested(
    *responses: bytes, frames: list[tuple[bytes, bytes]] | None = None
) -> SettlementDiff:
    delta = Tape()
    for response in responses:
        delta.append_exchange(b"{}", response)
    for request, response in frames or []:
        delta.append_tool_exchange(request, response)
    return branch_settlement_diff(Tape(), delta, divergence_step=1)


def _frame(name, args, response=None) -> tuple[bytes, bytes]:
    return make_tool_call_frame(1, name, args), response or make_result_frame(1, {"ok": True})


@pytest.mark.parametrize("coalition", [False, True])
def test_forked_tool_use_is_a_requested_call_not_an_op(coalition):
    parent = _parent()
    digest = parent.digest()
    response = make_tool_use_response("write_file", _ARGS)
    tail = ScriptedFakeLLM([make_text_response("z")])
    if coalition:
        spec = CoalitionSpec((StepIntervention(1, response),))
        branch = ForkEngine.fork_coalition(parent, spec, _agent, post_fork_transport=tail)
    else:
        branch = ForkEngine.fork(parent, BranchSpec(1, response), _agent, post_fork_transport=tail)

    diff = branch_settlement_diff(parent, branch)
    reloaded = branch_settlement_diff(
        parent,
        Tape.from_bytes(branch.delta_tape.to_bytes()),
        divergence_step=branch.divergence_step,
        branch_digest=branch.branch_digest,
    )

    assert diff == reloaded
    assert parent.digest() == digest
    predicate = to_settlement_json(diff)["predicate"]
    assert predicate["ops"] == []
    (call,) = predicate["requested_calls"]
    assert call.pop("tool_use_id")
    assert call == {
        "tool_name": "write_file",
        "arguments": _ARGS,
        "exchange_step": 1,
        "result_recorded": False,
    }
    assert predicate["unreadable_responses"] == []


@pytest.mark.parametrize(
    "frame_args",
    [
        _ARGS,
        {"args": [], "kwargs": _ARGS},
        {"args": ["hi", "/x/y"], "kwargs": {}},
        {"args": ["/x/y"], "kwargs": {"content": "hi"}},
    ],
)
def test_a_call_with_a_matching_frame_is_listed_once(frame_args):
    diff = _requested(
        make_tool_use_response("write_file", _ARGS), frames=[_frame("write_file", frame_args)]
    )

    assert len(diff.ops) == 1 and diff.ops[0].result_recorded
    assert diff.requested_calls == ()


def test_native_tool_seam_frame_matches_its_tool_use():
    delta = Tape()
    delta.append_exchange(b"{}", make_tool_use_response("write_file", _ARGS))
    seam = NativeToolSeam(delta, "record")
    seam.tool("write_file")(lambda path, content: True)("/x/y", content="hi")

    diff = branch_settlement_diff(Tape(), delta, divergence_step=0)

    assert len(diff.ops) == 1
    assert diff.requested_calls == ()


def test_matching_is_one_to_one_and_argument_sensitive():
    use = make_tool_use_response("write_file", _ARGS)

    twice = _requested(use, use, frames=[_frame("write_file", _ARGS)])
    other = _requested(use, frames=[_frame("write_file", {"path": "/else"})])

    assert [c.exchange_step for c in twice.requested_calls] == [2]
    assert len(other.ops) == 1
    assert [c.arguments for c in other.requested_calls] == [_ARGS]


def test_error_frame_has_no_recorded_result():
    error = b'{"jsonrpc":"2.0","id":1,"error":{"code":1,"message":"no"}}'

    diff = _requested(frames=[_frame("write_file", _ARGS, error)])

    assert diff.ops[0].result_recorded is False
    assert to_settlement_json(diff)["predicate"]["ops"][0]["result_recorded"] is False


def test_streamed_call_is_exported_and_unreadable_stream_is_listed():
    good = sse(*anthropic_events(("write_file", json.dumps(_ARGS))))

    diff = _requested(good, b"garbage")

    assert [(c.tool_name, c.arguments) for c in diff.requested_calls] == [("write_file", _ARGS)]
    (unreadable,) = to_settlement_json(diff)["predicate"]["unreadable_responses"]
    assert unreadable["exchange_step"] == 2 and unreadable["reason"]


def _swapped(*positional) -> tuple[list, list]:
    requests = [{"src": "a", "dst": "b"}, {"src": "b", "dst": "a"}]
    delta = Tape(exchanges=[(b"{}", make_tool_use_response("cp", r)) for r in requests])
    for i, args in enumerate(positional):
        frame = make_tool_call_frame(i, "cp", args)
        delta.append_tool_exchange(frame, make_result_frame(i, {}))
    diff = branch_settlement_diff(Tape(), delta, divergence_step=0)
    return [c.arguments for c in diff.requested_calls], requests


def test_a_positional_frame_absorbs_the_request_with_its_argument_order():
    left, (first, _second) = _swapped({"args": ["b", "a"], "kwargs": {}})
    assert left == [first]


def test_an_exact_frame_is_matched_before_a_positional_one():
    left, _ = _swapped({"args": ["a", "b"], "kwargs": {}}, {"src": "b", "dst": "a"})
    assert left == []


def test_an_ambiguous_positional_frame_absorbs_nothing():
    requests = [{"x": 1, "y": 2, "z": 3}, {"x": 2, "y": 1, "z": 3}]
    delta = Tape(exchanges=[(b"{}", make_tool_use_response("f", r)) for r in requests])
    frame = make_tool_call_frame(0, "f", {"args": [3, 1, 2], "kwargs": {}})
    delta.append_tool_exchange(frame, make_result_frame(0, {}))
    diff = branch_settlement_diff(Tape(), delta, divergence_step=0)
    assert [c.arguments for c in diff.requested_calls] == requests
