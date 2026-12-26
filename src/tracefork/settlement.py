"""Settlement-adjacent diff export: the tool calls in a winning fork's
post-divergence tail, rendered as a portable, framework-agnostic artifact for an
external apply/settlement layer to consume.

Two kinds of evidence are kept apart, because only one says a call ran:

* `ops` -- `tools/call` JSON-RPC frame pairs in `delta_tape.tool_exchanges`,
  present when the tail-record `agent_fn` wired a `tools.py` `ToolTransport`/
  `ToolForkTransport`/`NativeToolSeam` onto `delta_tape`. Each has the
  recorded result (or `result_recorded: false`).
* `requested_calls` -- tool calls the model asked for in `delta_tape.exchanges`
  (`effects.recorded_tool_uses`) with no matching frame. `ForkEngine` records no
  tool frames itself, so this is the usual case. A request is not evidence of
  execution, and the list may name calls the agent never ran.

`unreadable_responses` names the steps whose requests may be missing. None of
this claims to be every real-world side effect of the branch.

`to_settlement_json` renders an in-toto-Statement-shaped dict (`kind` +
subject-by-digest + predicate). **TraceFork itself never applies/settles
anything** -- this is export-only.

Frames are decoded here rather than through `effects.py`'s `Effect` shape, which
reduces arguments to one `resource` string and drops the result; an op needs
both.

`branch_settlement_diff(parent_tape, branch, *, divergence_step=None,
branch_digest="")` follows `diff.py`'s dual-input contract: `branch` is either a
live `fork.Branch` (its `.delta_tape`/`.divergence_step`/`.branch_digest` read
directly) or a plain, store-reloaded `Tape` (`divergence_step` then required;
`branch_digest` optional). It never touches a store or a run_id -- checking that
the branch belongs to `parent_tape` is the caller's job
(`diff.require_branch_of`).

Read-only, offline/$0: only reads `delta_tape` and calls `parent_tape.digest()`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from .effects import ToolUse, UnreadableResponse, recorded_tool_uses
from .tape import Tape
from .tools import decode_result

if TYPE_CHECKING:
    from .fork import Branch

__all__ = [
    "SETTLEMENT_DIFF_KIND",
    "RequestedCall",
    "SettlementDiff",
    "SettlementOp",
    "branch_settlement_diff",
    "to_settlement_json",
]

#: `to_settlement_json`'s `kind` marker. Bumped only on a breaking shape
#: change; a consumer should tolerate unknown keys within a major version,
#: same convention as `receipt.py`'s `SCHEMA_VERSION`.
SETTLEMENT_DIFF_KIND = "tracefork.settlement_diff/v1"


@dataclass(frozen=True)
class SettlementOp:
    """One tool-call side effect from a branch's post-divergence tail,
    decoded straight off a `tools/call` JSON-RPC request frame
    (`tool_name`/`arguments`) paired with its response frame's `result`
    (see `tools.py`'s `make_tool_call_frame`/`make_result_frame`/
    `decode_result`).

    `step_index` is this call's position within `delta_tape.tool_exchanges`
    -- encounter order within that list ALONE, mirroring `effects.py`'s
    `Effect.index` convention for its `SOURCE_TOOL_FRAME` kind. It is NOT an
    absolute LLM-exchange step index: `tool_exchanges` and `exchanges` are
    two independent lists on `Tape` (see `tape.py`).
    """

    tool_name: str
    arguments: dict[str, Any]
    result: Any
    step_index: int
    #: `False` when the response frame has no `result` (e.g. a JSON-RPC error).
    result_recorded: bool = True


@dataclass(frozen=True)
class RequestedCall:
    """A tool call the model asked for in the branch tail, with no recorded
    tool frame: not evidence that anything ran. `exchange_step` is the absolute
    exchange step, as `diff.branch_diff` numbers it."""

    tool_name: str
    arguments: dict[str, Any]
    tool_use_id: str
    exchange_step: int


@dataclass(frozen=True)
class SettlementDiff:
    """A winning fork's post-divergence tool-call ops, ready for an
    external apply/settlement layer to read and act on. `parent_tape_digest`
    + `branch_digest` are the Merkle-DAG identity of the fork this diff was
    computed from (see `fork.py`'s `compute_branch_digest`) -- the
    in-toto-Statement `subject` `to_settlement_json` renders. An empty
    `ops` tuple (no tool exchanges at all, or none that decoded as a
    `tools/call` frame) is a normal, valid diff, never an error.
    `requested_calls` holds calls that have no frame, and
    `unreadable_responses` (keyed by absolute exchange step) the responses
    whose calls may be missing from it.
    """

    parent_tape_digest: str
    branch_digest: str
    divergence_step: int
    ops: tuple[SettlementOp, ...] = field(default_factory=tuple)
    requested_calls: tuple[RequestedCall, ...] = ()
    unreadable_responses: tuple[UnreadableResponse, ...] = ()


def _decode_tool_frame(
    request_frame: bytes, response_frame: bytes, step_index: int
) -> SettlementOp | None:
    """Decode one `tool_exchanges` request+response frame pair into a
    `SettlementOp`, or `None` if `request_frame` isn't a well-formed
    `tools/call` request -- skipped, never a crash (mirrors `effects.py`'s
    own best-effort JSON-RPC frame decode)."""
    try:
        request = json.loads(request_frame)
    except (ValueError, UnicodeDecodeError):
        return None
    if not isinstance(request, dict) or request.get("method") != "tools/call":
        return None
    params = request.get("params")
    if not isinstance(params, dict):
        return None
    tool_name = params.get("name")
    if not isinstance(tool_name, str):
        return None
    arguments = params.get("arguments")
    if not isinstance(arguments, dict):
        arguments = {}
    try:
        response = json.loads(response_frame)
    except (ValueError, UnicodeDecodeError):
        response = None
    recorded = isinstance(response, dict) and "result" in response
    return SettlementOp(
        tool_name=tool_name,
        arguments=arguments,
        result=decode_result(response_frame) if recorded else None,
        step_index=step_index,
        result_recorded=recorded,
    )


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True)


_EXACT, _IN_ORDER, _ANY_ORDER = 0, 1, 2


def _match_rank(op: SettlementOp, use: ToolUse) -> int | None:
    """How well a frame records the call `use` requested, lower is better:
    equal arguments, or a `NativeToolSeam` frame (`{"args", "kwargs"}`) holding
    the requested values, positional ones in the request's key order or not.
    `None` is no match: a renamed tool (e.g. an `mcp__server__` prefix) is
    therefore listed in both places."""
    if op.tool_name != use.tool_name:
        return None
    if _canonical(op.arguments) == _canonical(use.arguments):
        return _EXACT
    args, kwargs = op.arguments.get("args"), op.arguments.get("kwargs")
    if set(op.arguments) != {"args", "kwargs"}:
        return None
    if not isinstance(args, list) or not isinstance(kwargs, dict):
        return None
    rest = dict(use.arguments)
    for key, value in kwargs.items():
        if key not in rest or _canonical(rest.pop(key)) != _canonical(value):
            return None
    wanted, given = list(map(_canonical, rest.values())), list(map(_canonical, args))
    if wanted == given:
        return _IN_ORDER
    return _ANY_ORDER if sorted(wanted) == sorted(given) else None


def _without_recorded(ops: tuple[SettlementOp, ...], uses: tuple[ToolUse, ...]) -> list[ToolUse]:
    """`uses` minus the ones a frame records; one frame accounts for at most one
    request, best matches first. A frame that fits several different requests
    equally loosely accounts for none, so nothing is dropped on a guess."""
    pending, unmatched = list(uses), list(ops)
    for rank in (_EXACT, _IN_ORDER, _ANY_ORDER):
        still_unmatched = []
        for op in unmatched:
            fits = [i for i, use in enumerate(pending) if _match_rank(op, use) == rank]
            distinct = {_canonical(pending[i].arguments) for i in fits}
            if not fits or (rank == _ANY_ORDER and len(distinct) > 1):
                still_unmatched.append(op)
            else:
                del pending[fits[0]]
        unmatched = still_unmatched
    return pending


def branch_settlement_diff(
    parent_tape: Tape,
    branch: Branch | Tape,
    *,
    divergence_step: int | None = None,
    branch_digest: str = "",
) -> SettlementDiff:
    """Decode a branch's `delta_tape.tool_exchanges` into a `SettlementDiff`.

    `branch` is either:

    * a live `fork.Branch` (exactly what `ForkEngine.fork()`/
      `fork_coalition()` return) -- its `.delta_tape`/`.divergence_step`/
      `.branch_digest` are read directly, or
    * a plain `Tape` (a store-reloaded branch's `delta_tape`, e.g. from
      `TapeStore.load_branch()["delta_tape"]`) -- in which case
      `divergence_step` must be passed explicitly, since a bare `Tape` alone
      carries no record of where it diverged from its parent; `branch_digest`
      may optionally be supplied too (a bare `Tape` also carries no
      Merkle-DAG identity of its own) and is used verbatim.

    Either way this never touches a store or a run_id -- just `Tape`
    objects, ints, and strings, exactly like `diff.py`'s `branch_diff`.

    `parent_tape` is read only via `.digest()` (never mutated); computing a
    `SettlementDiff` never feeds anything into ANY tape's `digest()` --
    verified by a regression test in `tests/test_settlement.py`.

    An empty (or entirely non-`tools/call`) `tool_exchanges` list produces
    `ops=()`, never a crash.
    """
    if isinstance(branch, Tape):
        if divergence_step is None:
            raise ValueError("divergence_step is required when branch is a plain Tape")
        delta_tape = branch
        d_step = divergence_step
        resolved_branch_digest = branch_digest
    else:
        delta_tape = branch.delta_tape
        d_step = branch.divergence_step
        resolved_branch_digest = branch.branch_digest

    ops = tuple(
        op
        for i, (request_frame, response_frame) in enumerate(delta_tape.tool_exchanges)
        if (op := _decode_tool_frame(request_frame, response_frame, i)) is not None
    )

    uses, unreadable = recorded_tool_uses(delta_tape)
    return SettlementDiff(
        parent_tape_digest=parent_tape.digest(),
        branch_digest=resolved_branch_digest,
        divergence_step=d_step,
        ops=ops,
        requested_calls=tuple(
            RequestedCall(u.tool_name, u.arguments, u.tool_use_id, d_step + u.exchange_index)
            for u in _without_recorded(ops, uses)
        ),
        unreadable_responses=tuple(
            UnreadableResponse(d_step + u.exchange_index, u.reason) for u in unreadable
        ),
    )


def to_settlement_json(diff: SettlementDiff) -> dict[str, Any]:
    """Render `diff` as a JSON-safe, in-toto-Statement-shaped dict: `kind`
    (`SETTLEMENT_DIFF_KIND`), a digest-keyed `subject` (`parent_tape_digest`
    + `branch_digest`), and a `predicate` carrying the fork's
    `divergence_step`, its ordered `ops`, the `requested_calls` that have no
    recorded result, and any `unreadable_responses`. Every field round-trips
    losslessly through `json.dumps`/`json.loads` -- `arguments`/`result`
    are already JSON-safe (they came from `json.loads`-ing a recorded
    frame), so no further conversion is needed.
    """
    return {
        "kind": SETTLEMENT_DIFF_KIND,
        "subject": {
            "parent_tape_digest": diff.parent_tape_digest,
            "branch_digest": diff.branch_digest,
        },
        "predicate": {
            "divergence_step": diff.divergence_step,
            "ops": [
                {
                    "tool_name": op.tool_name,
                    "arguments": op.arguments,
                    "result": op.result,
                    "step_index": op.step_index,
                    "result_recorded": op.result_recorded,
                }
                for op in diff.ops
            ],
            "requested_calls": [
                {
                    "tool_name": call.tool_name,
                    "arguments": call.arguments,
                    "tool_use_id": call.tool_use_id,
                    "exchange_step": call.exchange_step,
                    "result_recorded": False,
                }
                for call in diff.requested_calls
            ],
            "unreadable_responses": [
                {"exchange_step": u.exchange_index, "reason": u.reason}
                for u in diff.unreadable_responses
            ],
        },
    }
