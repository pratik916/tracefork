"""Fork engine: create a counterfactual branch at any step.

`ForkEngine.fork()` re-runs the *same* agent that produced the parent tape,
but intercepts its requests in three phases:

  1. prefix   (requests 0..k-1) — replayed from the parent tape, $0, and the
     request is fingerprint-asserted to match via a `RequestMatcher`
     (`matcher.py`; default `IdentityMatcher`, raw sha256 — the pre-seam
     contract) so a canonicalizing/redacting parent tape divergence-asserts
     correctly instead of comparing raw bytes it never stored (the agent is
     deterministic up to the fork point, so this must hold or the agent code
     changed);
  2. mutation (request k = divergence_step) — the request still matches the
     parent (the agent hasn't seen the mutated response yet), but instead of
     the recorded response we serve `spec.mutated_response`;
  3. tail     (requests k+1..) — the agent is now in counterfactual territory;
     its requests no longer match the parent, so they are recorded fresh.

The returned `Branch.delta_tape` holds only the exchanges from the divergence
step onward (the mutation exchange + any tail). The expensive prefix lives in
the parent tape and is never re-paid for — that is the "fork for $0 up to the
divergence point" property.

`CoalitionSpec` / `ForkEngine.fork_coalition()` generalize the same three-phase
idea from a single divergence step to a SET of steps forced jointly — the
intervention primitive coalition/Shapley blame needs to compute a coalition's
flip-rate `v(S)`. Only the *first* (lowest-index) intervention point is still
request-matched against the parent tape (that is the true point of first
divergence); every later intervention in the coalition is forced unconditionally,
since by then the agent's requests already diverge from the parent because an
earlier step was perturbed. `BranchSpec`/`ForkTransport`/`ForkEngine.fork()` are
unchanged — `fork_coalition` is purely additive.

Every `Branch` also carries a content-addressed `branch_digest`
(`compute_branch_digest`) folding the parent tape's and delta tape's own
digests plus the intervened steps into one sha256 — Merkle-DAG identity, so
`store.py` can key branches by content, resolve fork-of-fork chains, and
answer inverse-citation queries as plain reachability walks. Branch/store-
level metadata only: `Tape.digest()` itself is completely untouched.

`Branch.parent_tape_digest` (the parent tape's own `digest()` at fork time)
and `Branch.divergence_exchange_digest` (`compute_divergence_exchange_digest`
— sha256 of the exact request+response bytes at the fork's first divergence
point) are the citable, write-time half of a Certificate-Transparency-style
inclusion proof: `store.py`'s `load_branch` re-verifies `parent_tape_digest`
against the parent tape's CURRENT digest on every read, hard-erroring
(`ForkPointDriftError`) if the two no longer match — the retrospective
complement to the CAS write-time guard, catching drift a write-time-only
check would leave undetected. Branch/store-level metadata only, same as
`branch_digest`.

`ForkEngine.rebase(old_branch, new_parent_tape, agent_fn, ...)` is the
version-control-rebase analogue of `fork()`/`fork_coalition()`: re-run
`agent_fn` from the start, but source the UNCHANGED prefix (before
`old_branch.divergence_step`) from `new_parent_tape` instead of
`old_branch.parent_tape` — raising `DivergenceError` if that prefix itself
moved, same contract as the classic prefix assert — then re-force every one
of `old_branch.intervened_steps` to its ORIGINAL stored response (looked up
from `old_branch.delta_tape`, whose exchange at offset `step -
old_branch.divergence_step` is exactly the exchange recorded for absolute
step `step` — true for both `fork()` and `fork_coalition()`, since every
absolute step from `divergence_step` onward triggers exactly one
`delta_tape.append_exchange` call). Anything else beyond the fork point
first tries reusing `old_branch.delta_tape`'s own tail exchange by
fingerprint match ($0, `Branch.tail_reused`) before falling through to live
re-recording (`Branch.tail_recorded`) — rr/FoundationDB's "pin nondeterminism
at exact points" principle applied to a moved base: reuse the unchanged
prefix and prior interventions verbatim, only pay for genuinely new/changed
continuation. `ForkTransport`/`CoalitionForkTransport`/`fork()`/
`fork_coalition()` are completely unchanged; `rebase` is a new, parallel
static method.

All three hand the re-executed agent its nondeterminism the way
`ReplayVerifier` does (`_with_draws`): the parent's recorded draws up to the
divergence point, fresh ones after it, kept on `delta_tape.draws`. A rebase
first reuses the old branch's fresh draws, so ids in a prompt do not defeat
tail reuse. `branch_digest` folds in `delta_tape.digest()`, which covers
draws: two forks differing only in fresh draws are different branches, and a
branch without delta draws keeps the digest it always had.
"""

from __future__ import annotations

import os
from collections import deque
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field
from typing import Any

import anthropic
import httpx2

from .boundary_guard import (
    BoundaryGuard,
    ConfinementSpec,
    ConfinementViolationError,
    _normalize_host,
)
from .constants import (
    CONFINEMENT_TIER_DECLARED,
    CONFINEMENT_TIER_GUARDED,
    CONFINEMENT_TIER_NONE,
)
from .errors import TraceforkError
from .matcher import IDENTITY_MATCHER, RequestMatcher
from .nondet import (
    SDK_IDS_PROVENANCE_KEY,
    BranchNondet,
    DivergenceError,
    run_with_nondet,
    takes_nondet,
)
from .observability import instrument
from .redact import capture_redactor, mark_derived, stored_response
from .sandbox import SandboxDraws, SandboxOptions, run_sandboxed
from .sandbox_policy import RequestPolicy
from .tape import Tape, sha256_hex

__all__ = [
    "BranchSpec",
    "Branch",
    "compute_divergence_exchange_digest",
    "compute_branch_digest",
    "compute_confinement_tier",
    "ForkTransport",
    "StepIntervention",
    "CoalitionSpec",
    "CoalitionForkTransport",
    "RebaseTransport",
    "ForkEngine",
    "MissingCredentialError",
    "find_api_error",
    "describe_api_error",
]

# Sent when there is no credential to send. `_LiveTail` refuses to let it leave.
_PLACEHOLDER_KEY = "sk-ant-fork"

_MISSING_CREDENTIAL = (
    "this fork needs a live API call but no credential is set; export ANTHROPIC_API_KEY "
    "or ANTHROPIC_AUTH_TOKEN (forking the last step needs none)"
)


class MissingCredentialError(RuntimeError, TraceforkError):
    """A fork reached its live tail with no API credential to send."""


class _LiveTail(httpx2.BaseTransport):
    """The real network transport for a counterfactual tail.

    It checks the outgoing header rather than the environment, so a gateway
    set up through `ANTHROPIC_CUSTOM_HEADERS` (or an agent with its own
    client) still works, and a fork that never reaches the tail needs no
    credential at all.
    """

    def __init__(self) -> None:
        self._inner = httpx2.HTTPTransport()
        self.refused = False
        self._hosts: tuple[str, ...] | None = None

    def restrict(self, allowed_hosts: tuple[str, ...]) -> None:
        """For a sandboxed agent, which is spending the user's credential from
        outside this process: a declared host only."""
        self._hosts = allowed_hosts

    def _check_restriction(self, request: httpx2.Request) -> None:
        if self._hosts is None:
            return
        host = request.url.host
        if _normalize_host(host) in {_normalize_host(h) for h in self._hosts}:
            return
        raise ConfinementViolationError(
            f"live call from the sandbox denied: host {host!r} is not in allowed_hosts",
            violation_kind="connect",
            attempted=host,
            declared_allowed_hosts=self._hosts,
        )

    def handle_request(self, request: httpx2.Request) -> httpx2.Response:
        self._check_restriction(request)
        sent = {
            name: _PLACEHOLDER_KEY in request.headers[name]
            for name in ("authorization", "x-api-key")
            if name in request.headers
        }
        if sent and all(sent.values()):
            self.refused = True
            raise MissingCredentialError(_MISSING_CREDENTIAL)
        # A custom header carries the real credential: never send the placeholder.
        for name, is_placeholder in sent.items():
            if is_placeholder:
                del request.headers[name]
        return self._inner.handle_request(request)

    def close(self) -> None:
        self._inner.close()


class _CheckedTail(httpx2.BaseTransport):
    """A sandboxed agent's tail: nothing reaches `inner` before the policy."""

    def __init__(self, policy: RequestPolicy, inner: httpx2.BaseTransport) -> None:
        self._policy = policy
        self._inner = inner

    def handle_request(self, request: httpx2.Request) -> httpx2.Response:
        return self._inner.handle_request(self._policy.check(request))


def find_api_error(exc: BaseException | None) -> anthropic.APIError | None:
    """The API error in an exception's cause/context chain, for a caller that
    must not print the chain: an upstream may echo the credential back."""
    seen: set[int] = set()
    while exc is not None and id(exc) not in seen:
        if isinstance(exc, anthropic.APIError):
            return exc
        seen.add(id(exc))
        exc = exc.__cause__ or exc.__context__
    return None


def describe_api_error(error: anthropic.APIError) -> str:
    """Type and status only, never the body."""
    status = getattr(error, "status_code", None)
    return type(error).__name__ + (f" (HTTP {status})" if status is not None else "")


def _fork_client(
    transport: httpx2.BaseTransport, api_key: str | None, *, live: bool
) -> anthropic.Anthropic:
    """The client the re-executed agent gets.

    With no explicit key and a live tail, the SDK resolves the credential and
    base URL from the environment. An environment credential is never handed to
    a caller-supplied tail transport.
    """
    http_client = httpx2.Client(transport=transport)
    if (
        not api_key
        and live
        and (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))
    ):
        return anthropic.Anthropic(http_client=http_client, max_retries=0)
    return anthropic.Anthropic(
        api_key=api_key or _PLACEHOLDER_KEY, http_client=http_client, max_retries=0
    )


def _require_callable(
    agent_fn: Callable[[anthropic.Anthropic], Any] | str, sandbox: SandboxOptions | None
) -> None:
    if isinstance(agent_fn, str) and sandbox is None:
        raise TypeError("a 'module:fn' agent string is only accepted together with sandbox=")


def _run_sandboxed(
    agent_fn: Callable[..., Any] | str,
    client: anthropic.Anthropic,
    transport: ForkTransport | CoalitionForkTransport,
    parent: Tape,
    step: int,
    confinement: ConfinementSpec | None,
    sandbox: SandboxOptions,
) -> str:
    """Run the agent in an OS-confined child whose requests come back through
    `transport`, and return the confinement tier that engaged."""
    spec = confinement or ConfinementSpec()
    if isinstance(transport.inner, _LiveTail):
        transport.inner.restrict(spec.allowed_hosts)
    policy = RequestPolicy(
        (request for request, _ in parent.exchanges),
        client.base_url,
        allow_server_side=sandbox.allow_server_side,
        allowed_betas=sandbox.allowed_betas,
    )
    transport.inner = _CheckedTail(policy, transport.inner)
    capture = capture_redactor(transport.matcher)
    draws = SandboxDraws(
        parent.draws,
        parent.provenance,
        step,
        redact_fn=capture.apply_request if capture is not None else None,
    )
    tier = run_sandboxed(
        agent_fn,
        client=client,
        transport=transport,
        confinement=spec,
        options=sandbox,
        draws=draws,
    )
    if draws.applied:
        marked = parent.provenance.get(SDK_IDS_PROVENANCE_KEY) == "true"
        _record_draws(transport.delta, parent, step, draws.served, draws.fresh, marked)
    return tier


def _record_draws(
    delta: Tape,
    parent: Tape,
    step: int,
    served: int,
    fresh: list[tuple[str, str]],
    marked: bool,
) -> None:
    delta.draws = [*(parent.draws[:served] if step == 0 else ()), *fresh]
    delta.provenance[_PREFIX_DRAWS_KEY] = str(0 if step == 0 else served)
    if marked:
        delta.provenance[SDK_IDS_PROVENANCE_KEY] = "true"


def _run_agent(
    agent_fn: Callable[[anthropic.Anthropic], Any],
    client: anthropic.Anthropic,
    inner: httpx2.BaseTransport,
    boundary_guard: bool,
    confinement: ConfinementSpec | None,
) -> None:
    """Run the agent under the requested guard. A refused live call raises
    `MissingCredentialError` even if the agent swallowed it, so a truncated
    run is never mistaken for a fork."""
    guard: AbstractContextManager[Any] = nullcontext()
    if confinement is not None:
        guard = BoundaryGuard(confinement=confinement)
    elif boundary_guard:
        guard = BoundaryGuard()
    try:
        with guard:
            agent_fn(client)
    except Exception:
        if isinstance(inner, _LiveTail) and inner.refused:
            raise MissingCredentialError(_MISSING_CREDENTIAL) from None
        raise
    if isinstance(inner, _LiveTail) and inner.refused:
        raise MissingCredentialError(_MISSING_CREDENTIAL)


#: `delta_tape.provenance` key: how many of the parent's draws the prefix used.
_PREFIX_DRAWS_KEY = "fork_prefix_draws"


def _with_draws(
    agent_fn: Callable[..., Any],
    transport: ForkTransport | CoalitionForkTransport | RebaseTransport,
    parent: Tape,
    step: int,
    reuse: list[tuple[str, str]] | None = None,
) -> Callable[[anthropic.Anthropic], Any]:
    """`agent_fn` bound to this fork's draws (see `nondet.BranchNondet`), which
    end up on `transport.delta`. `parent.draws[:fork_prefix_draws]` plus
    `delta.draws` are the whole run's draws; a step-0 delta holds the whole run,
    so it carries its prefix draws itself and counts `0`. An unmarked tape with
    an agent that takes no required `nondet` gets `agent_fn` back unchanged."""
    capture = capture_redactor(transport.matcher)
    delta = transport.delta
    nondet = BranchNondet(
        parent.draws,
        parent.provenance,
        diverged=lambda: transport._i > step,
        redact_fn=capture.apply_request if capture is not None else None,
        reuse=reuse,
        reuse_has_prefix=step == 0,
    )
    marked = nondet.sdk_ids_excluded
    if not (marked or takes_nondet(agent_fn, marked=marked)):
        return agent_fn

    def run(client: anthropic.Anthropic) -> None:
        run_with_nondet(agent_fn, client, nondet=nondet, patch_uuid=marked, scoped=True)
        _record_draws(delta, parent, step, nondet.prefix_draws, nondet.draws, marked)

    return run


@dataclass
class BranchSpec:
    divergence_step: int
    mutated_response: bytes
    mutation_desc: str = ""


@dataclass
class Branch:
    parent_tape: Tape
    divergence_step: int
    delta_tape: Tape
    mutation_desc: str = ""
    prefix_replayed: int = 0  # parent exchanges replayed for $0 (the savings)
    tail_recorded: int = 0  # counterfactual exchanges recorded fresh
    # rebase()-only: tail exchanges reused verbatim from the OLD branch's own
    # delta_tape by fingerprint match ($0) instead of live re-recording.
    # Always 0 for fork()/fork_coalition() (they have no "old" delta_tape to
    # reuse from).
    tail_reused: int = 0
    # Steps that were force-set to a specified response (coalition forks set
    # more than one; a classic single-step `fork()` sets exactly `(divergence_step,)`).
    intervened_steps: tuple[int, ...] = field(default_factory=tuple)
    # Content-addressed identity of this fork (Branch/store-level metadata
    # only — `Tape.digest()` itself is completely untouched by this field).
    # See `compute_branch_digest()`.
    branch_digest: str = ""
    # The parent tape's own `digest()` at fork time — the citable fork-point
    # `store.py`'s `load_branch` re-verifies on every read. Branch/store-level
    # metadata only, same as `branch_digest`.
    parent_tape_digest: str = ""
    # sha256 of the exact (request, response) bytes pair at the fork's first
    # divergence point. See `compute_divergence_exchange_digest()`.
    divergence_exchange_digest: str = ""
    # How confined the re-executed agent was during this fork's tail-record
    # phase (an axis orthogonal to `Tape.boundary`'s tiers — see
    # `constants.py`). Branch/store-level metadata only, same discipline as
    # `branch_digest`: never fed into `Tape.digest()`. See
    # `compute_confinement_tier()`.
    confinement_tier: str = CONFINEMENT_TIER_NONE


def compute_divergence_exchange_digest(request_bytes: bytes, response_bytes: bytes) -> str:
    """sha256 of the exact ``(request, response)`` byte pair at a fork's first
    divergence point — the exchange that actually diverged from the parent
    (the same request the parent recorded, paired with the response that was
    forced/mutated instead of the parent's own). Purely additive metadata,
    same as `compute_branch_digest`: `Tape.digest()` never reads it.
    """
    return sha256_hex(request_bytes + response_bytes)


def compute_branch_digest(
    parent_tape: Tape, delta_tape: Tape, intervened_steps: tuple[int, ...]
) -> str:
    """A content-addressed fingerprint of one fork: ``sha256(parent_tape.digest()
    + delta_tape.digest() + repr(intervened_steps))``.

    Git/IPLD Merkle-DAG identity — folding a node's children's hashes into its
    own hash gives identity==integrity==addressability in one field, so two
    forks with byte-identical (parent, delta content, intervened steps) are
    the SAME branch_digest (fork-of-fork and inverse-citation queries become
    plain reachability walks), while any difference in any of the three
    inputs — including which response was mutated — changes it. Purely
    additive: `Tape.digest()` never reads this value or vice versa.
    """
    payload = (parent_tape.digest() + delta_tape.digest() + repr(intervened_steps)).encode()
    return sha256_hex(payload)


def compute_confinement_tier(
    boundary_guard: bool,
    confinement: ConfinementSpec | None,
    sandbox_tier: str | None = None,
) -> str:
    """The confinement tier for a fork whose re-executed agent ran under the
    given `boundary_guard`/`confinement` kwargs (see `fork()`/
    `fork_coalition()`; `rebase()` takes no `confinement` and so always
    passes `None` here).

    `confinement` (a declared writable-roots/allowed-hosts allowlist) is the
    strongest tier this bead recognizes and wins regardless of
    `boundary_guard`'s value, since passing it FORCES the guard active
    (see `fork()`'s docstring); a bare `boundary_guard=True` with no
    `confinement` is the middle tier; neither is the unconfined default.
    `sandbox_tier` is what `sandbox.run_sandboxed` returned once its OS
    confinement had engaged, and wins over both.

    Purely additive metadata, same discipline as `compute_branch_digest`:
    never fed into `Tape.digest()`.
    """
    if sandbox_tier is not None:
        return sandbox_tier
    if confinement is not None:
        return CONFINEMENT_TIER_DECLARED
    if boundary_guard:
        return CONFINEMENT_TIER_GUARDED
    return CONFINEMENT_TIER_NONE


class ForkTransport(httpx2.BaseTransport):
    """Three-phase transport: prefix-replay → mutation-inject → tail-record.

    `inner` is only consulted for the tail (requests after the divergence
    step); the prefix and the mutation are served from in-memory bytes, so a
    fork costs nothing up to and including the divergence point.
    """

    def __init__(
        self,
        parent_tape: Tape,
        divergence_step: int,
        mutated_response: bytes,
        delta_tape: Tape,
        inner: httpx2.BaseTransport,
        matcher: RequestMatcher | None = None,
    ) -> None:
        self.parent = parent_tape
        self.k = divergence_step
        self.mutated = mutated_response
        self.delta = delta_tape
        self.inner = inner
        # Default is identity: raw sha256(request.content) — the pre-seam
        # contract, same fallback `transport.py`'s transports use.
        self.matcher: RequestMatcher = matcher or IDENTITY_MATCHER
        mark_derived(delta_tape, parent_tape, self.matcher)
        self._i = 0
        self.prefix_replayed = 0
        self.tail_recorded = 0

    def handle_request(self, request: httpx2.Request) -> httpx2.Response:
        i = self._i
        self._i += 1

        if i < self.k:
            # prefix — replay from parent, assert the agent rebuilt it exactly
            rec_req, rec_resp = self.parent.exchange(i)
            rec_fp = self.matcher.stored_fingerprint(rec_req)
            live_fp = self.matcher.live_fingerprint(request)
            if rec_fp != live_fp:
                raise DivergenceError(
                    f"fork prefix request #{i} diverged from parent tape "
                    f"(recorded {rec_fp[:12]}, replay {live_fp[:12]}); "
                    f"the agent is not deterministic up to divergence_step {self.k}"
                )
            self.prefix_replayed += 1
            return _json_response(rec_resp, request)

        if i == self.k:
            # divergence point — same request, mutated response
            rec_req, _ = self.parent.exchange(i)
            rec_fp = self.matcher.stored_fingerprint(rec_req)
            live_fp = self.matcher.live_fingerprint(request)
            if rec_fp != live_fp:
                raise DivergenceError(
                    f"fork request at divergence_step {i} diverged from parent tape "
                    f"(recorded {rec_fp[:12]}, replay {live_fp[:12]})"
                )
            stored_req = self.matcher.stored_request(request)
            self.delta.append_exchange(stored_req, self.mutated)
            return _json_response(self.mutated, request)

        # tail — counterfactual territory, record fresh
        inner_resp = self.inner.handle_request(request)
        resp_body = inner_resp.read()
        stored_req = self.matcher.stored_request(request)
        content_type = inner_resp.headers.get("content-type", "application/json")
        self.delta.append_exchange(
            stored_req,
            stored_response(self.delta, resp_body, self.matcher, content_type=content_type),
        )
        self.tail_recorded += 1
        return httpx2.Response(
            inner_resp.status_code,
            headers={"content-type": inner_resp.headers.get("content-type", "application/json")},
            content=resp_body,
            request=request,
        )


def _json_response(body: bytes, request: httpx2.Request) -> httpx2.Response:
    return httpx2.Response(
        200,
        headers={"content-type": "application/json"},
        content=body,
        request=request,
    )


# ── coalition forks (joint, multi-step interventions) ───────────────────────


@dataclass(frozen=True)
class StepIntervention:
    """One (step, forced response) pair inside a `CoalitionSpec`."""

    step: int
    mutated_response: bytes


@dataclass
class CoalitionSpec:
    """A SET of `StepIntervention`s applied jointly — the "do(S)" primitive
    coalition/Shapley blame forks to measure `v(S)`, the coalition's flip-rate.

    Generalizes `BranchSpec` (a single divergence step) to an arbitrary,
    non-empty set of distinct step indices, each force-set to its own response.
    """

    interventions: tuple[StepIntervention, ...]
    mutation_desc: str = ""

    def __post_init__(self) -> None:
        if not self.interventions:
            raise ValueError("CoalitionSpec requires at least one intervention")
        steps = [iv.step for iv in self.interventions]
        if len(steps) != len(set(steps)):
            raise ValueError(f"duplicate step indices in CoalitionSpec: {steps}")
        self.interventions = tuple(sorted(self.interventions, key=lambda iv: iv.step))

    @property
    def steps(self) -> tuple[int, ...]:
        return tuple(iv.step for iv in self.interventions)

    @property
    def first_step(self) -> int:
        return self.interventions[0].step

    @classmethod
    def single(cls, step: int, mutated_response: bytes, mutation_desc: str = "") -> CoalitionSpec:
        """A one-element coalition — equivalent to a classic `BranchSpec` fork."""
        return cls(
            interventions=(StepIntervention(step, mutated_response),),
            mutation_desc=mutation_desc,
        )


class CoalitionForkTransport(httpx2.BaseTransport):
    """N-phase transport generalizing `ForkTransport` to a coalition of steps.

    Requests before the coalition's first (lowest-index) intervention are
    prefix-replayed from the parent tape exactly like `ForkTransport`, with the
    same sha256 divergence assertion. The first intervention point is *also*
    request-matched against the parent (it is the true first point of
    divergence). Every later request is either forced to that coalition
    member's fixed response (if its index is in the coalition — no assertion,
    since the agent's request there necessarily no longer matches the parent
    once an earlier step has been perturbed) or recorded fresh from `inner`
    (the counterfactual tail beyond the coalition).
    """

    def __init__(
        self,
        parent_tape: Tape,
        spec: CoalitionSpec,
        delta_tape: Tape,
        inner: httpx2.BaseTransport,
        matcher: RequestMatcher | None = None,
    ) -> None:
        self.parent = parent_tape
        self.spec = spec
        self._interventions = {iv.step: iv.mutated_response for iv in spec.interventions}
        self.first_step = spec.first_step
        self.delta = delta_tape
        self.inner = inner
        # Default is identity: raw sha256(request.content) — the pre-seam
        # contract, same fallback `transport.py`'s transports use.
        self.matcher: RequestMatcher = matcher or IDENTITY_MATCHER
        mark_derived(delta_tape, parent_tape, self.matcher)
        self._i = 0
        self.prefix_replayed = 0
        self.tail_recorded = 0
        self.interventions_applied = 0

    def handle_request(self, request: httpx2.Request) -> httpx2.Response:
        i = self._i
        self._i += 1

        if i < self.first_step:
            # prefix — replay from parent, assert the agent rebuilt it exactly
            rec_req, rec_resp = self.parent.exchange(i)
            rec_fp = self.matcher.stored_fingerprint(rec_req)
            live_fp = self.matcher.live_fingerprint(request)
            if rec_fp != live_fp:
                raise DivergenceError(
                    f"coalition fork prefix request #{i} diverged from parent tape "
                    f"(recorded {rec_fp[:12]}, replay {live_fp[:12]}); "
                    f"the agent is not deterministic up to the coalition's first "
                    f"intervention {self.first_step}"
                )
            self.prefix_replayed += 1
            return _json_response(rec_resp, request)

        if i == self.first_step:
            # first intervention — same request as the parent, forced response
            rec_req, _ = self.parent.exchange(i)
            rec_fp = self.matcher.stored_fingerprint(rec_req)
            live_fp = self.matcher.live_fingerprint(request)
            if rec_fp != live_fp:
                raise DivergenceError(
                    f"coalition fork request at first intervention {i} diverged from "
                    f"parent tape (recorded {rec_fp[:12]}, replay {live_fp[:12]})"
                )
            mutated = self._interventions[i]
            stored_req = self.matcher.stored_request(request)
            self.delta.append_exchange(stored_req, mutated)
            self.interventions_applied += 1
            return _json_response(mutated, request)

        if i in self._interventions:
            # a later coalition member — force it, no assertion (already diverged)
            mutated = self._interventions[i]
            stored_req = self.matcher.stored_request(request)
            self.delta.append_exchange(stored_req, mutated)
            self.interventions_applied += 1
            return _json_response(mutated, request)

        # tail — counterfactual territory beyond the coalition, record fresh
        inner_resp = self.inner.handle_request(request)
        resp_body = inner_resp.read()
        stored_req = self.matcher.stored_request(request)
        content_type = inner_resp.headers.get("content-type", "application/json")
        self.delta.append_exchange(
            stored_req,
            stored_response(self.delta, resp_body, self.matcher, content_type=content_type),
        )
        self.tail_recorded += 1
        return httpx2.Response(
            inner_resp.status_code,
            headers={"content-type": inner_resp.headers.get("content-type", "application/json")},
            content=resp_body,
            request=request,
        )


class RebaseTransport(httpx2.BaseTransport):
    """Rebases `old_branch` onto `new_parent_tape`: replay-the-unchanged-
    prefix-from-the-new-parent, re-force-the-old-interventions,
    reuse-or-re-record-the-tail.

    Requests before `old_branch.divergence_step` are prefix-replayed from
    `new_parent_tape` (not `old_branch.parent_tape`), with the same sha256
    divergence assertion `ForkTransport`/`CoalitionForkTransport` already use
    — a genuinely moved prefix is a hard `DivergenceError`, never silently
    tolerated. Every step in `old_branch.intervened_steps` is force-set to
    ITS ORIGINAL stored response (no assertion — by definition the base may
    have moved there, that's the entire point of rebasing) via `_old_by_step`,
    built once from `old_branch.delta_tape` (whose exchange at offset `step -
    old_branch.divergence_step` is exactly the exchange recorded for absolute
    step `step`, since every absolute step from `divergence_step` onward
    triggers exactly one `delta_tape.append_exchange` call in both `fork()`
    and `fork_coalition()`). Everything else beyond the fork point is tail
    territory: first try `_tail_fp_queue` (a fingerprint→response FIFO queue
    built from the OLD branch's own non-intervened tail exchanges) for a
    byte-identical request reuse ($0); on a miss, fall through to `inner` for
    a live re-record, exactly like `CoalitionForkTransport`'s own tail.
    """

    def __init__(
        self,
        old_branch: Branch,
        new_parent_tape: Tape,
        delta_tape: Tape,
        inner: httpx2.BaseTransport,
        matcher: RequestMatcher | None = None,
    ) -> None:
        self.old_branch = old_branch
        self.new_parent = new_parent_tape
        self.delta = delta_tape
        self.inner = inner
        # Default is identity: raw sha256(request.content) — the pre-seam
        # contract, same fallback `transport.py`'s transports use.
        self.matcher: RequestMatcher = matcher or IDENTITY_MATCHER
        mark_derived(delta_tape, new_parent_tape, self.matcher)
        # Reused responses come from the old delta, redacted or not.
        mark_derived(delta_tape, old_branch.delta_tape)
        self.first_step = old_branch.divergence_step
        self._intervened = set(old_branch.intervened_steps)

        # Absolute step -> (request, response) the OLD branch recorded there.
        # See class docstring for why this offset arithmetic is exact.
        self._old_by_step: dict[int, tuple[bytes, bytes]] = {
            old_branch.divergence_step + j: exch
            for j, exch in enumerate(old_branch.delta_tape.exchanges)
        }
        # Fingerprint (via this same matcher, applied to the OLD branch's
        # own STORED request bytes) -> FIFO queue of responses, built ONLY
        # from the tail portion (steps that were NOT force-intervened) of
        # the old branch's delta_tape -- the reuse candidates for a
        # genuinely-new request during rebase. Using `stored_fingerprint`
        # here (not raw sha256) keeps this queue's keys comparable to the
        # `live_fingerprint` looked up in `handle_request` below when a
        # non-identity matcher is in play.
        self._tail_fp_queue: dict[str, deque[bytes]] = {}
        for step, (req, resp) in self._old_by_step.items():
            if step not in self._intervened:
                fp = self.matcher.stored_fingerprint(req)
                self._tail_fp_queue.setdefault(fp, deque()).append(resp)

        self._i = 0
        self.prefix_replayed = 0
        self.interventions_applied = 0
        self.tail_reused = 0
        self.tail_recorded = 0

    def handle_request(self, request: httpx2.Request) -> httpx2.Response:
        i = self._i
        self._i += 1

        if i < self.first_step:
            # unchanged prefix — replay from the NEW parent, assert it still matches
            rec_req, rec_resp = self.new_parent.exchange(i)
            rec_fp = self.matcher.stored_fingerprint(rec_req)
            live_fp = self.matcher.live_fingerprint(request)
            if rec_fp != live_fp:
                raise DivergenceError(
                    f"rebase prefix request #{i} diverged from the new parent tape "
                    f"(recorded {rec_fp[:12]}, replay {live_fp[:12]}); "
                    f"the new parent's prefix moved before the fork point {self.first_step}"
                )
            self.prefix_replayed += 1
            return _json_response(rec_resp, request)

        stored_req = self.matcher.stored_request(request)

        if i in self._intervened:
            # re-force this step to its ORIGINAL response — no assertion, the
            # base may have legitimately moved here
            _old_req, old_resp = self._old_by_step[i]
            self.delta.append_exchange(stored_req, old_resp)
            self.interventions_applied += 1
            return _json_response(old_resp, request)

        # tail — try reusing the old branch's own tail exchange by fingerprint
        # match before paying for a live re-record
        queue = self._tail_fp_queue.get(self.matcher.live_fingerprint(request))
        if queue:
            reused_resp = queue.popleft()
            self.delta.append_exchange(stored_req, reused_resp)
            self.tail_reused += 1
            return _json_response(reused_resp, request)

        inner_resp = self.inner.handle_request(request)
        resp_body = inner_resp.read()
        content_type = inner_resp.headers.get("content-type", "application/json")
        self.delta.append_exchange(
            stored_req,
            stored_response(self.delta, resp_body, self.matcher, content_type=content_type),
        )
        self.tail_recorded += 1
        return httpx2.Response(
            inner_resp.status_code,
            headers={"content-type": inner_resp.headers.get("content-type", "application/json")},
            content=resp_body,
            request=request,
        )


class ForkEngine:
    """Creates counterfactual branches from a recorded tape."""

    @staticmethod
    @instrument("tracefork.fork")
    def fork(
        parent_tape: Tape,
        spec: BranchSpec,
        agent_fn: Callable[..., Any] | str,  # the SAME agent
        *,
        post_fork_transport: httpx2.BaseTransport | None = None,
        api_key: str | None = None,
        boundary_guard: bool = False,
        confinement: ConfinementSpec | None = None,
        matcher: RequestMatcher | None = None,
        sandbox: SandboxOptions | None = None,
    ) -> Branch:
        """Fork `parent_tape` at `spec.divergence_step`.

        `agent_fn` must be the same agent that produced the parent tape: it is
        re-run from the start, its prefix served from the tape for free, the
        response at the divergence step swapped for `spec.mutated_response`,
        and the counterfactual tail recorded via `post_fork_transport` (or the
        real Anthropic API if None).

        With no `post_fork_transport` and no `api_key`, the SDK resolves the
        credential from `ANTHROPIC_API_KEY`/`ANTHROPIC_AUTH_TOKEN`, so the tail
        is billed to that account. A tail call with no credential raises
        `MissingCredentialError` before anything is sent; a fork that makes no
        tail call needs none.

        `boundary_guard` (default `False`, byte-identical to before when left
        off) wraps *only* the `agent_fn(client)` call in a fresh `BoundaryGuard`
        (see `boundary_guard.py`) — confining the re-executed agent's own
        tool-call/thread/random/subprocess surface for this fork, without
        touching the prefix-replay/mutation-injection transport logic above.

        `confinement` (default `None`, byte-identical to before when left off)
        is a `ConfinementSpec` (see `boundary_guard.py`) that FORCES the guard
        active for the `agent_fn(client)` call even when `boundary_guard` is
        left `False` — declaring the writable-roots/allowed-hosts surface the
        re-executed agent may touch during this fork's tail-record phase.

        `matcher` (default `None`, byte-identical to before when left off —
        resolves to `matcher.IDENTITY_MATCHER`, raw sha256) is the same
        `RequestMatcher` seam `transport.py` uses: pass the SAME matcher
        `parent_tape` was RECORDED with (see `Tape.provenance["matcher_name"]`)
        so the prefix/mutation-point divergence assertions above compare
        fingerprints the tape actually stores, not raw request bytes a
        canonicalizing/redacting matcher never persisted.

        `sandbox` (default `None`) runs the agent in an OS-confined child
        process instead of this one (see `sandbox.py`). `agent_fn` must then be
        a `"module:fn"` string or an importable module-level function, and the
        live tail is limited to `confinement.allowed_hosts`, the Messages
        endpoints and what `parent_tape`'s requests already used (see
        `sandbox.py`, which also lists what a sandboxed agent may not do:
        it runs under `BoundaryGuard`). An unavailable or unengaged backend raises
        `SandboxUnavailableError`; it never falls back to running here.

        Returns a `Branch` whose `delta_tape` holds only the exchanges from the
        divergence step onward.
        """
        _require_callable(agent_fn, sandbox)
        step = spec.divergence_step
        n = len(parent_tape.exchanges)
        if step < 0 or step >= n:
            raise ValueError(f"divergence_step {step} out of range [0, {n})")

        delta_tape = Tape(
            boundary=parent_tape.boundary,
            agent_name=parent_tape.agent_name,
            content_redacted=parent_tape.content_redacted,
        )
        inner = post_fork_transport if post_fork_transport is not None else _LiveTail()
        fork_transport = ForkTransport(
            parent_tape, step, spec.mutated_response, delta_tape, inner, matcher=matcher
        )

        client = _fork_client(fork_transport, api_key, live=post_fork_transport is None)
        sandbox_tier = None
        if sandbox is None:
            assert not isinstance(agent_fn, str)
            agent = _with_draws(agent_fn, fork_transport, parent_tape, step)
            _run_agent(agent, client, inner, boundary_guard, confinement)
        else:
            sandbox_tier = _run_sandboxed(
                agent_fn, client, fork_transport, parent_tape, step, confinement, sandbox
            )

        intervened_steps = (step,)
        divergence_request, _ = parent_tape.exchange(step)
        return Branch(
            parent_tape=parent_tape,
            divergence_step=step,
            delta_tape=delta_tape,
            mutation_desc=spec.mutation_desc,
            prefix_replayed=fork_transport.prefix_replayed,
            tail_recorded=fork_transport.tail_recorded,
            intervened_steps=intervened_steps,
            branch_digest=compute_branch_digest(parent_tape, delta_tape, intervened_steps),
            parent_tape_digest=parent_tape.digest(),
            divergence_exchange_digest=compute_divergence_exchange_digest(
                divergence_request, spec.mutated_response
            ),
            confinement_tier=compute_confinement_tier(boundary_guard, confinement, sandbox_tier),
        )

    @staticmethod
    @instrument("tracefork.fork_coalition")
    def fork_coalition(
        parent_tape: Tape,
        spec: CoalitionSpec,
        agent_fn: Callable[..., Any] | str,  # the SAME agent
        *,
        post_fork_transport: httpx2.BaseTransport | None = None,
        api_key: str | None = None,
        boundary_guard: bool = False,
        confinement: ConfinementSpec | None = None,
        matcher: RequestMatcher | None = None,
        sandbox: SandboxOptions | None = None,
    ) -> Branch:
        """Fork `parent_tape` at a coalition of steps, forcing each to its own response.

        Same contract as `fork()`, generalized to `spec.interventions`: the
        prefix below the coalition's first step is replayed for $0, that first
        step (and every later coalition member) is forced to its specified
        response, and everything else is recorded fresh via
        `post_fork_transport` (or the real Anthropic API if `None`).
        `Branch.divergence_step` is the coalition's first step;
        `Branch.intervened_steps` holds the full coalition.

        `boundary_guard` (default `False`, byte-identical to before when left
        off) wraps *only* the `agent_fn(client)` call in a fresh `BoundaryGuard`,
        same as `fork()`.

        `confinement` (default `None`, byte-identical to before when left off)
        is a `ConfinementSpec` that FORCES the guard active for the
        `agent_fn(client)` call even when `boundary_guard` is left `False`,
        same as `fork()`.

        `sandbox` (default `None`) runs the agent in an OS-confined child, same
        as `fork()`.

        `matcher` (default `None`, byte-identical to before when left off) is
        the same `RequestMatcher` seam `fork()` accepts — pass the SAME
        matcher `parent_tape` was recorded with so the prefix/first-
        intervention divergence assertions compare fingerprints the tape
        actually stores, same rationale as `fork()`'s own `matcher` param.
        """
        _require_callable(agent_fn, sandbox)
        n = len(parent_tape.exchanges)
        for step in spec.steps:
            if step < 0 or step >= n:
                raise ValueError(f"coalition step {step} out of range [0, {n})")

        delta_tape = Tape(
            boundary=parent_tape.boundary,
            agent_name=parent_tape.agent_name,
            content_redacted=parent_tape.content_redacted,
        )
        inner = post_fork_transport if post_fork_transport is not None else _LiveTail()
        fork_transport = CoalitionForkTransport(
            parent_tape, spec, delta_tape, inner, matcher=matcher
        )

        client = _fork_client(fork_transport, api_key, live=post_fork_transport is None)
        sandbox_tier = None
        if sandbox is None:
            assert not isinstance(agent_fn, str)
            agent = _with_draws(agent_fn, fork_transport, parent_tape, spec.first_step)
            _run_agent(agent, client, inner, boundary_guard, confinement)
        else:
            sandbox_tier = _run_sandboxed(
                agent_fn, client, fork_transport, parent_tape, spec.first_step, confinement, sandbox
            )

        first_request, _ = parent_tape.exchange(spec.first_step)
        first_mutated_response = spec.interventions[0].mutated_response
        return Branch(
            parent_tape=parent_tape,
            divergence_step=spec.first_step,
            delta_tape=delta_tape,
            mutation_desc=spec.mutation_desc,
            prefix_replayed=fork_transport.prefix_replayed,
            tail_recorded=fork_transport.tail_recorded,
            intervened_steps=spec.steps,
            branch_digest=compute_branch_digest(parent_tape, delta_tape, spec.steps),
            parent_tape_digest=parent_tape.digest(),
            divergence_exchange_digest=compute_divergence_exchange_digest(
                first_request, first_mutated_response
            ),
            confinement_tier=compute_confinement_tier(boundary_guard, confinement, sandbox_tier),
        )

    @staticmethod
    @instrument("tracefork.rebase")
    def rebase(
        old_branch: Branch,
        new_parent_tape: Tape,
        agent_fn: Callable[..., Any],  # the SAME agent
        *,
        post_fork_transport: httpx2.BaseTransport | None = None,
        api_key: str | None = None,
        boundary_guard: bool = False,
        matcher: RequestMatcher | None = None,
    ) -> Branch:
        """Rebase `old_branch` onto `new_parent_tape` — the version-control-
        rebase analogue of `fork()`/`fork_coalition()`.

        Re-runs `agent_fn` from the start, exactly like `fork()`, but instead
        of replaying the unchanged prefix from `old_branch.parent_tape`,
        sources it from `new_parent_tape` (raising `DivergenceError` if that
        prefix itself moved before `old_branch.divergence_step` — the same
        contract as `fork()`'s own prefix assert). Every step in
        `old_branch.intervened_steps` is re-forced to its ORIGINAL stored
        response (no assertion there — the base may have legitimately moved
        exactly at that point, which is the entire reason to rebase).
        Everything else beyond the fork point first tries reusing
        `old_branch.delta_tape`'s own tail exchange by fingerprint match
        (`Branch.tail_reused`, $0) before falling through to live
        re-recording via `post_fork_transport` (or the real Anthropic API if
        `None`) into `Branch.tail_recorded` — see `RebaseTransport`.

        Returns a fresh `Branch` whose `parent_tape` is `new_parent_tape` and
        whose `delta_tape` holds the exchanges from the fork point onward,
        same shape as `fork()`/`fork_coalition()`.

        `boundary_guard` (default `False`, byte-identical to before when left
        off) wraps *only* the `agent_fn(client)` call in a fresh
        `BoundaryGuard`, same as `fork()`/`fork_coalition()`.

        `matcher` (default `None`, byte-identical to before when left off) is
        the same `RequestMatcher` seam `fork()`/`fork_coalition()` accept —
        pass the SAME matcher `new_parent_tape` (and `old_branch`) were
        recorded with so the prefix assertion and the tail fingerprint-reuse
        lookup compare fingerprints the tapes actually store.
        """
        step = old_branch.divergence_step
        if step < 0 or step > len(new_parent_tape.exchanges):
            raise ValueError(
                f"rebase divergence_step {step} out of range "
                f"[0, {len(new_parent_tape.exchanges)}] for the new parent tape"
            )

        delta_tape = Tape(
            boundary=new_parent_tape.boundary,
            agent_name=new_parent_tape.agent_name,
            content_redacted=new_parent_tape.content_redacted,
        )
        inner = post_fork_transport if post_fork_transport is not None else _LiveTail()
        rebase_transport = RebaseTransport(
            old_branch, new_parent_tape, delta_tape, inner, matcher=matcher
        )

        client = _fork_client(rebase_transport, api_key, live=post_fork_transport is None)
        agent = _with_draws(
            agent_fn, rebase_transport, new_parent_tape, step, old_branch.delta_tape.draws
        )
        _run_agent(agent, client, inner, boundary_guard, None)

        # The fork point's own (request, forced-response) pair — same shape
        # as fork()/fork_coalition()'s divergence_exchange_digest input — is
        # the delta_tape's own first entry (see RebaseTransport's class
        # docstring for why this is exact).
        first_request, first_response = delta_tape.exchange(0)
        return Branch(
            parent_tape=new_parent_tape,
            divergence_step=step,
            delta_tape=delta_tape,
            mutation_desc=old_branch.mutation_desc,
            prefix_replayed=rebase_transport.prefix_replayed,
            tail_recorded=rebase_transport.tail_recorded,
            tail_reused=rebase_transport.tail_reused,
            intervened_steps=old_branch.intervened_steps,
            branch_digest=compute_branch_digest(
                new_parent_tape, delta_tape, old_branch.intervened_steps
            ),
            parent_tape_digest=new_parent_tape.digest(),
            divergence_exchange_digest=compute_divergence_exchange_digest(
                first_request, first_response
            ),
            confinement_tier=compute_confinement_tier(boundary_guard, None),
        )
