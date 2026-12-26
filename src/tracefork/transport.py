"""Recording/replay httpx2 transports — sync and async, streaming SSE capable.

Record mode: forward to the inner transport, buffer the full response body
(works for both streaming SSE and non-streaming JSON — httpx2 buffers both
identically via .read()/.aread()), append to the tape, return the response.

Replay mode: for each request, fingerprint-assert it matches the tape record via
a ``RequestMatcher`` (default: raw ``sha256`` of the request body), then serve the
recorded bytes back. A replay transport has no inner transport; any unrecorded
request is a hard error. The default matched surface is the request body; request
headers (e.g. ``anthropic-beta`` / ``anthropic-version``) are out of scope for the
bit-exactness claim — see the README's determinism-boundary note. An opt-in
``RequestMatcher`` (``matcher=``) can normalize volatile fields before hashing for
providers whose raw bytes are non-deterministic; the record and replay sides MUST
share the same matcher instance or the fingerprints will not line up.

``new_episodes`` mode (``TraceforkTransport`` only — the sync path; see
``record_mode.py``, whose ``RecordMode.NEW_EPISODES`` now resolves to this literal
instead of raising ``NotImplementedError``): replays the recorded prefix with the
EXACT same strict-replay assert logic as ``"replay"`` (unmodified — a divergence
inside the recorded prefix is still a hard ``DivergenceError``), then, for any
request beyond the tape's recorded exchanges, forwards it to ``inner`` and records
it exactly like ``"record"`` mode does (same redaction/``on_exchange`` hook path),
tallied separately via ``new_episodes_recorded``. Requires an inner transport, same
as ``"record"``. ``"replay"`` itself is completely untouched by this addition.

An opt-in ``Redactor`` (``redactor=``, record mode only) additionally scrubs the
response body before it is stored. Request-side redaction is applied further
upstream, inside the matcher itself (``Redactor.matcher()``), so that record and
replay hash the identical redacted form — see ``redact.py``.

Concurrency (async only). asyncio is deterministic *except* for the order in
which concurrent in-flight requests (an ``asyncio.gather``/``TaskGroup`` fan-out)
resolve — an order driven by the very I/O this transport records. So
``AsyncTraceforkTransport`` records that completion order (the ``exchanges`` list
is appended at completion; a genuinely-concurrent, fully-overlapping batch is
additionally logged to ``tape.async_batches`` for chaos scheduling) and, on
replay, **correlates each request to its recorded exchange by fingerprint (not by
positional arrival) and releases responses in the recorded completion order**
through an ordered gate. Identical requests share a fingerprint, so they are told
apart by the order in which they ARRIVED at record time (``tape.arrival_order``,
see ``fingerprint_queues``). That pairing assumes identical requests reach the
transport in the same order at replay; if they do not, body hashes cannot show
it. A cold ``AsyncAnthropic`` breaks the assumption (each task resolves the
platform headers in a worker thread), so call
``boundary_guard.warm_anthropic_async_client_platform`` on a replay client.
``AsyncRecorder`` warms the one it wraps. A tape without arrival order (recorded
before v8) pairs identical requests in completion order, with a ``UserWarning``
where a recorded concurrent batch makes that ambiguous; partially overlapping
duplicates leave no batch entry and cannot be detected.

A strictly-sequential async run (one await at a time)
hits the gate with the condition already satisfied, so it is byte-identical to
before this seam existed; the sync ``TraceforkTransport`` is unaffected and stays
positional. ``chaos_release_order`` derives a seeded, physically-possible
*reordering* of a recorded schedule for race/ordering-bug analysis.
"""

from __future__ import annotations

import asyncio
import random
import warnings
from collections import deque
from collections.abc import Callable
from typing import Any

import httpx2

from .matcher import IDENTITY_MATCHER, RequestMatcher
from .nondet import DivergenceError
from .redact import Redactor, stored_response, stored_url
from .tape import Tape

__all__ = [
    "TraceforkTransport",
    "DEFAULT_ORDERED_RELEASE_TIMEOUT_S",
    "AsyncTraceforkTransport",
    "chaos_release_order",
    "fingerprint_queues",
]


def _checkpoint(
    on_exchange: Callable[[bytes, bytes], None] | None, tape: Tape, req: bytes, resp: bytes
) -> None:
    """Run the `on_exchange` hook. A `CheckpointWriter`'s first gets the tape's
    markers, which a crash-recovered tape could not otherwise know."""
    if on_exchange is None:
        return
    mark = getattr(getattr(on_exchange, "__self__", None), "mark_tape", None)
    if mark is not None:
        mark(tape)
    on_exchange(req, resp)


def fingerprint_queues(tape: Tape, matcher: RequestMatcher) -> dict[str, deque[int]]:
    """For each request fingerprint, the `exchanges` indices to hand out in turn.

    Entries with a recorded arrival are put in arrival order within the places
    they already occupy; entries without one stay where they are, so a pre-v8
    tape keeps completion order and a tape mixing both stays correct."""
    by_fp: dict[str, list[int]] = {}
    for idx, (req, _resp) in enumerate(tape.exchanges):
        by_fp.setdefault(matcher.stored_fingerprint(req), []).append(idx)
    queues: dict[str, deque[int]] = {}
    for fp, indices in by_fp.items():
        arrived = {i: a for i in indices if (a := tape.exchange_arrival(i)) is not None}
        in_order = iter(sorted(arrived, key=lambda i: arrived[i]))
        queues[fp] = deque(next(in_order) if i in arrived else i for i in indices)
    return queues


def _warn_unpaired_duplicates(tape: Tape, matcher: RequestMatcher) -> None:
    for batch in tape.async_batches:
        responses: dict[str, set[bytes]] = {}
        for idx in batch:
            if tape.exchange_arrival(idx) is None:
                req, resp = tape.exchange(idx)
                responses.setdefault(matcher.stored_fingerprint(req), set()).add(resp)
        if any(len(found) > 1 for found in responses.values()):
            warnings.warn(
                "this tape holds identical concurrent requests with different responses "
                "and did not record which task got which; replaying them in completion "
                "order, which may swap them. Re-record to fix.",
                UserWarning,
                stacklevel=2,
            )
            return


class TraceforkTransport(httpx2.BaseTransport):
    """Sync recording/replay transport.

    ``response_cls`` (default ``httpx2.Response``) is an escape hatch for
    ``adapters/base.py``'s ``build_http_clients()``: a framework adapter whose
    *target* SDK is openai/google-genai-shaped (not the Anthropic SDK this
    port targets) still requires a genuine ``httpx.Client``/``AsyncClient`` —
    those SDKs' own ``.copy(http_client=...)`` isinstance-checks the argument
    against real ``httpx.Client`` specifically (verified against the
    installed ``openai`` 2.x — see ``adapters/base.py``), and a real
    ``httpx.Client`` in turn asserts ``isinstance(response.stream,
    httpx.SyncByteStream)`` on every response its transport returns (verified
    empirically — httpx2's own ``SyncByteStream`` fails that assertion, even
    though the two libraries are API-identical forks). Passing
    ``response_cls=httpx.Response`` makes this SAME capture/replay/matching
    logic construct real ``httpx.Response`` objects instead — one canonical
    algorithm, two library-flavored outputs, never a second capture path.
    Every other line of this class (matching, redaction, tape storage) is
    already flavor-agnostic: ``request``/``inner`` are read here only via
    duck-typed attribute access (`.content`/`.url`/`.headers`/
    `.handle_request()`/`.read()`), never an isinstance check. Omitting
    ``response_cls`` is byte-identical to before this parameter existed.
    """

    def __init__(
        self,
        mode: str,
        tape: Tape,
        inner: Any | None = None,
        *,
        matcher: RequestMatcher | None = None,
        redactor: Redactor | None = None,
        on_exchange: Callable[[bytes, bytes], None] | None = None,
        response_cls: Any = httpx2.Response,
    ) -> None:
        assert mode in ("record", "replay", "new_episodes")
        if mode in ("record", "new_episodes") and inner is None:
            raise ValueError(f"{mode} mode requires an inner transport")
        self.mode = mode
        self.tape = tape
        self.inner = inner
        # Default is identity: raw sha256(request.content) — the pre-seam contract.
        self.matcher: RequestMatcher = matcher or IDENTITY_MATCHER
        # Default is None: no redaction — the pre-redaction contract (byte-identical).
        self.redactor = redactor
        # Opt-in checkpoint hook (see checkpoint.py): fired once, immediately
        # after `tape.append_exchange`, in the record branch only. `None` is
        # byte-identical to before this hook existed.
        self.on_exchange = on_exchange
        # See the class docstring — defaults to httpx2.Response, byte-identical
        # to before this parameter existed.
        self._response_cls = response_cls
        self._i = 0
        self.matched = 0
        # new_episodes-only: trailing requests recorded past the tape's
        # original recorded prefix (see module docstring). Always 0 for
        # "record"/"replay".
        self.new_episodes_recorded = 0

    def handle_request(self, request: Any) -> Any:
        if self.mode == "record":
            inner_resp = self.inner.handle_request(request)  # type: ignore[union-attr]
            resp_body = inner_resp.read()
            resp_content_type = inner_resp.headers.get("content-type", "application/json")
            stored_resp = stored_response(
                self.tape, resp_body, self.matcher, self.redactor, content_type=resp_content_type
            )
            stored_req = self.matcher.stored_request(request)
            self.tape.append_exchange(
                stored_req,
                stored_resp,
                request_url=stored_url(str(request.url), self.matcher, self.redactor),
                request_method=request.method,
                response_status=inner_resp.status_code,
                response_content_type=resp_content_type,
            )
            _checkpoint(self.on_exchange, self.tape, stored_req, stored_resp)
            return self._response_cls(
                inner_resp.status_code,
                headers={"content-type": resp_content_type},
                content=resp_body,
                request=request,
            )

        if self.mode == "new_episodes":
            if self._i < len(self.tape.exchanges):
                # Recorded prefix — the EXACT same strict-replay assert logic
                # as "replay" below, unmodified.
                rec_req, rec_resp = self.tape.exchange(self._i)
                rec_fp = self.matcher.stored_fingerprint(rec_req)
                live_fp = self.matcher.live_fingerprint(request)
                if rec_fp != live_fp:
                    raise DivergenceError(
                        f"request #{self._i} diverged from tape "
                        f"(recorded {rec_fp[:12]}, replay {live_fp[:12]})"
                    )
                self._i += 1
                self.matched += 1
                return self._response_cls(
                    self.tape.exchange_status(self._i - 1),
                    headers={"content-type": self.tape.exchange_content_type(self._i - 1)},
                    content=rec_resp,
                    request=request,
                )
            # Beyond the recorded prefix — record this trailing episode,
            # mirroring "record" mode's own logic exactly.
            inner_resp = self.inner.handle_request(request)  # type: ignore[union-attr]
            resp_body = inner_resp.read()
            resp_content_type = inner_resp.headers.get("content-type", "application/json")
            stored_resp = stored_response(
                self.tape, resp_body, self.matcher, self.redactor, content_type=resp_content_type
            )
            stored_req = self.matcher.stored_request(request)
            self.tape.append_exchange(
                stored_req,
                stored_resp,
                request_url=stored_url(str(request.url), self.matcher, self.redactor),
                request_method=request.method,
                response_status=inner_resp.status_code,
                response_content_type=resp_content_type,
            )
            _checkpoint(self.on_exchange, self.tape, stored_req, stored_resp)
            self._i += 1
            self.new_episodes_recorded += 1
            return self._response_cls(
                inner_resp.status_code,
                headers={"content-type": resp_content_type},
                content=resp_body,
                request=request,
            )

        # replay
        if self._i >= len(self.tape.exchanges):
            raise DivergenceError(
                f"replay made unrecorded request #{self._i} "
                f"(tape has {len(self.tape.exchanges)} exchanges)"
            )
        rec_req, rec_resp = self.tape.exchange(self._i)
        rec_fp = self.matcher.stored_fingerprint(rec_req)
        live_fp = self.matcher.live_fingerprint(request)
        if rec_fp != live_fp:
            raise DivergenceError(
                f"request #{self._i} diverged from tape "
                f"(recorded {rec_fp[:12]}, replay {live_fp[:12]})"
            )
        rec_status = self.tape.exchange_status(self._i)
        rec_content_type = self.tape.exchange_content_type(self._i)
        self._i += 1
        self.matched += 1
        return self._response_cls(
            rec_status,
            headers={"content-type": rec_content_type},
            content=rec_resp,
            request=request,
        )

    def fully_consumed(self) -> bool:
        return self.mode == "replay" and self._i == len(self.tape.exchanges)


#: Default per-``.wait()`` bound for the ordered-release gate (see
#: ``AsyncTraceforkTransport._replay``). Replay serves recorded bytes from
#: memory (no real network I/O), so a legitimate concurrent replay's entire
#: ordered-release choreography completes in microseconds — this is a
#: generous "clearly stuck, not just slow" threshold, not a performance
#: tuning knob. Re-armed on every loop iteration, so a genuinely-progressing
#: replay (each `notify_all()` waking this task well within the bound) never
#: trips it regardless of how many exchanges are in flight.
DEFAULT_ORDERED_RELEASE_TIMEOUT_S = 5.0


class AsyncTraceforkTransport(httpx2.AsyncBaseTransport):
    """Async recording/replay transport with deterministic concurrent-completion
    ordering.

    Record and replay of a strictly-sequential async run are byte-identical to
    the sync ``TraceforkTransport``. The addition is fan-out handling: record
    logs each request's arrival order and the completion order of
    genuinely-concurrent batches, and replay correlates requests to responses by
    fingerprint (identical requests by arrival order, under the limits in the
    module docstring) while releasing them in the recorded completion order.
    ``release_order`` (opt-in) overrides
    the replay release order with a caller-supplied permutation of the recorded
    completion order — the chaos-scheduling hook (see ``chaos_release_order``).

    ``response_cls`` is the same escape hatch documented on ``TraceforkTransport``
    — defaults to ``httpx2.Response``, byte-identical to before this parameter
    existed; ``adapters/base.py`` passes ``httpx.Response`` for a target whose
    own SDK requires a genuine ``httpx.AsyncClient``.
    """

    def __init__(
        self,
        mode: str,
        tape: Tape,
        inner: Any | None = None,
        *,
        matcher: RequestMatcher | None = None,
        redactor: Redactor | None = None,
        release_order: list[int] | None = None,
        on_exchange: Callable[[bytes, bytes], None] | None = None,
        ordered_release_timeout: float = DEFAULT_ORDERED_RELEASE_TIMEOUT_S,
        response_cls: Any = httpx2.Response,
    ) -> None:
        assert mode in ("record", "replay")
        if mode == "record" and inner is None:
            raise ValueError("record mode requires an inner transport")
        self.mode = mode
        self.tape = tape
        self.inner = inner
        self.matcher: RequestMatcher = matcher or IDENTITY_MATCHER
        self.redactor = redactor
        # Opt-in checkpoint hook (see checkpoint.py): fired once, immediately
        # after `tape.append_exchange`, in `_record` only — never `_replay` and
        # never the ordered-release/chaos machinery. `None` is byte-identical
        # to before this hook existed.
        self.on_exchange = on_exchange
        # See TraceforkTransport's class docstring — defaults to httpx2.Response,
        # byte-identical to before this parameter existed.
        self._response_cls = response_cls
        self._release_order_param = release_order
        # Bounds each individual `self._cond.wait()` below (see
        # `DEFAULT_ORDERED_RELEASE_TIMEOUT_S`) so a reordered/diverged live
        # schedule raises `DivergenceError` instead of hanging forever — the
        # sync transport's equivalent divergence is already an immediate hard
        # error; this closes the async gate's silent-hang gap to match.
        self._ordered_release_timeout = ordered_release_timeout
        self._i = 0
        self.matched = 0

        # ── record-mode concurrency tracking (an "episode" is a maximal span
        #    during which the in-flight count stays > 0). No await runs between
        #    reading and mutating this state, so it stays consistent on a single
        #    asyncio loop without locks.
        self._inflight = 0
        self._episode_indices: list[int] = []
        self._episode_max_inflight = 0
        self._episode_completed = 0
        self._episode_permutable = True

        # ── replay-mode correlation + ordered release (built lazily on first
        #    request so the matcher/tape are final and the loop is running).
        self._replay_ready = False
        self._fp_queue: dict[str, deque[int]] = {}
        self._release_order: list[int] = []
        self._release_pos = 0
        self._cond: asyncio.Condition | None = None

    async def handle_async_request(self, request: Any) -> Any:
        if self.mode == "record":
            return await self._record(request)
        return await self._replay(request)

    async def _record(self, request: Any) -> Any:
        # Episode bookkeeping (see __init__). Runs atomically up to the await.
        if self._inflight == 0:
            self._episode_indices = []
            self._episode_max_inflight = 0
            self._episode_completed = 0
            self._episode_permutable = True
        self._inflight += 1
        self._episode_max_inflight = max(self._episode_max_inflight, self._inflight)
        if self._episode_completed > 0:
            # A request entered after another in this episode already completed,
            # so the batch is not fully overlapping — unsafe to reorder in chaos.
            self._episode_permutable = False
        # Taken before the first await, so it is the order requests got here.
        arrival = self.tape.next_arrival()

        inner_resp = await self.inner.handle_async_request(request)  # type: ignore[union-attr]
        resp_body = await inner_resp.aread()

        resp_content_type = inner_resp.headers.get("content-type", "application/json")
        stored_resp = stored_response(
            self.tape, resp_body, self.matcher, self.redactor, content_type=resp_content_type
        )
        stored_req = self.matcher.stored_request(request)
        self.tape.append_exchange(
            stored_req,
            stored_resp,
            request_url=stored_url(str(request.url), self.matcher, self.redactor),
            request_method=request.method,
            response_status=inner_resp.status_code,
            response_content_type=resp_content_type,
            arrival=arrival,
        )
        _checkpoint(self.on_exchange, self.tape, stored_req, stored_resp)
        idx = len(self.tape.exchanges) - 1

        # Completion bookkeeping — atomic from here to the return (no await).
        self._episode_indices.append(idx)
        self._episode_completed += 1
        self._inflight -= 1
        # Episode closed (in-flight back to 0): log it only if it was a
        # genuinely-concurrent, fully-overlapping fan-out — the safely-
        # reorderable case (>=2 requests all in flight before any completed).
        if (
            self._inflight == 0
            and self._episode_max_inflight >= 2
            and self._episode_permutable
            and len(self._episode_indices) >= 2
        ):
            self.tape.async_batches.append(list(self._episode_indices))

        return self._response_cls(
            inner_resp.status_code,
            headers={"content-type": resp_content_type},
            content=resp_body,
            request=request,
        )

    def _prepare_replay(self) -> None:
        """Index recorded exchanges by request fingerprint (duplicates in recorded
        arrival order, see `fingerprint_queues`) and fix the release order (recorded completion
        order by default, or the caller's chaos permutation)."""
        self._fp_queue = fingerprint_queues(self.tape, self.matcher)
        _warn_unpaired_duplicates(self.tape, self.matcher)
        n = len(self.tape.exchanges)
        if self._release_order_param is None:
            self._release_order = list(range(n))
        else:
            order = list(self._release_order_param)
            if sorted(order) != list(range(n)):
                raise ValueError(
                    f"release_order must be a permutation of range({n}); got {order!r}"
                )
            self._release_order = order
        self._replay_ready = True

    async def _replay(self, request: Any) -> Any:
        if not self._replay_ready:
            self._prepare_replay()
        if self._cond is None:  # bind to the running loop on first use
            self._cond = asyncio.Condition()

        live_fp = self.matcher.live_fingerprint(request)
        queue = self._fp_queue.get(live_fp)
        if not queue:
            raise DivergenceError(
                f"async replay request diverged from tape (fingerprint "
                f"{live_fp[:12]} not recorded or already consumed; served "
                f"{self._i}/{len(self.tape.exchanges)})"
            )
        idx = queue.popleft()
        _rec_req, rec_resp = self.tape.exchange(idx)
        rec_status = self.tape.exchange_status(idx)
        rec_content_type = self.tape.exchange_content_type(idx)

        # Ordered-release gate: hold this response until it is this exchange's
        # turn in the recorded completion order. Sequential runs never wait (the
        # condition is already satisfied on arrival); a fan-out replays in the
        # recorded order regardless of the live arrival order. Each individual
        # wait is bounded (`_ordered_release_timeout`) so a reordered/diverged
        # live schedule — one where no other task will ever supply the exchange
        # `_release_pos` is still waiting on — raises `DivergenceError` instead
        # of hanging forever; a genuinely-progressing replay re-arms the bound
        # on every loop iteration and is woken by `notify_all()` well within it.
        async with self._cond:
            while self._release_order[self._release_pos] != idx:
                try:
                    await asyncio.wait_for(self._cond.wait(), timeout=self._ordered_release_timeout)
                except TimeoutError as e:
                    expected_idx = self._release_order[self._release_pos]
                    raise DivergenceError(
                        f"async replay ordered-release gate timed out after "
                        f"{self._ordered_release_timeout}s: exchange #{idx} is "
                        f"waiting for exchange #{expected_idx} to release first "
                        f"(recorded completion order position {self._release_pos}), "
                        f"but no in-flight request ever supplied it — the live "
                        f"request order has diverged from the recorded schedule"
                    ) from e
            self._release_pos += 1
            self._i += 1
            self.matched += 1
            self._cond.notify_all()

        return self._response_cls(
            rec_status,
            headers={"content-type": rec_content_type},
            content=rec_resp,
            request=request,
        )

    def fully_consumed(self) -> bool:
        return self.mode == "replay" and self._i == len(self.tape.exchanges)


def chaos_release_order(tape: Tape, seed: int) -> list[int]:
    """A seeded, physically-possible reordering of ``tape``'s recorded completion
    order for chaos-mode replay.

    Reorders the completions *within* each recorded fully-overlapping concurrent
    batch (``tape.async_batches``) and leaves every sequential step in its
    recorded slot. Pass the result as ``AsyncTraceforkTransport(..., replay,
    release_order=...)`` to replay the same recorded responses under a different
    interleaving — surfacing completion-order-dependent ("race"/ordering) bugs.
    Only batches in which every request was in flight before any completed are
    recorded (and thus reordered), so the schedule can never demand a response
    before its request would have been sent — the ordered-release gate cannot
    deadlock on it.

    A tape with no recorded concurrent batches yields the identity order, so
    chaos replay of a sequential tape is a no-op.
    """
    order = list(range(len(tape.exchanges)))
    rng = random.Random(seed)
    for batch in tape.async_batches:
        slots = sorted(batch)  # the completion slots this batch occupies
        members = list(batch)  # its recorded completion order
        rng.shuffle(members)
        for slot, member in zip(slots, members, strict=True):
            order[slot] = member
    return order
