"""Recorder and AsyncRecorder — one-line wrappers that record any Anthropic client.

`Recorder` wraps a sync `anthropic.Anthropic` client; `AsyncRecorder` wraps an
`anthropic.AsyncAnthropic` client. Both are context managers. Inside the `with`
block, `uuid.uuid4` is patched globally so agent-generated IDs are recorded (the
SDK's own idempotency-key ids are left out, see `nondet.py`). Draws made inside
the block but outside the agent will not line up on replay.
`datetime.datetime.now` is NOT patched here — it is a C classmethod on an
immutable type (Python 3.12+) and replacing `datetime.datetime` with a subclass
breaks pydantic's lazy schema builder inside the Anthropic SDK. Agents that need
deterministic timestamps or random draws should call `nondet.now_iso()` /
`nondet.random_float()` on the recorder's `nondet` property — like the clock,
`random` is not patched globally here.

An opt-in `boundary_guard=True` (or `TraceforkConfig(boundary_guard=True)`)
wraps the recording window in a `BoundaryGuard`, which hard-errors on thread/
subprocess spawn or direct `random`/clock reads that bypass `NondetSource` —
see `boundary_guard.py`. Default is off; behavior is unchanged unless a caller
opts in.

Both recorders also populate `tape.provenance` (matcher_name/boundary_guard/
nondet_mode — see `tape.py`) from values already in scope, a witness block
`ReplayVerifier` can optionally check against the replay-time configuration.

Usage (sync):
    with Recorder(client, agent_name="my-agent") as rec:
        result = my_agent(rec.client)
    tape = rec.tape

Usage (async):
    async with AsyncRecorder(async_client) as rec:
        result = await my_agent(rec.client)
    tape = rec.tape
"""

from __future__ import annotations

import sys
from typing import Any

import anthropic
import httpx2

from .basis import basis_to_provenance_keys, current_basis
from .boundary_guard import (
    BoundaryGuard,
    warm_anthropic_async_client_platform,
    warm_anthropic_async_platform_resolution,
)
from .checkpoint import CheckpointWriter
from .config import TraceforkConfig
from .matcher import IDENTITY_MATCHER, RequestMatcher
from .nondet import SDK_IDS_PROVENANCE_KEY, NondetSource, RecordingNondet, UuidPatch
from .observability import traced_span
from .redact import Redactor, capture_redactor, mark_capture
from .tape import Tape
from .transport import AsyncTraceforkTransport, TraceforkTransport

__all__ = ["Recorder", "AsyncRecorder"]


def _open_checkpoint(path: str, tape: Tape, span_cm: Any) -> CheckpointWriter:
    """Open the checkpoint, closing the recording's span if the path is refused:
    `__exit__` does not run when `__enter__` raises."""
    try:
        return CheckpointWriter(
            path,
            agent_name=tape.agent_name,
            boundary=tape.boundary,
            content_redacted=tape.content_redacted,
        )
    except BaseException:
        span_cm.__exit__(*sys.exc_info())
        raise


class Recorder:
    """Sync context manager that records an Anthropic client's I/O.

    ``matcher`` is an opt-in ``RequestMatcher``; the default (``None``) is the
    identity matcher (raw ``sha256`` of the request body). If a canonicalizing
    matcher is passed, the *same* matcher must be used at replay/fork/verify time
    or the fingerprints will not line up.

    ``redactor`` is an opt-in ``Redactor`` (see ``redact.py``); the default
    (``None``) records exactly as before this seam existed — byte-identical.
    When given, it wraps ``matcher`` so header/secret-env redaction runs inside
    the fingerprinting seam (record and replay still hash the same redacted
    form), scrubs the response body before it is stored, and — if the redactor
    also scrubs message content — marks ``tape.content_redacted = True``
    (forensic-only; see the README's Redaction section). It also reaches the
    ``NondetSource`` ``get_env``/``read_file`` draw channels (``nondet.py``):
    ``RecordingNondet`` is constructed with ``redact_fn=redactor.apply_request``
    so a secret read directly via ``get_env("ANTHROPIC_API_KEY")`` or pulled
    out of a file via ``read_file`` is redacted before it lands on the tape,
    the same "no knob to keep a live secret on a tape" guarantee applied to a
    second channel HTTP bytes alone don't cover.

    ``config`` is an opt-in ``TraceforkConfig`` (see ``config.py``); the
    default (``None``) is likewise byte-identical to today. When given *and*
    ``redactor``/``boundary_guard`` are not passed explicitly, ``config``
    supplies them — an explicit argument always wins.

    ``boundary_guard`` is an opt-in tri-state flag (see ``boundary_guard.py``):
    ``None`` (default) defers to ``config.boundary_guard`` (itself ``False``
    by default); an explicit ``True``/``False`` always wins over ``config``.
    When effectively ``True``, a ``BoundaryGuard`` wraps the whole recording
    window (from here through ``__exit__``), hard-erroring on thread/
    subprocess spawn or direct ``random``/clock reads. Default is off —
    identical to before this flag existed.

    ``checkpoint_path`` is an opt-in crash-safety path (see ``checkpoint.py``):
    when given, each recorded exchange is durably committed to a local SQLite
    file at that path the instant it happens (not just at ``tape.save()``
    time), and a clean ``__exit__`` finalizes it. Scoped to exchanges only
    (not draws) — see ``checkpoint.py``'s module docstring. Default ``None``
    is byte-identical to before this flag existed.

    ``record_basis`` is an opt-in flag (see ``basis.py``): when ``True``,
    ``tape.provenance`` additionally records the running ``tracefork``
    package version and a best-effort git commit sha at record time — a
    witness ``cli.py``'s ``replay``/``fork``/``coalition_fork`` commands can
    compare against the replaying build to print a non-fatal drift warning.
    ``basis_git_sha`` is an optional passthrough that, when given, skips the
    git subprocess entirely and uses that value verbatim. Default ``False``
    is byte-identical to before this flag existed (no new provenance keys).
    """

    def __init__(
        self,
        client: anthropic.Anthropic,
        agent_name: str = "",
        *,
        matcher: RequestMatcher | None = None,
        redactor: Redactor | None = None,
        config: TraceforkConfig | None = None,
        boundary_guard: bool | None = None,
        checkpoint_path: str | None = None,
        record_basis: bool = False,
        basis_git_sha: str | None = None,
    ) -> None:
        self._orig_client = client
        self._agent_name = agent_name
        self._matcher = matcher
        self._redactor = redactor
        self._config = config
        self._boundary_guard_flag = boundary_guard
        self._checkpoint_path = checkpoint_path
        self._record_basis = record_basis
        self._basis_git_sha = basis_git_sha
        self._nondet: RecordingNondet | None = None
        self._tape: Tape | None = None
        self._wrapped_client: anthropic.Anthropic | None = None
        self._uuid_patch: UuidPatch | None = None
        self._guard: BoundaryGuard | None = None
        self._span_cm: Any = None
        self._checkpoint: CheckpointWriter | None = None

    @property
    def client(self) -> anthropic.Anthropic:
        if self._wrapped_client is None:
            raise RuntimeError("Use Recorder as a context manager (with Recorder(client) as rec:)")
        return self._wrapped_client

    @property
    def nondet(self) -> NondetSource:
        """Hand this to an agent that reads time, ids, randomness, env or files."""
        if self._nondet is None:
            raise RuntimeError("Use Recorder as a context manager (with Recorder(client) as rec:)")
        return self._nondet

    @property
    def tape(self) -> Tape:
        if self._tape is None:
            raise RuntimeError("Use Recorder as a context manager")
        return self._tape

    def __enter__(self) -> Recorder:
        # No-op unless OTel self-instrumentation is explicitly enabled (see
        # observability.py) — covers the whole recording window, enter to exit.
        self._span_cm = traced_span("tracefork.record", agent_name=self._agent_name)
        self._span_cm.__enter__()
        # An explicit `redactor=` always wins; otherwise fall back to `config`'s
        # (default `config=None` → `None`, byte-identical to today).
        redactor = self._redactor
        if redactor is None and self._config is not None:
            redactor = self._config.build_redactor()
        # RecordingNondet captures the real datetime.now and uuid.uuid4 in __init__
        # before we patch uuid.uuid4 below. Order matters. `redact_fn=` routes
        # get_env/read_file draws through the SAME redaction pipeline as HTTP
        # request/response bytes (redact.py's "no knob to keep a live secret
        # on a tape" applies to this channel too) -- `None` when no redactor
        # is in use, byte-identical to before this parameter existed.
        effective_matcher = redactor.matcher(self._matcher) if redactor else self._matcher
        # A redactor may arrive inside `matcher=` alone; it covers draws too.
        capture = capture_redactor(effective_matcher, redactor)
        self._nondet = RecordingNondet(
            redact_fn=capture.apply_request if capture is not None else None,
            sdk_ids_excluded=True,
        )
        self._tape = Tape(agent_name=self._agent_name)
        # Share the draws list so recording nondet populates the tape's draws directly
        self._tape.draws = self._nondet.draws
        if capture is not None:
            mark_capture(self._tape, effective_matcher or IDENTITY_MATCHER, redactor)

        # Extract the original httpx2 transport to use as the recording inner transport.
        # This preserves ScriptedFakeLLM in tests and HTTPTransport in production.
        orig_inner = self._orig_client._client._transport
        on_exchange = None
        if self._checkpoint_path is not None:
            self._checkpoint = _open_checkpoint(self._checkpoint_path, self._tape, self._span_cm)
            on_exchange = self._checkpoint.append_exchange
        transport = TraceforkTransport(
            "record",
            self._tape,
            orig_inner,
            matcher=effective_matcher,
            redactor=redactor,
            on_exchange=on_exchange,
        )
        # `.copy()` preserves the original client's base_url, auth_token, default
        # headers/query and timeout — only the transport and retries are swapped, so
        # a proxied or custom-base_url client still records faithfully.
        self._wrapped_client = self._orig_client.copy(
            http_client=httpx2.Client(transport=transport),
            max_retries=0,
        )

        # Patch uuid.uuid4 (regular module-level function — directly assignable).
        self._uuid_patch = UuidPatch(self._nondet)
        self._uuid_patch.install()

        # Explicit `boundary_guard=` always wins; otherwise fall back to `config`'s
        # (default `config=None` → `False`, byte-identical to today).
        guard_enabled = self._boundary_guard_flag
        if guard_enabled is None:
            guard_enabled = self._config.boundary_guard if self._config is not None else False
        if guard_enabled:
            self._guard = BoundaryGuard()
            self._guard.__enter__()

        # Provenance/witness block (see tape.py): the matcher/boundary-guard/
        # nondet-mode context this tape was recorded under, for `ReplayVerifier`'s
        # opt-in mismatch check. Never fed into `digest()`.
        self._tape.provenance |= {
            "matcher_name": (effective_matcher or IDENTITY_MATCHER).name,
            "boundary_guard": str(guard_enabled).lower(),
            "nondet_mode": "recording",
            SDK_IDS_PROVENANCE_KEY: "true",
        }
        # Opt-in build witness (see basis.py): additive .update() over the
        # block above, never fed into digest(). Default False leaves
        # tape.provenance exactly as built above -- no new keys.
        if self._record_basis:
            self._tape.provenance.update(
                basis_to_provenance_keys(current_basis(git_sha=self._basis_git_sha))
            )
        return self

    def __exit__(self, *args: object) -> None:
        if self._guard is not None:
            self._guard.__exit__(*args)
            self._guard = None
        if self._uuid_patch is not None:
            self._uuid_patch.restore()
        # Finalize the checkpoint only on a clean exit (no exception): a crash
        # mid-recording should leave the checkpoint visibly non-finalized (see
        # checkpoint.py) rather than have __exit__ paper over it.
        if self._checkpoint is not None and args[0] is None:
            assert self._tape is not None
            self._checkpoint.finalize(self._tape)
        if self._span_cm is not None:
            self._span_cm.__exit__(*args)
            self._span_cm = None


class AsyncRecorder:
    """Async context manager that records an AsyncAnthropic client's I/O.

    See ``Recorder`` for the ``matcher`` / ``redactor`` / ``config`` /
    ``boundary_guard`` / ``checkpoint_path`` / ``record_basis`` /
    ``basis_git_sha`` contract — identical here.
    """

    def __init__(
        self,
        client: anthropic.AsyncAnthropic,
        agent_name: str = "",
        *,
        matcher: RequestMatcher | None = None,
        redactor: Redactor | None = None,
        config: TraceforkConfig | None = None,
        boundary_guard: bool | None = None,
        checkpoint_path: str | None = None,
        record_basis: bool = False,
        basis_git_sha: str | None = None,
    ) -> None:
        self._orig_client = client
        self._agent_name = agent_name
        self._matcher = matcher
        self._redactor = redactor
        self._config = config
        self._boundary_guard_flag = boundary_guard
        self._checkpoint_path = checkpoint_path
        self._record_basis = record_basis
        self._basis_git_sha = basis_git_sha
        self._nondet: RecordingNondet | None = None
        self._tape: Tape | None = None
        self._wrapped_client: anthropic.AsyncAnthropic | None = None
        self._uuid_patch: UuidPatch | None = None
        self._guard: BoundaryGuard | None = None
        self._span_cm: Any = None
        self._checkpoint: CheckpointWriter | None = None

    @property
    def client(self) -> anthropic.AsyncAnthropic:
        if self._wrapped_client is None:
            raise RuntimeError("Use AsyncRecorder as an async context manager")
        return self._wrapped_client

    @property
    def nondet(self) -> NondetSource:
        """See `Recorder.nondet`."""
        if self._nondet is None:
            raise RuntimeError("Use AsyncRecorder as an async context manager")
        return self._nondet

    @property
    def tape(self) -> Tape:
        if self._tape is None:
            raise RuntimeError("Use AsyncRecorder as an async context manager")
        return self._tape

    async def __aenter__(self) -> AsyncRecorder:
        # No-op unless OTel self-instrumentation is explicitly enabled (see
        # observability.py) — covers the whole recording window, enter to exit.
        self._span_cm = traced_span("tracefork.record", agent_name=self._agent_name)
        self._span_cm.__enter__()
        redactor = self._redactor
        if redactor is None and self._config is not None:
            redactor = self._config.build_redactor()
        # See the sync Recorder for the redact_fn and `capture` contracts.
        effective_matcher = redactor.matcher(self._matcher) if redactor else self._matcher
        # A redactor may arrive inside `matcher=` alone; it covers draws too.
        capture = capture_redactor(effective_matcher, redactor)
        self._nondet = RecordingNondet(
            redact_fn=capture.apply_request if capture is not None else None,
            sdk_ids_excluded=True,
        )
        self._tape = Tape(agent_name=self._agent_name)
        self._tape.draws = self._nondet.draws
        # Marked now: the checkpoint and a draws-only tape need it before any exchange.
        if capture is not None:
            mark_capture(self._tape, effective_matcher or IDENTITY_MATCHER, redactor)

        orig_inner = self._orig_client._client._transport
        on_exchange = None
        if self._checkpoint_path is not None:
            self._checkpoint = _open_checkpoint(self._checkpoint_path, self._tape, self._span_cm)
            on_exchange = self._checkpoint.append_exchange
        transport = AsyncTraceforkTransport(
            "record",
            self._tape,
            orig_inner,
            matcher=effective_matcher,
            redactor=redactor,
            on_exchange=on_exchange,
        )
        # `.copy()` preserves base_url, auth_token, default headers/query and timeout
        # (see the sync Recorder) — only the transport and retries are swapped.
        self._wrapped_client = self._orig_client.copy(
            http_client=httpx2.AsyncClient(transport=transport),
            max_retries=0,
        )
        # `.copy()` leaves the platform headers unresolved, and each task would
        # then resolve them in a worker thread, shuffling the order concurrent
        # requests reach the transport. Synchronous and never raises.
        warm_anthropic_async_client_platform(self._wrapped_client)

        self._uuid_patch = UuidPatch(self._nondet)
        self._uuid_patch.install()

        # See the sync Recorder for the explicit-vs-config precedence rule.
        guard_enabled = self._boundary_guard_flag
        if guard_enabled is None:
            guard_enabled = self._config.boundary_guard if self._config is not None else False
        if guard_enabled:
            # Pre-empt anthropic 1.x's async platform-resolution false
            # positive BEFORE the guard patches Thread.start()/time.monotonic
            # — see boundary_guard.py's module docstring ("threading.Thread.
            # start"). The primary fix is the client warm-up above; this is a
            # narrower executor-level fallback, run before the guard activates.
            await warm_anthropic_async_platform_resolution()
            self._guard = BoundaryGuard()
            self._guard.__enter__()

        # See the sync Recorder for the provenance/witness block contract.
        self._tape.provenance |= {
            "matcher_name": (effective_matcher or IDENTITY_MATCHER).name,
            "boundary_guard": str(guard_enabled).lower(),
            "nondet_mode": "recording",
            SDK_IDS_PROVENANCE_KEY: "true",
        }
        # See the sync Recorder for the opt-in build-witness contract.
        if self._record_basis:
            self._tape.provenance.update(
                basis_to_provenance_keys(current_basis(git_sha=self._basis_git_sha))
            )
        return self

    async def __aexit__(self, *args: object) -> None:
        if self._guard is not None:
            self._guard.__exit__(*args)
            self._guard = None
        if self._uuid_patch is not None:
            self._uuid_patch.restore()
        # See the sync Recorder for the clean-exit-only finalize contract.
        if self._checkpoint is not None and args[0] is None:
            assert self._tape is not None
            self._checkpoint.finalize(self._tape)
        if self._span_cm is not None:
            self._span_cm.__exit__(*args)
            self._span_cm = None
