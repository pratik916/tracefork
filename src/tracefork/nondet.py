"""Virtualised nondeterminism sources.

Bit-exact replay requires capturing every nondeterminism draw at record time
and serving it back identically at replay. `RecordingNondet` draws real values
and logs them; `ReplayNondet` serves them back in order; `DriftingNondet` is
the negative control (fresh real values → forced divergence).

Five draw kinds are virtualized: clock (`now_iso`), id (`new_uuid_hex`),
random (`random_float`), env (`get_env`), and `read_file` — each
recorded/replayed the same way. Like `now_iso`, `random_float` is
additive/opt-in: an agent must be handed the active `NondetSource` explicitly
(see `tracefork_spike.agent` for the pattern) and call it instead of
`random.random()` directly; nothing in `Recorder` patches `random` globally
the way it does `uuid.uuid4` (see `recorder.py`). `random_float()` logs the
exact `float.hex()` representation so replay is bit-exact with no
float-formatting rounding. `get_env(name, default=None)` logs a NUL-joined
`"{flag}\0{name}\0{value}"` string: a 1-byte set/unset `flag` ("1"/"0") lets
an unset variable (`None`) round-trip distinctly from an empty-string value,
`name` is carried alongside the value so `ReplayNondet.get_env` can assert
the replayed call asks for the SAME variable the tape recorded (a stronger
check than clock/uuid/random need, since only `get_env` and `read_file` take
an argument), and POSIX environment values structurally cannot contain a NUL
byte, so the encoding is lossless and collision-free. A name or value that is not UTF-8
(Python holds those bytes as lone surrogates, which cannot be hashed or saved
as text) is stored as ``"2\0"`` plus a JSON ``[name, value]`` pair instead;
every UTF-8 draw keeps the form above, byte for byte.

`read_file(path)` virtualizes reading a small file mid-run — config/state an
agent reads, not bulk blobs. `RecordingNondet` opens the path without
blocking and checks the open descriptor: anything but a regular file (a FIFO,
device or socket) raises `ReadFileNotRegularError`, and a file over the
`max_read_file_bytes` cap (`DEFAULT_MAX_READ_FILE_BYTES`, 256 KiB,
overridable via the constructor) raises `ReadFileTooLargeError`. The read
itself is bounded to one byte past the cap, so a stale reported size cannot
get round it. Every refusal appends nothing to `draws` — no partial or
truncated draw ever lands on the tape. Within the cap, it
logs a JSON envelope (`path`, `size`, `sha256`, `content_b64`,
`sort_keys=True`) so `ReplayNondet.read_file` can additionally assert the
replayed call's `path` matches the recorded one (a stronger check than
clock/uuid/random allow) before returning the exact decoded bytes, touching
the filesystem not at all. `DriftingNondet` needs no override — it inherits
`RecordingNondet.read_file`, so a "replay" with drift re-reads the real file
fresh, exactly like its existing clock/uuid/random/env behavior.

Both `get_env` and `read_file` are the two draw kinds that can pull a secret
straight out of the live environment/filesystem — `redact.py`'s module
docstring is explicit that "there is no knob to keep a live secret on a
tape", and that promise is only as strong as its weakest channel.
`RecordingNondet` accepts an optional keyword-only `redact_fn: Callable[
[bytes], bytes] | None = None` (default `None`, byte-identical to before
this parameter existed) applied ONLY to the bytes about to be STORED —
`get_env`'s value half of the `"{flag}\0{name}\0{value}"` triple (never
`flag`/`name`, so the round-trip/name-assertion properties above are
unaffected) and `read_file`'s envelope (`size`/`sha256`/`content_b64` are
all recomputed over the *redacted* bytes, so the envelope stays internally
self-consistent — `sha256` always describes what `content_b64` actually
decodes to). The value/bytes handed back to the live caller are always the
real, unredacted ones — recording must never lie to the agent about what's
actually in the environment/on disk; only the tape's stored copy is
transformed, mirroring how header/secret-env redaction already treats HTTP
request/response bytes (`redact.py`). A draw redacted this way replays
deterministically like any other — `ReplayNondet` is completely unmodified —
but it replays AS the placeholder, never the live secret: once a secret
never survives onto the tape, replay structurally cannot hand it back,
exactly the same trade-off `redact.py` already documents for message
content. `nondet.py` deliberately takes a plain `Callable`, not `redact.py`'s
`Redactor` type, so this module stays a zero-internal-import leaf —
`recorder.py` is the one that owns both imports and wires
`redact_fn=redactor.apply_request` when a `Redactor` is in use (`None`
otherwise), reusing the exact same pipeline `tools.py`'s non-httpx JSON-RPC
seam already applies directly for the same reason.

**SDK-internal ids.** While ``uuid.uuid4`` is patched (``UuidPatch``), the SDK
draws one for each POST's idempotency key, a header that is never matched or
stored. A source with ``sdk_ids_excluded`` set leaves that one draw real and
unrecorded, so the log holds only the agent's own draws and does not depend on
how many an SDK version makes. ``Recorder`` marks such a tape
(``provenance["sdk_ids_excluded"]``); replay it with ``replay_nondet`` so both
sides agree. A tape without the marker has the SDK's ids mixed in with the
agent's: they cannot be told apart, so it can only be replayed through a uuid
patch that consumes them in step, and re-recording is the remedy for reading it
directly.

**Forks and evals.** A re-run that leaves the recording part-way (fork,
coalition fork, rebase, blame, tournament, eval) reads `BranchNondet`: the
recorded draws until the divergence point, fresh recorded ones after it, both
through `run_with_nondet`, the call `ReplayVerifier` makes too. Forks run in
server worker threads while `uuid.uuid4` is process-global, so their patch is
`scoped`: it answers only the context that installed it (asyncio tasks and
`asyncio.to_thread` inherit it, a raw `threading.Thread` does not).

**Which tapes replay patches.** ``ReplayNondet.covers_uuids`` is false for a
tape that never logged uuids (no marker, no uuid draw, not written by
``Recorder``), and the adapters then leave ``uuid4`` real. A module that did
``from uuid import uuid4`` is only reached if ``UuidPatch`` is given its package.

The SDK masks transport exceptions as `APIConnectionError`; `find_divergence`
unwraps `__cause__`/`__context__` to recover a `DivergenceError`.
"""

from __future__ import annotations

import base64
import contextvars
import datetime
import hashlib
import inspect
import itertools
import json
import os
import random
import stat
import sys
import threading
import uuid
from collections.abc import Callable, Mapping
from types import FrameType, ModuleType
from typing import Any, Protocol

from .errors import TraceforkError

__all__ = [
    "DEFAULT_MAX_READ_FILE_BYTES",
    "DivergenceError",
    "ReadFileNotRegularError",
    "ReadFileTooLargeError",
    "find_divergence",
    "NondetSource",
    "RecordingNondet",
    "ReplayNondet",
    "DriftingNondet",
    "SDK_IDS_PROVENANCE_KEY",
    "replay_nondet",
    "check_draw",
    "redact_draw",
    "UuidPatch",
    "BranchNondet",
    "takes_nondet",
    "run_with_nondet",
]


#: `Tape.provenance` key saying the SDK's idempotency-key uuids are not in `draws`.
SDK_IDS_PROVENANCE_KEY = "sdk_ids_excluded"

_REAL_UUID4 = uuid.uuid4

# `uuid.uuid4` is swapped by read-modify-write; forks run in worker threads.
_PATCH_LOCK = threading.RLock()
#: The `scoped` patches installed by the running context.
_SCOPE: contextvars.ContextVar[tuple[Any, ...]] = contextvars.ContextVar("uuid_scope", default=())


#: Default cap for `RecordingNondet.read_file` (256 KiB). `read_file` is
#: designed for small config/state files an agent reads mid-run, not bulk
#: blobs -- a file over this cap raises `ReadFileTooLargeError` rather than
#: being silently truncated.
DEFAULT_MAX_READ_FILE_BYTES: int = 256 * 1024


class DivergenceError(RuntimeError, TraceforkError):
    """Raised when a replay diverges from the recorded tape."""


class ReadFileTooLargeError(RuntimeError, TraceforkError):
    """Raised by `RecordingNondet.read_file` when the target file exceeds
    `max_read_file_bytes` -- raised BEFORE any read or draw append, so no
    partial/truncated draw ever lands on the tape."""


class ReadFileNotRegularError(RuntimeError, TraceforkError):
    """Raised by `RecordingNondet.read_file` for a FIFO, device or socket, which
    has no size to check and may never end."""


def _pack_env(name: str, value: str | None) -> str:
    """The stored form of an env draw. A non-UTF-8 name or value (POSIX bytes that
    Python holds as lone surrogates) cannot be hashed or saved as text, so it
    uses flag "2" and JSON, which escapes them losslessly."""
    packed = f"{'0' if value is None else '1'}\0{name}\0{value or ''}"
    try:
        packed.encode()
    except UnicodeEncodeError:
        return "2\0" + json.dumps([name, value])
    return packed


def _unpack_env(packed: str) -> tuple[str, str | None]:
    flag, rest = packed.split("\0", 1)
    if flag == "2":
        name, value = json.loads(rest)
        return name, value
    name, value = rest.split("\0", 1)
    return name, value if flag == "1" else None


def _file_envelope(path: str, data: bytes) -> str:
    """The stored form of a `read_file` draw."""
    return json.dumps(
        {
            "path": path,
            "size": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
            "content_b64": base64.b64encode(data).decode("ascii"),
        },
        sort_keys=True,
    )


def _redact_env(value: str, redact_fn: Callable[[bytes], bytes]) -> str:
    raw = value.encode("utf-8", "surrogateescape")
    return redact_fn(raw).decode("utf-8", "surrogateescape")


def check_draw(kind: str, value: str) -> None:
    """`ValueError`, `KeyError` or `TypeError` unless `(kind, value)` is a draw
    that replay can serve and a tape can save."""
    if not isinstance(value, str):
        raise TypeError("a draw value is text")
    value.encode("utf-8")
    if kind == "clock":
        datetime.datetime.fromisoformat(value)
    elif kind == "uuid":
        uuid.UUID(value)
    elif kind == "random":
        float.fromhex(value)
    elif kind == "env":
        name, found = _unpack_env(value)
        if not isinstance(name, str) or not isinstance(found, str | None):
            raise TypeError("an env draw is a name and a value")
    elif kind == "read_file":
        envelope = json.loads(value)
        data = base64.b64decode(envelope["content_b64"], validate=True)
        if _file_envelope(envelope["path"], data) != value:
            raise ValueError("inconsistent read_file draw")
    else:
        raise ValueError(f"unknown draw kind {kind!r}")


def redact_draw(kind: str, value: str, redact_fn: Callable[[bytes], bytes]) -> str:
    """A checked draw as `RecordingNondet(redact_fn=...)` would have stored it,
    for one that was recorded in a process without the redactor."""
    if kind == "env":
        name, found = _unpack_env(value)
        return value if found is None else _pack_env(name, _redact_env(found, redact_fn))
    if kind == "read_file":
        envelope = json.loads(value)
        data = base64.b64decode(envelope["content_b64"])
        return _file_envelope(envelope["path"], redact_fn(data))
    return value


def _open_nonblocking(path: str, flags: int) -> int:
    # Opening a FIFO without O_NONBLOCK waits for a writer. No effect on a file.
    return os.open(path, flags | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOCTTY", 0))


def find_divergence(exc: BaseException | None) -> DivergenceError | None:
    """Walk an exception's cause/context chain for a DivergenceError.

    The Anthropic SDK wraps any exception raised inside its httpx transport in
    `APIConnectionError`. This recovers the original `DivergenceError`."""
    seen: set[int] = set()
    cur = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, DivergenceError):
            return cur
        cur = cur.__cause__ or cur.__context__
    return None


class NondetSource(Protocol):
    def now_iso(self) -> str: ...
    def new_uuid_hex(self) -> str: ...
    def random_float(self) -> float: ...
    def get_env(self, name: str, default: str | None = None) -> str | None: ...
    def read_file(self, path: str) -> bytes: ...


class RecordingNondet:
    """Draws genuinely real values and logs each draw."""

    def __init__(
        self,
        *,
        max_read_file_bytes: int = DEFAULT_MAX_READ_FILE_BYTES,
        redact_fn: Callable[[bytes], bytes] | None = None,
        sdk_ids_excluded: bool = False,
    ) -> None:
        #: Read by `UuidPatch` (see the module docstring). Whoever sets it must
        #: also mark the tape with `SDK_IDS_PROVENANCE_KEY`, or replay misaligns.
        self.sdk_ids_excluded = sdk_ids_excluded
        # Capture the real datetime.now, uuid.uuid4, and random.random at init
        # time, before Recorder.__enter__ patches uuid.uuid4 (datetime and
        # random are not patched by Recorder; capturing them is harmless).
        self._real_now = datetime.datetime.now
        self._real_uuid4 = _current_uuid4()
        self._real_random = random.random
        self._max_read_file_bytes = max_read_file_bytes
        # Applied only to the bytes about to be STORED (get_env's value half,
        # read_file's envelope) -- never to what's handed back to the live
        # caller. See the module docstring.
        self._redact_fn = redact_fn
        self.draws: list[tuple[str, str]] = []

    def now_iso(self) -> str:
        v = self._real_now(datetime.UTC).isoformat()
        self.draws.append(("clock", v))
        return v

    def new_uuid_hex(self) -> str:
        v = self._real_uuid4().hex
        self.draws.append(("uuid", v))
        return v

    def random_float(self) -> float:
        v = self._real_random()
        # float.hex() is an exact, lossless hexadecimal representation that
        # round-trips via float.fromhex() with no precision loss — unlike
        # str(v)/repr(v), which can lose bits for some values.
        self.draws.append(("random", v.hex()))
        return v

    def get_env(self, name: str, default: str | None = None) -> str | None:
        v = os.environ.get(name, default)
        # NUL-joined "{flag}\0{name}\0{value}": a 1-byte set/unset flag lets
        # an unset (None) result round-trip distinctly from "", and carrying
        # `name` alongside lets ReplayNondet assert it's replaying the SAME
        # variable the tape recorded. POSIX env values can't contain a NUL
        # byte, so this is lossless and collision-free.
        # Redaction (if wired) only ever transforms the STORED value half --
        # never `flag`/`name`, so the round-trip/name-assertion properties
        # above are untouched. The value returned to the live caller (below)
        # is always the real one; only what lands in `draws` is redacted.
        stored_value = v
        if v is not None and self._redact_fn is not None:
            stored_value = _redact_env(v, self._redact_fn)
        self.draws.append(("env", _pack_env(name, stored_value)))
        return v

    def read_file(self, path: str) -> bytes:
        # Pre-check the size BEFORE any read or draw append -- a file over
        # cap raises immediately, with no partial/truncated draw ever landing
        # on the tape.
        cap = self._max_read_file_bytes
        with open(path, "rb", opener=_open_nonblocking) as f:
            info = os.fstat(f.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise ReadFileNotRegularError(f"read_file: {path!r} is not a regular file")
            size = info.st_size
            data = b""
            if size <= cap:
                # The reported size can be stale (a growing file) or 0 (/proc).
                data = f.read(cap + 1)
                size = len(data)
        if size > cap:
            raise ReadFileTooLargeError(
                f"read_file: {path!r} is at least {size} bytes, exceeding the "
                f"{cap}-byte cap -- refusing to record a partial/truncated draw"
            )
        # Redaction (if wired) only ever transforms the STORED envelope --
        # size/sha256/content_b64 are recomputed over the redacted bytes so
        # the envelope stays internally self-consistent (sha256 always
        # describes what content_b64 actually decodes to). The bytes
        # returned to the live caller (below) are always the real ones.
        stored_data = data if self._redact_fn is None else self._redact_fn(data)
        envelope = _file_envelope(path, stored_data)
        self.draws.append(("read_file", envelope))
        return data


class ReplayNondet:
    """Serves recorded draws back in order; errors on kind/order mismatch.

    ``sdk_ids_excluded`` must match how the draws were recorded; use
    ``replay_nondet`` to set it from a tape's provenance."""

    def __init__(
        self,
        draws: list[tuple[str, str]],
        *,
        sdk_ids_excluded: bool = False,
        recorder_tape: bool = False,
    ) -> None:
        self.sdk_ids_excluded = sdk_ids_excluded
        self._recorder_tape = recorder_tape
        self._draws = list(draws)
        self._i = 0

    def _next(self, kind: str) -> str:
        if self._i >= len(self._draws):
            raise DivergenceError(
                f"replay asked for a {kind!r} draw but the tape is exhausted "
                f"(consumed {self._i}/{len(self._draws)})"
            )
        rec_kind, value = self._draws[self._i]
        if rec_kind != kind:
            raise DivergenceError(
                f"draw #{self._i}: replay asked for {kind!r}, tape has {rec_kind!r}"
            )
        self._i += 1
        return value

    def now_iso(self) -> str:
        return self._next("clock")

    def new_uuid_hex(self) -> str:
        return self._next("uuid")

    def random_float(self) -> float:
        return float.fromhex(self._next("random"))

    def get_env(self, name: str, default: str | None = None) -> str | None:
        packed = self._next("env")
        rec_name, value = _unpack_env(packed)
        if rec_name != name:
            raise DivergenceError(
                f"draw #{self._i - 1}: replay asked for env var {name!r}, "
                f"tape recorded {rec_name!r}"
            )
        return value

    def read_file(self, path: str) -> bytes:
        packed = self._next("read_file")
        envelope = json.loads(packed)
        if envelope["path"] != path:
            raise DivergenceError(
                f"draw #{self._i - 1}: replay asked to read_file {path!r}, "
                f"tape recorded {envelope['path']!r}"
            )
        return base64.b64decode(envelope["content_b64"])

    def fully_consumed(self) -> bool:
        return self._i == len(self._draws)

    @property
    def covers_uuids(self) -> bool:
        """Whether the recording logged ``uuid4`` calls, so replay must patch
        them even if it logged none. ``False`` for a tape that never did."""
        return (
            self.sdk_ids_excluded
            or self._recorder_tape
            or any(kind == "uuid" for kind, _ in self._draws)
        )


def replay_nondet(draws: list[tuple[str, str]], provenance: Mapping[str, str]) -> ReplayNondet:
    """The `ReplayNondet` for a tape's `draws`, configured from its `provenance`."""
    return ReplayNondet(
        draws,
        sdk_ids_excluded=provenance.get(SDK_IDS_PROVENANCE_KEY) == "true",
        # `Recorder` always logged uuids, including before the SDK-id marker.
        recorder_tape=provenance.get("nondet_mode") == "recording",
    )


#: The installed patches, oldest first. `uuid.uuid4` is one dispatcher over this
#: list, not a chain of wrappers, so a restored patch leaves nothing behind.
_ACTIVE: tuple[UuidPatch, ...] = ()
_INSTALLS = itertools.count()
#: A draw made on behalf of the patch numbered n may only reach patches below n.
_BELOW: contextvars.ContextVar[int] = contextvars.ContextVar("uuid_below", default=sys.maxsize)
#: module -> the `uuid4` it held before the first patch rebound it
_REBOUND: dict[ModuleType, Callable[[], uuid.UUID]] = {}


def _dispatcher(base: Callable[[], uuid.UUID]) -> Callable[[], uuid.UUID]:
    """The newest patch that applies handles the draw, else `base` does."""

    def _patched_uuid4() -> uuid.UUID:
        below = _BELOW.get()
        for patch in reversed(_ACTIVE):
            nondet = patch._nondet
            if nondet is None or patch._number >= below:
                continue
            if patch._scoped and patch not in _SCOPE.get():
                continue
            if getattr(nondet, "sdk_ids_excluded", False) and _is_sdk_idempotency_key(
                _caller_frame()
            ):
                continue
            return uuid.UUID(nondet.new_uuid_hex())
        return base()

    _patched_uuid4._tracefork = (_patched_uuid4, base)  # type: ignore[attr-defined]
    return _patched_uuid4


def _dispatcher_base(fn: Any) -> Callable[[], uuid.UUID] | None:
    """What our dispatcher `fn` stands in for, or `None` if `fn` is not ours. The
    mark names its owner: a mock has every attribute, and `functools.wraps`
    copies ours onto the host's own wrapper."""
    mark = getattr(fn, "_tracefork", None)
    return mark[1] if type(mark) is tuple and mark[0] is fn else None


def _current_uuid4() -> Callable[[], uuid.UUID]:
    """`uuid.uuid4` as a source captures it: whatever it draws through this stops
    at the patches installed by now, so a nested recorder also logs to the outer
    one and never to itself."""
    fn = uuid.uuid4
    if fn is _REAL_UUID4:
        return fn
    number = next(_INSTALLS)

    def _captured_uuid4() -> uuid.UUID:
        token = _BELOW.set(min(_BELOW.get(), number))
        try:
            return fn()
        finally:
            _BELOW.reset(token)

    return _captured_uuid4


def _caller_frame() -> FrameType:
    """The nearest frame outside this module, past any nested draw."""
    frame = sys._getframe(1)
    while frame.f_globals is globals() and frame.f_back is not None:
        frame = frame.f_back
    return frame


def _is_sdk_idempotency_key(frame: FrameType) -> bool:
    """Whether `frame` is the SDK's idempotency-key helper (the Anthropic and
    OpenAI SDKs share its shape). Its other `uuid4` calls stay recorded."""
    return frame.f_code.co_name == "_idempotency_key" and str(
        frame.f_globals.get("__name__", "")
    ).endswith("._base_client")


class UuidPatch:
    """Route ``uuid.uuid4`` through a ``NondetSource`` until ``restore``.

    Agents and frameworks call ``uuid.uuid4()`` directly (run ids, message ids)
    and never read a ``NondetSource``; record and replay both need those draws
    on the tape or request bytes diverge. A no-op until ``install``, and always
    reversible, in any order: the newest installed patch handles a draw, and
    restoring the last one puts back the function the first one replaced.

    ``packages`` names packages whose loaded modules did ``from uuid import
    uuid4``; their reference is rebound too. ``nondet=None`` only rebinds them,
    to whatever ``uuid.uuid4`` already is.
    """

    def __init__(
        self,
        nondet: NondetSource | None,
        *,
        packages: tuple[str, ...] = (),
        scoped: bool = False,
    ) -> None:
        self._nondet = nondet
        self._scoped = scoped
        self._packages = packages
        self._number = -1
        self._rebound: list[ModuleType] = []

    @staticmethod
    def logging_to(draws: list[tuple[str, str]]) -> bool:
        """Whether an installed patch already logs ``uuid4`` calls to ``draws``."""
        return any(getattr(patch._nondet, "draws", None) is draws for patch in _ACTIVE)

    def install(self) -> None:
        with _PATCH_LOCK:
            self._install()

    def _install(self) -> None:
        global _ACTIVE
        if self in _ACTIVE:
            return
        if self._scoped:
            _SCOPE.set((*_SCOPE.get(), self))
        self._number = next(_INSTALLS)
        _ACTIVE = (*_ACTIVE, self)
        if self._nondet is not None and _dispatcher_base(uuid.uuid4) is None:
            uuid.uuid4 = _dispatcher(uuid.uuid4)

        if not self._packages:
            return
        target = uuid.uuid4
        prefixes = tuple(f"{name}." for name in self._packages)
        for name, module in list(sys.modules.items()):
            if not f"{name}.".startswith(prefixes):
                continue
            current = getattr(module, "__dict__", {}).get("uuid4")
            if current is not None and (
                current is target or current is _REAL_UUID4 or _dispatcher_base(current)
            ):
                _REBOUND.setdefault(module, current)
                self._rebound.append(module)
                module.__dict__["uuid4"] = target

    def restore(self) -> None:
        with _PATCH_LOCK:
            self._restore()

    def _restore(self) -> None:
        global _ACTIVE
        if self not in _ACTIVE:
            return
        _ACTIVE = tuple(patch for patch in _ACTIVE if patch is not self)
        if self._scoped:
            _SCOPE.set(tuple(patch for patch in _SCOPE.get() if patch is not self))
        for module in self._rebound:
            if any(module in patch._rebound for patch in _ACTIVE):
                continue
            original = _REBOUND.pop(module, None)
            current = module.__dict__.get("uuid4")
            if original is not None and _dispatcher_base(current):
                module.__dict__["uuid4"] = original
        self._rebound = []
        if all(patch._nondet is None for patch in _ACTIVE):
            uuid.uuid4 = _dispatcher_base(uuid.uuid4) or uuid.uuid4


class DriftingNondet(RecordingNondet):
    """Negative control: draws fresh real values during replay, forcing divergence."""


class BranchNondet:
    """A branch's draws: the parent's recorded ones until `diverged()`, then
    fresh ones, logged to `draws`.

    Before the divergence, asking for more draws than were recorded, or for a
    different kind, env name or path, raises `DivergenceError`. Asking for
    fewer cannot be detected: a tape does not say which request a draw belongs
    to. `prefix_draws` is how many recorded draws were served.

    `reuse` (a rebase) holds an older branch's draws, served after the
    divergence until one no longer fits. `reuse_has_prefix` says they start
    with the prefix draws (a step-0 branch), which are skipped. A redacted
    draw is reused as its placeholder, as replay serves it.

    `lenient` (evals, whose agent may be a changed version) serves a fresh value
    where a recorded prefix draw does not fit; the request check still decides
    whether the prefix was rebuilt.

    Build it before installing any patch or guard: the real functions are
    captured here.
    """

    def __init__(
        self,
        recorded: list[tuple[str, str]],
        provenance: Mapping[str, str],
        *,
        diverged: Callable[[], bool],
        redact_fn: Callable[[bytes], bytes] | None = None,
        reuse: list[tuple[str, str]] | None = None,
        reuse_has_prefix: bool = False,
        lenient: bool = False,
    ) -> None:
        self._lenient = lenient
        self._recorded = replay_nondet(recorded, provenance)
        self.sdk_ids_excluded = self._recorded.sdk_ids_excluded
        self._fresh = RecordingNondet(redact_fn=redact_fn, sdk_ids_excluded=self.sdk_ids_excluded)
        self.draws = self._fresh.draws
        self._diverged = diverged
        self._reuse = ReplayNondet(reuse) if reuse else None
        self._skip_reused_prefix = reuse_has_prefix

    @property
    def prefix_draws(self) -> int:
        """How many recorded draws were served."""
        return self._recorded._i

    def _draw[T](self, call: Callable[[NondetSource], T]) -> T:
        if not self._diverged():
            try:
                return call(self._recorded)
            except DivergenceError:
                if not self._lenient:
                    raise
                return call(self._fresh)
        if self._reuse is not None:
            if self._skip_reused_prefix:
                self._skip_reused_prefix = False
                self._reuse._i = self.prefix_draws
            i = self._reuse._i
            try:
                value = call(self._reuse)
            except DivergenceError:
                self._reuse = None
            else:
                self.draws.append(self._reuse._draws[i])
                return value
        return call(self._fresh)

    def now_iso(self) -> str:
        return self._draw(lambda s: s.now_iso())

    def new_uuid_hex(self) -> str:
        if not self._recorded._draws and not self._diverged():
            return self._fresh._real_uuid4().hex  # replay leaves `uuid4` real here too
        return self._draw(lambda s: s.new_uuid_hex())

    def random_float(self) -> float:
        return self._draw(lambda s: s.random_float())

    def get_env(self, name: str, default: str | None = None) -> str | None:
        return self._draw(lambda s: s.get_env(name, default))

    def read_file(self, path: str) -> bytes:
        return self._draw(lambda s: s.read_file(path))


def takes_nondet(agent_fn: Callable[..., Any], *, marked: bool) -> bool:
    """Whether to pass `nondet=` to `agent_fn`. An optional `nondet` is only
    filled for a tape whose draws are known to be the agent's own."""
    try:
        param = inspect.signature(agent_fn).parameters.get("nondet")
    except (TypeError, ValueError):
        return False
    if param is None or param.kind not in (param.POSITIONAL_OR_KEYWORD, param.KEYWORD_ONLY):
        return False
    return marked or param.default is param.empty


def run_with_nondet(
    agent_fn: Callable[..., Any],
    *args: Any,
    nondet: ReplayNondet | BranchNondet,
    patch_uuid: bool,
    scoped: bool = False,
) -> Any:
    """Call `agent_fn` with `nondet` available: as an argument if it takes one,
    and behind `uuid.uuid4` if `patch_uuid`."""
    patch = UuidPatch(nondet, scoped=scoped) if patch_uuid else None
    if patch is not None:
        patch.install()
    try:
        if takes_nondet(agent_fn, marked=nondet.sdk_ids_excluded):
            return agent_fn(*args, nondet=nondet)
        return agent_fn(*args)
    finally:
        if patch is not None:
            patch.restore()
