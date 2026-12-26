"""Opt-in runtime boundary guard for record mode.

`Recorder`/`AsyncRecorder` already virtualize clock/id/random draws through
`NondetSource` (see `nondet.py`) — but nothing stops an agent from bypassing
that seam and reading `random`/the clock directly, or forking work onto a
thread/subprocess (outside the declared single-process determinism boundary;
see `CLAUDE.md`). Today that mistake produces a tape that *looks* fine and
only reveals itself as a mysterious replay divergence later. `BoundaryGuard`
makes it fail loudly, at record time, instead.

**Scope (don't overstate).** This is a best-effort diagnostic, not a sandbox:
    * `threading.Thread.start` and `subprocess.Popen.__init__` are patched to
      hard-error unconditionally — nothing in tracefork's own recording path
      spawns either (verified empirically against the Anthropic SDK + httpx2
      using tracefork's synthetic/recording transports).
    * `random.random` is patched to hard-error — the module-level entry point
      is a plain reassignable function (unlike `datetime.datetime.now`, see
      below), so it can be intercepted exactly like `uuid.uuid4` is.
    * `time.sleep` is patched to hard-error unconditionally (sync and async
      alike), as a practical proxy for "direct timing-dependent waits" —
      verified to never fire from tracefork's own recording path (asyncio
      itself waits via its selector, never `time.sleep`).
    * `time.monotonic` is patched to hard-error, but the patch checks
      DYNAMICALLY, on every call, whether a live asyncio event loop is
      running *at that moment* (`asyncio.get_running_loop()`, cheap) and lets
      the call through unpatched when one is — see the `threading.Thread.
      start` note below for why: asyncio's own scheduling calls
      `time.monotonic()` unconditionally on every iteration it must genuinely
      wait, so guarding it while a loop runs would false-positive on any real
      async work, not just direct agent misuse. Per-call (not a one-time
      decision at `__enter__`) so this correctly covers a loop that starts
      *after* the guard is already active too (e.g. a sync `agent_fn` — under
      `Recorder`, or `fork.py`'s `agent_fn(client)` — that spins up its own
      `asyncio.run(...)` internally). Outside any loop, `time.monotonic`
      stays fully guarded, unchanged.
    * `datetime.datetime.now()` is deliberately **not** patched — same reason
      `Recorder` doesn't patch it (`recorder.py`'s module docstring): it's a
      classmethod on an immutable C type, and swapping `datetime.datetime`
      for a subclass breaks the Anthropic SDK's lazy pydantic schema builder.
    * `time.time()` is deliberately **not** patched: httpx2's cookie-jar
      machinery (`http.cookiejar.extract_cookies`, invoked on every response,
      even when no cookies are set) calls `time.time()` unconditionally, so
      guarding it would fail on every single recorded exchange regardless of
      what the agent does — a false-positive, not a real signal.
    * `subprocess.Popen` pre-warm: `BoundaryGuard.__enter__` forces the
      Anthropic SDK's `functools.lru_cache`d `platform_headers()` to run once
      before the guard goes live (best-effort; failures are swallowed).
      Historically this mattered because an uncached call shelled out
      (`uname -p`, `file -b <python>`) to build the `X-Stainless-OS` header;
      the installed/locked `anthropic` 1.x no longer does that (its
      `get_platform()` uses `platform.system()`/`.machine()`/`.release()`
      exclusively — see that function's own source comment) so this pre-warm
      is dead weight against 1.x specifically, but it is cheap, harmless, and
      still real insurance against the declared `anthropic>=1.0,<2` range's
      *other* versions, so it stays.
    * `threading.Thread.start` has a real, current wrinkle under
      `AsyncRecorder`: anthropic 1.x's **async** client resolves its
      `X-Stainless-OS` platform once per instance via
      `AsyncAPIClient.request()`'s `self._platform = await
      asyncify(get_platform)()` — an `asyncio.to_thread` offload — on that
      instance's FIRST request. Unlike `platform_headers()` this is **not**
      an `lru_cache` — it is per-`AsyncAnthropic`-instance state (`.copy()`,
      used to route a client through tracefork's transport per
      `recorder.py`, resets it to `None` on the copy). The PRIMARY fix
      (`warm_anthropic_async_client_platform`) directly pre-resolves
      `self._platform` on the actual client instance before the guard
      activates, so the SDK never calls `asyncify(get_platform)()` — and so
      never spawns a thread — at all during the guarded window. A
      SECONDARY, narrower fallback (`warm_anthropic_async_platform_
      resolution`) pre-warms the asyncio default *executor* itself (one
      throwaway `asyncio.to_thread` call) so that if the primary fix ever
      misses (SDK internals moved) or something else offloads to a thread
      during the guarded window, at least a cold `ThreadPoolExecutor`'s
      `Thread.start()` is avoided by reusing an already-idle worker. Only
      relevant to `AsyncRecorder` (the sync `Recorder`/`BoundaryGuard` alone
      never awaits anything); `AsyncRecorder.__aenter__` applies both before
      entering the guard whenever the guard is enabled.

      This SDK call is also *why* `time.monotonic` above is conditionally
      skipped rather than merely pre-warmed like `Thread.start`: even with
      BOTH fixes above applied, the coroutine still genuinely suspends while
      waiting for the (now-reused) worker thread to signal completion — a
      real cross-thread wait, thread-pre-warming or not — and asyncio's
      OWN scheduling turns that suspend into at least one more
      `BaseEventLoop._run_once` iteration, which calls `time.monotonic()`
      unconditionally. Verified empirically that this is not specific to
      platform resolution: ANY genuinely-suspending async transport (a real
      network call, or even a bare `await asyncio.sleep(...)`) trips it the
      same way — confirming `time.monotonic` cannot be enforced while any
      event loop is genuinely running, hence the dynamic per-call skip above
      rather than a narrower, call-site-specific workaround.

OPT-IN, default OFF everywhere in tracefork: nothing constructs or enters a
`BoundaryGuard` unless a caller explicitly asks for it (`Recorder(...,
boundary_guard=True)` or `TraceforkConfig(boundary_guard=True)`).

**ConfinementSpec-lite.** A second, independently opt-in layer: pass
`confinement=ConfinementSpec(writable_roots=..., allowed_hosts=...)` to limit
filesystem writes and network egress for the guard's active window — the
tail-record phase of a fork, in the intended use (see `fork.py`'s
`confinement=` kwarg). Capabilities are declared as DATA (`ConfinementSpec` is
a frozen dataclass) and verified independently at this boundary, never derived
from the agent's own tool-call arguments (the confused-deputy hole).

The seam is a `sys.addaudithook` hook, not patched names: `pathlib` calls
`io.open`, and a module may hold an `open`/`os.open` reference taken before
the guard was entered, but CPython raises the audit event whichever name was
used. What that costs:

* An audit hook can never be removed. It is installed once per process, on the
  first confined entry, and does nothing while no confinement is active.
  `confinement=None` never installs it and patches nothing extra.
* A hook installed earlier may silently veto a new one, so entry probes for
  ours and raises `BoundaryViolationError` if it is not live (fail closed).

A few patches remain, all restored on exit: `socket.socket.connect` (so a
denied host is rejected before any other replacement of that method runs),
`os.open` (its audit event omits `dir_fd`), `socket.getaddrinfo` (to learn the
addresses of a declared name), `sqlite3.connect` (its audit event omits
`uri`), `_posixsubprocess.fork_exec` (`multiprocessing`'s 'spawn' and
'forkserver' call it and it raises no audit event), the functions that create
or run code in a subinterpreter (hooks are per interpreter, and only 3.12
audits creation), and `sys.dont_write_bytecode` (a lazy import would otherwise
be denied while writing its `.pyc`).
A module first imported during a window may keep one of the patched functions
(`from time import sleep`); once no guard is active (for the confinement ones,
no confinement) it just calls the original.

**Writes.** Denied outside `writable_roots`: `open()` by any route in a
writing mode or with `O_WRONLY`/`O_RDWR`/`O_CREAT`/`O_TRUNC`; remove, rmdir,
mkdir, rename, symlink, link (both ends), truncate, chmod, chown, utime,
chflags and extended-attribute changes (`shutil` and `tempfile` go through
these); binding an AF_UNIX socket to a path; and `sqlite3.connect()` unless it
is in memory or a `file:` URI whose every `mode` is `ro` or `memory`. Removing
or renaming a symlink acts on the link, opening it follows it. A metadata
change or hard link does not say whether it follows a final symlink, so both
the link and its target must be inside. One made through a descriptor is
checked against the file's current path, and denied if it has none. A
`file:` name passed without `uri=True`, or through a reference to `connect`
taken before the guard, must also pass as a literal filename. A root is matched
by path or by the device/inode captured on entry, which accepts other spellings
on a case-insensitive filesystem. Reads are never restricted. Launching a
process (`os.system`, fork, exec, spawn, `subprocess`, `multiprocessing`) or
using a subinterpreter raises `BoundaryViolationError`, since either would be
unconfined.

**Hosts.** `connect`, `connect_ex`, `sendto` and `sendmsg` accept a declared
host, or an address the resolver returned for a declared name during this
window — never an arbitrary address. When every declared host is a name,
looking up an undeclared name is denied before DNS. `gethostbyaddr` and
`getnameinfo` always require such a host or address, loopback, or this
machine's own name.

**Limits (this is not an OS sandbox).**

* Code that wants to escape can: `ctypes`, C extensions (including `dbm`'s C
  backends), a `fork_exec` reference taken before the guard, or editing this
  module's state.
* Not checked: `os.mkfifo`, `os.mknod`, POSIX shared memory, `fcntl`/`ioctl`,
  SQLite `ATTACH` and `VACUUM INTO`, the sidecar files SQLite may create beside
  a database opened read-only, writes through descriptors and connections
  opened before the guard, work sent to worker processes started before it,
  hard links that already exist inside a root, and an `os.open` reference taken
  before the guard and then used with `dir_fd` (it is checked against the
  working directory instead). Path checks are check-then-use, so a concurrent
  change can race them.
* DNS is trusted: a hostile answer or a shared CDN address is allowed. When an
  IP address is declared, any name may be looked up with `getaddrinfo` or
  `gethostbyname`. Ports are not restricted, and a proxy must itself be
  declared.
* An address resolved before the guard, through a `getaddrinfo` reference
  taken earlier, or with `gethostbyname` is denied; declare the IP.
  Connecting by name from asyncio needs a resolver thread, which this guard
  already blocks; use an IP or the sync client.
* The guard is process-wide, so other threads are confined during the window.
* `/dev/null` is a write like any other; declare it as a writable root.

For confinement the kernel enforces, see `sandbox.py`: it runs the agent in a
child process under Seatbelt or Landlock plus seccomp, with this guard inside it.
"""

from __future__ import annotations

import asyncio as _asyncio_module
import contextlib
import importlib as _importlib_module
import ipaddress as _ipaddress_module
import os as _os_module
import random as _random_module

# Imported eagerly: `shutil` decides at import time, from the identity of
# `os.open`, whether its symlink-safe `rmtree` is available, so it must never be
# first imported while the confinement wrapper is installed.
import shutil as _shutil_module  # noqa: F401
import socket as _socket_module
import sqlite3 as _sqlite3_module
import subprocess as _subprocess_module
import sys
import threading as _threading_module
import time as _time_module
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NoReturn
from urllib.parse import unquote, unquote_to_bytes

from .errors import TraceforkError

if sys.platform == "darwin":
    import fcntl as _fcntl_module

__all__ = [
    "BoundaryViolationError",
    "ConfinementViolationError",
    "ConfinementSpec",
    "BoundaryGuard",
    "warm_anthropic_async_client_platform",
    "warm_anthropic_async_platform_resolution",
]


class BoundaryViolationError(RuntimeError, TraceforkError):
    """Raised when guarded code performs an operation that bypasses
    `NondetSource` (thread/subprocess spawn, or a direct `random`/clock read)
    while a `BoundaryGuard` is active."""


class ConfinementViolationError(BoundaryViolationError):
    """Raised when guarded code changes the filesystem outside the declared
    `ConfinementSpec.writable_roots`, or looks up or sends to a host outside
    `ConfinementSpec.allowed_hosts`, while a `BoundaryGuard`
    with an active `confinement=` spec is entered. Subclasses
    `BoundaryViolationError` so existing `pytest.raises(BoundaryViolationError,
    ...)` call sites keep matching.

    Since tracefork-bge.72, both raise sites (`_Confinement._deny_write` and
    `_Confinement._deny_host`, below) additionally set optional structured
    attributes (passed as keyword-only constructor arguments) -- `violation_kind`
    (`"write"`/`"connect"`),
    `attempted` (the denied path/host), and whichever of
    `declared_writable_roots`/`declared_allowed_hosts` applies -- so a caller
    (see `confinement_diagnostics.py`) can build a typed diagnostic from the
    exception's own attributes instead of parsing `str(error)`. All four
    default to `None`, so `raise ConfinementViolationError("msg")` (the
    pre-bge.72 single-message-arg shape) is unaffected and every existing
    `pytest.raises(ConfinementViolationError, match=...)` call site keeps
    matching on the unchanged message text."""

    def __init__(
        self,
        message: str,
        *,
        violation_kind: str | None = None,
        attempted: str | None = None,
        declared_writable_roots: tuple[str, ...] | None = None,
        declared_allowed_hosts: tuple[str, ...] | None = None,
    ) -> None:
        super().__init__(message)
        self.violation_kind = violation_kind
        self.attempted = attempted
        self.declared_writable_roots = declared_writable_roots
        self.declared_allowed_hosts = declared_allowed_hosts


@dataclass(frozen=True)
class ConfinementSpec:
    """Declares the exact filesystem-write and network-egress surface a
    confined run may touch.

    `writable_roots` — absolute (or cwd-relative) paths, resolved on entry; a
    write or other filesystem change is allowed only when it falls under one
    of these. Reads are never restricted.

    `allowed_hosts` — hostnames or IP addresses the guarded code may connect
    or send to (AF_UNIX socket paths are compared verbatim); anything else is
    rejected before the underlying syscall runs. See the module docstring for
    how names are matched to addresses and for the DNS limits.

    Both default to empty tuples, i.e. "no writes anywhere, no egress
    anywhere" — the caller must explicitly declare a surface, matching the
    "declare capabilities as data, verify independently" principle this spec
    exists to enforce (see module docstring)."""

    writable_roots: tuple[str, ...] = ()
    allowed_hosts: tuple[str, ...] = ()


def _is_write_mode(mode: str) -> bool:
    """True for any `open()` mode that can mutate the file (`w`/`a`/`x`, or
    `+` for read+write like `r+`); false for pure-read modes (`r`, `rb`,
    `rt`, ...)."""
    return any(flag in mode for flag in ("w", "a", "x", "+"))


_WRITE_FLAGS = _os_module.O_WRONLY | _os_module.O_RDWR | _os_module.O_CREAT | _os_module.O_TRUNC

# Which paths an event acts on: the target of a final symlink, the link itself,
# or (when the event does not say which) both.
_TARGET = (True,)
_ENTRY = (False,)
_EITHER = (True, False)

# audit event -> ((path arg, dir_fd arg or None, which of the above), ...).
# rename needs both ends (the source is removed). link needs its source too: a
# hard link inside a root to an outside file would make that file writable.
_PATH_EVENTS: dict[str, tuple[tuple[int, int | None, tuple[bool, ...]], ...]] = {
    "os.remove": ((0, 1, _ENTRY),),
    "os.rmdir": ((0, 1, _ENTRY),),
    "os.mkdir": ((0, 2, _ENTRY),),
    "os.rename": ((0, 2, _ENTRY), (1, 3, _ENTRY)),
    "os.symlink": ((1, 2, _ENTRY),),
    "os.link": ((0, 2, _EITHER), (1, 3, _ENTRY)),
    "os.truncate": ((0, None, _TARGET),),
    "os.chmod": ((0, 2, _EITHER),),
    "os.chown": ((0, 3, _EITHER),),
    "os.utime": ((0, 3, _EITHER),),
    "os.chflags": ((0, None, _EITHER),),
    "os.setxattr": ((0, None, _EITHER),),
    "os.removexattr": ((0, None, _EITHER),),
}
_HOST_EVENTS = frozenset({"socket.connect", "socket.sendto", "socket.sendmsg"})
_LOOKUP_EVENTS = frozenset({"socket.getaddrinfo", "socket.gethostbyname"})
_REVERSE_EVENTS = frozenset({"socket.gethostbyaddr", "socket.getnameinfo"})
_PROCESS_EVENTS = frozenset(
    {
        "os.system",
        "os.fork",
        "os.forkpty",
        "os.exec",
        "os.posix_spawn",
        "os.spawn",
        "os.startfile",
        "os.startfile/2",
        "_winapi.CreateProcess",
        "subprocess.Popen",
    }
)


def _deny_process(op: str) -> NoReturn:
    raise BoundaryViolationError(
        f"{op}() called while BoundaryGuard confinement is active: a "
        "child process would run outside the declared ConfinementSpec."
    )


def _guarded_fork_exec(*_a: Any, **_kw: Any) -> NoReturn:
    _deny_process("_posixsubprocess.fork_exec")


def _guarded_subinterpreter(*_a: Any, **_kw: Any) -> NoReturn:
    raise BoundaryViolationError(
        "subinterpreter use while BoundaryGuard confinement is active: audit hooks "
        "are per interpreter, so code there would run outside the declared "
        "ConfinementSpec."
    )


def _while_active(active: list[Any], guarded: Any, original: Any) -> Any:
    """`guarded` while `active` is non-empty, else `original`: a module may keep
    a patched name (`from time import sleep`) long after the guard exited."""

    def wrapper(*args: Any, **kwargs: Any) -> Any:
        return (guarded if active else original)(*args, **kwargs)

    return wrapper


def _find_launchers() -> tuple[tuple[Any, str, Any], ...]:
    """`(module, name, replacement)` for each way out of this interpreter that no
    audit event covers. Which modules exist depends on platform and version."""
    wanted = [("_posixsubprocess", "fork_exec", _guarded_fork_exec)]
    for module in ("_interpreters", "_xxsubinterpreters"):
        for name in ("create", "exec", "run_string", "run_func", "call"):
            wanted.append((module, name, _guarded_subinterpreter))
    found = []
    for module_name, name, replacement in wanted:
        try:
            loaded = _importlib_module.import_module(module_name)
        except ImportError:
            continue
        if hasattr(loaded, name):
            found.append((loaded, name, replacement))
    return tuple(found)


_LAUNCHERS = _find_launchers()

# The database that `sqlite3.connect(..., uri=True)` is opening on this thread:
# the "sqlite3.connect" audit event does not carry the `uri` flag.
_sqlite_uri_call = _threading_module.local()


def _sqlite_uri_target(raw: str) -> str | None:
    """The file a `file:` URI can write to, split as SQLite's own parser does:
    `None` if it can write nothing. `ValueError` if that cannot be told."""
    if "%00" in raw or any(ord(char) < 32 or ord(char) == 127 for char in raw):
        raise ValueError("control character in URI")
    path, _, query = raw[len("file:") :].partition("#")[0].partition("?")
    if path.startswith("//"):
        authority, slash, rest = path[2:].partition("/")
        if authority not in ("", "localhost"):
            raise ValueError("URI authority")
        path = slash + rest
    modes = [
        unquote(value)
        for key, _, value in (parameter.partition("=") for parameter in query.split("&"))
        if unquote(key) == "mode"
    ]
    # SQLite applies every `mode`; all of them must be read-only.
    if modes and all(mode in ("ro", "memory") for mode in modes):
        return None
    return _os_module.fsdecode(unquote_to_bytes(path))


def _is_write_flags(flags: Any) -> bool:
    return isinstance(flags, int) and bool(flags & _WRITE_FLAGS)


def _fd_path(fd: int) -> str:
    """Path of an open descriptor; `OSError` when it has none."""
    try:
        if sys.platform == "darwin":
            raw = _fcntl_module.fcntl(fd, _fcntl_module.F_GETPATH, bytes(1024))
            path = _os_module.fsdecode(raw.split(b"\0", 1)[0])
        else:
            path = _os_module.readlink(f"/proc/self/fd/{fd}")
    except (ValueError, OverflowError) as exc:
        raise OSError(f"no path for descriptor {fd}") from exc
    if not _os_module.path.isabs(path):  # a pipe or socket
        raise OSError(f"no path for descriptor {fd}")
    return path


def _is_ip_literal(host: str) -> bool:
    try:
        _ipaddress_module.ip_address(host)
    except ValueError:
        return False
    return True


def _normalize_host(host: Any) -> str | None:
    if isinstance(host, (bytes, bytearray)):
        host = bytes(host).decode("ascii", "replace")
    if not isinstance(host, str):
        return None
    name = str(host).lower().rstrip(".")
    try:
        ip = _ipaddress_module.ip_address(name)
    except ValueError:
        return name
    if isinstance(ip, _ipaddress_module.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return str(ip)


class _Confinement:
    """The live checks for one entered `ConfinementSpec`."""

    def __init__(self, spec: ConfinementSpec) -> None:
        self._spec = spec
        # Identity is captured now, so a root later swapped for a symlink does
        # not move the allowlist. It also matches case-insensitive spellings.
        self._roots: list[tuple[Path, tuple[int, int] | None]] = []
        # As declared, for a root that is itself reached through a symlink.
        self._root_names = {_os_module.path.abspath(root) for root in spec.writable_roots}
        for root in spec.writable_roots:
            path = Path(root).resolve()
            try:
                st = _os_module.lstat(path)
            except OSError:
                self._roots.append((path, None))
            else:
                self._roots.append((path, (st.st_dev, st.st_ino)))
        self._hosts = {_normalize_host(host) for host in spec.allowed_hosts}
        # A caller who lists addresses may still connect by name, so lookups are
        # denied up front only when every declared host is a name.
        self._names_only = not any(host and _is_ip_literal(host) for host in self._hosts)
        self._own_name = _normalize_host(_socket_module.gethostname())
        # IPs the resolver returned for an allowed name during this window.
        self._resolved_ips: set[str | None] = set()

    def _is_inside(self, target: Path) -> bool:
        if any(target.is_relative_to(root) for root, _ in self._roots):
            return True
        identities = {identity for _, identity in self._roots if identity is not None}
        for path in (target, *target.parents):
            try:
                st = _os_module.lstat(path)
            except OSError:
                continue
            if (st.st_dev, st.st_ino) in identities:
                return True
        return False

    def _is_root_name(self, path: Any) -> bool:
        if isinstance(path, int):
            return False
        return _os_module.path.abspath(_os_module.fsdecode(path)) in self._root_names

    def check_path(self, op: str, path: Any, dir_fd: Any = None, *, follow: bool = True) -> None:
        if isinstance(path, int):  # acts on whatever the descriptor refers to
            try:
                path, follow = _fd_path(path), False
            except OSError:
                self._deny_write(op, f"file descriptor {path}")
        raw = _os_module.fsdecode(path)
        try:
            if isinstance(dir_fd, int) and dir_fd >= 0 and not _os_module.path.isabs(raw):
                raw = _os_module.path.join(_fd_path(dir_fd), raw)
        except OSError:
            self._deny_write(op, raw)
        parent, name = _os_module.path.split(raw)
        if follow or name in ("", ".", ".."):
            target = Path(raw).resolve()
        else:  # the operation acts on the link itself, not on what it points to
            target = Path(parent).resolve() / name
        if not self._is_inside(target):
            self._deny_write(op, str(target))

    def _deny_write(self, op: str, attempted: str) -> NoReturn:
        raise ConfinementViolationError(
            f"{op} denied: resolved path {attempted!r} is outside the declared "
            "ConfinementSpec.writable_roots while BoundaryGuard confinement is "
            "active (see boundary_guard.py).",
            violation_kind="write",
            attempted=attempted,
            declared_writable_roots=self._spec.writable_roots,
        )

    def check_sqlite(self, database: Any) -> None:
        op = "sqlite3.connect()"
        raw = _os_module.fsdecode(database)
        is_uri = getattr(_sqlite_uri_call, "database", None) is database
        if raw.startswith("file:"):
            try:
                target = _sqlite_uri_target(raw)
            except ValueError:
                self._deny_write(op, raw)
            if target not in (None, "", ":memory:"):
                self.check_path(op, target)
            if is_uri:
                return
            # Without the flag SQLite opens `raw` as a filename.
        if raw not in ("", ":memory:"):
            self.check_path(op, raw)

    def check_host(self, op: str, host: Any) -> None:
        normalized = _normalize_host(host)
        if normalized is not None and (
            normalized in self._hosts or normalized in self._resolved_ips
        ):
            return
        self._deny_host(op, host)

    def check_reverse(self, op: str, host: Any) -> None:
        """A reverse lookup sends its argument to DNS whatever was declared."""
        name = _normalize_host(host)
        if name is not None:
            if name in ("localhost", self._own_name):
                return
            if _is_ip_literal(name) and _ipaddress_module.ip_address(name).is_loopback:
                return
        self.check_host(op, host)

    def check_bind(self, sock: Any, address: Any) -> None:
        if getattr(sock, "family", None) != getattr(_socket_module, "AF_UNIX", None):
            return
        # A leading NUL is Linux's abstract namespace: no file is created.
        if not isinstance(address, str):  # bind() takes any buffer
            try:
                address = bytes(memoryview(address))
            except (TypeError, ValueError, BufferError):
                self._deny_write("socket.bind()", repr(address))
        raw = _os_module.fsdecode(address)
        if raw and not raw.startswith("\0"):
            self.check_path("socket.bind()", raw, follow=False)

    def check_address(self, op: str, sock: Any, address: Any) -> None:
        if isinstance(address, tuple):
            self.check_host(op, address[0] if address else None)
        elif isinstance(address, (str, bytes)):  # AF_UNIX path
            if _os_module.fsdecode(address) not in self._spec.allowed_hosts:
                self._deny_host(op, address)
        else:
            self._deny_host(op, address)

    def _deny_host(self, op: str, host: Any) -> NoReturn:
        attempted = host.decode("ascii", "replace") if isinstance(host, bytes) else str(host)
        raise ConfinementViolationError(
            f"{op} to {attempted!r} denied: host is outside the declared "
            "ConfinementSpec.allowed_hosts while BoundaryGuard confinement is "
            "active (see boundary_guard.py).",
            violation_kind="connect",
            attempted=attempted,
            declared_allowed_hosts=self._spec.allowed_hosts,
        )

    def check_lookup(self, op: str, host: Any) -> None:
        if self._names_only and host is not None:
            self.check_host(op, host)

    def note_resolution(self, host: Any, infos: Any) -> None:
        if host is not None and _normalize_host(host) in self._hosts:
            self._resolved_ips.update(_normalize_host(info[4][0]) for info in infos)

    def audit(self, event: str, args: tuple[Any, ...]) -> None:
        if event == "open":
            path, mode, flags = args
            # A descriptor being wrapped was checked when it was opened.
            if not isinstance(path, int) and (
                _is_write_flags(flags) or (isinstance(mode, str) and _is_write_mode(mode))
            ):
                self.check_path(f"open({path!r}, mode={mode!r})", path)
        elif event in _PATH_EVENTS:
            for path_index, fd_index, follows in _PATH_EVENTS[event]:
                dir_fd = args[fd_index] if fd_index is not None else None
                path = args[path_index]
                for follow in follows:
                    # Metadata on a root declared through a symlink: the link
                    # is outside, but the caller named it.
                    if not follow and follows is _EITHER and self._is_root_name(path):
                        continue
                    self.check_path(f"{event}()", path, dir_fd, follow=follow)
        elif event == "sqlite3.connect":
            self.check_sqlite(args[0])
        elif event == "socket.bind":
            self.check_bind(args[0], args[1])
        elif event in _HOST_EVENTS:
            if args[1] is not None:  # sendmsg() on a connected socket
                self.check_address(f"{event}()", args[0], args[1])
        elif event in _LOOKUP_EVENTS:
            self.check_lookup(f"{event}()", args[0])
        elif event in _REVERSE_EVENTS:
            host = args[0][0] if event == "socket.getnameinfo" else args[0]
            self.check_reverse(f"{event}()", host)
        elif event in _PROCESS_EVENTS:
            _deny_process(event)


# Guards currently entered (see `_while_active`).
_active_guards: list[BoundaryGuard] = []

_active_confinements: list[_Confinement] = []
_audit_hook_seen = False


def _audit_hook(event: str, args: tuple[Any, ...]) -> None:
    global _audit_hook_seen
    if event == "tracefork.confinement.probe":
        _audit_hook_seen = True
    if _active_confinements:
        for confinement in tuple(_active_confinements):
            confinement.audit(event, args)


def _ensure_audit_hook() -> None:
    """Install the process-wide hook once, on the first confined entry. A hook
    installed earlier may silently veto ours, so probe for it and fail closed."""
    sys.audit("tracefork.confinement.probe")
    if not _audit_hook_seen:
        sys.addaudithook(_audit_hook)
        sys.audit("tracefork.confinement.probe")
    if not _audit_hook_seen:
        raise BoundaryViolationError(
            "confinement unavailable: another audit hook refused tracefork's "
            "(see boundary_guard.py)."
        )


def _warm_anthropic_platform_headers_cache() -> None:
    """Best-effort: force the Anthropic SDK's lru_cache'd platform-header
    derivation to run *before* the subprocess guard goes live. Historically
    this mattered because an uncached call shelled out (`uname -p`,
    `file -b <python>`); the installed/locked `anthropic` 1.x no longer does
    (see the module docstring's `subprocess.Popen` note) so this is currently
    dead weight, but it is cheap insurance across the whole declared
    `anthropic>=1.0,<2` range, so it stays. Never raises — if the SDK's
    internals have moved, this just silently no-ops and the guard still
    protects against genuine violations (only this specific SDK-internal
    false positive would resurface)."""
    try:
        import anthropic
        import anthropic._base_client as _base_client

        _base_client.platform_headers(anthropic.__version__, platform=None)
    except Exception:
        pass


def warm_anthropic_async_client_platform(async_client: Any) -> None:
    """Best-effort, PRIMARY fix for the `Thread.start()` half of anthropic
    1.x's async platform-resolution false positive: directly pre-resolve
    `async_client`'s own per-instance `self._platform` attribute *before* the
    guard goes live, so anthropic 1.x's `AsyncAPIClient.request()` —
    `async_client`'s own base class (`anthropic.AsyncAnthropic` subclasses
    `AsyncAPIClient` directly; verified against the installed `anthropic`
    1.x) — finds `self._platform` already set on its first guarded request
    and never calls `await asyncify(get_platform)()` (so never spawns a
    thread) at all.

    NOT a fix for `time.monotonic()`: that SDK call is a genuine cross-thread
    wait (the coroutine must actually suspend until the offloaded work
    signals completion, worker-thread-pre-warming or not — see
    `warm_anthropic_async_platform_resolution` below), and asyncio's OWN
    event-loop scheduling (`BaseEventLoop._run_once`) calls
    `time.monotonic()` unconditionally on every iteration it takes while
    waiting — verified empirically to trip `BoundaryGuard`'s
    `time.monotonic()` guard from ANY genuinely-suspending async transport,
    not just this one. `BoundaryGuard.__enter__` handles that separately (see
    its own `time.monotonic` note) by not guarding `time.monotonic` at all
    under a live event loop — this function only ever needed to solve
    `Thread.start()`.

    `self._platform` is *per-instance*, not a module-level cache (unlike the
    sync path's `platform_headers()` `lru_cache`) — `.copy()` (used to route
    a client through tracefork's transport, per `recorder.py`) resets it to
    `None` on the copy, so this must be called on the actual instance that
    will make the guarded request, after any `.copy()`.

    Never raises — if the SDK's internals have moved (attribute renamed, base
    class changed), this just silently no-ops and the guard still protects
    against genuine violations (only this specific SDK-internal false
    positive would resurface)."""
    try:
        from anthropic._base_client import get_platform

        if hasattr(async_client, "_platform"):
            async_client._platform = get_platform()
    except Exception:
        pass


async def warm_anthropic_async_platform_resolution() -> None:
    """Best-effort, SECONDARY defense-in-depth for the `Thread.start()` half:
    pre-warm asyncio's default executor with one throwaway worker thread
    *before* the guard goes live, so that IF
    `warm_anthropic_async_client_platform` above ever fails to reach the
    actual client instance (SDK internals moved, or some other code reaches
    `asyncify(get_platform)()` — or any other `asyncio.to_thread` call —
    during the guarded window), at least a new `Thread.start()` is avoided by
    reusing an already-started worker thread rather than spawning one on a
    cold executor — a narrower, partial fallback, not a substitute for the
    primary fix. (`time.monotonic()` is handled separately by
    `BoundaryGuard.__enter__` itself via a DYNAMIC per-call check — see its
    own note — so this function never needed to address that half, and that
    fix, unlike this one, covers every scenario including the one below.)

    Callers: `AsyncRecorder.__aenter__` awaits this (alongside the primary
    fix) before entering its guard whenever the guard is enabled. Must be a
    separate, explicitly-awaited call rather than folded into
    `BoundaryGuard.__enter__` itself (a plain sync context manager, so it
    cannot await anything). Sync-only callers (`Recorder`, and `fork.py`'s
    `ForkEngine.fork`/`fork_coalition`, which build a *sync*
    `anthropic.Anthropic` client and never run their own event loop) have no
    running loop to pre-warm and don't call this — an `agent_fn` that itself
    spins up its own event loop and constructs its OWN `AsyncAnthropic`
    inside a sync `fork()`/`fork_coalition()` call is a documented,
    UN-COVERED gap FOR Thread.start() SPECIFICALLY (a fresh loop means a
    fresh, un-warmed default executor this function cannot reach in advance,
    and fork.py has no reference to that client instance to apply the
    primary fix to either) — `time.monotonic()`'s dynamic per-call check has
    no such gap (verified empirically: it correctly covers a loop `agent_fn`
    starts only after the guard is already active, since it re-checks on
    every call rather than once at `__enter__`).

    Never raises — if `asyncio.to_thread` is unavailable or errors for any
    reason, this just silently no-ops and the guard still protects against
    genuine violations (only this specific SDK-internal false positive would
    resurface)."""
    with contextlib.suppress(Exception):
        await _asyncio_module.to_thread(lambda: None)


class BoundaryGuard:
    """Opt-in context manager: hard-errors on boundary-bypassing operations.

    Usage::

        with BoundaryGuard():
            agent(client)  # raises BoundaryViolationError on the first violation

    Re-entrant-safe is not a goal — construct one `BoundaryGuard` per `with`
    block, mirroring `Recorder`'s own single-use-per-context-manager shape.

    `confinement` (default `None`) additionally confines filesystem changes and
    network egress for the guard's active window — see `ConfinementSpec` and
    the module docstring. Leaving it `None` installs no audit hook and patches
    nothing that the module docstring lists for confinement.
    """

    def __init__(self, confinement: ConfinementSpec | None = None) -> None:
        self._confinement = confinement
        self._orig_thread_start: Any = None
        self._orig_popen_init: Any = None
        self._orig_random: Any = None
        self._orig_monotonic: Any = None
        self._orig_sleep: Any = None
        self._confined: _Confinement | None = None
        self._orig_os_open: Any = None
        self._orig_getaddrinfo: Any = None
        self._orig_socket_connect: Any = None
        self._orig_replaced: list[tuple[Any, str, Any]] = []
        self._orig_dont_write_bytecode = False
        self._active = False

    def __enter__(self) -> BoundaryGuard:
        _warm_anthropic_platform_headers_cache()
        if self._confinement is not None:
            # Both can raise, so do them before anything is patched.
            _ensure_audit_hook()
            self._confined = _Confinement(self._confinement)

        self._orig_thread_start = _threading_module.Thread.start
        self._orig_popen_init = _subprocess_module.Popen.__init__
        self._orig_random = _random_module.random
        self._orig_monotonic = _time_module.monotonic
        self._orig_sleep = _time_module.sleep
        orig_monotonic = self._orig_monotonic

        def _guarded_thread_start(*_a: Any, **_kw: Any) -> None:
            raise BoundaryViolationError(
                "threading.Thread.start() called while BoundaryGuard is active: "
                "spawning a thread crosses tracefork's declared single-process "
                "determinism boundary (see CLAUDE.md)."
            )

        def _guarded_popen_init(*_a: Any, **_kw: Any) -> None:
            raise BoundaryViolationError(
                "subprocess.Popen() called while BoundaryGuard is active: "
                "spawning a subprocess crosses tracefork's declared single-process "
                "determinism boundary (see CLAUDE.md)."
            )

        def _guarded_random() -> float:
            raise BoundaryViolationError(
                "random.random() called directly while BoundaryGuard is active: "
                "route random draws through NondetSource.random_float() so they "
                "are captured and replayed bit-exact (see nondet.py)."
            )

        def _guarded_monotonic() -> float:
            # Checked dynamically, PER CALL (not once at __enter__): inside a
            # live asyncio event loop — at the moment of THIS call, whether or
            # not one was running when __enter__ ran — this is asyncio's own
            # scheduling (`BaseEventLoop._run_once` calls `time.monotonic()`
            # unconditionally on every iteration it must genuinely wait), not
            # agent code; let it through rather than false-positive, the same
            # "false positive, not a real signal" reasoning the module
            # docstring's `time.time()` exclusion already documents.
            # `get_running_loop()` is a cheap, O(1) context lookup, so paying
            # it on every call is not a real cost. Outside a loop (the sync
            # `Recorder`/`fork()` path, or a sync `agent_fn` that never
            # touches asyncio) this always raises RuntimeError and the guard
            # stays fully active, unchanged.
            try:
                _asyncio_module.get_running_loop()
            except RuntimeError:
                raise BoundaryViolationError(
                    "time.monotonic() called directly while BoundaryGuard is "
                    "active: route clock reads through NondetSource.now_iso() "
                    "so they are captured and replayed bit-exact (see "
                    "nondet.py)."
                ) from None
            return float(orig_monotonic())

        def _guarded_sleep(*_a: Any, **_kw: Any) -> None:
            raise BoundaryViolationError(
                "time.sleep() called directly while BoundaryGuard is active: "
                "timing-dependent waits bypass NondetSource and are not captured "
                "on the tape (see nondet.py)."
            )

        _threading_module.Thread.start = _while_active(  # type: ignore[method-assign]
            _active_guards, _guarded_thread_start, self._orig_thread_start
        )
        _subprocess_module.Popen.__init__ = _while_active(  # type: ignore[method-assign]
            _active_guards, _guarded_popen_init, self._orig_popen_init
        )
        _random_module.random = _while_active(_active_guards, _guarded_random, self._orig_random)
        _time_module.monotonic = _while_active(_active_guards, _guarded_monotonic, orig_monotonic)
        _time_module.sleep = _while_active(_active_guards, _guarded_sleep, self._orig_sleep)

        if self._confined is not None:
            confined = self._confined
            orig_os_open = self._orig_os_open = _os_module.open
            orig_getaddrinfo = self._orig_getaddrinfo = _socket_module.getaddrinfo
            orig_connect = self._orig_socket_connect = _socket_module.socket.connect

            def _guarded_os_open(
                path: Any, flags: int, mode: int = 0o777, *, dir_fd: int | None = None
            ) -> int:
                # The "open" audit event omits dir_fd, so make the path absolute.
                if _active_confinements and dir_fd is not None and _is_write_flags(flags):
                    raw = _os_module.fsdecode(path)
                    if not _os_module.path.isabs(raw):
                        try:
                            path = _os_module.path.join(_fd_path(dir_fd), raw)
                        except OSError:
                            _active_confinements[-1]._deny_write("os.open()", raw)
                    dir_fd = None
                return int(orig_os_open(path, flags, mode, dir_fd=dir_fd))

            def _guarded_getaddrinfo(host: Any, *a: Any, **kw: Any) -> Any:
                # Checked here too, so a replaced resolver is never consulted.
                # Whichever confinements are live, not this guard's own: the
                # caller may hold this from an earlier window.
                active = tuple(_active_confinements)
                for live in active:
                    live.check_lookup("socket.getaddrinfo()", host)
                infos = orig_getaddrinfo(host, *a, **kw)
                for live in active:
                    live.note_resolution(host, infos)
                return infos

            def _guarded_socket_connect(sock: Any, address: Any) -> Any:
                for live in tuple(_active_confinements):
                    live.check_address("socket.connect()", sock, address)
                return orig_connect(sock, address)

            orig_sqlite_connect = _sqlite3_module.connect

            def _guarded_sqlite_connect(*args: Any, **kwargs: Any) -> Any:
                database = args[0] if args else kwargs.get("database")
                uri = kwargs.get("uri", args[7] if len(args) > 7 else False)
                previous = getattr(_sqlite_uri_call, "database", None)
                _sqlite_uri_call.database = database if uri else None
                try:
                    return orig_sqlite_connect(*args, **kwargs)
                finally:
                    _sqlite_uri_call.database = previous

            replacements = [
                (_sqlite3_module, "connect", _guarded_sqlite_connect),
                (_sqlite3_module.dbapi2, "connect", _guarded_sqlite_connect),
                *(
                    (m, n, _while_active(_active_confinements, deny, getattr(m, n)))
                    for m, n, deny in _LAUNCHERS
                ),
            ]
            self._orig_replaced = [(m, n, getattr(m, n)) for m, n, _ in replacements]
            for module, name, replacement in replacements:
                setattr(module, name, replacement)
            _os_module.open = _guarded_os_open
            _socket_module.getaddrinfo = _guarded_getaddrinfo
            _socket_module.socket.connect = _guarded_socket_connect  # type: ignore[method-assign]
            # A lazy import would otherwise try to write its .pyc and be denied.
            self._orig_dont_write_bytecode = sys.dont_write_bytecode
            sys.dont_write_bytecode = True
            _active_confinements.append(confined)

        _active_guards.append(self)
        self._active = True
        return self

    def __exit__(self, *args: object) -> None:
        _active_guards.remove(self)
        _threading_module.Thread.start = self._orig_thread_start  # type: ignore[method-assign]
        _subprocess_module.Popen.__init__ = self._orig_popen_init  # type: ignore[method-assign]
        _random_module.random = self._orig_random
        _time_module.monotonic = self._orig_monotonic
        _time_module.sleep = self._orig_sleep

        if self._confined is not None:
            _active_confinements.remove(self._confined)
            self._confined = None
            _os_module.open = self._orig_os_open
            _socket_module.getaddrinfo = self._orig_getaddrinfo
            _socket_module.socket.connect = self._orig_socket_connect  # type: ignore[method-assign]
            sys.dont_write_bytecode = self._orig_dont_write_bytecode
            for module, name, original in self._orig_replaced:
                setattr(module, name, original)

        self._active = False
