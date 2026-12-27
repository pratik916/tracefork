"""OS-level sandbox tier for fork re-execution: macOS Seatbelt, Linux Landlock
plus seccomp.

`boundary_guard.py`'s `ConfinementSpec` is an in-process allowlist that `ctypes`
or a C extension walks around. Here the agent runs in a **child process** that
the kernel confines, with no network and no credentials. The parent keeps the
fork transport, the matcher, the tape and the API key: the child only sends its
requests over a pipe, and everything it sends is validated and bounded.

Opt in with `ForkEngine.fork(..., sandbox=SandboxOptions())` or `tracefork fork
--sandbox`. A backend that is unavailable or does not engage is an error, never
a weaker run: the child proves a forbidden read and a forbidden socket are
refused before the agent is imported.

**What the child can read:** the running Python environment, the `sys.path`
entries, the tracefork package, the working directory, the declared writable
roots, `SandboxOptions.readable_roots`, and the system loader paths. Never `/`,
the home directory or an ancestor of it, so `~/.ssh` and `~/.aws` stay closed.

**Limits.**

* macOS uses `sandbox-exec`, which Apple has deprecated. If a release rejects the
  profile, the fork fails.
* A sandboxed agent also runs under `BoundaryGuard`, as with `confinement=`:
  threads, `time.sleep`, `time.monotonic` and direct `random` are refused.
* The parent sends the child's model calls with your credential. It refuses
  server-side tools, MCP servers, provider-fetched URLs, file ids, other body
  keys and `anthropic-beta` values that the parent tape did not use
  (`allow_server_side`, `allowed_betas`). What remains is the request text: the
  child chooses the model, `max_tokens` and the prompt, so anything it can read
  reaches the provider, and a server tool the recorded run used can be steered
  by that prompt to fetch or search.
* A writable root must be an empty directory away from your project and from
  anything run or imported (see `check_writable_root`). Treat what the agent
  leaves there as untrusted, and look at it before copying it anywhere.
* `--budget` estimates from the recorded run and is not a cap: the child can make
  up to `max_requests` live calls, on any model.
* Recorded `clock`, `uuid` and `random` draws are served in the child. A recorded
  `get_env` or `read_file` draw is served only if the child could make it itself
  (`pass_env`, the readable roots); otherwise the fork is refused. After the
  divergence the child draws from its own, empty, environment.
* If the parent dies, Linux kills the child (`PR_SET_PDEATHSIG`). On macOS the
  child watches for it from a thread, which hostile code can defeat; a child
  left behind stays confined and has no network.
* The kernel is shared, so a kernel bug escapes. Memory and CPU are not strongly
  limited.
* The project is readable, including its `.env` and `store.db`. The agent can
  send what it reads to the allowed model host, and it lands on the tape.
* File names and metadata outside the roots stay visible. An upstream that echoed
  the key back would show it to the child.
* On macOS `ioctl(FIOSETOWN)` can still send SIGIO to another process (discarded
  by default).
* On Linux the file-metadata syscalls Landlock does not cover (chmod, chown,
  utime, extended attributes) are denied everywhere, writable roots included, so
  `shutil.copy2` fails there.
* The child has no network at all: `allowed_hosts` governs only the parent's
  model calls, which are limited to the Messages endpoints.
* The agent must be an importable module-level function: parent globals and
  closures do not reach the child, and what it prints is shown only when it
  crashes.
* gVisor is not a backend here: it is a separate container runtime that needs its
  own install and an OCI image, which suits a hosted service rather than a local
  CLI.
"""

from __future__ import annotations

import json
import os
import platform
import selectors
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import anthropic
import httpx2

from ._sandbox_child import (
    MAX_BODY_BYTES,
    PLACEHOLDER_ORIGIN,
    SECCOMP_ARCHES,
    FrameReader,
    landlock_abi,
    pack_frame,
)
from .boundary_guard import ConfinementSpec, ConfinementViolationError
from .constants import CONFINEMENT_TIER_LANDLOCK, CONFINEMENT_TIER_SEATBELT
from .errors import TraceforkError
from .nondet import DivergenceError, _unpack_env, check_draw, redact_draw
from .redact import DEFAULT_SECRET_ENV_VARS
from .sandbox_policy import BETA_EXTENSION, check_writable_root, within

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

__all__ = [
    "SandboxError",
    "SandboxUnavailableError",
    "SandboxTimeoutError",
    "SandboxProtocolError",
    "SandboxAgentError",
    "ConfinementBackend",
    "SandboxPlan",
    "SandboxOptions",
    "SandboxDraws",
    "SeatbeltBackend",
    "LandlockBackend",
    "default_backend",
    "agent_spec",
    "run_sandboxed",
]

_CHILD = Path(__file__).resolve().parent / "_sandbox_child.py"
_SANDBOX_EXEC = "/usr/bin/sandbox-exec"
_OUTPUT_TAIL_BYTES = 8 * 1024
_MAX_TIMEOUT_S = 7 * 24 * 3600.0
_MAX_DRAWS = 100_000


class SandboxError(RuntimeError, TraceforkError):
    """A sandboxed run could not be set up or did not finish."""


class SandboxUnavailableError(SandboxError):
    """The OS backend is missing or did not engage. Nothing of the agent ran."""


class SandboxTimeoutError(SandboxError):
    """The child did not finish within `SandboxOptions.timeout_s`."""


class SandboxProtocolError(SandboxError):
    """The child crashed, exited early or sent something invalid."""


class SandboxAgentError(SandboxError):
    """The agent raised inside the sandbox."""

    def __init__(self, message: str, error_type: str, status: int | None = None) -> None:
        super().__init__(message)
        self.error_type = error_type
        self.status = status


@dataclass(frozen=True)
class SandboxPlan:
    """What the child may touch, as absolute real paths."""

    python: str
    read_roots: tuple[str, ...]
    write_roots: tuple[str, ...]


class ConfinementBackend(Protocol):
    """One OS confinement mechanism."""

    name: str  # tells the child what to engage
    tier: str  # recorded in `Branch.confinement_tier`

    def unavailable_reason(self) -> str | None:
        """Why this backend cannot be used here, or `None` if it can."""
        ...

    def command(self, plan: SandboxPlan, argv: list[str]) -> list[str]:
        """The command line that starts `argv` under this backend."""
        ...


class SeatbeltBackend:
    """macOS `sandbox-exec` with a deny-by-default profile."""

    name = "seatbelt"
    tier = CONFINEMENT_TIER_SEATBELT

    def unavailable_reason(self) -> str | None:
        if sys.platform != "darwin":
            return "Seatbelt is macOS only"
        if not os.access(_SANDBOX_EXEC, os.X_OK):
            return f"{_SANDBOX_EXEC} is missing"
        return None

    def command(self, plan: SandboxPlan, argv: list[str]) -> list[str]:
        # Paths are passed as parameters, never written into the profile text.
        params = {
            "PY": plan.python,
            "PYREAL": os.path.realpath(plan.python),
            "BASE": os.path.realpath(sys.base_prefix),
        }
        reads, writes = [], []
        for index, path in enumerate(plan.read_roots):
            params[f"R{index}"] = path
            reads.append(f'(subpath (param "R{index}"))')
        for index, path in enumerate(plan.write_roots):
            params[f"W{index}"] = path
            writes.append(f'(subpath (param "W{index}"))')
        profile = [
            "(version 1)",
            "(deny default)",
            '(allow process-exec* (literal (param "PY")) (literal (param "PYREAL"))'
            ' (subpath (param "BASE")))',
            "(allow file-read-metadata)",
            '(allow file-read* (literal "/") (subpath "/usr/lib") (subpath "/System")'
            ' (subpath "/usr/share") (subpath "/private/var/db/dyld")'
            ' (subpath "/private/var/db/timezone") (literal "/dev/null")'
            ' (literal "/dev/urandom") (literal "/dev/random"))',
            # The data volume is mounted under /System too. Firmlinked paths are
            # already judged as /Users/...; this covers what is mounted only there.
            '(deny file-read-data file-read-xattr (subpath "/System/Volumes"))',
            f"(allow file-read* {' '.join(reads)})",
            '(allow file-write-data (literal "/dev/null"))',
            '(allow sysctl-read (sysctl-name "hw.ncpu" "hw.logicalcpu" "hw.activecpu"'
            ' "hw.pagesize" "hw.pagesize_compat" "hw.memsize" "hw.cputype" "hw.cpusubtype"'
            ' "hw.machine" "kern.ostype" "kern.osrelease" "kern.osversion"'
            ' "kern.osproductversion" "kern.version" "kern.hostname" "kern.argmax"'
            ' "kern.maxfilesperproc" "kern.usrstack64" "kern.secure_kernel"'
            ' "kern.osvariant_status" "kern.bootargs"))',
            # KERN_PROCARGS2 would otherwise hand over the parent's environment.
            "(deny process-info*)",
            "(allow process-info* (target self))",
            "(deny ipc-sysv*)",
            "(deny syscall-unix (syscall-number SYS_shmget SYS_shmat SYS_semget SYS_msgget))",
            "(deny system-fcntl (fcntl-command F_SETOWN))",
        ]
        if writes:
            profile.append(f"(allow file-read* file-write* {' '.join(writes)})")
            # Not the roots themselves: one swapped for a link would misdirect
            # whatever the user does there next. Linux already refuses this.
            roots = " ".join(w.replace("(subpath ", "(literal ") for w in writes)
            profile.append(f"(deny file-write* {roots})")
        defines = [part for key, value in params.items() for part in ("-D", f"{key}={value}")]
        return [_SANDBOX_EXEC, *defines, "-p", "\n".join(profile), *argv]


class LandlockBackend:
    """Linux Landlock (files) and seccomp (sockets, processes, IPC), which the
    child applies to itself before it imports anything outside the stdlib."""

    name = "landlock"
    tier = CONFINEMENT_TIER_LANDLOCK

    def unavailable_reason(self) -> str | None:
        if not sys.platform.startswith("linux"):
            return "Landlock is Linux only"
        machine = platform.machine()
        if machine not in SECCOMP_ARCHES:
            return f"no seccomp filter for architecture {machine!r}"
        abi = landlock_abi()
        if abi < 3:
            return f"Landlock ABI 3 or later is required, this kernel has ABI {abi}"
        return None

    def command(self, plan: SandboxPlan, argv: list[str]) -> list[str]:
        return argv


class _UnsupportedBackend:
    name = "unsupported"
    tier = ""

    def unavailable_reason(self) -> str | None:
        return f"no OS sandbox backend for platform {sys.platform!r}"

    def command(self, plan: SandboxPlan, argv: list[str]) -> list[str]:
        raise SandboxUnavailableError(str(self.unavailable_reason()))


def default_backend() -> ConfinementBackend:
    if sys.platform == "darwin":
        return SeatbeltBackend()
    if sys.platform.startswith("linux"):
        return LandlockBackend()
    return _UnsupportedBackend()


@dataclass(frozen=True)
class SandboxOptions:
    """Opts a fork into the OS sandbox.

    `readable_roots` adds to what the child can read; `pass_env` names
    environment variables to copy into its otherwise empty environment.
    `timeout_s` counts time spent waiting on the child, not on model calls.
    `allow_server_side` lets a live call use server-side tools, MCP servers,
    provider-fetched URLs, file ids and body keys that the parent tape did not;
    `allowed_betas` lists the `anthropic-beta` values the child may send.
    `protected_paths` (a trace store, say) may not be inside, or hold, a
    writable root.
    """

    readable_roots: tuple[str, ...] = ()
    pass_env: tuple[str, ...] = ()
    timeout_s: float = 600.0
    max_requests: int = 1000
    backend: ConfinementBackend | None = None
    allow_server_side: bool = False
    allowed_betas: tuple[str, ...] = ()
    protected_paths: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not 0 < self.timeout_s <= _MAX_TIMEOUT_S:  # also refuses NaN
            raise SandboxError(f"timeout_s must be between 0 and {_MAX_TIMEOUT_S:g} seconds")


@dataclass
class SandboxDraws:
    """A fork's nondeterminism: the parent tape's draws and the divergence step
    go to the child, which reports what it used (see `nondet.BranchNondet`)."""

    recorded: list[tuple[str, str]]
    provenance: Mapping[str, str]
    step: int
    redact_fn: Callable[[bytes], bytes] | None = None
    applied: bool = False  # the agent ran with these draws
    served: int = 0  # recorded draws used before the divergence
    fresh: list[tuple[str, str]] = field(default_factory=list)


def agent_spec(agent: str | Callable[..., Any]) -> str:
    """The `pkg.module:name` the child imports for `agent`.

    A string is only checked for syntax, never imported here. A callable must be
    what that import would return.
    """
    if isinstance(agent, str):
        from .fork_allowlist import parse_allowlist_entries  # it imports fork, which imports us

        try:
            return parse_allowlist_entries([f"agent={agent}"])["agent"]
        except ValueError:
            raise SandboxError(f"invalid agent {agent!r}: expected pkg.module:fn_name") from None
    module_name = getattr(agent, "__module__", None)
    qualname = getattr(agent, "__qualname__", None)
    if module_name == "__main__":
        raise SandboxError(
            "the sandbox cannot import an agent defined in __main__; move it to a module"
        )
    found: Any = sys.modules.get(module_name) if module_name and qualname else None
    for part in (qualname or "").split("."):
        found = getattr(found, part, None)
    if found is None or found is not agent:
        raise SandboxError(
            f"the sandbox cannot run {agent!r}: its child process imports the agent by name, "
            "so it must be a module-level function (not a lambda, closure, bound method, "
            "partial or callable instance)"
        )
    return f"{module_name}:{qualname}"


def _check_not_home(path: str, what: str) -> None:
    home = os.path.realpath(os.path.expanduser("~"))
    if path == os.sep or within(home, path):
        raise SandboxError(
            f"refusing {what} {path!r}: it is /, your home directory or above it, which would "
            "expose your credentials. Run from a project directory."
        )


def _write_roots(spec: ConfinementSpec, options: SandboxOptions) -> tuple[str, ...]:
    stores = ["store.db", *options.protected_paths]  # the default store, and any named
    protected = [str(_CHILD.parent)]
    protected += [f"{p}{suffix}" for p in stores for suffix in ("", "-wal", "-shm", "-journal")]
    roots = []
    for declared in spec.writable_roots:
        path = os.path.realpath(declared)
        if not os.path.exists(path):
            raise SandboxError(f"writable root {declared!r} does not exist; create it first")
        _check_not_home(path, "writable root")
        reason = check_writable_root(path, protected)
        if reason is not None:
            raise SandboxError(
                f"refusing writable root {declared!r}: {reason}, and the agent could leave "
                "something there that runs later. Use an empty directory outside your project "
                "(mktemp -d makes one) and copy back what you want to keep."
            )
        roots.append(path)
    return tuple(roots)


def _read_roots(options: SandboxOptions) -> tuple[str, ...]:
    prefixes = []
    for prefix in (sys.prefix, sys.base_prefix):
        real = os.path.realpath(prefix)
        if real in ("/usr", "/usr/local"):  # a distro Python: its libraries only
            prefixes += [os.path.join(real, "lib"), os.path.join(real, "lib64")]
        else:
            prefixes.append(real)
    base = os.path.realpath(sys.base_prefix)
    for brew in ("/opt/homebrew", "/usr/local"):
        if within(base, os.path.join(brew, "Cellar")):
            prefixes += [os.path.join(brew, name) for name in ("Cellar", "opt", "lib")]
    for declared in options.readable_roots:
        if not os.path.exists(declared):
            raise SandboxError(f"readable root {declared!r} does not exist")
    wanted = [*sys.path, os.getcwd(), str(_CHILD.parent), *options.readable_roots]
    roots = [os.path.realpath(p or os.getcwd()) for p in wanted]
    roots = prefixes + [p for p in roots if os.path.exists(p)]
    for path in roots:
        _check_not_home(path, "to let the sandbox read")
    interpreter = os.path.realpath(sys.executable)
    return tuple(dict.fromkeys(p for p in [*roots, interpreter] if os.path.exists(p)))


def _passed(name: str, pass_env: tuple[str, ...]) -> bool:
    """Whether the child's environment holds the parent's `name`."""
    return name in pass_env or name in ("LANG", "TZ") or name.startswith("LC_")


def _check_recorded_draws(
    draws: SandboxDraws, pass_env: tuple[str, ...], roots: tuple[str, ...]
) -> None:
    """Refuse to hand the child an env value or file it could not get itself."""
    for kind, value in draws.recorded:
        if kind == "env":
            name, _ = _unpack_env(value)
            if not _passed(name, pass_env):
                raise SandboxError(
                    f"the parent tape holds a recorded get_env({name!r}), and the child is not "
                    "given that variable: add it to pass_env (--sandbox-env) to share it"
                )
        elif kind == "read_file":
            path = json.loads(value)["path"]
            if not any(within(os.path.realpath(path), root) for root in roots):
                raise SandboxError(
                    f"the parent tape holds a recorded read_file({path!r}), outside what the "
                    "child can read: add it to readable_roots (--readable-root) to share it"
                )


def _environment(pass_env: tuple[str, ...]) -> dict[str, str]:
    """Built from nothing: the child inherits no credential."""
    env = {"PATH": "/usr/bin:/bin", "HOME": "/nonexistent"}
    for name, value in os.environ.items():
        if _passed(name, ()):
            env[name] = value
    secrets = {*DEFAULT_SECRET_ENV_VARS, "ANTHROPIC_CUSTOM_HEADERS"}
    for name in pass_env:
        if name in secrets:
            raise SandboxError(f"refusing to pass {name} into the sandbox: it is a credential")
        if name in os.environ:
            env[name] = os.environ[name]
    return env


def _printable(text: str) -> str:
    return "".join(c for c in text if c == "\n" or c.isprintable())


def _malformed(detail: str) -> SandboxProtocolError:
    return SandboxProtocolError(f"malformed message from the sandboxed agent: {detail}")


def _text(value: Any, limit: int) -> str:
    if not isinstance(value, str) or len(value) > limit:
        raise _malformed("expected a bounded string")
    return value


def _parse(header: bytes) -> dict[str, Any]:
    """Validate one header from the child: known kind, exact keys, bounded types."""
    keys = {
        "ready": set[str](),
        "done": {"served"},
        "request": {"method", "url", "headers"},
        "error": {"type", "message", "status", "violation"},
    }
    try:
        frame = json.loads(header.decode("utf-8"))
    except (ValueError, RecursionError) as exc:
        raise _malformed(type(exc).__name__) from None
    kind = frame.get("kind") if isinstance(frame, dict) else None
    if not isinstance(kind, str) or kind not in keys or set(frame) != keys[kind] | {"kind"}:
        raise _malformed("unknown kind or keys")
    if kind == "done":
        if frame["served"] is not None and type(frame["served"]) is not int:
            raise _malformed("served")
    elif kind == "request":
        for key, limit in (("method", 16), ("url", 8192)):
            if not (_text(frame[key], limit).isascii() and frame[key].isprintable()):
                raise _malformed(f"{key} characters")
        headers = frame["headers"]
        if not isinstance(headers, list) or len(headers) > 16:
            raise _malformed("headers")
        for pair in headers:
            if not isinstance(pair, list) or len(pair) != 2:
                raise _malformed("headers")
            for part in pair:
                if not (_text(part, 8192).isascii() and part.isprintable()):
                    raise _malformed("header characters")
    elif kind == "error":
        _text(frame["type"], 200)
        _text(frame["message"], 4096)
        if frame["status"] is not None and type(frame["status"]) is not int:
            raise _malformed("status")
        violation = frame["violation"]
        if violation is not None:
            if not isinstance(violation, dict) or set(violation) != {"kind", "attempted"}:
                raise _malformed("violation")
            if violation["kind"] not in ("write", "connect"):
                raise _malformed("violation kind")
            _text(violation["attempted"], 4096)
    checked: dict[str, Any] = frame
    return checked


def _parse_draws(body: bytes) -> list[tuple[str, str]]:
    """The child's fresh draws, each checked to be what replay can serve."""
    try:
        entries = json.loads(body.decode("utf-8"))
        if not isinstance(entries, list) or len(entries) > _MAX_DRAWS:
            raise ValueError("not a bounded list")
        draws = []
        for entry in entries:
            kind, value = entry
            check_draw(kind, value)
            draws.append((kind, value))
    except (ValueError, TypeError, KeyError, OverflowError, RecursionError) as exc:
        raise _malformed(f"draws ({type(exc).__name__})") from None
    return draws


class _Broker:
    """The parent's half of one sandboxed run."""

    def __init__(
        self,
        proc: subprocess.Popen[bytes],
        read_fd: int,
        write_fd: int,
        client: anthropic.Anthropic,
        transport: httpx2.BaseTransport,
        spec: ConfinementSpec,
        options: SandboxOptions,
        draws: SandboxDraws | None = None,
    ) -> None:
        self._draws = draws
        self._proc = proc
        self._read_fd = read_fd
        self._write_fd = write_fd
        self._client = client
        self._transport = transport
        self._spec = spec
        self._options = options
        self._reader = FrameReader(max_body=MAX_BODY_BYTES)
        self._pending = bytearray()
        self._output = b""
        self._ready = False
        self._requests = 0
        self._deadline = time.monotonic() + options.timeout_s
        self._selector = selectors.DefaultSelector()

    def send(self, header: dict[str, Any], body: bytes = b"") -> None:
        if not self._pending:
            self._selector.register(self._write_fd, selectors.EVENT_WRITE)
        self._pending += pack_frame(json.dumps(header).encode(), body)

    def run(self) -> None:
        assert self._proc.stdout is not None
        output_fd = self._proc.stdout.fileno()
        self._selector.register(self._read_fd, selectors.EVENT_READ)
        self._selector.register(output_fd, selectors.EVENT_READ)
        try:
            while True:
                remaining = self._deadline - time.monotonic()
                if remaining <= 0:
                    raise SandboxTimeoutError(
                        f"sandboxed agent timed out after {self._options.timeout_s:g}s"
                        + self._tail()
                    )
                for key, _ in self._selector.select(remaining):
                    if key.fd == output_fd:
                        self._drain(output_fd)
                    elif key.fd == self._write_fd:
                        self._flush()
                    elif self._receive():
                        return
        finally:
            self._selector.close()

    def _drain(self, fd: int) -> None:
        data = os.read(fd, 65536)
        if not data:
            self._selector.unregister(fd)
        self._output = (self._output + data)[-_OUTPUT_TAIL_BYTES:]

    def _flush(self) -> None:
        try:
            written = os.write(self._write_fd, self._pending[:65536])
        except BlockingIOError:
            return
        except BrokenPipeError:
            written = len(self._pending)  # the child is gone; its EOF says why
        del self._pending[:written]
        if not self._pending:
            self._selector.unregister(self._write_fd)

    def _tail(self) -> str:
        text = _printable(self._output.decode("utf-8", "replace")).strip()
        return f"; its last output:\n{text}" if text else ""

    def _exit_error(self) -> SandboxError:
        assert self._proc.stdout is not None
        try:
            code = self._proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            how = "closed its pipe without finishing"
        else:
            if code < 0:
                try:
                    name = signal.Signals(-code).name
                except ValueError:  # most Linux real-time signals have no name
                    name = f"signal {-code}"
                how = f"was killed by {name}"
            else:
                how = f"stopped with exit code {code}"
            self._output = (self._output + self._proc.stdout.read())[-_OUTPUT_TAIL_BYTES:]
        if self._reader.partial:
            how += " leaving a partial message"
        error = SandboxProtocolError if self._ready else SandboxUnavailableError
        return error(f"sandboxed agent {how}{self._tail()}")

    def _receive(self) -> bool:
        """Handle what the child sent; `True` once the agent has finished."""
        data = os.read(self._read_fd, 65536)
        if not data:
            raise self._exit_error()
        try:
            frames = self._reader.feed(data)
        except ValueError as exc:
            raise SandboxProtocolError(str(exc)) from None
        for header, body in frames:
            frame = _parse(header)
            kind = frame["kind"]
            if not self._ready:
                if kind == "error":
                    raise SandboxUnavailableError(
                        "the OS sandbox did not engage: "
                        + _printable(f"{frame['type']}: {frame['message']}")
                    )
                if kind != "ready":
                    raise SandboxProtocolError("the sandboxed agent spoke before it was ready")
                self._ready = True
            elif kind == "ready":
                raise SandboxProtocolError("the sandboxed agent sent ready twice")
            elif kind == "done":
                self._finish(frame, body)
                return True
            elif kind == "error":
                self._raise_agent_error(frame)
            else:
                self._forward(frame, body)
        return False

    def _finish(self, frame: dict[str, Any], body: bytes) -> None:
        served = frame["served"]
        if served is None:
            if body:
                raise _malformed("draws")
            return
        draws = self._draws
        if draws is None or not 0 <= served <= len(draws.recorded):
            raise _malformed("served")
        fresh = _parse_draws(body)
        if draws.redact_fn is not None:
            fresh = [(kind, redact_draw(kind, value, draws.redact_fn)) for kind, value in fresh]
        draws.applied, draws.served, draws.fresh = True, served, fresh

    def _raise_agent_error(self, frame: dict[str, Any]) -> None:
        violation = frame["violation"]
        if violation is not None:
            # Rebuilt here: the declared surface is the parent's, not the child's word.
            kind, attempted = violation["kind"], _printable(violation["attempted"])
            write = kind == "write"
            raise ConfinementViolationError(
                f"{kind} to {attempted!r} denied inside the sandbox",
                violation_kind=kind,
                attempted=attempted,
                declared_writable_roots=self._spec.writable_roots if write else None,
                declared_allowed_hosts=None if write else self._spec.allowed_hosts,
            )
        name, status = _printable(frame["type"]), frame["status"]
        message = _printable(frame["message"])
        if name == "DivergenceError" and status is None:  # as an unsandboxed fork raises it
            raise DivergenceError(message)
        if status is not None:
            detail = f" (HTTP {status})"
        elif message:
            detail = f": {message}{self._tail()}"
        else:
            # An API error: its body, and whatever the agent printed about it,
            # stay unshown, since an upstream may echo the credential back.
            detail = ""
        raise SandboxAgentError(f"agent failed in the sandbox: {name}{detail}", name, status)

    def _forward(self, frame: dict[str, Any], body: bytes) -> None:
        """Send one of the child's requests through the fork transport. An error
        raised here ends the run, so the agent cannot swallow it."""
        self._requests += 1
        if self._requests > self._options.max_requests:
            raise SandboxProtocolError(
                f"the sandboxed agent made more than {self._options.max_requests} requests"
            )
        request = self._build_request(frame, body)
        started = time.monotonic()
        try:
            response = self._transport.handle_request(request)
            content = response.read()
        except httpx2.TransportError:
            self.send({"kind": "connect_error"})
            return
        finally:
            self._deadline += time.monotonic() - started
        content_type = response.headers.get("content-type", "application/json")
        self.send(
            {"kind": "response", "status": response.status_code, "content_type": content_type},
            content,
        )

    def _build_request(self, frame: dict[str, Any], body: bytes) -> httpx2.Request:
        """The request on the real client's base URL and credential. From the
        child come only the method, path, body and a few headers."""
        try:
            url = httpx2.URL(frame["url"])
            _ = url.host, url.port, url.raw_path  # decoded lazily: may raise IDNAError
        except (httpx2.InvalidURL, ValueError):
            raise _malformed("url") from None
        origin = httpx2.URL(PLACEHOLDER_ORIGIN)
        if (url.scheme, url.host, url.port) != (origin.scheme, origin.host, origin.port):
            raise ConfinementViolationError(
                f"request to {url.host!r} denied: a sandboxed agent may only use the client "
                "it was given",
                violation_kind="connect",
                attempted=url.host,
                declared_allowed_hosts=self._spec.allowed_hosts,
            )
        base = self._client.base_url
        target = base.copy_with(raw_path=base.raw_path + url.raw_path.lstrip(b"/"))
        headers = httpx2.Headers(
            {k: v for k, v in self._client.default_headers.items() if isinstance(v, str)}
        )
        # Of the child's headers only `anthropic-beta` is used; the fork's
        # `RequestPolicy` checks it before anything leaves this machine.
        beta = ",".join(v for k, v in frame["headers"] if k.lower() == "anthropic-beta")
        if beta:
            headers["anthropic-beta"] = beta
        return httpx2.Request(
            frame["method"],
            target,
            headers=headers,
            content=body,
            # Without it a live call could hang forever.
            extensions={
                "timeout": httpx2.Timeout(self._client.timeout).as_dict(),
                BETA_EXTENSION: beta,
            },
        )


def run_sandboxed(
    agent: str | Callable[..., Any],
    *,
    client: anthropic.Anthropic,
    transport: httpx2.BaseTransport,
    confinement: ConfinementSpec,
    options: SandboxOptions,
    draws: SandboxDraws | None = None,
) -> str:
    """Run `agent` in an OS-confined child, serving its requests through
    `transport` with `client`'s base URL and headers. Returns the confinement
    tier, which the caller may record only because this returned. `draws` gives
    the agent its nondeterminism and receives what it used."""
    spec_text = agent_spec(agent)
    backend = options.backend or default_backend()
    reason = backend.unavailable_reason()
    if reason is not None:
        raise SandboxUnavailableError(f"OS sandbox unavailable: {reason}")
    plan = SandboxPlan(sys.executable, _read_roots(options), _write_roots(confinement, options))
    env = _environment(options.pass_env)
    if draws is not None:
        _check_recorded_draws(draws, options.pass_env, (*plan.read_roots, *plan.write_roots))

    to_child_read, to_child_write = os.pipe()
    from_child_read, from_child_write = os.pipe()
    ours = [to_child_write, from_child_read]
    theirs = [to_child_read, from_child_write]
    argv = [plan.python, "-I", "-S", "-B", str(_CHILD), *map(str, theirs)]
    proc = None
    try:
        try:
            proc = subprocess.Popen(
                backend.command(plan, argv),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                pass_fds=theirs,
                start_new_session=True,
            )
        except OSError as exc:
            raise SandboxUnavailableError(f"cannot start the OS sandbox: {exc}") from exc
        while theirs:
            os.close(theirs.pop())
        os.set_blocking(to_child_write, False)
        broker = _Broker(
            proc, from_child_read, to_child_write, client, transport, confinement, options, draws
        )
        broker.send(
            {
                "kind": "init",
                "backend": backend.name,
                "agent": spec_text,
                "sys_path": [os.path.abspath(p or os.getcwd()) for p in sys.path],
                "read_roots": list(plan.read_roots),
                "writable_roots": list(plan.write_roots),
                "allowed_hosts": list(confinement.allowed_hosts),
                # A backstop for a child that spins after its parent is gone.
                "cpu_seconds": int(options.timeout_s) + 5,
                "parent_pid": os.getpid(),
                "pass_env": list(options.pass_env),
                "draws": None
                if draws is None
                else {
                    "recorded": draws.recorded,
                    "provenance": dict(draws.provenance),
                    "step": draws.step,
                },
            }
        )
        broker.run()
        return backend.tier
    finally:
        if proc is not None:
            if proc.returncode is None:  # not reaped yet, so the group id is still ours
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    proc.kill()
                proc.wait()
            if proc.stdout is not None:
                proc.stdout.close()
        for fd in ours + theirs:
            os.close(fd)
