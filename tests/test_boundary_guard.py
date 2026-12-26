"""BoundaryGuard tests — opt-in, so every test here explicitly constructs one;
`Recorder`'s own default-off behavior is asserted in test_recorder.py-adjacent
cases below (the same violating agent must NOT raise without the flag)."""

from __future__ import annotations

import array
import asyncio
import builtins
import contextlib
import importlib
import io
import os
import random
import shutil
import socket
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from unittest import mock

import anthropic
import httpx2
import pytest

from tests.fakes import AsyncScriptedFakeLLM, ScriptedFakeLLM, make_text_response
from tracefork import AsyncRecorder, Recorder
from tracefork.boundary_guard import (
    BoundaryGuard,
    BoundaryViolationError,
    ConfinementSpec,
    ConfinementViolationError,
    _Confinement,
    _sqlite_uri_target,
)
from tracefork.config import TraceforkConfig

TEXT_RESP = make_text_response("Done.")


def _sync_client(fake: ScriptedFakeLLM) -> anthropic.Anthropic:
    return anthropic.Anthropic(
        api_key="sk-ant-fake",
        http_client=httpx2.Client(transport=fake),
        max_retries=0,
    )


def _async_client(fake: AsyncScriptedFakeLLM) -> anthropic.AsyncAnthropic:
    return anthropic.AsyncAnthropic(
        api_key="sk-ant-fake",
        http_client=httpx2.AsyncClient(transport=fake),
        max_retries=0,
    )


# ── Direct BoundaryGuard unit tests ─────────────────────────────────────────


def test_guard_trips_on_thread_start():
    with BoundaryGuard(), pytest.raises(BoundaryViolationError, match="Thread"):
        threading.Thread(target=lambda: None).start()


def test_guard_trips_on_subprocess_popen():
    with BoundaryGuard(), pytest.raises(BoundaryViolationError, match="Popen"):
        subprocess.run(["echo", "hi"], check=False)


def test_guard_trips_on_random_random():
    with BoundaryGuard(), pytest.raises(BoundaryViolationError, match="random"):
        random.random()


def test_guard_trips_on_time_monotonic():
    with BoundaryGuard(), pytest.raises(BoundaryViolationError, match="monotonic"):
        time.monotonic()


def test_guard_trips_on_time_sleep():
    with BoundaryGuard(), pytest.raises(BoundaryViolationError, match="sleep"):
        time.sleep(0)


def test_guard_is_silent_when_not_entered():
    """Merely constructing a BoundaryGuard (without `with`) must change nothing."""
    BoundaryGuard()
    threading.Thread(target=lambda: None).start()
    assert random.random() is not None
    assert time.monotonic() > 0


def test_guard_restores_originals_on_exit():
    orig_start = threading.Thread.start
    orig_popen = subprocess.Popen.__init__
    orig_random = random.random
    orig_monotonic = time.monotonic
    orig_sleep = time.sleep

    with BoundaryGuard():
        pass

    assert threading.Thread.start is orig_start
    assert subprocess.Popen.__init__ is orig_popen
    assert random.random is orig_random
    assert time.monotonic is orig_monotonic
    assert time.sleep is orig_sleep


def test_guard_restores_originals_after_exception():
    orig_random = random.random
    with pytest.raises(BoundaryViolationError), BoundaryGuard():
        random.random()
    assert random.random is orig_random
    # guard still usable / harmless after the exception unwound it
    assert random.random() is not None


# ── Realistic recording path under the guard: no false positives ───────────


def test_guard_active_during_real_recorder_session_no_false_positive():
    """The Anthropic SDK's own `platform_headers()` helper shells out
    (uncached) to derive an `X-Stainless-OS` header, and httpx2's cookie-jar
    machinery would call time.time() per response (out of the guard's scope
    for exactly this reason). BoundaryGuard.__enter__ pre-warms the SDK's
    platform-header cache so a normal recording session doesn't trip the
    subprocess guard on its own housekeeping."""
    fake = ScriptedFakeLLM([TEXT_RESP, TEXT_RESP])
    client = _sync_client(fake)
    with Recorder(client, boundary_guard=True) as rec:
        rec.client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=100,
            messages=[{"role": "user", "content": "hi"}],
        )
        rec.client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=100,
            messages=[{"role": "user", "content": "hi again"}],
        )
    assert len(rec.tape.exchanges) == 2


async def test_guard_active_during_real_async_recorder_session_no_false_positive():
    """Async counterpart of the sync test above.

    anthropic 1.x's `AsyncAPIClient.request()` resolves `self._platform`
    (consumed by the SAME `platform_headers()` helper the sync client also
    calls) via `await asyncify(get_platform)()` on the first request when
    `self._platform is None` — see `anthropic._utils._sync.asyncify`/
    `to_thread`, which routes through `asyncio.to_thread` ->
    `loop.run_in_executor(None, ...)` -> a real `ThreadPoolExecutor` that
    calls `threading.Thread(...).start()` to spin up its worker. That is a
    genuine, real thread spawn done entirely by the SDK's own internal
    housekeeping, not by the agent — `BoundaryGuard.__enter__`'s pre-warm
    (which only primes the module-level `platform_headers()` lru_cache
    keyed on `platform=None`, not the async client's own per-instance
    `self._platform` attribute) does nothing to prevent the SDK from still
    taking this thread-offload path on its first async request. If this
    test fails with a `BoundaryViolationError` naming `Thread.start`, that
    confirms `AsyncRecorder(..., boundary_guard=True)` false-positives on
    its first real call, exactly the false-positive the pre-warm exists to
    prevent."""
    fake = AsyncScriptedFakeLLM([TEXT_RESP, TEXT_RESP])
    client = _async_client(fake)
    async with AsyncRecorder(client, boundary_guard=True) as rec:
        await rec.client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=100,
            messages=[{"role": "user", "content": "hi"}],
        )
        await rec.client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=100,
            messages=[{"role": "user", "content": "hi again"}],
        )
    assert len(rec.tape.exchanges) == 2


# ── Recorder wiring: opt-in, explicit-wins-over-config, default off ────────


def _violating_agent(client: anthropic.Anthropic) -> None:
    threading.Thread(target=lambda: None).start()


def test_recorder_boundary_guard_true_catches_violation():
    fake = ScriptedFakeLLM([TEXT_RESP])
    client = _sync_client(fake)
    with pytest.raises(BoundaryViolationError), Recorder(client, boundary_guard=True) as rec:
        _violating_agent(rec.client)


def test_recorder_default_off_does_not_catch_violation():
    """Zero default behavior change: without opting in, a thread-spawning
    agent records successfully, exactly as before this feature existed."""
    fake = ScriptedFakeLLM([TEXT_RESP])
    client = _sync_client(fake)
    with Recorder(client) as rec:
        _violating_agent(rec.client)
    # No exception raised — default behavior unchanged.


def test_recorder_boundary_guard_false_overrides_config_true():
    fake = ScriptedFakeLLM([TEXT_RESP])
    client = _sync_client(fake)
    cfg = TraceforkConfig(boundary_guard=True)
    with Recorder(client, config=cfg, boundary_guard=False) as rec:
        _violating_agent(rec.client)
    # explicit False wins over config's True — no exception.


def test_recorder_config_boundary_guard_true_is_honored():
    fake = ScriptedFakeLLM([TEXT_RESP])
    client = _sync_client(fake)
    cfg = TraceforkConfig(boundary_guard=True)
    with pytest.raises(BoundaryViolationError), Recorder(client, config=cfg) as rec:
        _violating_agent(rec.client)


def test_recorder_restores_uuid4_even_after_boundary_violation():
    """__exit__ must still restore uuid.uuid4 when the guard raises inside the
    `with` block's body (i.e. the exception propagates through __exit__)."""
    import uuid as _uuid

    orig_uuid4 = _uuid.uuid4
    fake = ScriptedFakeLLM([TEXT_RESP])
    client = _sync_client(fake)
    with pytest.raises(BoundaryViolationError), Recorder(client, boundary_guard=True) as rec:
        _violating_agent(rec.client)
    assert _uuid.uuid4 is orig_uuid4


# ── TraceforkConfig wiring ───────────────────────────────────────────────


def test_config_boundary_guard_defaults_false():
    assert TraceforkConfig().boundary_guard is False


def test_config_from_env_boundary_guard(monkeypatch):
    monkeypatch.setenv("TRACEFORK_BOUNDARY_GUARD", "true")
    cfg = TraceforkConfig.from_env()
    assert cfg.boundary_guard is True


def test_config_from_env_boundary_guard_unset_matches_default(monkeypatch):
    monkeypatch.delenv("TRACEFORK_BOUNDARY_GUARD", raising=False)
    assert TraceforkConfig.from_env().boundary_guard == TraceforkConfig().boundary_guard


# ── ConfinementSpec-lite: writable-roots + network policy (tracefork-bge.17) ─


def test_confinement_none_leaves_open_and_socket_unpatched():
    """The default (`confinement=None`) must leave `builtins.open` and
    `socket.socket.connect` byte-identical to pre-bead behavior."""
    orig_open = builtins.open
    orig_connect = socket.socket.connect
    with BoundaryGuard():
        assert builtins.open is orig_open
        assert socket.socket.connect is orig_connect
    assert builtins.open is orig_open
    assert socket.socket.connect is orig_connect


def test_confinement_blocks_write_outside_writable_roots_allows_inside(tmp_path):
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    outside_file = tmp_path / "outside.txt"
    inside_file = allowed / "inside.txt"
    spec = ConfinementSpec(writable_roots=(str(allowed),))

    with BoundaryGuard(confinement=spec):
        with (
            pytest.raises(ConfinementViolationError, match="writable_roots"),
            open(outside_file, "w"),
        ):
            pass
        with open(inside_file, "w") as f:
            f.write("ok")

    assert inside_file.read_text() == "ok"
    assert not outside_file.exists()


def test_confinement_allows_reads_regardless_of_writable_roots(tmp_path):
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    readable = tmp_path / "readable.txt"
    readable.write_text("hello")
    spec = ConfinementSpec(writable_roots=(str(allowed),))

    with BoundaryGuard(confinement=spec), open(readable) as f:
        assert f.read() == "hello"


def test_confinement_blocks_connect_to_disallowed_host_allows_configured_host():
    """No test here ever makes a real DNS/TCP attempt: the disallowed-host
    case must raise BEFORE the underlying connect is invoked at all, and the
    allowed-host case is routed to a locally-patched fake connect (never the
    real one) so this stays offline/$0."""
    calls: list[object] = []

    def _fake_connect(_self: socket.socket, address: object) -> None:
        calls.append(address)

    spec = ConfinementSpec(allowed_hosts=("allowed.example",))
    with (
        mock.patch.object(socket.socket, "connect", _fake_connect),
        BoundaryGuard(confinement=spec),
    ):
        with pytest.raises(ConfinementViolationError, match="allowed_hosts"):
            socket.socket().connect(("disallowed.example", 80))
        socket.socket().connect(("allowed.example", 80))
    assert calls == [("allowed.example", 80)]


def test_confinement_restores_open_and_socket_connect_on_exit():
    orig_open = builtins.open
    orig_connect = socket.socket.connect
    with BoundaryGuard(confinement=ConfinementSpec()):
        pass
    assert builtins.open is orig_open
    assert socket.socket.connect is orig_connect


def test_confinement_violation_error_is_a_boundary_violation_error():
    """Existing `pytest.raises(BoundaryViolationError, ...)` patterns must
    keep working against the new, more specific error."""
    assert issubclass(ConfinementViolationError, BoundaryViolationError)


# ── ConfinementSpec: every write route, not just builtins.open (tracefork-68m.13) ─

# References taken before any guard is entered, the way a module that did
# `from os import open` at import time would hold them.
_captured_io_open = io.open
_captured_os_open = os.open
_captured_os_rename = os.rename
_CREATE = os.O_WRONLY | os.O_CREAT


class _Box:
    """An allowed `root`, an `outside` directory the guard must protect, and
    descriptors on both that were opened before the guard."""

    def __init__(self, base: Path) -> None:
        self.base = base.resolve()
        self.root = self.base / "Root"
        self.root.mkdir()
        self.outside = self.base / "outside"
        (self.outside / "empty").mkdir(parents=True)
        self.victim = self.outside / "victim"
        self.victim.write_text("v")
        self.new = self.outside / "new"
        self.spec = ConfinementSpec(writable_roots=(str(self.root),))
        self.outside_fd = os.open(self.outside, os.O_RDONLY) if os.name == "posix" else -1
        self.root_fd = os.open(self.root, os.O_RDONLY) if os.name == "posix" else -1

    def close(self) -> None:
        for fd in (self.outside_fd, self.root_fd):
            if fd >= 0:
                os.close(fd)

    def snapshot(self) -> list[tuple[str, int, bytes]]:
        return sorted(
            (p.name, p.lstat().st_mode, p.read_bytes() if p.is_file() else b"")
            for p in [self.outside, *self.outside.rglob("*")]
        )


@pytest.fixture
def box(tmp_path):
    made = _Box(tmp_path)
    yield made
    made.close()


def _posix(name, test):
    mark = pytest.mark.skipif(os.name != "posix", reason="POSIX")
    return pytest.param(test, id=name, marks=mark)


def _needs(name, test):
    mark = pytest.mark.skipif(not hasattr(os, name), reason=f"no os.{name}")
    return pytest.param(test, id=name, marks=mark)


def _assert_write_denied(box: _Box, operation) -> None:
    before = box.snapshot()
    with BoundaryGuard(confinement=box.spec), pytest.raises(ConfinementViolationError) as err:
        operation(box)
    assert err.value.violation_kind == "write"
    assert err.value.declared_writable_roots == box.spec.writable_roots
    assert box.snapshot() == before


@pytest.mark.parametrize(
    "operation",
    [
        pytest.param(lambda b: b.new.write_text("x"), id="pathlib"),
        pytest.param(lambda b: b.new.touch(), id="pathlib-touch"),
        pytest.param(lambda b: io.open(b.new, "w"), id="io.open"),  # noqa: SIM115, UP020
        pytest.param(lambda b: _captured_io_open(b.new, "w"), id="captured-io.open"),  # noqa: SIM115
        pytest.param(lambda b: io.FileIO(b.new, "w"), id="FileIO"),  # noqa: SIM115
        pytest.param(lambda b: os.open(b.new, _CREATE), id="os.open"),
        pytest.param(lambda b: _captured_os_open(b.new, _CREATE), id="captured-os.open"),
        pytest.param(lambda b: os.open(b.victim, os.O_RDONLY | os.O_TRUNC), id="rdonly-trunc"),
        _posix("os.open-dir_fd", lambda b: os.open("new", _CREATE, dir_fd=b.outside_fd)),
        pytest.param(lambda b: sqlite3.connect(b.new), id="sqlite"),
        pytest.param(lambda b: sqlite3.connect(f"file:{b.new}", uri=True), id="sqlite-uri"),
    ],
)
def test_confinement_denies_every_write_open_route(box, operation):
    _assert_write_denied(box, operation)


@pytest.mark.parametrize(
    "operation",
    [
        pytest.param(lambda b: os.remove(b.victim), id="remove"),
        pytest.param(lambda b: b.victim.unlink(), id="pathlib-unlink"),
        _posix("unlink-dir_fd", lambda b: os.unlink("victim", dir_fd=b.outside_fd)),
        pytest.param(lambda b: os.rmdir(b.outside / "empty"), id="rmdir"),
        pytest.param(lambda b: os.mkdir(b.new), id="mkdir"),
        pytest.param(lambda b: os.makedirs(b.new / "deep"), id="makedirs"),
        pytest.param(lambda b: os.rename(b.victim, b.root / "in"), id="rename-inward"),
        pytest.param(lambda b: _captured_os_rename(b.victim, b.root / "in"), id="captured-rename"),
        pytest.param(lambda b: os.replace(b.victim, b.root / "in"), id="replace"),
        pytest.param(lambda b: (b.root / "f").touch() or os.rename(b.root / "f", b.new), id="out"),
        pytest.param(lambda b: os.symlink("x", b.new), id="symlink"),
        _posix("link-source-outside", lambda b: os.link(b.victim, b.root / "hard")),
        _posix("link-outward", lambda b: (b.root / "f").touch() or os.link(b.root / "f", b.new)),
        pytest.param(lambda b: os.truncate(b.victim, 0), id="truncate"),
        pytest.param(lambda b: os.chmod(b.victim, 0), id="chmod"),
        pytest.param(lambda b: os.utime(b.victim, (0, 0)), id="utime"),
        _needs("chown", lambda b: os.chown(b.victim, -1, -1)),
        _needs("chflags", lambda b: os.chflags(b.victim, 0)),
        _needs("setxattr", lambda b: os.setxattr(b.victim, "user.t", b"1")),
        _needs("removexattr", lambda b: os.removexattr(b.victim, "user.t")),
        pytest.param(lambda b: shutil.copy(b.victim, b.new), id="shutil-copy"),
        pytest.param(lambda b: shutil.move(str(b.victim), b.root / "in"), id="shutil-move"),
        pytest.param(lambda b: shutil.rmtree(b.outside), id="shutil-rmtree"),
        pytest.param(lambda b: tempfile.mkstemp(dir=b.outside), id="mkstemp"),
    ],
)
def test_confinement_denies_filesystem_mutations_outside_writable_roots(box, operation):
    _assert_write_denied(box, operation)


def _fork_and_reap() -> None:
    pid = os.fork()
    if pid == 0:
        os._exit(0)
    os.waitpid(pid, 0)


@pytest.mark.parametrize(
    "launch",
    [
        pytest.param(lambda: os.system("exit 0"), id="system"),
        _needs("fork", _fork_and_reap),
        # A missing path: the audit event fires, but nothing can replace this process.
        pytest.param(lambda: os.execv("/nonexistent-tracefork", ["x"]), id="exec"),
        _needs("posix_spawn", lambda: os.posix_spawn(sys.executable, ["p", "-c", ""], {})),
        pytest.param(lambda: os.spawnv(os.P_WAIT, "/nonexistent-tracefork", ["x"]), id="spawnv"),
    ],
)
def test_confinement_denies_launching_a_child_process(box, launch):
    with (
        BoundaryGuard(confinement=box.spec),
        pytest.raises(BoundaryViolationError, match="child process"),
    ):
        launch()


@pytest.mark.parametrize(
    "operation",
    [
        _posix("symlinked-dir", lambda b: (b.root / "out" / "new").write_text("x")),
        _posix("symlinked-file", lambda b: (b.root / "victim-link").write_text("x")),
        pytest.param(lambda b: Path(f"{b.root}/../outside/new").write_text("x"), id="dotdot"),
        pytest.param(lambda b: Path("new").write_text("x"), id="relative"),
    ],
)
def test_confinement_denies_escapes_from_a_writable_root(box, monkeypatch, operation):
    if os.name == "posix":
        os.symlink(box.outside, box.root / "out")
        os.symlink(box.victim, box.root / "victim-link")
    monkeypatch.chdir(box.outside)
    _assert_write_denied(box, operation)


@pytest.mark.skipif(os.name != "posix", reason="symlinks")
def test_confinement_root_swapped_for_a_symlink_does_not_move_the_allowlist(box):
    with BoundaryGuard(confinement=box.spec):
        os.rmdir(box.root)
        os.symlink(box.outside, box.root)
        with pytest.raises(ConfinementViolationError):
            (box.root / "new").write_text("x")
    assert not box.new.exists()


@pytest.mark.skipif(os.name != "posix", reason="POSIX dir_fd and symlinks")
def test_confinement_allows_the_same_operations_inside_a_writable_root(box):
    root = box.root
    os.symlink(box.victim, root / "points-out")
    os.symlink(root, box.base / "alias")
    with BoundaryGuard(confinement=box.spec):
        (root / "a").write_text("1")
        os.rename(root / "a", root / "b")
        os.truncate(root / "b", 0)
        os.chmod(root / "b", 0o600)
        os.utime(root / "b")
        os.link(root / "b", root / "hard")
        (root / "s" / "t").mkdir(parents=True)
        (root / "s" / "f").write_text("1")
        shutil.copy(root / "s" / "f", root / "s" / "g")
        shutil.rmtree(root / "s")
        root.mkdir(exist_ok=True)
        os.close(os.open("via-fd", _CREATE, dir_fd=box.root_fd))
        os.unlink("via-fd", dir_fd=box.root_fd)
        (box.base / "alias" / "through").write_text("1")
        tempfile.NamedTemporaryFile(dir=root).close()
        for database in (root / "db", ":memory:", f"file:{root / 'db'}?mode=ro"):
            sqlite3.connect(database, uri=True).close()
        # Removing a link acts on the link itself; reading is never restricted.
        os.unlink(root / "points-out")
        assert box.victim.read_text() == "v"
        os.close(os.open(box.victim, os.O_RDONLY))
        os.close(os.open("victim", os.O_RDONLY, dir_fd=box.outside_fd))
    assert (root / "through").read_text() == "1"
    assert box.victim.read_text() == "v"


def test_confinement_root_spelling_follows_the_filesystem_case_rules(box):
    """Detected, not assumed from the platform: macOS volumes can be either."""
    other = box.base / "rOOT"
    insensitive = other.exists()
    with BoundaryGuard(confinement=box.spec):
        if insensitive:
            (other / "c").write_text("1")
        else:
            with pytest.raises(ConfinementViolationError):
                (box.base / "rOOT").mkdir()
    assert (box.root / "c").exists() is insensitive


def test_nested_confinements_must_both_allow_a_write(box):
    wide = ConfinementSpec(writable_roots=(str(box.base),))
    with BoundaryGuard(confinement=box.spec):
        with BoundaryGuard(confinement=wide), pytest.raises(ConfinementViolationError):
            box.new.write_text("x")
        (box.root / "ok").write_text("1")
    assert not box.new.exists()


def _entry_points() -> tuple[object, ...]:
    """The private launch and subinterpreter functions replaced while confined."""
    found: list[object] = []
    for module_name in ("_posixsubprocess", "_interpreters", "_xxsubinterpreters"):
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue
        for name in ("fork_exec", "create", "exec", "run_string", "run_func", "call"):
            found.append(getattr(module, name, None))
    return tuple(found)


def _patched_names() -> tuple[object, ...]:
    return (
        *_entry_points(),
        sqlite3.connect,
        sqlite3.dbapi2.connect,
        builtins.open,
        io.open,
        os.open,
        socket.getaddrinfo,
        socket.socket.connect,
        threading.Thread.start,
        sys.dont_write_bytecode,
    )


def test_confinement_restores_everything_after_exit_and_after_an_exception(box, monkeypatch):
    monkeypatch.setattr(sys, "dont_write_bytecode", False)
    before = _patched_names()
    with BoundaryGuard(confinement=box.spec):
        during = _patched_names()
        assert all(
            a is None or a is not b
            for a, b in zip(during, before, strict=True)
            if b not in (builtins.open, io.open, threading.Thread.start, False)
        )
        assert sys.dont_write_bytecode is True
    assert _patched_names() == before
    with pytest.raises(ValueError, match="boom"), BoundaryGuard(confinement=box.spec):
        raise ValueError("boom")
    assert _patched_names() == before
    box.new.write_text("x")  # the installed audit hook is inert again
    assert box.new.read_text() == "x"


def test_confinement_does_not_break_a_lazy_import(box, monkeypatch):
    (box.outside / "tf_lazy_probe.py").write_text("VALUE = 1\n")
    monkeypatch.syspath_prepend(str(box.outside))
    monkeypatch.setattr(sys, "dont_write_bytecode", False)
    monkeypatch.delitem(sys.modules, "tf_lazy_probe", raising=False)
    with BoundaryGuard(confinement=box.spec):
        import tf_lazy_probe

        assert tf_lazy_probe.VALUE == 1
    assert not (box.outside / "__pycache__").exists()


def _run_python(script: str) -> None:
    proc = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=120
    )
    assert proc.returncode == 0, proc.stderr


def test_audit_hook_is_installed_once_and_only_when_confinement_is_used():
    _run_python("""
import sys
added = []
real = sys.addaudithook
sys.addaudithook = lambda hook: (added.append(hook), real(hook))
from tracefork.boundary_guard import BoundaryGuard, ConfinementSpec
with BoundaryGuard():
    pass
assert added == []
for _ in range(2):
    with BoundaryGuard(confinement=ConfinementSpec()):
        pass
assert len(added) == 1, added
""")


def test_confinement_fails_closed_when_an_earlier_audit_hook_vetoes_ours():
    _run_python("""
import os, socket, sys, threading
def veto(event, args):
    if event == "sys.addaudithook":
        raise RuntimeError("no more hooks")
sys.addaudithook(veto)
from tracefork.boundary_guard import BoundaryGuard, BoundaryViolationError, ConfinementSpec
def names():
    return (os.open, socket.getaddrinfo, socket.socket.connect, threading.Thread.start,
            sys.dont_write_bytecode)
before = names()
try:
    with BoundaryGuard(confinement=ConfinementSpec()):
        sys.exit("entered a confinement that cannot be enforced")
except BoundaryViolationError as exc:
    assert "confinement unavailable" in str(exc), exc
assert names() == before
""")


# ── allowed_hosts: names, addresses and every egress call (tracefork-68m.15) ─

_captured_getaddrinfo = socket.getaddrinfo


@pytest.fixture
def listener():
    """A loopback TCP listener; connections complete from its backlog."""
    server = socket.create_server(("127.0.0.1", 0))
    yield server.getsockname()[1]
    server.close()


def _connect(host: str, port: int) -> None:
    socket.create_connection((host, port), timeout=5).close()


def _hosts(*hosts: str) -> BoundaryGuard:
    return BoundaryGuard(confinement=ConfinementSpec(allowed_hosts=hosts))


@pytest.mark.parametrize(
    ("declared", "host"),
    [
        pytest.param(("localhost",), "localhost", id="name"),
        pytest.param(("LocalHost.",), "localhost", id="case-and-trailing-dot"),
        pytest.param(("127.0.0.1",), "127.0.0.1", id="ip"),
        pytest.param(("127.0.0.1", "::1"), "localhost", id="name-of-listed-ips"),
    ],
)
def test_confinement_allows_a_declared_host(listener, declared, host):
    with _hosts(*declared):
        _connect(host, listener)


@pytest.mark.parametrize(
    ("declared", "host", "attempted"),
    [
        pytest.param(("localhost",), "127.0.0.1", "127.0.0.1", id="ip-not-a-name"),
        pytest.param(("localhost",), "example.invalid", "example.invalid", id="other-name"),
        pytest.param(("10.9.9.9",), "localhost", None, id="name-of-unlisted-ip"),
    ],
)
def test_confinement_denies_an_undeclared_host(listener, declared, host, attempted):
    with _hosts(*declared), pytest.raises(ConfinementViolationError) as err:
        _connect(host, listener)
    assert err.value.violation_kind == "connect"
    if attempted is not None:
        assert err.value.attempted == attempted


def test_confinement_permits_the_ips_resolved_for_a_declared_name(listener, monkeypatch):
    """A fake resolver proves the name-to-IP rule offline, and that an
    undeclared name is rejected before any lookup."""
    lookups: list[object] = []

    def _fake_getaddrinfo(host, port, *args, **kwargs):
        lookups.append(host)
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", port))]

    monkeypatch.setattr(socket, "getaddrinfo", _fake_getaddrinfo)
    with _hosts("allowed.example"):
        with pytest.raises(ConfinementViolationError):
            _connect("other.example", listener)
        assert lookups == []
        _connect("allowed.example", listener)
    assert lookups == ["allowed.example"]


def test_confinement_denies_an_address_resolved_outside_the_wrapper(listener):
    with _hosts("localhost"), pytest.raises(ConfinementViolationError):
        address = _captured_getaddrinfo("localhost", listener, socket.AF_INET)[0][4]
        with socket.socket() as sock:
            sock.connect(address)


@pytest.mark.parametrize(
    ("family", "kind", "send"),
    [
        pytest.param(
            socket.AF_INET,
            socket.SOCK_STREAM,
            lambda s, p: s.connect_ex(("127.0.0.1", p)),
            id="connect_ex",
        ),
        pytest.param(
            socket.AF_INET,
            socket.SOCK_DGRAM,
            lambda s, p: s.sendto(b"x", ("127.0.0.1", p)),
            id="sendto",
        ),
        pytest.param(
            socket.AF_INET,
            socket.SOCK_DGRAM,
            lambda s, p: s.sendmsg([b"x"], [], 0, ("127.0.0.1", p)),
            id="sendmsg",
            marks=pytest.mark.skipif(not hasattr(socket.socket, "sendmsg"), reason="sendmsg"),
        ),
        pytest.param(
            socket.AF_INET,
            socket.SOCK_STREAM,
            lambda s, p: s.connect((b"127.0.0.1", p)),
            id="bytes-host",
        ),
        pytest.param(
            socket.AF_INET, socket.SOCK_STREAM, lambda s, p: s.connect(("", p)), id="empty-host"
        ),
        pytest.param(
            socket.AF_INET6,
            socket.SOCK_STREAM,
            lambda s, p: s.connect(("::ffff:127.0.0.1", p)),
            id="ipv4-mapped",
        ),
    ],
)
def test_confinement_checks_every_egress_call(listener, family, kind, send):
    with (
        socket.socket(family, kind) as sock,
        _hosts(),
        pytest.raises(ConfinementViolationError) as err,
    ):
        send(sock, listener)
    assert err.value.violation_kind == "connect"


@pytest.mark.parametrize(("declared", "allowed"), [(("127.0.0.1",), True), ((), False)])
async def test_confinement_applies_to_asyncio_connections_by_ip(listener, declared, allowed):
    with _hosts(*declared):
        if allowed:
            _reader, writer = await asyncio.open_connection("127.0.0.1", listener)
            writer.close()
        else:
            with pytest.raises(ConfinementViolationError):
                await asyncio.open_connection("127.0.0.1", listener)


# ── The checks, called directly ──────────────────────────────────────────────
# Audit-hook frames are not traced by coverage, so the decisions the hook makes
# are also asserted here without entering a guard.


@pytest.mark.parametrize(
    ("event", "args", "error"),
    [
        ("open", ("OUT/f", "w", os.O_WRONLY), ConfinementViolationError),
        ("open", ("OUT/f", "r", os.O_RDONLY), None),
        ("open", (3, "w", os.O_WRONLY), None),
        ("os.rename", ("ROOT/f", "OUT/f", -1, -1), ConfinementViolationError),
        ("os.remove", ("ROOT/f", -1), None),
        ("sqlite3.connect", ("OUT/db",), ConfinementViolationError),
        ("sqlite3.connect", (":memory:",), None),
        # No `uri` flag reaches the hook, so the name itself is checked too.
        ("sqlite3.connect", ("file:OUT/db?mode=ro",), ConfinementViolationError),
        ("socket.connect", (None, ("10.0.0.1", 80)), ConfinementViolationError),
        ("socket.connect", (None, ("::ffff:192.0.2.1", 80)), None),
        ("socket.connect", (None, "/run/other.sock"), ConfinementViolationError),
        ("socket.connect", (None, "/run/declared.sock"), None),
        ("socket.connect", (None, 5), ConfinementViolationError),
        ("socket.sendmsg", (None, None), None),
        ("socket.getaddrinfo", ("10.0.0.1", 80), None),  # an IP is declared
        ("socket.gethostbyname", ("other.example",), None),
        ("os.posix_spawn", ("/bin/true", [], {}), BoundaryViolationError),
        ("os.spawn", (0, "x", [], None), BoundaryViolationError),
        ("os.startfile", ("x", "open"), BoundaryViolationError),
        ("os.startfile/2", ("x", "open", "", None, 1), BoundaryViolationError),
        ("_winapi.CreateProcess", ("x", "x", None), BoundaryViolationError),
        ("subprocess.Popen", ("x", ["x"], None, None), BoundaryViolationError),
        ("socket.gethostbyaddr", ("other.example",), ConfinementViolationError),
        ("socket.getnameinfo", (("::1", 80),), None),
        ("socket.bind", (None, ("0.0.0.0", 0)), None),
        ("open", (3, "r+", os.O_RDWR), None),
        ("os.chmod", (-1, 0, -1), ConfinementViolationError),
        ("builtins.input", (), None),
    ],
)
def test_confinement_audit_decisions(tmp_path, event, args, error):
    root, outside = tmp_path.resolve() / "root", tmp_path.resolve() / "out"
    root.mkdir()
    outside.mkdir()
    args = tuple(
        a.replace("ROOT", str(root)).replace("OUT", str(outside)) if isinstance(a, str) else a
        for a in args
    )
    confinement = _Confinement(
        ConfinementSpec(
            writable_roots=(str(root),), allowed_hosts=("192.0.2.1", "/run/declared.sock")
        )
    )
    if error is None:
        confinement.audit(event, args)
    else:
        with pytest.raises(error):
            confinement.audit(event, args)


# ── Process launch below the audit events (multiprocessing) ──────────────────


@pytest.mark.skipif(os.name != "posix", reason="POSIX start methods")
@pytest.mark.parametrize("method", ["spawn", "forkserver", "fork"])
def test_confinement_denies_multiprocessing(tmp_path, method):
    """'spawn' and 'forkserver' reach `_posixsubprocess.fork_exec`, which raises
    no audit event."""
    _run_python(f"""
import multiprocessing, os
from tracefork.boundary_guard import BoundaryGuard, BoundaryViolationError, ConfinementSpec
escaped = {str(tmp_path / "escaped")!r}
process = multiprocessing.get_context({method!r}).Process(target=os.mkdir, args=(escaped,))
try:
    with BoundaryGuard(confinement=ConfinementSpec()):
        process.start()
except BoundaryViolationError:
    pass
else:
    process.join(60)
    raise SystemExit("child launched; escaped=%s" % os.path.exists(escaped))
assert not os.path.exists(escaped)
""")


@pytest.mark.skipif(os.name != "posix", reason="forkserver")
def test_confinement_denies_a_forkserver_that_is_already_running(tmp_path):
    _run_python(f"""
import multiprocessing, os
from tracefork.boundary_guard import BoundaryGuard, BoundaryViolationError, ConfinementSpec
context = multiprocessing.get_context("forkserver")
warm = context.Process(target=os.getpid)
warm.start()
warm.join(60)
escaped = {str(tmp_path / "escaped")!r}
process = context.Process(target=os.mkdir, args=(escaped,))
try:
    with BoundaryGuard(confinement=ConfinementSpec()):
        process.start()
except BoundaryViolationError:
    pass
else:
    process.join(60)
    raise SystemExit("child launched")
assert not os.path.exists(escaped)
""")


@pytest.mark.skipif(os.name != "posix", reason="_posixsubprocess")
def test_confinement_denies_popen_behind_the_guards_own_patch(box):
    """A `Popen.__init__` taken before the guard skips that patch."""
    popen = subprocess.Popen.__new__(subprocess.Popen)
    init = subprocess.Popen.__init__
    with (
        BoundaryGuard(confinement=box.spec),
        pytest.raises(BoundaryViolationError, match="child process"),
    ):
        init(popen, [sys.executable, "-c", ""])


def test_confinement_denies_subinterpreters(tmp_path):
    """Audit hooks are per interpreter, so code in another one is unchecked."""
    _run_python(f"""
import sys
from tracefork.boundary_guard import BoundaryGuard, BoundaryViolationError, ConfinementSpec
interpreters = __import__("_interpreters" if sys.version_info >= (3, 13) else "_xxsubinterpreters")
run = "exec" if hasattr(interpreters, "exec") else "run_string"
made_before = interpreters.create()
code = "open(" + repr({str(tmp_path / "escaped")!r}) + ", 'w').close()"
use = lambda: getattr(interpreters, run)(made_before, code)
for operation in (lambda: interpreters.create(), use):
    try:
        with BoundaryGuard(confinement=ConfinementSpec()):
            operation()
    except BoundaryViolationError:
        pass
    else:
        raise SystemExit("subinterpreter allowed")
import os
assert not os.path.exists({str(tmp_path / "escaped")!r})
""")


# ── Descriptors, symlink metadata and AF_UNIX ────────────────────────────────


@pytest.mark.skipif(os.name != "posix", reason="fd-based metadata calls")
@pytest.mark.parametrize(
    "operation",
    [
        pytest.param(lambda fd: os.fchmod(fd, 0), id="fchmod"),
        pytest.param(lambda fd: os.chmod(fd, 0), id="chmod-fd"),
        pytest.param(lambda fd: os.utime(fd, (0, 0)), id="utime-fd"),
        pytest.param(lambda fd: os.fchown(fd, -1, -1), id="fchown"),
        _needs("setxattr", lambda fd: os.setxattr(fd, "user.t", b"1")),
        _needs("removexattr", lambda fd: os.removexattr(fd, "user.t")),
    ],
)
def test_confinement_denies_metadata_changes_through_a_read_only_fd(box, operation):
    before = box.victim.stat()

    def _through_fd(b: _Box) -> None:
        fd = os.open(b.victim, os.O_RDONLY)
        try:
            operation(fd)
        finally:
            os.close(fd)

    _assert_write_denied(box, _through_fd)
    assert box.victim.stat().st_mtime_ns == before.st_mtime_ns


@pytest.mark.skipif(os.name != "posix", reason="fd-based metadata calls")
def test_confinement_fd_changes_inside_a_root_and_unresolvable_fds(box):
    reader, writer = os.pipe()
    try:
        with BoundaryGuard(confinement=box.spec):
            with (box.root / "f").open("w") as handle:
                os.fchmod(handle.fileno(), 0o600)
                os.utime(handle.fileno())
                os.ftruncate(handle.fileno(), 0)
            with pytest.raises(ConfinementViolationError):
                os.fchmod(reader, 0o600)
    finally:
        os.close(reader)
        os.close(writer)


@pytest.mark.skipif(os.utime not in os.supports_follow_symlinks, reason="follow_symlinks")
@pytest.mark.parametrize(
    "operation",
    [
        pytest.param(lambda p: os.utime(p, (1, 1), follow_symlinks=False), id="utime"),
        pytest.param(lambda p: os.chown(p, -1, -1, follow_symlinks=False), id="chown"),
        pytest.param(lambda p: os.lchown(p, -1, -1), id="lchown"),
        _needs("lchmod", lambda p: os.lchmod(p, 0o700)),
        pytest.param(
            lambda p: os.link(p, p.parent / "Root" / "h", follow_symlinks=False), id="link"
        ),
    ],
)
def test_confinement_denies_metadata_changes_on_an_outside_link_into_a_root(box, operation):
    (box.root / "target").write_text("t")
    link = box.base / "outside-link"
    os.symlink(box.root / "target", link)
    before = link.lstat()
    with BoundaryGuard(confinement=box.spec), pytest.raises(ConfinementViolationError):
        operation(link)
    assert link.lstat().st_mtime_ns == before.st_mtime_ns


@pytest.mark.skipif(os.name != "posix", reason="symlinks")
def test_confinement_allows_metadata_on_a_root_declared_through_a_symlink(box):
    alias = box.base / "alias"
    os.symlink(box.root, alias)
    with BoundaryGuard(confinement=ConfinementSpec(writable_roots=(str(alias),))):
        os.utime(alias)
        with pytest.raises(ConfinementViolationError):
            os.remove(alias)  # the link itself is outside every root
    assert alias.is_symlink()


@pytest.mark.skipif(not hasattr(socket, "AF_UNIX"), reason="AF_UNIX")
@pytest.mark.parametrize(
    "as_address",
    [
        pytest.param(str, id="str"),
        pytest.param(str.encode, id="bytes"),
        pytest.param(lambda s: bytearray(s.encode()), id="bytearray"),
        pytest.param(lambda s: memoryview(s.encode()), id="memoryview"),
        pytest.param(lambda s: array.array("b", s.encode()), id="array"),
    ],
)
def test_confinement_checks_af_unix_bind(monkeypatch, as_address):
    # A short base: AF_UNIX paths are limited to about 100 bytes.
    with tempfile.TemporaryDirectory(dir="/tmp") as name:
        base = Path(name).resolve()
        (base / "r").mkdir()
        monkeypatch.chdir(base)
        spec = ConfinementSpec(writable_roots=(str(base / "r"),))
        with (
            socket.socket(socket.AF_UNIX) as outside,
            socket.socket(socket.AF_UNIX) as inside,
            BoundaryGuard(confinement=spec),
        ):
            inside.bind(as_address("r/s"))
            with pytest.raises(ConfinementViolationError):
                outside.bind(as_address("s"))
        assert not (base / "s").exists()


@pytest.mark.skipif(not hasattr(socket, "AF_UNIX"), reason="AF_UNIX")
def test_confinement_denies_an_af_unix_bind_address_it_cannot_read():
    confinement = _Confinement(ConfinementSpec())
    with socket.socket(socket.AF_UNIX) as sock, pytest.raises(ConfinementViolationError):
        confinement.audit("socket.bind", (sock, 5))


@pytest.mark.skipif(os.name != "posix", reason="symlinks")
@pytest.mark.parametrize(
    "operation",
    [
        pytest.param(lambda p: os.utime(p, (1, 1)), id="utime"),
        pytest.param(lambda p: os.chmod(p, 0), id="chmod"),
    ],
)
def test_confinement_denies_metadata_changes_through_a_link_that_leaves_a_root(box, operation):
    link = box.root / "link"
    os.symlink(box.victim, link)
    before = box.victim.stat()
    _assert_write_denied(box, lambda b: operation(link))
    after = box.victim.stat()
    assert (after.st_mode, after.st_mtime_ns) == (before.st_mode, before.st_mtime_ns)


# ── References taken during the window ───────────────────────────────────────


def _unresolvable(_fd: int) -> str:
    raise OSError("no path for this descriptor")


def _window_references() -> dict[str, object]:
    """What a module first imported now would hold after `from x import y`."""
    found: dict[str, object] = {
        "os.open": os.open,
        "getaddrinfo": socket.getaddrinfo,
        "connect": socket.socket.connect,
        "sleep": time.sleep,
        "monotonic": time.monotonic,
        "random": random.random,
    }
    for module_name in ("_posixsubprocess", "_interpreters", "_xxsubinterpreters"):
        with contextlib.suppress(ImportError):
            module = importlib.import_module(module_name)
            for name in ("fork_exec", "create"):
                if hasattr(module, name):
                    found[f"{module_name}.{name}"] = getattr(module, name)
    return found


@pytest.mark.parametrize(
    "confinement",
    [pytest.param(None, id="unconfined"), pytest.param(ConfinementSpec(), id="confined")],
)
def test_references_taken_during_the_window_are_inert_after_exit(box, confinement, monkeypatch):
    with BoundaryGuard(confinement=confinement):
        held = _window_references()
    held["getaddrinfo"]("127.0.0.1", 80)
    held["sleep"](0)
    held["monotonic"]()
    held["random"]()
    if os.name == "posix":
        # A dir_fd that cannot be resolved is refused only while confined.
        monkeypatch.setattr("tracefork.boundary_guard._fd_path", _unresolvable)
        os.close(held["os.open"]("new", _CREATE, dir_fd=box.outside_fd))
        assert box.new.exists()
    with socket.create_server(("127.0.0.1", 0)) as server, socket.socket() as sock:
        held["connect"](sock, server.getsockname())
    for name, function in held.items():
        if name.startswith("_"):
            # Called with no arguments, the real function rejects the call.
            try:
                made = function()
            except TypeError:
                continue
            importlib.import_module(name.split(".")[0]).destroy(made)


def test_references_taken_in_an_earlier_window_obey_the_current_one(box):
    with BoundaryGuard(confinement=ConfinementSpec(allowed_hosts=("other.example",))):
        held = _window_references()
    spec = ConfinementSpec(writable_roots=(str(box.root),), allowed_hosts=("localhost",))
    with BoundaryGuard(confinement=spec):
        infos = held["getaddrinfo"]("localhost", 80, type=socket.SOCK_STREAM)
        with socket.socket(infos[0][0], socket.SOCK_DGRAM) as sock:
            sock.connect(infos[0][4])  # the resolution counts for this window
        with pytest.raises(BoundaryViolationError):
            held["sleep"](0)
        if os.name == "posix":
            with pytest.raises(ConfinementViolationError):
                held["os.open"]("new", _CREATE, dir_fd=box.outside_fd)
    assert not box.new.exists()


# ── SQLite URIs, parsed as SQLite parses them ────────────────────────────────


@pytest.mark.parametrize(
    "database",
    [
        pytest.param("file:{new}?mo\tde=ro", id="tab-in-key"),
        pytest.param("file:{new}?mode=r\no", id="newline-in-value"),
        pytest.param("file:{new}?mode=rwc&mode=ro", id="repeated-mode"),
        pytest.param("file:{new}?mode=ro%00&mode=rwc", id="nul"),
        pytest.param("file:{new}?x=1#&mode=ro", id="mode-in-fragment"),
        pytest.param("file:{new}?MODE=ro", id="key-case"),
        pytest.param("file://elsewhere{new}?mode=ro", id="authority"),
    ],
)
def test_confinement_is_not_fooled_by_a_sqlite_uri(box, database):
    _assert_write_denied(box, lambda b: sqlite3.connect(database.format(new=b.new), uri=True))


@pytest.mark.parametrize(
    "connect",
    [
        pytest.param(lambda name: sqlite3.connect(name), id="no-uri"),
        pytest.param(lambda name: sqlite3.connect(name, uri=False), id="uri-false"),
        pytest.param(lambda name: sqlite3.Connection(name), id="Connection"),
    ],
)
def test_confinement_checks_the_literal_filename_without_uri(box, monkeypatch, connect):
    monkeypatch.chdir(box.outside)
    _assert_write_denied(box, lambda b: connect("file:x?mode=ro"))


@pytest.mark.parametrize(
    "database",
    ["file:/x\ty?mode=ro", "file:/x\ny?mode=ro", "file:/x\x7f?mode=ro", "file:/x?mode=ro%00"],
)
def test_sqlite_uri_with_a_control_character_cannot_be_judged(database):
    with pytest.raises(ValueError, match="control character"):
        _sqlite_uri_target(database)


@pytest.mark.skipif(os.name != "posix", reason="symlinks")
def test_confinement_checks_the_literal_filename_through_a_symlink(box, monkeypatch):
    (box.outside / "sub").mkdir()
    os.symlink(box.outside / "empty", box.root / "l")
    monkeypatch.chdir(box.root)
    # No directory by either the kernel's or `normpath`'s reading, but SQLite
    # drops "file:a/..", follows `l`, and lands in outside/sub.
    _assert_write_denied(box, lambda b: sqlite3.connect("file:a/../l/../sub/db?mode=ro"))


def test_confinement_allows_read_only_and_memory_sqlite_uris(box, monkeypatch):
    sqlite3.connect(box.outside / "data.db").close()
    monkeypatch.chdir(box.outside)
    before = box.snapshot()
    with BoundaryGuard(confinement=box.spec):
        sqlite3.connect("file::memory:?cache=shared", uri=True).close()
        sqlite3.connect("file:data.db?mode=ro", uri=True).close()
        sqlite3.dbapi2.connect("file:data.db?mode=ro", uri=True).close()
        sqlite3.connect(f"file://localhost{box.outside}/data.db?mode=ro", uri=True).close()
        # Without the flag this is a filename, here one outside every root.
        with pytest.raises(ConfinementViolationError):
            sqlite3.Connection(f"file:{box.outside}/data.db?mode=ro")
    assert box.snapshot() == before


# ── Reverse lookups ──────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "lookup",
    [
        pytest.param(lambda: socket.gethostbyaddr("192.0.2.7"), id="gethostbyaddr-ip"),
        pytest.param(lambda: socket.gethostbyaddr("other.invalid"), id="gethostbyaddr-name"),
        pytest.param(lambda: socket.getnameinfo(("192.0.2.7", 80), 0), id="getnameinfo"),
        pytest.param(lambda: socket.gethostbyname_ex("other.invalid"), id="gethostbyname_ex"),
    ],
)
def test_confinement_denies_looking_up_an_undeclared_host(lookup):
    with _hosts("allowed.example"), pytest.raises(ConfinementViolationError) as err:
        lookup()
    assert err.value.violation_kind == "connect"


def test_confinement_allows_reverse_lookups_of_this_machine_and_declared_addresses():
    with _hosts("192.0.2.7"):
        socket.getnameinfo(("192.0.2.7", 80), socket.NI_NUMERICHOST | socket.NI_NUMERICSERV)
        socket.getnameinfo(("127.0.0.1", 80), socket.NI_NUMERICHOST | socket.NI_NUMERICSERV)
        with contextlib.suppress(OSError):
            socket.gethostbyaddr("127.0.0.1")
        socket.getfqdn()
