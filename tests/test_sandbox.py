"""The OS-sandbox tier: the broker, fail-closed behaviour, and the CLI. All offline
($0): fake transports or a loopback model server."""

from __future__ import annotations

import os
import struct
import sys
import time
from pathlib import Path

import httpx2
import pytest
from typer.testing import CliRunner

from tests import sandbox_agents
from tests.fakes import ScriptedFakeLLM
from tests.sandbox_support import (
    MUTATED,
    TAIL,
    ModelServer,
    StandIn,
    assert_all_reaped,
    build_tape,
    read_json,
    require_backend,
    track_processes,
)
from tracefork import _sandbox_child, sandbox
from tracefork.boundary_guard import ConfinementSpec, ConfinementViolationError
from tracefork.cli import app
from tracefork.constants import (
    CONFINEMENT_TIER_DECLARED,
    CONFINEMENT_TIER_LANDLOCK,
    CONFINEMENT_TIER_SEATBELT,
)
from tracefork.fork import (
    BranchSpec,
    CoalitionSpec,
    ForkEngine,
    MissingCredentialError,
    StepIntervention,
)
from tracefork.nondet import DivergenceError
from tracefork.sandbox import (
    SandboxAgentError,
    SandboxError,
    SandboxOptions,
    SandboxProtocolError,
    SandboxTimeoutError,
    SandboxUnavailableError,
)
from tracefork.store import TapeStore

FAKE_KEY = "sk-ant-fake-parent-only-4c2e"
OS_TIER = CONFINEMENT_TIER_SEATBELT if sys.platform == "darwin" else CONFINEMENT_TIER_LANDLOCK


@pytest.fixture
def backend():
    return require_backend()


@pytest.fixture
def server(monkeypatch):
    model = ModelServer()
    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_KEY)
    monkeypatch.setenv("ANTHROPIC_BASE_URL", model.url)
    yield model
    model.close()


def _fork(agent, step=0, **kwargs):
    kwargs.setdefault("sandbox", SandboxOptions(timeout_s=60))
    return ForkEngine.fork(build_tape(), BranchSpec(step, MUTATED), agent, **kwargs)


# ── parity ──────────────────────────────────────────────────────────────────


def test_sandboxed_fork_matches_unsandboxed_branch(backend):
    tape = build_tape()

    def run(box):
        return ForkEngine.fork(
            tape,
            BranchSpec(0, MUTATED),
            sandbox_agents.conversation_agent,
            post_fork_transport=ScriptedFakeLLM(list(TAIL)),
            sandbox=box,
        )

    plain, boxed = run(None), run(SandboxOptions())
    assert boxed.branch_digest == plain.branch_digest
    assert (boxed.prefix_replayed, boxed.tail_recorded) == (0, 2)
    assert boxed.confinement_tier == OS_TIER == backend.tier


def test_sandboxed_coalition_fork_matches_unsandboxed_branch(backend):
    tape = build_tape()
    spec = CoalitionSpec((StepIntervention(0, MUTATED), StepIntervention(2, MUTATED)))

    def run(box):
        return ForkEngine.fork_coalition(
            tape,
            spec,
            "tests.sandbox_agents:conversation_agent" if box else sandbox_agents.conversation_agent,
            post_fork_transport=ScriptedFakeLLM(list(TAIL)),
            sandbox=box,
        )

    plain, boxed = run(None), run(SandboxOptions())
    assert boxed.branch_digest == plain.branch_digest
    assert boxed.confinement_tier == OS_TIER


def test_string_agent_without_sandbox_is_refused():
    with pytest.raises(TypeError, match="sandbox"):
        _fork("tests.sandbox_agents:conversation_agent", sandbox=None)


# ── the key stays in the parent ─────────────────────────────────────────────


def test_credential_reaches_the_model_and_never_the_child(backend, server, tmp_path, monkeypatch):
    out = tmp_path / "seen.json"
    monkeypatch.setenv("TF_SB_OUT", str(out))
    branch = _fork(
        sandbox_agents.reporting_agent,
        confinement=ConfinementSpec(writable_roots=(str(tmp_path),), allowed_hosts=("127.0.0.1",)),
        sandbox=SandboxOptions(pass_env=("TF_SB_OUT",)),
    )
    seen = read_json(out)
    assert seen["pid"] != os.getpid()
    assert FAKE_KEY not in out.read_text()
    assert "ANTHROPIC_API_KEY" not in seen["environ"]
    assert "ANTHROPIC_BASE_URL" not in seen["environ"]
    assert seen["base_url"].startswith("https://sandbox.invalid")
    assert len(server.requests) == branch.tail_recorded == 2
    for path, headers, body in server.requests:
        assert path == "/v1/messages"
        assert FAKE_KEY in headers.get("x-api-key", "") + headers.get("authorization", "")
        assert FAKE_KEY.encode() not in body


def test_undeclared_host_sends_nothing(backend, server):
    with pytest.raises(ConfinementViolationError) as caught:
        _fork(sandbox_agents.conversation_agent)
    assert caught.value.violation_kind == "connect"
    assert caught.value.attempted == "127.0.0.1"
    assert server.requests == []


@pytest.mark.parametrize("agent", ["models_list_agent", "other_origin_agent"])
def test_disallowed_path_or_origin_sends_nothing(backend, server, agent):
    with pytest.raises(ConfinementViolationError):
        _fork(
            getattr(sandbox_agents, agent),
            step=1,
            confinement=ConfinementSpec(allowed_hosts=("127.0.0.1",)),
        )
    assert server.requests == []


def test_parent_errors_surface_even_if_the_agent_swallows_them(backend, monkeypatch):
    started = track_processes(monkeypatch)
    with pytest.raises(MissingCredentialError):
        _fork(
            sandbox_agents.swallowing_agent,
            confinement=ConfinementSpec(allowed_hosts=("api.anthropic.com",)),
        )
    with pytest.raises(DivergenceError):
        _fork(sandbox_agents.divergent_agent, step=1)
    assert_all_reaped(started)


def test_child_violation_is_reported_with_the_parents_spec(backend, tmp_path, monkeypatch):
    monkeypatch.setenv("TF_SB_OUT", str(tmp_path / "outside"))
    with pytest.raises(ConfinementViolationError) as caught:
        _fork(
            sandbox_agents.writing_outside_agent,
            step=2,
            sandbox=SandboxOptions(pass_env=("TF_SB_OUT",)),
        )
    assert caught.value.violation_kind == "write"
    assert caught.value.attempted.endswith("outside")
    assert caught.value.declared_writable_roots == ()


def test_agent_exception_is_reported(backend):
    with pytest.raises(SandboxAgentError, match="KeyError.*boom-marker"):
        _fork(sandbox_agents.printing_crash_agent, step=2)


def test_api_error_shows_type_and_status_only(backend):
    class Unauthorized(ScriptedFakeLLM):
        def handle_request(self, request):
            return httpx2.Response(401, json={"error": {"message": "echoed-secret"}})

    with pytest.raises(SandboxAgentError) as caught:
        _fork(sandbox_agents.body_printing_agent, post_fork_transport=Unauthorized([]))
    assert (caught.value.error_type, caught.value.status) == ("AuthenticationError", 401)
    assert "echoed-secret" not in str(caught.value)


def test_time_spent_in_model_calls_does_not_count_against_the_timeout(monkeypatch):
    class Slow(ScriptedFakeLLM):
        def handle_request(self, request):
            time.sleep(3)
            return super().handle_request(request)

    # A stand-in child starts at once, so the timeout can be short and still not
    # depend on how long a real one takes to import.
    monkeypatch.setenv("TF_SB_MODE", "two_requests")
    monkeypatch.setenv("TF_SB_BODY", build_tape().exchanges[0][0].decode())
    branch = _fork(
        sandbox_agents.hostile_agent,
        post_fork_transport=Slow(list(TAIL)),
        sandbox=SandboxOptions(
            timeout_s=2, pass_env=("TF_SB_MODE", "TF_SB_BODY"), backend=StandIn()
        ),
    )
    assert branch.tail_recorded == 1


@pytest.mark.parametrize("seconds", [0, -1, float("nan"), float("inf")])
def test_nonsense_timeout_is_refused(seconds):
    with pytest.raises(SandboxError, match="timeout_s"):
        SandboxOptions(timeout_s=seconds)


# ── a hostile or broken child ───────────────────────────────────────────────


@pytest.mark.parametrize(
    ("mode", "error", "match"),
    [
        ("exit3", SandboxProtocolError, "exit code 3(.|\n)*last words"),
        ("exit0", SandboxProtocolError, "exit code 0"),
        ("sigkill", SandboxProtocolError, "SIGKILL"),
        ("hang", SandboxTimeoutError, "timed out"),
        ("output_flood", SandboxTimeoutError, "timed out"),
        ("partial", SandboxProtocolError, "partial"),
        ("oversized_header", SandboxProtocolError, "too large"),
        ("oversized_body", SandboxProtocolError, "too large"),
        ("nested", SandboxProtocolError, "malformed"),
        ("bad_utf8", SandboxProtocolError, "malformed"),
        ("wrong_types", SandboxProtocolError, "malformed"),
        ("extra_key", SandboxProtocolError, "malformed"),
        ("unknown_kind", SandboxProtocolError, "malformed"),
        ("second_ready", SandboxProtocolError, "ready"),
        ("bad_header_value", SandboxProtocolError, "malformed"),
        ("surrogate_url", SandboxProtocolError, "malformed"),
        ("idna_url", SandboxProtocolError, "malformed"),
        ("surrogate_method", SandboxProtocolError, "malformed"),
        ("forged_draws", SandboxProtocolError, "malformed"),
        ("pickle", SandboxProtocolError, "malformed"),
        ("flood", SandboxProtocolError, "more than 3 requests"),
        ("non_reading", SandboxTimeoutError, "timed out"),
    ],
)
def test_broken_child_is_an_error_and_leaves_nothing(tmp_path, monkeypatch, mode, error, match):
    # Only "flood" needs the agent's client, so only it needs a real child.
    box = require_backend() if mode == "flood" else StandIn()
    started = track_processes(monkeypatch)
    marker = tmp_path / "unpickled"
    monkeypatch.setenv("TF_SB_MODE", mode)
    monkeypatch.setenv("TF_SB_OUT", str(marker))
    monkeypatch.setenv("TF_SB_BODY", build_tape().exchanges[0][0].decode())
    big = MUTATED.replace(b"Response mutated", b"y" * (4 * 1024 * 1024))
    quick = mode in ("hang", "output_flood", "non_reading")
    with pytest.raises(error, match=match):
        ForkEngine.fork(
            build_tape(),
            BranchSpec(
                0 if mode in ("flood", "non_reading") else 2,
                big if mode == "non_reading" else MUTATED,
            ),
            sandbox_agents.hostile_agent,
            post_fork_transport=ScriptedFakeLLM(list(TAIL)),
            sandbox=SandboxOptions(
                pass_env=("TF_SB_MODE", "TF_SB_OUT", "TF_SB_BODY"),
                timeout_s=1 if quick else 60,
                max_requests=3,
                backend=box,
            ),
        )
    assert not marker.exists()
    assert len(started) == 1
    assert_all_reaped(started)


@pytest.mark.parametrize("mode", ["exit3", "surrogate_url"])
def test_a_confined_child_that_breaks_the_protocol_is_an_error(backend, monkeypatch, mode):
    started = track_processes(monkeypatch)
    monkeypatch.setenv("TF_SB_MODE", mode)
    with pytest.raises(SandboxProtocolError):
        _fork(
            sandbox_agents.hostile_agent,
            step=2,
            sandbox=SandboxOptions(pass_env=("TF_SB_MODE",), timeout_s=60),
        )
    assert_all_reaped(started)


def test_interrupt_in_the_parent_kills_the_child(backend, monkeypatch):
    started = track_processes(monkeypatch)

    class Interrupted(ScriptedFakeLLM):
        def handle_request(self, request):
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        _fork(sandbox_agents.conversation_agent, post_fork_transport=Interrupted([]))
    assert_all_reaped(started)


# ── refusals before anything runs ───────────────────────────────────────────


class _Holder:
    def method(self, client):
        pass


def test_agent_spec_accepts_only_importable_functions():
    spec = "tests.sandbox_agents:conversation_agent"
    assert sandbox.agent_spec(spec) == spec
    assert sandbox.agent_spec(sandbox_agents.conversation_agent) == spec

    def closure(client):
        pass

    main = type(sys)("__main__")
    for bad in (lambda c: None, closure, _Holder().method, _Holder(), "no_colon", "a b:fn"):
        with pytest.raises(SandboxError):
            sandbox.agent_spec(bad)
    closure.__module__, closure.__qualname__ = main.__name__, "closure"
    with pytest.raises(SandboxError, match="__main__"):
        sandbox.agent_spec(closure)


def test_roots_that_would_defeat_the_sandbox_are_refused(backend, tmp_path, monkeypatch):
    started = track_processes(monkeypatch)
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    bad_writable = [
        Path(sys.prefix).parent,  # holds the running environment
        Path(sandbox.__file__).parent,  # tracefork itself
        tmp_path / "missing",
        home,
    ]
    for root in bad_writable:
        with pytest.raises(SandboxError, match="writable root"):
            _fork(
                sandbox_agents.conversation_agent,
                step=2,
                confinement=ConfinementSpec(writable_roots=(str(root),)),
            )
    for root in (home, tmp_path, "/", tmp_path / "missing"):
        with pytest.raises(SandboxError, match="read"):
            _fork(
                sandbox_agents.conversation_agent,
                step=2,
                sandbox=SandboxOptions(readable_roots=(str(root),)),
            )
    with pytest.raises(SandboxError, match="ANTHROPIC_API_KEY"):
        _fork(
            sandbox_agents.conversation_agent,
            step=2,
            sandbox=SandboxOptions(pass_env=("ANTHROPIC_API_KEY",)),
        )
    assert started == []


# ── fail closed ─────────────────────────────────────────────────────────────


class _FakeBackend:
    name = "fake"
    tier = "os-fake"

    def __init__(self, reason=None, argv=None):
        self._reason, self._argv = reason, argv

    def unavailable_reason(self):
        return self._reason

    def command(self, plan, argv):
        return self._argv or argv


@pytest.mark.parametrize(
    "fake",
    [
        _FakeBackend(reason="no kernel support"),
        _FakeBackend(argv=[sys.executable, "-c", "pass"]),
        _FakeBackend(argv=["/nonexistent-sandbox-tool"]),
        _FakeBackend(),  # runs the child but confines nothing
    ],
    ids=["unavailable", "exits-early", "missing-tool", "never-engages"],
)
def test_backend_that_cannot_confine_fails_closed(fake, monkeypatch, tmp_path):
    started = track_processes(monkeypatch)
    monkeypatch.setenv("TF_SB_OUT", str(tmp_path / "ran"))
    with pytest.raises(SandboxUnavailableError):
        _fork(
            sandbox_agents.writing_outside_agent,
            step=2,
            confinement=ConfinementSpec(writable_roots=(str(tmp_path),)),
            sandbox=SandboxOptions(backend=fake, pass_env=("TF_SB_OUT",)),
        )
    assert not (tmp_path / "ran").exists()
    assert_all_reaped(started)


@pytest.mark.parametrize("abi", [0, 1, 2])
def test_old_landlock_abi_is_unavailable(monkeypatch, abi):
    monkeypatch.setattr(sandbox.sys, "platform", "linux")
    monkeypatch.setattr(sandbox.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(sandbox, "landlock_abi", lambda: abi)
    assert "ABI" in sandbox.LandlockBackend().unavailable_reason()


def test_unknown_architecture_is_unavailable(monkeypatch):
    monkeypatch.setattr(sandbox.sys, "platform", "linux")
    monkeypatch.setattr(sandbox.platform, "machine", lambda: "riscv64")
    monkeypatch.setattr(sandbox, "landlock_abi", lambda: 6)
    assert "riscv64" in sandbox.LandlockBackend().unavailable_reason()


def test_each_backend_is_unavailable_on_the_other_platform(monkeypatch):
    monkeypatch.setattr(sandbox.sys, "platform", "win32")
    for backend in (sandbox.SeatbeltBackend(), sandbox.LandlockBackend()):
        assert backend.unavailable_reason()
    assert sandbox.default_backend().unavailable_reason()


def test_tier_constants_are_distinct_and_the_old_ones_unchanged():
    assert CONFINEMENT_TIER_DECLARED == "declared-allowlist-v1"
    assert CONFINEMENT_TIER_SEATBELT == "os-seatbelt-v1"
    assert CONFINEMENT_TIER_LANDLOCK == "os-landlock-seccomp-v1"


# ── Linux ruleset and seccomp program, checked on any platform ──────────────


def test_landlock_rights_follow_the_abi():
    truncate, ioctl_dev = 1 << 14, 1 << 15
    handled, scoped, size = _sandbox_child.landlock_ruleset(3)
    assert handled & truncate and not handled & ioctl_dev
    assert (scoped, size) == (0, 8)
    assert _sandbox_child.landlock_ruleset(4)[1:] == (0, 16)
    assert _sandbox_child.landlock_ruleset(5)[0] & ioctl_dev
    assert _sandbox_child.landlock_ruleset(6)[1:] == (3, 24)
    with pytest.raises(RuntimeError):
        _sandbox_child.landlock_ruleset(2)


def _run_bpf(program, nr, arch, args=()):
    data = struct.pack("<iIQ6Q", nr, arch, 0, *(list(args) + [0] * (6 - len(args))))
    acc = pc = 0
    while True:
        code, jt, jf, k = program[pc]
        pc += 1
        if code == 0x20:
            acc = struct.unpack_from("<I", data, k)[0]
        elif code == 0x54:
            acc &= k
        elif code in (0x15, 0x35, 0x45):
            hit = {0x15: acc == k, 0x35: acc >= k, 0x45: bool(acc & k)}[code]
            pc += jt if hit else jf
        elif code == 0x06:
            return k
        else:
            raise AssertionError(f"unknown opcode {code:#x}")


_ALLOW, _EPERM, _ENOSYS, _KILL = 0x7FFF0000, 0x00050001, 0x00050026, 0x80000000
_NUMBERS = {
    "x86_64": (
        0xC000003E,
        {
            "read": 0,
            "socket": 41,
            "connect": 42,
            "socketpair": 53,
            "clone": 56,
            "fork": 57,
            "execve": 59,
            "kill": 62,
            "fcntl": 72,
            "ioctl": 16,
            "ptrace": 101,
            "tgkill": 234,
            "prlimit64": 302,
            "chmod": 90,
            "shmget": 29,
            "clone3": 435,
            "io_uring_setup": 425,
            "unshare": 272,
            "setns": 308,
            "personality": 135,
            "name_to_handle_at": 303,
            "inotify_add_watch": 254,
            "prctl": 157,
            "iopl": 172,
            "ioperm": 173,
        },
    ),
    "aarch64": (
        0xC00000B7,
        {
            "read": 63,
            "socket": 198,
            "connect": 203,
            "socketpair": 199,
            "clone": 220,
            "execve": 221,
            "kill": 129,
            "fcntl": 25,
            "ioctl": 29,
            "ptrace": 117,
            "tgkill": 131,
            "prlimit64": 261,
            "fchmodat": 53,
            "shmget": 194,
            "clone3": 435,
            "io_uring_setup": 425,
            "unshare": 97,
            "setns": 268,
            "personality": 92,
            "name_to_handle_at": 264,
            "inotify_add_watch": 27,
            "prctl": 167,
        },
    ),
}


@pytest.mark.parametrize("machine", ["x86_64", "aarch64"])
def test_seccomp_program(machine):
    audit_arch, nr = _NUMBERS[machine]
    program = _sandbox_child.seccomp_program(machine, 4242)

    def run(name, *args):
        return _run_bpf(program, nr[name], audit_arch, args)

    assert _run_bpf(program, nr["read"], 0x40000003) == _KILL
    assert run("read") == _ALLOW
    for name in ("socket", "connect", "execve", "ptrace", "shmget", "io_uring_setup"):
        assert run(name) == _EPERM, name
    assert run("chmod" if machine == "x86_64" else "fchmodat") == _EPERM
    if machine == "x86_64":
        assert run("fork") == _EPERM
        assert _run_bpf(program, 0x40000000 + 41, audit_arch) == _EPERM  # x32
    assert run("clone3") == _ENOSYS
    assert run("clone", 0x00010000 | 0x100) == _ALLOW
    assert run("clone", 0x00000011) == _EPERM
    for namespace in (0x20000, 0x10000000, 0x40000000):
        assert run("clone", 0x00010000 | namespace) == _EPERM
    for name in ("unshare", "setns", "personality", "name_to_handle_at", "inotify_add_watch"):
        assert run(name) == _EPERM, name
    if machine == "x86_64":
        assert run("iopl") == run("ioperm") == _EPERM
    assert run("prctl", 1) == _EPERM  # PR_SET_PDEATHSIG
    assert run("prctl", 15) == _ALLOW  # PR_SET_NAME
    assert _run_bpf(program, 470, audit_arch) == _ENOSYS  # newer than the filter
    for cmd in (1024, 1026):
        assert run("fcntl", 3, cmd) == _EPERM
    for cmd in (0x40086602, 0x401C5820):
        assert run("ioctl", 0, cmd) == _EPERM
    assert run("socketpair", 1, 1 | 0o2000000) == _ALLOW
    assert run("socketpair", 1, 2) == _EPERM
    assert run("socketpair", 2, 1) == _EPERM
    for name in ("kill", "tgkill"):
        assert run(name, 4242) == _ALLOW
        for target in (1, 0, 0xFFFFFFFF):
            assert run(name, target) == _EPERM
    assert run("prlimit64", 0) == run("prlimit64", 4242) == _ALLOW
    assert run("prlimit64", 1) == _EPERM
    for cmd in (8, 10, 15):  # F_SETOWN, F_SETSIG, F_SETOWN_EX
        assert run("fcntl", 3, cmd) == _EPERM
    assert run("fcntl", 3, 1) == _ALLOW
    for cmd in (0x8901, 0x8902, 0x5410, 0x5412, 0x541C):
        assert run("ioctl", 0, cmd) == _EPERM
    assert run("ioctl", 0, 0x541B) == _ALLOW  # FIONREAD


def test_frame_reader_handles_split_and_oversized_input():
    reader = _sandbox_child.FrameReader(max_header=10, max_body=10)
    data = _sandbox_child.pack_frame(b'{"a":1}', b"body") * 2
    frames = []
    for i in range(len(data)):
        frames += reader.feed(data[i : i + 1])
    assert frames == [(b'{"a":1}', b"body")] * 2 and not reader.partial
    with pytest.raises(ValueError):
        reader.feed(struct.pack(">II", 11, 0))


# ── CLI ─────────────────────────────────────────────────────────────────────

_CLI_AGENT = """\
import os

from tests.sandbox_agents import conversation_agent

with open(os.environ["TF_SB_PIDS"], "a") as handle:
    handle.write(f"{os.getpid()}\\n")


def agent(client):
    conversation_agent(client)
"""


@pytest.fixture
def cli_run(tmp_path, tmp_path_factory, monkeypatch, server):
    (tmp_path / "sb_cli_agent.py").write_text(_CLI_AGENT)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.chdir(tmp_path)  # the project: a writable root must be outside it
    out = tmp_path_factory.mktemp("out")
    pids = out / "pids"
    monkeypatch.setenv("TF_SB_PIDS", str(pids))
    db = tmp_path / "store.db"
    store = TapeStore(str(db))
    run_id = store.save_tape(build_tape(), run_id="run-1")
    session_id = store.create_session(root_run_id=run_id)
    store.close()
    (tmp_path / "r.json").write_bytes(MUTATED)
    common = [
        "--step", "0", "--response", str(tmp_path / "r.json"),
        "--agent", "sb_cli_agent:agent", "--store", str(db),
    ]  # fmt: skip
    boxed = [
        "--sandbox", "--sandbox-env", "TF_SB_PIDS", "--writable-root", str(out),
        "--allowed-host", "127.0.0.1", "--sandbox-timeout", "60",
    ]  # fmt: skip
    return {
        "db": db,
        "run_id": run_id,
        "session_id": session_id,
        "common": common,
        "boxed": boxed,
        "pids": pids,
    }


def _tiers(db, run_id):
    store = TapeStore(str(db))
    try:
        rows = store.list_branches(run_id)
        return [store.load_branch(row["branch_id"])["confinement_tier"] for row in rows]
    finally:
        store.close()


def test_cli_fork_sandbox_never_imports_the_agent_in_the_parent(backend, cli_run, server):
    result = CliRunner().invoke(
        app,
        [
            "fork",
            cli_run["run_id"],
            *cli_run["common"],
            *cli_run["boxed"],
            "--sandbox-allow-server-side",
            "--sandbox-beta",
            "some-beta",
        ],
    )
    assert result.exit_code == 0, result.output
    assert OS_TIER in result.output
    assert "sb_cli_agent" not in sys.modules
    assert str(os.getpid()) not in cli_run["pids"].read_text().split()
    assert _tiers(cli_run["db"], cli_run["run_id"]) == [OS_TIER]
    assert len(server.requests) == 2


def test_cli_coalition_and_session_fork_accept_sandbox(backend, cli_run, tmp_path):
    runner = CliRunner()
    coalition = runner.invoke(
        app,
        [
            "coalition-fork",
            cli_run["run_id"],
            "--intervene",
            f"0:{tmp_path / 'r.json'}",
            "--agent",
            "sb_cli_agent:agent",
            "--store",
            str(cli_run["db"]),
            *cli_run["boxed"],
        ],  # fmt: skip
    )
    assert coalition.exit_code == 0, coalition.output
    cli_run["pids"].unlink()  # a writable root must start empty
    session = runner.invoke(
        app,
        [
            "session",
            "fork",
            cli_run["session_id"],
            cli_run["run_id"],
            *cli_run["common"],
            *cli_run["boxed"],
        ],  # fmt: skip
    )
    assert session.exit_code == 0, session.output
    assert _tiers(cli_run["db"], cli_run["run_id"]) == [OS_TIER, OS_TIER]


def test_cli_session_fork_without_sandbox_stays_unsandboxed(cli_run, monkeypatch):
    started = track_processes(monkeypatch)
    result = CliRunner().invoke(
        app, ["session", "fork", cli_run["session_id"], cli_run["run_id"], *cli_run["common"]]
    )
    assert result.exit_code == 0, result.output
    assert started == []
    assert _tiers(cli_run["db"], cli_run["run_id"]) == ["unconfined-v1"]
    sys.modules.pop("sb_cli_agent", None)


@pytest.mark.parametrize(
    "extra",
    [
        ["--readable-root", "."],
        ["--sandbox-env", "X"],
        ["--sandbox-timeout", "5"],
        ["--sandbox-beta", "b"],
        ["--sandbox-allow-server-side"],
    ],
)
def test_cli_sandbox_options_need_sandbox(cli_run, extra):
    result = CliRunner().invoke(app, ["fork", cli_run["run_id"], *cli_run["common"], *extra])
    assert result.exit_code == 1
    assert "--sandbox" in result.output
    assert _tiers(cli_run["db"], cli_run["run_id"]) == []


@pytest.mark.parametrize("step", ["0", "99"], ids=["forked", "refused"])
def test_cli_lists_what_the_agent_left_only_after_a_run(backend, cli_run, server, step):
    args = ["fork", cli_run["run_id"], *cli_run["common"], *cli_run["boxed"]]
    args[args.index("--step") + 1] = step
    result = CliRunner().invoke(app, args)
    assert (result.exit_code == 0) is (step == "0"), result.output
    assert ("untrusted" in result.output) is (step == "0")
    assert (repr(str(cli_run["pids"])) in result.output) is (step == "0")


def test_cli_does_not_blame_the_agent_for_files_that_were_there(cli_run):
    cli_run["pids"].write_text("mine")
    args = ["fork", cli_run["run_id"], *cli_run["common"], *cli_run["boxed"]]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 1
    assert "not empty" in result.output and "untrusted" not in result.output


def test_cli_sandbox_protects_the_store_it_was_given(cli_run, tmp_path):
    state = tmp_path / "state"
    state.mkdir()
    db = state / "trace.sqlite"
    db.write_bytes(cli_run["db"].read_bytes())
    common = [str(db) if arg == str(cli_run["db"]) else arg for arg in cli_run["common"]]
    result = CliRunner().invoke(
        app, ["fork", cli_run["run_id"], *common, "--sandbox", "--writable-root", str(state)]
    )
    assert result.exit_code == 1, result.output
    assert "writable root" in result.output and "Traceback" not in result.output
    assert _tiers(db, cli_run["run_id"]) == []


def test_cli_sandbox_failure_is_one_line_and_saves_nothing(cli_run, monkeypatch):
    monkeypatch.setattr(sandbox, "default_backend", lambda: _FakeBackend(reason="no support"))
    result = CliRunner().invoke(
        app, ["fork", cli_run["run_id"], *cli_run["common"], *cli_run["boxed"]]
    )
    assert result.exit_code == 1, result.output
    assert "no support" in result.output and "Traceback" not in result.output
    assert _tiers(cli_run["db"], cli_run["run_id"]) == []
