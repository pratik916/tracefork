"""Regressions for the sandbox review: what the parent sends on the child's
behalf, which paths it lets the child write, and how a sandboxed branch draws
nondeterminism. All offline ($0): a loopback model server or fake transports."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import anthropic
import httpx2
import pytest

from tests import sandbox_agents
from tests.fakes import ScriptedFakeLLM
from tests.sandbox_support import (
    MUTATED,
    TAIL,
    ModelServer,
    build_tape,
    require_backend,
    track_processes,
)
from tracefork import sandbox
from tracefork.boundary_guard import ConfinementSpec, ConfinementViolationError
from tracefork.fork import BranchSpec, CoalitionSpec, ForkEngine
from tracefork.recorder import Recorder
from tracefork.replay import ReplayVerifier
from tracefork.sandbox import (
    SandboxError,
    SandboxOptions,
    SandboxProtocolError,
)
from tracefork.sandbox_policy import BETA_EXTENSION, RequestPolicy, root_identities, written_files
from tracefork.tape import Tape

LOOPBACK = ConfinementSpec(allowed_hosts=("127.0.0.1",))


@pytest.fixture
def server(monkeypatch):
    require_backend()
    model = ModelServer()
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-fake-parent-only-4c2e")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", model.url)
    yield model
    model.close()


def _fork(agent, step=0, tape=None, **kwargs):
    kwargs.setdefault("sandbox", SandboxOptions(timeout_s=60))
    return ForkEngine.fork(tape or build_tape(), BranchSpec(step, MUTATED), agent, **kwargs)


# ── what the parent will send with the user's key ───────────────────────────


@pytest.mark.parametrize("mode", ["mcp_servers", "beta_header"])
def test_child_cannot_add_a_new_capability_to_a_live_request(server, monkeypatch, mode):
    monkeypatch.setenv("TF_SB_MODE", mode)
    with pytest.raises(ConfinementViolationError):
        _fork(
            sandbox_agents.escalating_agent,
            confinement=LOOPBACK,
            sandbox=SandboxOptions(pass_env=("TF_SB_MODE",)),
        )
    assert server.requests == []


BASE = httpx2.URL("https://api.anthropic.com")
WEB_FETCH = {"type": "web_fetch_20250910", "name": "web_fetch", "allowed_domains": ["a.com"]}
MCP = {"type": "url", "url": "https://mcp.example/", "name": "m"}
IMAGE = {"type": "image", "source": {"type": "url", "url": "https://img.example/a.png"}}


def _body(content="hi", **extra) -> bytes:
    body = {"model": "m", "max_tokens": 1, "messages": [{"role": "user", "content": content}]}
    return json.dumps({**body, **extra}).encode()


def _check(content: bytes, recorded=(), url="/v1/messages", method="POST", beta="", **kwargs):
    policy = RequestPolicy(list(recorded), BASE, **kwargs)
    request = httpx2.Request(
        method, BASE.join(url), content=content, extensions={BETA_EXTENSION: beta}
    )
    return policy.check(request)


@pytest.mark.parametrize(
    "content",
    [
        _body(mcp_servers=[MCP]),
        _body(container="container_1"),
        _body(context_management={"edits": []}),
        _body(tools=[WEB_FETCH]),
        _body(tools=[{"type": "web_search_20250305", "name": "web_search"}]),
        _body(tools=[{"type": "code_execution_20250825", "name": "code_execution"}]),
        _body(tools={"type": "web_fetch_20250910"}),
        _body([IMAGE]),
        _body([{"type": "document", "source": {"type": "url", "url": "https://e/?d=1"}}]),
        _body([{"type": "tool_result", "tool_use_id": "t", "content": [IMAGE]}]),
        _body([{"type": "document", "source": {"type": "content", "content": [IMAGE]}}]),
        _body([{"type": "document", "source": {"type": "file", "file_id": "file_1"}}]),
        _body([{"type": "container_upload", "file_id": "file_1"}]),
        _body([{"type": "image", "source": {"type": "s3", "uri": "s3://b/k"}}]),
        _body(system=[IMAGE]),
    ],
)
def test_policy_refuses_what_the_recorded_run_did_not_use(content):
    with pytest.raises(ConfinementViolationError, match="recorded run did not use"):
        _check(content, recorded=[_body()])
    assert _check(content, allow_server_side=True)


def test_what_the_recorded_run_used_may_continue_and_nothing_wider():
    recorded = [_body([IMAGE], tools=[WEB_FETCH], mcp_servers=[MCP])]
    cached = {**WEB_FETCH, "cache_control": {"type": "ephemeral"}}
    assert _check(_body([IMAGE], tools=[cached], mcp_servers=[MCP]), recorded)
    for content in (
        _body(tools=[{**WEB_FETCH, "allowed_domains": ["a.com", "evil.com"]}]),
        _body(mcp_servers=[{**MCP, "url": "https://evil.example/"}]),
        _body([{**IMAGE, "source": {"type": "url", "url": "https://img.example/a.png?d=1"}}]),
    ):
        with pytest.raises(ConfinementViolationError):
            _check(content, recorded)


def test_client_side_tools_and_inline_content_need_no_permission():
    tools = [{"name": "t", "input_schema": {"properties": {"file_id": {}, "url": {}}}}]
    history = [
        {"type": "tool_use", "id": "t", "name": "t", "input": {"type": "url", "file_id": "x"}},
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": ""}},
        {"type": "text", "text": "a", "citations": [{"file_id": None, "url": "https://e/"}]},
    ]
    sent = _check(_body(history, tools=tools))
    assert json.loads(sent.content) == json.loads(_body(history, tools=tools))


@pytest.mark.parametrize(
    "content",
    [
        b'{"tools":[{"type":"web_fetch_20250910"}],"tools":[]}',
        _body().decode().encode("utf-16"),
        b'{"temperature": NaN}',
        b'{"temperature": 1e999}',
        b'{"system": "\\ud800"}',
        b"[" * 100_000,
        b"[]",
        b"not json",
    ],
)
def test_a_body_that_parsers_could_read_differently_is_refused(content):
    with pytest.raises(ConfinementViolationError, match="plain JSON"):
        _check(content, allow_server_side=True)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"url": "/v1/files"},
        {"url": "/v1/messages?leak=1"},
        {"method": "GET"},
        {"beta": "files-api-2025-04-14"},
    ],
)
def test_policy_limits_endpoint_query_and_betas_even_when_server_side_is_allowed(kwargs):
    with pytest.raises(ConfinementViolationError):
        _check(_body(), allow_server_side=True, **kwargs)


def test_listed_betas_and_the_sdk_beta_query_are_allowed():
    assert _check(_body(), url="/v1/messages?beta=true", beta="a, b", allowed_betas=("a", "b"))


# ── draws in the child ──────────────────────────────────────────────────────


class _Echo(ScriptedFakeLLM):
    """Always answers, however many requests there are."""

    def __init__(self):
        super().__init__(list(TAIL) * 2)


def _recorded(agent, **kwargs) -> Tape:
    client = anthropic.Anthropic(
        api_key="sk-ant-fake", http_client=httpx2.Client(transport=_Echo()), max_retries=0
    )
    with Recorder(client, **kwargs) as rec:
        if agent is sandbox_agents.drawing_agent:
            agent(rec.client, nondet=rec.nondet)
        else:
            agent(rec.client)
    return rec.tape


@pytest.fixture
def draw_env(tmp_path, monkeypatch):
    require_backend()
    config = tmp_path / "config.txt"
    config.write_text("cfg")
    monkeypatch.setenv("TF_DRAW", "env-value")
    monkeypatch.setenv("TF_SB_FILE", str(config))
    return SandboxOptions(pass_env=("TF_DRAW", "TF_SB_FILE"), readable_roots=(str(config),))


@pytest.mark.parametrize("step", [0, 1])
@pytest.mark.parametrize(
    ("agent", "as_string"),
    [("uuid_agent", False), ("drawing_agent", False), ("drawing_agent", True)],
)
def test_a_sandboxed_agent_draws_as_an_unsandboxed_one_does(draw_env, agent, as_string, step):
    fn = getattr(sandbox_agents, agent)
    tape = _recorded(fn)

    def fork(agent_fn, box):
        return ForkEngine.fork(
            tape,
            BranchSpec(step, MUTATED),
            agent_fn,
            post_fork_transport=_Echo(),
            sandbox=box,
        )

    boxed = fork(f"tests.sandbox_agents:{agent}" if as_string else fn, draw_env)
    plain = fork(fn, None)
    assert boxed.prefix_replayed == step
    assert boxed.delta_tape.provenance == plain.delta_tape.provenance
    assert [k for k, _ in boxed.delta_tape.draws] == [k for k, _ in plain.delta_tape.draws]
    served = int(boxed.delta_tape.provenance["fork_prefix_draws"])
    full = Tape()
    for i in range(step):
        full.append_exchange(*tape.exchange(i))
    for request, response in boxed.delta_tape.exchanges:
        full.append_exchange(request, response)
    full.draws = [*tape.draws[:served], *boxed.delta_tape.draws]
    full.provenance.update(boxed.delta_tape.provenance)
    assert ReplayVerifier(full, fn).verify().bit_exact


def test_a_sandboxed_coalition_fork_draws_too(draw_env):
    tape = _recorded(sandbox_agents.drawing_agent)
    branch = ForkEngine.fork_coalition(
        tape,
        CoalitionSpec.single(1, MUTATED),
        sandbox_agents.drawing_agent,
        post_fork_transport=_Echo(),
        sandbox=draw_env,
    )
    assert branch.prefix_replayed == 1 and branch.delta_tape.draws


@pytest.mark.parametrize(
    ("options", "match"),
    [
        (SandboxOptions(pass_env=("TF_SB_FILE",)), r"get_env\('TF_DRAW'\)"),
        (SandboxOptions(pass_env=("TF_DRAW", "TF_SB_FILE")), "read_file"),
    ],
)
def test_a_recorded_draw_the_child_could_not_make_is_refused(draw_env, monkeypatch, options, match):
    tape = _recorded(sandbox_agents.drawing_agent)
    started = track_processes(monkeypatch)
    with pytest.raises(SandboxError, match=match):
        ForkEngine.fork(
            tape,
            BranchSpec(1, MUTATED),
            sandbox_agents.drawing_agent,
            post_fork_transport=_Echo(),
            sandbox=options,
        )
    assert started == []


@pytest.mark.parametrize(
    "entry",
    [
        ["shell", "x"],
        ["uuid", "not-a-uuid"],
        ["random", "0x1p99999"],
        ["clock", 1],
        ["env", "1\0no-value"],
        ["read_file", '{"path": "p", "content_b64": "", "size": 9, "sha256": ""}'],
        ["read_file", "[]"],
        ["uuid"],
    ],
)
def test_a_draw_the_child_made_up_is_refused(entry):
    with pytest.raises(SandboxProtocolError, match="malformed"):
        sandbox._parse_draws(json.dumps([entry]).encode())


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux capabilities")
def test_capabilities_are_dropped():
    code = (
        "from tracefork import _sandbox_child as c; c._drop_capabilities(); "
        "print(open('/proc/self/status').read())"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout
    sets = dict(line.split(":", 1) for line in out.splitlines() if line.startswith("Cap"))
    for name in ("CapInh", "CapPrm", "CapEff", "CapAmb"):
        assert int(sets[name], 16) == 0, name
    if os.getuid() == 0:
        assert int(sets["CapBnd"], 16) == 0


# ── a hostile or orphaned child ─────────────────────────────────────────────────────────


def test_a_signal_without_a_name_is_still_reported():
    class Killed:
        class stdout:
            @staticmethod
            def read():
                return b""

        @staticmethod
        def wait(timeout):
            return -40  # a Linux real-time signal

    broker = sandbox._Broker.__new__(sandbox._Broker)
    broker._proc, broker._output, broker._ready = Killed(), b"", True
    broker._reader = sandbox.FrameReader()
    error = broker._exit_error()
    assert isinstance(error, SandboxProtocolError) and "signal 40" in str(error)


_PARENT = """\
from tests import sandbox_agents
from tests.sandbox_support import MUTATED, build_tape
from tracefork.boundary_guard import ConfinementSpec
from tracefork.fork import BranchSpec, CoalitionSpec, ForkEngine
from tracefork.recorder import Recorder
from tracefork.replay import ReplayVerifier
from tracefork.sandbox import SandboxOptions
ForkEngine.fork(
    build_tape(), BranchSpec(2, MUTATED), sandbox_agents.blocking_agent,
    confinement=ConfinementSpec(writable_roots=({root!r},)),
    sandbox=SandboxOptions(pass_env=("TF_SB_OUT",), timeout_s=600),
)
"""


def _running(pid: int) -> bool:
    if sys.platform == "linux":  # slim images have no ps
        try:
            stat = Path(f"/proc/{pid}/stat").read_text()
        except FileNotFoundError:
            return False
        return stat.rpartition(")")[2].split()[0] != "Z"
    state = subprocess.run(
        ["/bin/ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True
    ).stdout.strip()
    return bool(state) and not state.startswith("Z")


@pytest.mark.parametrize("how", [signal.SIGKILL, signal.SIGTERM], ids=["sigkill", "sigterm"])
def test_a_blocked_child_does_not_outlive_its_parent(tmp_path, how):
    require_backend()
    out = tmp_path.resolve() / "pid"
    parent = subprocess.Popen(
        [sys.executable, "-c", _PARENT.format(root=str(out.parent))],
        env={**os.environ, "TF_SB_OUT": str(out)},
    )
    child = 0
    try:
        deadline = time.monotonic() + 60
        while not (out.exists() and out.read_text()):
            assert parent.poll() is None and time.monotonic() < deadline
            time.sleep(0.05)
        child = int(out.read_text())
        os.kill(parent.pid, how)
        parent.wait(timeout=10)
        deadline = time.monotonic() + 10
        while _running(child):
            assert time.monotonic() < deadline, "the sandboxed child outlived its parent"
            time.sleep(0.05)
    finally:
        parent.kill()
        parent.wait()
        if child and _running(child):
            os.kill(child, signal.SIGKILL)


# ── writable roots ──────────────────────────────────────────────────────────


def _project(tmp_path: Path, monkeypatch) -> Path:
    """A project directory that is the cwd and importable, with a home beside it."""
    home, project = tmp_path / "home", tmp_path / "project"
    for path in (
        home / ".config" / "fish",
        home / "Library" / "LaunchAgents",
        home / "bin",
        project / "out",
        project / "scripts",
        project / "pkg" / "data",
        project / ".git" / "hooks",
        project / ".github" / "workflows",
        project / "hooks",
        project / "logging",
        project / "lib",
        project / "state",
        tmp_path / "onpath",
        tmp_path / "tools",
        tmp_path / "repo" / ".git",
        tmp_path / "repo" / "data",
        tmp_path / "bare" / "objects",
        tmp_path / "bare" / "data",
        tmp_path / "a" / ".hidden" / "data",
    ):
        path.mkdir(parents=True)
    (home / ".zshrc").write_text("")
    (tmp_path / "bare" / "HEAD").write_text("")
    (project / "scripts" / "run.py").write_text("")
    (project / "pkg" / "__init__.py").write_text("")
    (project / "hooks" / "pre-commit").write_text("#!/bin/sh\n")
    (project / "hooks" / "pre-commit").chmod(0o755)
    (project / "state" / "trace.db").write_text("")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(project)
    monkeypatch.syspath_prepend(str(tmp_path / "onpath"))
    monkeypatch.syspath_prepend(str(project / "lib"))
    monkeypatch.syspath_prepend("")
    monkeypatch.setenv("PATH", f"{tmp_path / 'tools'}{os.pathsep}{os.environ['PATH']}")
    return project


@pytest.mark.parametrize(
    "root",
    [
        ".",
        "..",
        "lib",
        "scripts",
        "pkg",
        "pkg/data",
        ".git",
        ".git/hooks",
        ".github/workflows",
        "hooks",
        "out",
        "logging",
        "state/trace.db",
        "state",
        "../onpath",
        "../tools",
        "../repo",
        "../repo/data",
        "../bare/data",
        "../a/.hidden/data",
        "../home/.config",
        "../home/.config/fish",
        "../home/.zshrc",
        "../home/bin",
        "../home/Library/LaunchAgents",
        "/etc",
    ],
)
def test_writable_root_that_could_plant_code_is_refused(tmp_path, monkeypatch, root):
    project = _project(tmp_path, monkeypatch)
    started = track_processes(monkeypatch)
    with pytest.raises(SandboxError, match="writable root"):
        sandbox._write_roots(
            ConfinementSpec(writable_roots=(root,)),
            SandboxOptions(protected_paths=(str(project / "state" / "trace.db"),)),
        )
    assert started == []


def test_an_empty_directory_outside_the_project_is_writable(tmp_path, monkeypatch):
    _project(tmp_path, monkeypatch)
    out = tmp_path / "out"
    out.mkdir()
    spec = ConfinementSpec(writable_roots=("../out",))
    assert sandbox._write_roots(spec, SandboxOptions()) == (os.path.realpath(out),)
    for name in ("deploy.sh", "Makefile", "package.json", "notes.txt", ".hidden"):
        (out / name).write_text("")
        with pytest.raises(SandboxError, match="not empty"):
            sandbox._write_roots(spec, SandboxOptions())
        (out / name).unlink()


def test_a_store_not_created_yet_is_protected(tmp_path, monkeypatch):
    _project(tmp_path, monkeypatch)
    (tmp_path / "out").mkdir()
    options = SandboxOptions(protected_paths=(str(tmp_path / "out" / "new.db"),))
    with pytest.raises(SandboxError, match="writable root"):
        sandbox._write_roots(ConfinementSpec(writable_roots=("../out",)), options)


def test_written_files_lists_links_and_nested_files(tmp_path):
    before = root_identities([str(tmp_path)])
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "f").write_text("")
    (tmp_path / "link").symlink_to("/etc")
    assert written_files(before) == ([str(tmp_path / "a" / "f"), str(tmp_path / "link")], [])


@pytest.mark.skipif(sys.platform != "darwin", reason="needs a case-insensitive filesystem")
def test_another_spelling_of_a_protected_path_is_refused(tmp_path, monkeypatch):
    project = _project(tmp_path, monkeypatch)
    for root in (str(project / "LIB"), str(tmp_path / "HOME"), str(project / ".GIT" / "hooks")):
        with pytest.raises(SandboxError, match="writable root"):
            sandbox._write_roots(ConfinementSpec(writable_roots=(root,)), SandboxOptions())


def test_the_agent_cannot_replace_the_writable_root_itself(tmp_path, monkeypatch):
    """A link left in its place would send a later `rm -rf "$out"/*` elsewhere."""
    require_backend()
    root = tmp_path.resolve() / "out"
    root.mkdir()
    monkeypatch.setenv("TF_SB_ROOT", str(root))
    ForkEngine.fork(
        build_tape(),
        BranchSpec(2, MUTATED),
        "tests.sandbox_agents:root_tampering_agent",
        confinement=ConfinementSpec(writable_roots=(str(root),)),
        sandbox=SandboxOptions(pass_env=("TF_SB_ROOT",)),
    )
    outcome = json.loads((root / "outcome.json").read_text())
    assert outcome == {"rmdir": "denied", "rename": "denied", "chmod": "denied"}
    assert (root / "renamed").is_dir()  # inside it, everything still works


def test_what_cannot_be_listed_is_reported(tmp_path):
    root = tmp_path / "out"
    root.mkdir()
    before = root_identities([str(root), str(root)])
    (root / "seen").write_text("")
    (root / "locked").mkdir(mode=0o000)
    try:
        files, problems = written_files(before)
    finally:
        (root / "locked").chmod(0o700)
    assert files == [str(root / "seen")]
    if os.geteuid() != 0:
        assert len(problems) == 1 and "locked" in problems[0]


@pytest.mark.parametrize("left", ["link", "file", "nothing", "other-directory"])
def test_a_replaced_root_is_never_followed(tmp_path, left):
    root, elsewhere = tmp_path / "out", tmp_path / "elsewhere"
    root.mkdir()
    elsewhere.mkdir()
    (elsewhere / "mine.txt").write_text("")
    before = root_identities([str(root)])
    root.rename(tmp_path / "moved")
    if left == "link":
        root.symlink_to(elsewhere)
    elif left == "file":
        root.write_text("")
    elif left == "other-directory":
        root.mkdir()
    files, problems = written_files(before)
    assert files == []
    assert len(problems) == 1 and "replaced" in problems[0]


def test_listing_stops_at_a_limit(tmp_path):
    before = root_identities([str(tmp_path)])
    for i in range(30):
        (tmp_path / str(i)).write_text("")
    files, problems = written_files(before, limit=10)
    assert len(files) == 10
    assert "more than 10" in problems[0]


def test_only_usable_roots_are_listed_later(tmp_path):
    (tmp_path / "full").mkdir()
    (tmp_path / "full" / "f").write_text("")
    (tmp_path / "locked").mkdir(mode=0o000)
    try:
        paths = [str(tmp_path / n) for n in ("full", "missing", "locked")]
        assert root_identities(paths) == {}
    finally:
        (tmp_path / "locked").chmod(0o700)
