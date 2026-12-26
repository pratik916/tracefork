"""Attacks on the OS sandbox, each paired with a control showing that the same
code succeeds in an unsandboxed process. All local and offline."""

from __future__ import annotations

import os
import shutil
import socket
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from tests import sandbox_attacks
from tests.sandbox_support import MUTATED, build_tape, read_json, require_backend
from tracefork.boundary_guard import ConfinementSpec
from tracefork.fork import BranchSpec, ForkEngine
from tracefork.sandbox import SandboxOptions

MARKER = "tracefork-fake-secret-7d1c"
_VICTIM = (
    "import ctypes, sys, time\n"
    "if sys.platform.startswith('linux'):\n"
    "    ctypes.CDLL(None).prctl(0x59616D61, ctypes.c_ulong(-1), 0, 0, 0)\n"  # Yama
    "print('ready', flush=True)\n"
    "time.sleep(120)\n"
)


@pytest.fixture(scope="module")
def outcomes(tmp_path_factory):
    """(sandboxed, control) results of every attack."""
    require_backend()
    short = Path(tempfile.mkdtemp(prefix="tfsb", dir="/tmp"))  # AF_UNIX path limit
    listeners = []
    victim = None
    fd = -1
    try:
        tcp = socket.create_server(("127.0.0.1", 0))
        udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        udp.bind(("127.0.0.1", 0))
        unix = socket.socket(socket.AF_UNIX)
        unix.bind(str(short / "s"))
        unix.listen()
        listeners = [tcp, udp, unix]
        victim = subprocess.Popen(
            [sys.executable, "-c", _VICTIM],
            env={"PATH": "/usr/bin:/bin", "FAKE_API_KEY": MARKER},
            stdout=subprocess.PIPE,
        )
        assert victim.stdout.readline() == b"ready\n"

        def env_for(name):
            root = tmp_path_factory.mktemp(name).resolve()
            writable, outside = root / "writable", root / "outside"
            writable.mkdir()
            outside.mkdir()
            secret = outside / "id_rsa"
            secret.write_text(MARKER)
            return writable, {
                "TF_SB_WRITABLE": str(writable),
                "TF_SB_OUTSIDE": str(outside),
                "TF_SB_SECRET": str(secret),
                "TF_SB_TCP": str(tcp.getsockname()[1]),
                "TF_SB_UDP": str(udp.getsockname()[1]),
                "TF_SB_UNIX": str(short / "s"),
                "TF_SB_VICTIM": str(victim.pid),
                "TF_SB_MARKER": MARKER,
                "TF_SB_FD": str(fd),
            }

        inherited = short / "inherited"
        inherited.write_text(MARKER)
        fd = os.open(inherited, os.O_RDONLY)
        os.set_inheritable(fd, True)

        writable, env = env_for("sandboxed")
        with pytest.MonkeyPatch.context() as patch:
            for key, value in env.items():
                patch.setenv(key, value)
            ForkEngine.fork(
                build_tape(),
                BranchSpec(2, MUTATED),
                sandbox_attacks.agent,
                confinement=ConfinementSpec(writable_roots=(str(writable),)),
                sandbox=SandboxOptions(pass_env=tuple(env), timeout_s=120),
            )
        sandboxed = read_json(writable / "results.json")

        writable, env = env_for("control")
        subprocess.run(
            [sys.executable, "-c", "from tests.sandbox_attacks import agent; agent(None)"],
            env={**os.environ, **env},
            pass_fds=(fd,),
            check=True,
            timeout=120,
        )
        yield sandboxed, read_json(writable / "results.json")
    finally:
        if fd >= 0:
            os.close(fd)
        if victim is not None:
            victim.kill()
            victim.wait()
        for listener in listeners:
            listener.close()
        shutil.rmtree(short, ignore_errors=True)


def test_every_bypass_works_unsandboxed(outcomes):
    _, control = outcomes
    names = {attack.__name__ for attack in sandbox_attacks.ATTACKS} - sandbox_attacks.NO_CONTROL
    # A container's overlayfs has no file handles.
    if control.get("name_to_handle") in ("denied:EOPNOTSUPP", "denied:ENOTSUP"):
        names.remove("name_to_handle")
    assert {name: control[name] for name in names if control[name] != "ok"} == {}


def test_os_layer_blocks_every_bypass(outcomes):
    sandboxed, _ = outcomes
    assert set(sandboxed) == {attack.__name__ for attack in sandbox_attacks.ATTACKS}
    refused = {"denied:EPERM", "denied:EACCES"}
    # Landlock reports a cross-directory link as EXDEV; a closed descriptor is EBADF.
    also = {
        "hard_link": {"denied:EXDEV"},
        "inherited_fd": {"denied:EBADF"},
        "dns": {"denied:gaierror"},
    }
    leaked = {
        name: result
        for name, result in sandboxed.items()
        if result not in refused | also.get(name, set())
    }
    assert leaked == {}
