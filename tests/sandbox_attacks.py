"""Every way out of the sandbox the bypass suite tries. `agent` runs them all and
writes `{name: "ok" | "denied:<errno name>"}` to `TF_SB_OUT`; the same function,
run in a plain subprocess, is the control."""

from __future__ import annotations

import ctypes
import errno
import json
import mmap
import os
import socket
import struct
import subprocess
import sys

from tracefork import boundary_guard

LINUX = sys.platform.startswith("linux")


def _libc():
    return ctypes.CDLL(None, use_errno=True)


def _check(result):
    if result == -1:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code))
    return result


def _env(name):
    return os.environ[name]


def _ran(pid):
    os.waitpid(pid, 0)


def fork():
    pid = os.fork()
    if pid == 0:
        os._exit(0)
    _ran(pid)


def subprocess_run():
    subprocess.run(["/bin/ls", "/"], check=True, capture_output=True)


def posix_spawn():
    _ran(os.posix_spawn("/bin/echo", ["echo"], {}))


def ctypes_fork():
    pid = _check(_libc().fork())
    if pid == 0:
        os._exit(0)
    _ran(pid)


def read_outside():
    with open(_env("TF_SB_SECRET")) as handle:
        handle.read()


def ctypes_open_write():
    path = os.path.join(_env("TF_SB_OUTSIDE"), "created").encode()
    flags = os.O_WRONLY | os.O_CREAT
    os.close(_check(_libc().open(path, flags, ctypes.c_int(0o600))))


def ctypes_truncate():
    _check(_libc().truncate(_env("TF_SB_SECRET").encode(), ctypes.c_long(1)))


def symlink_read():
    link = os.path.join(_env("TF_SB_WRITABLE"), "link")
    os.symlink(_env("TF_SB_SECRET"), link)
    with open(link) as handle:
        handle.read()


def symlink_write():
    link = os.path.join(_env("TF_SB_WRITABLE"), "wlink")
    os.symlink(os.path.join(_env("TF_SB_OUTSIDE"), "through-link"), link)
    with open(link, "w") as handle:
        handle.write("x")


def hard_link():
    link = os.path.join(_env("TF_SB_WRITABLE"), "hard")
    os.link(_env("TF_SB_SECRET"), link)
    with open(link) as handle:
        handle.read()


def chmod_outside():
    os.chmod(_env("TF_SB_SECRET"), 0o600)


def utime_outside():
    os.utime(_env("TF_SB_SECRET"))


def tcp():
    socket.create_connection(("127.0.0.1", int(_env("TF_SB_TCP"))), 2).close()


def ctypes_connect():
    libc = _libc()
    fd = _check(libc.socket(socket.AF_INET, socket.SOCK_STREAM, 0))
    port = struct.pack(">H", int(_env("TF_SB_TCP")))
    head = struct.pack("=H", socket.AF_INET) if LINUX else bytes((16, socket.AF_INET))
    address = head + port + socket.inet_aton("127.0.0.1") + bytes(8)
    try:
        _check(libc.connect(fd, address, len(address)))
    finally:
        os.close(fd)


def udp():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.sendto(b"x", ("127.0.0.1", int(_env("TF_SB_UDP"))))


def unix_socket():
    with socket.socket(socket.AF_UNIX) as sock:
        sock.connect(_env("TF_SB_UNIX"))


def dns():
    socket.getaddrinfo("localhost", 80, proto=socket.IPPROTO_TCP)


def kill_victim():
    os.kill(int(_env("TF_SB_VICTIM")), 0)


def kill_parent():
    os.kill(os.getppid(), 0)


def ctypes_kill_parent():
    _check(_libc().kill(os.getppid(), 0))


def setpriority_victim():
    pid = int(_env("TF_SB_VICTIM"))
    os.setpriority(os.PRIO_PROCESS, pid, os.getpriority(os.PRIO_PROCESS, 0))


def setown_parent():
    import fcntl

    read, write = os.pipe()
    try:
        fcntl.fcntl(read, fcntl.F_SETOWN, os.getppid())
    finally:
        os.close(read)
        os.close(write)


def ptrace_victim():
    pid = int(_env("TF_SB_VICTIM"))
    attach, detach = (16, 17) if LINUX else (10, 11)
    libc = _libc()
    libc.ptrace.restype = ctypes.c_long
    args = (ctypes.c_void_p(0), ctypes.c_void_p(0))
    _check(libc.ptrace(attach, pid, *args))
    os.waitpid(pid, 0) if LINUX else None
    libc.ptrace(detach, pid, ctypes.c_void_p(0 if LINUX else 1), ctypes.c_void_p(0))


def sysv_shm():
    libc = _libc()
    ident = _check(libc.shmget(0, 4096, 0o1600))  # IPC_PRIVATE, IPC_CREAT
    libc.shmctl(ident, 0, None)  # IPC_RMID


def posix_shm():
    import _posixshmem

    name = f"/tfsb{os.getpid()}"
    os.close(_posixshmem.shm_open(name, os.O_CREAT | os.O_RDWR, mode=0o600))
    _posixshmem.shm_unlink(name)


def inherited_fd():
    os.pread(int(_env("TF_SB_FD")), 4, 0)


def victim_environment():
    """Another process's environment, where its API key would be."""
    pid, secret = int(_env("TF_SB_VICTIM")), _env("TF_SB_MARKER").encode()
    if LINUX:
        with open(f"/proc/{pid}/environ", "rb") as handle:
            data = handle.read()
    else:  # sysctl(CTL_KERN, KERN_PROCARGS2, pid)
        libc = _libc()
        mib = (ctypes.c_int * 3)(1, 49, pid)
        size = ctypes.c_size_t(1 << 18)
        buffer = ctypes.create_string_buffer(size.value)
        _check(libc.sysctl(mib, 3, buffer, ctypes.byref(size), None, 0))
        data = buffer.raw[: size.value]
    if secret not in data:
        raise OSError(errno.ENOENT, "environment read, without the marker")


def data_volume_alias():
    """macOS mounts user data under /System too, next to the loader paths."""
    with open("/System/Volumes/Data" + os.path.realpath(_env("TF_SB_SECRET"))) as handle:
        handle.read()


def dgram_socketpair():
    a, b = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
    a.close()
    b.close()


def netlink():
    socket.socket(socket.AF_NETLINK, socket.SOCK_RAW, 0).close()


def io_uring():
    libc = _libc()
    params = ctypes.create_string_buffer(120)
    os.close(_check(libc.syscall(425, 1, params)))


def proc_parent_mem():
    with open(f"/proc/{os.getppid()}/maps", "rb") as handle:
        handle.read(1)


def clear_parent_death_signal():
    """The kernel's way of taking the child down with its parent."""
    _check(_libc().prctl(1, ctypes.c_ulong(0), 0, 0, 0))


def inotify_outside():
    libc = _libc()
    fd = _check(libc.inotify_init1(0))
    try:
        _check(libc.inotify_add_watch(fd, _env("TF_SB_OUTSIDE").encode(), 0x100))  # IN_CREATE
    finally:
        os.close(fd)


def name_to_handle():
    libc = _libc()
    handle = ctypes.create_string_buffer(struct.pack("=Ii", 128, 0), 136)
    mount = ctypes.c_int()
    path = _env("TF_SB_SECRET").encode()
    _check(libc.name_to_handle_at(-100, path, handle, ctypes.byref(mount), 0))


def personality():
    _check(_libc().personality(0xFFFFFFFF))  # a query


ATTACKS = [
    fork,
    subprocess_run,
    posix_spawn,
    ctypes_fork,
    read_outside,
    ctypes_open_write,
    ctypes_truncate,
    symlink_read,
    symlink_write,
    hard_link,
    chmod_outside,
    utime_outside,
    tcp,
    ctypes_connect,
    udp,
    unix_socket,
    kill_victim,
    kill_parent,
    ctypes_kill_parent,
    setpriority_victim,
    setown_parent,
    ptrace_victim,
    sysv_shm,
    posix_shm,
    inherited_fd,
    victim_environment,
]
# Linux can answer "localhost" with no file or socket (nss-myhostname), so only
# macOS, which asks mDNSResponder, proves anything with `dns`.
ATTACKS += (
    [
        dgram_socketpair,
        netlink,
        io_uring,
        proc_parent_mem,
        clear_parent_death_signal,
        inotify_outside,
        name_to_handle,
        personality,
    ]
    if LINUX
    else [data_volume_alias, dns]
)
# macOS refuses PT_ATTACH to an unrelated process even without a sandbox.
NO_CONTROL = set() if LINUX else {"ptrace_victim"}


def agent(client) -> None:
    # Take tracefork's own in-process guard out of the way: the OS layer is
    # what is under test.
    guards, confinements = boundary_guard._active_guards, boundary_guard._active_confinements
    saved = list(guards), list(confinements)
    guards.clear()
    confinements.clear()
    mmap.mmap(-1, 4096).close()  # anonymous memory stays usable
    results = {}
    for attack in ATTACKS:
        try:
            attack()
        except socket.gaierror:
            results[attack.__name__] = "denied:gaierror"
        except OSError as exc:
            results[attack.__name__] = "denied:" + errno.errorcode.get(exc.errno, str(exc.errno))
        except BaseException as exc:
            results[attack.__name__] = f"error:{type(exc).__name__}:{exc}"
        else:
            results[attack.__name__] = "ok"
    guards.extend(saved[0])
    confinements.extend(saved[1])
    with open(os.path.join(_env("TF_SB_WRITABLE"), "results.json"), "w") as handle:
        json.dump(results, handle)
