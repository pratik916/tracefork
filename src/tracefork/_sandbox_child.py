"""The confined side of `sandbox.py`, plus what both sides share: the wire
framing, and the Linux Landlock ruleset and seccomp program.

The parent runs this file by path (`python -I -S -B _sandbox_child.py RFD WFD`),
so nothing outside the standard library is imported before the process is
confined. It then reads one `init` frame, engages the backend, proves to itself
that the confinement holds, answers `ready`, and only then imports tracefork and
the agent. It never holds a credential and has no network: each model call goes
to the parent over the pipe.

A frame is two big-endian uint32 lengths (JSON header, raw body) followed by the
header and the body. Nothing is ever pickled.
"""

from __future__ import annotations

import ctypes
import errno
import json
import os
import platform
import struct
import sys
from typing import Any

__all__ = [
    "MAX_HEADER_BYTES",
    "MAX_BODY_BYTES",
    "PLACEHOLDER_ORIGIN",
    "SELF_CHECK_PROBES",
    "LINUX_SYSTEM_READS",
    "SECCOMP_ARCHES",
    "pack_frame",
    "FrameReader",
    "landlock_abi",
    "landlock_ruleset",
    "seccomp_program",
    "main",
]

MAX_HEADER_BYTES = 64 * 1024
MAX_BODY_BYTES = 32 * 1024 * 1024  # anything the child sends
_MAX_REPLY_BYTES = 256 * 1024 * 1024
PLACEHOLDER_ORIGIN = "https://sandbox.invalid"

# The first of these outside every declared root must be unreadable.
SELF_CHECK_PROBES = ("/etc/passwd", "/etc/hosts", "/bin/sh")

# What the dynamic loader and the standard library read on Linux.
LINUX_SYSTEM_READS = (
    "/usr/lib",
    "/usr/lib64",
    "/usr/local/lib",
    "/lib",
    "/lib64",
    "/usr/share/zoneinfo",
    "/etc/ld.so.cache",
    "/etc/localtime",
    "/etc/os-release",
    "/dev/urandom",
)

_PREFIX = struct.Struct(">II")


def pack_frame(header: bytes, body: bytes = b"") -> bytes:
    return _PREFIX.pack(len(header), len(body)) + header + body


class FrameReader:
    """Incremental frame parser. `ValueError` for a length over the limit, which
    is raised before any of the oversized part is buffered."""

    def __init__(self, max_header: int = MAX_HEADER_BYTES, max_body: int = MAX_BODY_BYTES):
        self._max_header = max_header
        self._max_body = max_body
        self._buffer = bytearray()

    @property
    def partial(self) -> bool:
        return bool(self._buffer)

    def feed(self, data: bytes) -> list[tuple[bytes, bytes]]:
        self._buffer += data
        frames: list[tuple[bytes, bytes]] = []
        while len(self._buffer) >= _PREFIX.size:
            header_len, body_len = _PREFIX.unpack_from(self._buffer)
            if header_len > self._max_header or body_len > self._max_body:
                raise ValueError(f"frame too large ({header_len} + {body_len} bytes)")
            end = _PREFIX.size + header_len + body_len
            if len(self._buffer) < end:
                break
            split = _PREFIX.size + header_len
            frames.append(
                (bytes(self._buffer[_PREFIX.size : split]), bytes(self._buffer[split:end]))
            )
            del self._buffer[:end]
        return frames


# ── Linux: Landlock ──────────────────────────────────────────────────────────

_SYS_LANDLOCK_CREATE_RULESET = 444  # the same on x86_64 and aarch64
_SYS_LANDLOCK_ADD_RULE = 445
_SYS_LANDLOCK_RESTRICT_SELF = 446

_FS_WRITE_FILE = 1 << 1
_FS_READ_FILE = 1 << 2
_FS_READ_DIR = 1 << 3
_FS_REMOVE_DIR = 1 << 4
_FS_REMOVE_FILE = 1 << 5
_FS_MAKE_DIR = 1 << 7
_FS_MAKE_REG = 1 << 8
_FS_MAKE_SOCK = 1 << 9
_FS_MAKE_FIFO = 1 << 10
_FS_MAKE_SYM = 1 << 12
_FS_REFER = 1 << 13
_FS_TRUNCATE = 1 << 14
_FS_IOCTL_DEV = 1 << 15

_READ_RIGHTS = _FS_READ_FILE | _FS_READ_DIR
_WRITE_RIGHTS = (
    _READ_RIGHTS
    | _FS_WRITE_FILE
    | _FS_REMOVE_DIR
    | _FS_REMOVE_FILE
    | _FS_MAKE_DIR
    | _FS_MAKE_REG
    | _FS_MAKE_SOCK
    | _FS_MAKE_FIFO
    | _FS_MAKE_SYM
    | _FS_REFER
    | _FS_TRUNCATE
)
# Rights a rule on a plain file (not a directory) may carry.
_FILE_RIGHTS = _FS_WRITE_FILE | _FS_READ_FILE | _FS_TRUNCATE


def _libc() -> Any:
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    return libc


def _checked(result: int, what: str) -> int:
    if result < 0:
        code = ctypes.get_errno()
        raise OSError(code, f"{what}: {os.strerror(code)}")
    return result


def landlock_abi() -> int:
    """The kernel's Landlock ABI version, or 0 without Landlock."""
    if not sys.platform.startswith("linux"):
        return 0
    flag_version = ctypes.c_uint32(1)
    result = _libc().syscall(
        ctypes.c_long(_SYS_LANDLOCK_CREATE_RULESET), None, ctypes.c_size_t(0), flag_version
    )
    return max(int(result), 0)


def landlock_ruleset(abi: int) -> tuple[int, int, int]:
    """`(handled_access_fs, scoped, ruleset_attr size)` for this ABI.

    ABI 1 and 2 cannot restrict truncation, so they are refused. ABI 4's TCP
    rules are not used: seccomp denies every socket. ABI 6's signal and abstract
    socket scoping is added on top of seccomp where the kernel has it.
    """
    if abi < 3:
        raise RuntimeError(f"Landlock ABI {abi} is too old: ABI 3 or later is required")
    handled = (1 << 15) - 1  # every right up to TRUNCATE
    if abi >= 5:
        handled |= _FS_IOCTL_DEV
    if abi >= 6:
        return handled, 3, 24
    return handled, 0, 16 if abi >= 4 else 8


def _apply_landlock(read_roots: list[str], write_roots: list[str]) -> None:
    path_only = getattr(os, "O_PATH", 0) | os.O_CLOEXEC  # O_PATH: Linux only
    libc = _libc()
    handled, scoped, size = landlock_ruleset(landlock_abi())
    attr = ctypes.create_string_buffer(struct.pack("=QQQ", handled, 0, scoped), 24)
    ruleset = _checked(
        libc.syscall(ctypes.c_long(_SYS_LANDLOCK_CREATE_RULESET), attr, ctypes.c_size_t(size), 0),
        "landlock_create_ruleset",
    )
    rules = [(path, _READ_RIGHTS) for path in (*LINUX_SYSTEM_READS, *read_roots)]
    rules += [(path, _WRITE_RIGHTS) for path in write_roots]
    rules.append(("/dev/null", _FS_READ_FILE | _FS_WRITE_FILE | _FS_TRUNCATE))
    for path, rights in rules:
        try:
            fd = os.open(path, path_only)
        except FileNotFoundError:
            continue  # a loader path this distribution does not have
        try:
            if not os.path.isdir(path):
                rights &= _FILE_RIGHTS
            rule = ctypes.create_string_buffer(struct.pack("=Qi", rights & handled, fd), 12)
            _checked(
                libc.syscall(ctypes.c_long(_SYS_LANDLOCK_ADD_RULE), ruleset, 1, rule, 0),
                f"landlock_add_rule({path})",
            )
        finally:
            os.close(fd)
    _checked(
        libc.syscall(ctypes.c_long(_SYS_LANDLOCK_RESTRICT_SELF), ruleset, 0),
        "landlock_restrict_self",
    )
    os.close(ruleset)


# ── Linux: seccomp ───────────────────────────────────────────────────────────

# (AUDIT_ARCH value, column in the number tables below)
SECCOMP_ARCHES = {"x86_64": (0xC000003E, 0), "aarch64": (0xC00000B7, 1)}

# name -> (x86_64, aarch64); None where the architecture has no such syscall.
_DENIED: dict[str, tuple[int | None, int | None]] = {
    # network
    "socket": (41, 198),
    "connect": (42, 203),
    "bind": (49, 200),
    "listen": (50, 201),
    "accept": (43, 202),
    "accept4": (288, 242),
    # processes
    "fork": (57, None),
    "vfork": (58, None),
    "execve": (59, 221),
    "execveat": (322, 281),
    # other processes
    "ptrace": (101, 117),
    "process_vm_readv": (310, 270),
    "process_vm_writev": (311, 271),
    "process_madvise": (440, 440),
    "pidfd_open": (434, 434),
    "pidfd_getfd": (438, 438),
    "pidfd_send_signal": (424, 424),
    "kcmp": (312, 272),
    "migrate_pages": (256, 238),
    "move_pages": (279, 239),
    "tkill": (200, 130),
    "rt_sigqueueinfo": (129, 138),
    "rt_tgsigqueueinfo": (297, 240),
    "setpriority": (141, 140),
    "ioprio_set": (251, 30),
    "sched_setparam": (142, 118),
    "sched_setscheduler": (144, 119),
    "sched_setattr": (314, 274),
    "sched_setaffinity": (203, 122),
    # ways around the other rules
    "io_uring_setup": (425, 425),
    "io_uring_enter": (426, 426),
    "io_uring_register": (427, 427),
    "bpf": (321, 280),
    "perf_event_open": (298, 241),
    "userfaultfd": (323, 282),
    "add_key": (248, 217),
    "request_key": (249, 218),
    "keyctl": (250, 219),
    "open_by_handle_at": (304, 265),
    # mounts and namespaces
    "mount": (165, 40),
    "umount2": (166, 39),
    "pivot_root": (155, 41),
    "chroot": (161, 51),
    "unshare": (272, 97),
    "setns": (308, 268),
    "open_tree": (428, 428),
    "move_mount": (429, 429),
    "fsopen": (430, 430),
    "fsconfig": (431, 431),
    "fsmount": (432, 432),
    "fspick": (433, 433),
    "mount_setattr": (442, 442),
    # hardware and process state, names behind the file rules, and watches
    "iopl": (172, None),
    "ioperm": (173, None),
    "modify_ldt": (154, None),
    "personality": (135, 92),
    "name_to_handle_at": (303, 264),
    "uselib": (134, None),
    "_sysctl": (156, None),
    "vhangup": (153, 58),
    "nfsservctl": (180, 42),
    "lookup_dcookie": (212, 18),
    "fanotify_init": (300, 262),
    "fanotify_mark": (301, 263),
    "inotify_init": (253, None),
    "inotify_init1": (294, 26),
    "inotify_add_watch": (254, 27),
    "get_robust_list": (274, 100),
    "statmount": (457, 457),
    "listmount": (458, 458),
    "open_tree_attr": (467, 467),
    "capset": (126, 91),  # capabilities are dropped before the filter is set
    # the machine itself, for a child that runs as root
    "reboot": (169, 142),
    "init_module": (175, 105),
    "finit_module": (313, 273),
    "delete_module": (176, 106),
    "kexec_load": (246, 104),
    "kexec_file_load": (320, 294),
    "swapon": (167, 224),
    "swapoff": (168, 225),
    "acct": (163, 89),
    "quotactl": (179, 60),
    "quotactl_fd": (443, 443),
    "syslog": (103, 116),
    "settimeofday": (164, 170),
    "clock_settime": (227, 112),
    "adjtimex": (159, 171),
    "clock_adjtime": (305, 266),
    "sethostname": (170, 161),
    "setdomainname": (171, 162),
    # System V and POSIX message IPC
    "shmget": (29, 194),
    "shmat": (30, 196),
    "shmctl": (31, 195),
    "shmdt": (67, 197),
    "semget": (64, 190),
    "semop": (65, 193),
    "semctl": (66, 191),
    "semtimedop": (220, 192),
    "msgget": (68, 186),
    "msgsnd": (69, 189),
    "msgrcv": (70, 188),
    "msgctl": (71, 187),
    "mq_open": (240, 180),
    "mq_unlink": (241, 181),
    # file metadata, which Landlock does not cover
    "chmod": (90, None),
    "fchmod": (91, 52),
    "fchmodat": (268, 53),
    "fchmodat2": (452, 452),
    "chown": (92, None),
    "fchown": (93, 55),
    "lchown": (94, None),
    "fchownat": (260, 54),
    "utime": (132, None),
    "utimes": (235, None),
    "futimesat": (261, None),
    "utimensat": (280, 88),
    "setxattr": (188, 5),
    "lsetxattr": (189, 6),
    "fsetxattr": (190, 7),
    "removexattr": (197, 14),
    "lremovexattr": (198, 15),
    "fremovexattr": (199, 16),
    "setxattrat": (463, 463),
    "removexattrat": (466, 466),
    "file_setattr": (469, 469),
}

_CONDITIONAL: dict[str, tuple[int, int]] = {
    "clone": (56, 220),
    "clone3": (435, 435),
    "socketpair": (53, 199),
    "kill": (62, 129),
    "tgkill": (234, 131),
    "prlimit64": (302, 261),
    "fcntl": (72, 25),
    "ioctl": (16, 29),
    "prctl": (157, 167),
}

_EPERM, _ENOSYS = 1, 38  # Linux values, whatever platform builds the program
_LOAD, _AND = 0x20, 0x54
_JEQ, _JGE, _JSET = 0x15, 0x35, 0x45
_RET = 0x06
_ALLOW, _KILL_PROCESS, _ERRNO = 0x7FFF0000, 0x80000000, 0x00050000
_CLONE_THREAD = 0x00010000
# CLONE_NEWNS, NEWCGROUP, NEWUTS, NEWIPC, NEWUSER, NEWPID, NEWNET
_CLONE_NAMESPACES = 0x7E020000
_PR_SET_PDEATHSIG = 1
# F_SETOWN, F_SETSIG, F_SETOWN_EX aim SIGIO at another process; F_SETLEASE and
# F_NOTIFY hold up or watch other processes' use of files.
_FCNTL_DENIED = (8, 10, 15, 1024, 1026)
# FIOSETOWN, SIOCSPGRP, TIOCSPGRP, TIOCSTI, TIOCLINUX, FS_IOC_SETFLAGS,
# FS_IOC_FSSETXATTR (file metadata, which Landlock does not cover)
_IOCTL_DENIED = (0x8901, 0x8902, 0x5410, 0x5412, 0x541C, 0x40086602, 0x401C5820)
# The newest syscall this filter was written against (file_setattr). Later ones
# are "not implemented", so a new kernel cannot open a way round it.
_LAST_SYSCALL = 469


def _arg(index: int) -> int:
    return 16 + 8 * index  # low word of seccomp_data.args[index]; both arches are little-endian


def seccomp_program(machine: str, pid: int) -> list[tuple[int, int, int, int]]:
    """The classic-BPF filter as `(code, jt, jf, k)` rows, for the process `pid`.

    A denylist, not an allowlist: the agent is arbitrary Python, and the calls
    CPython, its extensions and libc make differ by version and architecture.
    Files are Landlock's job, capabilities are gone, and syscalls newer than
    the list are refused.
    """
    audit_arch, column = SECCOMP_ARCHES[machine]
    deny = (_RET, 0, 0, _ERRNO | _EPERM)
    allow = (_RET, 0, 0, _ALLOW)
    program = [
        (_LOAD, 0, 0, 4),
        (_JEQ, 1, 0, audit_arch),
        (_RET, 0, 0, _KILL_PROCESS),
        (_LOAD, 0, 0, 0),
    ]
    if machine == "x86_64":
        program += [(_JGE, 0, 1, 0x40000000), deny]  # the x32 ABI
    program += [(_JGE, 0, 1, _LAST_SYSCALL + 1), (_RET, 0, 0, _ERRNO | _ENOSYS)]
    for numbers in _DENIED.values():
        number = numbers[column]
        if number is not None:
            program += [(_JEQ, 0, 1, number), deny]

    def rule(name: str, block: list[tuple[int, int, int, int]]) -> None:
        program.append((_JEQ, 0, len(block), _CONDITIONAL[name][column]))
        program.extend(block)  # every path through a block returns

    # glibc falls back to clone, whose flags a filter can read.
    rule("clone3", [(_RET, 0, 0, _ERRNO | _ENOSYS)])
    rule(
        "clone",  # a thread, never a process or a namespace
        [
            (_LOAD, 0, 0, _arg(0)),
            (_JSET, 2, 0, _CLONE_NAMESPACES),
            (_JSET, 0, 1, _CLONE_THREAD),
            allow,
            deny,
        ],
    )
    # The parent-death signal must stay.
    rule("prctl", [(_LOAD, 0, 0, _arg(0)), (_JEQ, 0, 1, _PR_SET_PDEATHSIG), deny, allow])
    rule(
        "socketpair",  # AF_UNIX stream only: asyncio needs it; a datagram one reaches syslog
        [
            (_LOAD, 0, 0, _arg(0)),
            (_JEQ, 0, 4, 1),
            (_LOAD, 0, 0, _arg(1)),
            (_AND, 0, 0, 0xF),
            (_JEQ, 0, 1, 1),
            allow,
            deny,
        ],
    )
    for name in ("kill", "tgkill"):
        rule(name, [(_LOAD, 0, 0, _arg(0)), (_JEQ, 0, 1, pid), allow, deny])
    rule("prlimit64", [(_LOAD, 0, 0, _arg(0)), (_JEQ, 1, 0, 0), (_JEQ, 0, 1, pid), allow, deny])
    for name, commands in (("fcntl", _FCNTL_DENIED), ("ioctl", _IOCTL_DENIED)):
        block = [(_LOAD, 0, 0, _arg(1))]
        for command in commands:
            block += [(_JEQ, 0, 1, command), deny]
        rule(name, [*block, allow])
    program.append(allow)
    return program


def _prctl(option: int, arg: Any, what: str) -> None:
    zero = ctypes.c_ulong(0)  # the kernel rejects garbage in the unused words
    _checked(_libc().prctl(option, arg[0], arg[1], zero, zero), what)


def _apply_seccomp() -> None:
    program = seccomp_program(platform.machine(), os.getpid())
    rows = ctypes.create_string_buffer(b"".join(struct.pack("=HBBI", *row) for row in program))

    class SockFprog(ctypes.Structure):
        _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.c_void_p)]

    prog = SockFprog(len(program), ctypes.cast(rows, ctypes.c_void_p))
    # PR_SET_SECCOMP, SECCOMP_MODE_FILTER
    _prctl(22, (ctypes.c_ulong(2), ctypes.byref(prog)), "prctl(PR_SET_SECCOMP)")


_SYS_CAPSET = {"x86_64": 126, "aarch64": 91}


def _drop_capabilities() -> None:
    """Empty every capability set, the bounding set included where we may: a
    child that runs as root keeps only what its uid owns."""
    libc = _libc()
    zero = ctypes.c_ulong(0)
    for capability in range(64):  # PR_CAPBSET_DROP; refused without CAP_SETPCAP
        libc.prctl(24, ctypes.c_ulong(capability), zero, zero, zero)
    libc.prctl(47, ctypes.c_ulong(4), zero, zero, zero)  # PR_CAP_AMBIENT_CLEAR_ALL
    header = ctypes.create_string_buffer(struct.pack("=Ii", 0x20080522, 0), 8)
    data = ctypes.create_string_buffer(24)
    number = ctypes.c_long(_SYS_CAPSET[platform.machine()])
    _checked(libc.syscall(number, header, data), "capset")
    with open("/proc/self/status", encoding="ascii") as handle:
        sets = dict(line.split(":", 1) for line in handle if line.startswith("Cap"))
    for name in ("CapInh", "CapPrm", "CapEff", "CapAmb"):
        if int(sets[name], 16):
            raise RuntimeError(f"could not drop capabilities: {name} is {sets[name].strip()}")


def _engage_linux(read_roots: list[str], write_roots: list[str], parent_pid: int) -> None:
    if platform.machine() not in SECCOMP_ARCHES or sys.maxsize <= 2**32:
        raise RuntimeError(f"no seccomp filter for architecture {platform.machine()!r}")
    if len(os.listdir("/proc/self/task")) != 1:
        raise RuntimeError("the process is not single-threaded, so it cannot confine itself")
    one, zero = ctypes.c_ulong(1), ctypes.c_ulong(0)
    _drop_capabilities()  # first: a change of credentials clears the death signal
    _prctl(_PR_SET_PDEATHSIG, (ctypes.c_ulong(9), zero), "prctl(PR_SET_PDEATHSIG)")  # SIGKILL
    if os.getppid() != parent_pid:
        raise RuntimeError("the parent is already gone")
    _prctl(38, (one, zero), "prctl(PR_SET_NO_NEW_PRIVS)")
    _apply_landlock(read_roots, write_roots)
    _apply_seccomp()


# ── the child ────────────────────────────────────────────────────────────────


def _self_check(roots: list[str]) -> None:
    """Raise unless a forbidden read and a forbidden socket are both refused."""
    import socket

    refused = (errno.EPERM, errno.EACCES)
    for probe in SELF_CHECK_PROBES:
        real = os.path.realpath(probe)
        if any(real == root or real.startswith(root.rstrip("/") + "/") for root in roots):
            continue
        try:
            with open(probe, "rb") as handle:
                handle.read(1)
        except FileNotFoundError:
            continue
        except OSError as exc:
            if exc.errno in refused:
                break
            raise
        raise RuntimeError(f"the sandbox is not engaged: {probe} is readable")
    else:
        raise RuntimeError("no file outside the declared roots to test the sandbox with")
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("127.0.0.1", 9))  # sends no packet
    except OSError as exc:
        if exc.errno in refused:
            return
        raise
    raise RuntimeError("the sandbox is not engaged: a network socket can be opened")


def _set_rlimits(cpu_seconds: int) -> None:
    import resource

    for limit, value in ((resource.RLIMIT_CORE, 0), (resource.RLIMIT_CPU, cpu_seconds)):
        hard = resource.getrlimit(limit)[1]
        if hard != resource.RLIM_INFINITY:
            value = min(value, hard)
        resource.setrlimit(limit, (value, value))


def _exit_with_parent(parent_pid: int) -> None:
    """Where the kernel cannot be asked to (macOS), watch from a thread. It is
    started before the agent's guard, and keeps the real `sleep`."""
    import threading
    import time

    sleep = time.sleep

    def watch() -> None:
        while os.getppid() == parent_pid:
            sleep(0.2)
        os._exit(1)

    threading.Thread(target=watch, name="tracefork-parent-watch", daemon=True).start()


class _Channel:
    def __init__(self, read_fd: int, write_fd: int) -> None:
        self._read_fd = read_fd
        self._write_fd = write_fd
        self._reader = FrameReader(max_header=_MAX_REPLY_BYTES, max_body=_MAX_REPLY_BYTES)
        self._ready: list[tuple[bytes, bytes]] = []

    def send(self, header: dict[str, Any], body: bytes = b"") -> None:
        view = memoryview(pack_frame(json.dumps(header).encode(), body))
        while view:
            view = view[os.write(self._write_fd, view) :]

    def receive(self) -> tuple[dict[str, Any], bytes]:
        while not self._ready:
            data = os.read(self._read_fd, 65536)
            if not data:
                raise SystemExit(1)  # the parent is gone
            self._ready += self._reader.feed(data)
        header, body = self._ready.pop(0)
        return json.loads(header), body


def _error_frame(exc: BaseException) -> dict[str, Any]:
    return {
        "kind": "error",
        "type": type(exc).__name__[:200],
        "message": str(exc)[:4000],
        "status": None,
        "violation": None,
    }


def _describe_failure(exc: BaseException) -> dict[str, Any]:
    from tracefork.boundary_guard import ConfinementViolationError
    from tracefork.fork import find_api_error

    api_error = find_api_error(exc)
    if api_error is not None:  # type and status only, never the body
        status = getattr(api_error, "status_code", None)
        frame = _error_frame(RuntimeError())
        return {**frame, "type": type(api_error).__name__, "status": status}
    frame = _error_frame(exc)
    seen: set[int] = set()
    cause: BaseException | None = exc
    while cause is not None and id(cause) not in seen:
        seen.add(id(cause))
        if isinstance(cause, ConfinementViolationError) and cause.violation_kind:
            attempted = str(cause.attempted)[:4000]
            frame["violation"] = {"kind": cause.violation_kind, "attempted": attempted}
            break
        cause = cause.__cause__ or cause.__context__
    return frame


def _run_agent(channel: _Channel, init: dict[str, Any]) -> None:
    import importlib
    import threading

    import anthropic
    import httpx2

    from tracefork.boundary_guard import BoundaryGuard, ConfinementSpec
    from tracefork.nondet import BranchNondet, run_with_nondet, takes_nondet

    lock = threading.Lock()
    sent = 0

    class PipeTransport(httpx2.BaseTransport):
        def handle_request(self, request: httpx2.Request) -> httpx2.Response:
            nonlocal sent
            header = {
                "kind": "request",
                "method": request.method,
                "url": str(request.url),
                "headers": [
                    [name, request.headers[name]]
                    for name in ("anthropic-beta",)
                    if name in request.headers
                ],
            }
            with lock:
                channel.send(header, request.read())
                sent += 1
                reply, body = channel.receive()
            if reply["kind"] == "connect_error":
                raise httpx2.ConnectError("the parent could not reach the model", request=request)
            return httpx2.Response(
                reply["status"],
                headers={"content-type": reply["content_type"]},
                content=body,
                request=request,
            )

    module_name, _, qualname = init["agent"].partition(":")
    agent: Any = importlib.import_module(module_name)
    for part in qualname.split("."):
        agent = getattr(agent, part)
    client = anthropic.Anthropic(
        api_key="sk-ant-sandbox",  # a placeholder: the parent holds the credential
        base_url=PLACEHOLDER_ORIGIN,
        max_retries=0,
        http_client=httpx2.Client(transport=PipeTransport()),
    )
    spec = ConfinementSpec(
        writable_roots=tuple(init["writable_roots"]), allowed_hosts=tuple(init["allowed_hosts"])
    )
    nondet = None
    draws = init["draws"]
    if draws is not None:
        passed = set(init["pass_env"])

        class ChildNondet(BranchNondet):
            def get_env(self, name: str, default: str | None = None) -> str | None:
                # This environment is not the parent's: a fresh draw of a
                # variable that was not passed in would silently differ.
                if self._diverged() and not (
                    name in passed or name in ("LANG", "TZ") or name.startswith("LC_")
                ):
                    raise RuntimeError(
                        f"the sandbox has no environment variable {name!r}: add it to "
                        "pass_env (--sandbox-env)"
                    )
                return super().get_env(name, default)

        source = ChildNondet(
            [(kind, value) for kind, value in draws["recorded"]],
            draws["provenance"],
            diverged=lambda: sent > draws["step"],  # as `ForkTransport` counts
        )
        if source.sdk_ids_excluded or takes_nondet(agent, marked=False):
            nondet = source
    with BoundaryGuard(confinement=spec):
        if nondet is None:
            agent(client)
        else:
            run_with_nondet(
                agent, client, nondet=nondet, patch_uuid=nondet.sdk_ids_excluded, scoped=True
            )
    if nondet is None:
        channel.send({"kind": "done", "served": None})
    else:
        channel.send(
            {"kind": "done", "served": nondet.prefix_draws},
            json.dumps(nondet.draws).encode(),
        )


def main(argv: list[str]) -> int:
    channel = _Channel(int(argv[1]), int(argv[2]))
    init, _ = channel.receive()
    try:
        _set_rlimits(init["cpu_seconds"])
        if init["backend"] == "landlock":
            _engage_linux(init["read_roots"], init["writable_roots"], init["parent_pid"])
        # "seatbelt" was applied by sandbox-exec; anything else confines nothing
        # and fails the self-check.
        _self_check([*init["read_roots"], *init["writable_roots"]])
    except BaseException as exc:
        channel.send(_error_frame(exc))
        return 1
    channel.send({"kind": "ready"})
    try:
        if init["backend"] != "landlock":
            _exit_with_parent(init["parent_pid"])
        import site

        site.main()  # .pth files run here, inside the sandbox
        parent_path = init["sys_path"]
        sys.path[:] = parent_path + [p for p in sys.path if p not in parent_path]
        _run_agent(channel, init)
    except BaseException as exc:
        try:
            frame = _describe_failure(exc)
        except BaseException:
            frame = _error_frame(exc)
        channel.send(frame)
        return 1
    finally:
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
