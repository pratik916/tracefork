"""What the parent of a sandboxed fork will do on the child's behalf.

The child is hostile. Two things it asks for reach outside its confinement, and
both are checked here, in the parent, failing closed:

* a **live model request**, sent with the user's credential. The provider can
  act on it (fetch a URL, call an MCP server, run a tool), which would take data
  past the sandbox and its host allowlist. Only what the parent tape's own
  requests already used may continue (`RequestPolicy`);
* a **writable root**, where the child can plant something that later runs
  outside the sandbox (`check_writable_root`).
"""

from __future__ import annotations

import json
import os
import site
import stat
import sys
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any, NoReturn

import httpx2

from .boundary_guard import ConfinementViolationError

__all__ = ["BETA_EXTENSION", "RequestPolicy", "within", "check_writable_root"]

#: `request.extensions` key holding the `anthropic-beta` header the child sent.
BETA_EXTENSION = "tracefork_child_beta"

# Body keys that only shape what the model writes. Every other key is allowed
# only with a value the parent tape itself sent.
_PLAIN_KEYS = frozenset(
    {
        "model",
        "messages",
        "system",
        "max_tokens",
        "metadata",
        "stop_sequences",
        "stream",
        "temperature",
        "top_k",
        "top_p",
        "tools",
        "tool_choice",
        "thinking",
        "output_config",
        "service_tier",
    }
)
# Blocks whose `input` is data the model wrote, which the provider does not act on.
_TOOL_USES = ("tool_use", "server_tool_use", "mcp_tool_use")
# Content sources that carry their own content.
_INLINE_SOURCES = ("base64", "text", "content")
_QUERIES = (b"", b"beta=true")


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False)


def _references(node: Any) -> Iterator[tuple[str, str]]:
    """Everything in `node` that the provider would have to go and get."""
    if isinstance(node, list):
        for item in node:
            yield from _references(item)
    if not isinstance(node, dict):
        return
    source = node.get("source")
    if isinstance(source, dict) and source.get("type") not in (*_INLINE_SOURCES, "url", "file"):
        yield "content source", _canonical(source)
    if node.get("type") == "url":
        yield "url", _canonical(node.get("url"))
    if node.get("type") in ("file", "container_upload") or node.get("file_id") is not None:
        yield "file id", _canonical(node.get("file_id"))
    for key, value in node.items():
        if not (key == "input" and node.get("type") in _TOOL_USES):
            yield from _references(value)


def _capabilities(body: dict[str, Any]) -> Iterator[tuple[str, str]]:
    """What a request body asks the provider to do beyond writing a reply."""
    for key, value in body.items():
        if key not in _PLAIN_KEYS:
            for item in value if isinstance(value, list) else [value]:
                yield key, _canonical(item)
    tools = body.get("tools", [])
    for tool in tools if isinstance(tools, list) else [tools]:
        # A tool with no type, or "custom", runs in the agent. Anything else may
        # run at the provider, so it must be one the recorded run declared.
        if not isinstance(tool, dict) or tool.get("type") not in (None, "custom"):
            if isinstance(tool, dict):
                tool = {k: v for k, v in tool.items() if k != "cache_control"}
            yield "tool", _canonical(tool)
    yield from _references(body.get("messages"))
    yield from _references(body.get("system"))


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    found = dict(pairs)
    if len(found) != len(pairs):
        raise ValueError("duplicate key")
    return found


def _parse_body(content: bytes) -> dict[str, Any]:
    """`ValueError` unless `content` is one UTF-8 JSON object that every parser
    reads the same way."""
    body = json.loads(content.decode("utf-8"), object_pairs_hook=_unique)
    if not isinstance(body, dict):
        raise ValueError("not an object")
    return body


class RequestPolicy:
    """Checks each live request of a sandboxed fork and returns the one to send.

    The body on the wire is re-serialized from what was checked, so the provider
    cannot read it differently. `allow_server_side` drops the comparison with the
    recorded requests; the method, endpoint and header rules still apply.
    """

    def __init__(
        self,
        recorded: Iterable[bytes],
        base_url: httpx2.URL,
        *,
        allow_server_side: bool = False,
        allowed_betas: tuple[str, ...] = (),
    ) -> None:
        base = base_url.raw_path.rstrip(b"/")
        self._paths = (base + b"/v1/messages", base + b"/v1/messages/count_tokens")
        self._allow_server_side = allow_server_side
        self._betas = set(allowed_betas)
        self._recorded: set[tuple[str, str]] = set()
        for content in recorded:
            try:
                self._recorded.update(_capabilities(_parse_body(content)))
            except (ValueError, RecursionError):
                continue  # not a JSON request: it justifies nothing

    def check(self, request: httpx2.Request) -> httpx2.Request:
        path, _, query = request.url.raw_path.partition(b"?")
        if request.method != "POST" or path not in self._paths or query not in _QUERIES:
            attempted = f"{request.method} {request.url.path}"
            self._refuse(attempted, "only POST to the Messages endpoints is allowed")
        for beta in str(request.extensions.get(BETA_EXTENSION, "")).split(","):
            if beta.strip() and beta.strip() not in self._betas:
                self._refuse(f"anthropic-beta {beta.strip()}", "it is not in allowed_betas")
        try:
            body = _parse_body(request.read())
            if not self._allow_server_side:
                for kind, value in _capabilities(body):
                    if (kind, value) not in self._recorded:
                        self._refuse(
                            f"{kind} {value[:200]}",
                            "the recorded run did not use it (see allow_server_side)",
                        )
            wire = json.dumps(body, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            content = wire.encode("utf-8")
        except (ValueError, RecursionError) as exc:
            self._refuse("request body", f"it is not plain JSON ({type(exc).__name__})")
        headers = request.headers.copy()
        headers.pop("content-length", None)
        return httpx2.Request(
            request.method,
            request.url,
            headers=headers,
            content=content,
            extensions=request.extensions,
        )

    def _refuse(self, attempted: str, why: str) -> NoReturn:
        attempted = "".join(c for c in attempted if c.isprintable())
        raise ConfinementViolationError(
            f"live call from the sandbox denied: {attempted!r}: {why}",
            violation_kind="connect",
            attempted=attempted,
        )


# ── writable roots ──────────────────────────────────────────────────────────

_SYSTEM_DIRS = (
    "/etc",
    "/usr",
    "/bin",
    "/sbin",
    "/lib",
    "/lib64",
    "/boot",
    "/dev",
    "/proc",
    "/sys",
    "/var/spool",
    "/System",
    "/Library",
)
_CODE_SUFFIXES = (".py", ".pyc", ".pyo", ".pyw", ".pyd", ".pth", ".so", ".dylib")
_MAX_ENTRIES = 20_000


def _identity(path: str) -> tuple[int, int] | None:
    try:
        info = os.stat(path)
    except OSError:
        return None
    return info.st_dev, info.st_ino


def within(path: str, other: str) -> bool:
    """Whether the real path `path` is `other` or inside it. Compared by file
    identity, so another spelling on a case-insensitive filesystem is caught."""
    wanted = _identity(other)
    if wanted is None:  # nothing there yet: compare the names
        a, b = path.casefold(), other.casefold()
        return a == b or a.startswith(b.rstrip(os.sep) + os.sep)
    return any(_identity(str(p)) == wanted for p in (Path(path), *Path(path).parents))


def _relative(path: str, root: str) -> list[str]:
    """The components of `path` below `root`."""
    wanted = _identity(root)
    parts: list[str] = []
    current = Path(path)
    while _identity(str(current)) != wanted and current != current.parent:
        parts.append(current.name.casefold())
        current = current.parent
    return parts[::-1]


def _planted_code(path: str) -> str | None:
    """Why the existing content of `path` must not be writable, or `None`."""

    def unreadable(error: OSError) -> None:
        raise error

    def entries() -> Iterator[tuple[str, str]]:
        if not os.path.isdir(path):
            yield os.path.basename(path), path
            return
        for parent, directories, files in os.walk(path, onerror=unreadable):
            for name in (*directories, *files):
                yield name, os.path.join(parent, name)

    try:
        for count, (name, full) in enumerate(entries()):
            if count >= _MAX_ENTRIES:
                return f"it holds more than {_MAX_ENTRIES} entries, too many to check"
            info = os.lstat(full)
            if name.casefold() == ".git":
                return f"it holds a git repository ({full!r})"
            if name.casefold().endswith(_CODE_SUFFIXES):
                return f"it holds code ({full!r})"
            if stat.S_ISREG(info.st_mode):
                if info.st_mode & 0o111:
                    return f"it holds an executable ({full!r})"
                if info.st_nlink > 1:
                    return f"it holds a hard link ({full!r}), which may be a file elsewhere"
    except OSError as exc:
        return f"it cannot be checked ({type(exc).__name__}: {exc.filename!r})"
    return None


def check_writable_root(path: str, protected: Iterable[str]) -> str | None:
    """Why the real path `path` must not be writable, or `None`.

    Refused: anything that equals, contains or lies inside the Python
    installation, user site, a `protected` path or a system directory; anything
    that equals or contains the working directory or an import or `PATH` entry;
    anything inside such an entry, except a data directory below the working
    directory; dot files and `bin`/`Library` under home; git directories,
    Python packages, and whatever already holds code or an executable.
    """
    real = os.path.realpath
    cwd = real(os.getcwd())
    home = real(os.path.expanduser("~"))
    in_project = within(path, cwd) and _identity(path) != _identity(cwd)

    installed = [real(p) for p in (sys.prefix, sys.base_prefix, site.getusersitepackages())]
    for other in (*installed, *(real(p) for p in protected)):
        if within(path, other) or within(other, path):
            return f"it overlaps {other!r}"

    imports = [real(p or cwd) for p in sys.path]
    commands = [real(p or cwd) for p in os.environ.get("PATH", "").split(os.pathsep)]
    for entry in dict.fromkeys([cwd, *imports, *commands]):
        if os.path.exists(entry) and within(entry, path):
            return f"it holds {entry!r}, the working directory or an import or PATH entry"
        if within(path, entry) and not (in_project and within(cwd, entry)):
            return f"it is inside {entry!r}, which is on sys.path or PATH"

    if not in_project:
        for other in _SYSTEM_DIRS:
            if within(path, real(other)):
                return f"it is inside the system directory {other!r}"
        if within(path, home):
            first = _relative(path, home)[0]
            if first.startswith(".") or first in ("bin", "library"):
                return "it is a startup file or configuration directory in your home directory"
    elif any(part.startswith(".") for part in _relative(path, cwd)):
        return "it is a dot file or dot directory of the project"
    elif os.path.basename(path) in {*sys.stdlib_module_names, *sys.modules}:
        if _identity(os.path.dirname(path)) == _identity(cwd):
            return "its name is that of a module, which it could shadow"

    if ".git" in (part.casefold() for part in Path(path).parts):
        return "it is inside a git directory"
    for directory in (Path(path), *Path(path).parents):
        if (directory / "__init__.py").exists():
            return f"it is inside the Python package {str(directory)!r}"
    return _planted_code(path)
