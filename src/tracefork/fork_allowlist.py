"""Fork-endpoint allowlist and single-fork cost estimator (tracefork-bge.36).

Nothing is fork-able through the click-to-fork server endpoints
(`server.py`'s `POST /api/run/{id}/fork[/estimate]`) unless the operator
names it explicitly — the same opt-in-only security posture `plugins.py`'s
entry-point registry already establishes for provider adapters/oracles/
matchers: merely running the server must never be enough, by itself, to let
a request re-execute arbitrary agent code.
"""

from __future__ import annotations

import importlib
import os
from collections.abc import Callable, Iterable
from typing import Any, cast

from .blame import exchange_costs
from .errors import TraceforkError
from .tape import Tape

__all__ = [
    "FORK_AGENTS_ENV",
    "AgentNotAllowlistedError",
    "parse_allowlist_entries",
    "parse_allowlist_env",
    "resolve_agent_fn",
    "estimate_single_fork_usd",
]


#: Comma-separated `name=module:fn` pairs, e.g. "my_agent=pkg.mod:run_agent".
#: Unset (the default) means: nothing allowlisted, every fork endpoint 403s.
FORK_AGENTS_ENV = "TRACEFORK_FORK_AGENTS"


class AgentNotAllowlistedError(RuntimeError, TraceforkError):
    """Raised when an `agent_name` isn't in the fork endpoint's allowlist."""


def parse_allowlist_entries(entries: Iterable[str]) -> dict[str, str]:
    """Parse `name=module:fn` entries into `{name: "module:fn"}`.

    Raises `ValueError` naming the first malformed entry. Nothing is imported.
    """
    allowlist: dict[str, str] = {}
    for entry in entries:
        name, _, path = entry.partition("=")
        name, path = name.strip(), path.strip()
        module, _, fn_name = path.partition(":")
        if not (
            name
            and fn_name.isidentifier()
            and all(part.isidentifier() for part in module.split("."))
        ):
            raise ValueError(f"malformed agent entry {entry!r}: expected name=module:fn")
        allowlist[name] = path
    return allowlist


def parse_allowlist_env(raw: str | None = None) -> dict[str, str]:
    """Parse `"name=module:fn,name2=module:fn2"` into `{name: "module:fn"}`.

    Reads `TRACEFORK_FORK_AGENTS` when `raw` is `None` (mirrors
    `plugins.py`'s `_env_allowlist` env-var pattern); an unset/empty value
    parses to `{}` — opt-in only, never a default-open allowlist. Blank entries
    are skipped; a malformed one raises `ValueError`.
    """
    text = os.environ.get(FORK_AGENTS_ENV, "") if raw is None else raw
    return parse_allowlist_entries(e.strip() for e in text.split(",") if e.strip())


def resolve_agent_fn(agent_name: str, allowlist: dict[str, str]) -> Callable[..., Any]:
    """Resolve `agent_name`'s `"module:fn"` import path from `allowlist`.

    Raises `AgentNotAllowlistedError` (naming what IS allowlisted, the same
    style `Registry.get_or_raise` already uses) when `agent_name` isn't a
    key in `allowlist` — never a bare `KeyError`/`ImportError` leaking an
    internal detail to an HTTP caller.
    """
    path = allowlist.get(agent_name)
    if path is None:
        raise AgentNotAllowlistedError(
            f"agent {agent_name!r} is not allowlisted for forking; allowlisted: {sorted(allowlist)}"
        )
    module_path, _, fn_name = path.rpartition(":")
    module = importlib.import_module(module_path)
    return cast("Callable[..., Any]", getattr(module, fn_name))


def estimate_single_fork_usd(tape: Tape, step: int, model: str | None = None) -> float:
    """Price ONE targeted fork at `step` (k=1): the tail calls after it, each
    by what its own step recorded (`blame.exchange_costs`).

    Deliberately not `blame.BudgetGovernor.estimate`, which prices a full
    multi-step blame sweep and would badly overstate a single click-to-fork.
    ``model`` (default ``None``) overrides each exchange's own model. Returns
    ``0.0`` when no tail calls remain or the tape is empty. An upper-leaning
    estimate, not a cap: the counterfactual tail can run longer than recorded.
    """
    return sum(exchange_costs(tape, model)[max(0, step + 1) :], 0.0)
