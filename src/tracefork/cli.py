"""tracefork CLI — entry point for all commands.

    tracefork <command> [args]

Commands: replay, verify, fork, coalition-fork, diff, converge, conflicts,
settlement-diff, report, receipt, release-receipt, serve, blame, tournament,
validate, bench, export, ingest, prune, proxy, coverage, corpus-blame, locate,
query, bundle-export, bundle-import, plus the `eval` sub-app (run/propose), the
`branch` sub-app (descendants/ancestors/siblings) and the `session` sub-app (create/spawn/show/
board/cost/divergence/record/replay/fork/blame/cross-blame/chaos/serve).
"""

from __future__ import annotations

import importlib
import json
import os
import re
import sqlite3
import sys
from dataclasses import asdict, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import typer
import typer.core

from tracefork.config import TraceforkConfig

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from tracefork.boundary_guard import ConfinementViolationError
    from tracefork.convergence import ConvergenceResult
    from tracefork.diff import StepDiff
    from tracefork.effects import Effect, UnreadableResponse
    from tracefork.locate import TapeHit
    from tracefork.matcher import RequestMatcher
    from tracefork.replay import VerificationResult
    from tracefork.sandbox import SandboxOptions
    from tracefork.store import TapeStore
    from tracefork.tape import Tape

__all__ = [
    "app",
    "replay",
    "verify",
    "fork",
    "coalition_fork",
    "diff",
    "converge",
    "conflicts",
    "settlement_diff",
    "report",
    "receipt",
    "release_receipt",
    "serve",
    "blame",
    "validate",
    "bench",
    "export",
    "ingest",
    "bundle_export",
    "bundle_import",
    "prune",
    "proxy",
    "coverage",
    "corpus_blame",
    "tournament",
    "locate",
    "query",
    "eval_app",
    "eval_run",
    "eval_propose",
    "branch_app",
    "branch_descendants_cmd",
    "branch_ancestors_cmd",
    "branch_siblings_cmd",
    "session_app",
    "session_create",
    "session_spawn",
    "session_show",
    "session_board",
    "session_cost",
    "session_divergence",
    "session_record",
    "session_replay_cmd",
    "session_fork",
    "session_blame",
    "session_cross_blame",
    "session_chaos_cmd",
    "session_serve",
]


def _exit_on_storage_error(exc: BaseException, what: str) -> None:
    """Print one line naming `what` and exit 1 if `exc` says a tape or store file
    cannot be read. Otherwise return, so the caller re-raises: a programming
    error keeps its traceback."""
    from tracefork.tape import CorruptTapeError

    if isinstance(exc, sqlite3.OperationalError):
        code = getattr(exc, "sqlite_errorcode", 0) & 0xFF
        if code == sqlite3.SQLITE_ERROR and not re.match(r"no such (table|column)", str(exc)):
            return  # our own SQL is wrong
        damaged = code in (sqlite3.SQLITE_ERROR, sqlite3.SQLITE_CORRUPT, sqlite3.SQLITE_NOTADB)
    elif type(exc) is sqlite3.DatabaseError or isinstance(exc, CorruptTapeError):
        damaged = True
    elif isinstance(exc, OSError):
        damaged = False
    else:
        return
    problem = "corrupt or truncated" if damaged else "cannot open"
    _err(" ".join(f"{problem} {what} ({exc})".split()))
    raise typer.Exit(1) from exc


class _StorageErrorGroup(typer.core.TyperGroup):
    """Turns a storage error no command handled into one line and exit 1. Only
    errors raised inside the storage modules count: an agent's own sqlite3 or
    file error keeps its traceback."""

    def invoke(self, ctx: Any) -> Any:
        try:
            return super().invoke(ctx)
        except (sqlite3.DatabaseError, OSError, ValueError) as exc:
            tb = exc.__traceback__
            while tb is not None and tb.tb_next is not None:
                tb = tb.tb_next
            module = tb.tb_frame.f_globals.get("__name__") if tb is not None else None
            if module in ("tracefork.tape", "tracefork.store"):
                _exit_on_storage_error(exc, "tape or store")
            raise


app = typer.Typer(
    name="tracefork", help="Time-travel debugger for AI agents.", cls=_StorageErrorGroup
)

# Module-level so `TRACEFORK_DB_PATH`/`TRACEFORK_BUDGET_USD` (if set) become the
# CLI's own option defaults below; unset (the common case), these equal today's
# hardcoded literals ("store.db", 5.0) exactly — see `config.py`.
_DEFAULT_CONFIG = TraceforkConfig.from_env()


def _err(msg: str) -> None:
    """Write one diagnostic line to stderr.

    The CLI's actual data payload (a JSON report, a receipt, `query`'s query
    result, ...) stays on stdout so `tracefork <cmd> | jq` keeps working;
    every banner/warning/error goes through here instead, so
    `2>/dev/null` actually suppresses it and `1>/dev/null` doesn't.
    """
    typer.echo(msg, err=True)


def _check_provider_or_exit(provider: str | None) -> None:
    if provider is None:
        return
    from tracefork.providers import registered_providers

    if provider not in registered_providers():
        _err(f"unknown --provider {provider!r}; registered: {', '.join(registered_providers())}")
        raise typer.Exit(1)


def _resolve_agent(spec: str, option: str = "--agent") -> Callable[..., Any]:
    """Resolve a `pkg.module:fn_name` agent spec into the callable it names.

    Turns the three ways this goes wrong for a newcomer into one actionable
    stderr message + exit 1, instead of a raw traceback into `importlib`'s
    internals: no `:` in `spec` (a bare unpack `ValueError`), an unimportable
    module (`ModuleNotFoundError`), or a name the module doesn't define
    (`AttributeError`).
    """
    if ":" not in spec:
        _err(
            f"invalid {option} {spec!r}: expected the form 'pkg.module:fn_name' "
            "(a dotted module path, a colon, then the callable's name)"
        )
        raise typer.Exit(1)
    module_path, fn_name = spec.rsplit(":", 1)
    try:
        module = importlib.import_module(module_path)
    except ModuleNotFoundError as exc:
        _err(f"invalid {option} {spec!r}: module {module_path!r} not found ({exc})")
        raise typer.Exit(1) from exc
    try:
        return cast("Callable[..., Any]", getattr(module, fn_name))
    except AttributeError as exc:
        _err(f"invalid {option} {spec!r}: {module_path!r} has no attribute {fn_name!r}")
        raise typer.Exit(1) from exc


_MATCHER_OPTION: str | None = typer.Option(
    None,
    "--matcher",
    help="Matcher the tape was recorded with: a registered name, or 'pkg.mod:attr' naming "
    "a Redactor, a RequestMatcher, or a zero-argument function returning either. Needed "
    "for a redactor other than safe_defaults()",
)


def _load_matcher(spec: str | None) -> RequestMatcher | None:
    """Resolve a `--matcher` value, or print one stderr line and exit 1."""
    if spec is None:
        return None
    from tracefork.matcher import RequestMatcher, get_matcher, registered_matchers
    from tracefork.redact import Redactor

    if ":" not in spec:
        if spec not in registered_matchers():
            _err(
                f"invalid --matcher {spec!r}: not one of {registered_matchers()} "
                "and not of the form 'pkg.module:attr'"
            )
            raise typer.Exit(1)
        return get_matcher(spec)
    obj: Any = _resolve_agent(spec, "--matcher")
    # A matcher *class* also satisfies the runtime protocol, so test for it first.
    is_factory = isinstance(obj, type) or not isinstance(obj, (Redactor, RequestMatcher))
    if is_factory and callable(obj):
        try:
            obj = obj()
        except Exception as exc:
            _err(f"invalid --matcher {spec!r}: calling it failed ({type(exc).__name__}: {exc})")
            raise typer.Exit(1) from exc
    if isinstance(obj, Redactor):
        return obj.matcher()
    if isinstance(obj, type) or not isinstance(obj, RequestMatcher):
        _err(f"invalid --matcher {spec!r}: not a Redactor or RequestMatcher")
        raise typer.Exit(1)
    return obj


def _matcher_or_exit(tape: Tape, spec: str | None) -> tuple[RequestMatcher | None, bool]:
    """`replay.matcher_for_tape` for the CLI: (matcher, assumed)."""
    from tracefork.replay import ProvenanceMismatchError, matcher_for_tape

    supplied = _load_matcher(spec)
    try:
        return matcher_for_tape(tape, supplied)
    except ProvenanceMismatchError as exc:
        _err(str(exc))
        raise typer.Exit(1) from exc


def _verify_for_artifact_or_exit(
    tape: Tape, agent_fn: Callable[..., Any], spec: str | None
) -> VerificationResult:
    """`replay.verify_for_artifact` for the CLI: exits 1 before anything is written."""
    from tracefork.replay import AssumedRedactorError, ProvenanceMismatchError, verify_for_artifact

    supplied = _load_matcher(spec)
    try:
        return verify_for_artifact(tape, agent_fn, supplied)
    except (AssumedRedactorError, ProvenanceMismatchError) as exc:
        _err(str(exc))
        raise typer.Exit(1) from exc


def _refuse_content_redacted(tape: Tape) -> None:
    """Forking would send placeholder prompts to a paid API."""
    if tape.content_redacted:
        _err(
            "tape is content-redacted, so its prompts and responses are placeholders that "
            "cannot be replayed or graded; record without content redaction"
        )
        raise typer.Exit(1)


def _check_assumed_redactor(
    tape: Tape,
    agent_fn: Callable[..., Any],
    matcher: RequestMatcher | None,
    *,
    needed_step: int,
) -> None:
    """A $0 replay, before any spend, that an assumed redactor reproduces every
    request up to `needed_step`. Without it each trial would diverge and be
    graded UNDEFINED after paying for nothing."""
    from tracefork.replay import ASSUMED_REDACTOR_NOTE, ReplayVerifier

    if ReplayVerifier(tape, agent_fn, matcher=matcher).verify().matched <= needed_step:
        _err(f"replay diverged: {ASSUMED_REDACTOR_NOTE}")
        raise typer.Exit(1)


def _exit_on_divergence(exc: BaseException) -> None:
    """One clean line for a fork that diverged from its parent tape."""
    from tracefork.nondet import find_divergence

    divergence = find_divergence(exc)
    if divergence is None:
        return
    _err(str(divergence))
    raise typer.Exit(1) from exc


def _gate_fork_spend(tape: Tape, step: int, live_calls: int, budget: float) -> None:
    """Print what a fork's `live_calls` tail calls should cost, and exit 1 before
    the agent runs if that is over `budget`. `step` is only the estimator's way
    of naming that call count."""
    from tracefork.fork_allowlist import estimate_single_fork_usd

    est_usd = estimate_single_fork_usd(tape, step)
    typer.echo(f"  Fork estimate: {live_calls} live call(s), ~${est_usd:.4f}")
    if not est_usd <= budget:
        _err(f"  Estimated cost ${est_usd:.4f} exceeds budget ${budget:.4f}.")
        _err("  Use --budget to increase it, or fork at a later step.")
        raise typer.Exit(1)


def _require_step_in_range(tape: Tape, step: int, option: str) -> None:
    n = len(tape.exchanges)
    if not 0 <= step < n:
        raise typer.BadParameter(f"{option} step {step} out of range [0, {n})")


def _list_written_files(roots: dict[str, tuple[int, int]]) -> None:
    """Name what a sandboxed agent left behind, even when its fork failed."""
    from tracefork.sandbox_policy import written_files

    files, problems = written_files(roots)
    if files:
        _err(f"  The agent left {len(files)} file(s). They are untrusted: check them before use.")
        for path in files[:20]:
            _err(f"    {path!r}")
        if len(files) > 20:
            _err(f"    ... and {len(files) - 20} more")
    for problem in problems[:20]:
        _err(f"  Warning: {problem}")
    if len(problems) > 20:
        _err(f"  Warning: {len(problems) - 20} more places could not be listed")


def _exit_on_live_tail_error(exc: BaseException) -> None:
    """One clean line for a fork whose live tail could not be recorded.

    An API error's body, cause and traceback are never printed: an upstream may
    echo the credential back.
    """
    from tracefork.fork import MissingCredentialError, describe_api_error, find_api_error

    if isinstance(exc, MissingCredentialError):
        _err(str(exc))
    elif (api_error := find_api_error(exc)) is not None:
        _err(f"live tail failed: {describe_api_error(api_error)}")
    else:
        return
    raise typer.Exit(1) from None


_FORK_BUDGET_OPTION = typer.Option(
    _DEFAULT_CONFIG.budget_usd,
    "--budget",
    help="USD limit on the fork's estimated cost. An estimate check, not a hard cap: "
    "a changed agent may make more calls than were recorded.",
)

_FORK_BILLING_HELP = (
    "Steps before the fork point are free. Forking before the last step calls the live "
    "API with your credentials and is billed."
)


def _fork_matcher_or_exit(tape: Tape, spec: str | None) -> RequestMatcher | None:
    """`_matcher_or_exit` for a command that persists new exchanges: an assumed
    redactor may be weaker than the recording's own, so it is refused."""
    from tracefork.redact import shows_redaction

    matcher, assumed = _matcher_or_exit(tape, spec)
    if not assumed and getattr(matcher, "redactor", None) is None and shows_redaction(tape):
        remedy = "fn must return RedactingMatcher(IDENTITY_MATCHER, redactor, name='identity')"
        if tape.provenance.get("matcher_name") == "identity":
            _err(
                "tape holds redacted tool frames (or was recorded with redactor= on a bare "
                f"transport), and a fork saves new exchanges. Pass --matcher module:fn; {remedy}"
            )
            raise typer.Exit(1)
        _err(
            "tape shows redaction (a redaction marker, or the REDACTED placeholder on a tape "
            "too old to carry one), and a fork saves new exchanges. Name the redactor: "
            "--matcher module:fn, or --matcher tracefork.redact:safe_defaults. If the tape was "
            "recorded with redactor= on a bare transport, "
            f"{remedy}"
        )
        raise typer.Exit(1)
    if assumed:
        _err(
            "tape was recorded with a redactor, whose rules are never stored on a tape. A fork "
            "saves new exchanges, so name it: --matcher module:fn (the same environment), or "
            "--matcher tracefork.redact:safe_defaults if that was the recording's redactor"
        )
        raise typer.Exit(1)
    return matcher


def _require_store_or_exit(path: Path) -> None:
    """Exit 1 unless `path` holds a tracefork store. Read-only, so another
    application's database does not gain our tables."""
    try:
        con = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
        try:
            con.execute("SELECT run_id, tape_bytes FROM tapes LIMIT 0")
        finally:
            con.close()
    except sqlite3.DatabaseError as exc:
        if re.match(r"no such (table|column)", str(exc)):
            _err(f"{str(path)!r} is not a tracefork store ({exc})")
            raise typer.Exit(1) from exc
        _exit_on_storage_error(exc, f"store at {str(path)!r}")
        raise


def _open_store_or_exit(path: Path, *, create: bool = False) -> TapeStore:
    """Open a store, or print one line and exit 1. A missing path is an error
    unless `create` is set."""
    from tracefork.store import TapeStore

    if os.path.exists(path):  # unlike Path.exists on 3.12, never raises
        _require_store_or_exit(path)
    elif not create:
        _err(f"No store found at {path}")
        raise typer.Exit(1)
    try:
        return TapeStore(str(path))
    except (sqlite3.DatabaseError, OSError) as exc:
        _exit_on_storage_error(exc, f"store at {str(path)!r}")
        raise


def _load_tape_or_exit(path: Path) -> Tape:
    """Load a single `.tape.sqlite` file, or print one line and exit 1 for a
    missing, unreadable, truncated or tampered file (see
    `_exit_on_storage_error`)."""
    from tracefork.tape import Tape

    try:
        return Tape.load(str(path))
    except (sqlite3.DatabaseError, OSError, ValueError) as exc:
        _exit_on_storage_error(exc, f"tape at {str(path)!r}")
        raise


def _load_run_or_exit(db: TapeStore, run_id: str, store_path: str) -> Tape:
    """Load a tape by `run_id` from an open `TapeStore`, or print an
    actionable stderr message and exit 1 instead of a raw `KeyError` or a
    truncated/bit-corrupted tape row surfacing as a raw traceback."""
    try:
        return db.load_tape(run_id)
    except KeyError as exc:
        known = [row["run_id"] for row in db.list_runs()]
        more = f" and {len(known) - 5} more" if len(known) > 5 else ""
        holds = f"it holds {', '.join(map(repr, known[:5]))}{more}" if known else "it holds no runs"
        _err(f"run {run_id!r} not found in {store_path!r}; {holds}")
        raise typer.Exit(1) from exc
    except (sqlite3.DatabaseError, ValueError) as exc:
        _exit_on_storage_error(exc, f"tape for run {run_id!r} in {store_path!r}")
        raise


def _trial_progress_printer(label: str) -> Callable[[int, int], None]:
    """A `progress=` callback for `BlameEngine.rank`/`shapley_rank` or
    `TournamentEngine.run` (tracefork-sis.51): prints one stderr line per
    COMPLETED trial, so a long, silent, sequential, potentially real-money
    `n x k` sweep never looks indistinguishable from a hang. Routed through
    `_err` like every other diagnostic line, so it never lands on stdout and
    contaminates a piped JSON payload."""

    def _cb(completed: int, total: int) -> None:
        _err(f"  [{label}] trial {completed}/{total} complete")

    return _cb


def _confinement_violation_from(exc: BaseException) -> ConfinementViolationError | None:
    """Walk `exc`'s cause/context chain for a `ConfinementViolationError`.

    The Anthropic SDK wraps any exception its httpx transport raises in
    `APIConnectionError` -- the same wrapping `nondet.find_divergence`
    already has to unwrap for `DivergenceError` (see that function's
    docstring). Without this, a confinement violation during a fork's
    tail-record call reaches the user as a raw, unhandled
    `APIConnectionError` instead of the `except ConfinementViolationError`
    diagnostic `fork`/`coalition_fork` are meant to print.
    """
    from tracefork.boundary_guard import ConfinementViolationError

    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, ConfinementViolationError):
            return cur
        cur = cur.__cause__ or cur.__context__
    return None


_SANDBOX_OPTION: bool = typer.Option(
    False,
    "--sandbox",
    help="Run the agent in an OS-sandboxed child process (macOS Seatbelt, Linux Landlock "
    "+ seccomp) with no network and no credentials; fails if that is unavailable. "
    "--allowed-host then limits the live model calls. The agent also runs under "
    "BoundaryGuard (no threads, time.sleep or direct random)",
)
_READABLE_ROOT_OPTION: list[str] = typer.Option(
    [],
    "--readable-root",
    help="With --sandbox: a further directory the agent may read (repeatable)",
)
_SANDBOX_ENV_OPTION: list[str] = typer.Option(
    [],
    "--sandbox-env",
    help="With --sandbox: name of an environment variable to pass to the agent (repeatable)",
)
_SANDBOX_TIMEOUT_OPTION: float | None = typer.Option(
    None,
    "--sandbox-timeout",
    help="With --sandbox: seconds the agent may run, not counting model calls (default 600)",
)
_SANDBOX_SERVER_SIDE_OPTION: bool = typer.Option(
    False,
    "--sandbox-allow-server-side",
    help="With --sandbox: let the agent's live calls use server-side tools, MCP servers, "
    "provider-fetched URLs, file ids and request keys the recorded run did not",
)
_SANDBOX_BETA_OPTION: list[str] = typer.Option(
    [],
    "--sandbox-beta",
    help="With --sandbox: an anthropic-beta value the agent may send (repeatable)",
)


def _sandbox_options_or_exit(
    sandbox: bool,
    readable_root: list[str],
    sandbox_env: list[str],
    sandbox_timeout: float | None,
    allow_server_side: bool,
    betas: list[str],
    store: Path,
) -> SandboxOptions | None:
    if not sandbox:
        extras = (readable_root, sandbox_env, allow_server_side, betas)
        if any(extras) or sandbox_timeout is not None:
            _err(
                "--readable-root, --sandbox-env, --sandbox-timeout, --sandbox-beta and "
                "--sandbox-allow-server-side need --sandbox"
            )
            raise typer.Exit(1)
        return None
    from tracefork.sandbox import SandboxError, SandboxOptions

    options = SandboxOptions(
        readable_roots=tuple(readable_root),
        pass_env=tuple(sandbox_env),
        allow_server_side=allow_server_side,
        allowed_betas=tuple(betas),
        protected_paths=(str(store),),
    )
    if sandbox_timeout is None:
        return options
    try:
        return replace(options, timeout_s=sandbox_timeout)
    except SandboxError as exc:
        raise typer.BadParameter(str(exc), param_hint="--sandbox-timeout") from exc


def _exit_on_sandbox_error(exc: BaseException) -> None:
    from tracefork.sandbox import SandboxError

    if isinstance(exc, SandboxError):
        _err(" ".join(str(exc).split()))
        raise typer.Exit(1) from None


def _load_branch_or_exit(
    db: TapeStore, branch_id: str, store_path: str, parent_run_id: str | None = None
) -> dict[str, Any]:
    """Load a branch by `branch_id` from an open `TapeStore`, or print an
    actionable stderr message and exit 1 instead of a raw `KeyError` (or
    `ForkPointDriftError`). With `parent_run_id`, also exit 1 if the branch
    was forked from another run."""
    from tracefork.diff import DiffInputError, require_branch_of
    from tracefork.store import ForkPointDriftError

    try:
        branch_row = db.load_branch(branch_id)
        if parent_run_id is not None:
            require_branch_of(branch_row, parent_run_id)
        return branch_row
    except DiffInputError as exc:
        _err(str(exc))
        raise typer.Exit(1) from exc
    except KeyError as exc:
        _err(f"branch {branch_id!r} not found in {store_path!r}")
        raise typer.Exit(1) from exc
    except ForkPointDriftError as exc:
        _err(str(exc))
        raise typer.Exit(1) from exc


def _version_callback(value: bool) -> None:
    if not value:
        return
    from tracefork import __version__

    typer.echo(__version__)
    raise typer.Exit(0)


def _load_allowed_plugins_or_exit() -> None:
    """Load the plugins `TRACEFORK_ALLOW_PLUGINS` names, in every group.

    Unset (the default) does nothing at all. A name that fails to load, or that
    no group advertises, ends the command with one line on stderr.
    """
    from tracefork.plugins import ALLOW_PLUGINS_ENV

    requested = {n.strip() for n in os.environ.get(ALLOW_PLUGINS_ENV, "").split(",")} - {""}
    if not requested:
        return

    from tracefork.adapters import load_adapter_entry_points
    from tracefork.blame import load_oracle_entry_points
    from tracefork.matcher import load_matcher_entry_points
    from tracefork.plugins import PluginLoadError
    from tracefork.providers import load_provider_entry_points
    from tracefork.tape import load_serializer_entry_points

    loaded: set[str] = set()
    try:
        for load in (
            load_provider_entry_points,
            load_oracle_entry_points,
            load_serializer_entry_points,
            load_matcher_entry_points,
            load_adapter_entry_points,
        ):
            loaded.update(load())
    except PluginLoadError as exc:
        _err(" ".join(str(exc).split()))
        raise typer.Exit(1) from exc
    # A name may belong to any one group, so this waits for all five.
    missing = sorted(requested - loaded - {"*"})
    if missing:
        _err(
            f"{ALLOW_PLUGINS_ENV} names plugin(s) no installed package advertises: "
            f"{', '.join(missing)}"
        )
        raise typer.Exit(1)


@app.callback()
def _root(
    version: bool = typer.Option(  # noqa: B008
        False,
        "--version",
        callback=_version_callback,
        is_eager=True,
        help="Print the installed tracefork version and exit.",
    ),
) -> None:
    """Time-travel debugger for AI agents."""
    _load_allowed_plugins_or_exit()


@app.command()
def replay(
    tape_path: Path = typer.Argument(None, help="Path to a .tape.sqlite file"),  # noqa: B008
    agent: str = typer.Option(
        None,
        "--agent",
        "-a",
        help="Import path of agent fn (pkg.mod:fn), called as fn(client), "
        "or fn(client, nondet=...) if it declares nondet",
    ),
    check: Path = typer.Option(  # noqa: B008
        None,
        "--check",
        help="Path to a committed fixture corpus dir (replay-as-regression gate): "
        "asserts every fixture tape replays bit-exact and its digest() matches "
        "the corpus's manifest.json",
    ),
    matcher_spec: str | None = _MATCHER_OPTION,
) -> None:
    """Replay a tape and print the verification receipt, or gate a fixture corpus with --check."""

    from tracefork.basis import basis_from_provenance, current_basis, format_basis_drift_warning
    from tracefork.certificate import certificate_from_verification
    from tracefork.replay import ReplayVerifier

    if check is not None:
        _run_replay_check(check)
        return

    if tape_path is None or agent is None:
        _err("Provide a tape path and --agent, or use --check <fixtures dir>")
        raise typer.Exit(1)

    agent_fn = _resolve_agent(agent)
    tape = _load_tape_or_exit(tape_path)

    recorded_basis = basis_from_provenance(tape.provenance)
    if recorded_basis is not None:
        warning = format_basis_drift_warning(recorded_basis, current_basis())
        if warning is not None:
            typer.echo(warning)

    matcher, assumed = _matcher_or_exit(tape, matcher_spec)
    result = ReplayVerifier(tape, agent_fn, matcher=matcher).verify()
    result.certificate = certificate_from_verification(result, tape)
    _finish_replay(tape_path, result, tape, assumed)


def _finish_replay(
    tape_path: Path,
    result: VerificationResult,
    tape: Tape,
    assumed: bool,
) -> None:
    """Print the `replay`/`verify` receipt and exit: 0 only for a real pass."""
    from tracefork.replay import ASSUMED_REDACTOR_NOTE

    _print_receipt(tape_path, result, tape)
    if assumed and not result.bit_exact:
        _err(ASSUMED_REDACTOR_NOTE)
    raise typer.Exit(0 if result.bit_exact and not result.forensic_only else 1)


def _run_replay_check(fixtures_dir: Path) -> None:
    """`replay --check` body: gate a committed tape corpus. Exits 1 on any
    fixture failure (missing manifest, non-bit-exact replay, or digest drift)."""
    from tracefork.replay import run_fixture_corpus_check

    if not (fixtures_dir / "manifest.json").exists():
        _err(f"No manifest.json found under {fixtures_dir}")
        raise typer.Exit(1)

    result = run_fixture_corpus_check(fixtures_dir)

    typer.echo(f"\n  tracefork replay --check {fixtures_dir}")
    typer.echo(f"  {'─' * 60}")
    for f in result.fixtures:
        status = "PASS" if f.passed else "FAIL"
        typer.echo(f"  [{status}] {f.name:<20} {f.reason}")
    n_pass = sum(1 for f in result.fixtures if f.passed)
    typer.echo(f"\n  {n_pass}/{len(result.fixtures)} fixtures passed\n")
    if not result.fixtures:
        _err("  manifest.json lists no fixtures; an empty corpus proves nothing")
    raise typer.Exit(0 if result.all_passed else 1)


@app.command()
def verify(
    tape_path: Path = typer.Argument(None, help="Single tape to verify"),  # noqa: B008
    agent: str = typer.Option(
        None,
        "--agent",
        "-a",
        help="Import path of agent fn, called as fn(client), "
        "or fn(client, nondet=...) if it declares nondet",
    ),
    corpus: bool = typer.Option(
        False,
        "--corpus",
        help="Gate a committed fixture corpus (replay-as-regression); see --corpus-dir",
    ),
    corpus_dir: Path = typer.Option(  # noqa: B008
        Path("experiments/replay_fixtures"),
        "--corpus-dir",
        help="Fixture corpus dir for --corpus (default: experiments/replay_fixtures, "
        "the same corpus 'replay --check' and CI already use)",
    ),
    store: Path = typer.Option(  # noqa: B008
        None,
        "--store",
        help="Path to a store.db: run a read-only structural fsck (every tape/"
        "branch decodes, every branch's parent resolves) instead of replay-"
        "verifying a single tape. Mutually exclusive with --corpus.",
    ),
    matcher_spec: str | None = _MATCHER_OPTION,
) -> None:
    """Verify bit-exact replay (single tape or --corpus), or run a read-only
    structural fsck over a store with --store <db path>. Exit 1 on drift, on
    any fsck row failure, on any --corpus fixture failure, or if both
    --corpus and --store are passed."""

    from tracefork.certificate import certificate_from_verification
    from tracefork.replay import ReplayVerifier

    if corpus and store is not None:
        _err("Pass at most one of --corpus or --store")
        raise typer.Exit(1)

    if store is not None:
        _run_store_fsck(store)
        return

    if corpus:
        _run_replay_check(corpus_dir)
        return

    if tape_path is None or agent is None:
        _err("Provide --agent and a tape path, or use --corpus/--store")
        raise typer.Exit(1)

    tape = _load_tape_or_exit(tape_path)
    agent_fn = _resolve_agent(agent)
    matcher, assumed = _matcher_or_exit(tape, matcher_spec)
    result = ReplayVerifier(tape, agent_fn, matcher=matcher).verify()
    result.certificate = certificate_from_verification(result, tape)
    _finish_replay(tape_path, result, tape, assumed)


def _run_store_fsck(store_path: Path) -> None:
    """`verify --store` body: a read-only structural fsck over a `TapeStore`
    database (see `fsck.store_fsck`). Exits 1 if any tape/branch fails to
    decode or a branch's parent can't resolve (orphaned parent); never
    mutates the store."""
    from tracefork.fsck import store_fsck

    db = _open_store_or_exit(store_path)
    try:
        result = store_fsck(db)
    finally:
        db.close()

    typer.echo(f"\n  tracefork verify --store {store_path}")
    typer.echo(f"  {'─' * 60}")
    if not result.rows:
        typer.echo("  (store is empty — nothing to check)")
    for row in result.rows:
        status = "PASS" if row.passed else "FAIL"
        typer.echo(f"  [{status}] {row.kind:<7} {row.id:<14} {row.reason}")
    n_pass = sum(1 for r in result.rows if r.passed)
    typer.echo(f"\n  {n_pass}/{len(result.rows)} row(s) passed\n")
    raise typer.Exit(0 if result.all_ok else 1)


@app.command(epilog=_FORK_BILLING_HELP)
def fork(
    run_id: str = typer.Argument(..., help="Parent run_id to fork from"),
    step: int = typer.Option(..., "--step", "-s", help="Exchange index to diverge at"),
    response_file: Path = typer.Option(  # noqa: B008
        ..., "--response", "-r", help="Path to .bytes file containing mutated response"
    ),
    agent: str = typer.Option(..., "--agent", "-a", help="Import path of post-fork agent fn"),
    store: Path = typer.Option(  # noqa: B008
        Path(_DEFAULT_CONFIG.db_path), "--store", help="Path to store.db"
    ),
    desc: str = typer.Option("", "--desc", "-d", help="Human description of mutation"),
    writable_root: list[str] = typer.Option(  # noqa: B008
        [],
        "--writable-root",
        help="Directory a ConfinementSpec permits writes under (repeatable); combined "
        "with --allowed-host to force BoundaryGuard confinement for the fork's "
        "re-executed agent (see boundary_guard.py). Omit both for today's unconfined "
        "default.",
    ),
    allowed_host: list[str] = typer.Option(  # noqa: B008
        [],
        "--allowed-host",
        help="Hostname or IP a ConfinementSpec permits connecting to (repeatable)",
    ),
    matcher_spec: str | None = _MATCHER_OPTION,
    budget: float = _FORK_BUDGET_OPTION,
    sandbox: bool = _SANDBOX_OPTION,
    readable_root: list[str] = _READABLE_ROOT_OPTION,
    sandbox_env: list[str] = _SANDBOX_ENV_OPTION,
    sandbox_timeout: float | None = _SANDBOX_TIMEOUT_OPTION,
    sandbox_allow_server_side: bool = _SANDBOX_SERVER_SIDE_OPTION,
    sandbox_beta: list[str] = _SANDBOX_BETA_OPTION,
) -> None:
    """Fork a run at a step with a mutated response, record the new branch."""

    from tracefork.basis import basis_from_provenance, current_basis, format_basis_drift_warning
    from tracefork.boundary_guard import ConfinementSpec
    from tracefork.confinement_diagnostics import diagnose_confinement
    from tracefork.fork import BranchSpec, ForkEngine
    from tracefork.sandbox_policy import root_identities

    db = _open_store_or_exit(store)
    try:
        parent_tape = _load_run_or_exit(db, run_id, str(store))

        recorded_basis = basis_from_provenance(parent_tape.provenance)
        if recorded_basis is not None:
            warning = format_basis_drift_warning(recorded_basis, current_basis())
            if warning is not None:
                typer.echo(warning)

        _refuse_content_redacted(parent_tape)
        matcher = _fork_matcher_or_exit(parent_tape, matcher_spec)
        _require_step_in_range(parent_tape, step, "--step")
        _gate_fork_spend(parent_tape, step, len(parent_tape.exchanges) - 1 - step, budget)

        mutated_response = response_file.read_bytes()

        box = _sandbox_options_or_exit(
            sandbox,
            readable_root,
            sandbox_env,
            sandbox_timeout,
            sandbox_allow_server_side,
            sandbox_beta,
            store,
        )
        # Sandboxed, only the child imports the agent's module.
        agent_fn = agent if box else _resolve_agent(agent)

        spec = BranchSpec(
            divergence_step=step,
            mutated_response=mutated_response,
            mutation_desc=desc,
        )

        confinement = (
            ConfinementSpec(writable_roots=tuple(writable_root), allowed_hosts=tuple(allowed_host))
            if writable_root or allowed_host
            else None
        )

        fresh_roots = root_identities(writable_root) if box else {}
        try:
            branch = ForkEngine.fork(
                parent_tape,
                spec,
                agent_fn,
                confinement=confinement,
                matcher=matcher,
                sandbox=box,
            )
        except Exception as exc:
            if box:
                _list_written_files(fresh_roots)
            violation = _confinement_violation_from(exc)
            if violation is None:
                _exit_on_divergence(exc)
                _exit_on_live_tail_error(exc)
                _exit_on_sandbox_error(exc)
                raise
            diag = diagnose_confinement(violation)
            typer.echo("\n  Confinement violation")
            typer.echo(f"  {'─' * 40}")
            typer.echo(f"  kind            {diag.violation_kind}")
            typer.echo(f"  attempted       {diag.attempted}")
            if diag.declared_writable_roots is not None:
                typer.echo(f"  writable_roots  {list(diag.declared_writable_roots)}")
            if diag.declared_allowed_hosts is not None:
                typer.echo(f"  allowed_hosts   {list(diag.declared_allowed_hosts)}")
            typer.echo(f"  message         {diag.message}")
            typer.echo("")
            raise typer.Exit(1) from exc

        branch_id = db.save_branch(
            parent_run_id=run_id,
            divergence_step=step,
            delta_tape=branch.delta_tape,
            mutation_desc=desc,
            branch_digest=branch.branch_digest,
            parent_tape_digest=branch.parent_tape_digest,
            divergence_exchange_digest=branch.divergence_exchange_digest,
            intervened_steps=branch.intervened_steps,
            confinement_tier=branch.confinement_tier,
        )

        typer.echo("\n  Fork created")
        typer.echo(f"  branch_id       {branch_id}")
        typer.echo(f"  parent_run_id   {run_id}")
        typer.echo(f"  divergence_step {step}")
        typer.echo(f"  delta_exchanges {len(branch.delta_tape.exchanges)}")
        if box:
            typer.echo(f"  confinement     {branch.confinement_tier}")
            _list_written_files(fresh_roots)
        typer.echo(f"  description     {desc or '(none)'}\n")
    finally:
        db.close()


@app.command(epilog=_FORK_BILLING_HELP)
def coalition_fork(
    run_id: str = typer.Argument(..., help="Parent run_id to coalition-fork from"),
    intervene: list[str] = typer.Option(  # noqa: B008
        ...,
        "--intervene",
        help="A 'step:response_file' intervention, repeatable (>=1 required) -- "
        "every step is forced to its response_file's bytes JOINTLY with every "
        "other --intervene (the coalition/Shapley do(S) primitive)",
    ),
    agent: str = typer.Option(..., "--agent", "-a", help="Import path of post-fork agent fn"),
    store: Path = typer.Option(  # noqa: B008
        Path(_DEFAULT_CONFIG.db_path), "--store", help="Path to store.db"
    ),
    desc: str = typer.Option("", "--desc", "-d", help="Human description of the coalition"),
    writable_root: list[str] = typer.Option(  # noqa: B008
        [],
        "--writable-root",
        help="Directory a ConfinementSpec permits writes under (repeatable); combined "
        "with --allowed-host to force BoundaryGuard confinement for the fork's "
        "re-executed agent (see boundary_guard.py). Omit both for today's unconfined "
        "default.",
    ),
    allowed_host: list[str] = typer.Option(  # noqa: B008
        [],
        "--allowed-host",
        help="Hostname or IP a ConfinementSpec permits connecting to (repeatable)",
    ),
    matcher_spec: str | None = _MATCHER_OPTION,
    budget: float = _FORK_BUDGET_OPTION,
    sandbox: bool = _SANDBOX_OPTION,
    readable_root: list[str] = _READABLE_ROOT_OPTION,
    sandbox_env: list[str] = _SANDBOX_ENV_OPTION,
    sandbox_timeout: float | None = _SANDBOX_TIMEOUT_OPTION,
    sandbox_allow_server_side: bool = _SANDBOX_SERVER_SIDE_OPTION,
    sandbox_beta: list[str] = _SANDBOX_BETA_OPTION,
) -> None:
    """Fork a run at a SET of steps forced jointly, record the new branch.

    Generalizes `fork` (one divergence step) to a public what-if DSL: each
    `--intervene step:response_file` pins one intervention locus; every
    locus is resampled under the same forced-response policy in a single
    joint pass. Only the coalition's first (lowest-index) intervention is
    request-matched against the parent tape -- the genuine point of first
    divergence; every later intervention is forced unconditionally, since
    the agent's requests have already diverged by then. This pinned-locus +
    same-policy-resampling discipline is what a coalition/Shapley blame
    computation needs from its intervention primitive -- distinct from a
    naive "fork anywhere and diff", where the intervention point and the
    resampling policy are both ad hoc.
    """
    import json

    from tracefork.basis import basis_from_provenance, current_basis, format_basis_drift_warning
    from tracefork.boundary_guard import ConfinementSpec
    from tracefork.confinement_diagnostics import diagnose_confinement
    from tracefork.fork import CoalitionSpec, ForkEngine, StepIntervention
    from tracefork.sandbox_policy import root_identities

    interventions = []
    for spec in intervene:
        step_str, sep, response_path = spec.partition(":")
        if not sep or not step_str or not response_path:
            raise typer.BadParameter(f"--intervene must be 'step:response_file', got {spec!r}")
        try:
            step = int(step_str)
        except ValueError as exc:
            raise typer.BadParameter(
                f"--intervene step must be an integer, got {step_str!r}"
            ) from exc
        response_file = Path(response_path)
        if not response_file.is_file():
            raise typer.BadParameter(f"--intervene response file not found: {response_path!r}")
        interventions.append(
            StepIntervention(step=step, mutated_response=response_file.read_bytes())
        )

    try:
        spec_obj = CoalitionSpec(interventions=tuple(interventions), mutation_desc=desc)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc

    db = _open_store_or_exit(store)
    try:
        parent_tape = _load_run_or_exit(db, run_id, str(store))

        recorded_basis = basis_from_provenance(parent_tape.provenance)
        if recorded_basis is not None:
            warning = format_basis_drift_warning(recorded_basis, current_basis())
            if warning is not None:
                typer.echo(warning)

        _refuse_content_redacted(parent_tape)
        matcher = _fork_matcher_or_exit(parent_tape, matcher_spec)
        for step in spec_obj.steps:
            _require_step_in_range(parent_tape, step, "--intervene")
        # Every step after the first intervention that is not itself forced.
        n = len(parent_tape.exchanges)
        live_calls = n - 1 - spec_obj.first_step - (len(spec_obj.steps) - 1)
        _gate_fork_spend(parent_tape, n - 1 - live_calls, live_calls, budget)

        box = _sandbox_options_or_exit(
            sandbox,
            readable_root,
            sandbox_env,
            sandbox_timeout,
            sandbox_allow_server_side,
            sandbox_beta,
            store,
        )
        # Sandboxed, only the child imports the agent's module.
        agent_fn = agent if box else _resolve_agent(agent)

        confinement = (
            ConfinementSpec(writable_roots=tuple(writable_root), allowed_hosts=tuple(allowed_host))
            if writable_root or allowed_host
            else None
        )

        fresh_roots = root_identities(writable_root) if box else {}
        try:
            branch = ForkEngine.fork_coalition(
                parent_tape,
                spec_obj,
                agent_fn,
                confinement=confinement,
                matcher=matcher,
                sandbox=box,
            )
        except ValueError as exc:
            raise typer.BadParameter(str(exc)) from exc
        except Exception as exc:
            if box:
                _list_written_files(fresh_roots)
            violation = _confinement_violation_from(exc)
            if violation is None:
                _exit_on_divergence(exc)
                _exit_on_live_tail_error(exc)
                _exit_on_sandbox_error(exc)
                raise
            diag = diagnose_confinement(violation)
            typer.echo("\n  Confinement violation")
            typer.echo(f"  {'─' * 40}")
            typer.echo(f"  kind            {diag.violation_kind}")
            typer.echo(f"  attempted       {diag.attempted}")
            if diag.declared_writable_roots is not None:
                typer.echo(f"  writable_roots  {list(diag.declared_writable_roots)}")
            if diag.declared_allowed_hosts is not None:
                typer.echo(f"  allowed_hosts   {list(diag.declared_allowed_hosts)}")
            typer.echo(f"  message         {diag.message}")
            typer.echo("")
            raise typer.Exit(1) from exc

        # Coalition step list + description round-trip through the existing
        # free-text `mutation_desc` column (no store.py schema change) -- see
        # `store.py`'s `save_branch`/`load_branch`.
        mutation_desc_json = json.dumps(
            {"coalition_steps": list(branch.intervened_steps), "desc": desc}
        )

        branch_id = db.save_branch(
            parent_run_id=run_id,
            divergence_step=branch.divergence_step,
            delta_tape=branch.delta_tape,
            mutation_desc=mutation_desc_json,
            branch_digest=branch.branch_digest,
            parent_tape_digest=branch.parent_tape_digest,
            divergence_exchange_digest=branch.divergence_exchange_digest,
            intervened_steps=branch.intervened_steps,
            confinement_tier=branch.confinement_tier,
        )

        typer.echo("\n  Coalition fork created")
        typer.echo(f"  branch_id        {branch_id}")
        typer.echo(f"  parent_run_id    {run_id}")
        typer.echo(f"  intervened_steps {list(branch.intervened_steps)}")
        typer.echo(f"  delta_exchanges  {len(branch.delta_tape.exchanges)}")
        if box:
            typer.echo(f"  confinement      {branch.confinement_tier}")
            _list_written_files(fresh_roots)
        typer.echo(f"  description      {desc or '(none)'}\n")
    finally:
        db.close()


@app.command()
def diff(
    id_a: str = typer.Argument(..., help="parent run_id (default mode), or run_id_a (with --step)"),
    id_b: str = typer.Argument(..., help="branch_id (default mode), or run_id_b (with --step)"),
    step: int = typer.Option(
        None,
        "--step",
        help="Compare id_a/id_b as two independent tapes at this single step "
        "index, instead of the default parent-run-vs-branch mode",
    ),
    store: Path = typer.Option(  # noqa: B008
        Path(_DEFAULT_CONFIG.db_path), "--store", help="Path to store.db"
    ),
) -> None:
    """Structural diff: a branch against its parent (default), or two tapes at
    one step (--step). Reuses `divergence.py`'s structural-diff primitive,
    walked over a range of steps -- see `diff.py`."""
    from tracefork.diff import DiffInputError, branch_diff, tape_diff

    db = _open_store_or_exit(store)
    try:
        if step is not None:
            tape_a = _load_run_or_exit(db, id_a, str(store))
            tape_b = _load_run_or_exit(db, id_b, str(store))
            step_diffs = (tape_diff(tape_a, tape_b, step),)
            heading = f"tracefork diff {id_a} {id_b} --step {step}"
        else:
            parent_tape = _load_run_or_exit(db, id_a, str(store))
            branch_row = _load_branch_or_exit(db, id_b, str(store), id_a)
            range_diff = branch_diff(
                parent_tape,
                branch_row["delta_tape"],
                divergence_step=branch_row["divergence_step"],
            )
            step_diffs = range_diff.steps
            heading = f"tracefork diff {id_a} {id_b}"
    except DiffInputError as exc:
        _err(str(exc))
        raise typer.Exit(1) from exc
    finally:
        db.close()

    _print_diff_receipt(heading, step_diffs)
    n_changed = sum(1 for s in step_diffs if s.changed)
    raise typer.Exit(0 if n_changed == 0 else 1)


def _print_diff_receipt(heading: str, step_diffs: Sequence[StepDiff]) -> None:
    """Operator-facing receipt for `diff` — one line per step, PASS when
    unchanged, FAIL (with the field-diff count) otherwise. Mirrors
    `_run_replay_check`'s PASS/FAIL-per-row style."""
    typer.echo(f"\n  {heading}")
    typer.echo(f"  {'─' * 60}")
    for s in step_diffs:
        if s.changed:
            n = len(s.request_diffs) + len(s.response_diffs)
            typer.echo(f"  [FAIL] step {s.step_index:<4} {n} field(s) differ")
            for d in s.request_diffs:
                typer.echo(f"           request  {d.path}: {d.recorded!r} -> {d.live!r}")
            for d in s.response_diffs:
                typer.echo(f"           response {d.path}: {d.recorded!r} -> {d.live!r}")
        else:
            typer.echo(f"  [PASS] step {s.step_index:<4} identical")
    n_changed = sum(1 for s in step_diffs if s.changed)
    if n_changed == 0:
        typer.echo(f"\n  {len(step_diffs)}/{len(step_diffs)} step(s) identical\n")
    else:
        typer.echo(f"\n  {n_changed}/{len(step_diffs)} step(s) changed\n")


@app.command()
def converge(
    branch_id_a: str = typer.Argument(
        ..., help="First branch_id (must share divergence_step with branch_id_b)"
    ),
    branch_id_b: str = typer.Argument(..., help="Second branch_id"),
    store: Path = typer.Option(  # noqa: B008
        Path(_DEFAULT_CONFIG.db_path), "--store", help="Path to store.db"
    ),
) -> None:
    """Reconvergence check: did two same-divergence-step sibling branches
    (e.g. two of `blame`'s k trials, or two `tournament` variants) end up
    producing byte-identical continuations again? Reuses `fork.py`'s
    per-exchange fingerprint -- see `convergence.py`."""
    from tracefork.convergence import find_reconvergence
    from tracefork.diff import DiffInputError

    db = _open_store_or_exit(store)
    try:
        branch_a = _load_branch_or_exit(db, branch_id_a, str(store))
        branch_b = _load_branch_or_exit(db, branch_id_b, str(store), branch_a["parent_run_id"])
        result = find_reconvergence(
            branch_a["delta_tape"],
            branch_a["divergence_step"],
            branch_b["delta_tape"],
            branch_b["divergence_step"],
        )
        heading = f"tracefork converge {branch_id_a} {branch_id_b}"
    except DiffInputError as exc:
        _err(str(exc))
        raise typer.Exit(1) from exc
    finally:
        db.close()

    _print_convergence_receipt(heading, result)
    raise typer.Exit(0 if result.stable else 1)


def _print_convergence_receipt(heading: str, result: ConvergenceResult) -> None:
    """Operator-facing receipt for `converge` -- one line per step, MATCH
    when both sides fingerprint identically, DIVERGED otherwise. Mirrors
    `_print_diff_receipt`'s PASS/FAIL-per-row style."""
    typer.echo(f"\n  {heading}")
    typer.echo(f"  {'─' * 60}")
    for s in result.steps:
        if s.matched:
            typer.echo(f"  [MATCH]    step {s.step_index:<4} {s.fingerprint_a[:16]}")
        else:
            typer.echo(
                f"  [DIVERGED] step {s.step_index:<4} "
                f"{s.fingerprint_a[:16]} != {s.fingerprint_b[:16]}"
            )
    if result.stable:
        typer.echo(f"\n  stable reconvergence from step {result.first_convergent_step} onward\n")
    elif result.reconverged:
        typer.echo(f"\n  coincidental match at step(s) {result.matched_steps} -- not stable\n")
    else:
        typer.echo("\n  never reconverged\n")


@app.command()
def conflicts(
    parent_run_id: str = typer.Argument(..., help="parent run_id both branches forked from"),
    branch_id_a: str = typer.Argument(..., help="first branch_id"),
    branch_id_b: str = typer.Argument(..., help="second branch_id"),
    store: Path = typer.Option(  # noqa: B008
        Path(_DEFAULT_CONFIG.db_path), "--store", help="Path to store.db"
    ),
    output: Path = typer.Option(  # noqa: B008
        None, "--output", "-o", help="Optional JSON output path"
    ),
) -> None:
    """Reviewer-sanity check: do two branches' post-divergence tool calls touch
    the same (tool_name, resource)? Loads both branches' `delta_tape`s via
    `TapeStore.load_branch` (mirrors `diff`'s branch-mode loading) and reports
    every overlap found by `effects.diff_effects` -- read-only, no merge/apply
    logic. Exits 1 if a conflict is found, 3 (inconclusive) if none is found but
    a recorded response could not be read, else 0.
    """
    from tracefork.effects import diff_effects

    db = _open_store_or_exit(store)
    try:
        branch_a = _load_branch_or_exit(db, branch_id_a, str(store), parent_run_id)
        branch_b = _load_branch_or_exit(db, branch_id_b, str(store), parent_run_id)
    finally:
        db.close()

    report = diff_effects(branch_a["delta_tape"], branch_b["delta_tape"])

    def _unreadable(
        items: tuple[UnreadableResponse, ...], branch_row: dict[str, Any]
    ) -> list[dict[str, Any]]:
        return [
            {
                "exchange_step": branch_row["divergence_step"] + u.exchange_index,
                "reason": u.reason,
            }
            for u in items
        ]

    unreadable_a = _unreadable(report.unreadable_a, branch_a)
    unreadable_b = _unreadable(report.unreadable_b, branch_b)
    n_unreadable = len(unreadable_a) + len(unreadable_b)

    heading = f"tracefork conflicts {parent_run_id} {branch_id_a} {branch_id_b}"
    typer.echo(f"\n  {heading}")
    typer.echo(f"  {'─' * 60}")
    typer.echo(f"  branch {branch_id_a}: {len(report.effects_a)} tool effect(s)")
    typer.echo(f"  branch {branch_id_b}: {len(report.effects_b)} tool effect(s)")
    if report.overlaps:
        typer.echo(f"\n  [FAIL] {len(report.overlaps)} overlapping tool effect(s):")
        for o in report.overlaps:
            typer.echo(f"    {o.tool_name}({o.resource!r})")
    elif report.inconclusive:
        typer.echo(
            f"\n  [UNKNOWN] no overlap found, but {n_unreadable} response(s) could not be read"
        )
    else:
        typer.echo("\n  [PASS] no overlapping tool effects")
    if n_unreadable:
        if report.overlaps:
            typer.echo(f"\n  {n_unreadable} response(s) could not be read:")
        for branch_id, items in ((branch_id_a, unreadable_a), (branch_id_b, unreadable_b)):
            for u in items:
                typer.echo(f"    branch {branch_id} step {u['exchange_step']}: {u['reason']}")
    typer.echo("")

    if output is not None:
        import json as _json

        def _effect_dict(e: Effect) -> dict[str, Any]:
            return {
                "source": e.source,
                "index": e.index,
                "tool_name": e.tool_name,
                "resource": e.resource,
                "resource_is_fallback": e.resource_is_fallback,
            }

        output.write_text(
            _json.dumps(
                {
                    "parent_run_id": parent_run_id,
                    "branch_id_a": branch_id_a,
                    "branch_id_b": branch_id_b,
                    "effects_a": [_effect_dict(e) for e in report.effects_a],
                    "effects_b": [_effect_dict(e) for e in report.effects_b],
                    "overlaps": [
                        {
                            "tool_name": o.tool_name,
                            "resource": o.resource,
                            "effect_a": _effect_dict(o.effect_a),
                            "effect_b": _effect_dict(o.effect_b),
                        }
                        for o in report.overlaps
                    ],
                    "has_conflict": report.has_conflict,
                    "unreadable_a": unreadable_a,
                    "unreadable_b": unreadable_b,
                    "inconclusive": report.inconclusive,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        typer.echo(f"  Report saved to {output}\n")

    raise typer.Exit(1 if report.has_conflict else 3 if report.inconclusive else 0)


@app.command(name="settlement-diff")
def settlement_diff(
    run_id: str = typer.Argument(..., help="parent run_id"),
    branch_id: str = typer.Argument(..., help="branch_id to export tool-call settlement ops for"),
    store: Path = typer.Option(  # noqa: B008
        Path(_DEFAULT_CONFIG.db_path), "--store", help="Path to store.db"
    ),
    output: Path = typer.Option(  # noqa: B008
        None, "--output", "-o", help="Optional JSON output path (prints to stdout if omitted)"
    ),
) -> None:
    """Export the tool calls in a winning fork's post-divergence tail as a
    portable, framework-agnostic settlement-diff artifact.

    Loads the parent tape + branch via `TapeStore.load_tape`/`load_branch`
    (mirrors `diff`'s and `conflicts`' branch-mode loading) and writes/prints
    `settlement.to_settlement_json`'s in-toto-Statement-shaped output: `ops`
    (recorded tool frames) and `requested_calls` (calls the model asked for,
    with no recorded result -- not evidence that anything was executed).
    Read-only export -- TraceFork never applies/settles anything itself.
    Exits 0 once exported (like `bundle-export`/`receipt`), not a pass/fail
    gate like `diff`/`conflicts`; the artifact lists any unreadable response.
    """
    import json as _json

    from tracefork.settlement import branch_settlement_diff, to_settlement_json

    db = _open_store_or_exit(store)
    try:
        parent_tape = _load_run_or_exit(db, run_id, str(store))
        branch_row = _load_branch_or_exit(db, branch_id, str(store), run_id)
    finally:
        db.close()

    diff = branch_settlement_diff(
        parent_tape,
        branch_row["delta_tape"],
        divergence_step=branch_row["divergence_step"],
        branch_digest=branch_row["branch_digest"],
    )
    payload = to_settlement_json(diff)
    text = _json.dumps(payload, indent=2)

    heading = f"tracefork settlement-diff {run_id} {branch_id}"
    typer.echo(f"\n  {heading}")
    typer.echo(f"  {'─' * 60}")
    typer.echo(f"  ops  {len(diff.ops)}")
    typer.echo(f"  requested {len(diff.requested_calls)} (no recorded result)")
    if diff.unreadable_responses:
        typer.echo(f"  unreadable {len(diff.unreadable_responses)}")

    if output is not None:
        output.write_text(text, encoding="utf-8")
        typer.echo(f"  Settlement diff written to {output}\n")
    else:
        typer.echo("")
        typer.echo(text)

    raise typer.Exit(0)


@app.command()
def report(
    run_id: str = typer.Argument(None, help="run_id to report on (from store)"),
    tape_path: Path = typer.Option(  # noqa: B008
        None, "--tape", "-t", help="Path to a .tape.sqlite file"
    ),
    output: Path = typer.Option(  # noqa: B008
        Path("report.html"), "--output", "-o", help="Output HTML file"
    ),
    store: Path = typer.Option(  # noqa: B008
        Path(_DEFAULT_CONFIG.db_path), "--store", help="Path to store.db"
    ),
    agent: str = typer.Option(
        None,
        "--agent",
        "-a",
        help="Import path of the agent fn (pkg.mod:fn) that produced this tape; replays it "
        "and embeds a bit-exactness receipt — with a "
        "structured divergence diagnostic on drift — in the report",
    ),
    blame_report: Path = typer.Option(  # noqa: B008
        None,
        "--blame-report",
        help="Optional blame_<run_id>.json (from `tracefork blame`) to use instead of "
        "the run's stored blame results; it also carries per-step trust flags "
        "(divergence rate, UNDEFINED trial counts) the store does not keep",
    ),
    shapley_report: Path = typer.Option(  # noqa: B008
        None,
        "--shapley-report",
        help="Optional shapley_<run_id>.json (step_index-keyed ShapleyResult "
        "fields: necessity/necessity_score/sufficiency/sufficiency_score/"
        "shapley_value) to use instead of the run's stored Shapley results for the "
        "Timeline panel's necessity/sufficiency badges",
    ),
    branch_details_cap_bytes: int | None = typer.Option(
        None,
        "--branch-details-cap-bytes",
        help="Cap on how much of each branch's full delta-tape detail gets "
        "embedded in the report before truncating with a notice (a run with "
        "many forks otherwise balloons the payload); default 262144 (256 "
        "KiB) -- see report.py's DEFAULT_BRANCH_DETAILS_CAP_BYTES",
    ),
    matcher_spec: str | None = _MATCHER_OPTION,
) -> None:
    """Generate a self-contained HTML report from a tape.

    When loaded via `run_id` (from `store`), the run's saved branches are
    looked up and embedded as the report's fork-tree panel data, together
    with the run's persisted causal edges (`tracefork blame`'s saved
    blame/Shapley results, a free read — no recompute, shown in the Blame
    panel and Timeline badges) and each branch's full delta-tape detail, so
    the fork tree's causal highlighting and click-to-inspect work with zero
    live server. A branch whose cited fork
    point has drifted since it was forked is surfaced as an explicit
    `{"error": "fork_point_drift", ...}` marker rather than aborting the
    whole report.

    `--blame-report`/`--shapley-report` take precedence over the stored
    results of their own method. Stored blame rows keep no trial counts or
    trust flags, so without a file the Blame panel omits them, as `serve`
    does. A file changes the Blame panel and badges only: the fork tree's
    causal highlighting keeps using the stored edges.

    The `--tape` path has no
    store to look any of this up in — an honest, documented scope limit:
    those reports render an empty fork tree rather than a silently-populated
    one.
    """
    import json as _json

    from tracefork.cost_profile import compute_cost_profile, cost_profile_to_dict
    from tracefork.report import (
        DEFAULT_BRANCH_DETAILS_CAP_BYTES,
        _run_report_fields,
        generate_report,
    )

    effective_branch_details_cap_bytes = (
        branch_details_cap_bytes
        if branch_details_cap_bytes is not None
        else DEFAULT_BRANCH_DETAILS_CAP_BYTES
    )

    if tape_path:
        tape = _load_tape_or_exit(tape_path)
        fields: dict[str, Any] = {"cost_profile": cost_profile_to_dict(compute_cost_profile(tape))}
    elif run_id:
        db = _open_store_or_exit(store)
        try:
            tape = _load_run_or_exit(db, run_id, str(store))
            fields = _run_report_fields(db, run_id, tape)
        finally:
            db.close()
    else:
        _err("Provide a run_id or --tape path")
        raise typer.Exit(1)

    replay_data = None
    if agent:
        from tracefork.replay import verification_result_to_dict

        agent_fn = _resolve_agent(agent)
        result = _verify_for_artifact_or_exit(tape, agent_fn, matcher_spec)
        replay_data = verification_result_to_dict(result)

    # An explicit file replaces the store's results for its method, even when empty.
    if blame_report is not None:
        blame_data = _json.loads(blame_report.read_text(encoding="utf-8"))
        fields["blame"] = {r["step_index"]: r for r in blame_data.get("results", [])}

    if shapley_report is not None:
        shapley_data = _json.loads(shapley_report.read_text(encoding="utf-8"))
        fields["shapley"] = {r["step_index"]: r for r in shapley_data.get("results", [])}

    generate_report(
        tape,
        output,
        replay=replay_data,
        branch_details_cap_bytes=effective_branch_details_cap_bytes,
        **fields,
    )
    typer.echo(f"Report written to {output}")
    _print_trust_lines(tape)


@app.command()
def receipt(
    run_id: str = typer.Argument(None, help="run_id to build a trust receipt for (from store)"),
    tape_path: Path = typer.Option(  # noqa: B008
        None, "--tape", "-t", help="Path to a .tape.sqlite file"
    ),
    store: Path = typer.Option(  # noqa: B008
        Path(_DEFAULT_CONFIG.db_path), "--store", help="Path to store.db"
    ),
    agent: str = typer.Option(
        None,
        "--agent",
        "-a",
        help="Import path of the agent fn (pkg.mod:fn) that produced this tape; "
        "re-replayed ($0) to embed replay evidence in the receipt",
    ),
    validation_report: Path = typer.Option(  # noqa: B008
        Path("validation_report.json"),
        "--validation-report",
        help="Path to a validation_report.json (from `tracefork validate`); "
        "embedded if it exists, an explicit absent marker otherwise",
    ),
    bench_report_path: Path = typer.Option(  # noqa: B008
        Path("bench_report.json"),
        "--bench-report",
        help="Path to a bench_report.json (from `tracefork bench`); embedded "
        "if it exists, an explicit absent marker otherwise",
    ),
    output: Path = typer.Option(  # noqa: B008
        Path("receipt.json"), "--output", "-o", help="Output receipt JSON file"
    ),
    shield_output: Path = typer.Option(  # noqa: B008
        None,
        "--shield-output",
        help="Optional output path for a Shields.io endpoint-badge JSON derived from the receipt",
    ),
    matcher_spec: str | None = _MATCHER_OPTION,
) -> None:
    """Build a shareable, JSON-safe trust receipt for a tape.

    Composes already-computed evidence — a fresh ($0) replay via --agent,
    plus `validation_report.json`/`bench_report.json` off disk if present —
    into one attestation-shaped JSON document (see `tracefork.receipt`).
    Missing evidence is always an explicit `{"available": false}` marker,
    never silently omitted or defaulted to a verified state. Pass
    `--shield-output` to also write a Shields.io-style endpoint-badge JSON
    (green only when replay is bit-exact AND validate clears both the precision
    bar and the negative control; a content-redacted tape never badges green).
    """
    import json as _json

    from tracefork.receipt import build_shield_json, build_trust_receipt

    if tape_path:
        tape = _load_tape_or_exit(tape_path)
    elif run_id:
        db = _open_store_or_exit(store)
        try:
            tape = _load_run_or_exit(db, run_id, str(store))
        finally:
            db.close()
    else:
        _err("Provide a run_id or --tape path")
        raise typer.Exit(1)

    replay_result = None
    if agent:
        agent_fn = _resolve_agent(agent)
        replay_result = _verify_for_artifact_or_exit(tape, agent_fn, matcher_spec)

    validate_data = None
    if validation_report.exists():
        validate_data = _json.loads(validation_report.read_text(encoding="utf-8"))

    bench_data = None
    if bench_report_path.exists():
        bench_data = _json.loads(bench_report_path.read_text(encoding="utf-8"))

    receipt_dict = build_trust_receipt(
        tape,
        replay=replay_result,
        validate_report=validate_data,
        bench_report=bench_data,
    )
    output.write_text(_json.dumps(receipt_dict, indent=2), encoding="utf-8")
    typer.echo(f"  Receipt written to {output}")
    typer.echo(f"  tape_fingerprint  {receipt_dict['tape_fingerprint']}")

    if shield_output is not None:
        shield_dict = build_shield_json(receipt_dict)
        shield_output.write_text(_json.dumps(shield_dict, indent=2), encoding="utf-8")
        typer.echo(f"  Shield badge written to {shield_output}")


@app.command(name="release-receipt")
def release_receipt(
    version: str = typer.Argument(..., help="Release version this receipt is for (e.g. v0.3.0)"),
    junit_xml: Path = typer.Option(  # noqa: B008
        Path("junit.xml"),
        "--junit-xml",
        help="Path to a JUnit XML report (from `pytest --junit-xml`); embedded if it "
        "exists, an explicit absent marker otherwise",
    ),
    coverage_json: Path = typer.Option(  # noqa: B008
        Path("coverage.json"),
        "--coverage-json",
        help="Path to a `coverage json` report; embedded if it exists, an explicit "
        "absent marker otherwise",
    ),
    validation_report: Path = typer.Option(  # noqa: B008
        Path("validation_report.json"),
        "--validation-report",
        help="Path to a validation_report.json (from `tracefork validate`); embedded "
        "if it exists, an explicit absent marker otherwise",
    ),
    bench_report_path: Path = typer.Option(  # noqa: B008
        Path("bench_report.json"),
        "--bench-report",
        help="Path to a bench_report.json (from `tracefork bench`); embedded if it "
        "exists, an explicit absent marker otherwise",
    ),
    replay_fixtures_dir: Path = typer.Option(  # noqa: B008
        Path("experiments/replay_fixtures"),
        "--replay-fixtures",
        help="Committed tape-fixture corpus directory to freshly replay-check ($0, deterministic)",
    ),
    output_dir: Path = typer.Option(  # noqa: B008
        Path("docs/release_receipts"),
        "--output-dir",
        help="Directory the signed receipt JSON is written to, as <version>.json",
    ),
) -> None:
    """Compose+sign a per-release trust receipt.

    Reads junit.xml/coverage.json/validation_report.json/bench_report.json off
    disk if present (an explicit absent marker otherwise), runs a fresh ($0,
    deterministic) replay-fixture-corpus check and CI-calibration sweep, and
    composes+signs everything into one content-addressed release receipt
    written to <output-dir>/<version>.json (committed, unlike the other
    gitignored runtime JSONs). Signs with HMAC-SHA256 when
    `TRACEFORK_RELEASE_SIGNING_KEY` is set in the environment (an honest
    symmetric attestation, not a DSSE/asymmetric signature); unsigned
    otherwise. Exits 1 if the replay corpus didn't fully pass or calibration
    has coverage regressions, 0 otherwise.
    """
    import json as _json
    import os

    from tracefork.ci_calibration import run_calibration
    from tracefork.release_receipt import (
        build_release_receipt,
        parse_coverage_summary,
        parse_junit_test_summary,
        sign_release_receipt,
    )
    from tracefork.replay import run_fixture_corpus_check

    test_summary = parse_junit_test_summary(junit_xml) if junit_xml.exists() else None
    coverage_summary = parse_coverage_summary(coverage_json) if coverage_json.exists() else None

    validate_data = None
    if validation_report.exists():
        validate_data = _json.loads(validation_report.read_text(encoding="utf-8"))

    bench_data = None
    if bench_report_path.exists():
        bench_data = _json.loads(bench_report_path.read_text(encoding="utf-8"))

    replay_corpus_result = run_fixture_corpus_check(replay_fixtures_dir)
    calibration_report = run_calibration()

    receipt = build_release_receipt(
        version=version,
        test_summary=test_summary,
        coverage_summary=coverage_summary,
        validate_report=validate_data,
        bench_report=bench_data,
        replay_corpus=replay_corpus_result,
        calibration=calibration_report,
    )

    signing_key_str = os.environ.get("TRACEFORK_RELEASE_SIGNING_KEY")
    signing_key = signing_key_str.encode("utf-8") if signing_key_str else None
    receipt = sign_release_receipt(receipt, signing_key=signing_key)

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{version}.json"
    output_path.write_text(_json.dumps(receipt, indent=2), encoding="utf-8")
    typer.echo(f"  Release receipt written to {output_path}")
    typer.echo(f"  receipt_digest  {receipt['receipt_digest']}")

    if not replay_corpus_result.all_passed:
        typer.echo("  replay corpus check FAILED")
    if not calibration_report.all_within_tolerance():
        typer.echo("  calibration has coverage regressions")

    ok = replay_corpus_result.all_passed and calibration_report.all_within_tolerance()
    raise typer.Exit(0 if ok else 1)


@app.command()
def serve(
    store: Path = typer.Option(  # noqa: B008
        Path(_DEFAULT_CONFIG.db_path), "--store", help="Path to store.db"
    ),
    port: int = typer.Option(7777, "--port", "-p", help="Port to listen on"),
    allow_fork_agent: list[str] = typer.Option(  # noqa: B008
        [],
        "--allow-fork-agent",
        help="'name=module:fn', repeatable — allowlists an agent for the "
        "click-to-fork server endpoints, in addition to TRACEFORK_FORK_AGENTS "
        "(this flag wins on a name clash). With neither set, no agent is "
        "allowlisted and every fork endpoint 403s.",
    ),
    allow_checkpoint_dir: list[str] = typer.Option(  # noqa: B008
        [],
        "--allow-checkpoint-dir",
        help="Directory path, repeatable — allowlists a directory "
        "GET /api/checkpoint/tail may read checkpoint files from, in addition "
        "to TRACEFORK_CHECKPOINT_DIRS. With neither set, the endpoint 403s every "
        "request (see checkpoint.py's resolve_confined_checkpoint_path).",
    ),
) -> None:
    """Start the tracefork web UI server on 127.0.0.1 (--port, default 7777)."""
    import uvicorn

    from tracefork.checkpoint import parse_checkpoint_dirs_env
    from tracefork.fork_allowlist import (
        FORK_AGENTS_ENV,
        parse_allowlist_entries,
        parse_allowlist_env,
    )
    from tracefork.server import app as fastapi_app
    from tracefork.server import init_checkpoint_dirs, init_fork_allowlist, init_store

    source = FORK_AGENTS_ENV
    try:
        allowlist = parse_allowlist_env()
        source = "--allow-fork-agent"
        allowlist.update(parse_allowlist_entries(allow_fork_agent))
    except ValueError as exc:
        _err(f"invalid {source}: {exc}")
        raise typer.Exit(1) from exc

    if os.path.exists(store):  # a checkpoint-only live tail needs no store
        _require_store_or_exit(store)
    try:
        init_store(str(store))
    except (sqlite3.DatabaseError, OSError) as exc:
        _exit_on_storage_error(exc, f"store at {str(store)!r}")
        raise
    init_fork_allowlist(allowlist)
    init_checkpoint_dirs([*parse_checkpoint_dirs_env(), *allow_checkpoint_dir])
    typer.echo(f"  tracefork serve → http://127.0.0.1:{port}")
    uvicorn.run(fastapi_app, host="127.0.0.1", port=port, workers=1, log_level="warning")


@app.command()
def blame(
    run_id: str = typer.Argument(..., help="run_id to analyze"),
    agent: str = typer.Option(
        ...,
        "--agent",
        "-a",
        help="Import path of the agent fn (pkg.mod:fn) that produced this run; "
        "it is re-run for each fork and must be deterministic up to the fork point",
    ),
    k: int = typer.Option(10, "--k", help="Forks per candidate step"),
    budget: float = typer.Option(_DEFAULT_CONFIG.budget_usd, "--budget", help="USD spend cap"),
    perturbation: str = typer.Option(
        "[tracefork] this step did not complete as recorded",
        "--perturbation",
        help="Text injected as the counterfactual response",
    ),
    success_re: str = typer.Option("SUCCESS", "--success-re", help="Regex for success outcome"),
    failure_re: str = typer.Option("FAIL", "--failure-re", help="Regex for failure outcome"),
    field: str = typer.Option(
        None,
        "--field",
        help="JSON field path ($.a.b[0].c) to grade instead of the whole output "
        "text (scopes success/failure regex matching to one field's value; "
        "see tracefork.field_oracle.FieldDiffOracle)",
    ),
    ci_method: str = typer.Option(
        "wilson", "--ci-method", help="Proportion CI: wilson|jeffreys|clopper_pearson|agresti_coull"
    ),
    confidence: float = typer.Option(0.95, "--confidence", help="CI confidence level (0,1)"),
    fdr_q: float = typer.Option(
        0.10, "--fdr-q", help="Benjamini-Hochberg false-discovery-rate for the responsible set"
    ),
    null_flip_rate: float = typer.Option(
        0.05, "--null-flip-rate", help="Chance-flip null the binomial test scores each step against"
    ),
    store: Path = typer.Option(  # noqa: B008
        Path(_DEFAULT_CONFIG.db_path), "--store", help="Path to store.db"
    ),
    matcher_spec: str | None = _MATCHER_OPTION,
) -> None:
    """Run causal blame analysis on a recorded run.

    For each exchange, the agent is re-run with that step's response perturbed
    and the counterfactual tail recorded against the real API (budget-capped).
    The offline, $0 proof that blame correctly fingers known faults is
    `tracefork validate`.
    """
    if not run_id or not all(c.isalnum() or c in "-_" for c in run_id):
        raise typer.BadParameter("run_id must be alphanumeric (with '-' or '_')")

    import json

    from tracefork import narrative
    from tracefork.blame import BlameEngine, BudgetGovernor, CIMethod, Oracle, StringMatchOracle
    from tracefork.fork import MissingCredentialError
    from tracefork.wire import make_text_response

    try:
        method = CIMethod(ci_method)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc

    db = _open_store_or_exit(store)
    try:
        tape = _load_run_or_exit(db, run_id, str(store))

        _refuse_content_redacted(tape)
        matcher, assumed = _matcher_or_exit(tape, matcher_spec)

        agent_fn = _resolve_agent(agent)
        if assumed:
            _check_assumed_redactor(tape, agent_fn, matcher, needed_step=len(tape.exchanges) - 1)

        if field:
            from tracefork.field_oracle import FieldDiffOracle

            oracle: Oracle = FieldDiffOracle(
                field_path=field, success_re=success_re, failure_re=failure_re
            )
        else:
            oracle = StringMatchOracle(success_re=success_re, failure_re=failure_re)
        est = BudgetGovernor.estimate(tape, k=k)

        typer.echo(f"\n  Blame estimate: {est.n_forks} forks, ~${est.est_usd:.2f}")
        typer.echo("  (from recorded usage; a counterfactual run that goes longer costs more)")
        if est.est_usd > budget:
            typer.echo(f"  Estimated cost ${est.est_usd:.2f} exceeds budget ${budget:.2f}.")
            _err("  Use --budget to increase or --k to reduce trials.")
            raise typer.Exit(1)

        risk = BudgetGovernor.confinement_risk(tape, k=k)
        typer.echo(f"  {risk.note}")

        mutated = make_text_response(perturbation)

        def perturb_factory(step_idx: int) -> tuple[bytes, None]:
            # tail_transport=None → the counterfactual tail hits the real API.
            return mutated, None

        try:
            report = BlameEngine.rank(
                tape,
                agent_fn,
                oracle,
                perturb_factory=perturb_factory,
                k=k,
                budget_usd=budget,
                ci_method=method,
                confidence=confidence,
                null_flip_rate=null_flip_rate,
                fdr_q=fdr_q,
                matcher=matcher,
                progress=_trial_progress_printer("blame"),
            )
        except MissingCredentialError as exc:
            _err(str(exc))
            raise typer.Exit(1) from exc

        ci_pct = round(confidence * 100)
        typer.echo(
            f"\n  run-{run_id} · blame analysis · k={k} · {report.total_forks} forks "
            f"· {method.value} {ci_pct}% CI\n"
        )
        ci_hdr = f"{ci_pct}% CI"
        typer.echo(
            f"  {'rank':<5} {'step':<8} {'flip-rate':<12} {ci_hdr:<22} "
            f"{'undef':<7} {'q-value':<10} interpretation"
        )
        typer.echo(f"  {'─' * 88}")
        for rank, r in enumerate(report.results, 1):
            ci_str = f"[{r.ci_lo:.2f}, {r.ci_hi:.2f}]"
            undef_str = f"{r.undefined}/{r.trials}"
            flag = " ⚠" if not r.trustworthy else ""
            typer.echo(
                f"  {rank:<5} step-{r.step_index:<3} {r.flip_rate:<12.2f} "
                f"{ci_str:<22} {undef_str:<7} {r.q_value:<10.3g} {r.interpretation}{flag}"
            )
        if report.responsible_set:
            steps = ", ".join(f"step-{s}" for s in report.responsible_set)
            typer.echo(f"\n  responsible set (FDR q≤{fdr_q}): {steps}")
        else:
            typer.echo(f"\n  responsible set (FDR q≤{fdr_q}): (none pass the significance bar)")
        typer.echo("")

        report_path = Path(f"blame_{run_id}.json")
        report_path.write_text(
            json.dumps(
                {
                    "run_id": run_id,
                    "k": k,
                    "ci_method": method.value,
                    "confidence": confidence,
                    "null_flip_rate": null_flip_rate,
                    "fdr_q": fdr_q,
                    "responsible_set": report.responsible_set,
                    "confinement_risk": (
                        {
                            "projected_trials": report.confinement_risk.projected_trials,
                            "confined": report.confinement_risk.confined,
                            "note": report.confinement_risk.note,
                        }
                        if report.confinement_risk is not None
                        else None
                    ),
                    "results": [
                        {
                            "step_index": r.step_index,
                            "flip_rate": r.flip_rate,
                            "ci_lo": r.ci_lo,
                            "ci_hi": r.ci_hi,
                            "valid_trials": r.valid_trials,
                            "undefined": r.undefined,
                            "divergences": r.divergences,
                            "divergence_rate": r.divergence_rate,
                            "trustworthy": r.trustworthy,
                            "p_value": r.p_value,
                            "q_value": r.q_value,
                            "responsible": r.responsible,
                            "interpretation": r.interpretation,
                        }
                        for r in report.results
                    ],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        typer.echo(f"  Report saved to {report_path}")

        narrative_path = Path(f"blame_{run_id}.md")
        narrative_path.write_text(narrative.explain_blame_report(report), encoding="utf-8")
        typer.echo(f"  Narrative saved to {narrative_path}")

        edge_ids = db.save_blame_report(run_id, report)
        typer.echo(f"  Causal edges persisted   {len(edge_ids)}")
    finally:
        db.close()


def _validate_regressions(
    report_data: dict[str, Any], old: dict[str, Any], tolerance: float
) -> list[str]:
    """Pure diff between a fresh `validate` run and a committed report.

    `ValidationRunner`/`run_all_fault_classes` are fully deterministic given a
    fixed `k`/`n_runs` (see the comment above `constants.VALIDATE_CHECK_TOLERANCE`),
    so `tolerance` is a small jitter allowance, not slack for a real
    precision drop. Returns one human-readable line per regression found;
    an empty list means clean. Extracted from `validate --check` so this
    diff logic is directly unit-testable without re-running the (expensive)
    fault-injection suite itself.
    """
    regressions = []
    old_by_class = old.get("top1_precision_by_class", {})
    new_by_class = report_data["top1_precision_by_class"]
    # Union, committed order first: a class that disappears, or one with no
    # baseline to compare against, must not pass unnoticed.
    for fc in {**old_by_class, **new_by_class}:
        if fc not in new_by_class:
            regressions.append(f"{fc}: missing from this run (committed {old_by_class[fc]:.2f})")
        elif fc not in old_by_class:
            regressions.append(f"{fc}: no committed baseline")
        elif new_by_class[fc] < old_by_class[fc] - tolerance:
            regressions.append(f"{fc}: {old_by_class[fc]:.2f} → {new_by_class[fc]:.2f}")
    old_ctrl = old.get("negative_control_max_flip", 0.0)
    new_ctrl = report_data["negative_control_max_flip"]
    if new_ctrl > old_ctrl + tolerance:
        regressions.append(f"negative_control_max_flip: {old_ctrl:.2f} → {new_ctrl:.2f}")
    return regressions


@app.command()
def validate(
    k: int = typer.Option(3, "--k", help="Forks per candidate step per run"),
    n_runs: int = typer.Option(5, "--n-runs", help="Runs per fault class"),
    output: Path = typer.Option(  # noqa: B008
        Path("validation_report.json"), "--output", "-o"
    ),
    check: bool = typer.Option(False, "--check", help="Diff vs committed report (regression gate)"),
) -> None:
    """Run fault-injection validation suite; produce validation_report.json."""
    import json as _json

    from tracefork.constants import VALIDATE_CONTROL_THRESHOLD
    from tracefork.validate import run_all_fault_classes

    typer.echo(f"\n  tracefork validate — k={k}, n_runs={n_runs} per class")
    typer.echo(f"  {'─' * 50}")

    results = run_all_fault_classes(k=k, n_runs=n_runs)

    overall_precision = sum(r["top1_precision"] for r in results.values()) / len(results)
    max_ctrl = max(r["negative_control_max_flip"] for r in results.values())

    report_data = {
        "top1_precision_by_class": {fc: v["top1_precision"] for fc, v in results.items()},
        "overall_top1_precision": overall_precision,
        "negative_control_max_flip": max_ctrl,
        "n_runs_per_class": n_runs,
        "k": k,
        "reproduce_cmd": f"tracefork validate --k {k} --n-runs {n_runs}",
    }

    for fault_class, data in results.items():
        status = "PASS" if data["top1_precision"] >= 0.7 else "WARN"
        typer.echo(f"  [{status}] {fault_class:<35} top-1: {data['top1_precision']:.2f}")

    typer.echo(f"\n  overall top-1 precision: {overall_precision:.2f}")
    typer.echo(
        f"  negative control max flip: {max_ctrl:.2f} (threshold {VALIDATE_CONTROL_THRESHOLD:.2f})"
    )

    output.write_text(_json.dumps(report_data, indent=2), encoding="utf-8")
    typer.echo(f"\n  Report saved to {output}\n")

    if max_ctrl >= VALIDATE_CONTROL_THRESHOLD:
        typer.echo(
            f"  [FAIL] negative control max flip {max_ctrl:.2f} ≥ {VALIDATE_CONTROL_THRESHOLD:.2f} "
            "— blame is firing on no-op perturbations; the precision number is not trustworthy."
        )
        raise typer.Exit(1)

    if check:
        from tracefork.constants import VALIDATE_CHECK_TOLERANCE

        committed = Path("experiments/validation_report_committed.json")
        if not committed.exists():
            _err("  No committed report found — run without --check to create one.")
            raise typer.Exit(1)
        old = _json.loads(committed.read_text(encoding="utf-8"))
        regressions = _validate_regressions(report_data, old, VALIDATE_CHECK_TOLERANCE)
        if regressions:
            typer.echo("  REGRESSION detected:")
            for r_str in regressions:
                typer.echo(f"    {r_str}")
            raise typer.Exit(1)
        typer.echo("  No regressions vs committed report.")


@app.command()
def bench(
    k: int = typer.Option(3, "--k", help="Forks per candidate step per scenario"),
    m_samples: int = typer.Option(2, "--m-samples", help="Temporal-Shapley permutation samples"),
    output: Path = typer.Option(  # noqa: B008
        Path("bench_report.json"), "--output", "-o"
    ),
) -> None:
    """Long-tape competing-fault benchmark for the coalition/temporal-Shapley
    blame engine (`shapley_rank`).

    Unlike `validate` (a single planted fault vs. an inert control on a short
    tape), `bench` plants SEVERAL causally-distinct faults on one longer tape
    at once -- a true root cause, a downstream echo that must not be blamed as
    root, and a two-part necessary-not-sufficient conjunction -- and measures
    whether the engine's necessity/sufficiency classification matches ground
    truth for each. The sequential scenarios run with the opt-in but-for
    conjunction check (`detect_conjunctions=True`); the default temporal walk
    alone misses one case. Offline, $0. See
    `tracefork.competing_faults` and `tracefork.bench` module docstrings, and
    README -> Validation scope, for exactly what each case means and why.
    """
    import json as _json

    from tracefork.bench import KNOWN_LIMITATION_CASES, run_bench

    typer.echo(f"\n  tracefork bench — k={k}, m_samples={m_samples}")
    typer.echo(f"  {'─' * 60}")

    report = run_bench(k=k, m_samples=m_samples)

    for c in report.cases:
        if c.resolved:
            status = "OK"
        else:
            status = "LIMITATION" if c.name in KNOWN_LIMITATION_CASES else "MISS"
        nec = f"necessity(exp={c.expected_necessity!s:<5} act={c.actual_necessity!s:<5})"
        suff = f"sufficiency(exp={c.expected_sufficiency!s:<5} act={c.actual_sufficiency!s:<5})"
        typer.echo(f"  [{status:<10}] {c.name:<32} {nec} {suff}")
        if c.note:
            typer.echo(f"               {c.note}")

    typer.echo(
        f"\n  competing-fault discrimination: {report.n_resolved}/{report.n_cases} "
        f"planted cases resolve correctly ({report.accuracy:.2f})"
    )
    typer.echo(
        f"  context only, not reproduced here: published Who&When log-based "
        f"step-attribution top-1 anchor ~{report.who_and_when_anchor:.3f} "
        f"(see README — Validation scope)"
    )

    output.write_text(
        _json.dumps(
            {
                "k": k,
                "m_samples": m_samples,
                "accuracy": report.accuracy,
                "n_resolved": report.n_resolved,
                "n_cases": report.n_cases,
                "who_and_when_anchor": report.who_and_when_anchor,
                "cases": [
                    {
                        "name": c.name,
                        "step_index": c.step_index,
                        "role": c.role.value,
                        "expected_necessity": c.expected_necessity,
                        "expected_sufficiency": c.expected_sufficiency,
                        "actual_necessity": c.actual_necessity,
                        "actual_sufficiency": c.actual_sufficiency,
                        "resolved": c.resolved,
                        "note": c.note,
                    }
                    for c in report.cases
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    typer.echo(f"\n  Report saved to {output}\n")

    unexpected = report.unexpected_failures()
    if unexpected:
        typer.echo("  REGRESSION: unresolved cases that are not a known limitation:")
        for c in unexpected:
            typer.echo(f"    {c.name}")
        raise typer.Exit(1)


@app.command()
def export(
    run_id: str = typer.Argument(None, help="run_id to export (from store)"),
    tape_path: Path = typer.Option(  # noqa: B008
        None, "--tape", "-t", help="Path to a .tape.sqlite file"
    ),
    otel: bool = typer.Option(
        False, "--otel", help="Emit an OTel GenAI trace (OTLP/JSON spans, gen_ai.* attributes)"
    ),
    openinference: bool = typer.Option(
        False, "--openinference", help="Emit an OpenInference-style dataset JSON (llm.* attributes)"
    ),
    blame_report: Path = typer.Option(  # noqa: B008
        None,
        "--blame-report",
        help="Optional blame_<run_id>.json (from `tracefork blame`) to attach "
        "flip-rate/CI as tracefork.blame.* attributes",
    ),
    output: Path = typer.Option(  # noqa: B008
        Path("export.json"), "--output", "-o", help="Output JSON file"
    ),
    otlp_endpoint: str = typer.Option(
        None,
        "--otlp-endpoint",
        help="Also push the exported trace to a live OTLP collector's base URL "
        "(POSTed to <endpoint>/v1/traces as OTLP/HTTP+JSON) -- --otel only",
    ),
    store: Path = typer.Option(  # noqa: B008
        Path(_DEFAULT_CONFIG.db_path), "--store", help="Path to store.db"
    ),
    provider: str = typer.Option(
        None,
        "--provider",
        help="Label and parse every exchange as this provider (default: detect each one)",
    ),
) -> None:
    """Export a tape (+ optional blame report) for external observability tooling.

    Exactly one of --otel / --openinference is required. This is a pure data
    export (gen_ai.*/llm.* attributes as plain JSON) — no opentelemetry-sdk
    install needed to produce or consume it. See `tracefork ingest` for the
    reverse direction and its blame-only, not-bit-exact-replay caveat.

    --otlp-endpoint additionally pushes the same export to a live OTLP
    collector over plain HTTP+JSON (see `interop.push_otlp_trace`'s
    docstring for why no exporter package is needed) -- the local --output
    file is still written either way.
    """
    import json as _json

    from tracefork.interop import (
        OtlpExportError,
        blame_report_from_json,
        build_openinference_dataset,
        build_otel_trace,
        push_otlp_trace,
    )

    if otel == openinference:
        _err("Pass exactly one of --otel or --openinference")
        raise typer.Exit(1)

    if otlp_endpoint and not otel:
        _err("--otlp-endpoint requires --otel (OTLP has no OpenInference equivalent)")
        raise typer.Exit(1)

    _check_provider_or_exit(provider)

    if tape_path:
        tape = _load_tape_or_exit(tape_path)
    elif run_id:
        db = _open_store_or_exit(store)
        try:
            tape = _load_run_or_exit(db, run_id, str(store))
        finally:
            db.close()
    else:
        _err("Provide a run_id or --tape path")
        raise typer.Exit(1)

    blame = None
    if blame_report is not None:
        blame = blame_report_from_json(_json.loads(blame_report.read_text(encoding="utf-8")))

    data = (
        build_otel_trace(tape, provider=provider, blame=blame)
        if otel
        else build_openinference_dataset(tape, provider=provider, blame=blame)
    )
    output.write_text(_json.dumps(data, indent=2), encoding="utf-8")
    kind = "OTel GenAI trace" if otel else "OpenInference dataset"
    typer.echo(f"  {kind} written to {output} ({len(tape.exchanges)} exchange(s))")

    if otlp_endpoint:
        try:
            push_otlp_trace(data, otlp_endpoint)
        except OtlpExportError as exc:
            _err(f"  {exc}")
            raise typer.Exit(1) from exc
        typer.echo(f"  Pushed to {otlp_endpoint.rstrip('/')}/v1/traces")


@app.command()
def ingest(
    input_path: Path = typer.Argument(  # noqa: B008
        ..., help="Path to an OTel OTLP/JSON trace or OpenInference dataset JSON"
    ),
    otel: bool = typer.Option(False, "--otel", help="Input is an OTel OTLP/JSON trace export"),
    openinference: bool = typer.Option(
        False, "--openinference", help="Input is an OpenInference-style dataset JSON"
    ),
    output: Path = typer.Option(  # noqa: B008
        Path("ingested.tape.sqlite"), "--output", "-o", help="Output tape file"
    ),
    provider: str = typer.Option(
        None,
        "--provider",
        help="Wire shape for every step (default: each span's own provider name)",
    ),
) -> None:
    """Build a tape's STEP STRUCTURE from an externally-produced OTel/OpenInference
    trace — for blame-by-re-execution only.

    IMPORTANT: the resulting tape is NOT bit-exact replayable. Its request
    bytes are synthesized placeholders (model id only — span attributes don't
    carry the original prompt), so `tracefork replay`/`fork` against a real
    agent will correctly diverge on the very first step. See `interop.py`'s
    module docstring for the precise scope of what an ingested tape supports.
    """
    import json as _json

    from tracefork.interop import ingest_openinference_dataset, ingest_otel_trace

    if otel == openinference:
        _err("Pass exactly one of --otel or --openinference")
        raise typer.Exit(1)

    _check_provider_or_exit(provider)

    ingest_fn = ingest_otel_trace if otel else ingest_openinference_dataset
    try:
        data = _json.loads(input_path.read_text(encoding="utf-8"))
        tape = ingest_fn(data, provider=provider)
    except (OSError, ValueError, RecursionError) as exc:
        _err(" ".join(f"cannot ingest {input_path}: {exc}".split()))
        raise typer.Exit(1) from exc
    try:
        tape.save(str(output))
    except (OSError, sqlite3.Error) as exc:
        _err(" ".join(f"cannot write {output}: {exc}".split()))
        raise typer.Exit(1) from exc

    typer.echo(f"\n  Ingested {len(tape.exchanges)} exchange(s) -> {output}")
    typer.echo("  NOTE: step structure only, reconstructed from span attributes — NOT")
    typer.echo("  tracefork's own recorded bytes. Supports blame-by-re-execution, NOT $0")
    typer.echo("  bit-exact replay (`replay`/`fork` will diverge on this tape).\n")


@app.command()
def bundle_export(
    run_id: str = typer.Argument(..., help="run_id to export (and its direct branches)"),
    output: Path = typer.Option(  # noqa: B008
        Path("bundle.db"), "--output", "-o", help="Output bundle store.db path"
    ),
    store: Path = typer.Option(  # noqa: B008
        Path(_DEFAULT_CONFIG.db_path), "--store", help="Path to source store.db"
    ),
) -> None:
    """Export a run and its direct branches into a portable, self-contained
    store.db bundle — a scp-able artifact analogous to `git bundle`.

    Raw blob copy, byte-for-byte: no Tape decode/re-encode round trip (unlike
    `export --otel`/`--openinference`, which are lossy observability data,
    not a replayable tape). See `tracefork bundle-import` for the reverse
    direction.

    Never overwrites: --output must be missing, empty, or already hold exactly
    this bundle; otherwise exit 1.
    """
    from tracefork.bundle import export_bundle
    from tracefork.store import TapeConflictError

    db = _open_store_or_exit(store)
    try:
        result = export_bundle(db, run_id, str(output))
    except (KeyError, TapeConflictError) as exc:
        typer.echo(str(exc))
        raise typer.Exit(1) from exc
    except (OSError, sqlite3.Error) as exc:
        typer.echo(f"cannot write bundle to {output}: {exc}")
        raise typer.Exit(1) from exc
    finally:
        db.close()

    typer.echo(f"\n  Bundle written to {output}")
    typer.echo(f"  run_id     {result.run_id}")
    typer.echo(f"  branch(es) {len(result.branch_ids)}\n")


@app.command()
def bundle_import(
    bundle_path: Path = typer.Argument(  # noqa: B008
        ..., help="Path to a bundle store.db (from `tracefork bundle-export`)"
    ),
    store: Path = typer.Option(  # noqa: B008
        Path(_DEFAULT_CONFIG.db_path), "--store", help="Path to destination store.db"
    ),
) -> None:
    """Import every run + its direct branches from a bundle store.db into
    --store, through the CAS-guarded save_tape/save_branch write path (never
    raw INSERT) — a genuine content collision on an existing run_id/branch_id
    raises an error instead of silently overwriting. Reusing the same ids
    with byte-identical content is an idempotent no-op. See `tracefork
    bundle-export` for the reverse direction.
    """
    from tracefork.bundle import import_bundle
    from tracefork.store import ForkPointDriftError, TapeConflictError

    if not os.path.exists(bundle_path):
        _err(f"No bundle found at {bundle_path}")
        raise typer.Exit(1)

    _require_store_or_exit(bundle_path)
    db = _open_store_or_exit(store, create=True)
    try:
        result = import_bundle(db, str(bundle_path))
    except (TapeConflictError, ForkPointDriftError) as exc:
        typer.echo(str(exc))
        raise typer.Exit(1) from exc
    finally:
        db.close()

    typer.echo(f"\n  Imported {len(result.run_ids)} run(s), {len(result.branch_ids)} branch(es)")
    typer.echo(f"  from {bundle_path} -> {store}\n")


@app.command()
def prune(
    older_than_days: float = typer.Option(
        None,
        "--older-than-days",
        help="Archive tapes with created_at older than N days ago",
    ),
    run_id: list[str] = typer.Option(  # noqa: B008
        [], "--run-id", help="Explicit run_id to archive (repeatable)"
    ),
    dry_run: bool = typer.Option(
        False, "--dry-run", help="Compute the candidate set; mutate nothing"
    ),
    vacuum: bool = typer.Option(
        False,
        "--vacuum",
        help="Reclaim disk space prune's archive-then-delete left behind "
        "(a real VACUUM; mutually exclusive with --dry-run)",
    ),
    store: Path = typer.Option(  # noqa: B008
        Path(_DEFAULT_CONFIG.db_path), "--store", help="Path to store.db"
    ),
) -> None:
    """Archive tapes (and their branches) — never hard-delete.

    Mirrors git gc / borg prune's mark-and-sweep-with-soft-archive
    discipline: matching rows move to tapes_archived/branches_archived and
    stay queryable there forever. A tape matches if it's older than
    --older-than-days OR named by a repeatable --run-id; passing neither
    matches nothing. --dry-run previews the candidate set with zero writes.

    A tape that belongs to a session is never archived (the session would lose
    it, and no command deletes a session); it is listed as skipped with its
    session ids, as is a --run-id that is unknown or already archived.

    --vacuum reclaims the disk space this soft-archiving otherwise leaves
    behind: SQLite frees a deleted row's pages *inside* the file for reuse
    but never shrinks the file itself without a real VACUUM. It runs
    regardless of whether THIS call found new candidates, so a store with
    content archived by an earlier prune still gets reclaimed. Never deletes
    the archived rows themselves -- only compacts the free pages their
    original live-table deletion already created.

    NOTE: report links for a pruned run_id go stale — server.py's
    get_run/get_branch (list_runs simply stops listing it) correctly 404 it
    via the existing KeyError path, same as any unknown run_id.

    Always exits 0 (1 only for the --dry-run/--vacuum conflict): pruning is a
    maintenance operation, not a pass/fail gate.
    """
    import datetime as _dt

    if dry_run and vacuum:
        _err("Pass at most one of --dry-run or --vacuum (vacuum always mutates the file)")
        raise typer.Exit(1)

    older_than_iso = None
    if older_than_days is not None:
        cutoff = _dt.datetime.now(_dt.UTC) - _dt.timedelta(days=older_than_days)
        older_than_iso = cutoff.isoformat()

    db = _open_store_or_exit(store)
    try:
        report = db.prune(older_than_iso=older_than_iso, run_ids=list(run_id), dry_run=dry_run)
        vacuum_sizes = db.vacuum() if vacuum else None
    finally:
        db.close()

    label = "prune [dry-run]" if dry_run else "prune"
    typer.echo(f"\n  tracefork {label}")
    typer.echo(f"  {'─' * 50}")
    if not report.tapes_archived:
        none = "nothing archived"
        typer.echo(f"  {none}" if report.skipped else f"  no candidates matched ({none})")
    else:
        for rid in report.tapes_archived:
            typer.echo(f"    {rid}")
        verb = "would archive" if dry_run else "Archived"
        typer.echo(
            f"\n  {verb} {len(report.tapes_archived)} tape(s), "
            f"{len(report.branches_archived)} branch(es)"
        )
    if report.skipped:
        typer.echo(f"\n  skipped {len(report.skipped)} run(s):")
        for rid, why in report.skipped.items():
            typer.echo(f"    {rid}: {why}")
    if vacuum_sizes is not None:
        before, after = vacuum_sizes
        reclaimed = max(before - after, 0)
        typer.echo(
            f"\n  vacuum: reclaimed {reclaimed:,} bytes ({before:,} -> {after:,} bytes on disk)"
        )
    typer.echo("")


def _serve_recording(record_app: Any, tape_path: Path, port: int) -> None:
    """Run the record proxy until SIGINT or SIGTERM, then save what is left.

    uvicorn shuts down on either signal and then raises it again. The default
    SIGTERM action would kill the process before the save, so it is turned into
    the `KeyboardInterrupt` that `uvicorn.run` swallows, and re-raised after."""
    import asyncio
    import signal

    import uvicorn

    terminated = False

    def on_sigterm(signum: int, frame: Any) -> None:
        nonlocal terminated
        terminated = True
        raise KeyboardInterrupt

    signals = (signal.SIGINT, signal.SIGTERM)
    previous = {sig: signal.getsignal(sig) for sig in signals}
    signal.signal(signal.SIGTERM, on_sigterm)
    try:
        uvicorn.run(record_app, host="127.0.0.1", port=port, workers=1, log_level="warning")
    finally:
        for sig in signals:  # a second signal must not cut the save short
            signal.signal(sig, signal.SIG_IGN)
        try:
            try:
                _save_recording(record_app.state.proxy, tape_path)
            except BaseException:
                terminated = False  # exit with the failure, not by the signal
                raise
            asyncio.run(record_app.state.proxy.aclose())
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler or signal.SIG_DFL)
            if terminated:  # exit as a supervisor expects: killed by SIGTERM
                sys.stdout.flush()
                signal.signal(signal.SIGTERM, signal.SIG_DFL)
                signal.raise_signal(signal.SIGTERM)


def _save_recording(proxy: Any, tape_path: Path) -> None:
    """Final save. If the tape file cannot take it, write the whole recording to
    a new file beside it and exit 1; the existing file is never overwritten."""
    import tempfile

    from tracefork.tape import TapeChangedError

    count = len(proxy.tape.exchanges)
    try:
        proxy.save()
    except (TapeChangedError, sqlite3.Error, OSError) as exc:
        fd, other = tempfile.mkstemp(
            prefix=f"{tape_path.name}.", suffix=".tape.sqlite", dir=tape_path.parent
        )
        os.close(fd)
        proxy.tape.save(other)
        _err(
            f"could not save to {tape_path} ({exc}); the recording "
            f"({count} exchange(s)) is in {other}"
        )
        raise typer.Exit(1) from exc
    typer.echo(f"\n  Tape saved to {tape_path} ({count} exchange(s))")


@app.command()
def proxy(
    mode: str = typer.Argument(..., help="record | replay"),
    tape_path: Path = typer.Option(  # noqa: B008
        ..., "--tape", "-t", help="Path to a .tape.sqlite file"
    ),
    port: int = typer.Option(8899, "--port", "-p", help="Port to listen on (binds 127.0.0.1 only)"),
    upstream: str = typer.Option(
        None,
        "--upstream",
        help="Upstream base URL, e.g. https://api.anthropic.com (record mode only)",
    ),
    matcher: str = typer.Option(
        "identity",
        "--matcher",
        help="Registered RequestMatcher name (identity|gemini|bedrock|redacting|anthropic-headers)",
    ),
    allow_host: list[str] = typer.Option(  # noqa: B008
        [],
        "--allow-host",
        help="Host name, repeatable, accepted in the Host header besides localhost, "
        "127.0.0.1 and [::1] (e.g. host.docker.internal)",
    ),
) -> None:
    """Localhost base-URL record/replay proxy for non-Python / non-httpx clients
    (curl, Node, Go, ...): point the client's base URL at
    http://127.0.0.1:<port> instead of the provider directly.

    Record mode forwards each request to --upstream over the real network and
    tees request+response bytes into --tape (created fresh if it doesn't exist
    yet), each exchange as it completes, so a killed proxy loses only what was
    in flight; SIGINT and SIGTERM save before exiting. Replay mode serves
    recorded bytes from --tape with NO upstream — an unrecorded request
    (another method or path, or a real request-body change) is a hard error
    (HTTP 502). The query string is not checked under the identity matcher.

    This mode has NO in-process NondetSource (a non-Python client can't read
    one), so it sits OUTSIDE tracefork's full determinism boundary: bit-exact
    replay depends on the client sending a canonically-identical request each
    time. See the README's proxy section and `proxy.py`'s module docstring.
    """
    import uvicorn

    from tracefork.matcher import get_matcher
    from tracefork.proxy import build_record_app, build_replay_app
    from tracefork.tape import Tape

    if mode not in ("record", "replay"):
        _err("mode must be 'record' or 'replay'")
        raise typer.Exit(1)

    try:
        m = get_matcher(matcher)
    except KeyError as exc:
        raise typer.BadParameter(str(exc)) from exc

    if mode == "record":
        if not upstream:
            _err("record mode requires --upstream <base_url>")
            raise typer.Exit(1)
        new = not tape_path.exists()
        tape = Tape() if new else _load_tape_or_exit(tape_path)
        record_app = build_record_app(
            tape, upstream, matcher=m, tape_path=str(tape_path), allowed_hosts=allow_host
        )
        if new:  # an unwritable path fails now, not after the session
            try:
                record_app.state.proxy.save()
            except (sqlite3.Error, OSError) as exc:
                _exit_on_storage_error(exc, f"tape at {str(tape_path)!r}")
                raise

        typer.echo(f"\n  tracefork proxy record -> http://127.0.0.1:{port} -> {upstream}")
        typer.echo(f"  tape: {tape_path}\n")
        _serve_recording(record_app, tape_path, port)
        return

    if not tape_path.exists():
        _err(f"No tape found at {tape_path}")
        raise typer.Exit(1)
    tape = _load_tape_or_exit(tape_path)
    replay_app = build_replay_app(tape, matcher=m, allowed_hosts=allow_host)
    typer.echo(f"\n  tracefork proxy replay -> http://127.0.0.1:{port}")
    typer.echo(f"  tape: {tape_path} ({len(tape.exchanges)} exchange(s))\n")
    unchecked = replay_app.state.proxy.unchecked
    if unchecked:
        typer.echo(
            f"  note: {unchecked} of {len(tape.exchanges)} exchange(s) record no request method "
            "or URL; what is missing is not checked, only the request body\n"
        )
    uvicorn.run(replay_app, host="127.0.0.1", port=port, workers=1, log_level="warning")


@app.command()
def coverage(
    tape_path: Path = typer.Argument(..., help="Path to a .tape.sqlite file"),  # noqa: B008
    agent_source: Path = typer.Option(  # noqa: B008
        None,
        "--agent-source",
        help="Path to the agent's Python source file: a best-effort static "
        "AST scan (never imported or executed) for known-uncapturable "
        "nondeterminism call sites not covered by BoundaryGuard",
    ),
    output: Path = typer.Option(  # noqa: B008
        None, "--output", "-o", help="Optional JSON output path"
    ),
) -> None:
    """Print a determinism-coverage report for a recorded tape.

    Reports which nondeterminism draw kinds occurred, whether concurrency was
    recorded, and whether `BoundaryGuard` was active at record time -- plus,
    with --agent-source, a best-effort static AST scan for known-uncapturable
    nondeterminism calls not covered by the active guard. See
    `coverage.py`'s module docstring for the scan's scope limits.
    """
    from tracefork.coverage import coverage_report

    tape = _load_tape_or_exit(tape_path)
    source = agent_source.read_text(encoding="utf-8") if agent_source is not None else None
    result = coverage_report(tape, agent_source=source)

    typer.echo(f"\n  tracefork coverage — {tape_path.name}")
    typer.echo(f"  {'─' * 50}")
    typer.echo(f"  boundary_guard_active   {result.boundary_guard_active}")
    typer.echo(f"  concurrency_recorded    {result.concurrency_recorded}")
    typer.echo("  draw counts:")
    if result.draw_counts:
        for kind, count in sorted(result.draw_counts.items()):
            typer.echo(f"    {kind:<10} {count}")
    else:
        typer.echo("    (no draws recorded)")

    if agent_source is not None:
        typer.echo(f"\n  AST scan of {agent_source.name} (best-effort lint):")
        if result.findings:
            for f in result.findings:
                tag = "GUARDABLE" if f.guardable else "informational"
                typer.echo(f"    line {f.lineno:<4} [{tag:<13}] {f.call} -- {f.note}")
        else:
            typer.echo("    no known-uncapturable call sites found")
    typer.echo("")

    if output is not None:
        import json as _json

        output.write_text(
            _json.dumps(
                {
                    "draw_counts": result.draw_counts,
                    "concurrency_recorded": result.concurrency_recorded,
                    "boundary_guard_active": result.boundary_guard_active,
                    "findings": [
                        {
                            "call": f.call,
                            "lineno": f.lineno,
                            "guardable": f.guardable,
                            "caught": f.caught,
                            "note": f.note,
                        }
                        for f in result.findings
                    ],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        typer.echo(f"  Report saved to {output}\n")


@app.command()
def corpus_blame(
    top_n: int = typer.Option(20, "--top-n", help="Cap on the top_responsible list"),
    method: str = typer.Option(
        "blame", "--method", help="Method to run regression detection over (blame|shapley)"
    ),
    z_threshold: float = typer.Option(
        2.0, "--z-threshold", help="Regression flag threshold (|z-score| >= this)"
    ),
    min_history: int = typer.Option(
        3, "--min-history", help="Minimum prior history points required before flagging a step"
    ),
    store: Path = typer.Option(  # noqa: B008
        Path(_DEFAULT_CONFIG.db_path), "--store", help="Path to store.db"
    ),
    output: Path = typer.Option(  # noqa: B008
        None, "--output", "-o", help="Optional JSON output path"
    ),
) -> None:
    """Print a corpus-wide blame/Shapley index plus a z-score regression flag list.

    Aggregates every run's persisted `causal_edges` rows
    (`store.py`'s `save_blame_report`/`save_shapley_report`) into a
    corpus-wide top-responsible index, and flags any `(agent_name,
    step_index)` whose latest run's flip_rate/shapley_value is a
    statistical outlier against that step's own prior history (see
    `corpus.py`'s module docstring). A diagnostic report, not a gate --
    always exits 0.
    """
    import json as _json

    from tracefork.corpus import (
        build_corpus_blame_index,
        corpus_report_to_dict,
        detect_regressions,
    )

    db = _open_store_or_exit(store)
    try:
        index = build_corpus_blame_index(db, top_n=top_n)
        flags = detect_regressions(
            db, method=method, z_threshold=z_threshold, min_history=min_history
        )
    finally:
        db.close()

    typer.echo("\n  tracefork corpus-blame")
    typer.echo(f"  {'─' * 50}")
    typer.echo(f"  runs     {index.run_count}")
    typer.echo(f"  edges    {index.edge_count}")
    for m, count in sorted(index.by_method.items()):
        typer.echo(f"    {m:<10} {count}")

    typer.echo("\n  top responsible:")
    if index.top_responsible:
        for s in index.top_responsible:
            typer.echo(
                f"    {s.agent_name:<16} run={s.run_id:<12} step={s.step_index:<4} "
                f"{s.method:<8} score={s.score:.3f}"
            )
    else:
        typer.echo("    (no causal_edges recorded)")

    typer.echo(f"\n  regressions (method={method}, |z|>={z_threshold}):")
    if flags:
        for f in flags:
            typer.echo(
                f"    {f.agent_name:<16} step={f.step_index:<4} run={f.run_id:<12} "
                f"value={f.value:.3f} mean={f.history_mean:.3f} z={f.z_score:+.2f}"
            )
    else:
        typer.echo("    (none)")
    typer.echo("")

    if output is not None:
        output.write_text(
            _json.dumps(corpus_report_to_dict(index, flags), indent=2),
            encoding="utf-8",
        )
        typer.echo(f"  Report saved to {output}\n")


@app.command()
def tournament(
    run_id: str = typer.Argument(..., help="run_id to analyze"),
    agent: str = typer.Option(
        ...,
        "--agent",
        "-a",
        help="Import path of the agent fn (pkg.mod:fn) that produced this run; "
        "it is re-run for each variant trial and must be deterministic up to "
        "the fixed step",
    ),
    candidate: list[str] = typer.Option(  # noqa: B008
        ...,
        "--candidate",
        help="A 'name:text' candidate continuation, repeatable (>=1 required) -- "
        "'text' becomes the forced response at --step",
    ),
    step: int = typer.Option(
        -1,
        "--step",
        help="Fixed step index to compare candidates at (default: the tape's "
        "last exchange -- a $0 comparison, no tail calls)",
    ),
    k: int = typer.Option(10, "--k", help="Forks per candidate variant"),
    budget: float = typer.Option(_DEFAULT_CONFIG.budget_usd, "--budget", help="USD spend cap"),
    success_re: str = typer.Option("SUCCESS", "--success-re", help="Regex for success outcome"),
    failure_re: str = typer.Option("FAIL", "--failure-re", help="Regex for failure outcome"),
    ci_method: str = typer.Option(
        "wilson", "--ci-method", help="Proportion CI: wilson|jeffreys|clopper_pearson|agresti_coull"
    ),
    confidence: float = typer.Option(0.95, "--confidence", help="CI confidence level (0,1)"),
    fdr_q: float = typer.Option(
        0.10, "--fdr-q", help="Benjamini-Hochberg false-discovery-rate for the winner test"
    ),
    store: Path = typer.Option(  # noqa: B008
        Path(_DEFAULT_CONFIG.db_path), "--store", help="Path to store.db"
    ),
    matcher_spec: str | None = _MATCHER_OPTION,
) -> None:
    """Rank pre-specified candidate continuations at one fixed step.

    Unlike `blame` (which compares a single perturbation against the parent
    outcome, across every step), a tournament compares N candidate responses
    against EACH OTHER at one step you choose, ranked by success rate with a
    confidence interval (--ci-method, default wilson) and a Benjamini-Hochberg-corrected
    significance test of the top candidate against every runner-up. When `--step`
    targets the tape's last
    exchange (the default), the comparison is $0 -- see `tournament.py`'s
    module docstring.
    """
    if not run_id or not all(c.isalnum() or c in "-_" for c in run_id):
        raise typer.BadParameter("run_id must be alphanumeric (with '-' or '_')")

    import json

    from tracefork.blame import BudgetExceededError, CIMethod, StringMatchOracle, fisher_min_p
    from tracefork.fork import MissingCredentialError
    from tracefork.tournament import TournamentEngine, Variant
    from tracefork.wire import make_text_response

    try:
        method = CIMethod(ci_method)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc

    db = _open_store_or_exit(store)
    try:
        tape = _load_run_or_exit(db, run_id, str(store))
    finally:
        db.close()

    step_index = step if step >= 0 else len(tape.exchanges) - 1
    if step_index < 0 or step_index >= len(tape.exchanges):
        raise typer.BadParameter(f"--step {step_index} out of range [0, {len(tape.exchanges)})")

    variants = []
    for spec in candidate:
        name, sep, text = spec.partition(":")
        if not sep or not name or not text:
            raise typer.BadParameter(f"--candidate must be 'name:text', got {spec!r}")
        variants.append(Variant(name=name, response=make_text_response(text)))

    _refuse_content_redacted(tape)
    matcher, assumed = _matcher_or_exit(tape, matcher_spec)
    agent_fn = _resolve_agent(agent)
    if assumed:
        _check_assumed_redactor(tape, agent_fn, matcher, needed_step=step_index)

    oracle = StringMatchOracle(success_re=success_re, failure_re=failure_re)
    est = TournamentEngine.estimate(tape, step_index=step_index, n_variants=len(variants), k=k)

    typer.echo(f"\n  Tournament estimate: {est.n_forks} forks, ~${est.est_usd:.2f}")
    typer.echo("  (from recorded usage; a counterfactual run that goes longer costs more)")
    if len(variants) > 1 and 2 * fisher_min_p(k, k) > fdr_q:
        needed = next((i for i in range(k + 1, 200) if 2 * fisher_min_p(i, i) <= fdr_q), None)
        hint = f"; use --k {needed} or more" if needed else ""
        typer.echo(f"  Note: at k={k} no winner is possible at q={fdr_q}{hint}.")
    if est.est_usd > budget:
        typer.echo(f"  Estimated cost ${est.est_usd:.2f} exceeds budget ${budget:.2f}.")
        _err("  Use --budget to increase or --k to reduce trials.")
        raise typer.Exit(1)

    try:
        report = TournamentEngine.run(
            tape,
            step_index=step_index,
            variants=variants,
            agent_fn=agent_fn,
            oracle=oracle,
            k=k,
            budget_usd=budget,
            ci_method=method,
            confidence=confidence,
            fdr_q=fdr_q,
            progress=_trial_progress_printer("tournament"),
            matcher=matcher,
        )
    except BudgetExceededError as exc:
        typer.echo(f"  {exc}")
        raise typer.Exit(1) from exc
    except MissingCredentialError as exc:
        _err(str(exc))
        raise typer.Exit(1) from exc

    ci_pct = round(confidence * 100)
    typer.echo(
        f"\n  run-{run_id} · tournament at step-{step_index} · k={k} · "
        f"{report.total_forks} forks · {method.value} {ci_pct}% CI\n"
    )
    ci_hdr = f"{ci_pct}% CI"
    typer.echo(f"  {'rank':<5} {'variant':<16} {'score':<10} {ci_hdr:<22} {'q-value':<10} winner")
    typer.echo(f"  {'─' * 76}")
    for rank, r in enumerate(report.results, 1):
        ci_str = f"[{r.ci_lo:.2f}, {r.ci_hi:.2f}]"
        flag = " *" if r.significant_winner else ""
        typer.echo(
            f"  {rank:<5} {r.name:<16} {r.score:<10.2f} {ci_str:<22} {r.q_value:<10.3g}{flag}"
        )

    winner = report.winner()
    if winner is not None:
        typer.echo(f"\n  winner (FDR q≤{fdr_q}): {winner.name}")
    else:
        typer.echo(f"\n  winner (FDR q≤{fdr_q}): (no candidate significantly beats every other)")
    typer.echo("")

    report_path = Path(f"tournament_{run_id}.json")
    report_path.write_text(
        json.dumps(
            {
                "run_id": run_id,
                "step_index": step_index,
                "k": k,
                "ci_method": method.value,
                "confidence": confidence,
                "fdr_q": fdr_q,
                "winner": winner.name if winner is not None else None,
                "results": [
                    {
                        "name": r.name,
                        "score": r.score,
                        "ci_lo": r.ci_lo,
                        "ci_hi": r.ci_hi,
                        "successes": r.successes,
                        "trials": r.trials,
                        "valid_trials": r.valid_trials,
                        "undefined": r.undefined,
                        "divergences": r.divergences,
                        "q_value": r.q_value,
                        "significant_winner": r.significant_winner,
                    }
                    for r in report.results
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    typer.echo(f"  Report saved to {report_path}")


@app.command()
def locate(
    value: str = typer.Argument(None, help="Substring to locate in the tape (or its fork lineage)"),
    run_id: str = typer.Argument(
        None, help="run_id to search (from store); omit when using --tape"
    ),
    tape_path: Path = typer.Option(  # noqa: B008
        None,
        "--tape",
        "-t",
        help="Path to a .tape.sqlite file (single-tape mode, no store/lineage)",
    ),
    store: Path = typer.Option(  # noqa: B008
        Path(_DEFAULT_CONFIG.db_path), "--store", help="Path to store.db"
    ),
    no_lineage: bool = typer.Option(
        False,
        "--no-lineage",
        help="Restrict the search to the root tape only, skip the fork-lineage BFS",
    ),
) -> None:
    """Locate a substring inside a tape (or its fork lineage) and print an
    offline-checkable receipt: which exchange kind/index/
    side it was found in, plus blob_sha256/tape_digest -- hashes
    `Tape.digest()` itself already folds in, so any reader can re-hash the
    raw exchange bytes themselves and compare, no need to trust this command.

    `--tape` searches a single tape file, no store/lineage involved. Without
    `--tape`, `run_id` is looked up in `--store` and the search also
    BFS-walks its fork lineage (direct branches, fork-of-forks, ...) unless
    `--no-lineage` is passed. Exit 0 if found, 1 otherwise.
    """
    from tracefork.locate import locate_in_lineage, locate_value

    if not tape_path and not run_id:
        _err("Provide a run_id or --tape path")
        raise typer.Exit(1)
    if not value:
        _err("Provide a value to search for")
        raise typer.Exit(1)

    if tape_path:
        heading = f"tracefork locate {value!r} --tape {tape_path}"
        tape = _load_tape_or_exit(tape_path)
        hit = locate_value(tape, value)
        _print_locate_receipt(heading, hit, branch_id=None, depth=None)
        raise typer.Exit(0 if hit is not None else 1)

    from tracefork.store import ForkPointDriftError

    heading = f"tracefork locate {value!r} {run_id}"
    db = _open_store_or_exit(store)
    try:
        hits = locate_in_lineage(db, run_id, value, follow_lineage=not no_lineage)
    except KeyError as exc:
        typer.echo(str(exc))
        raise typer.Exit(1) from exc
    except ForkPointDriftError as exc:
        _err(str(exc))
        raise typer.Exit(1) from exc
    finally:
        db.close()

    found = hits[0] if hits else None
    _print_locate_receipt(
        heading,
        found.hit if found else None,
        branch_id=found.branch_id if found else None,
        depth=found.depth if found else None,
    )
    raise typer.Exit(0 if found is not None else 1)


def _print_locate_receipt(
    heading: str, hit: TapeHit | None, *, branch_id: str | None, depth: int | None
) -> None:
    """Operator-facing receipt for `locate` -- PASS with the found location
    plus blob_sha256/tape_digest lines, or FAIL 'not found'. Mirrors
    `_print_diff_receipt`'s PASS/FAIL style."""
    typer.echo(f"\n  {heading}")
    typer.echo(f"  {'─' * 60}")
    if hit is None:
        typer.echo("  [FAIL] not found\n")
        return
    where = "root tape" if branch_id is None else f"branch {branch_id} (depth {depth})"
    typer.echo(f"  [PASS] found in {where}")
    typer.echo(f"  kind          {hit.kind}")
    typer.echo(f"  index         {hit.index}")
    typer.echo(f"  side          {hit.side}")
    typer.echo(f"  blob_sha256   {hit.blob_sha256}")
    typer.echo(f"  tape_digest   {hit.tape_digest}\n")


@app.command()
def query(
    store: Path = typer.Option(  # noqa: B008
        Path(_DEFAULT_CONFIG.db_path), "--store", help="Path to store.db"
    ),
    cmd: str = typer.Option(
        None,
        "--cmd",
        "-c",
        help="Run one query line and exit (scriptable); omit to open the interactive REPL",
    ),
) -> None:
    """Query a store's tapes/branches/causal graph: state/diff/causes/tree.

    With --cmd, runs ONE query line and exits (exit 1 on a bad query --
    scriptable, and the only way to CI-test this command without blocking
    on stdin, same rationale as `serve`/`proxy`'s monkeypatch-uvicorn
    tests). Without --cmd, opens an interactive `repl.QueryShell` over
    --store. Grammar: `state <run_id> <step>` / `diff <a> <b> [--step N]` /
    `causes <run_id> <step|--closure>` / `tree <run_id>` -- see
    `tracefork.query`'s module docstring.
    """
    from tracefork.query import QueryError, dispatch
    from tracefork.repl import run_repl

    db = _open_store_or_exit(store)
    try:
        if cmd is not None:
            try:
                typer.echo(dispatch(db, cmd))
            except QueryError as exc:
                typer.echo(f"error: {exc}")
                raise typer.Exit(1) from exc
        else:
            run_repl(db)
    finally:
        db.close()


eval_app = typer.Typer(help="Eval datasets built from recorded runs.")
app.add_typer(eval_app, name="eval")


@eval_app.command("run")
def eval_run(
    dataset_dir: Path = typer.Argument(..., help="Dataset directory (holds dataset.json)"),  # noqa: B008
    agent: str = typer.Option(
        ...,
        "--agent",
        "-a",
        help="Import path of the agent (pkg.mod:fn), called as fn(client), "
        "or fn(client, input) for a case with an input",
    ),
    transport: str = typer.Option(
        None,
        "--transport",
        help="pkg.mod:factory called as factory(case_id, trial) -> httpx2.BaseTransport; "
        "priced at $0 because you supply it",
    ),
    live: bool = typer.Option(False, "--live", help="Call the real API (spends money)"),
    k: int = typer.Option(5, "--k", min=1, help="Trials per case"),
    budget: float = typer.Option(_DEFAULT_CONFIG.budget_usd, "--budget", help="USD spend cap"),
    model: str = typer.Option(None, "--model", help="Price --live calls as this model"),
    ci_method: str = typer.Option(
        "wilson", "--ci-method", help="Proportion CI: wilson|jeffreys|clopper_pearson|agresti_coull"
    ),
    confidence: float = typer.Option(0.95, "--confidence", help="CI confidence level (0,1)"),
    fdr_q: float = typer.Option(
        0.10, "--fdr-q", help="Benjamini-Hochberg false-discovery-rate for regressions"
    ),
    baseline: Path = typer.Option(  # noqa: B008
        None, "--baseline", help="Report saved by --output to compare against"
    ),
    min_pass_rate: float = typer.Option(
        None, "--min-pass-rate", min=0.0, max=1.0, help="Gate on the case pass-rate CI"
    ),
    output: Path = typer.Option(None, "--output", help="Write the JSON report here"),  # noqa: B008
) -> None:
    """Run a dataset's confirmed cases and optionally gate on the result.

    Exit codes: 0 passed or report-only, 1 significant regression, pass rate
    below the threshold or an error, 2 usage error, 3 inconclusive.
    """
    import math
    import os

    import httpx2

    from tracefork import evals
    from tracefork.blame import BudgetExceededError, CIMethod

    if (transport is None) == (not live):
        raise typer.BadParameter("pass exactly one of --transport or --live")
    if not 0.0 < confidence < 1.0:
        raise typer.BadParameter("--confidence must be in (0, 1)")
    if not 0.0 < fdr_q < 1.0:
        raise typer.BadParameter("--fdr-q must be in (0, 1)")
    if not math.isfinite(budget) or budget < 0:
        raise typer.BadParameter("--budget must be a finite number >= 0")
    if output is not None:
        # Checked now so a bad path cannot lose the report after the money is spent.
        target = output if output.exists() else output.parent
        if output.is_dir() or not output.parent.is_dir() or not os.access(target, os.W_OK):
            raise typer.BadParameter(f"--output {output} is not a writable file path")
    try:
        method = CIMethod(ci_method)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc

    mode = "live" if live else "transport"
    try:
        dataset = evals.load_dataset(dataset_dir)
        cases = dataset.confirmed()
        drafts = len(dataset.cases) - len(cases)
        if drafts:
            typer.echo(f"  Skipping {drafts} draft case(s).")
        if not cases:
            _err("the dataset has no confirmed cases")
            raise typer.Exit(1)
        old = None
        if baseline is not None:
            old = evals.load_report(baseline)
            evals.check_comparable(
                old,
                fingerprint=evals.dataset_fingerprint(dataset),
                case_ids=[case.id for case in cases],
                k=k,
                mode=mode,
            )
        problem = evals.sample_size_problem(
            n_cases=len(cases),
            k=k,
            baseline=old,
            min_pass_rate=min_pass_rate,
            fdr_q=fdr_q,
            ci_method=method,
            confidence=confidence,
        )
        if problem is not None:
            _err(problem)
            raise typer.Exit(3)

        agent_fn = _resolve_agent(agent)
        if live:
            api_key = None  # the SDK reads the environment, as for a fork
            if not (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")):
                _err("--live needs ANTHROPIC_API_KEY or ANTHROPIC_AUTH_TOKEN")
                raise typer.Exit(1)
            estimate = evals.estimate_cost(dataset, k=k, model=model)
            typer.echo(f"  Eval estimate: ~${estimate:.4f} (budget ${budget:.2f})")

            def factory(case_id: str, trial: int) -> httpx2.BaseTransport:
                return httpx2.HTTPTransport()

        else:
            api_key = "sk-ant-eval"
            factory = _resolve_agent(transport, option="--transport")
            typer.echo("  --transport is user-supplied: priced at $0, no budget check.")

        report = evals.run_dataset(
            dataset,
            agent_fn,
            factory,
            k=k,
            mode=mode,
            priced=live,
            budget_usd=budget,
            model=model,
            api_key=api_key,
            ci_method=method,
            confidence=confidence,
            progress=_trial_progress_printer("eval"),
        )
        comparison = evals.compare_reports(old, report, fdr_q=fdr_q) if old is not None else None
    except (evals.EvalDatasetError, BudgetExceededError) as exc:
        _err(str(exc))
        raise typer.Exit(1) from exc

    for case in report.cases:
        flag = "" if case.trustworthy else "  (too few valid trials)"
        typer.echo(
            f"  {'pass' if case.passed else 'FAIL'}  {case.id}: {case.successes}/{case.valid} "
            f"valid, {case.undefined} undefined, {case.divergences} diverged{flag}"
        )
        if case.first_error:
            _err(f"    {case.id}: {case.first_error}")
    pct = round(confidence * 100)
    typer.echo(
        f"  cases passed {report.cases_passed}/{report.n_cases} "
        f"({pct}% CI [{report.ci_lo:.3f}, {report.ci_hi:.3f}])"
    )
    if comparison is not None:
        for row in comparison.cases:
            if row.in_family:
                typer.echo(
                    f"  {row.id}: baseline {row.baseline}, now {row.candidate}, "
                    f"p={row.p_value:.3g}, q={row.q_value:.3g}"
                )
        typer.echo(
            f"  overall: {comparison.worse} worse, {comparison.better} better, "
            f"p={comparison.overall_p:.3g}"
        )
        warning = evals.detection_warning(comparison)
        if warning:
            _err(f"warning: {warning}")

    verdict = evals.gate(report, comparison, min_pass_rate=min_pass_rate)
    for message in verdict.messages:
        typer.echo(f"  {message}", err=bool(verdict.exit_code))
    if output is not None:
        document = evals.report_to_dict(report)
        document["gate"] = {
            "exit_code": verdict.exit_code,
            "messages": verdict.messages,
            "comparison": asdict(comparison) if comparison is not None else None,
        }
        output.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
        typer.echo(f"  Report saved to {output}")
    if verdict.exit_code:
        raise typer.Exit(verdict.exit_code)


@eval_app.command("propose")
def eval_propose(
    run_id: str = typer.Argument(..., help="run_id that `tracefork blame` has analyzed"),
    dataset_dir: Path = typer.Option(..., "--dataset", help="Dataset directory to add to"),  # noqa: B008
    store: Path = typer.Option(  # noqa: B008
        Path(_DEFAULT_CONFIG.db_path), "--store", help="Path to store.db"
    ),
    success_re: str = typer.Option("SUCCESS", "--success-re", help="Regex for success outcome"),
    failure_re: str = typer.Option("FAIL", "--failure-re", help="Regex for failure outcome"),
    field: str = typer.Option(None, "--field", help="Grade one JSON field ($.a.b[0])"),
    expected: str = typer.Option("", "--expected", help="Expected behavior, in words"),
    input_json: str = typer.Option(None, "--input-json", help="JSON passed to the agent"),
    step: int = typer.Option(None, "--step", help="Start step, overriding blame's pick"),
    case_id: str = typer.Option(None, "--case-id", help="Case id (default <run_id>-step<N>)"),
) -> None:
    """Draft an eval case from a run's stored blame results ($0, never re-runs blame).

    The draft is skipped by `eval run` until a human sets `status` to
    "confirmed" and writes `expected_behavior` in dataset.json.
    """
    from tracefork import evals

    try:
        input_value = json.loads(input_json) if input_json is not None else None
    except ValueError as exc:
        raise typer.BadParameter(f"--input-json is not valid JSON: {exc}") from exc
    oracle = {"type": "string_match", "success_re": success_re, "failure_re": failure_re}
    if field is not None:
        oracle = {**oracle, "type": "field_diff", "field_path": field}

    db = _open_store_or_exit(store)
    try:
        tape = _load_run_or_exit(db, run_id, str(store))
        edges = db.causal_edges_for_run(run_id)
    finally:
        db.close()

    try:
        case = evals.propose_case(
            tape,
            edges,
            run_id=run_id,
            oracle=oracle,
            step=step,
            case_id=case_id,
            expected_behavior=expected,
            input_value=input_value,
        )
        path = evals.add_case(dataset_dir, case, tape)
    except evals.EvalDatasetError as exc:
        _err(str(exc))
        raise typer.Exit(1) from exc

    typer.echo(f"  Draft case {case['id']!r} (start_step {case['start_step']}) added to {path}")
    typer.echo('  To confirm: set "status" to "confirmed" and write "expected_behavior".')
    if case["recorded_verdict"]:
        _err("warning: the recorded run PASSES this oracle")
    _err(
        "note: saved to the dataset: every exchange's request and response body verbatim "
        "(prompts, tool results and outputs; a canonicalizing matcher's request also holds "
        "URL query values and matched headers), response status and content type, request "
        "URLs without query, fragment or userinfo, the matcher name and boundary label, and "
        "in dataset.json the run id, blame numbers, oracle, expected behavior and input. "
        "With a start step above 0, the clock, id and random draws are copied too, unless "
        "the tape has an environment or file draw: those are never copied, and neither are "
        "tool-exchange frames. Nothing is redacted: check these files for secrets before "
        "committing"
    )


# ── session (orchestration spawn-lineage) sub-app ───────────────────────────

branch_app = typer.Typer(
    name="branch",
    help="Branch DAG relationship queries (descendants/ancestors/siblings).",
)
app.add_typer(branch_app, name="branch")


@branch_app.command("descendants")
def branch_descendants_cmd(
    run_id: str = typer.Argument(..., help="run_id (or branch_id) to walk descendants from"),
    store: Path = typer.Option(  # noqa: B008
        Path(_DEFAULT_CONFIG.db_path), "--store", help="Path to store.db"
    ),
) -> None:
    """Every branch reachable from RUN_ID via fork-of-fork chains (BFS over
    `branches.parent_run_id`, promoted branches only recursed into)."""

    db = _open_store_or_exit(store)
    try:
        descendants = db.branch_descendants(run_id)
    finally:
        db.close()

    typer.echo(f"\n  Descendants of {run_id} ({len(descendants)}):")
    for branch_id in descendants:
        typer.echo(f"    {branch_id}")
    typer.echo("")


@branch_app.command("ancestors")
def branch_ancestors_cmd(
    run_id: str = typer.Argument(..., help="branch_id to walk ancestors from"),
    store: Path = typer.Option(  # noqa: B008
        Path(_DEFAULT_CONFIG.db_path), "--store", help="Path to store.db"
    ),
) -> None:
    """Walk RUN_ID's parent_run_id chain upward, nearest-parent-first."""

    db = _open_store_or_exit(store)
    try:
        ancestors = db.branch_ancestors(run_id)
    finally:
        db.close()

    typer.echo(f"\n  Ancestors of {run_id} ({len(ancestors)}):")
    for parent_id in ancestors:
        typer.echo(f"    {parent_id}")
    typer.echo("")


@branch_app.command("siblings")
def branch_siblings_cmd(
    run_id: str = typer.Argument(..., help="branch_id to find siblings of"),
    store: Path = typer.Option(  # noqa: B008
        Path(_DEFAULT_CONFIG.db_path), "--store", help="Path to store.db"
    ),
) -> None:
    """Every other branch forked from RUN_ID's own parent_run_id."""

    db = _open_store_or_exit(store)
    try:
        siblings = db.branch_siblings(run_id)
    finally:
        db.close()

    typer.echo(f"\n  Siblings of {run_id} ({len(siblings)}):")
    for sibling_id in siblings:
        typer.echo(f"    {sibling_id}")
    typer.echo("")


session_app = typer.Typer(
    name="session",
    help="Orchestration session / spawn-lineage commands "
    "(create/spawn/show/board/cost/divergence/record/replay/fork/blame/"
    "cross-blame/chaos/serve).",
)
app.add_typer(session_app, name="session")


@session_app.command("create")
def session_create(
    root_run_id: str = typer.Argument(..., help="run_id of the session's root tape"),
    store: Path = typer.Option(  # noqa: B008
        Path(_DEFAULT_CONFIG.db_path), "--store", help="Path to store.db"
    ),
) -> None:
    """Create a new orchestration session rooted at ROOT_RUN_ID.

    ROOT_RUN_ID must already be a stored tape (`FOREIGN KEY` to `tapes`); an
    unknown run_id is rejected rather than silently accepted.
    """
    import sqlite3

    db = _open_store_or_exit(store)
    try:
        session_id = db.create_session(root_run_id=root_run_id)
    except sqlite3.IntegrityError as exc:
        typer.echo(f"  {exc}")
        raise typer.Exit(1) from exc
    finally:
        db.close()

    typer.echo("\n  Session created")
    typer.echo(f"  session_id   {session_id}")
    typer.echo(f"  root_run_id  {root_run_id}\n")


@session_app.command("spawn")
def session_spawn(
    session_id: str = typer.Argument(..., help="Session id to add the spawn edge to"),
    parent_run_id: str = typer.Argument(..., help="Delegating run_id"),
    child_run_id: str = typer.Argument(..., help="Spawned/delegated-to run_id"),
    reason: str = typer.Option("", "--reason", help="Human-readable spawn reason"),
    spawn_step: int = typer.Option(
        None, "--spawn-step", help="Step index of parent_run_id this child was spawned at"
    ),
    store: Path = typer.Option(  # noqa: B008
        Path(_DEFAULT_CONFIG.db_path), "--store", help="Path to store.db"
    ),
) -> None:
    """Record a spawn/delegation edge from PARENT_RUN_ID to CHILD_RUN_ID
    within SESSION_ID.

    SESSION_ID/PARENT_RUN_ID/CHILD_RUN_ID must already exist (a live session
    and two stored tapes) — each enforced by its own `FOREIGN KEY`. A
    `--spawn-step` outside the parent tape is rejected.
    """
    import sqlite3

    db = _open_store_or_exit(store)
    try:
        edge_id = db.add_spawn_edge(
            session_id=session_id,
            parent_run_id=parent_run_id,
            child_run_id=child_run_id,
            spawn_reason=reason,
            spawn_step_index=spawn_step,
        )
    except (sqlite3.IntegrityError, ValueError) as exc:
        typer.echo(f"  {exc}")
        raise typer.Exit(1) from exc
    finally:
        db.close()

    typer.echo("\n  Spawn edge recorded")
    typer.echo(f"  edge_id        {edge_id}")
    typer.echo(f"  session_id     {session_id}")
    typer.echo(f"  parent_run_id  {parent_run_id}")
    typer.echo(f"  child_run_id   {child_run_id}\n")


@session_app.command("show")
def session_show(
    session_id: str = typer.Argument(..., help="Session id to show"),
    store: Path = typer.Option(  # noqa: B008
        Path(_DEFAULT_CONFIG.db_path), "--store", help="Path to store.db"
    ),
) -> None:
    """Show a session's root tape and every tape reachable via spawn edges
    (a BFS over `spawn_edges`, see `store.py`'s `session_tapes`)."""

    db = _open_store_or_exit(store)
    try:
        try:
            session = db.get_session(session_id)
        except KeyError as exc:
            typer.echo(f"  {exc}")
            raise typer.Exit(1) from exc
        tapes = db.session_tapes(session_id)
    finally:
        db.close()

    typer.echo("\n  Session")
    typer.echo(f"  session_id   {session['session_id']}")
    typer.echo(f"  root_run_id  {session['root_run_id']}")
    typer.echo(f"  created_at   {session['created_at']}")
    typer.echo(f"  tapes ({len(tapes)}):")
    for rid in tapes:
        typer.echo(f"    {rid}")
    typer.echo("")


@session_app.command("board")
def session_board(
    session_id: str = typer.Argument(..., help="Session id to build a fork-board report for"),
    output: Path = typer.Option(  # noqa: B008
        Path("session_board.html"), "--output", "-o", help="Output HTML file"
    ),
    store: Path = typer.Option(  # noqa: B008
        Path(_DEFAULT_CONFIG.db_path), "--store", help="Path to store.db"
    ),
    agent_map: Path = typer.Option(  # noqa: B008
        None,
        "--agent-map",
        help="Optional JSON {run_id: 'module:fn'} mapping (same shape "
        "`session divergence`'s --agents-manifest already uses) — a lane "
        "whose run_id is mapped gets a REAL, freshly-computed replay "
        "bit-exactness receipt; an unmapped lane renders the neutral "
        "'no replay receipt' empty state instead of a fabricated one",
    ),
    matcher_spec: str | None = _MATCHER_OPTION,
) -> None:
    """Generate a self-contained multi-agent session fork-board report:
    one parallel lane per SESSION_ID spawn-linked tape (BFS/session order,
    see `store.session_tapes`), plus a shared index-based scrubber.

    Offline CLI static-generator path only — `server.py` has no live-mode
    route for this report (see `report_session.py`).
    """
    import json as _json

    from tracefork import session_replay
    from tracefork.report_session import generate_session_report

    resolved_agent_map = None
    if agent_map is not None:
        manifest = _json.loads(agent_map.read_text(encoding="utf-8"))
        resolved_agent_map = session_replay.resolve_agent_manifest(manifest)

    from tracefork.replay import AssumedRedactorError, ProvenanceMismatchError

    matcher = _load_matcher(matcher_spec)
    db = _open_store_or_exit(store)
    try:
        try:
            generate_session_report(
                db, session_id, output, agent_map=resolved_agent_map, matcher=matcher
            )
        except KeyError as exc:
            typer.echo(f"  {exc}")
            raise typer.Exit(1) from exc
        except (AssumedRedactorError, ProvenanceMismatchError) as exc:
            _err(str(exc))
            raise typer.Exit(1) from exc
    finally:
        db.close()

    typer.echo(f"Session fork-board written to {output}")


@session_app.command("cost")
def session_cost(
    session_id: str = typer.Argument(..., help="Session id to plan a fork within"),
    target_run_id: str = typer.Argument(
        ..., help="run_id to fork; prices its transitive spawn subtree"
    ),
    k: int = typer.Option(1, "--k", help="Forks per step (mirrors BudgetGovernor.estimate's k)"),
    model: str = typer.Option(
        None, "--model", help="Model id for pricing (default: auto-detect from the tape)"
    ),
    cost_per_fork_usd: float = typer.Option(
        None,
        "--cost-per-fork-usd",
        help="Flat per-fork USD cost override instead of token-based pricing",
    ),
    store: Path = typer.Option(  # noqa: B008
        Path(_DEFAULT_CONFIG.db_path), "--store", help="Path to store.db"
    ),
) -> None:
    """Plan a minimal-recompute fork of TARGET_RUN_ID within SESSION_ID.

    Walks this session's spawn-edge DAG (`store.py`'s `session_spawn_children`) to
    partition the session's tapes into a recompute set (TARGET_RUN_ID plus its
    transitive spawn descendants) and a skip set (everything else, genuinely
    independent upstream), prices both sets via `blame.py`'s existing
    `BudgetGovernor.estimate`, and prints the resulting plan as JSON.
    """
    import json

    from tracefork.session_cost import plan_session_fork

    db = _open_store_or_exit(store)
    try:
        try:
            plan = plan_session_fork(
                db,
                session_id,
                target_run_id,
                k=k,
                model=model,
                cost_per_fork_usd=cost_per_fork_usd,
            )
        except KeyError as exc:
            typer.echo(f"  {exc}")
            raise typer.Exit(1) from exc
        except ValueError as exc:
            typer.echo(f"  {exc}")
            raise typer.Exit(1) from exc
    finally:
        db.close()

    typer.echo(
        json.dumps(
            {
                "session_id": plan.session_id,
                "target_run_id": plan.target_run_id,
                "recompute_run_ids": plan.recompute_run_ids,
                "skip_run_ids": plan.skip_run_ids,
                "est_usd": plan.est_usd,
                "est_usd_naive": plan.est_usd_naive,
                "savings_usd": plan.savings_usd,
                "savings_pct": plan.savings_pct,
            },
            indent=2,
        )
    )


def _exit_if_forensic_only(run_ids: list[str]) -> None:
    """Session form of the `replay`/`verify` rule: content-redacted runs that
    matched are not a pass."""
    if not run_ids:
        return
    typer.echo(
        f"  result       FORENSIC ONLY for {', '.join(run_ids)} (structure matched; message "
        "content was redacted, so a changed prompt cannot be detected)\n"
    )
    raise typer.Exit(1)


@session_app.command("divergence")
def session_divergence(
    session_id: str = typer.Argument(..., help="Session id to check for divergence"),
    agents_manifest: Path = typer.Option(  # noqa: B008
        ...,
        "--agents-manifest",
        help="Path to a JSON {run_id: 'module:fn'} agent manifest",
    ),
    store: Path = typer.Option(  # noqa: B008
        Path(_DEFAULT_CONFIG.db_path), "--store", help="Path to store.db"
    ),
    matcher_spec: str | None = _MATCHER_OPTION,
) -> None:
    """Replay every SESSION_ID spawn-linked tape that AGENTS_MANIFEST maps an
    agent_fn for (see `session_replay.session_divergence_rollup`), in BFS/
    session order, and report the earliest genuine divergence, if any.

    AGENTS_MANIFEST is a JSON object `{run_id: "module:fn"}`, resolved via
    the same importlib/rsplit(':', 1) pattern `verify`/`replay --check`
    already use. A reachable run_id absent from the manifest is skipped, not
    crashed on.

    Exits 1 if a real divergence was found, or if a replayed tape is
    content-redacted (forensic only); 0 otherwise — including when every reachable tape was
    skipped for lack of a manifest entry (an honest no-op, not a false
    pass/fail).
    """
    import json

    from tracefork import session_replay
    from tracefork.replay import ASSUMED_REDACTOR_NOTE, DriftDoctor

    manifest = json.loads(agents_manifest.read_text(encoding="utf-8"))
    agent_fns = session_replay.resolve_agent_manifest(manifest)

    from tracefork.replay import ProvenanceMismatchError

    matcher = _load_matcher(matcher_spec)
    db = _open_store_or_exit(store)
    try:
        try:
            result = session_replay.session_divergence_rollup(
                db, session_id, agent_fns, matcher=matcher
            )
        except KeyError as exc:
            typer.echo(f"  {exc}")
            raise typer.Exit(1) from exc
        except ProvenanceMismatchError as exc:
            _err(str(exc))
            raise typer.Exit(1) from exc
    finally:
        db.close()

    typer.echo("\n  tracefork session divergence")
    typer.echo(f"  {'─' * 60}")
    typer.echo(f"  session_id   {session_id}")
    typer.echo(f"  checked      {', '.join(result.checked_run_ids) or '(none)'}")
    typer.echo(f"  skipped      {', '.join(result.skipped_run_ids) or '(none)'}")
    if result.diverged_run_id is None:
        _exit_if_forensic_only(result.forensic_only_run_ids)
        typer.echo("  result       no divergence\n")
        raise typer.Exit(0)

    cause = DriftDoctor.classify(result.divergence) if result.divergence else None
    typer.echo(f"  result       DIVERGED at run_id={result.diverged_run_id}")
    if result.divergence is not None:
        typer.echo(f"  step_index   {result.divergence.step_index}")
    if cause is not None:
        typer.echo(f"  drift cause  {cause.value}")
    if result.assumed_redactor:
        _err(ASSUMED_REDACTOR_NOTE)
    _err("")
    raise typer.Exit(1)


@session_app.command("record")
def session_record(
    root_run_id: str = typer.Argument(..., help="run_id of the session's root tape"),
    spawn: list[str] = typer.Option(  # noqa: B008
        [],
        "--spawn",
        help="A 'PARENT:CHILD[:REASON]' spawn edge, repeatable -- batch-creates "
        "the session and registers every edge in one call (see session_ops.record_session)",
    ),
    store: Path = typer.Option(  # noqa: B008
        Path(_DEFAULT_CONFIG.db_path), "--store", help="Path to store.db"
    ),
) -> None:
    """Batch-create a session rooted at ROOT_RUN_ID and register every
    `--spawn` edge in one call.

    All or nothing: a dangling root, parent or child run_id stores no session
    and no edge.
    """
    import sqlite3

    from tracefork.session_ops import record_session

    db = _open_store_or_exit(store)
    try:
        try:
            session_id, edges = record_session(db, root_run_id, spawn)
        except sqlite3.IntegrityError as exc:
            typer.echo(f"  {exc} (no session was created)")
            raise typer.Exit(1) from exc
        except ValueError as exc:
            raise typer.BadParameter(str(exc)) from exc
    finally:
        db.close()

    typer.echo("\n  Session created")
    typer.echo(f"  session_id   {session_id}")
    typer.echo(f"  root_run_id  {root_run_id}")
    typer.echo(f"  spawn_edges  {len(edges)}")
    for edge in edges:
        typer.echo(
            f"    {edge.parent_run_id} -> {edge.child_run_id} ({edge.spawn_reason or '(none)'})"
        )
    typer.echo("")


@session_app.command("replay")
def session_replay_cmd(
    session_id: str = typer.Argument(..., help="Session id to check for bit-exact replay"),
    agent: str = typer.Option(
        ...,
        "--agent",
        "-a",
        help="Import path of the SAME agent fn for every tape in the session",
    ),
    store: Path = typer.Option(  # noqa: B008
        Path(_DEFAULT_CONFIG.db_path), "--store", help="Path to store.db"
    ),
    matcher_spec: str | None = _MATCHER_OPTION,
) -> None:
    """Replay every tape reachable within SESSION_ID with the SAME --agent
    and report the earliest genuine divergence, if any (see
    `session_ops.build_uniform_agent_manifest` +
    `session_replay.session_divergence_rollup`).

    Exits 1 on a genuine divergence, a content-redacted (forensic-only) tape or
    an unknown session_id, 0 if every reachable tape replayed bit-exact.
    """

    from tracefork import session_replay
    from tracefork.replay import ASSUMED_REDACTOR_NOTE, DriftDoctor, ProvenanceMismatchError
    from tracefork.session_ops import build_uniform_agent_manifest

    agent_fn = _resolve_agent(agent)
    matcher = _load_matcher(matcher_spec)

    db = _open_store_or_exit(store)
    try:
        try:
            run_ids = db.session_tapes(session_id)
        except KeyError as exc:
            typer.echo(f"  {exc}")
            raise typer.Exit(1) from exc
        manifest = build_uniform_agent_manifest(run_ids, agent_fn)
        try:
            result = session_replay.session_divergence_rollup(
                db, session_id, manifest, matcher=matcher
            )
        except ProvenanceMismatchError as exc:
            _err(str(exc))
            raise typer.Exit(1) from exc
    finally:
        db.close()

    typer.echo("\n  tracefork session replay")
    typer.echo(f"  {'─' * 60}")
    typer.echo(f"  session_id   {session_id}")
    typer.echo(f"  checked      {', '.join(result.checked_run_ids) or '(none)'}")
    typer.echo(f"  skipped      {', '.join(result.skipped_run_ids) or '(none)'}")
    if result.diverged_run_id is None:
        _exit_if_forensic_only(result.forensic_only_run_ids)
        typer.echo("  result       every tape replayed bit-exact\n")
        raise typer.Exit(0)

    cause = DriftDoctor.classify(result.divergence) if result.divergence else None
    typer.echo(f"  result       DIVERGED at run_id={result.diverged_run_id}")
    if result.divergence is not None:
        typer.echo(f"  step_index   {result.divergence.step_index}")
    if cause is not None:
        typer.echo(f"  drift cause  {cause.value}")
    if result.assumed_redactor:
        _err(ASSUMED_REDACTOR_NOTE)
    _err("")
    raise typer.Exit(1)


@session_app.command("fork", epilog=_FORK_BILLING_HELP)
def session_fork(
    session_id: str = typer.Argument(..., help="Session id RUN_ID must belong to"),
    run_id: str = typer.Argument(..., help="Parent run_id (member of session_id) to fork from"),
    step: int = typer.Option(..., "--step", "-s", help="Exchange index to diverge at"),
    response_file: Path = typer.Option(  # noqa: B008
        ..., "--response", "-r", help="Path to .bytes file containing mutated response"
    ),
    agent: str = typer.Option(..., "--agent", "-a", help="Import path of post-fork agent fn"),
    store: Path = typer.Option(  # noqa: B008
        Path(_DEFAULT_CONFIG.db_path), "--store", help="Path to store.db"
    ),
    desc: str = typer.Option("", "--desc", "-d", help="Human description of mutation"),
    writable_root: list[str] = typer.Option(  # noqa: B008
        [],
        "--writable-root",
        help="Directory a ConfinementSpec permits writes under (repeatable); see "
        "`tracefork fork --writable-root`",
    ),
    allowed_host: list[str] = typer.Option(  # noqa: B008
        [],
        "--allowed-host",
        help="Hostname or IP a ConfinementSpec permits connecting to (repeatable)",
    ),
    matcher_spec: str | None = _MATCHER_OPTION,
    budget: float = _FORK_BUDGET_OPTION,
    sandbox: bool = _SANDBOX_OPTION,
    readable_root: list[str] = _READABLE_ROOT_OPTION,
    sandbox_env: list[str] = _SANDBOX_ENV_OPTION,
    sandbox_timeout: float | None = _SANDBOX_TIMEOUT_OPTION,
    sandbox_allow_server_side: bool = _SANDBOX_SERVER_SIDE_OPTION,
    sandbox_beta: list[str] = _SANDBOX_BETA_OPTION,
) -> None:
    """Fork RUN_ID within SESSION_ID, guarding session membership first.

    Delegates to the top-level `fork` command after confirming RUN_ID is
    reachable within SESSION_ID (`session_ops.ensure_run_in_session`) --
    same fork engine, no second implementation.
    """
    from tracefork.session_ops import ensure_run_in_session

    db = _open_store_or_exit(store)
    try:
        try:
            ensure_run_in_session(db, session_id, run_id)
        except (KeyError, ValueError) as exc:
            typer.echo(f"  {exc}")
            raise typer.Exit(1) from exc
    finally:
        db.close()

    fork(
        run_id=run_id,
        step=step,
        response_file=response_file,
        agent=agent,
        store=store,
        desc=desc,
        writable_root=writable_root,
        allowed_host=allowed_host,
        matcher_spec=matcher_spec,
        budget=budget,
        sandbox=sandbox,
        readable_root=readable_root,
        sandbox_env=sandbox_env,
        sandbox_timeout=sandbox_timeout,
        sandbox_allow_server_side=sandbox_allow_server_side,
        sandbox_beta=sandbox_beta,
    )


@session_app.command("blame")
def session_blame(
    session_id: str = typer.Argument(..., help="Session id RUN_ID must belong to"),
    run_id: str = typer.Argument(..., help="run_id (member of session_id) to analyze"),
    agent: str = typer.Option(
        ...,
        "--agent",
        "-a",
        help="Import path of the agent fn (pkg.mod:fn) that produced this run; "
        "it is re-run for each fork and must be deterministic up to the fork point",
    ),
    k: int = typer.Option(10, "--k", help="Forks per candidate step"),
    budget: float = typer.Option(_DEFAULT_CONFIG.budget_usd, "--budget", help="USD spend cap"),
    perturbation: str = typer.Option(
        "[tracefork] this step did not complete as recorded",
        "--perturbation",
        help="Text injected as the counterfactual response",
    ),
    success_re: str = typer.Option("SUCCESS", "--success-re", help="Regex for success outcome"),
    failure_re: str = typer.Option("FAIL", "--failure-re", help="Regex for failure outcome"),
    field: str = typer.Option(
        None,
        "--field",
        help="JSON field path ($.a.b[0].c) to grade instead of the whole output text",
    ),
    ci_method: str = typer.Option(
        "wilson", "--ci-method", help="Proportion CI: wilson|jeffreys|clopper_pearson|agresti_coull"
    ),
    confidence: float = typer.Option(0.95, "--confidence", help="CI confidence level (0,1)"),
    fdr_q: float = typer.Option(
        0.10, "--fdr-q", help="Benjamini-Hochberg false-discovery-rate for the responsible set"
    ),
    null_flip_rate: float = typer.Option(
        0.05, "--null-flip-rate", help="Chance-flip null the binomial test scores each step against"
    ),
    store: Path = typer.Option(  # noqa: B008
        Path(_DEFAULT_CONFIG.db_path), "--store", help="Path to store.db"
    ),
    matcher_spec: str | None = _MATCHER_OPTION,
) -> None:
    """Run causal blame analysis on RUN_ID within SESSION_ID, guarding session
    membership first.

    Delegates to the top-level `blame` command after confirming RUN_ID is
    reachable within SESSION_ID (`session_ops.ensure_run_in_session`) --
    same blame engine, no second implementation.
    """
    from tracefork.session_ops import ensure_run_in_session

    db = _open_store_or_exit(store)
    try:
        try:
            ensure_run_in_session(db, session_id, run_id)
        except (KeyError, ValueError) as exc:
            typer.echo(f"  {exc}")
            raise typer.Exit(1) from exc
    finally:
        db.close()

    blame(
        run_id=run_id,
        agent=agent,
        k=k,
        budget=budget,
        perturbation=perturbation,
        success_re=success_re,
        failure_re=failure_re,
        field=field,
        ci_method=ci_method,
        confidence=confidence,
        fdr_q=fdr_q,
        null_flip_rate=null_flip_rate,
        store=store,
        matcher_spec=matcher_spec,
    )


@session_app.command("cross-blame")
def session_cross_blame(
    session_id: str = typer.Argument(
        ..., help="Session id to build the cross-tape causal view for"
    ),
    json_output: bool = typer.Option(
        False, "--json", help="Emit JSON instead of a formatted table"
    ),
    store: Path = typer.Option(  # noqa: B008
        Path(_DEFAULT_CONFIG.db_path), "--store", help="Path to store.db"
    ),
) -> None:
    """Session-wide causal view: aggregates every already-persisted
    causal_edges row across SESSION_ID's tapes
    (cross_tape_blame.cross_tape_causal_edges), ordered by cross-tape
    topological position. Read-only, $0 -- never invokes fork/blame itself,
    only reads already-persisted rows a prior `blame`/`session blame` run
    wrote."""
    import json

    from tracefork.cross_tape_blame import cross_tape_causal_edges

    db = _open_store_or_exit(store)
    try:
        try:
            db.get_session(session_id)
        except KeyError as exc:
            typer.echo(f"  {exc}")
            raise typer.Exit(1) from exc
        edges = cross_tape_causal_edges(db, session_id)
    finally:
        db.close()

    if json_output:
        typer.echo(json.dumps(edges, indent=2))
        return

    typer.echo(f"\n  Cross-tape causal view for session {session_id} ({len(edges)} edges):")
    for edge in edges:
        typer.echo(
            f"    {edge['run_id']}:{edge['step_index']} "
            f"{edge['method']} responsible={edge['responsible']}"
        )
    typer.echo("")


@session_app.command("chaos")
def session_chaos_cmd(
    session_id: str = typer.Argument(..., help="Session id to derive chaos schedules for"),
    seed: int = typer.Option(..., "--seed", help="Base seed for the derived schedules"),
    store: Path = typer.Option(  # noqa: B008
        Path(_DEFAULT_CONFIG.db_path), "--store", help="Path to store.db"
    ),
) -> None:
    """Derive (never replay-drive) per-tape chaos release orders and
    cross-sub-agent sibling completion orders for SESSION_ID -- an analysis
    surface only (see session_chaos.py's module docstring)."""
    import json

    from tracefork.session_chaos import session_chaos_release_orders, session_sibling_chaos_order

    db = _open_store_or_exit(store)
    try:
        try:
            db.get_session(session_id)
        except KeyError as exc:
            typer.echo(f"  {exc}")
            raise typer.Exit(1) from exc
        per_tape = session_chaos_release_orders(db, session_id, seed)
        sibling = session_sibling_chaos_order(db, session_id, seed)
    finally:
        db.close()

    typer.echo(
        json.dumps({"per_tape_release_orders": per_tape, "sibling_chaos_order": sibling}, indent=2)
    )


@session_app.command("serve")
def session_serve(
    session_id: str = typer.Argument(..., help="Session id to open the web UI to"),
    store: Path = typer.Option(  # noqa: B008
        Path(_DEFAULT_CONFIG.db_path), "--store", help="Path to store.db"
    ),
    port: int = typer.Option(7777, "--port", "-p", help="Port to listen on"),
) -> None:
    """Start the tracefork web UI server and print SESSION_ID's deep link.

    Exits 1 (never starting the server) if SESSION_ID is unknown.
    """
    import uvicorn

    from tracefork.server import app as fastapi_app
    from tracefork.server import init_store
    from tracefork.session_ops import session_deep_link_path

    db = _open_store_or_exit(store)
    try:
        db.get_session(session_id)
    except KeyError as exc:
        typer.echo(f"  {exc}")
        raise typer.Exit(1) from exc
    finally:
        db.close()

    init_store(str(store))
    deep_link = session_deep_link_path(session_id)
    typer.echo(f"\n  tracefork session serve → http://127.0.0.1:{port}{deep_link}")
    uvicorn.run(fastapi_app, host="127.0.0.1", port=port, workers=1, log_level="warning")


def _print_receipt(tape_path: Path, result: VerificationResult, tape: Tape) -> None:
    from tracefork.replay import DriftDoctor

    status = "PASS" if result.bit_exact else "FAIL"
    if result.forensic_only:
        status = (
            "FORENSIC ONLY (structure matched; message content was redacted, "
            "so a changed prompt cannot be detected)"
        )
    typer.echo("\n  tracefork — replay receipt")
    typer.echo(f"  {'─' * 40}")
    typer.echo(f"  tape            {tape_path.name}")
    typer.echo(f"  exchanges       {result.matched}/{result.total} matched")
    typer.echo(f"  fingerprint     {'match' if result.fingerprints_match else 'MISMATCH'}")
    typer.echo(f"  result          {status}")
    certificate = getattr(result, "certificate", None)
    if certificate is not None:
        typer.echo(f"  certificate     {certificate.strength.value}")
    if result.divergence:
        cause = DriftDoctor.classify(result.divergence)
        typer.echo(f"  drift cause     {cause.value}")
        typer.echo(f"  at exchange     #{result.divergence.step_index}")
    _print_trust_lines(tape)
    typer.echo("")


def _print_trust_lines(tape: Tape) -> None:
    """Print the two trust/provenance lines (`Tape.boundary`/`content_redacted`)
    shared by the replay/verify receipt and the `report` command's terminal
    echo — a forensic-only or content-redacted tape must
    not look identical to a verified one. Both fields are envelope metadata,
    never fed into `Tape.digest()` (see `tape.py`); this is a trust warning,
    not a pass/fail input.
    """
    typer.echo(f"  boundary        {tape.boundary}")
    typer.echo(f"  content_redacted {tape.content_redacted}")
