"""FastAPI server for tracefork live mode.

Serves the report HTML at / and the runs dashboard at /runs, plus JSON
endpoints (/api/runs, /api/run/{run_id}, /api/branch/{branch_id},
/api/branch/{run_id}/related, /api/session/{session_id}, /api/corpus), click-to-fork
POSTs (/api/run/{run_id}/fork and .../fork/estimate), an allowlist-confined
SSE checkpoint tail (/api/checkpoint/tail), and OTel back-link redirects
(/otel/{trace_id}[/{span_id}]). Single-worker (the `serve` CLI command runs
uvicorn with workers=1).
"""

from __future__ import annotations

import asyncio
import base64
import os
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, StreamingResponse
from pydantic import BaseModel

from .checkpoint import CheckpointPathNotAllowedError, resolve_confined_checkpoint_path
from .corpus import build_corpus_blame_index, corpus_report_to_dict, detect_regressions
from .cost_profile import compute_cost_profile, cost_profile_to_dict
from .fork import (
    BranchSpec,
    ForkEngine,
    MissingCredentialError,
    describe_api_error,
    find_api_error,
)
from .fork_allowlist import AgentNotAllowlistedError, estimate_single_fork_usd, resolve_agent_fn
from .interop import locate_span_step, locate_trace
from .live import tail_checkpoint
from .local_guard import LocalGuard
from .matcher import RequestMatcher
from .nondet import find_divergence
from .redact import shows_redaction
from .replay import ProvenanceMismatchError, matcher_for_tape
from .report import _runs_template_path, _tape_to_data, _template_path
from .store import ForkPointDriftError, TapeStore
from .tape import Tape

__all__ = [
    "app",
    "CONTENT_SECURITY_POLICY",
    "get_store",
    "init_store",
    "init_fork_allowlist",
    "init_checkpoint_dirs",
    "ForkEstimateRequest",
    "ForkRequest",
    "estimate_fork",
    "do_fork",
    "serve_ui",
    "serve_runs_page",
    "list_runs",
    "get_run",
    "get_branch",
    "get_branch_related",
    "otel_locate_trace",
    "otel_locate_span",
    "tail_checkpoint_endpoint",
    "get_session",
    "get_corpus",
]


# No CORS middleware: the UI is served same-origin by this app and uvicorn
# binds to 127.0.0.1 (see the `serve` CLI command), so cross-origin access is
# neither needed nor desirable. That alone does not stop DNS rebinding or a
# cross-site POST, so `LocalGuard` checks `Host` and `Origin` (see its module).
app = FastAPI(title="tracefork", docs_url=None, redoc_url=None)
app.add_middleware(LocalGuard, check_origin=True)

# ── Content-Security-Policy (tracefork-sis.42) ──────────────────────────────
#
# These pages render recorded, potentially third-party agent I/O -- an
# escaping miss (like the session_report.html attribute-breakout XSS,
# tracefork-sis.41) escalates from "one field renders wrong" to "arbitrary
# script reads the whole tape" without a CSP to contain it. No external
# origin is allowed anywhere (script/style/img/connect all scoped to
# 'self'/inline/data: only, matching this app's own same-origin, no-CORS
# design above). `'unsafe-inline'` on script/style is the one necessary
# exception -- every one of these reports is a single dependency-free HTML
# file with its app code AND its templated data payload as inline
# <script>/style="..." (see report.py's `_safe_json`), so there is no
# external file for a nonce/hash scheme to target; this is not a carve-out
# for anything beyond what the file's own architecture already requires.
# Identical, byte-for-byte, to the <meta http-equiv="Content-Security-
# Policy"> tag web/report.html / web/runs.html / web/session_report.html
# each carry for the static (no server) case -- this header is
# defense-in-depth for the LIVE-served case (a header can't be stripped by
# an early injection the way a <meta> tag theoretically could be, and takes
# effect before any HTML is even parsed).
CONTENT_SECURITY_POLICY = (
    "default-src 'none'; "
    "script-src 'unsafe-inline'; "
    "style-src 'unsafe-inline'; "
    "img-src 'self' data:; "
    "connect-src 'self'; "
    "base-uri 'none'; "
    "form-action 'none'; "
    "frame-ancestors 'none'"
)

_store: TapeStore | None = None


def get_store() -> TapeStore:
    if _store is None:
        raise RuntimeError("Store not initialized — call init_store() first")
    return _store


def init_store(db_path: str = "store.db") -> None:
    global _store
    if _store is not None:
        _store.close()
    _store = TapeStore(db_path)


# ── click-to-fork (tracefork-bge.36) ────────────────────────────────────────
#
# Nothing is fork-able through these endpoints unless the operator names it
# via `init_fork_allowlist` (wired from `cli.py`'s `serve --allow-fork-agent`
# flag) — an empty allowlist (the default) 403s every request.
_fork_allowlist: dict[str, str] = {}


def init_fork_allowlist(allowlist: dict[str, str]) -> None:
    global _fork_allowlist
    _fork_allowlist = dict(allowlist)


# ── checkpoint-tail path confinement (security fix) ─────────────────────────
#
# `GET /api/checkpoint/tail` reads whatever SQLite file `path` names — but
# `open_sqlite` runs `PRAGMA journal_mode=WAL` and `checkpoint.py`'s
# "read-only" helpers run `executescript(CREATE TABLE IF NOT EXISTS ...)`, so
# opening ANY file this way WRITES to it. An unauthenticated, CSRF-reachable
# GET must never be able to point that at an arbitrary third-party SQLite
# file. Nothing is tailable unless the operator names an allowed directory
# via `init_checkpoint_dirs` (wired from `cli.py`'s
# `serve --allow-checkpoint-dir` flag) — an empty allowlist (the default)
# 403s every request, the same opt-in-only posture `fork_allowlist.py`
# already establishes for the click-to-fork endpoints above.
_checkpoint_dirs: list[str] = []


def init_checkpoint_dirs(dirs: list[str]) -> None:
    global _checkpoint_dirs
    _checkpoint_dirs = list(dirs)


class ForkEstimateRequest(BaseModel):
    agent_name: str
    step: int
    mutated_response_b64: str


class ForkRequest(BaseModel):
    agent_name: str
    step: int
    mutated_response_b64: str
    confirm: bool = False
    mutation_desc: str = ""
    #: Per-fork spend cap in USD, checked against
    #: `fork_allowlist.estimate_single_fork_usd` before executing — the same
    #: 5.0 default `blame.py`/`tournament.py`'s `budget_usd` already uses.
    max_usd: float = 5.0


def _fork_input(tape: Tape, step: int, mutated_response_b64: str) -> bytes:
    """The decoded mutated response, or HTTP 400 for a step or encoding no fork
    could use."""
    n = len(tape.exchanges)
    if n == 0:
        raise HTTPException(status_code=400, detail="run has no exchanges to fork")
    if not 0 <= step < n:
        raise HTTPException(
            status_code=400,
            detail=f"step {step} is out of range; this run has steps 0 to {n - 1}",
        )
    try:
        # Whitespace is dropped first so line-wrapped base64 still decodes;
        # validate=True rejects what the default silently discards.
        return base64.b64decode("".join(mutated_response_b64.split()), validate=True)
    except ValueError:
        raise HTTPException(
            status_code=400, detail="mutated_response_b64 is not valid base64"
        ) from None


@app.post("/api/run/{run_id}/fork/estimate")
async def estimate_fork(run_id: str, body: ForkEstimateRequest) -> JSONResponse:
    """Price ONE targeted fork at `body.step` with no side effects (no fork
    executed, no branch persisted) — see `fork_allowlist.estimate_single_fork_usd`."""
    store = get_store()
    try:
        tape = store.load_tape(run_id)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"run {run_id!r} not found") from None
    try:
        resolve_agent_fn(body.agent_name, _fork_allowlist)
    except AgentNotAllowlistedError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from None
    _fork_input(tape, body.step, body.mutated_response_b64)
    est_usd = estimate_single_fork_usd(tape, body.step)
    return JSONResponse({"agent_name": body.agent_name, "step": body.step, "est_usd": est_usd})


def _fork_matcher(tape: Tape) -> RequestMatcher | None:
    """The matcher click-to-fork may use for `tape`, or HTTP 409."""
    if tape.content_redacted:
        raise HTTPException(
            status_code=409,
            detail="tape is content-redacted, so it cannot be forked",
        )
    try:
        matcher, assumed = matcher_for_tape(tape)
    except ProvenanceMismatchError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from None
    if assumed or (getattr(matcher, "redactor", None) is None and shows_redaction(tape)):
        raise HTTPException(
            status_code=409,
            detail=(
                "tape was recorded with a redactor (or shows the REDACTED placeholder), "
                "which click-to-fork cannot be told; "
                "fork it with `tracefork fork --matcher module:fn`"
            ),
        )
    return matcher


@app.post("/api/run/{run_id}/fork")
async def do_fork(run_id: str, body: ForkRequest) -> JSONResponse:
    """Execute a REAL fork (`fork.ForkEngine.fork`) and persist the branch —
    requires `body.confirm is True` (an explicit cost-confirmation gate,
    mirroring the report's UI-level "Confirm & Fork" step), an allowlisted
    `body.agent_name` (see `fork_allowlist.py`), and an estimated cost
    (`fork_allowlist.estimate_single_fork_usd`, the same single-fork
    estimator `/fork/estimate` exposes) at or under `body.max_usd` — checked
    BEFORE anything executes, so a rejected request persists no branch and
    spends nothing. 409 when the tape cannot be forked safely: it is
    content-redacted, its matcher cannot be resolved, it was recorded with a
    redactor (this endpoint cannot be told which, and a weaker one could persist
    secrets), or the agent diverges from it. 400 for an out-of-range step or
    invalid base64. A non-final step records a live, billed tail with the
    server's environment credential: 503 when there is none, 502 (error type and
    status only) when the API call fails. Runs the synchronous `ForkEngine.fork` call in a worker
    thread (`asyncio.to_thread`) rather than directly on this coroutine, so
    this single-worker server's one event loop — including its own SSE
    stream — doesn't freeze for the fork's duration."""
    store = get_store()
    try:
        tape = store.load_tape(run_id)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"run {run_id!r} not found") from None
    try:
        agent_fn = resolve_agent_fn(body.agent_name, _fork_allowlist)
    except AgentNotAllowlistedError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from None
    if not body.confirm:
        raise HTTPException(status_code=400, detail="confirm must be true to execute a real fork")
    mutated_response = _fork_input(tape, body.step, body.mutated_response_b64)

    est_usd = estimate_single_fork_usd(tape, body.step)
    if est_usd > body.max_usd:
        raise HTTPException(
            status_code=402,
            detail=(f"estimated fork cost ${est_usd:.4f} exceeds max_usd cap ${body.max_usd:.4f}"),
        )

    matcher = _fork_matcher(tape)
    spec = BranchSpec(
        divergence_step=body.step,
        mutated_response=mutated_response,
        mutation_desc=body.mutation_desc,
    )
    try:
        branch = await asyncio.to_thread(ForkEngine.fork, tape, spec, agent_fn, matcher=matcher)
    except Exception as exc:
        divergence = find_divergence(exc)
        if divergence is not None:
            raise HTTPException(status_code=409, detail=str(divergence)) from None
        if isinstance(exc, MissingCredentialError):
            raise HTTPException(status_code=503, detail=str(exc)) from None
        api_error = find_api_error(exc)
        if api_error is not None:
            raise HTTPException(
                status_code=502, detail=f"live tail failed: {describe_api_error(api_error)}"
            ) from None
        raise
    branch_id = store.save_branch(
        parent_run_id=run_id,
        divergence_step=body.step,
        delta_tape=branch.delta_tape,
        mutation_desc=body.mutation_desc,
        branch_digest=branch.branch_digest,
        parent_tape_digest=branch.parent_tape_digest,
        divergence_exchange_digest=branch.divergence_exchange_digest,
        intervened_steps=branch.intervened_steps,
        confinement_tier=branch.confinement_tier,
    )
    return JSONResponse(
        {
            "branch_id": branch_id,
            "parent_run_id": run_id,
            "divergence_step": body.step,
            "delta_exchanges": len(branch.delta_tape.exchanges),
            "mutation_desc": body.mutation_desc,
        }
    )


@app.get("/", response_class=HTMLResponse)
async def serve_ui() -> HTMLResponse:
    html = _template_path().read_text(encoding="utf-8")
    # Empty server URL → the UI fetches same-origin (works on any --port).
    inject = "\n<script>\nwindow.__TRACEFORK_SERVER_URL__ = '';\n</script>\n"
    html = html.replace("</head>", inject + "</head>", 1)
    return HTMLResponse(html, headers={"Content-Security-Policy": CONTENT_SECURITY_POLICY})


@app.get("/runs", response_class=HTMLResponse)
async def serve_runs_page() -> HTMLResponse:
    """Multi-run dashboard / run-picker page (tracefork-bge.67): a plain
    table over the already-existing `/api/runs` endpoint, linking each row
    to `/?run_id=<id>` (the query-param contract `report.html`'s `loadData`
    already reads). Same live-mode injection as `serve_ui`, so `runs.html`'s
    own boot logic can tell it's being served same-origin."""
    html = _runs_template_path().read_text(encoding="utf-8")
    inject = "\n<script>\nwindow.__TRACEFORK_SERVER_URL__ = '';\n</script>\n"
    html = html.replace("</head>", inject + "</head>", 1)
    return HTMLResponse(html, headers={"Content-Security-Policy": CONTENT_SECURITY_POLICY})


@app.get("/api/runs")
async def list_runs() -> JSONResponse:
    store = get_store()
    return JSONResponse(store.list_runs())


@app.get("/api/corpus")
async def get_corpus() -> JSONResponse:
    """Corpus-wide blame/Shapley index plus z-score regression flags for both
    methods, over what `tracefork blame` already persisted. Read-only."""
    store = get_store()
    z_threshold, min_history = 2.0, 3
    index = build_corpus_blame_index(store, top_n=20)
    flags = [
        flag
        for method in ("blame", "shapley")
        for flag in detect_regressions(
            store, method=method, z_threshold=z_threshold, min_history=min_history
        )
    ]
    flags.sort(key=lambda f: abs(f.z_score), reverse=True)
    data = corpus_report_to_dict(index, flags)
    data["z_threshold"] = z_threshold
    data["min_history"] = min_history
    return JSONResponse(data)


@app.get("/api/run/{run_id}")
async def get_run(run_id: str) -> JSONResponse:
    store = get_store()
    try:
        tape = store.load_tape(run_id)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"run {run_id!r} not found") from None
    data = _tape_to_data(tape)
    data["run_id"] = run_id
    # Additive: the run's saved branches (tracefork-bge.15's fork-tree panel
    # data) — `list_branches` is the no-`delta_tape`-fetch summary shape, so
    # this costs no extra `load_branch` round trips. Existing `/api/run`
    # consumers that ignore the new key are unaffected.
    data["branches"] = store.list_branches(run_id)
    # Additive: deeper fork-of-fork rows, so the fork tree draws every level.
    data["nested_branches"] = store.nested_branches(run_id)
    # Additive: the run's persisted causal edges (blame + Shapley results
    # `tracefork blame` already saved via `save_blame_report`/
    # `save_shapley_report`) — drives the fork-tree panel's causal heatmap
    # overlay (tracefork-bge.35). Existing `/api/run` consumers that ignore
    # the new key are unaffected.
    data["causal_edges"] = store.causal_edges_for_run(run_id)
    # Additive: step_index-keyed blame/shapley dicts derived from the
    # `causal_edges` rows just fetched above — zero extra store round trips.
    # Mirrors `cli.py`'s `report` command's `blame_dict`/`shapley_dict` shape
    # (`{step_index: row}`), except built from the persisted `causal_edges`
    # row shape directly rather than a `--blame-report`/`--shapley-report`
    # JSON file (this endpoint has no such file to read); `report.py`'s
    # `_tape_to_data`/`generate_report` docstrings already document that the
    # `causal_edges` row shape is an accepted `shapley` input. `{}` (falsy)
    # when a run has no rows for that method, same neutral empty-state
    # pattern every other key here already uses.
    data["blame"] = {e["step_index"]: e for e in data["causal_edges"] if e.get("method") == "blame"}
    data["shapley"] = {
        e["step_index"]: e for e in data["causal_edges"] if e.get("method") == "shapley"
    }
    # Additive: per-model/per-tool cost dashboard (tracefork-bge.52), same
    # one-line pattern as the `branches`/`causal_edges` lines above.
    data["cost_profile"] = cost_profile_to_dict(compute_cost_profile(tape))
    # Additive: external-anchor vocabulary (tracefork-bge.70) — responsible
    # blame edges reachable via fork-promotion lineage, possibly from other
    # run_ids. `data["run_id"]` is already set above.
    data["causal_closure"] = store.causal_closure(run_id)
    # Additive: branch_id -> full delta-tape report data — the exact shape
    # `GET /api/branch/{id}` already returns, baked in here too so a
    # fork-tree click needs no extra round trip. Mirrors `cli.py`'s `report`
    # command's run_id path verbatim, including its `ForkPointDriftError`
    # handling: a branch whose cited fork point has drifted since it was
    # forked renders an explicit `{"error": "fork_point_drift"}` marker
    # instead of aborting this whole response.
    branch_details: dict[str, dict[str, Any]] = {}
    for b in data["branches"]:
        bid = b["branch_id"]
        try:
            branch = store.load_branch(bid)
        except ForkPointDriftError as exc:
            branch_details[bid] = {"error": "fork_point_drift", "detail": str(exc)}
            continue
        branch_details[bid] = {
            **_tape_to_data(branch["delta_tape"]),
            "divergence_step": branch["divergence_step"],
            "mutation_desc": branch["mutation_desc"],
            "branch_digest": branch["branch_digest"],
            "parent_run_id": branch["parent_run_id"],
        }
    data["branch_details"] = branch_details
    # `data["replay"]` deliberately stays the `{}` empty state `_tape_to_data`
    # already defaults to: a replay receipt needs live re-execution of the
    # recording agent (`ReplayVerifier(tape, agent_fn).verify()`), which this
    # read-only GET must never trigger implicitly — the same documented scope
    # limit `cli.py`'s `report` command has by default (it only computes one
    # when `--agent` is explicitly passed).
    return JSONResponse(data)


@app.get("/api/branch/{branch_id}")
async def get_branch(branch_id: str) -> JSONResponse:
    store = get_store()
    try:
        branch = store.load_branch(branch_id)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"branch {branch_id!r} not found") from None
    except ForkPointDriftError as exc:
        # The cited fork point has drifted since the branch was made (see
        # store.py's load_branch docstring) — a hard, citable conflict, not a
        # missing resource or an unhandled 500.
        raise HTTPException(status_code=409, detail=str(exc)) from None
    data = _tape_to_data(branch["delta_tape"])
    data["branch_id"] = branch_id
    data["parent_run_id"] = branch["parent_run_id"]
    data["divergence_step"] = branch["divergence_step"]
    data["mutation_desc"] = branch["mutation_desc"]
    data["branch_digest"] = branch["branch_digest"]
    return JSONResponse(data)


@app.get("/api/branch/{run_id}/related")
async def get_branch_related(run_id: str) -> JSONResponse:
    """Branch DAG relationship queries for RUN_ID -- descendants, ancestors,
    siblings. No 404: the store methods themselves return empty lists for an
    unknown/root/leaf id rather than raising, so this always returns 200."""
    store = get_store()
    return JSONResponse(
        {
            "run_id": run_id,
            "descendants": store.branch_descendants(run_id),
            "ancestors": store.branch_ancestors(run_id),
            "siblings": store.branch_siblings(run_id),
        }
    )


@app.get("/otel/{trace_id}")
async def otel_locate_trace(trace_id: str) -> RedirectResponse:
    """OTel exemplar back-link (tracefork-bge.53): redirect a
    `build_otel_trace`-exported `trace_id` to the report view for the run it
    was derived from. Localhost-only by construction — this app only ever
    binds 127.0.0.1 with no CORS middleware (see the module docstring)."""
    store = get_store()
    run_id = locate_trace(store, trace_id)
    if run_id is None:
        raise HTTPException(status_code=404, detail=f"trace_id {trace_id!r} not found")
    return RedirectResponse(url=f"/?run_id={run_id}")


@app.get("/otel/{trace_id}/{span_id}")
async def otel_locate_span(trace_id: str, span_id: str) -> RedirectResponse:
    """Same as `otel_locate_trace`, additionally resolving `span_id` to its
    exchange step so the report auto-selects it. A `span_id` that doesn't
    resolve to any exchange (e.g. the trace's own root span) redirects to
    the run with no `step` param, same as `otel_locate_trace`."""
    store = get_store()
    run_id = locate_trace(store, trace_id)
    if run_id is None:
        raise HTTPException(status_code=404, detail=f"trace_id {trace_id!r} not found")
    tape = store.load_tape(run_id)
    step = locate_span_step(tape, trace_id, span_id)
    url = f"/?run_id={run_id}" + (f"&step={step}" if step is not None else "")
    return RedirectResponse(url=url)


@app.get("/api/checkpoint/tail")
async def tail_checkpoint_endpoint(
    path: str, since_seq: int = 0, poll_interval: float = 0.25, max_polls: int | None = None
) -> StreamingResponse:
    """Live-tail SSE endpoint (tracefork-bge.61) over a
    `checkpoint.CheckpointWriter`-backed recording at `path`. Read-only —
    never controls the writer's own process (see `live.py`'s module
    docstring for the interactive-breakpoint scope note). `path` must
    resolve inside an operator-allowlisted directory (see
    `init_checkpoint_dirs` above) — 403 otherwise, checked BEFORE any
    `os.path.exists`/`open_sqlite` call ever touches the raw, untrusted
    path."""
    try:
        real_path = resolve_confined_checkpoint_path(path, _checkpoint_dirs)
    except CheckpointPathNotAllowedError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from None
    # isfile, not exists: an allowlisted directory passes confinement itself.
    if not os.path.isfile(real_path):
        raise HTTPException(status_code=404, detail=f"no checkpoint file at {path!r}")
    return StreamingResponse(
        tail_checkpoint(
            real_path, since_seq=since_seq, poll_interval=poll_interval, max_polls=max_polls
        ),
        media_type="text/event-stream",
    )


@app.get("/api/session/{session_id}")
async def get_session(session_id: str) -> JSONResponse:
    """A session's root run_id/created_at plus the run_ids of every tape
    reachable via its spawn edges (`TapeStore.session_tapes`'s BFS) — out of scope for
    report.html's UI itself (see store.py's module docstring), an
    additive JSON surface for a future/external consumer of the
    orchestration graph."""
    store = get_store()
    try:
        session = store.get_session(session_id)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"session {session_id!r} not found") from None
    session["tapes"] = store.session_tapes(session_id)
    return JSONResponse(session)
