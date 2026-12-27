# CLAUDE.md

This file guides Claude Code when working in the `tracefork` repository.

## What this is

`tracefork` is a time-travel debugger for AI agents: record an agent run to a
content-addressed **tape**, replay it **bit-exact for $0** (hash-verified), fork any
step, and measure causal blame with confidence intervals — the instrument itself
validated against runs with injected, known root-cause faults.

**Current state: v1 built.** All five product pillars work offline and are tested
(3313 tests, $0): streaming-capable record/replay with drift detection, the three-phase
fork engine, the causal blame engine with Wilson CIs and a budget governor, the
single-file web report/UI, and the fault-injection self-validation suite (5 fault
classes at 1.00 top-1 precision, plus a longer competing-fault fixture that measures
whether the coalition/temporal-Shapley engine discriminates *several* simultaneously
planted causes — `tracefork bench`; see README → Validation scope for exactly what each
number does and doesn't claim). `src/tracefork_spike/` keeps the original Spike 0 that
de-risked the load-bearing assumption (bit-exact, no-key replay within a declared
determinism boundary). Design/feature list: `../ideas/2026-06-11-tracefork-features.md`;
spike finding: `SPIKE0.md`.

## Commands

Python is **3.12 via uv**. The tests, the spike, `validate`, the demo, and
record/replay are offline and $0 — **no `ANTHROPIC_API_KEY`, no network**, as is a fork at the
last step. A fork before the last step, `blame` and `tournament` against a *real* run hit the
live API with the user's credentials (budget-checked). Always prefix `uv run`.

```bash
uv sync --extra dev                  # install (anthropic, zstandard, typer, fastapi, uvicorn + pytest)
uv run pytest -q                     # full offline suite (3313 tests)
uv run pytest tests/test_faults.py::test_validation_runner_fingers_fault_step -q   # one test
uv run tracefork validate            # self-validation: blame vs injected, known faults
uv run tracefork validate --check    # regression-gate vs experiments/validation_report_committed.json
uv run tracefork bench                # long-tape competing-fault discrimination benchmark
uv run python examples/demo_report.py   # write examples/demo_report.html (the README screenshot)
uv run python -m tracefork_spike     # the original Spike 0 bit-exact replay receipt
uv run tracefork --help              # replay, verify, fork, coalition-fork, converge, conflicts, diff,
                                      # report, receipt, release-receipt, settlement-diff, serve, blame, tournament,
                                      # validate, bench, proxy, export, ingest, prune, coverage,
                                      # corpus-blame, locate, query, bundle-export, bundle-import, eval run/propose;
                                      # sub-apps: `branch` (descendants/ancestors/siblings) and
                                      # `session` (create/spawn/show/cost/divergence/cross-blame/chaos/
                                      # record/replay/fork/blame/serve/board)
uv run tracefork replay --check experiments/replay_fixtures   # replay-as-regression gate
bash scripts/e2e.sh                  # single-receipt gate: sync, ruff check+format, mypy, README link check, tests+coverage,
                                      # test-count claims vs junit.xml, executed-evidence check, validate --check,
                                      # replay --check, bench, build+twine, wheel smoke, one PASS banner
bash scripts/mutation.sh             # mutation pass (slow; nightly mutation.yml). Survivors exit 0; a broken
                                      # tool or a run that tests no mutant exits non-zero. Bounded run:
                                      # bash scripts/mutation.sh --max-children 2 'tracefork.matcher.*'
```

## Architecture (the parts that span files)

The spine is a **record/replay seam at the Anthropic SDK's httpx boundary**, plus a
**nondeterminism-virtualization seam** the agent reads time/ids through. Bit-exactness
is the contract between them.

The product lives in `src/tracefork/`:

- `nondet.py` — `NondetSource` is the *only* way the agent gets time/ids/random/env/file
  draws (`now_iso`/`new_uuid_hex`/`random_float`/`get_env`/`read_file`). `RecordingNondet`
  draws real values and logs them; `ReplayNondet` serves them back in order; `DriftingNondet`
  is the negative control (fresh values → forced divergence). `random_float()` logs the exact
  `float.hex()` string (lossless round-trip, no float-formatting dust) and, like `now_iso()`,
  is additive/opt-in — an agent must be handed the active `NondetSource` explicitly; nothing
  patches `random` globally the way `Recorder` patches `uuid.uuid4`. `UuidPatch` (re-exported
  by `adapters/`) is that one patch; for a source with `sdk_ids_excluded` it leaves the SDK's
  `_idempotency_key` uuid real and unrecorded (a header, never matched or stored), so the log
  holds only the agent's draws. `replay_nondet(draws, provenance)` sets the flag from the
  tape's `sdk_ids_excluded` marker; unmarked (older) tapes keep the mixed log and its in-step
  consumption, and cannot be read directly with `ReplayNondet`. A tape that never logged
  uuids (`covers_uuids` false: no marker, no uuid draw, not `Recorder`'s) is replayed by the
  adapters with `uuid4` left real. `UuidPatch(packages=)` also rebinds a module-level
  `from uuid import uuid4` under those packages, and restores safely out of order. `get_env(name,
  default=None)` logs a NUL-joined `"{flag}\0{name}\0{value}"` string so an unset variable
  round-trips distinctly from `""` and `ReplayNondet.get_env` can assert the replayed call
  names the SAME variable the tape recorded. `read_file(path)` opens without
  blocking and checks the descriptor: a FIFO, device or socket raises
  `ReadFileNotRegularError`; over `max_read_file_bytes` (`DEFAULT_MAX_READ_FILE_BYTES`, 256
  KiB) raises `ReadFileTooLargeError`, with the read itself bounded to one byte past the cap;
  neither appends a draw. A non-UTF-8 env name or value is stored as `"2\0"` + JSON; UTF-8
  env draws are unchanged. It then logs a JSON envelope
  (`path`/`size`/`sha256`/`content_b64`) so `ReplayNondet.read_file` can assert the same path
  and return the exact bytes with zero filesystem access on replay. Both `get_env` and
  `read_file` route the bytes about to be STORED (never what's handed back to the live
  caller) through an optional `redact_fn: Callable[[bytes], bytes] | None` constructor
  parameter — `recorder.py` wires `redact_fn=redactor.apply_request` when a `Redactor`
  (`redact.py`) is in use, `None` otherwise (byte-identical to before). `nondet.py` stays a
  zero-internal-import leaf module (it takes a plain `Callable`, not `redact.py`'s
  `Redactor` type) — the same non-httpx-redaction pattern `tools.py` already established. A
  redacted draw still replays deterministically (no redaction step on replay) but replays
  AS the placeholder, never the live secret. The size cap remains the pre-redaction
  mitigating control (it gates on the real file size before any redaction runs).
  `find_divergence()` unwraps a
  `DivergenceError` from the `APIConnectionError` the SDK wraps transport exceptions in —
  **keep this; without it a real divergence looks like a network blip.**
  `takes_nondet`/`run_with_nondet` are the one way an agent is handed its draws (replay, fork,
  eval). `BranchNondet` is the re-run source that leaves the recording: recorded draws until
  `diverged()` (over-draw or a different kind/env name/path raises `DivergenceError`,
  under-draw is undetectable), then fresh recorded ones; a rebase first reuses the old
  branch's. Forks run in server worker threads, so their `UuidPatch` is `scoped=True` (a
  `ContextVar`; raw `threading.Thread`s see the real `uuid4`); replay stays unscoped.
- `boundary_guard.py` — `BoundaryGuard`, an **opt-in** (default off) record-mode guard:
  hard-errors on `threading.Thread.start`/`subprocess.Popen` (crossing the single-process
  boundary) and direct `random.random`/`time.monotonic`/`time.sleep` (bypassing
  `NondetSource`) instead of letting the tape fail replay later, mysteriously. Deliberately
  does **not** guard `datetime.datetime.now()` (same immutable-C-type reason `recorder.py`
  doesn't patch it) or `time.time()` (httpx's cookie-jar machinery calls it on every
  response — guarding it would false-positive on every exchange). Pre-warms the Anthropic
  SDK's `platform_headers()` `lru_cache` on `__enter__` so its one internal
  `subprocess.Popen` call (uncached platform detection) doesn't trip the guard on the first
  real API call. Wired into `Recorder`/`AsyncRecorder` via `boundary_guard=` (tri-state:
  explicit wins over `TraceforkConfig.boundary_guard`, both default `False`). A second,
  independently opt-in `confinement: ConfinementSpec | None = None` parameter
  limits filesystem changes to `writable_roots` (reads always allowed) and egress to
  `allowed_hosts` for the guard's active window. The seam is a `sys.addaudithook` hook,
  not patched names, so `pathlib`, `io.open`, `os.open`, captured references,
  remove/rename/mkdir/link/truncate/chmod (by path or descriptor), AF_UNIX `bind` and
  `sqlite3.connect` are all covered, reverse lookups are checked, and launching a process
  raises. The hook cannot be removed: it is installed once, only on the first confined
  entry, is inert with no active confinement, and entry fails closed if an earlier hook
  vetoes it. What the hook cannot see is patched and restored on exit:
  `socket.socket.connect`, `os.open` (the audit event omits `dir_fd`), `socket.getaddrinfo`
  (a declared name permits only the addresses the resolver returned for it),
  `sqlite3.connect` (the event omits `uri`), `_posixsubprocess.fork_exec`
  (`multiprocessing` 'spawn'/'forkserver' raise no event), subinterpreter create/run
  functions and `sys.dont_write_bytecode`;
  `confinement=None` (the default) installs and patches none of this.
  Every patched function (the guard's own thread/process/random/clock ones too) calls the
  original once nothing is active, so a module that kept one (`from time import sleep`)
  is not guarded after exit.
  `ConfinementViolationError` subclasses `BoundaryViolationError`.
  Capabilities are declared as data (`ConfinementSpec`, a frozen dataclass) and verified
  independently at this boundary rather than derived from the agent's own tool-call
  args (the confused-deputy hole). It is not an OS sandbox (`ctypes`, C extensions,
  `mkfifo`/`mknod`, SQLite `ATTACH`/`VACUUM INTO`, writes through earlier-opened
  descriptors, earlier-started workers and DNS trust are outside it; see the module
  docstring) — for kernel-enforced confinement of a fork see
  `sandbox.py` below.
  `ForkEngine.fork()`/`fork_coalition()` (`fork.py`) take a matching `confinement=`
  kwarg that forces the guard active for the re-executed agent even when
  `boundary_guard=False`, confining a fork's tail-record phase to a declared
  writable/network surface. Since tracefork-bge.72, `ConfinementViolationError` additionally
  sets optional structured keyword attributes at both its raise sites (`_Confinement._deny_write`/
  `_Confinement._deny_host`) — `violation_kind` (`"write"`/`"connect"`), `attempted`, and
  whichever of `declared_writable_roots`/`declared_allowed_hosts` applies — so
  `confinement_diagnostics.py` can build a typed diagnostic straight off the exception
  rather than parsing `str(error)`; all default to `None`, so the pre-bge.72
  single-message-arg shape and every existing `match=`-based test still passes.
- `confinement_diagnostics.py` — `ConfinementDiagnostic`/`diagnose_confinement(error)` turn an
  already-raised `ConfinementViolationError` into a typed, JSON-safe explanation, reading the
  exception's own structured attributes above (never re-parsing `str(error)`).
  `confinement_diagnostic_to_dict()` is the CLI/web JSON view. Read-only: builds nothing new,
  changes no raise site. `cli.py`'s `fork`/`coalition-fork` commands catch
  `ConfinementViolationError` and print this diagnostic before exiting 1.
- `sandbox.py` / `_sandbox_child.py` / `sandbox_policy.py` — the opt-in OS sandbox tier for
  fork re-execution (`ForkEngine.fork(..., sandbox=SandboxOptions())`, `fork`/
  `coalition-fork`/`session fork --sandbox`; `rebase`, blame, tournament, eval and the server
  do not use it). The agent runs in a child (`python -I -S -B _sandbox_child.py`) under macOS
  Seatbelt or Linux Landlock (ABI 3+) plus a seccomp **denylist** (x86_64/aarch64; syscalls
  newer than `_LAST_SYSCALL` get `ENOSYS`; capabilities are dropped), with no network and no
  credentials, and proves a forbidden read and socket are refused before importing the agent.
  An unavailable or unengaged backend raises; it never runs the agent in-process. The child
  is hostile: the parent parses bounded, exact-shape frames (never pickle). `_sandbox_child.py`
  is stdlib-only until confined. **What the parent sends** (`sandbox_policy.RequestPolicy`,
  wrapped round the fork transport's tail only): `POST` to the Messages endpoints on the real
  client's base URL, the body parsed and re-serialized, and no server-side tool, MCP server,
  provider-fetched URL, file id or unrecognised body key that the parent tape's requests did
  not use (`allow_server_side`); `anthropic-beta` only from `allowed_betas` (a tape records no
  headers); `_LiveTail` also enforces `allowed_hosts`. The prompt text itself still reaches
  the provider. **Writable roots** (`check_writable_root`) must be empty directories of
  the user's own, away from the project and anything run or imported: a fixed rule, because a
  list of dangerous file kinds is never complete. The CLI lists what was left there. **Draws**: the child builds the same
  `BranchNondet` an in-process fork does and reports fresh draws in its `done` frame, which
  the parent validates (`nondet.check_draw`) and redacts; a recorded env/file draw the child
  could not make itself (`pass_env`, readable roots) refuses the fork. The agent also runs
  under `BoundaryGuard`. The child dies with its parent (`PR_SET_PDEATHSIG` on Linux; on
  macOS a watcher thread that hostile code can defeat). Bypass attacks, each with an
  unsandboxed control, are in `tests/sandbox_attacks.py`; `tests/sandbox_hostile.py` is the
  stand-in hostile child.
- `transport.py` — `TraceforkTransport` (sync) + `AsyncTraceforkTransport` (async) are the
  capture seam, streaming-SSE capable (buffer via `.read()`/`.aread()`). Record mode tees
  request+response bytes into the tape; replay mode serves recorded bytes and
  sha256-asserts each request body matches (the divergence detector). A replay transport
  has **no inner transport**, so any unrecorded request is a hard error. **Async
  concurrency:** the async transport records the completion order of concurrent fan-out
  (`asyncio.gather`/`TaskGroup`) — appending exchanges at completion and logging each
  fully-overlapping batch to `tape.async_batches` — and on replay **correlates each request
  to its recorded exchange by fingerprint (not positional arrival) and releases responses in
  the recorded completion order** via an ordered gate, so a fan-out agent replays bit-exact.
  Identical requests share a fingerprint and are told apart by recorded ARRIVAL order
  (`tape.arrival_order`, via `fingerprint_queues`, shared with `proxy.py`). That assumes they
  reach the transport in the same order at replay, so warm a replay `AsyncAnthropic` with
  `boundary_guard.warm_anthropic_async_client_platform` (`AsyncRecorder` warms its own). A
  pre-v8 tape keeps completion order and warns (`UserWarning`) when a recorded batch is
  ambiguous; partial overlaps on such a tape cannot be detected.
  A strictly-sequential async run never waits at the gate → byte-identical to before; the
  sync transport is untouched (stays positional). `chaos_release_order(tape, seed)` derives a
  seeded, physically-possible reordering of a recorded schedule (chaos-mode replay) for
  race/ordering-bug analysis; **do NOT** add awaits/ordering to the sequential or sync path.
  A keyword-only `on_exchange` hook (opt-in, default `None`) fires once, immediately
  after `tape.append_exchange`, in the record branch (and the sync-only `new_episodes` mode's
  beyond-the-tape recording branch) — the crash-safe-checkpoint
  seam (see `checkpoint.py`); never fired on strict replay or the async ordered-release/chaos path.
- `tape.py` — `Tape` is content-addressed (sha256 blobs) + an ordered event log,
  persistable to SQLite, with a hash-chain `digest()` fingerprint. `to_bytes`/`from_bytes`
  emit a **versioned envelope** (`TAPE_MAGIC` + uint16 version, then a zstd + content-
  addressed binary container — no base64); `from_bytes` dispatches on the version through a
  read-time upcaster chain and still loads legacy header-less JSON blobs as v1. The version
  header is envelope metadata, **not** part of `digest()`, so the hash chain is byte-stable
  across format versions. **v4** adds the `async_batches` concurrency-batch log (recorded
  completion order of fully-overlapping fan-out); like `boundary`/`agent_name` it is
  persisted but **never** fed into `digest()` (the completion order is already fingerprinted
  by the `exchanges` list ordering), so every existing and every sequential/sync tape's
  digest is byte-identical and v1/v2/v3 tapes upcast to an empty batch log. **v5** adds `provenance`
  (matcher_name/boundary_guard/nondet_mode, populated by
  `Recorder`/`AsyncRecorder`); like `async_batches` it is metadata only,
  **never** fed into `digest()`, and v1-v4 tapes upcast to `provenance={}`
  — see `replay.py`'s opt-in `ProvenanceMismatchError` check. **v6** adds `request_urls`
  (parallel-indexed to `exchanges`: the URL captured at each exchange's real capture seam in
  `transport.py`/`bedrock_transport.py`) so a provider whose model id lives in the URL path
  rather than the body (Gemini/Bedrock) can still be resolved, via `providers/*.detect_model`'s
  `request_url` fallback and its downstream consumers (`blame.py`'s `_detect_model`,
  `interop.py`); like `async_batches`/`provenance` it is metadata only, **never** fed into
  `digest()`, so every tape's digest is unchanged and a pre-v6 tape upcasts to
  `[""] * len(exchanges)`. **v7** adds
  `response_status`/`response_content_type` (parallel-indexed to `exchanges`: the real HTTP
  status and content-type captured at each exchange's capture seam, so a recorded non-2xx
  response replays with the SAME status instead of a hard-coded 200/`application/json`); same
  metadata-only discipline, **never** fed into `digest()`, and pre-v7 tapes upcast to
  `[200] * len(exchanges)` / `["application/json"] * len(exchanges)`. **v8** adds `arrival_order` (parallel-indexed to `exchanges`: each
  request's arrival ordinal at the async transport or record proxy, `None` when unknown);
  metadata only, **never** fed into `digest()`, and pre-v8 tapes upcast to `[None]`. **v9** (current, `constants.TAPE_FORMAT_VERSION`)
  adds `request_methods` (`""` = unknown) and `response_headers` (allowlisted non-secret
  headers a replay serves back, today Bedrock's `x-amzn-errortype`); both metadata only,
  never fed into `digest()`. `append_to_file(path, start)` adds only the new exchanges to an
  existing tape file in one transaction and raises `TapeChangedError`, writing nothing, if
  the file holds anything else. It's a JSON
  header + zstd blobs, **not pickle** — no
  arbitrary-code-execution risk. `open_sqlite()` is the one hardened connection factory
  (WAL, `synchronous=NORMAL`, `busy_timeout`, `foreign_keys=ON`); writers take `BEGIN
  IMMEDIATE`. `store.py` reuses it and serializes its write fan-out with a lock.
  `append_exchange` stores every request URL through `bare_url` (no userinfo, query or
  fragment); capture seams pass it through `redact.stored_url` first, which also runs the
  redactor's `request_filters` (`Redactor.apply_url`) for secrets in the path. Tapes
  recorded earlier are not rewritten. Every decoder and `Tape.load` check each blob against its sha256 key
  (`CorruptTapeError`, a `ValueError`; other decode failures of stored bytes raise it too,
  `sqlite3` errors stay raw). The check catches damage, not someone who recomputes hashes,
  and does not cover draws, order or metadata. `save` replaces the tables inside one
  transaction and `load` reads one snapshot, so a failed save keeps the old tape. zstd
  contexts are per thread (a shared one crashes the interpreter).
- `tapequery.py` — `state_at(tape, n)`/`slice(tape, start, end)`: read-only views over
  `Tape.exchanges` only (not `tool_exchanges`/`async_batches`/`draws` — an honest, documented
  scope boundary, mirroring `checkpoint.py`'s precedent), decoding each exchange's
  request/response via `divergence.py`'s existing `_json_or_b64`. `state_at` folds exchanges
  `[0..n]` inclusive into a frozen `TapeState` (raises on an out-of-range `n`); `slice`
  returns the half-open `[start, end)` range as `ExchangeView` tuples (clamps out-of-range
  bounds like list-slicing, but raises on `start > end`). No new decode logic, no
  `digest()`/`to_bytes()` interaction, no CLI wiring yet.
- `pricing.py` — the offline rate snapshot (`get_rates`/`get_cache_rates`) and
  `parse_usage(response_bytes) -> RecordedUsage`, which never raises, reads only the usage
  objects (never message content) from a JSON body, JSON array, SSE stream or AWS event
  stream, and leaves a count `None` when the response never reported it.
  `parse_response_model` reads the model the same way.
- `providers/` — the `ProviderAdapter` protocol (`detect_model`/`parse_response`/build
  helpers) plus `AnthropicAdapter`/`OpenAIAdapter`/`GeminiAdapter`/`BedrockAdapter`,
  registered via `register_adapter`/`get_adapter`/`registered_providers`. `detect_model
  (request_bytes, request_url=None)` gained an optional `request_url` fallback: Anthropic/
  OpenAI ignore it (their body already carries a real `model` field); `GeminiAdapter`/
  `BedrockAdapter` parse the model id out of the URL path (`models/{id}:generateContent`,
  `/model/{id}/invoke`) when the body has none — sourced from `tape.py`'s new
  `request_urls[i]` (v6). A new `ProviderCapabilities` registry (`register_capabilities`/
  `get_capabilities`/`registered_capabilities` — a plain dict like the adapter registry,
  since nothing here needs third-party discovery) advertises `model_detectable`/
  `converse_response` per provider as advisory metadata, deliberately NOT part of the
  `ProviderAdapter` Protocol itself; an unregistered name gets a conservative all-`False`
  default rather than a `KeyError`. `detect.py`'s `detect_provider(request_bytes,
  response_bytes, request_url=None)` names one exchange's provider from the URL path,
  Bedrock markers, response shape, request shape, then plugin adapters (`None` if nothing
  matches; never raises) — a free function so the Protocol need not change.
  `blame.py`'s `_detect_model` falls through every OTHER
  registered adapter (each tried with its exchange's `request_url`) when the default
  (Anthropic) adapter finds nothing on any exchange, so a Bedrock/Gemini tape auto-resolves
  its real model instead of silently defaulting to Sonnet pricing.
- `recorder.py` — `Recorder` context manager wraps a real `anthropic.Anthropic` at its
  `_client._transport` seam (via `client.copy(http_client=...)`, so base_url / auth_token /
  default headers are preserved). Patches `uuid.uuid4` globally (`UuidPatch`), marks the tape
  `sdk_ids_excluded`, and exposes its `NondetSource` as `rec.nondet`; **does not** patch
  `datetime.datetime` (immutable C type in 3.12+, and a subclass breaks the SDK's pydantic
  schema builder) — agents needing deterministic clocks/random take `rec.nondet`. The `with`
  block should hold only the agent: draws made outside it will not line up on replay.
  Optionally wraps the recording window in a `BoundaryGuard` (see `boundary_guard.py`).
  An opt-in `checkpoint_path=` wires a `CheckpointWriter` (see `checkpoint.py`) into
  the transport's `on_exchange` hook so each exchange is durably committed as it
  happens, and calls `finalize(tape)` on a clean `__exit__`/`__aexit__` only —
  default `None` is byte-identical to before this flag existed.
- `basis.py` — `RecordBasis` (`tracefork_version`/`git_sha`) is the "what build recorded this
  tape?" witness, layered onto `Tape.provenance` exactly like `matcher_name`/
  `boundary_guard`/`nondet_mode` — two more optional string keys, never fed into `digest()`.
  `current_basis()` captures the running package version (`importlib.metadata`) and a
  best-effort `git rev-parse HEAD` (swallowing every failure to `""`). `Recorder`/
  `AsyncRecorder`'s opt-in `record_basis=True` writes it via `basis_to_provenance_keys`;
  `cli.py`'s `replay`/`fork`/`coalition-fork` commands read it back via
  `basis_from_provenance` and print a non-fatal `format_basis_drift_warning` when the
  replaying build differs from the recording one — diagnostic context, never a hard error or
  an exit-code change, distinct in kind from `replay.py`'s `ProvenanceMismatchError`.
- `checkpoint.py` — `CheckpointWriter`/`recover_checkpoint`: opt-in crash-safe
  incremental recording. Each recorded exchange is committed to a local SQLite
  file with its own `BEGIN IMMEDIATE`/`COMMIT` (reusing `tape.open_sqlite`) the
  instant it happens, so a crash before `tape.save()` loses at most the exchange
  in flight, never the already-recorded prefix. `recover_checkpoint(path)` returns
  `(tape, was_finalized)`: a mid-crash recovery is an honest linear prefix with
  `was_finalized=False`; a clean `finalize(tape)` writes the complete tape (draws
  included) in `Tape.save`'s layout and flips `was_finalized=True`, in one transaction.
  A path holds one run: an unfinished recording with exchanges is refused
  (`CheckpointInUseError`), a finalized or empty one is reset (its finished tape tables stay
  until the new run finalizes), and a writer superseded on the same path raises on its next
  write (a `writer` token in `checkpoint_meta`). Scoped to exchanges
  only, not draws — a narrower-than-ideal but honest, documented boundary. The tape's
  `provenance` and `content_redacted` are persisted by `mark_tape` (the transports call it
  before the hook when `on_exchange` is a writer's bound method; a wrapping lambda loses
  them), so recovery keeps the redaction marker. `mark_tape` also carries each exchange's
  arrival ordinal into a nullable `arrival` column (added to older files by
  `_ensure_schema`, as are `request_method`/`request_url`), so a recovered async fan-out
  keeps its pairing. Wired
  into `transport.py`'s record branch via a keyword-only `on_exchange` hook (never
  fired on replay or the async ordered-release/chaos path) and into
  `Recorder`/`AsyncRecorder` via `checkpoint_path=`.
- `production.py` — EXPERIMENTAL (not in `__all__`) opt-in, fail-open production recorder;
  `docs/production-sdk-contract.md` is its contract. `ProductionSDK.run(client)` copies the
  client and tees the host's OWN transports (keeping retries, headers, streaming); a spool
  thread redacts, then writes via `CheckpointWriter` and one `<run_id>.run` file; an export
  thread calls an `Exporter` (`DirectoryExporter`). Built from `Recorder`'s parts, not on
  `Recorder`, which is unchanged; never patches `uuid.uuid4`. `replay_capability()` reads the
  `replay_loss` provenance key (never in `digest()`). Its threads must never use
  `time.monotonic`/`time.sleep`. `scripts/bench_production_overhead.py` measures overhead.
- `live.py` — `tail_checkpoint(path, since_seq=, poll_interval=, max_polls=)` is the async
  generator `server.py`'s `GET /api/checkpoint/tail` actually streams (the endpoint 403s any
  `path` outside an operator-allowlisted directory — `checkpoint.py`'s
  `TRACEFORK_CHECKPOINT_DIRS` env / `tracefork serve --allow-checkpoint-dir`, via
  `resolve_confined_checkpoint_path`; default deny): polls a
  `checkpoint.py`-backed recording and yields one SSE `event: exchange` frame per
  newly-committed exchange (reusing `report._tape_to_data`'s per-exchange preview shape via
  a throwaway single-exchange `Tape` — zero new summarization logic) plus a terminal
  `event: done` frame once finalized. Read-only observation of an already-recording (or
  already-recorded) checkpoint file — never controls the writer's process; true interactive
  breakpoint-before-tool-call control is explicit future scope. It reads status BEFORE rows
  (so an exchange committed and finalized mid-poll is never dropped behind `done`), in a
  worker thread. `path` must already be confined; `server.py`'s route is the only one.
- `fork.py` — `ForkTransport` runs three phases: prefix-replay ($0, request asserted to
  match the parent), mutation-injection (same request, swapped response), tail-record (the
  counterfactual continuation). `Branch` carries `prefix_replayed`/`tail_recorded` counts.
  `fork`/`fork_coalition`/`rebase` wrap the agent in `_with_draws` (`nondet.BranchNondet`):
  fresh draws land on `delta_tape.draws`, `delta_tape.provenance["fork_prefix_draws"]` counts
  the parent draws the prefix used (parent prefix + delta rebuilds the run), and a step-0
  delta holds all its draws itself. `branch_digest` covers them through `delta_tape.digest()`;
  an unmarked tape with no required-`nondet` agent behaves as before.
  `ForkEngine.fork()` re-runs the **same** agent that produced the tape. With no
  `post_fork_transport` and no `api_key` (default `None`), the SDK resolves
  `ANTHROPIC_API_KEY`/`ANTHROPIC_AUTH_TOKEN` and the base URL, so the tail is billed; an
  environment credential is never handed to a supplied transport. With no credential the
  client carries a placeholder that `_LiveTail` refuses to send, raising
  `MissingCredentialError` (also when the agent swallows the error), so a fork with no tail
  call stays $0 and key-free. Error output for a failed tail carries the type and status only.
  The CLI fork commands check `fork_allowlist.estimate_single_fork_usd` against `--budget`
  first. Every `Branch` also
  carries a content-addressed `branch_digest` (`compute_branch_digest`): `sha256(parent_tape
  .digest() + delta_tape.digest() + repr(intervened_steps))`, computed in `fork()`/
  `fork_coalition()` right before constructing the returned `Branch` — Merkle-DAG identity
  (a node's hash folds in its children's), so identical (parent, delta, intervened_steps)
  always produce the same digest and `store.py` can key branches by content, resolve
  fork-of-fork chains, and answer inverse-citation queries as reachability walks. Branch/
  store-level metadata only — `Tape.digest()` itself is completely untouched. Every `Branch`
  also carries `parent_tape_digest` (the parent tape's own `digest()` at fork time) and
  `divergence_exchange_digest` (`compute_divergence_exchange_digest`: sha256 of the exact
  request+response bytes at the first divergence point) — a Certificate-Transparency-style
  citable fork point, re-verified independently on every `store.py` `load_branch` (see
  below) rather than trusted once at write time. Every `Branch` also carries
  `confinement_tier` (`compute_confinement_tier(boundary_guard, confinement)`, one of
  `constants.CONFINEMENT_TIER_NONE`/`_GUARDED`/`_DECLARED`/`_SEATBELT`/`_LANDLOCK`) — an axis orthogonal to a tape's
  own `boundary` tiers, describing how confined the re-executed agent was during the fork's
  tail-record phase; a declared `ConfinementSpec` wins regardless of `boundary_guard`'s value
  (passing it forces the guard active). Branch/store-level metadata only, same discipline as
  `branch_digest` — never fed into `Tape.digest()`; persisted by `store.py`'s
  `save_branch(confinement_tier=)`/returned by `load_branch`/`list_branches`.
  The tail-record paths of all three fork transports store responses through a
  `RedactingMatcher`'s response filters (the agent still reads the raw body), and delta
  tapes inherit the parent's `content_redacted`.
  `redact.stored_response` is that step at every LLM capture seam (transports, Bedrock,
  record proxy, forks); `Redactor.apply_response` filters Bedrock event streams frame by
  frame, including the base64 `bytes` field, and stores `REDACTED` for a stream that does not
  fully decode (`eventstream.py` handles every AWS header type and rejects duplicates).
  `stored_response` also calls `mark_capture`, which sets `provenance["redacted"]` (never in
  `digest()`) and `content_redacted`; `tools.py` marks its own captures, and `mark_derived`
  carries the markers onto fork deltas and eval cases. A new capture or derivation seam must
  call one of them. Limit: a secret split across streaming delta events is not caught.
- `convergence.py` — `find_reconvergence(delta_tape_a, divergence_step_a, delta_tape_b,
  divergence_step_b)` checks whether two SAME-`divergence_step` sibling branches (e.g. two of
  `blame.rank`'s k trials, or two `tournament` variants) end up byte-identical again, reusing
  `fork.py`'s `compute_divergence_exchange_digest` verbatim as the per-step fingerprint — no
  new hashing. `ConvergenceResult.reconverged` is any match; `.stable` is the genuine signal
  (every step from the first match onward matches, ruling out a coincidental single-step
  collision that immediately reverts). Raises `ValueError` for branches with different
  `divergence_step`s (no well-defined shared alignment) rather than silently comparing
  misaligned offsets (`diff.DiffInputError`). `tracefork converge <branch_a> <branch_b>` is
  the CLI surface (exit 0 iff stable; both branches must share one parent run).
- `diff.py` — generalized point-to-point / fork-branch diff, purely a
  sequence-of-steps orchestration layer on top of `divergence.py`'s existing
  single-step structural-diff primitive (`diff_json`/`diff_request_bytes`/
  `MISSING`); adds no new diff logic of its own. `branch_diff(parent_tape,
  branch, from_step=None)` walks a branch's `delta_tape` against its parent
  from the divergence step onward; `branch` is either a live `fork.Branch`
  (its `.delta_tape`/`.divergence_step` read directly) or a plain `Tape` (a
  store-reloaded `delta_tape`, with `divergence_step=` passed explicitly) —
  decoupled from `TapeStore` itself either way. `tape_diff(tape_a, tape_b,
  step)` compares two independent tapes at one step index, no parent/child
  relationship assumed. A step present on only one side (a `delta_tape`
  shorter than the parent's tail) reports via `MISSING`, never a crash. CLI:
  `tracefork diff <parent_run_id> <branch_id>` (branch mode) or
  `<run_id_a> <run_id_b> --step N` (tape mode).
  `DiffInputError` (a `TraceforkError` and `ValueError`) means the comparison is undefined: a
  step outside both sides, a branch of another run, or misaligned siblings. The CLI and
  `query` catch only that class, so programming errors still surface.
  `require_branch_of(branch_row, run_id)` is the one ownership check (direct parent only, not
  an ancestor; a promoted branch is a run under its `branch_id`), used by `diff`,
  `conflicts`, `settlement-diff`, `converge` and `query diff`.
- `effects.py` — `extract_effects(tape)` normalizes two independent "tool call" shapes
  already on any tape — calls the model requested in `Tape.exchanges` and JSON-RPC
  `tools/call` frames in `Tape.tool_exchanges` — into one `Effect(source, index,
  tool_name, resource)` shape, via a pluggable per-tool-name `EFFECT_EXTRACTOR_REGISTRY`/
  `register_effect_extractor()` (a plain dict, deliberately not `plugins.py`'s heavier
  entry-point `Registry`) falling back to a small key-probe (`path`/`file_path`/`url`/...)
  then a canonical-JSON stringification. `recorded_tool_uses(tape)` reads Anthropic, OpenAI
  Chat/Responses, Gemini and Bedrock responses, plain or streamed, splitting bodies with
  `pricing._objects` (its `on_skip` reports dropped parts), and returns `(ToolUse,
  UnreadableResponse)` tuples. A stream with no finish marker, a skipped part, or a call
  whose arguments are not a JSON object is unreadable; partial arguments are never guessed;
  error-status exchanges are skipped; provider-run tools are not reported.
  `diff_effects(tape_a, tape_b)` flags every `(tool_name, resource)` pair touched by both
  sides as an `EffectOverlap` and carries `unreadable_a`/`unreadable_b`/`inconclusive`. It
  needs no step-range slicing: pass a branch's `delta_tape` directly. `tracefork conflicts
  <parent> <branch_a> <branch_b>` is the CLI surface (exit 1 on overlap, 3 if none but
  something was unreadable, else 0).
- `settlement.py` — `branch_settlement_diff(parent_tape, branch, *, divergence_step=,
  branch_digest=)` turns a fork's post-divergence tail into two separate lists: `ops`
  (`SettlementOp`, decoded from `delta_tape.tool_exchanges` JSON-RPC frames;
  `result_recorded` is `False` with no `result`) and `requested_calls` (`RequestedCall`, from
  `effects.recorded_tool_uses` — a request, never evidence of execution; `ForkEngine` records
  no frames, so this is the usual case). A frame absorbs one matching request (same name and
  arguments, or a `NativeToolSeam` `args`/`kwargs` frame carrying the same values).
  `to_settlement_json()` renders them, plus `unreadable_responses`, as an
  in-toto-Statement-shaped, digest-keyed (`parent_tape_digest`+`branch_digest`) dict for an
  EXTERNAL apply/settlement layer — TraceFork itself never applies/settles anything. Takes
  either a live `fork.Branch` or a store-reloaded plain `Tape`. `tracefork settlement-diff
  <run_id> <branch_id>` is the CLI surface (exits 0 once exported, an export not a gate).
- `query.py` — a small query-language layer (`state <run_id> <step>` / `diff <a> <b>
  [--step N]` / `causes <run_id> <step|--closure>` / `tree <run_id>`) adding ZERO new engine
  logic: `dispatch(store, line)` parses one line and calls straight through to
  already-shipped read primitives — `report._tape_to_data`, `diff.branch_diff`/
  `diff.tape_diff`, and `store.py`'s `causal_edges_for_run`/`cited_by`/`causal_closure`/
  `list_branches` — formatting their existing return shapes as text. `QueryError` wraps any
  bad syntax/out-of-range step/unknown verb/unknown id/branch of another run into one clean, printable message
  (a known run with nothing recorded is not an error, and an archived run's causal edges
  stay readable),
  never a raw `KeyError`/`ValueError`/`IndexError`. Pure string-returning function, no I/O,
  no `cmd`/`typer` import — `repl.py` (below) is the interactive wrapper.
- `repl.py` — `QueryShell(cmd.Cmd)` is the thin, stdlib-only interactive loop over
  `query.dispatch`: every input line is handed straight to `dispatch()` and its result (or
  `error: ...` on a `QueryError`) is printed — no verb-specific `do_*` method, so the grammar
  stays defined in exactly one place (`query.py`). `run_repl(store)` runs the loop. `tracefork
  query --store <db>` opens it; `--cmd <line>` runs one query non-interactively and exits
  (scriptable, CI-testable without blocking on stdin).
- `locate.py` — `locate_value(tape, value)` scans `tape.exchanges` then `tape.tool_exchanges`
  (the same order `Tape.digest()` chains) for `value` as a UTF-8 substring, returning a
  `TapeHit` carrying `sha256_hex` of the matched raw bytes plus the tape's own `digest()` —
  an offline-checkable receipt anyone can independently re-verify, no new hash scheme.
  `locate_in_lineage(store, root_run_id, value, follow_lineage=True)` BFS-walks a run's fork
  lineage (`store.list_branches`/`load_branch`, the same promotion-convention traversal
  `causal_closure`/`branches_forked_from` already document) collecting every `LocateHit`
  (depth-tagged) where `value` occurs. Entirely read-only. `tracefork locate <value>
  <run_id>` (or `--tape` for a single file, no lineage) is the CLI surface (exit 0 iff found).
- `store.py` — `TapeStore`, SQLite persistence for tapes + the branch DAG.
  `save_tape` is install-or-verify-same-content (git's object-store model):
  reusing a `run_id` with byte-identical content (compared via `Tape.digest()`,
  never raw bytes) is an idempotent no-op; genuinely different content raises
  `TapeConflictError` instead of silently clobbering the prior tape, unless the
  caller passes `overwrite=True`. The check-then-write stays inside the
  existing `BEGIN IMMEDIATE`/`_write_lock` transaction — no second lock.
  `save_branch` gains an optional `branch_id=` parameter (default `None`,
  generating a fresh uuid exactly as every existing caller already gets):
  passing it applies the same install-or-verify-same-content CAS guard as
  `save_tape` (idempotent no-op on identical content, `TapeConflictError` on
  a genuine collision) so a caller that needs to preserve a branch's id
  across stores (`bundle.py`'s `import_bundle`) gets the same safety
  `save_tape` already has, instead of the raw `sqlite3.IntegrityError` a bare
  collision would otherwise raise. `prune()` is a
  soft-archive-only retention pass (git gc / borg prune's mark-and-sweep-with-
  soft-archive discipline, never a hard delete): a tape matching
  `older_than_iso` (lexical `created_at` cutoff) and/or an explicit `run_ids`
  allowlist has its branches copied into `branches_archived` and deleted from
  the live `branches` table FIRST, then its row copied into `tapes_archived`
  and deleted from the live `tapes` table — the order the live `branches` ->
  `tapes` foreign key requires — all inside one `BEGIN IMMEDIATE`/
  `_write_lock` transaction. `dry_run=True` computes the candidate set with
  zero writes: dry and real runs share one planning step inside the transaction. A tape that
  belongs to a session (root or either end of a spawn edge) is never pruned, so a session can't
  silently lose members; `PruneReport.skipped` (run_id -> reason, also unknown or
  already-archived explicit ids) reports it, and no command deletes a session. The archive
  tables have no primary key: a re-imported and re-pruned id keeps every distinct version
  (compared on every stored column but `archived_at`, never `Tape.digest()`), and an older
  keyed schema is rebuilt inside `prune()`'s write transaction, not on open. Archived rows are
  never deleted by anything; `vacuum()` (surfaced as
  `tracefork prune --vacuum`, mutually exclusive with `--dry-run`) only compacts the free pages
  the live-table deletes left behind and returns `(size_before, size_after)`. `StorageBackend` is
  deliberately NOT extended with `prune` (kept `TapeStore`-only for now); the
  `tracefork prune` CLI command always exits 0 (a maintenance op, not a gate) except
  for the `--dry-run`/`--vacuum` conflict and a missing or unreadable store, which exit 1.
  `save_blame_report`/`save_shapley_report` persist `blame.py`'s
  `FlipRateResult`/`ShapleyResult`s into a `causal_edges` table (upsert-by-
  replace on `edge_id=f"{run_id}:{step_index}:{method}"`, so a re-blame
  replaces rather than duplicates) instead of letting every blame run be
  computed and discarded. Shapley rows also keep `necessity_score`/`sufficiency_score`
  (NULL on blame rows and on rows saved before the columns existed, meaning "not
  recorded"; an older store is altered on open, a read-only one is read as is).
  `causal_edges_for_run`/`cited_by`/`causal_closure`
  read them back — `cited_by` derives citing branch ids straight from the
  existing `branches` table, and `causal_closure` BFS-walks
  `branches.parent_run_id` chains (where a branch was promoted to its own
  tape via `save_tape(delta_tape, run_id=branch_id)`) unioning each
  generation's `responsible=1` edges. `StorageBackend` gains the same 5
  signatures; `causal_edges` has no FK to `tapes` (unlike `branches`,
  `prune()` doesn't need to know about it) and is never fed into
  `Tape.digest()`. `cli.py`'s `blame` command calls `save_blame_report`
  additively after its existing JSON write. `sessions`/`spawn_edges` are a
  SEPARATE new schema for cross-agent orchestration/delegation lineage — NOT
  `Tape.async_batches` (a single agent's own per-run asyncio fan-out;
  unrelated, never conflate the two) and NOT the fork/counterfactual
  `branches` DAG. A session is rooted at one `run_id`; each `spawn_edges`
  row is a `parent_run_id -> child_run_id` delegation edge (+ optional
  `spawn_reason`), both FK-checked against `tapes(run_id)` (an unknown
  run_id raises `sqlite3.IntegrityError`, never silently accepted).
  Modeling delegation as its OWN graph — distinct from the causal/execution
  graph `causal_edges` already covers — follows 2026 delegated-execution
  observability practice: collapsing the two breaks under async fan-out and
  re-delegation, which `fork.py`/`blame.py` do constantly.
  `create_session`/`add_spawn_edge` mirror `save_tape`/`save_branch`'s
  `BEGIN IMMEDIATE` + `self._write_lock` write discipline; `session_tapes`
  BFS-walks the spawn graph reachable from a session's root (deduplicated —
  a run reached via more than one path, e.g. a diamond, appears once);
  `spawn_children`/`spawn_parent` answer the direct-neighbor queries ACROSS
  sessions, so a session consumer uses `session_spawn_children`/
  `spawn_edges_for_session` instead. Edges and sessions are timestamped on
  write (oldest first, rowid breaking ties), duplicate edges are stored but
  each child is reported once, a `spawn_step_index` outside the parent tape
  raises `ValueError`, and `TapeStore.create_session_with_edges` writes a
  session and its edges in one transaction. A NEW,
  separate `runtime_checkable` `SessionStore` Protocol (not merged into
  `StorageBackend`, so no third-party `StorageBackend` implementer breaks)
  names this seam; `TapeStore` satisfies both. `stored_digest`/`all_branch_parents`
  are two small `TapeStore`-only read helpers (same "not on `StorageBackend`
  yet" precedent as `prune`) for `fsck.py`: `stored_digest` gates on `PRAGMA
  table_info(tapes)` so a future `digest` column is an opportunistic stronger
  check, never a hard dependency; `all_branch_parents` returns every
  `(branch_id, parent_run_id)` pair regardless of parent liveness, since
  `list_branches(parent_run_id)` alone can never surface a branch whose parent
  tape row was force-deleted directly (`foreign_keys=OFF`). `raw_tape_row`/
  `raw_branch_rows` (read) and `install_raw_tape_row`/`install_raw_branch_row`
  (write) are four more small `TapeStore`-only helpers, for `bundle.py`'s
  byte-for-byte export: the read pair returns a stored row's raw BLOB column
  exactly as stored (zero `Tape.from_bytes`/`to_bytes` decode-reencode); the
  write pair is a plain `INSERT` with no digest check, deliberately not
  general-purpose (unlike `save_tape`/`save_branch`): `export_bundle` only
  points it at a fresh bundle file, never a live store.
  The `branches` table also carries `fork.py`'s content-addressed
  `branch_digest` (a column + index; Branch/store-level metadata only, never
  fed into `Tape.digest()`), migrated onto a pre-existing `store.db` via a
  `PRAGMA table_info`-guarded `ALTER TABLE` in `TapeStore.__init__` (a fresh
  database gets the column straight from `CREATE TABLE`; an old one is
  altered in place, no row lost). `save_branch`/`load_branch` gain a
  `branch_digest=` parameter/return key defaulting to `''`, so every
  existing caller is unaffected; `find_branch_by_digest` resolves the branch
  with a given digest, and `branches_forked_from` is the inverse-citation
  query — which branches used a given digest's branch as their own parent,
  once that branch's `delta_tape` is itself promoted to a tape via
  `save_tape(delta_tape, run_id=branch_id)` (the same promotion convention
  `causal_closure` already relies on) — enabling fork-of-fork chains as a
  plain reachability walk. `branches` also carries `fork.py`'s
  `parent_tape_digest`/`divergence_exchange_digest`, migrated in the SAME
  guarded `ALTER TABLE` pass as `branch_digest` (one migration, not two);
  `save_branch` gains matching optional parameters (default `''`, every
  existing caller — including `cli.py`'s fork command, which does not pass
  them — unaffected). `load_branch` is the re-verification point: when a
  branch recorded a non-empty `parent_tape_digest`, it recomputes the parent
  tape's CURRENT digest and compares it against the stored value, raising
  `ForkPointDriftError` (hard error, never silently logged and continued) on
  a mismatch; an empty `parent_tape_digest` has nothing to re-verify against
  and skips the check. `server.py`'s `get_branch` catches
  `ForkPointDriftError` and maps it to HTTP 409, alongside its existing
  `KeyError` → 404. `branch_descendants(run_id)`/`branch_ancestors(run_id)`/
  `branch_siblings(run_id)` are three more read-only DAG-relationship queries over
  `branches` (BFS downward via `parent_run_id`, promoted branches only recursed into; walk
  upward via `branch_id -> parent_run_id`; and the other branches sharing one's own parent,
  reusing `list_branches` — no new SQL), backing `cli.py`'s `branch` sub-app
  (`descendants`/`ancestors`/`siblings`) and `server.py`'s `GET /api/branch/{run_id}/related`.
  The `branches` table also carries `fork.py`'s `confinement_tier` (migrated in the same
  guarded `ALTER TABLE` pass as the other branch-metadata columns; `save_branch`/
  `load_branch`/`find_branch_by_digest`/`list_branches` all thread it, defaulting to `''`).
  `spawn_edges` gains a nullable `spawn_step_index` column (which step of the parent this
  child was spawned at — `None` for a pre-existing edge, a real distinct value
  `cross_tape_blame.py` documents its own fallback for, never coerced to `0`);
  `session_spawn_children(session_id, run_id)` is `spawn_children`'s session-scoped sibling
  (never leaking a same-`parent_run_id` spawn edge across two different sessions), and
  `spawn_edges_for_session(session_id)` returns a session's full edge set (including
  `spawn_step_index`) in one call, powering `cross_tape_blame.session_topological_order`.
- `corpus.py` — read-only aggregation over `store.py`'s already-persisted `causal_edges`
  rows, adding zero new SQL: `build_corpus_blame_index(store, top_n=)` joins every run's
  edges (`list_runs()`/`causal_edges_for_run()`) into a corpus-wide top-responsible index
  (`CorpusEdgeSummary.score` — `flip_rate` for a `"blame"` edge, `shapley_value` for
  `"shapley"`, each on its own native scale). `detect_regressions(store, method=,
  z_threshold=2.0, min_history=3)` groups by `(agent_name, step_index, method)`, sorts by the
  RUN's `created_at` (lexical-ISO, the same convention `prune()`'s `older_than_iso` relies
  on), and flags the latest point as a `RegressionFlag` when its z-score against that step's
  own prior history (population mean/stdev, stdlib `statistics`) clears the threshold —
  skipped for too-little history or zero-variance history. `tracefork corpus-blame` is the
  CLI surface (a diagnostic: exits 0 whatever it finds, 1 for a missing or unreadable store);
  `corpus_report_to_dict()`
  is the JSON view shared by `--output` and `server.py`'s `GET /api/corpus` (the `/runs` panel).
- `cross_tape_blame.py` — deliberately NOT a joint cross-tape coalition-execution engine
  (that needs `fork.py`'s `CoalitionForkTransport` to relax its single-linear-causal-ordering
  assumption first — see `docs/session-cross-tape-design-spike.md`). What it ships instead:
  `RunRef(run_id, step_index)` names one step of one tape within a session;
  `session_topological_order(store, session_id)` interleaves every tape reachable in a
  session (`store.session_tapes`'s BFS) into one cross-tape step order, splicing each spawned
  child's full step range in at its recorded `spawn_edges.spawn_step_index` (falling back to
  "entirely after its parent's own steps" when that column is `None` — a pre-this-bead edge,
  or any caller that omits it — or names a step the parent tape does not have); `cross_tape_causal_edges(store, session_id)` aggregates every
  tape's already-persisted `causal_edges` rows in that cross-tape order — zero new execution,
  a read-only view over data the graph store already has. `tracefork session cross-blame
  <session_id>` is the CLI surface.
- `joint_blame.py` — a two-tape PROTOTYPE of joint cross-tape coalition blame (one parent,
  one child, one spawn edge; `docs/cross-tape-blame-spec.md`). `load_joint_session` refuses
  any other shape; agents are `parent(client, spawn)`/`spawn(task)->str`/`child(client,
  task)->str`. A step is a `RunRef`; each run stays request-checked and replayed for $0 until
  its own forced response differs or the value crossing the spawn edge changed, and only then
  calls the tail. `joint_shapley_rank` requires a bit-exact no-intervention joint replay,
  then runs the unchanged `BlameEngine.shapley_rank` (walk, but-for check, budget) over the
  flattened steps through its `coalition_fork` hook (`rank`/`shapley_rank`, `None` = the
  `ForkEngine` path). Offline only; `CoalitionForkTransport` is untouched.
  `joint_validate.py` is its planted-cause fixture (conjunctions spanning both tapes,
  single-tape causes, true negatives); `tests/test_joint_blame.py` also proves it fails when
  the engine is broken.
- `session_ops.py` — small, directly-testable helpers backing `cli.py`'s `session` sub-app,
  zero engine-module changes: `parse_spawn_spec`/`record_session` batch-parse `--spawn
  PARENT:CHILD[:REASON]` specs and register a session + all its spawn edges in one
  all-or-nothing transaction (`create_session_with_edges`); `ensure_run_in_session(db,
  session_id, run_id)` is the membership guard `session fork`/`session blame` call before
  delegating, unmodified, to the top-level `fork`/`blame` command functions (Typer's
  `@app.command()` returns the callback unmodified, so this is in-process composition, not a
  second engine); `build_uniform_agent_manifest` maps every tape in a session to the same
  agent fn for `session replay`'s common one-agent case, reusing
  `session_replay.session_divergence_rollup` unchanged; `session_deep_link_path` formats
  `session serve`'s only new surface (the pre-existing `GET /api/session/{id}` route).
- `session_replay.py` — `session_divergence_rollup(store, session_id, agent_fns)` replays
  every `session_tapes()`-reachable tape that `agent_fns` (a caller-supplied `run_id ->
  callable` map, the same shape `replay.run_fixture_corpus_check`'s manifest uses) maps a
  callable for, via the EXISTING `replay.ReplayVerifier`, unchanged — returning as soon as
  the first non-bit-exact tape is found (later tapes are never loaded). A reachable run_id
  absent from `agent_fns` lands in `skipped_run_ids`, never silently dropped or miscounted as
  a pass. `resolve_agent_manifest()` resolves a `{run_id: "module:fn"}` JSON manifest into
  callables via the same `importlib` pattern `run_fixture_corpus_check` uses. `tracefork
  session divergence --agents-manifest <path.json>` is the CLI surface.
- `session_cost.py` — `plan_session_fork(store, session_id, target_run_id, k=, model=,
  cost_per_fork_usd=)` prices a minimal-recompute fork: BFS's `target_run_id`'s transitive
  spawn descendants (`_spawn_descendants`, over `store.session_spawn_children`) as the conservative
  "recompute set" (any fork is assumed to potentially invalidate its ENTIRE spawn subtree,
  since `spawn_edges` has no per-step parent/child association yet), prices it and the naive
  "recompute everything in the session" baseline via `blame.py`'s existing
  `BudgetGovernor.estimate` (summed per tape, zero new pricing math), and reports
  `savings_usd`/`savings_pct`. Estimator/planner only — never re-executes anything; actually
  threading a fork's counterfactual output into each recompute-set descendant is a separate,
  larger follow-on. `tracefork session cost <session_id> <target_run_id>` is the CLI surface.
- `session_chaos.py` — schedule DERIVATION only, generalizing `transport.chaos_release_order`
  to a session's spawn-lineage graph; never a replay driver (no multi-tape
  orchestration-replay harness exists to drive it — a materially larger, separate effort).
  `session_chaos_release_orders(store, session_id, seed)` calls the real, unmodified
  `chaos_release_order` per reachable tape with a seed derived from the base seed + that
  tape's own `run_id` (`_derive_seed`, stable regardless of BFS discovery order).
  `session_sibling_chaos_order(store, session_id, seed)` is the new axis: for each parent
  with 2+ spawn children (scoped to `session_spawn_children`, never leaking across sessions),
  a seed-shuffled permutation of those children's `run_id`s — the delegation-graph analogue
  of `chaos_release_order`'s within-batch shuffle, one level up. `tracefork session chaos
  --seed N` is the CLI surface.
- `report_session.py` — `generate_session_report(store, session_id, output_path, agent_map=)`
  is the offline CLI static-generator for a multi-agent session fork-board
  (`web/session_report.html`): one lane per `store.session_tapes()`-ordered run_id, reusing
  `report.py`'s `_tape_to_data`/`_safe_json` verbatim (zero edits to `report.py`) plus each
  lane's `spawn_parent`/`spawn_children` as recorded in that session. A run_id present in the optional `agent_map` (the
  same resolved-callable shape `session_replay.resolve_agent_manifest` produces) gets a real,
  freshly-computed `replay.ReplayVerifier` receipt; one absent renders the neutral
  `replay={}` empty state, never a fabricated status. `tracefork session board <session_id>`
  is the CLI surface. Live-mode serving through `server.py` is a deliberate, documented
  follow-on — this ships the static path only.
- `bundle.py` — lossless tape+branch trajectory export/import: a bundle is
  literally a second, smaller `store.db` (same DDL, same
  `Tape.to_bytes()` envelope) — `git bundle`'s model, a scoped-down valid
  store any `TapeStore` can open directly rather than a bespoke archive
  format. `export_bundle(store, run_id, output_path)` copies `run_id` and its
  DIRECT branches (every column) byte-for-byte via `store.py`'s four raw-row
  helpers above — never a `Tape` decode/re-encode round trip, so the bundle's
  bytes are identical to the source store's, not merely digest-equal. It never
  overwrites: the output must be missing, zero bytes, or a database already holding exactly
  these rows (left untouched), else `TapeConflictError`; it builds in a temporary directory
  beside the output and renames into place, so a failure leaves no partial file.
  `import_bundle(target, bundle_path)` goes the other way through the
  EXISTING CAS-guarded `save_tape`/`save_branch` write path (never a raw
  `INSERT`), preserving each branch's id via `save_branch`'s new `branch_id=`
  parameter — a genuine content collision on an existing `run_id`/`branch_id`
  raises `TapeConflictError` instead of silently clobbering; reusing the same
  ids with byte-identical content is an idempotent no-op. The bundle is read in
  full first, so a drifted fork point raises `ForkPointDriftError` before any
  write. `tracefork bundle-export <run_id> [-o bundle.db] [--store store.db]` / `tracefork
  bundle-import <bundle.db> [--store store.db]` are the CLI surface,
  distinct from the lossy OTel/OpenInference `export`/`ingest` commands
  (`interop.py`) — a bundle is bit-exact replayable, an OTel/OpenInference
  export is not. Offline/$0, pure local file I/O.
- `fsck.py` — `store_fsck()` is a read-only, git-fsck-style STRUCTURAL check
  over a `TapeStore` (distinct from `replay.py`'s replay-FIDELITY
  verification): every tape must decode via `load_tape`, every branch under a
  still-live parent must decode via `load_branch` (a decode error is reported
  as a `FsckRow` failure, never raised, so one bad row doesn't abort the
  scan), and every branch's `parent_run_id` must resolve to a live tape — an
  orphaned-parent failure reported even when `load_branch` alone would still
  succeed. Mirrors `replay.py`'s `CorpusCheckResult` dataclass-list-plus-
  `all_passed` shape (`StoreFsckResult.rows` / `.all_ok`). Never mutates the
  store. `tracefork verify --store <db>` is the CLI surface, mutually
  exclusive with `--corpus`.
- `blame.py` — `BlameEngine.rank()` forks each step `k` times, re-runs the agent, grades
  via an `Oracle`, counts flips vs. the parent outcome; `wilson_ci()` for intervals;
  `BudgetGovernor` estimates tail-call cost before spend and `rank()` raises
  `BudgetExceededError` if the estimate exceeds `budget_usd`. `priced_exchanges(tape,
  model=, provider=)` is the one per-exchange pricing function (`exchange_costs`, its cost
  column, is shared by the tournament, single-fork and evals estimators, and
  `cost_profile.py` groups its rows): each recorded call is priced by its own detected
  provider, its own model (a listed one preferred; never another vendor's default) and its
  own recorded usage
  (`pricing.parse_usage`: Anthropic, OpenAI, Gemini and Bedrock, streamed or not, cache
  reads and 5-minute/1-hour writes included; ~4 bytes per token only where nothing was
  recorded), and each tail step is billed at that figure. The estimate leans high but is
  not a cap: a counterfactual tail can run longer or larger than the recording.
  `BudgetGovernor.confinement_risk(tape, k=, coalition_samples=, async_batches=,
  confinement=)` is pure disclosure (never a gate, unlike `estimate()`'s cost check): a
  `ConfinementRisk(projected_trials, confined, note)` naming how many trials a
  `rank()`/`shapley_rank()` run will execute and whether they run under a `ConfinementSpec`
  (see `boundary_guard.py`); both methods accept an additive `confinement=None` kwarg
  forwarded to every `ForkEngine.fork()`/`fork_coalition()` trial (byte-identical when
  omitted) and attach the resulting risk to `BlameReport.confinement_risk`/
  `ShapleyReport.confinement_risk`. `_detect_model` now falls through every registered
  non-default provider adapter (see `providers/`) when Anthropic's own body-based detection
  finds nothing on any exchange, so a Bedrock/Gemini tape auto-resolves its real model via
  `request_urls` instead of defaulting to Sonnet pricing.
  `shapley_rank(detect_conjunctions=True)` (default `False`) adds a but-for phase after the
  unchanged temporal walk: the block with the largest flip-rate jump is the pivot, and each
  earlier low-`phi` step is put alone back to its recorded response (pinned in the coalition,
  never dropped, so no extra tail call) against a fresh control. It sets
  `ShapleyResult.but_for_score`/`necessity`/`necessity_score` and `ShapleyReport.conjunction`;
  `shapley_value` stays temporal. `estimate()`/`confinement_risk()` take the same flag, and the
  estimate stays an upper bound on real tail calls. Single pivot only; interchangeable causes
  stay uncredited. No CLI flag.
- `narrative.py` — four pure functions (`explain_flip_result`/`explain_shapley_result`/
  `explain_blame_report`/`explain_shapley_report`) template `blame.py`'s
  `FlipRateResult`/`ShapleyResult`/`BlameReport`/`ShapleyReport` fields into deterministic
  markdown/sentences — no new computation, reusing each result's own `.interpretation` string
  rather than re-deriving the 0.7/0.3 thresholds. Fixed number formatting (`.0%`/`.3g`) makes
  two calls on the same input byte-identical — safe to diff/hash/snapshot-test. Wired
  additively into `cli.py`'s `blame` command, writing a `blame_<run_id>.md` companion
  alongside the existing `blame_<run_id>.json`.
- `ci_calibration.py` — standalone Monte Carlo coverage-calibration harness for
  `blame.py`'s proportion CIs: fix a KNOWN ground-truth flip probability,
  simulate thousands of Bernoulli(`n_trials`) replicates over
  `random.Random(seed)`, compute the candidate interval per replicate via
  `blame.py`'s REAL `proportion_ci`/`wilson_ci`/`CIMethod` (never a parallel
  reimplementation of the interval math), and measure empirical coverage —
  the canonical Brown-Cai-DasGupta (2001) calibration methodology.
  `simulate_coverage()` runs one `(method, true_p, n_trials)` cell;
  `run_calibration()` sweeps a grid into a `CalibrationReport` mirroring
  `bench.py`'s dataclass-report shape. `monte_carlo_error()` is the standard
  error of the coverage estimate itself, which sets both the tolerance band
  a cell is judged against and the minimum trustworthy replicate count
  (`DEFAULT_N_REPEATS = 2000`). Pure math, deterministic given a seed,
  offline/$0 — no fork/agent/API calls. Its only in-tree consumer is
  `release_receipt.py`/`tracefork release-receipt`, which runs `run_calibration()` as
  evidence and fails (exit 1) on a coverage regression; no other CLI command or gate uses it.
- `judge.py` — OPT-IN, additive on top of `blame.py`'s `Oracle` protocol (never imported by the
  default $0 path): `LLMJudgeOracle` is a binary-rubric judge with few-shot examples, a
  configurable ("cross-family") judge model with a self-judge guard, position-swap averaging
  (grades twice with the candidate output moved in the prompt; disagreement or low average
  confidence abstains via `None`) — testable OFFLINE via an injected `judge_fn` (prompt -> raw
  text), never a real API call in tests. `calibrate_oracle()` measures any `Oracle`'s FPR/FNR/
  Cohen's kappa against a labeled gold set (`kappa_alert` below 0.6). `rogan_gladen_correct()` /
  `debias_flip_rate()` debias an observed flip-rate for judge FPR/FNR (Rogan-Gladen 1978) and
  widen a step's CI via delta-method propagation of BOTH k-sampling noise and finite-gold-set
  judge noise. Pure math, reuses `blame.z_from_confidence`; registers `"llm_judge"` into
  `blame.ORACLE_REGISTRY` at import time (importing the module is itself the opt-in).
- `field_oracle.py` — `FieldDiffOracle(field_path=, success_re=, failure_re=)` is an
  additive, OPT-IN `Oracle` (same protocol as `blame.py`'s `StringMatchOracle`) that grades
  one JSON field's value instead of the whole output text: resolves a `$.`-style key path
  (mirrors `divergence.py`'s `FieldDiff.path` convention) via a small local tokenizer/walker,
  then regex-matches success/failure against the resolved leaf — scoping grading to one
  field so an unrelated field's stray "SUCCESS"/"FAIL" substring can't flip a verdict. Any
  resolution failure (non-JSON output, missing key, out-of-range index) returns `None`
  (ambiguous), never raises. Registers itself into `blame.ORACLE_REGISTRY` under
  `"field_diff"` at import time, the same opt-in pattern `judge.py` establishes above.
  `cli.py`'s `blame --field <path>` is the CLI surface.
- `faults.py` / `validate.py` — 5 fault classes (valid JSON, marker **inside** a content
  field) + the self-validation runner; a three-turn synthetic agent carries each response
  forward so an injected fault propagates to a fault-aware tail. `run_all_fault_classes()` scores
  top-1: a run is a hit only if, at every planted position (steps 0 and 1), the fault is ranked
  first with a positive flip rate. `validate --check` also fails on a fault class missing from
  the run or from the committed baseline.
  **Scope (don't overstate):** the fixture is a positive-vs-inert control on a short tape —
  it proves the engine is genuinely causal (not a fixed-slot artifact), not that it
  discriminates among competing causes on long tapes. See README → Validation scope.
- `competing_faults.py` / `bench.py` — the longer-tape ANSWER to that scope note: a
  7-exchange tape with several causally-DISTINCT faults planted at once (a root,
  a downstream echo, and a two-part necessary-not-sufficient AND-conjunction), scored
  against `blame.py`'s coalition/temporal-Shapley engine (`shapley_rank`) via `tracefork
  bench`. All 11 planted cases resolve; the sequential scenarios run with
  `shapley_rank(detect_conjunctions=True)` because the default single-ordering temporal walk
  still under-credits the earlier half of a symmetric conjunction on a strictly SEQUENTIAL
  tape — see `competing_faults.py`'s module docstring and README → Validation scope. Cites, but does
  not reproduce, the published Who&When (ICML 2025) ~14.2% log-based step-attribution
  anchor as context only — no external dataset is ever downloaded (offline/$0 invariant
  applies here too). Both modules only call `blame.py`'s
  existing public API. `shapley_rank`'s optional `async_batches` parameter
  (`tracefork-bge.10`) closes that limitation for tapes recorded through
  `AsyncTraceforkTransport`: a batch's members genuinely raced, so `_batch_blocks`/
  `_block_orderings` compute each member's EXACT marginal contribution averaged over
  every one of the batch's internal join orders (the local Shapley value of that small
  sub-game), independent of `m_samples`; a falsy `async_batches` (every pre-existing
  caller) is byte-for-byte the original single-ordering algorithm.
  `build_concurrent_gate_payload_tape`/`run_shapley_concurrent` record the SAME
  GATE/PAYLOAD conjunction through a REAL `asyncio.gather` (not a hand-constructed
  `tape.async_batches`) and both halves now resolve `necessity=True`.
  `BudgetGovernor.estimate` gains a matching `async_batches` parameter that inflates its
  pre-flight cost estimate by the batch's `b!` — a safe, if loose, upper bound on the new
  walk's true (per-position-varying) cost, so real spend never outruns it.
- `archetypes.py` — generalizes `competing_faults.py`'s fixed 7-step fixture into a
  PARAMETERIZED fault-scenario generator: `_ArchetypeTail`/`make_linear_agent`/
  `_make_perturb_factory` genericize its `RuleBasedTail`/agent loop/`make_perturb_factory` to
  caller-chosen chain length and role placement. Three hand-derivable archetypes, each
  verified against `shapley_rank`'s exact documented semantics: `run_or_redundancy(pos_a,
  pos_b, n_turns)` (two independently-sufficient OR-causes with no shared marker text — the
  OR-mirror of `competing_faults.py`'s ROOT/ECHO AND case); `run_n_way_conjunction(arity)` (a
  parameterized k-part AND, generalizing the 2-part GATE/PAYLOAD case across `arity=2..5`);
  `run_long_relay(n_relay)` (a lone root cause propagated through a parameterized-length
  inert chain, proving attribution is invariant to propagation length). Rescoped to exactly
  these 3 archetypes with concrete parameters, not an open-ended scenario DSL. Zero-diff over
  the engines, offline/$0 like `competing_faults.py`; no CLI wiring yet.
- `concurrent_validate.py` — answers the true-negative gap `competing_faults.py`'s symmetric
  2-member GATE/PAYLOAD fixture can't: `build_multi_branch_tape(n_branches=3)` records,
  through a REAL `AsyncTraceforkTransport`/`asyncio.gather`, `n_branches` genuinely-concurrent
  sibling calls (so `tape.async_batches` carries a real, non-hand-constructed batch entry),
  then `make_single_branch_perturb_factory(faulty_step)` lights up exactly ONE sibling's fault
  marker. Forwarding the real `async_batches` into `BlameEngine.shapley_rank` proves the
  engine both credits the guilty sibling (`necessity=True`) AND correctly reads
  `necessity=False` on its innocent siblings in the SAME unordered batch — a true-negative
  proof the symmetric fixture structurally cannot give. `run_concurrent_branch_validation
  (n_branches=)` sweeps every branch position plus a negative control, mirroring
  `validate.py`'s top-1-precision-plus-negative-control shape. Zero-diff over the engines,
  offline/$0; no CLI wiring yet.
- `tournament.py` — `TournamentEngine.run()` ranks N pre-specified `Variant` candidate
  continuations at ONE fixed `step_index` (a different axis from `blame.py`'s
  per-step-across-runs comparison): each variant is forked `k` times via `ForkEngine.fork`
  (unchanged, zero-diff), graded by an `Oracle`, and scored by its own success rate (no
  baseline to flip away from) with a Wilson CI (`blame.proportion_ci`, reused).
  `TournamentEngine.estimate` prices each trial as the calls after `step_index`, each by its own recorded usage (`blame.exchange_costs`;
  `cost_per_fork_usd` overrides with a flat fee) BEFORE any trial runs, and `run()` raises
  `blame.py`'s own `BudgetExceededError` if that estimate exceeds `budget_usd`. Forking the
  tape's LAST exchange has an empty tail — `ForkTransport` never calls its inner transport
  there — so the common "best-of-N final answers" comparison is genuinely $0. A winner is
  declared only when the top variant is significantly better than EVERY runner-up: each is
  compared with the top by a one-sided Fisher exact test (`blame.fisher_worse`), doubled
  because the top was picked after looking, and every doubled p-value must be at most `fdr_q`.
  Ungraded trials are imputed against the winner. The test suite checks by exact enumeration
  and simulation that identical variants get a winner with probability at most `fdr_q`; at
  `fdr_q=0.10` `k` must be at least 3 for any winner (the CLI says so). `tracefork tournament`
  is the CLI surface (new command only; `report.py`/`server.py` untouched — a tournament
  result is a new artifact, not yet wired into the report UI).
- `evals.py` — eval datasets (`dataset.json` + `tapes/`, versioned plain data, no code
  names) and their runner. `add_case` saves only a minimised tape (`_minimise_tape`:
  exchanges, status/content type, URLs without query/fragment/userinfo, matcher name,
  boundary) as `tapes/<digest>.tape`, never `*.tape.sqlite` (gitignored), and refuses
  content-redacted tapes. A case with `start_step > 0` also keeps draws (and the SDK-id
  marker) unless any is `env`/`read_file`; `run_dataset` hands them to the agent through
  `run_with_nondet`. Comparison tests successes out of `k`, so undefined trials count
  against their version. A trial reuses `TraceforkTransport("new_episodes")` on a fresh
  copy of the tape prefix `[:start_step]`; oracles are a closed set (`string_match`,
  `field_diff`); budget math goes through `blame.exchange_costs`; comparison is per-case
  Fisher plus a sign test in one `benjamini_hochberg` family. `propose_case` reads stored
  `causal_edges` and only ever writes drafts. `tracefork eval run|propose` is the CLI
  surface (exit 0 pass/report-only, 1 fail or error, 3 inconclusive).
- `fork_allowlist.py` — the security gate for `server.py`'s click-to-fork endpoints: nothing
  is fork-able through `POST /api/run/{id}/fork[/estimate]` unless the operator explicitly
  allowlists it (`serve --allow-fork-agent name=module:fn`, repeatable, merged over the
  comma-separated `TRACEFORK_FORK_AGENTS` env var; the flag wins on a name clash, and a
  malformed entry from either source stops `serve`) — the same opt-in-only posture `plugins.py`'s entry-point
  registry already establishes; merely running the server must never be enough to let a
  request re-execute arbitrary agent code. `parse_allowlist_env`/`parse_allowlist_entries`
  parse it and `resolve_agent_fn` resolves it, raising `AgentNotAllowlistedError` (naming what IS allowlisted) rather than a
  bare `KeyError`/`ImportError`. `estimate_single_fork_usd(tape, step)` prices ONE targeted
  fork (k=1): the sum of `blame.exchange_costs` over the steps after `step` — deliberately
  not `BudgetGovernor.estimate`, which prices a full multi-step sweep and would badly
  overstate a single fork's cost.
- `cost_profile.py` — `compute_cost_profile(tape, provider=)` aggregates a tape's exchanges
  into per-model (`ModelCost`) and per-tool (`ToolCost`) cost rows for the report's cost
  dashboard panel, grouping `blame.priced_exchanges` — no pricing logic of its own, so its
  total matches `sum(exchange_costs(tape))`. `provider=None` (default) detects each
  exchange's provider; tool names come from that provider's adapter. Per-tool cost attribution is an honest
  over-count for multi-tool exchanges: Anthropic bills per-exchange, not per-tool-call, so an
  exchange invoking more than one tool attributes its FULL modeled cost to each tool name it
  called — no token-level sub-split is invented. `cost_profile_to_dict()` is the JSON-safe
  view `cli.py`'s `report` command and `server.py`'s `GET /api/run/{id}` both embed.
- `interop.py` — OTel GenAI / OpenInference export, ingest (step structure only, not
  bit-exact) and OTLP push. Export labels and parses each exchange by
  `detect_provider` (`"unknown"` if undetected), ingest reads `gen_ai.provider.name`/
  `llm.provider` (semconv aliases mapped; unknown names get the Anthropic wire shape);
  `provider=`/`--provider` overrides both. Unusable input, including a non-empty one with
  no LLM step, raises `IngestError`, which `ingest` prints as one line.
- `plugins.py` — the opt-in `Registry` behind the five plugin seams. A class entry point is
  instantiated unless the registry has `stores_classes` (oracles); a broken allowlisted
  one raises `PluginLoadError`. `cli.py`'s root callback loads the `TRACEFORK_ALLOW_PLUGINS`
  names in all five groups (nothing when unset) and exits 1 on a missing or broken name.
- `report.py` / `server.py` / `web/report.html` — the single-file, dependency-free
  four-panel UI; `report.py` injects tape JSON (HTML-escaped against `</script>`
  breakout), `server.py` is FastAPI same-origin (no CORS, binds 127.0.0.1), behind
  `local_guard.py`'s `LocalGuard`: a pure-ASGI check that answers 403 to a non-loopback
  `Host` (DNS rebinding) and to a state-changing request with a foreign `Origin`. Tests
  get a loopback `TestClient` base URL from `tests/conftest.py`.
  `server.py` also exposes an additive `GET /api/session/{session_id}`
  (`store.py`'s `sessions`/`spawn_edges`, mirroring `get_run`'s
  404-on-`KeyError` pattern) — explicitly out of scope for `report.html`'s
  UI itself (tracefork-bge.12), a JSON-only surface for now. The fourth
  panel is a fork-tree view (tracefork-bge.15) built on the now-landed
  `branch_digest`/DAG metadata (tracefork-bge.21) and `store.py`'s
  already-persisted branch fields: `_tape_to_data`/`generate_report` gain an
  optional `branches: list[dict] | None = None` parameter defaulting to `[]`
  (the same falsy empty-state pattern `replay={}` already establishes);
  `cli.py`'s `report` command threads `store.list_branches(run_id)` through
  when loading via `run_id`, leaving `branches=None` (documented scope
  limit, no store to query) on the `--tape` path; `server.py`'s `get_run`
  adds `data["branches"] = store.list_branches(run_id)` additively.
  `web/report.html`'s `renderForkTree` draws a git-graph-style row layout
  (branches ranked by `divergence_step`, edge-labeled with `mutation_desc`/
  `branch_digest`) as inline SVG — no new JS library, no CDN — following
  `renderTimeline`'s existing vanilla-JS pattern; a live-mode node click
  fetches `/api/branch/{id}`, a static report shows an honest
  'live-mode-only' affordance instead. The panel renders every fork-of-fork
  level as a collapsible indented tree: `branches` (direct) plus
  `nested_branches` (`store.py`'s `TapeStore.nested_branches`, deeper rows with
  `parent_run_id`), with cycle guarding, ARIA tree keyboard support, and causal
  heatmap classes on direct branches only; a nested branch's diff is taken
  against its own parent run. Additive since:
  `_tape_to_data`/`generate_report` also accept `causal_edges`/`branch_details`/`shapley`/
  `cost_profile`/`causal_closure`/`run_id` (each falsy-default, same empty-state pattern as
  `branches`) — `causal_edges` (persisted blame/Shapley rows) and `branch_details` (each
  branch's full delta-tape report data keyed by `branch_id`, an explicit
  `{"error": "fork_point_drift"}` marker when `load_branch` raises `ForkPointDriftError`
  rather than aborting the whole report) drive `renderForkTree`'s causal-heatmap overlay
  (cross-referencing a branch's `divergence_step` against `causal_edges`) and let a static
  report's fork-tree clicks render real data with zero live server; `shapley` renders a
  per-exchange necessity/sufficiency quadrant badge (`shapleyQuadrantHtml`) in the Timeline
  panel; `cost_profile` (see `cost_profile.py`) renders a per-model/per-tool cost dashboard
  panel; `causal_closure` renders "external anchor" entries — responsible edges reachable via
  fork-promotion lineage that may belong to OTHER run_ids — distinguished from this run's own
  blame rows via `run_id`. `report.py`'s `_run_report_fields(store, run_id, tape)` is the one
  builder of every store-derived field (including `blame`/`shapley`, derived from
  `causal_edges`); `cli.py`'s `report <run_id>` and `server.py`'s `GET /api/run/{id}` both use
  it, so add a new field there, never in one caller. `--blame-report`/`--shapley-report` replace
  their method's stored results. The `--tape` path has only the cost profile. The values
  end up in shareable files and SQLite does not enforce column types, so escape them.
  `generate_report` additionally takes
  `branch_details_cap_bytes` (default `DEFAULT_BRANCH_DETAILS_CAP_BYTES` = 256 KiB; `report
  --branch-details-cap-bytes`) and `compression_step_threshold` (default
  `DEFAULT_COMPRESSION_STEP_THRESHOLD` = 50 steps, at or above which the tape data is gzip-embedded).
  `web/report.html` also ships a Timeline scrubber (play/pause + a tick-per-exchange slider).
  **Ids in URLs.** Run and branch ids are free text: `web/report.html` builds run URLs with
  `_runApiUrl`, redirects quote the id, and the `/api/run` and `/api/branch` routes use
  `{...:path}` because `%2F` is decoded before routing (`/related` is registered before the
  bare branch route).
  `server.py` additionally exposes: click-to-fork endpoints `POST /api/run/{id}/fork
  [/estimate]` (gated by `fork_allowlist.py`'s allowlist plus an explicit `confirm: true` and a
  `max_usd` cap, default 5.0, checked against the single-fork estimate -> HTTP 402 if exceeded;
  409 for a content-redacted or redactor-recorded tape, an unresolvable matcher or a diverging
  agent; never on by default; 400 for an out-of-range step, invalid base64 or a replacement that
  is neither a JSON object nor SSE, 422 (error type only) when the agent fails on it, 503 with no credential for
  a live tail, 502 with type and status only when that API call fails); `GET /api/branch/{run_id}/related` (`store.py`'s
  `branch_descendants`/`branch_ancestors`/`branch_siblings`); `GET /otel/{trace_id}
  [/{span_id}]` (`interop.py`'s `locate_trace`/`locate_span_step` — an OTel exemplar
  back-link redirecting to the report view, localhost-only); `GET /api/checkpoint/tail`
  (`live.py`'s `tail_checkpoint`, a live-tail SSE endpoint over an in-progress
  `checkpoint.py` recording — read-only; `web/report.html` watches it at `/?checkpoint=<path>`; `path` must resolve
  inside a directory allowlisted via `serve --allow-checkpoint-dir`, repeatable, else 403 —
  `checkpoint.py`'s `resolve_confined_checkpoint_path`); and `GET /runs`
  (`web/runs.html`, a plain multi-run dashboard/picker linking to `/?run_id=`, plus a
  checkpoint-path form and a corpus-blame panel fed by `GET /api/corpus`: both methods'
  regressions at z>=2.0 with 3+ history points, and the top 20 responsible edges).
  `report_session.py`'s session fork-board (`web/session_report.html`) is a separate
  template reusing `report.py`'s helpers, not part of this file.
  **Live tail.** `/?checkpoint=<path>` (ignored in static reports or with `run_id`) streams
  into the Timeline through `EventSource`, closed on `done`, `error`, Stop and `pagehide`;
  Resume reconnects from the last `seq`. Observation only. Its state lives in `_tail`, never
  as new `DATA` keys.
  **Keyboard shortcuts.** The document-level listener (`TF.keys`, and `_boardKeydown` in
  `session_report.html`) ignores typing targets, `defaultPrevented` or composing events,
  Ctrl/Meta/Alt chords (Alt/AltGr-typed `[`/`]` excepted) and Space on a button or summary.
  A widget with its own keys calls `preventDefault` and ignores browser chords.
  **Workbench shell (`<!-- TF:shell -->` in `web/report.html`).** The page is a
  three-region layout: a collapsible left rail (`#rail-left`, Timeline), a fixed
  center panel (`#detail-panel`, Exchange Detail), and a collapsible right rail
  (`#rail-right`) whose `role="tablist"` switches between Blame/Forks/Cost
  (`selectRailTab`) — each tab a `hidden`-toggled `rail-tabpanel`, so exactly one
  of `#blame-panel`/`#forktree-panel`/`#cost-panel` is visible at a time. Either
  rail collapses to a 36px `.rail-expand` strip (`toggleRail`) with a
  `writing-mode: vertical-rl` label, and both stack full-width on narrow
  viewports (`@media` in the `<style>` block) instead of squeezing. Color is
  driven entirely by CSS custom properties (`--surface`/`--text`/`--border`/
  `--blue`/… ) redefined once under `[data-theme="light"]`; an inline
  pre-paint script reads `localStorage`, falls back to
  `prefers-color-scheme`, and stamps `<html data-theme>` before first paint to
  avoid a flash, and `#theme-toggle` (`toggleTheme`) flips it at runtime. No
  new JS library, no CDN — same vanilla-JS discipline as the rest of this file.
- `wire.py` / `synthetic.py` — Anthropic wire-format builders and the offline
  Scripted/FaultAware fake transports, in the **package** so production never imports from
  `tests/`; `tests/fakes.py` re-exports them.
- `replay.py` — `ReplayVerifier` (per-tape) and `run_fixture_corpus_check()`, which extends
  the `validate --check` idea to plain replay: gates a committed tape corpus
  (`experiments/replay_fixtures/` + its `manifest.json`) by asserting both bit-exact replay
  and a `digest()` match per fixture — `tracefork replay --check <dir>` (an empty corpus fails). `fixtures.py` holds
  the tiny deterministic agents the corpus is built from (kept out of `validate.py` so the
  corpus doesn't couple to fault-testing concerns); `scripts/gen_replay_fixtures.py`
  (re)generates the corpus offline. For a marked tape with draws, `verify()` serves
  `uuid.uuid4` from them while the agent runs, and passes `nondet=` (the tape's
  `ReplayNondet`) to an agent that declares it (on an unmarked tape only if required);
  `bit_exact` still speaks of requests only. `fork`/`blame`/`tournament`/`evals` do not do
  this yet: they call `agent_fn(client)`, so an agent with a required `nondet` cannot be
  forked. `ReplayVerifier.verify()` also runs an opt-in provenance
  check: if the tape's `provenance` (see `tape.py`) is non-empty and recorded a
  `matcher_name`, a mismatch against the matcher actually used at replay raises a distinct
  `ProvenanceMismatchError` instead of a generic byte-diff divergence; empty provenance
  skips the check entirely. `replayed_fingerprint` is `Tape.digest()` over the requests
  made (in the matcher's stored form) and responses served, with draws and tool frames
  copied from the recording, so `fingerprints_match` can be false while `bit_exact` is true
  (changed bytes a coarse matcher accepted; a refused extra request is a divergence even if
  the agent swallows the error); both HTML
  templates then show "matched, fingerprint differs". `matcher_for_tape(tape, supplied)` is how the CLI, corpus check
  and session rollup pick the matcher: supplied (names must agree), else registered, else
  an ASSUMED `safe_defaults().matcher()` for a `"redacted"` tape (redactor rules are never
  stored; hashes still have to match exactly). `verify_for_artifact` raises
  `AssumedRedactorError` rather than let `report`/`receipt`/`session board` write a
  divergence found under an assumed redactor. `is_forensic_only(tape, matcher)` is the one
  rule for content-redacted tapes: `verify()` sets `VerificationResult.forensic_only`, and
  `verification_result_to_dict` then publishes `bit_exact: false, forensic_only: true`.
- `certificate.py` — `ReplayCertificate`, a frozen dataclass whose `strength`
  (`UNVERIFIED`/`HASH_MATCHED`/`BIT_EXACT_FULL_REPLAY`) is constructor-enforced against its
  own `matched`/`total`/fingerprint fields (`ProofEnvelopeError` on overclaim) — a typed
  ceiling on the bit-exactness claim instead of a bare boolean a caller could misreport.
  `HASH_MATCHED` requires `0 < matched <= total`.
  `certificate_from_verification(result, tape)` is the sole producer wired to real data,
  recomputing the recorded fingerprint from `tape.digest()` rather than trusting `result`'s
  own field. Additive only: `VerificationResult.certificate` defaults to `None` and
  `ReplayVerifier.verify()` never sets it; `tracefork replay`/`verify` attach one and print
  an extra receipt line, every other caller is unaffected.
- `receipt.py` — `build_trust_receipt(tape, replay=, validate_report=,
  bench_report=)` is pure composition, no new engine logic: a JSON-safe,
  in-toto-Statement-shaped (subject-by-digest + predicate, unsigned today,
  upgradeable to DSSE later) dict combining `tape.digest()[:16]`/`boundary`/
  `content_redacted` with already-computed evidence — a fresh ($0)
  `ReplayVerifier.verify()` result (via `verification_result_to_dict`, the
  same conversion `cli.py`'s `report` command already applies) plus the
  parsed `validation_report.json`/`bench_report.json` dicts `validate`/
  `bench` already write. Any evidence left `None` renders as an explicit
  `{"available": False}` marker, never an omitted key or a defaulted
  "verified" claim. `build_shield_json(receipt)` derives a Shields.io
  endpoint-badge dict: green (`brightgreen`) only when replay is bit-exact
  AND validate's `overall_top1_precision` clears the same 0.7 bar
  `cli.py`'s `validate` command already prints against AND its negative control is present
  and below `constants.VALIDATE_CONTROL_THRESHOLD` AND `fingerprints_match` is not `False`, red on a detected
  replay divergence, yellow otherwise — a `content_redacted` tape (see
  `redact.py` / tracefork-bge.20) never badges green regardless of the
  other evidence. The badge message embeds the receipt's own fingerprint
  prefix so a stale badge is visible at a glance. `tracefork receipt`
  (mirrors `report`'s run_id/--tape/--agent loading) is the CLI surface,
  writing `receipt.json` (+ an optional Shields.io badge JSON via
  `--shield-output`); offline/$0 — it only re-runs replay and reads
  already-generated JSON off disk, never triggers a live blame call.
- `release_receipt.py` — `build_release_receipt(version=, test_summary=, coverage_summary=,
  validate_report=, bench_report=, replay_corpus=, calibration=)` mirrors `receipt.py`'s
  exact philosophy at the repo/release level instead of the tape level: pure composition over
  already-computed (or freshly, $0-computed via `replay.run_fixture_corpus_check`/
  `ci_calibration.run_calibration`) evidence, never a parallel reimplementation. Any evidence
  left `None` renders as an explicit `{"available": False}` marker, never an omitted key or a
  defaulted "passing" claim. The composed body hashes (canonical `json.dumps(sort_keys=True)`
  → sha256) into `receipt_digest`, the same Merkle-style content-address idiom as
  `Tape.digest()`/`fork.py`'s `branch_digest`. `sign_release_receipt(receipt, signing_key=)`
  HMAC-SHA256-signs it when `TRACEFORK_RELEASE_SIGNING_KEY` is set — documented honestly as
  a symmetric attestation, **not** a DSSE/asymmetric signature; `verify_release_receipt_
  signature()` recomputes the digest from the body before checking the HMAC, so an edited
  receipt fails. `tracefork release-receipt <version>` writes the signed
  receipt to `docs/release_receipts/<version>.json` (exit 1 if the replay corpus or
  calibration sweep isn't clean).
- `proxy.py` — `RecordProxy`/`ReplayProxy` (wired into FastAPI apps via
  `build_record_app`/`build_replay_app`) are a **localhost base-URL record/replay proxy**
  for clients the in-process httpx seam can't reach (curl, Node, Go, non-wrapped Python):
  point the client's `base_url` at `http://127.0.0.1:<port>` instead of the provider.
  Record forwards to a real (or, in tests, injected-fake) upstream and tees request+response
  bytes into a `Tape`, streaming SSE chunk-by-chunk while forwarding; replay serves recorded
  bytes with **no upstream**, matching each request to its recorded exchange by
  `matcher.py`'s existing `RequestMatcher` fingerprint and then by method and
  percent-decoded path, where the tape recorded them (never the host; an in-process tape's
  path may differ by a leading prefix; `match_url=False` skips the path; the query string is
  not checked under body-only matchers). Another method or path, an unrecorded request, or a
  real body change is a hard HTTP 502. With `tape_path=`, record mode appends each exchange
  to the file as it completes (`Tape.append_to_file`), and `cli.py` saves on SIGINT/SIGTERM
  (SIGTERM is re-raised after the save), writing to a new sibling file if the tape was
  changed by someone else. Both apps run `local_guard.LocalGuard` on `Host`
  (`--allow-host` adds names). Identical requests are served in recorded arrival order
  (separate connections can still arrive differently; completion order is not reproduced).
  Reuses `tape.py`/`matcher.py` unchanged — no in-process
  `NondetSource` exists on this path, so a proxy-recorded tape (`Tape.boundary =
  constants.PROXY_BOUNDARY`) sits outside the full single-process determinism boundary; see
  the module docstring and README → Localhost record/replay proxy.
- `bedrock_transport.py` — `BedrockTransport`, the botocore `before-send` record/replay
  seam (positional walk). Records and replays status, content type and `x-amzn-errortype`
  (botocore takes the exception class from it); the response body object reaches a real EOF.
- `adapters/` — opt-in framework adapters (`bind()` routes a framework's LLM client
  through the *existing* `TraceforkTransport`/`NondetSource`; `on_step()` maps a
  framework callback/event to a neutral `Step`/`StepDAG` overlay — observer-only,
  never a second capture path). `base.py` owns the protocol/registry, the shared SDK-client
  injection (`sdk_transports`/`inject_sdk_clients`: sync vs async is read from the client's own
  HTTP client; in record mode a missing side raises only if used) and `_bind_nondet`: with
  `patch_uuid=True` record logs `uuid4` draws (only on an empty or already-marked tape, never
  twice inside a `Recorder`) and replay serves them, so `teardown()` follows either mode.
  A replay `bind` that replaced no client raises (`BindError` via `require_injection`; a bare
  `object()`/`None` target is exempt outside `adk.py`/`crewai.py`), and `owns_attr` skips names
  a wrapper only forwards through `__getattr__`. `build_http_clients` records through the
  transport underneath an earlier adapter bind, so re-binding never nests tapes. `_upstream.py`
  lets `adk.py`/`crewai.py` record through one shared transport pair while each bound client
  keeps its own proxy/TLS/transport settings. `openai_agents.py` refuses the websocket Responses
  transport. Its `uuid_packages =
  ("agents",)` covers the SDK's random `prompt_cache_key`, and `bind_default_client` needs
  `adapter=` for it. `pydantic_ai.py` writes `Provider._client` (`client` is read-only) and
  shadows `_set_http_client` so re-entering the agent cannot swap the injected client out;
  `langchain.py` (`ChatOpenAI`/`ChatAnthropic` + a tape-backed LangGraph
  checkpointer), `openai_agents.py` (defensive client-attribute injection +
  `agents.set_default_openai_client()` + a `TracingProcessor`),
  `crewai.py` (LiteLLM's `client_session`/`aclient_session`, flushing LiteLLM's cached
  clients at bind; only LiteLLM's OpenAI/Azure paths read them, and CrewAI's native providers
  bypass LiteLLM unless the `LLM` has `is_litellm=True`; because the bind is global, replay
  raises for a non-litellm target and, until `teardown`, refuses model-API paths leaving through
  real httpx/httpx2/aiohttp/requests/botocore transports — path-based, not a sandbox — + a
  `crewai_event_bus` listener), `autogen.py` (defensive
  client-attribute injection + an `InterventionHandler` message-level seam), and
  `adk.py` (Google ADK: candidate-path injection into the `google-genai`
  `BaseApiClient`'s private `_httpx_client`/`_async_httpx_client` — reached
  through the target itself, a `genai.Client`, an ADK `Gemini` model wrapper, or
  an `LlmAgent`/`Runner`/`App`/`Workflow` with everything it holds (sub-agents, agent tools,
  graph nodes), string models
  pinned to their resolved instance; it also sets google-genai's custom-transport option and
  raises at bind if the SDK would still send around httpx (aiohttp, google-auth), since
  replay must never reach the live API, and likewise raises in replay when a model cannot be
  bound; a chat-completions `ApigeeLlm`'s own client is swapped too, and Vertex token refresh is
  stubbed in replay; Live/websocket calls are not covered — + a
  `BasePlugin` registered once on the `Runner` for agent/model/tool before/after boundaries) are the concrete adapters, each its
  own optional extra with every framework import guarded, so `import tracefork`
  and the whole offline suite work with none of them installed. CI's `adapter-extras` job
  runs each extra's module plus `tests/test_adapters_real_packages.py`, and fails a leg unless
  the real-package tests in its `required` matrix field ran and passed. Where a
  framework's exact internal attribute names/event shapes aren't a documented
  stable API, injection is defensive (a short candidate list, never one
  hard-coded name) — see each module's docstring. `pydantic_ai.py` (Pydantic AI: `bind()` injects into the async openai/anthropic client its
  `Model`/`Provider` holds, via a candidate-path walk; `on_step()` accepts the neutral node
  shape) is a sixth concrete adapter, and `shepherd.py` is a seventh,
  OpenAI-path-only adapter for the Shepherd agent framework — since there is no
  published `shepherd` package to
  `pip install`/guard against, it ships with no `shepherd_available()`/`require_shepherd()`
  guard and no real-framework test tier, validated entirely against a synthetic double
  (`TraceforkShepherdCore`) shaped like Shepherd's `OpenAIProvider`; `bind()` only routes
  that OpenAI-path client (Shepherd's Claude/OpenCode providers are explicitly out of scope,
  stated in `bind()`'s own `notes` field).
- `coverage.py` — determinism-coverage report for an already-loaded `Tape`:
  `tape_draw_coverage` tallies `nondet.py`'s five draw kinds
  (`clock`/`uuid`/`random`/`env`/`read_file`, only kinds that occurred — no zero-filled
  entries) and whether concurrency (`async_batches`) / `BoundaryGuard`
  (`provenance["boundary_guard"]`) were recorded/active; plus, given the
  agent's source *text*, `scan_source_for_nondeterminism_calls` is a
  best-effort `ast.parse`-only lint (never imports/executes the source) for
  call sites shaped like what `boundary_guard.py` itself patches
  (`Thread.start`/`Popen.__init__`/`random.random`/`time.monotonic`/
  `time.sleep`) vs. that module's own documented, permanent exclusions
  (`datetime.datetime.now()`/`time.time()`, always informational, never a
  violation regardless of guard state). `tracefork coverage <tape>
  [--agent-source FILE]` is the CLI surface. Read-only: never touches
  `Tape.digest()`/`to_bytes()`/`from_bytes()`.
- `selfaudit.py` — an architecture-fitness gate: `audit_package(package_root)`
  `ast.parse`-scans (never imports/executes) every `.py` file under `src/tracefork/` for
  direct calls to the exact 5 call-shapes `BoundaryGuard` patches
  (`Thread.start`/`Popen.__init__`/`random.random`/`time.monotonic`/`time.sleep`) plus
  `uuid.uuid4` (patched globally by `recorder.py`, not `BoundaryGuard`, but the same class of
  violation), outside a tiny, comment-justified `SANCTIONED_CALL_SITES` allowlist
  (`store.py`'s `uuid.uuid4().hex[:12]` id generators, the sandbox broker's `Popen`/
  `time.monotonic`, and the sandboxed child's parent-watch thread). Turns the prose invariant
  ("tracefork's own source never bypasses `NondetSource`/`BoundaryGuard`") into a
  machine-checked one, reusing `coverage.py`'s existing `_call_path` dotted-path resolver
  rather than duplicating it. Same best-effort scope limits as `coverage.py`'s own lint
  (misses aliasing/indirection). `python -m tracefork.selfaudit` (exit 1 on any violation or
  an empty scan) runs as its own step in `scripts/e2e.sh` and `.github/workflows/ci.yml`; its
  clean-tree test and negative control are both in `tests/required_test_ids.txt`.
  Two known calls the scan does not see: `adapters/base.py`'s aliased `_uuid_module.uuid4()`
  step-id fallback, and `basis.py`'s `subprocess.run` (best-effort git SHA lookup).
- `cli.py`'s storage errors: `_exit_on_storage_error` turns a damaged, truncated, foreign,
  missing or unreadable tape or store into one line and exit 1, and leaves programming
  errors their traceback. Commands open a store only through `_open_store_or_exit`, which
  never creates one unless `create=True` (`bundle-import`; `serve` skips the check for a
  missing path) and probes an existing file read-only first. `_StorageErrorGroup` covers
  damage met later, only for errors raised inside `tape.py`/`store.py`.
- `cli.py` — Typer entry point for all top-level commands: `replay`/`verify`/`fork`/
  `coalition-fork`/`diff`/`converge`/`conflicts`/`settlement-diff`/`report`/`receipt`/
  `release-receipt`/`serve`/`blame`/`tournament`/`validate`/`bench`/`export`/`ingest`/
  `prune`/`proxy`/`coverage`/`corpus-blame`/`locate`/`query`/`bundle-export`/`bundle-import`,
  plus the `branch` sub-app (`descendants`/`ancestors`/`siblings`, see `store.py`) and the
  `session` sub-app (`create`/`spawn`/`show`/`board`/`cost`/`divergence`/`record`/`replay`/
  `fork`/`blame`/`cross-blame`/`chaos`/`serve`) for `store.py`'s orchestration-session/
  spawn-lineage schema. `fork`/`coalition-fork`/`session fork` take `--budget` (an estimate
  check run before the agent, not a hard cap). `fork`/`coalition-fork` gain repeatable `--writable-root`/
  `--allowed-host` flags building a `ConfinementSpec` (forwarded as `confinement=`), catching
  `ConfinementViolationError` and printing `confinement_diagnostics.diagnose_confinement`'s
  fields before exiting 1. `blame` gains `--field <path>` (routes to
  `field_oracle.FieldDiffOracle` instead of `StringMatchOracle`), prints
  `BudgetGovernor.confinement_risk`'s disclosure line, and additionally writes a
  `narrative.explain_blame_report` markdown companion. Every command that replays or forks
  a tape takes `--matcher` (a registered name, or `pkg.mod:attr` naming a `Redactor`,
  `RequestMatcher` or zero-argument factory). `fork`/`coalition-fork`/`blame`/`tournament`
  refuse content-redacted tapes. `fork`/`coalition-fork` persist new exchanges, so they also
  refuse an assumed redactor (`--matcher` must name it), and, like click-to-fork, any tape
  `redact.shows_redaction` flags unless the matcher carries a redactor (tapes too old to have a
  marker or `matcher_name` are flagged by the `REDACTED` placeholder); `blame`/`tournament` persist only
  scores, and under an assumed redactor run a $0 replay check before any spend.
  `replay`/`verify`, `replay --check`, `session replay`/`divergence` report a
  content-redacted tape that matched as forensic only and exit 1. `replay`/`fork`/`coalition-fork` all
  print a non-fatal `basis.format_basis_drift_warning` when a tape's recorded build
  (`basis.py`) differs from the current one. `report` additionally embeds `causal_edges`/
  `branch_details`/`shapley`/`cost_profile`/`causal_closure` (see the `report.py` entry
  above) when loaded via `run_id`. `serve` gains `--allow-fork-agent name=module:fn`
  (repeatable), wiring `fork_allowlist.py`'s allowlist into `server.py`'s click-to-fork
  endpoints.

`src/tracefork_spike/` holds the original Spike 0 (`fake_llm.py`, `agent.py`, `spike.py`, plus
its own self-contained `nondet.py`/`tape.py`/`transport.py`):
record → save → load → replay → verify + negative control, with its own tests.

Most test files prove ONE module (or one seam) in isolation. Two are deliberately
cross-module, added once every feature bead had merged: `tests/test_e2e.py` chains
record → `TapeStore` save/load → replay → fork → blame → validate through the SAME
tape at every stage (not fresh fixtures per stage), plus the negative control,
asyncio-concurrency determinism, and every cross-feature path (MCP/tool exchanges
sharing a tape with LLM exchanges, redaction, OTel/OpenInference export→ingest,
plugin-registry resolution, `BoundaryGuard`, `divergence.py` diagnostics, the
base-URL proxy, `bench`, and the Bedrock/OpenAI/Gemini provider seams with their
documented scope boundaries called out explicitly, not papered over) — all
offline/$0. `tests/test_cli_smoke.py` invokes every one of the CLI
subcommands and asserts its real exit code; `serve`/`proxy record`/`proxy replay`
call `uvicorn.run()` directly, so those are driven by monkeypatching `uvicorn.run`
to a no-op (proving the CLI's own wiring without binding a socket) plus a
`TestClient`/ASGI-transport hit against the underlying FastAPI app for actual
serving behavior. `scripts/e2e.sh` runs the whole gate — sync, lint, format,
mypy, README link check, tests+coverage (+junit), doc test-count check, executed-evidence
check, `validate --check`, `replay --check`, `bench`, build+twine, wheel smoke
— as one script with a single PASS/FAIL verdict. Both test files are additive
only: zero-diff over `transport.py`/`tape.py`/`fork.py`/`blame.py`/`matcher.py`.
`scripts/check_executed_evidence.py` is the executed-evidence CI sentinel
(tracefork-bge.25): both `scripts/e2e.sh` and `.github/workflows/ci.yml` run
pytest with `--junit-xml=junit.xml`, then this script cross-checks the
JUnit report against `tests/required_test_ids.txt` (a curated
classname::name manifest of this repo's most safety-critical tests — the
negative control, `Tape.digest()`/round-trip tests, bench's
`unexpected_failures` regression, the `ReplayCertificate` negative control,
checkpoint/bundle round-trips, the Hypothesis property tests, and the real
`uv build` packaging tests) and hard-
fails (exit 1) if any required id is absent or present-but-skipped, so a
narrowed `-k` selection or a silent skip can no longer pass CI/e2e green on a
bare 0 exit code alone. Pure stdlib `xml.etree.ElementTree` parsing of a
report pytest itself just wrote in the same run (not untrusted input) — see
the module's own docstring for that trust-boundary note. Renaming/removing a
manifested test is a maintenance obligation: update the manifest in the same
change, or the sentinel correctly starts failing.

## Invariants / conventions

- **Offline and $0 is non-negotiable** for the whole test suite, the spike, `validate`,
  and the demo — no key, no network. The synthetic transports (`synthetic.py`) are the
  seam; add to them rather than reaching for the real API. Two documented exceptions:
  a real run's live tail (`blame`, `tournament`, a fork before the last step), and `tests/test_wheel_smoke.py` (no key, but a
  real `pip install` of the wheel's dependencies by design — see
  `scripts/wheel_smoke.py`'s module docstring for why `--offline` doesn't work there).
- **The agent must read time/ids/random only through `NondetSource`** — any direct
  `datetime.now()` / `uuid` / `random` breaks the determinism boundary and the
  bit-exactness claim. `BoundaryGuard` (opt-in, default off) turns a subset of these
  violations (thread/subprocess spawn, direct `random`/`time.monotonic`/`time.sleep`) into
  a loud record-time error instead of a mysterious later replay failure — see
  `boundary_guard.py` for exactly which calls it can and can't intercept.
- **The verifier proves, not asserts** — every request body is hash-checked against the
  tape; the negative control must keep failing (drift detected) or the proof is vacuous.
- **Declared determinism boundary (v1):** single-process (sync **or** asyncio), clock +
  id nondeterminism captured through `NondetSource`, **plus concurrency-graph determinism**
  — the completion order of concurrent asyncio fan-out is recorded and re-imposed on replay
  (see `transport.py`), so `gather`/`TaskGroup` agents replay bit-exact, not just
  single-call-at-a-time ones. Threads/subprocess are out of scope; fork and blame
  additionally assume the agent rebuilds its prefix deterministically (the property replay
  proves) — see `SPIKE0.md`.
- **No `Co-Authored-By: Claude` trailer** on commits in this repo (public portfolio repo,
  sole-author attribution).
- **Model IDs / pricing / SDK usage:** consult the `claude-api` skill before writing or
  editing any Anthropic integration code rather than relying on memory.
- `docs/superpowers/`, `.beads/`, `planning/` are gitignored local scaffolding (but
  `docs/demo.png` is committed). Runtime artifacts (`store.db`, `report.html`,
  `blame_*.json`/`blame_*.md`, `tournament_*.json`, `validation_report.json`,
  `bench_report.json`, `export.json`, `junit.xml`, `examples/demo_report.html`) are gitignored.
- **`main` only moves via a merged PR — no direct commits to `main`, no local `git merge`
  into `main` followed by a push.** Every change lands on a branch, gets pushed, and goes
  through a pull request; CI runs on the PR (catching platform/matrix differences a local
  run can miss) before anything reaches `main`.
