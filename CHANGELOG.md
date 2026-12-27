# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- An experimental, opt-in production recorder (`tracefork.production`) with a written contract
  (`docs/production-sdk-contract.md`): fail-open, sampled, redacted before disk, spooled locally
  and exported in the background. No hosted backend. (#58)
- A design for the hosted data model (`docs/hosted-data-model.md`); no hosted code. (#59)
- An offline comparison with AgentReplay and agent-replay (`docs/comparison.md`,
  `examples/comparison/`), and re-verified competitor claims in the product plan. (#61)
- An opt-in OS sandbox for forks (`--sandbox` on `fork`, `coalition-fork` and `session fork`, or
  `ForkEngine.fork(sandbox=)`): the agent runs in a child process under macOS Seatbelt or Linux
  Landlock plus seccomp, with no network and no credentials. The parent makes the model calls and
  allows only what the recorded run used. It fails closed. `blame`, `tournament`, `eval` and
  click-to-fork do not use it yet, and a kernel bug still escapes it; see the README for its
  limits. (#57)
- A prototype of joint coalition blame over a two-run session with one spawn
  (`docs/cross-tape-blame-spec.md`), offline and internal. (#56)
- `BlameEngine.shapley_rank(detect_conjunctions=True)`: an opt-in but-for check that credits
  the earlier half of a conjunction on a strictly sequential tape (`but_for_score`,
  `ShapleyReport.conjunction`). It measures necessity relative to the failing prefix, not a
  Shapley value; `shapley_value` is unchanged, only one pivot is tested, and it adds trials
  that `BudgetGovernor.estimate` prices. Off by default. `tracefork bench` uses it and now
  resolves 11/11. (#52)
- Live checkpoint tail in the web UI: `/?checkpoint=<path>` (or the path box on `/runs`)
  streams an in-progress recording into the Timeline. Read-only; the directory must still be
  allowlisted with `tracefork serve --allow-checkpoint-dir`. (#55)
- A corpus-blame panel on `/runs` (regressions and top responsible steps), backed by the new
  `GET /api/corpus`. (#55)
- `tracefork eval propose` drafts an eval case from a run's stored blame results, and
  `tracefork eval run` re-runs confirmed cases against an agent, with a `--budget` check for
  `--live`, a `--baseline` regression test (Fisher and sign tests, Benjamini-Hochberg) and
  `--min-pass-rate`. Datasets are versioned plain data holding minimised tapes (no
  tool exchanges, URL queries, or environment or file draws); prompts and responses are kept
  verbatim. Undefined trials count against the version that had them. (#60)
- The architecture self-audit now runs as its own step in `scripts/e2e.sh` and CI
  (`python -m tracefork.selfaudit`, exit 1 on an unsanctioned call or an empty scan).
- The Forks panel now draws every fork-of-fork level as a collapsible,
  keyboard-accessible tree instead of only a run's direct branches. A nested
  branch's step-aligned diff is taken against its own parent run.
  `GET /api/run/{id}` and `tracefork report <run_id>` gain an additive
  `nested_branches` key (`TapeStore.nested_branches`). (#54)

### Changed

- `anthropic` 2.x is now supported (`>=1.0,<3`), and the lockfile tests against 2.25.0. SDK 2.x
  sends API version `2026-10-21`, which rejects `temperature`/`top_p`/`top_k` with a 400, so an
  agent that sets them needs updating (or `anthropic<2`) before a live `fork` or `blame`.
  Existing tapes replay unchanged, except that a tape recorded on 1.x with the opt-in
  `anthropic-headers` matcher diverges on 2.x because the version header differs. (#48)

### Fixed

- Sandboxed forks on macOS can no longer replace their writable directory with a link, which could
  have misdirected a later cleanup. The command also warns about anything it could not list.
- Loading a tape is capped at 2 GiB decompressed (`TapeTooLargeError`; raise it with
  `max_decoded_bytes=` or `TRACEFORK_MAX_DECODED_TAPE_BYTES`).
- `save_tape` and `save_branch` warn (`TapeMetadataWarning`) when a save with the same digest
  differs in metadata that is not written.
- Content redaction honours `OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT`; if the older variable is
  also set, both must ask for capture.
- Many overlapping recorders no longer make the host's `uuid.uuid4()` raise `RecursionError`.
- `replay` and `verify` report a refused extra request as a divergence even when the agent hides
  the error. `fingerprints_match` is now computed from the requests made and responses served, so
  it can differ from `bit_exact`; a mismatch never badges green. (#70)
- `fork`, `coalition-fork`, rebase, `blame`, `tournament` and `eval` give the agent its recorded
  `nondet` source and `uuid4` values, then fresh ones after the divergence, which a fork keeps on
  its delta tape.
- Release-receipt verification recomputes the digest, so an edited receipt no longer verifies.
- `ReplayCertificate` rejects more matches than there are exchanges.
- Click-to-fork answers 400 or 422 for a replacement response it cannot use, and logs where the
  agent failed.
- The mutation-testing pass runs again (mutmut 3.6.0), and a broken or empty run fails its job.
- Saved tapes no longer carry an unread `schema_version` row. (#72)
- Security: the live server and both proxies refuse a `Host` that is not loopback
  (`proxy --allow-host` adds names), the server refuses cross-origin POSTs, and the proxies
  refuse requests made by another web page.
- `proxy replay` matches method and path as well as body, and serves the recorded status and
  content type, so another request's response or a 429 replayed as 200 is no longer possible on
  new tapes. Query strings are not checked under the default matcher.
- `proxy record` saves each exchange as it completes and on SIGTERM, and never overwrites a tape
  someone else changed.
- Bedrock replay serves the recorded status, content type and error type. Tapes recorded earlier
  still replay as 200 and need re-recording. (#71)
- Tape format v9 records request methods and the response headers replay needs. Older tapes load;
  older builds refuse v9 files. Crash recovery keeps response status, content type and headers.
- `tracefork report <run_id>` shows the run's stored blame and Shapley results. Shapley necessity
  and sufficiency scores are stored, and left out where they were never recorded.
- Report keyboard handling: arrow keys move one exchange, Space activates a focused button, and
  browser shortcuts are left alone. A fork-tree node that is both necessary and sufficient keeps
  its own ring.
- Runs and branches whose ids contain `#`, `?`, `&`, `%` or `/` open correctly.
- `session cost` and `session board` stay inside their own session. `session record` is all or
  nothing, `--spawn-step` must exist in the parent tape, and a stored bad step or a very deep
  spawn chain no longer drops or crashes the cross-tape order.
- Sessions and spawn edges are timestamped, and duplicate edges are read once.
- `query tree` and `query causes` report an unknown run id; other commands list the runs there are.
- Loading a tape verifies every blob against its sha256 and raises `CorruptTapeError`. This
  detects corruption and casual edits, not someone who recomputes the hashes.
- A failed `Tape.save` leaves the previous tape intact, and readers never see a partial one.
  Loading tapes from several threads no longer crashes the interpreter.
- A checkpoint path holding an unfinished recording is refused (`CheckpointInUseError`) instead
  of mixing two runs.
- `prune` skips runs that belong to a session and says so, instead of failing. Pruning a
  re-imported run works, and every distinct archived version is kept (older stores are migrated
  on the next prune).
- `bundle-export` no longer writes into an existing file unless it already holds exactly that
  bundle, so re-exporting to the same path after adding branches is refused.
- `settlement-diff` lists the tool calls a forked branch requested under `requested_calls`,
  marked as having no recorded result.
- `conflicts` reads streamed and non-Anthropic tool calls, and exits 3 instead of printing PASS
  when a response could not be fully read.
- `diff`, `conflicts`, `settlement-diff`, `converge` and `query diff` refuse a branch forked from
  another run; `diff --step` outside both tapes is an error instead of "identical".
- Damaged, foreign, missing or unreadable tape and store files print one line and exit 1, and
  read commands no longer create a missing store. `corpus-blame` and `prune` now exit 1 for one.
- `read_file` draws refuse non-regular files and bound the read itself; non-UTF-8 environment
  values can be saved and replayed.
- Framework adapters no longer let a replay reach a live provider unnoticed. A replay `bind`
  that cannot take over the target's client raises `BindError` or `RuntimeError` instead of
  leaving a note. That covers wrapped models, LangChain models built with their own client, the
  Agents SDK websocket transport, ADK models that would use aiohttp, and Apigee models.
- ADK: `bind` covers sub-agents, agent tools, `Runner`, `App` and `Workflow`; each client records
  through its own proxy and TLS settings; replay never refreshes Vertex credentials.
- CrewAI: replay refuses recognised model calls that bypass litellm's OpenAI and Azure sessions;
  recording works with default sessions, gives litellm its own sessions back at `teardown`, and
  steps now carry LLM and tool outputs. The `crewai` and `autogen` extras install the clients
  their adapters need.
- Pydantic AI: `bind` works on real models, providers and agents.
- Adapter recordings replay with default arguments: record mode logs `uuid4` draws (call
  `teardown()` after recording too), and works with only a sync or only an async client.
- `export` and `ingest` detect each exchange's provider and accept `--provider`. Ingesting a
  non-empty input with no LLM step is now an error, and bad input is reported in one line.
- The cost profile prices each exchange by its own provider, model and recorded usage.
- The CLI loads the plugins named in `TRACEFORK_ALLOW_PLUGINS`; a missing or broken one stops the
  command. Oracle plugin classes are registered without being instantiated.
- `fork`, `coalition-fork`, `session fork` and click-to-fork now use your `ANTHROPIC_API_KEY` or
  `ANTHROPIC_AUTH_TOKEN` for the live tail instead of a placeholder, so **forking before the last
  step now bills your account**. A new `--budget` option checks the estimate first (it is not a
  hard cap). `ForkEngine` calls that omit both `api_key` and `post_fork_transport` do the same.
  With no credential they raise `MissingCredentialError` before sending anything. `blame`,
  `tournament` and `shapley_rank` no longer send placeholder or altered keys.
- Identical concurrent requests now replay with the response each task got at record time, in the
  async transport, the proxy and crash recovery. Tape format v8 records request arrival order;
  older tapes keep completion order.
- An agent's own draws now replay: `Recorder` and `AsyncRecorder` leave out the SDK's
  idempotency-key uuids and expose `nondet`, and `replay`/`verify` supply it.
- `tournament` no longer declares a significant winner between identically performing variants.
- Pre-flight cost estimates price each tail call by its own recorded usage, on Anthropic, OpenAI,
  Gemini and Bedrock, streamed or not. Some runs are now refused by their budget.
- The fork endpoints return 400, not 200 or 500, for a bad step, an empty run or invalid base64.
- Forks persist all branch metadata, which turns on the parent-drift check (HTTP 409) for new
  branches. (#68)
- `serve` reads `TRACEFORK_FORK_AGENTS` and `TRACEFORK_CHECKPOINT_DIRS`; a malformed agent entry
  is now an error. (#69)
- Security: request URLs are stored without userinfo, query or fragment, and a `Redactor` also
  scrubs secrets from the path, percent-encoded ones included. Older tapes are not rewritten:
  rotate any key that was recorded in a URL.
- Security: every capture seam (in-process, Bedrock, record proxy, tool frames and forks) now
  stores redacted responses, applying every redactor in play. An AWS event stream that does not
  fully decode is stored as `REDACTED`. A secret split across streaming chunks is not caught.
- Security: `ConfinementSpec` now denies writes and other filesystem changes outside
  `writable_roots` by any Python route (`pathlib`, `io.open`, `os.open`, rename, descriptors,
  `sqlite3` and others), and blocks child processes and subinterpreters. Branches tagged
  `declared-allowlist-v1` before this had weaker enforcement. It is still not an OS sandbox.
- `--allowed-host` with a hostname now allows the connection, only to addresses resolved for
  that name. `connect_ex`, `sendto`, `sendmsg` and reverse DNS lookups are checked too.
- `replay`, `verify`, `report`, `receipt`, `fork`, `coalition-fork`, `blame`, `tournament` and
  the `session` commands work on tapes recorded with a `Redactor`, with a new `--matcher`
  option to name it. Commands that save new exchanges require it, and click-to-fork answers 409.
- Content-redacted tapes are reported as forensic only, never as bit-exact, and cannot be
  forked. A tape recovered from a crash checkpoint keeps its redaction markers.
- `validate` no longer scores a hit when no step flips: each fault is planted at two positions
  and must rank first with a positive flip rate. `validate --check` also reports a fault class
  that disappears or has no committed baseline.
- The trust badge is no longer green when the `validate` negative control failed or is missing.
- An empty replay corpus now fails `replay --check`, `verify --corpus` and the release receipt,
  and the executed-evidence check fails on a manifest that lists no test ids.
- The checkpoint tail could report `done` without sending an exchange committed just before
  finalization, and its blocking SQLite reads ran on the server's event loop. (#55)
- The packaging tests now skip with a clear reason, instead of failing, when uv is missing
  or older than 0.9.6 (#47).
- Bundle export/import and `prune()` now keep all branch metadata (`branch_digest`,
  `parent_tape_digest`, `divergence_exchange_digest`, intervened steps, `confinement_tier`)
  instead of resetting it; an existing `store.db` is migrated when opened. As a result,
  `bundle-import` now refuses a branch whose recorded parent tape has since changed, before
  writing anything. Metadata already lost in an earlier import or prune is not recovered. (#67)

### Removed

- The internal `tracefork.checkpoint_stream` module, whose router was never mounted. (#55)

## [1.0.0] - 2026-09-04

See [`docs/stability.md`](docs/stability.md) for what this project's SemVer promise
covers, starting with this release.

**tracefork graduates from Beta to Production/Stable.** This is the first published
1.x release — 0.3.0 was the last version anyone outside this repo has seen — so
everything below landed before a single user was ever on 1.0.0: the original
1.0-readiness hardening pass (defect fixes, security, packaging), a 65-item P2/P3
backlog sweep (exception hierarchy, tape format v7, a formally declared public API
surface, `mypy --strict`, web UI accessibility/security/structure, OTel export
modernization, a new framework adapter), and — the one dependency-breaking change in
this release — a port of the record/replay transport seam onto `anthropic` SDK 1.x
and its `httpx2` transport, which is what actually makes `pip install tracefork` work
today. Suite: 1641 tests collected, 1634 passed (7 skipped), `validate --check` 1.00
top-1 across all five fault classes / 0.00 negative-control flip, `replay --check`
2/2 fixtures, `bench` 10/11 (one documented limitation — see README → Validation
scope), `mypy --strict` and `ruff check` clean, `build`+`twine check` green, and a
clean-venv wheel-install smoke test passing with the real published dependency
versions resolved.

### Breaking

- **Dependency floor: `anthropic>=1.0,<2` and `httpx2>=2.0,<3`** (replacing the
  transitional `httpx>=0.27,<1` requirement this release briefly needed during
  development). anthropic 1.0.0 (2026-08-20) moved off `httpx` onto Pydantic's
  `httpx2` fork, which type-checks `client.copy(http_client=...)` against
  `httpx2.Client` — `recorder.py`'s entire record seam depends on that exact idiom,
  so the port touches every module that subclassed `httpx.BaseTransport`/
  `AsyncBaseTransport`, type-hinted `httpx.Request`/`Response`, or built a client via
  `.copy(http_client=httpx.Client(...))` (`transport.py`, `recorder.py`, `fork.py`,
  `replay.py`, `validate.py`, `proxy.py`, `interop.py`, `bedrock_transport.py`,
  `adapters/base.py`, and 9 more — 18 modules under `src/tracefork/`, plus every test
  file exercising them) — a pure transport-library rename, verified 1:1 against the
  real installed `httpx2` 2.12.0 (`BaseTransport`/`AsyncBaseTransport`,
  `Request`/`Response`, `Client`/`AsyncClient`, the exception hierarchy, and
  `HTTPTransport`'s zero-arg default constructor all match `httpx`'s shape exactly).
  **`Tape.digest()` is unaffected by construction** — `tape.py`/`store.py` never
  imported `httpx` and still don't; the transport seam changed, not the wire bytes or
  the hash. Verified against the committed fixture corpus (`replay --check`: 2/2) and
  the committed validation baseline (no regressions). Two real regressions surfaced by
  adversarial review against the port, both fixed here: `adapters/base.py`'s
  `build_http_clients()` now takes a `client_lib` flavor (`"httpx2"` for an
  Anthropic-SDK-shaped target, `"httpx"` for the still-real-httpx-based
  openai/google-genai/litellm ones every non-Anthropic framework adapter targets —
  `TraceforkTransport`/`AsyncTraceforkTransport` gained a matching `response_cls` so
  both flavors reuse the SAME capture/replay/matching/redaction logic, never a second
  capture path); and `BoundaryGuard`/`AsyncRecorder` now pre-empt two async
  false-positives anthropic 1.x introduced — a platform-resolution thread spawn on an
  `AsyncRecorder`'s first call, and a broader one where asyncio's own event-loop
  scheduling calls `time.monotonic()` on any real suspend (a live call, `asyncio.
  sleep`, not just platform resolution) — `BoundaryGuard` now checks, dynamically on
  every `time.monotonic()` call, whether a live event loop is running and lets the
  call through when one is, so `AsyncRecorder(boundary_guard=True)` is usable for
  genuine async recording. The sync `Recorder` path is unaffected.
- **`Tape.digest()`'s draw hash-chain framing changed** (`tape.py`, `constants.
  DIGEST_CHAIN_VERSION` 1 → 2): a fixed-width sha256 digest now frames each
  draw's `kind`/`value` instead of an unescaped, variable-length delimiter,
  closing a reproduced hash collision where two structurally different draw
  logs hashed equal. **This changes the digest of any recorded tape whose
  `draws` is non-empty** — this is the one release where a fingerprint change
  is acceptable. Tapes with no draws (no `NondetSource` calls at all) are
  byte-identical and unaffected. The versioned tape *envelope*
  (`TAPE_FORMAT_VERSION`) moved to v7 in this release (see Added below) but every
  pre-1.0.0 tape still loads and replays with zero upcast/re-record needed; only its
  `digest()` value may differ if it has draws. If you have committed/pinned tape
  digests from a pre-1.0.0 build, regenerate them (`tracefork replay --check` against
  your own fixture corpus will tell you exactly which ones moved).
- **`GET /api/checkpoint/tail` is now default-deny (403).** Closes an
  unauthenticated, CSRF-reachable GET that took a caller-supplied filesystem
  path and, through `open_sqlite`'s `PRAGMA journal_mode=WAL` plus
  `checkpoint.py`'s `executescript`-based "read-only" helpers, could actually
  **write** to that path. `tracefork serve` now 403s the endpoint unless the
  operator explicitly allowlists a directory via the new, repeatable
  `--allow-checkpoint-dir <dir>` flag (same opt-in-only posture as
  `--allow-fork-agent`); omitting it is the safe new default. If you rely on
  live checkpoint tailing, add the flag naming your checkpoint directory.
- **Redaction now also covers `NondetSource` draws, not just HTTP bodies.**
  `get_env`/`read_file` route the bytes about to be stored (never what's
  handed back to the live caller) through the same `redact_fn` a
  `Recorder(redactor=...)` already wires for request/response bodies.
  Previously, a redaction-enabled recording could still store a real secret
  (e.g. `ANTHROPIC_API_KEY`) verbatim if the agent read it via
  `NondetSource.get_env` rather than an HTTP header — that hole is closed. A
  tape recorded **before** 1.0.0 with an unredacted secret in a draw is not
  retroactively cleaned; re-record it if that's a concern. `redact_fn=None`
  (no redactor configured) is byte-identical to before.

### Fixed

- **`ForkEngine.fork()`/`fork_coalition()`/`rebase()` and
  `BlameEngine.rank()`/`shapley_rank()` now accept an optional `matcher=`**
  (`fork.py`, `blame.py`), and the `fork`/`coalition-fork`/`blame` CLI
  commands (`cli.py`) resolve it from the parent tape's recorded
  `provenance["matcher_name"]`. Previously, forking or blaming a tape
  recorded with a non-identity matcher (`--matcher gemini/bedrock/redacting`
  via `tracefork proxy`, or any `Recorder(matcher=...)`) silently diverged on
  every single trial, because the re-executed agent's requests were compared
  with the default identity matcher instead of the one the tape was actually
  recorded with. Tapes recorded with the (default) identity matcher are
  unaffected.
- **`claude-sonnet-5` was priced at `$3.00`/`$15.00` per 1M tokens in the bundled
  pricing snapshot** (`data/pricing.json`) — Sonnet 4.6's rate, not Sonnet 5's real
  `$2.00`/`$10.00`. Every `claude-sonnet-5` tape's `BudgetGovernor` estimate and cost
  profile was overpriced by 50%. `PRICING_VERSION` moved to `2026-08d`.

### Added

- **A formally declared public API surface.** Every module under `src/tracefork/`
  now declares `__all__`; `docs/stability.md` names exactly what 1.x SemVer covers —
  the `tracefork.__all__` names, the CLI contract (command/flag names, exit codes,
  `--json`/`--output` schemas), the tape on-disk format compatibility promise, the
  supported Python range, and the deprecation procedure — and what it explicitly does
  not (direct `tracefork.<submodule>` imports, human-readable stdout formatting, and
  the named test-scaffolding modules).
- **Tape format v7** (`TAPE_FORMAT_VERSION`): `response_status`/`response_content_type`
  are now captured and replayed per exchange instead of every replayed response
  hard-coding `200`/`application/json` — metadata only, never fed into `digest()`, so
  no existing tape's fingerprint changes. Every pre-v7 tape upcasts cleanly.
- **A `TraceforkError` base class** all of the package's own exceptions now subclass,
  so a caller can catch one type for anything tracefork itself raises.
- **Prompt-cache token accounting** in cost estimates (`BudgetGovernor.estimate`,
  `cost_profile.py`) — cache-read/-write tokens are now priced at their real
  multipliers instead of being invisible to every cost estimate.
- **A Pydantic AI framework adapter** (`adapters/pydantic_ai.py`), alongside the
  existing LangChain/OpenAI Agents/CrewAI/AutoGen/Google ADK adapters.
- **`--otlp-endpoint`** so `tracefork export`'s OTel GenAI output can push to a live
  collector, not just write a file; the export itself was modernized to current
  `provider.name`/semconv-version/tool-call-span conventions.
- **`tracefork prune` can reclaim disk**, not just soft-archive rows.
- **Progress output during long `blame`/`shapley`/`tournament` sweeps** instead of
  the CLI appearing to hang.
- **Golden fixtures for the v2 and v3 tape decoders** (`tests/fixtures/`), so the
  read-time upcaster chain has committed regression coverage, not just the latest
  format version.
- The web workbench gained **keyboard-first stepping**, **WCAG AA contrast and a
  documented `color-scheme` in both themes**, **document-semantics fixes** (landmarks,
  heading hierarchy, roving tabindex, a skip link), a **Content-Security-Policy** on
  all three report templates, and a **single source of truth for its design tokens**
  (`scripts/build_tokens.py`) instead of three hand-copied blocks; blame confidence
  intervals are now the primary visual mark, not a secondary annotation. Fixed an
  attribute-breakout XSS in `web/session_report.html`.
- `tracefork bench` now reports its 10/11 competing-fault result as a plain fixture
  tally, not a Wilson confidence interval — a CI implies a sampling process that
  doesn't exist over 11 fixed, hand-authored cases.
- The Shapley confidence interval now uses a Student-t quantile.
- The async replay ordered-release gate now raises on an unsatisfiable wait instead
  of hanging forever; `POST /api/run/{id}/fork` now enforces a spend cap and no
  longer blocks the event loop.
- A CI job per optional framework-adapter extra, so all six adapters' own test tiers
  actually run, not just the ones installed by default.

### Changed

- **Packaging metadata brought to a real 1.0 bar** (`pyproject.toml`):
  `Development Status :: 4 - Beta` → `5 - Production/Stable`; the deprecated
  `License :: OSI Approved :: MIT License` Trove classifier is dropped —
  `license = "MIT"` (a PEP 639 SPDX expression) is now the sole source of
  truth for licensing, removing the ambiguity of declaring the same fact two
  incompatible ways; adds a `Programming Language :: Python :: 3.14`
  classifier.
- **Wheel no longer ships the retired `tracefork_spike` package**
  (`[tool.hatch.build.targets.wheel]`) — installing it as a second top-level
  package on every user's `sys.path` risked a name collision with an
  incompatible `Tape` class. Spike 0 stays runnable from a source checkout
  (pytest's `pythonpath = ["src", "."]` and uv's editable install are
  unaffected).
- **sdist file selection is now an explicit denylist**
  (`[tool.hatch.build.targets.sdist]`) instead of relying on `.gitignore`
  inheritance — hatchling's default sweep selects by ignore *pattern*, not
  git-tracking status, so an untracked file matching no ignore rule could
  still ship verbatim in a built artifact. `docs/shepherd-gap-analysis.md`
  (an intentionally-untracked local analysis that must never ship), plus
  `.hypothesis/` and `.claude/`, are now excluded belt-and-suspenders
  regardless of `.gitignore`'s own state.
- **Coverage measurement excludes retired Spike 0 code**
  (`[tool.coverage.run]`) — `src/tracefork_spike` no longer inflates the
  reported coverage number with code that isn't part of the shipped product.
- Shared dual-theme design tokens and contrast fixes across `web/report.html`,
  `web/runs.html`, and `web/session_report.html` (visual polish only — no
  API/data-shape change).

### Upgrading from 0.3.x

- **Every existing tape still loads and replays.** The versioned envelope moved to
  v7 in this release (adding two optional, metadata-only fields) but every 0.3.x
  tape upcasts cleanly — nothing needs re-recording to be *readable*.
- **A tape's `digest()` may have changed.** It changed if, and only if, that
  tape has non-empty `draws` (i.e. its recording used `NondetSource` — clock,
  uuid, random, env, or file draws). Re-verify/regenerate any pinned digest
  with `tracefork replay --check <your-fixture-dir>`; a tape with no draws is
  untouched.
- **`anthropic` moves to `>=1.0,<2`** (from 0.3.x's unbounded `>=0.40`) and
  `httpx` is replaced by a direct `httpx2>=2.0,<3` dependency — `anthropic<1` is
  no longer installable alongside tracefork. If you construct your own
  `anthropic.Anthropic`/`AsyncAnthropic` with a custom `http_client=`, pass an
  `httpx2.Client`/`AsyncClient`, not `httpx`'s.
- **If you use `tracefork serve`'s live checkpoint tail**, add
  `--allow-checkpoint-dir <dir>` — the endpoint now 403s by default.
- **If you record through a non-identity matcher** (Gemini/Bedrock/redacting
  proxy recordings), `fork`/`coalition-fork`/`blame` now work correctly out
  of the box against those tapes — no CLI flag or workaround needed, the fix
  reads the matcher straight from the tape's own `provenance`.
- **If you use redaction** (`Recorder(redactor=...)`), newly-recorded tapes
  now also redact secrets read via `NondetSource.get_env`/`read_file`.
  Already-recorded (pre-1.0.0) tapes are unaffected by this change — the
  redaction only applies going forward, at record time.

## [0.3.0] - 2026-07-17

This release lands the full **P2 + P3 improvement backlog (44 items)**, completing the
roadmap whose P0 + P1 tier shipped in 0.2.2. It closes the three structural fronts that
review identified (a persistent queryable causal/branch graph, confinement of
re-executing forks, and richer time-travel query primitives) while pushing the
causal-blame crown jewel further — all as additive
modules preserving every load-bearing invariant (`Tape.digest()` byte-stability, the
offline/$0 suite, `NondetSource` as the sole nondeterminism seam, the self-contained
single-file `web/report.html`). Tape envelope advances to **v6** (an optional per-exchange
`request_urls`, metadata-only and proven excluded from `digest()`). Suite: **1306 tests
(+416)**, ruff/mypy clean, wheel + demo report verified end-to-end.

### Added

- **Time-travel query primitives** — `tapequery.py` (`state_at`/`slice` fold-style views),
  `locate.py` content-addressed value-locate receipts, `query.py`/`repl.py` a minimal query
  surface + REPL, recursive fork-tree DAG queries (`store` branch descendants/ancestors/
  siblings + `tracefork branch` sub-app + `GET /api/branch/{id}/related`), `narrative.py`
  deterministic causal-explanation markdown, and `field_oracle.py` field-level
  provenance-of-value blame (`blame --field`).
- **Forking & counterfactuals** — `convergence.py` proves two same-divergence-step branches
  reconverged by per-exchange fingerprint equality (`tracefork converge`); `basis.py`
  RecordBasis drift marker (tracefork version / git SHA, non-fatal warning on replay/fork);
  `settlement.py` settlement-adjacent side-effect diff export (`settlement-diff`);
  `effects.py` conflict-aware overlap diff for parallel/speculative branches.
- **Causal attribution & blame** — `archetypes.py` declarative fault-scenario generator,
  `concurrent_validate.py` concurrent-branch (`asyncio.gather`) ground-truth fixture,
  `cross_tape_blame.py` coalition blame across sub-agent tapes (`session cross-blame`),
  `corpus.py` cross-tape corpus blame index (`corpus-blame`), a Clopper-Pearson ⊇
  Wilson/Jeffreys/Agresti-Coull CI-nesting property test, and Slice selected/anchor/
  evidence rendering vocabulary.
- **Providers & frameworks** — URL-path model detection (tape v6 `request_urls`, adapter
  `detect_model` fallback, blame/interop resolution for Bedrock/Gemini), scoped
  `ProviderCapabilities` manifest, `adapters/shepherd.py` (OpenAI-path interop), and a
  cross-framework fork/blame parity test matrix.
- **Determinism & sandboxing** — `NondetSource` gains `read_file` (size-capped, zero-fs on
  replay) and `get_env` draw kinds; confinement-risk pre-flight budget disclosure
  (`BudgetGovernor.confinement_risk`, `blame --writable-root`/`--allowed-host`), confinement
  tier tagging on Tape/Branch, and `confinement_diagnostics.py` divergence-style diagnostics.
- **Proof & validation rigor** — multi-process concurrent-write stress test, `selfaudit.py`
  AST-level architectural self-audit, a scoped `mutmut` mutation-testing gate
  (`scripts/mutation.sh` + nightly workflow, `[tool.mutmut]`), and `release_receipt.py`
  aggregated (optionally HMAC-signed) verification receipt.
- **Multi-agent orchestration** — `session_cost.py` minimal-recompute fork cost model,
  `session_replay.py` earliest-divergence rollup, `session_chaos.py` orchestration-scale
  interleaving replay (`session chaos`), the `session` verb family (`session_ops.py`) +
  cross-tape design spike, and `report_session.py`/`web/session_report.html` a multi-agent
  fork-board report (`session board`).
- **Observability & UX** — timeline scrubber (play/step, timestamp-proportional ticks),
  `cost_profile.py` cost/profile dashboard panel, Shapley necessity/sufficiency quadrant
  badges (`report --shapley-report`), blame heatmap overlay on the fork tree, OTel exemplar
  back-link (`GET /otel/{trace}/{span}` → run/step), click-to-fork inline UI
  (`fork_allowlist.py`-gated `POST /api/run/{id}/fork`, $0-safe), a multi-run run-picker page
  (`web/runs.html`, `GET /runs`), a live-tail checkpoint SSE endpoint (`live.py`), and the
  causal fork-tree promoted to a first-class default report artifact.

## [0.2.2] - 2026-07-10

This release lands the full **P0 + P1 improvement backlog (28 items)**: hardening
storage/replay durability, formalizing the causal-blame statistics, and extending the
fork / counterfactual and time-travel-debugger surface — so record → $0 bit-exact
replay → fork → causal blame is provable, not merely asserted. Every change is
additive and preserves the load-bearing invariants (`Tape.digest()` byte-stability,
offline/$0 suite, `NondetSource` as the sole nondeterminism seam, single-file
`web/report.html`). Highlights: CAS-guarded tape writes, a typed `ReplayCertificate`
proof envelope, a persistent `causal_edges` graph, crash-safe checkpointed recording,
lossless portable bundles, confined fork/blame re-execution, a Wilson/BH tournament
API, a DAG-aware Shapley estimator, a Monte-Carlo CI-calibration harness, fork-tree +
causal-graph visualization, and Hypothesis property-based fuzz tests. Suite: 890 tests
(+224), coverage 91.6%, bench discrimination 0.91 (10/11).

### Added

- **Public plugin/extension API docs + stability policy**
  (`docs/plugin-api.md`, `examples/plugin_example/`) — the entry-point
  plugin registry behind provider adapters, blame oracles, tape serializers,
  request matchers, and framework adapters (`plugins.py`'s `Registry`) has
  worked and been tested since it landed, but was documented only in that
  module's docstring. `docs/plugin-api.md` makes it a citable public API:
  the five groups and their protocols, the security model verbatim (nothing
  auto-loads; explicit `allow=`/`allow_all=`/`TRACEFORK_ALLOW_PLUGINS`
  opt-in required), and a stability policy (`Registry` + the group constants
  are public/SemVer-covered API; built-in registrations are internal).
  `examples/plugin_example/` is a complete, standalone third-party package
  (its own `pyproject.toml` declaring a `tracefork.matchers` entry point)
  implementing `NonceStrippingMatcher`, a `RequestMatcher` that genuinely
  satisfies the `stored_fingerprint(stored_request(R)) ==
  live_fingerprint(R)` round-trip invariant. README gets a linking "Plugin /
  extension API" section. Zero engine-code diff under `src/tracefork` — docs
  and one example package only.

### Fixed

- **`verify --corpus` is now a real fixture-corpus regression gate**
  (`cli.py`) — replaces the unconditional-pass stub (globbed a nonexistent
  `experiments/validation_tapes/` dir, printed "skipped" per tape, always
  exited 0) with a direct call to the existing `_run_replay_check()` /
  `replay.run_fixture_corpus_check()` helper `replay --check` already uses.
  Adds `--corpus-dir` (default: `experiments/replay_fixtures`, the same
  corpus `replay --check` and CI already gate on) so `verify --corpus` now
  genuinely asserts bit-exact replay AND a `digest()` match per fixture,
  and exits 1 on a missing manifest or a corrupted/mismatched fixture —
  never silently passes. Zero new engine code.

### Added

- **Executed-evidence CI sentinel** (`scripts/check_executed_evidence.py`,
  `tests/required_test_ids.txt`, `scripts/e2e.sh`,
  `.github/workflows/ci.yml`) — a bare pytest exit code proves nothing about
  a narrowed `-k` selection or a silently-skipped test; both CI and
  `scripts/e2e.sh` now run pytest with `--junit-xml=junit.xml` and then this
  new checker, which cross-checks the JUnit report against a curated
  required-test-id manifest (the negative control, `Tape.digest()`/
  round-trip tests, bench's `unexpected_failures` regression, the
  `ReplayCertificate` negative control, checkpoint/bundle round-trips, and
  the Hypothesis property tests) and exits 1 with a clear diagnostic on any
  id that's missing or present-but-skipped. A missing/malformed `junit.xml`
  is also a hard failure, never a no-op pass-through. Offline/$0, pure local
  file parsing (stdlib `xml.etree.ElementTree`, no new dependency).

- **Shareable trust receipt + badge per run** (`receipt.py`, new
  `tracefork receipt` CLI command) — composes a tape's already-computed
  replay/validate/bench evidence into one JSON-safe, in-toto-Statement-shaped
  trust receipt (`build_trust_receipt`), plus a Shields.io endpoint-badge JSON
  (`build_shield_json`) that's green only when replay is bit-exact AND
  validate clears the 0.7 precision bar `tracefork validate` already prints
  against — red on a detected divergence, yellow otherwise (a
  `content_redacted` tape never badges green). Missing evidence is always an
  explicit `{"available": false}` marker, never an omitted key or a defaulted
  "verified" claim. Pure composition — no new engine logic, offline/$0 (only
  re-runs replay; reads `validation_report.json`/`bench_report.json` off disk
  if present, never triggers a live blame call).

- **Property-based fuzz tests (Hypothesis)** (`tests/test_property_tape.py`,
  `tests/test_property_matcher.py`, `pyproject.toml`'s `dev` extra) — generalize
  three of `tape.py`/`matcher.py`'s fixed-input pins into proven invariants over
  generated inputs: `Tape.to_bytes()`/`from_bytes()` round-trip losslessness +
  `digest()` stability, `digest()`'s exclusion of every metadata-only field
  (`boundary`/`agent_name`/`content_redacted`/`async_batches`/`provenance`), and
  `IdentityMatcher`'s `stored_fingerprint(stored_request(R)) ==
  live_fingerprint(R)` contract over arbitrary JSON request bodies. Test-only
  (`hypothesis>=6`, never imported by `src/tracefork`); `derandomize=True` +
  bounded `max_examples` keep every run deterministic and fast, offline/$0
  (`tracefork-bge.13`).

- **Fork-tree panel in the report UI** (`report.py`, `cli.py`, `server.py`,
  `web/report.html`) — a fourth panel renders a run's saved branches as a
  git-graph-style row layout (inline SVG, no new JS library/CDN), ranked by
  `divergence_step` and edge-labeled with each branch's `mutation_desc` and
  content-addressed `branch_digest` (`tracefork-bge.21`). `_tape_to_data`/
  `generate_report` gain an optional `branches: list[dict] | None = None`
  parameter defaulting to `[]` (the same falsy empty-state pattern
  `replay={}` already establishes); `cli.py`'s `report` command threads
  `TapeStore.list_branches(run_id)` through when loading via `run_id` (the
  `--tape` path has no store to query — a documented scope limit, not a
  silently-empty stand-in); `server.py`'s `GET /api/run/{run_id}` gains an
  additive `branches` key. `TapeStore.list_branches` now also returns
  `branch_digest`. A live-mode node click fetches the existing
  `/api/branch/{id}`; a static report shows an honest 'live-mode-only'
  affordance instead of a dead click. Renders one level (a run's direct
  branches) — a full multi-level fork-of-fork DAG render is future scope.

- **DAG-aware (async-batch) Shapley estimator** (`blame.py`,
  `competing_faults.py`, `bench.py`) — `shapley_rank`/`BudgetGovernor.estimate`
  gain an optional `async_batches: list[list[int]] | None = None` parameter
  (default `None`, byte-for-byte unchanged single-ordering behavior): when a
  tape's `async_batches` (see `transport.py`) marks a genuinely-concurrent
  fan-out, `_batch_blocks` turns it into an admissible partial order and
  `_block_orderings` computes each member's EXACT marginal contribution
  averaged over every internal join order of that block — the local Shapley
  value of the small sub-game, independent of `m_samples`. This closes the
  documented single-ordering blind spot where a strictly sequential tape
  structurally under-credits the earlier half of a symmetric AND-conjunction.
  `competing_faults.py` gains `build_concurrent_gate_payload_tape`/
  `run_shapley_concurrent`, recording the SAME GATE/PAYLOAD conjunction
  through a REAL `asyncio.gather` (never a hand-constructed `async_batches`);
  `bench.py` adds two cases asserting both halves now read `necessity=True`.
  `BudgetGovernor.estimate` inflates its pre-flight cost estimate by the
  batch's `b!` so real spend never outruns it. The existing sequential
  `gate_half_of_conjunction` case and its documented limitation are unchanged.

- **Orchestration session model: `sessions`/`spawn_edges` spawn-lineage
  schema** (`store.py`, `cli.py`, `server.py`) — a new, FK-checked schema
  for cross-agent orchestration/delegation lineage, distinct from
  `Tape.async_batches` (per-agent asyncio fan-out) and from the
  fork/counterfactual `branches` DAG. `TapeStore.create_session`/
  `add_spawn_edge`/`session_tapes` (BFS over the spawn graph)/
  `spawn_children`/`spawn_parent` mirror `save_tape`/`save_branch`'s
  `BEGIN IMMEDIATE` + `self._write_lock` write discipline; a NEW, separate
  `runtime_checkable` `SessionStore` Protocol names this seam so
  `StorageBackend` itself, and any third-party implementer, stays
  unchanged. `tracefork session create|spawn|show` is the CLI surface;
  `GET /api/session/{session_id}` is an additive JSON endpoint on
  `server.py` (out of scope for `report.html`'s UI itself).

- **`ConfinementSpec`-lite: declared writable-roots + network policy**
  (`boundary_guard.py`, `fork.py`) — `BoundaryGuard` gains an opt-in
  `confinement: ConfinementSpec | None = None` parameter alongside its
  existing thread/subprocess/random/clock guards. When set, it additionally
  patches `builtins.open` (rejecting write-mode opens whose resolved path
  falls outside the spec's `writable_roots`; reads are never restricted)
  and `socket.socket.connect` (rejecting hosts outside `allowed_hosts`,
  raised before any DNS/TCP attempt — offline/$0 even for the rejection
  path), restored symmetrically on `__exit__`. `ConfinementViolationError`
  subclasses `BoundaryViolationError` so existing `pytest.raises(
  BoundaryViolationError, ...)` patterns keep matching. `confinement=None`
  (the default everywhere) leaves both `open`/`socket.connect` completely
  unpatched — byte-identical to pre-bead behavior; the full pre-existing
  `test_boundary_guard.py`/`test_fork.py` suites pass unchanged.
  `ForkEngine.fork()`/`fork_coalition()` gain a matching `confinement=`
  kwarg that FORCES the guard active for the re-executed agent's
  tail-record phase even when `boundary_guard=False`, declaring the exact
  filesystem/network surface a forked run may touch. Capabilities are
  declared as data and verified independently at this boundary — never
  derived from the agent's own tool-call arguments (the classic
  confused-deputy hole); this targets a fixed local allowlist, not a full
  OS sandbox (Landlock/Seatbelt-grade backends are an explicitly
  out-of-scope future escalation tier — see `boundary_guard.py`'s module
  docstring).

- **`NEW_EPISODES` record mode + fork-tree rebase** (`transport.py`,
  `record_mode.py`, `store.py`, `fork.py`) — `TraceforkTransport` gains a
  third, additive mode: `"new_episodes"` replays a tape's recorded prefix
  under the EXACT same strict-replay assert logic as `"replay"` (a
  divergence inside the prefix is still a hard `DivergenceError`), then
  forwards and records any request beyond it exactly like `"record"` mode,
  tallied via `new_episodes_recorded`; `"record"`/`"replay"` are completely
  untouched. `record_mode.py`'s `resolve_transport_mode` now maps
  `RecordMode.NEW_EPISODES` to this literal instead of raising
  `NotImplementedError`. `store.py`'s `branches` table gains an
  `intervened_steps_json` column (migrated in the same guarded `ALTER TABLE`
  pass as the other branch metadata columns); `save_branch` gains a matching
  optional `intervened_steps` parameter (default `()`, every existing caller
  unaffected) and `load_branch`/`find_branch_by_digest` decode it back to a
  `tuple[int, ...]` — the prerequisite for `fork.py`'s new
  `ForkEngine.rebase(old_branch, new_parent_tape, agent_fn, ...)`, the
  version-control-rebase analogue of `fork()`/`fork_coalition()`: replays the
  unchanged prefix from a NEW parent tape ($0, raising `DivergenceError` if
  that prefix itself moved), re-forces every one of `old_branch`'s
  intervened steps to its ORIGINAL stored response, and for anything else
  beyond the fork point first tries reusing the old branch's own tail
  exchange by fingerprint match (`Branch.tail_reused`, $0) before falling
  through to live re-recording (`Branch.tail_recorded`) — reuse what's
  unchanged, keep prior interventions, only pay for genuinely new/changed
  continuation. `ForkTransport`/`CoalitionForkTransport`/`fork()`/
  `fork_coalition()` are completely unchanged; `rebase` is a new, parallel
  static method.

- **Immutable, citable fork-point verification** (`fork.py`, `store.py`,
  `server.py`) — every `Branch` now also carries `parent_tape_digest` (the
  parent tape's own `digest()` at fork time) and `divergence_exchange_digest`
  (sha256 of the exact request+response bytes at the first divergence point),
  computed in `ForkEngine.fork()`/`fork_coalition()` alongside `branch_digest`
  — the retrospective, read-time complement to the CAS write-time guard.
  `store.py`'s `branches` table gains both columns (migrated onto a
  pre-existing `store.db` in the SAME `PRAGMA table_info`-guarded `ALTER
  TABLE` pass as `branch_digest` — one migration, not two); `save_branch`
  gains matching optional parameters (default `''`, every existing caller
  unaffected). `load_branch` is now the re-verification point: when a branch
  recorded a non-empty `parent_tape_digest`, it recomputes the CURRENT digest
  of the tape stored under `parent_run_id` and compares it against the
  recorded value — a mismatch raises a new `ForkPointDriftError` naming the
  drifted `parent_run_id` (a hard error, never silently logged and
  continued); an empty `parent_tape_digest` (legacy branches, or ones created
  via `cli.py`'s fork command, which doesn't pass it) has nothing to
  re-verify against and skips the check. `server.py`'s `get_branch` endpoint
  catches `ForkPointDriftError` and maps it to HTTP 409, alongside its
  existing `KeyError` → 404 handling. `Tape.digest()` itself is completely
  untouched — both new fields are Branch/store-level metadata only.

- **Fork tree as a content-addressed DAG** (`fork.py`, `store.py`) — every
  `Branch` now carries a `branch_digest`: `sha256(parent_tape.digest() +
  delta_tape.digest() + repr(intervened_steps))`, computed in
  `ForkEngine.fork()`/`fork_coalition()`. Two forks with byte-identical
  (parent tape, delta content, intervened steps) get the SAME digest; any
  difference — including a different mutated response — changes it
  (Git/IPLD Merkle-DAG identity: a node's hash folds in its children's
  hashes, giving identity==integrity==addressability in one field).
  `store.py`'s `branches` table gains a `branch_digest` column + index, with
  a `PRAGMA table_info`-guarded `ALTER TABLE` migration in `TapeStore.__init__`
  so a pre-existing `store.db` (built before this column existed) is
  migrated in place without losing rows. `save_branch`/`load_branch` gain a
  `branch_digest=` parameter/return key (default `''`, so every existing
  caller keeps working unmodified); `find_branch_by_digest` resolves the
  branch with a given digest, and `branches_forked_from` answers the
  inverse-citation query — which branches used a given digest's branch as
  their own parent, once that branch's `delta_tape` is itself promoted to a
  tape via `save_tape(delta_tape, run_id=branch_id)` — enabling fork-of-fork
  chains as a plain reachability walk. `cli.py`'s `fork`/`coalition-fork`
  commands and `server.py`'s `/api/branch/{id}` pass/return `branch_digest`
  additively. `Tape.digest()` itself is completely untouched — `branch_digest`
  is Branch/store-level metadata only.

- **`tracefork diff`: generalized point-to-point / fork-branch diff**
  (`diff.py`, new module; zero changes to `divergence.py`'s public surface) —
  a real structural diff over a RANGE of steps, built entirely on
  `divergence.py`'s existing single-step primitive (`diff_json`/
  `diff_request_bytes`/`MISSING`). `branch_diff(parent_tape, branch,
  from_step=None)` walks a branch's `delta_tape` against its parent from the
  divergence step onward and accepts either a live `fork.Branch` (as
  returned by `ForkEngine.fork()`/`fork_coalition()`) or a store-reloaded
  plain `Tape` + `divergence_step` — decoupled from `TapeStore` itself, so
  the same function serves both callers. `tape_diff(tape_a, tape_b, step)`
  compares two independent tapes at one step index with no parent/child
  relationship assumed. A step present on only one side (most commonly a
  `delta_tape` shorter than the parent's tail once a mutation changed the
  agent's trajectory) reports via the same `MISSING` sentinel rather than
  raising. New `tracefork diff <parent_run_id> <branch_id> [--store]`
  command prints a PASS/FAIL-per-step receipt (parent-vs-branch mode) or,
  with `--step N`, diffs `<run_id_a> <run_id_b>` at that single step
  (tape-vs-tape mode); exits 0 iff every compared step is identical.

- **`tracefork coalition-fork`: coalition-forking as a public what-if CLI DSL**
  (`cli.py`, new command; zero new engine code) — promotes the already-tested
  `CoalitionSpec`/`ForkEngine.fork_coalition` to a documented CLI surface: a
  repeatable `--intervene step:response_file` pins one intervention locus per
  flag, jointly forced in a single pass (the coalition/Shapley `do(S)`
  primitive's pinned-locus + same-policy-resampling guarantee, vs. a naive
  "fork anywhere and diff"). Persists through the existing
  `TapeStore.save_branch` unchanged — no schema change — by JSON-encoding the
  coalition's step list and description into the existing free-text
  `mutation_desc` column. Malformed `--intervene` syntax, an out-of-range
  step, or duplicate step indices (`CoalitionSpec.__post_init__`'s existing
  `ValueError`) all surface as a clean `typer.BadParameter`, never a raw
  traceback. The existing single-step `fork` command is untouched.

- **Tournament API: rank N candidate continuations at one fixed step**
  (`tournament.py`, new) — `TournamentEngine.run()` forks each `Variant` `k`
  times at the same `step_index` (best-of-N argmax, but statistically
  validated), reusing `ForkEngine.fork` unchanged, `BudgetGovernor.estimate`/
  `BudgetExceededError` for a pre-spend budget gate, and `blame.py`'s Wilson
  CI (`proportion_ci`)/`binom_sf_ge`/`benjamini_hochberg` for scoring — never
  a parallel cost model or CI reimplementation. A winner is declared only
  when the top variant is significantly better than EVERY runner-up (each
  tested one-sided against the top's observed rate, jointly BH-corrected at
  `fdr_q`), so two indistinguishable variants never produce a spurious
  winner. Forking the tape's LAST exchange has an empty tail — the common
  "best-of-N final answers" case is genuinely $0. New `tracefork tournament`
  CLI command prints a ranked table (variant, score, Wilson CI, q-value,
  winner flag) and writes `tournament_<run_id>.json`.

- **Monte Carlo coverage-calibration harness for blame's confidence intervals**
  (`ci_calibration.py`, new) — closes the "no experiment proves a nominal 95%
  CI actually achieves ~95% coverage" gap using the canonical Brown-Cai-
  DasGupta (2001) methodology: fix a KNOWN ground-truth flip probability,
  simulate thousands of Bernoulli replicates via `random.Random(seed)`,
  compute the candidate interval for each via `blame.py`'s REAL
  `proportion_ci`/`wilson_ci`/`CIMethod` (never a parallel reimplementation),
  and measure empirical coverage against a documented tolerance band (4x the
  Monte Carlo error of the coverage estimate itself, `monte_carlo_error`).
  `simulate_coverage()` runs one `(method, true_p, n_trials)` cell;
  `run_calibration()` sweeps the full grid into a `CalibrationReport`
  mirroring `bench.py`'s dataclass-report shape (`.regressions()`,
  `.all_within_tolerance()`). Confirms the qualitative ordering the
  docstrings already claim — Clopper-Pearson is conservative
  (coverage >= nominal) by construction, Wilson may dip slightly below
  nominal at small n — and stays sane at the `true_p in {0, 1}` boundary via
  `wilson_ci`'s documented boundary-snapping. Pure math, deterministic given
  a seed, offline/$0, no fork/agent/API calls; standalone diagnostic, not
  wired into any gate yet.

- **Lossless tape+branch bundle export/import** (`bundle.py`, new; `store.py`,
  `cli.py`) — `tracefork bundle-export <run_id> [--output bundle.db]
  [--store store.db]` / `tracefork bundle-import <bundle.db> [--store
  store.db]`, a portable, scp-able artifact analogous to `git bundle`: a
  bundle is literally a second, smaller `store.db` (same DDL, same
  `Tape.to_bytes()` envelope), not a bespoke archive format. `export_bundle`
  copies a run's + its direct branches' `tapes`/`branches` BLOB columns
  byte-for-byte via two new `TapeStore`-only helper pairs
  (`raw_tape_row`/`raw_branch_rows` read, `install_raw_tape_row`/
  `install_raw_branch_row` write) — zero `Tape.from_bytes`/`to_bytes`
  decode-reencode round trip, so the bundle's stored bytes are identical to
  the source store's, not merely digest-equal. `import_bundle` goes through
  the EXISTING CAS-guarded `save_tape`/`save_branch` write path — never a raw
  `INSERT` — so a collision on import (an existing `run_id`/`branch_id` with
  genuinely different content) raises `TapeConflictError` instead of
  silently clobbering; reusing the same ids with byte-identical content is
  an idempotent no-op. `save_branch` gains an optional `branch_id=` parameter
  (defaults to `None`, generating a fresh uuid exactly as before) so import
  can preserve a branch's id across stores, guarded by the same
  install-or-verify-same-content check as `save_tape`. Offline/$0, pure local
  file I/O.

- **Crash-safe incremental (checkpointed) recording** (`checkpoint.py`, new;
  `transport.py`, `recorder.py`) — a crash before `tape.save()`/`to_bytes()`
  previously lost the entire in-memory recording. `CheckpointWriter` durably
  commits each recorded exchange to a local SQLite file (its own `BEGIN
  IMMEDIATE`/`COMMIT`, reusing `tape.open_sqlite`'s hardened connection
  factory) the instant it happens; `recover_checkpoint(path)` returns
  `(tape, was_finalized)` — an honest linear prefix with `was_finalized=False`
  if recovered mid-crash, or the complete tape with `was_finalized=True` after
  a clean `finalize()`. Scoped to exchanges only, not nondeterminism draws — a
  narrower-than-ideal but honest boundary, documented as such rather than
  silently under-delivering; a cleanly finalized checkpoint still has the full
  draw log via `Tape.save`. Wired in via an opt-in, keyword-only `on_exchange`
  hook on `TraceforkTransport`/`AsyncTraceforkTransport` (fires once,
  immediately after `tape.append_exchange`, in the record branch only —
  never replay, never the async ordered-release/chaos machinery) and an
  opt-in `checkpoint_path=` on `Recorder`/`AsyncRecorder` (constructs the
  writer, passes its `append_exchange` as the hook, calls `finalize(tape)` on
  a clean `__exit__`/`__aexit__` only). Both default to `None`/unset — every
  existing zero-kwarg call site is byte-identical to before.

- **Store-level fsck** (`fsck.py`, new; `store.py`, `cli.py`) — `tracefork
  verify --store <db>` runs a read-only, git-fsck-style structural check over
  a `TapeStore` database, distinct from replay-fidelity verification: every
  tape must decode via the existing public `load_tape`, every branch under a
  still-live parent must decode via `load_branch` (a decode error is a
  per-row failure, never a crash — one bad row doesn't abort the scan of the
  rest of the store), and every branch's `parent_run_id` must resolve to a
  live tape — an orphaned-parent failure reported even when `load_branch`
  alone would still succeed (e.g. after a parent tape row was force-deleted
  with `foreign_keys=OFF`). `store.py` gains two small `TapeStore`-only read
  helpers: `stored_digest` (gated on `PRAGMA table_info(tapes)`, so a future
  `digest` column is an opportunistic stronger check, never a hard
  dependency) and `all_branch_parents` (every `(branch_id, parent_run_id)`
  pair regardless of parent liveness, since `list_branches` alone can't
  surface an orphan). `--store` is mutually exclusive with the existing
  `--corpus` option on `verify`. Read-only: never mutates the store, unlike
  `prune()`.

- **Boundary/provenance/redaction trust badge in report + CLI** (`report.py`,
  `cli.py`, `web/report.html`) — `Tape.boundary` and `Tape.content_redacted`
  were persisted but never surfaced, so a forensic-only or content-redacted
  tape looked identical to a verified one. `_tape_to_data()` now embeds
  `boundary` alongside the existing `content_redacted`; `_print_receipt`
  (replay/verify) and the `report` command's terminal echo now print both as
  two trust lines via a shared `_print_trust_lines` helper; `web/report.html`
  gains a header badge (`renderProvenanceBadges`, SLSA-style leveled trust,
  not a single verified/unverified boolean): `BOUNDARY_V1` renders green
  ("verified boundary", reusing `.tag-pass`), `OTEL_INGESTED_BOUNDARY`/
  `PROXY_BOUNDARY` render a new yellow `.tag-warn` ("forensic-only boundary"),
  and `content_redacted=true` renders a separate orange `.tag-redacted`
  warning. Both fields stay forensic-only — neither is fed into
  `Tape.digest()` — the badge is a trust warning, not a pass/fail input.
  Additive only: `_print_receipt` still has exactly two call sites (replay,
  verify), `web/report.html` stays a single dependency-free file.

- **Determinism-coverage report** (`coverage.py`, `cli.py`) — `tracefork
  coverage <tape> [--agent-source FILE]` turns "is this replay actually
  complete?" into a checkable artifact: `tape_draw_coverage` tallies
  `nondet.py`'s draw kinds and whether concurrency (`async_batches`) /
  `BoundaryGuard` (`provenance["boundary_guard"]`) were recorded/active for
  an already-loaded `Tape`; `scan_source_for_nondeterminism_calls` is a
  read-only, best-effort `ast.parse`-only lint (never imports or executes
  the given source) over agent source text for call sites shaped like what
  `boundary_guard.py` itself patches, vs. that module's own documented,
  permanent exclusions (`datetime.datetime.now()`/`time.time()`, always
  informational, never a violation). New capability, no existing consumer
  to break; `Tape.digest()`/`to_bytes()`/`from_bytes()` untouched.

- **Recording provenance/witness block on `Tape`** (`tape.py`, `recorder.py`,
  `replay.py`) — `Tape.provenance` (matcher fingerprint, boundary-guard state,
  nondet mode) is a small `dict[str, str]` `Recorder`/`AsyncRecorder` populate
  from values already in scope; tape format version bumps to 5 with a
  `_decode_v5_binary`/`_upcast_v4_to_v5` pair mirroring the existing v3->v4
  pattern, so a pre-v5 tape upcasts to `provenance={}` with an unchanged
  digest. `ReplayVerifier.verify()` optionally compares the tape's recorded
  `matcher_name` against the matcher actually used at replay and raises a
  distinct `ProvenanceMismatchError` instead of a generic byte-diff
  divergence — opt-in, firing only when `provenance` is non-empty. `digest()`
  needs no change: like `boundary`/`agent_name`/`async_batches`, `provenance`
  is never hashed into it.

- **Persistent causal graph store: `causal_edges` table** (`store.py`,
  `cli.py`) — `TapeStore.save_blame_report()`/`save_shapley_report()` persist
  every `FlipRateResult`/`ShapleyResult` (flip_rate, Wilson CI, BH-FDR
  `q_value`/`responsible`, or Shapley value + necessity/sufficiency) instead
  of letting a blame run be computed and discarded; upsert-by-replace keyed on
  `edge_id=f"{run_id}:{step_index}:{method}"` means a re-blame replaces the
  prior row set rather than accumulating stale rows. `causal_edges_for_run()`
  reads them back; `cited_by(run_id, step)` derives citing branch ids
  directly from the existing `branches` table (no new citation concept);
  `causal_closure(run_id)` BFS-walks `branches.parent_run_id` chains — where a
  branch was itself promoted to its own tape via `save_tape(delta_tape,
  run_id=branch_id)` — unioning each generation's `responsible=1` edges into
  one causal graph strictly stronger than a bare caused_by DAG. `causal_edges`
  has no `FOREIGN KEY` to `tapes` (unlike `branches`, `prune()` need not know
  about it). `StorageBackend` gains the same 5 signatures; `tracefork blame`
  calls `save_blame_report()` additively after its existing
  `blame_<run_id>.json` write. Store-level metadata only — never fed into
  `Tape.digest()`.

- **Confined fork/blame execution via `boundary_guard=` on `ForkEngine`/
  `BlameEngine`** (`fork.py`, `blame.py`) — `ForkEngine.fork()` and
  `fork_coalition()` gain an opt-in `boundary_guard: bool = False` kwarg that
  wraps *only* the re-executed `agent_fn(client)` call in a fresh
  `BoundaryGuard` (see `boundary_guard.py`), confining that one trial's own
  tool-call/thread/random/subprocess surface without touching the
  prefix-replay/mutation-injection transport logic. `BlameEngine.rank()` and
  `shapley_rank()` thread the same flag down through `_run_trial()`/
  `_run_coalition_trials()` — including `shapley_rank()`'s internal
  sufficiency pass (a `rank()` call sharing the same `agent_fn`) — into every
  `ForkEngine` call they issue. A trial that trips the guard is caught by the
  existing broad exception handling and counted `UNDEFINED`, never a silent
  `NO_FLIP`. Default `False` leaves every existing call byte-identical;
  `cli.py`'s `fork` command and `faults.py`/`validate.py`/
  `competing_faults.py`/`bench.py` pass no kwarg and are unaffected.

- **Typed `ReplayCertificate` / proof envelope** (new `certificate.py`) — a
  frozen dataclass whose `strength` (`UNVERIFIED` / `HASH_MATCHED` /
  `BIT_EXACT_FULL_REPLAY`) is checked against its own `matched`/`total`/
  fingerprint fields in `__post_init__`: `BIT_EXACT_FULL_REPLAY` raises
  `ProofEnvelopeError` unless every exchange matched *and* the recorded and
  replayed fingerprints are identical, so a caller can no longer overclaim
  bit-exactness with a bare boolean. `certificate_from_verification(result,
  tape)` is the sole function that derives a certificate from a real
  `ReplayVerifier.verify()` result, recomputing the recorded fingerprint from
  `tape.digest()` rather than trusting the result's own field. Purely
  additive: `VerificationResult` gains an optional `certificate` field
  (`None` unless explicitly attached — `ReplayVerifier.verify()` itself is
  unchanged), and `tracefork replay`/`tracefork verify` attach one and print
  an extra `certificate` line in the receipt; every other caller (fixture
  corpus check, the web report) is byte-for-byte unaffected.

- **`tracefork prune`** (`store.py`, `cli.py`) — a retention/GC command for
  tapes and branches, mirroring git gc / borg prune's mark-and-sweep-with-
  soft-archive discipline: nothing is ever hard-deleted. `TapeStore.prune(*,
  older_than_iso=None, run_ids=None, dry_run=False) -> PruneReport` archives a
  matching tape's branches, then the tape row, into new
  `branches_archived`/`tapes_archived` tables (both stay queryable forever)
  inside one `BEGIN IMMEDIATE`/`_write_lock` transaction — branches first, so
  the live `branches -> tapes` foreign key is never violated. `dry_run=True`
  computes the candidate set with zero writes. The new `tracefork prune
  [--older-than-days N] [--run-id id ...] [--dry-run]` CLI command always
  exits 0. `save_tape`/`save_branch`/`load_tape`/`load_branch`/`list_runs`/
  `list_branches` signatures are completely unchanged; `StorageBackend` is
  deliberately not extended with `prune` (kept `TapeStore`-only for now).

### Fixed

- **Untrustworthy steps excluded from blame's BH correction, and
  `blame_report_from_json` recomputes rather than trusts q_value/responsible**
  (`blame.py`, `interop.py`) — `BlameEngine.rank()`'s Benjamini-Hochberg FDR
  step now runs only over the p-values of steps with `trustworthy=True`; a
  step with too few valid trials (a spuriously low raw p-value from a
  handful of all-flip trials, say) never occupies a BH correction slot and
  always keeps `q_value=1.0`/`responsible=False`, regardless of how
  significant its raw p-value looks. Excluding it also tightens neighboring
  trustworthy steps' q-values relative to the old whole-list BH (proving the
  candidate count `m` actually changed, not a post-hoc overwrite); the
  common all-trustworthy case is unaffected (byte-identical output).
  `interop.py`'s `blame_report_from_json` now recomputes
  `q_value`/`responsible`/`responsible_set` from the decoded `p_value`s via
  the same `benjamini_hochberg` call, rather than trusting those fields from
  the JSON payload — closing the one round-trip boundary where they could be
  forged independently of `p_value`.

- **CAS-guarded `save_tape`** (`store.py`) — reusing a `run_id` no longer
  silently clobbers the previously-stored tape. `save_tape` now installs or
  verifies-same-content (git's object-store model): identical content
  (compared via `Tape.digest()`, never raw envelope bytes) is an idempotent
  no-op; genuinely different content raises the new `TapeConflictError`
  instead of overwriting, unless the new explicit `overwrite=True` is passed.
  The check-then-write stays inside the existing `BEGIN IMMEDIATE` transaction
  and write lock, so it's TOCTOU-free with no second lock added.

## [0.2.1] - 2026-07-03

### Added

- **Google ADK adapter** (`adapters/adk.py`, opt-in `adk` extra) — `bind()` routes
  an ADK `LlmAgent`/`Gemini`'s underlying `google-genai` client through the
  existing `TraceforkTransport` via a short candidate-path search for the
  `google.genai` `BaseApiClient`'s private `_httpx_client`/`_async_httpx_client`
  attributes (the target itself, a `genai.Client`, an ADK `Gemini` model wrapper,
  or an `LlmAgent` whose `.model` already holds one) — the same Gemini
  `generateContent` wire format `providers/gemini.py` already parses. Step
  visibility is a real `BasePlugin` (`make_plugin()`) over ADK's documented
  agent/model/tool before/after callback boundaries, registered once on the
  `Runner` rather than threaded through every agent — observer-only, never a
  second capture path.
- **Curated `all` extra** (`pip install 'tracefork[all]'`) — a self-referential
  convenience bundle over `providers` + `bedrock` + `mcp` + `observability` (the
  internally-consistent, stable-wire family). Deliberately excludes the five
  independently-capped, fast-moving framework stacks (`frameworks`,
  `openai-agents`, `crewai`, `autogen`, `adk`) so one future cap collision on any
  single framework can't `ResolutionImpossible` the whole `all` install.

### Changed

- **Relaxed the `frameworks` extra's version caps to floors** — dropped the
  speculative `<2` upper bounds on `langchain-core`/`langchain-openai`/
  `langchain-anthropic`/`langgraph`. LangChain 1.0 GA commits to no breaking
  changes until 2.0, so a `<2` cap was speculative and, more importantly, useless
  against the real observed failure mode: intra-1.x patch regressions ship
  *inside* the allowed range regardless of the cap. The remaining internal-
  coupling caps (`openai-agents`, `crewai`, `autogen`, `adk` — each an adapter
  injecting into private/undocumented framework internals) are kept, each now
  with an inline "hint, not a guard" rationale and a revisit TODO.
- **Adapter import guards now chain the root cause** (`raise ImportError(HINT)
  from exc`) in `adapters/{langchain,openai_agents,crewai,autogen,adk}.py`'s
  `require_*()` functions, so an installed-but-broken dependency's real
  `ImportError` is preserved instead of being masked as "not installed".

## [0.2.0] - 2026-07-02

Generic, multi-provider, production-hardening release. The bit-exact, $0,
hash-verified replay substrate from 0.1.0 is the contract and is unchanged —
everything below is additive around it: all engine internals stay byte-stable,
`digest()` is format-stable, and every existing tape still loads and replays.

### Added

- **Provider abstraction seam** (`providers/`): a `ProviderAdapter` protocol + registry
  and a `gen_ai.*`-style `NormalizedResponse` view. Anthropic is now a *registered*
  adapter, not a hardcoded assumption; raw request/response **bytes** stay the immutable
  replay + hash contract. (#7)
- **More provider backends** — **OpenAI** and **Google Gemini** (httpx-based, captured
  through the existing transport seam, with provider-generic fault injection), and **AWS
  Bedrock** (a separate botocore `before-send` seam, a stdlib `vnd.amazon.eventstream`
  frame codec, and SigV4-canonical request matching so a fresh signature/timestamp is not
  a false divergence). (#12, #21)
- **Pluggable canonicalization / divergence matcher** (`matcher.py`): identity +
  canonicalizing matchers so volatile material (Gemini `?key=`, Bedrock `x-amz-date`,
  rotating auth) hashes equal while a real request-body change still diverges. (#9)
- **Plugin & extension architecture** (`plugins.py`): entry-point registries for
  providers, matchers, storage backends, transports, oracles, and adapters — each gated by
  the same explicit allowlist. (#11)
- **MCP + native tool-call record/replay** (`tools.py`, `mcp_client.py`): a JSON-RPC tee so
  tool exchanges share the tape with LLM exchanges and replay bit-exact. (#14)
- **Framework adapters** (`adapters/`, opt-in extras): a minimal
  `bind()`/`on_step()`/`teardown()` protocol + a `StepDAG` normalizer, with
  **LangChain/LangGraph** (including a tape-backed LangGraph checkpointer) plus **OpenAI
  Agents SDK**, **CrewAI**, and **AutoGen** adapters — each binding at the framework's real
  model-call chokepoint (never a second capture path) and each guarded so `import
  tracefork` and the full offline suite run with none installed. (#16, #23)
- **OTel GenAI / OpenInference interop** (`interop.py`, `tracefork export`/`ingest`): export
  a tape (+ blame report) as OTel GenAI spans or an OpenInference dataset, and ingest either
  back into a tape's step structure for **blame-by-re-execution** (explicitly *not* $0
  bit-exact replay — an ingested tape diverges on `replay`/`fork` by design). Plain JSON, no
  `opentelemetry-sdk` required. Plus an **opt-in `observability` extra** (structlog + OTel
  self-instrumentation of record/replay/fork/blame), off by default. (#15)
- **Deterministic asyncio concurrency replay** (`transport.py`): records the completion
  order of concurrent fan-out (`gather`/`TaskGroup`) and re-imposes it on replay, so
  concurrent agents replay bit-exact — not just single-call-at-a-time ones. (#17)
- **Causal blame depth**: coalition / temporal-Shapley attribution with necessity +
  sufficiency, and a long-tape competing-fault benchmark (`tracefork bench`) with Wilson
  CIs. The one temporal-order Shapley limitation is documented, not hidden. (#18, #24)
- **Oracle rigor** (`judge.py`, opt-in): an LLM-judge oracle with position-swap averaging +
  a self-judge guard, gold-set calibration (FPR/FNR/Cohen's kappa), and Rogan-Gladen
  flip-rate debiasing — all offline-testable via an injected judge function. (#19)
- **Divergence diagnostics & debug UX** (`divergence.py`, web report): a structured
  divergence diff, a report rewind panel, blame trust flags, and real-vs-tolerated
  divergence messaging. (#20)
- **Localhost record/replay proxy** (`tracefork proxy`): a base-URL MITM-style proxy (binds
  127.0.0.1) for non-Python / non-httpx clients (curl, Node, Go), reusing the tape +
  matcher. Record/replay only — outside the in-process `NondetSource` determinism
  boundary. (#22)
- **Hardening seams**: an opt-in record-time `BoundaryGuard` (thread/subprocess spawn,
  direct `random`/`time` bypasses), `random_float()` virtualization through `NondetSource`,
  a `replay --check` fixture-corpus regression gate, and opt-in secret/PII redaction on
  record. (#10, #13)
- **CLI**: new `bench`, `export`, `ingest`, and `proxy` commands (joining
  `replay`/`verify`/`fork`/`report`/`serve`/`blame`/`validate`), plus a full end-to-end
  integration suite and a single `scripts/e2e.sh` receipt. (#25)

### Changed

- **Versioned tape envelope** (`tape.py`): a `TAPE_MAGIC` + uint16 version header over a
  zstd + content-addressed binary container (no base64, no pickle), with a read-time
  upcaster chain (v1→v4). The version header is **not** part of `digest()`, so the hash
  chain is byte-stable across format versions and legacy tapes still load and replay. (#6)
- **Blame statistics**: three-valued trials (flip / no-flip / undefined) and pluggable CI
  methods. (#8)
- **SQLite persistence hardened**: WAL, `synchronous=NORMAL`, `busy_timeout`,
  `foreign_keys=ON`, and writers take `BEGIN IMMEDIATE`. (#6)

### Fixed

- Wilson CI boundaries snap to analytically-exact 0/1 to avoid ~1e-17 platform float-dust
  that differed across CI runners. (#8)

## [0.1.0] - 2026-07-02

### Added

- **Record/replay** at the Anthropic SDK's httpx transport boundary
  (`TraceforkTransport` / `AsyncTraceforkTransport`), streaming-SSE capable, with
  bit-exact replay proven by sha256-checking every replayed request body against the
  recorded tape — and drift detection that fails loudly on divergence rather than
  silently falling back to the network.
- **Content-addressed tape format** (`Tape`) — sha256 blobs plus an ordered event log,
  JSON + base64 (never pickle), persistable to SQLite, with a hash-chain `digest()`
  fingerprint.
- **Nondeterminism virtualization** (`NondetSource`) — the only path through which an
  agent reads time and ids, with `RecordingNondet`, `ReplayNondet`, and a `DriftingNondet`
  negative control that proves the divergence detector actually detects divergence.
- **Three-phase fork engine** (`ForkEngine`, `ForkTransport`) — prefix-replay ($0),
  mutation-injection (swap a response), and tail-record (the recorded counterfactual
  continuation), re-running the same agent that produced the original tape.
- **Causal blame engine** (`BlameEngine`) — forks each step `k` times, re-runs the agent,
  grades outcomes via an `Oracle`, and ranks steps by flip-rate with Wilson score
  confidence intervals; a `BudgetGovernor` estimates dollar cost from the pricing table
  and refuses to exceed a caller-supplied budget before making any real API calls.
- **Fault-injection self-validation suite** (`faults.py`, `validate.py`) — five fault
  classes with markers embedded in valid Anthropic JSON, scored end-to-end offline
  against a synthetic fault-aware agent: **1.00 top-1 precision** across all five classes,
  with an enforced negative-control threshold so the proof isn't vacuous.
- **Single-file web report/UI** (`report.py`, `server.py`, `web/report.html`) — a
  dependency-free, three-panel HTML report (timeline, exchange detail, blame ranking)
  either rendered statically or served live via FastAPI (`serve`, 127.0.0.1, no CORS).
- **CLI** (`cli.py`, Typer) — `replay`, `verify`, `fork`, `blame`, `report`, `serve`,
  `validate`.
- `src/tracefork_spike/` — the original Spike 0 that de-risked bit-exact, no-key replay
  within the declared determinism boundary.

[Unreleased]: https://github.com/pratik916/tracefork/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/pratik916/tracefork/compare/v0.3.0...v1.0.0
[0.3.0]: https://github.com/pratik916/tracefork/compare/v0.2.2...v0.3.0
[0.2.2]: https://github.com/pratik916/tracefork/compare/v0.2.1...v0.2.2
[0.2.1]: https://github.com/pratik916/tracefork/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/pratik916/tracefork/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/pratik916/tracefork/releases/tag/v0.1.0
