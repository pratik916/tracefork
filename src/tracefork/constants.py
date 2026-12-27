"""Centralised constants — model IDs, pricing, determinism boundary, tape format."""

__all__ = [
    "BOUNDARY_V1",
    "TAPE_MAGIC",
    "TAPE_FORMAT_VERSION",
    "DIGEST_CHAIN_VERSION",
    "MAX_DECODED_TAPE_BYTES",
    "MAX_DECODED_TAPE_BYTES_ENV",
    "SONNET",
    "HAIKU",
    "OPUS",
    "PRICING_VERSION",
    "SONNET_INPUT_PER_TOKEN",
    "SONNET_OUTPUT_PER_TOKEN",
    "HAIKU_INPUT_PER_TOKEN",
    "HAIKU_OUTPUT_PER_TOKEN",
    "OPUS_INPUT_PER_TOKEN",
    "OPUS_OUTPUT_PER_TOKEN",
    "GENAI_SEMCONV_VERSION",
    "OTEL_INGESTED_BOUNDARY",
    "PROXY_BOUNDARY",
    "CONFINEMENT_TIER_NONE",
    "CONFINEMENT_TIER_GUARDED",
    "CONFINEMENT_TIER_DECLARED",
    "CONFINEMENT_TIER_SEATBELT",
    "CONFINEMENT_TIER_LANDLOCK",
    "VALIDATE_CHECK_TOLERANCE",
    "VALIDATE_CONTROL_THRESHOLD",
]

BOUNDARY_V1 = "single-process-asyncio-v1"

# ── Tape decode limit ───────────────────────────────────────────────────────
# A tape is zstd-compressed, so a few kilobytes can declare gigabytes. This caps
# what one tape's blobs may decompress to (see `tape.TapeTooLargeError`). It is
# deliberately far above real tapes; a service decoding untrusted uploads should
# pass a much smaller `max_decoded_bytes=`.
MAX_DECODED_TAPE_BYTES = 2 * 1024**3
MAX_DECODED_TAPE_BYTES_ENV = "TRACEFORK_MAX_DECODED_TAPE_BYTES"

# ── Tape on-the-wire (to_bytes/from_bytes) format ───────────────────────────
# Magic marker + uint16 version prefix the serialized-tape envelope. The magic
# begins with a NUL-free ASCII tag and ends in NUL so a versioned blob can never
# be mistaken for the legacy JSON encoding (which starts with '{'). Blobs without
# this marker are treated as legacy format version 1 (JSON + base64) and still
# load — see tape.from_bytes. Bumping TAPE_FORMAT_VERSION adds a decoder + an
# upcaster entry; existing blobs keep loading via the read-time upcaster chain.
# v3 adds the JSON-RPC tool-exchange log (MCP / native tool frames); v2 and v1
# tapes upcast to an empty tool log, so their content digest is unchanged.
# v4 adds the concurrency-batch log (`async_batches`): the recorded completion
# order of genuinely-concurrent asyncio fan-out (see transport.py). It is
# envelope/metadata only — like `boundary`/`agent_name`, it is NOT fed into
# `digest()` — so every existing (and every sequential) tape's content digest
# is byte-identical, and v1/v2/v3 tapes upcast to an empty batch log.
# v5 adds the `provenance` witness block (matcher_name/boundary_guard/
# nondet_mode recorded by `Recorder`/`AsyncRecorder`). Like `async_batches`,
# it is envelope/metadata only — NOT fed into `digest()` — so every existing
# tape's content digest is unchanged, and v1-v4 tapes upcast to `provenance={}`.
# v6 adds `request_urls`: the request URL captured at each exchange's real
# capture seam (`transport.py`/`bedrock_transport.py`), parallel-indexed to
# `exchanges` — used only to recover a provider's model id when it lives in
# the URL path rather than the body (Gemini/Bedrock). Like `provenance`, it is
# envelope/metadata only — NOT fed into `digest()` — so every existing tape's
# content digest is unchanged, and v1-v5 tapes upcast to `[""] * len(exchanges)`.
# v7 adds `response_status`/`response_content_type`: the real HTTP status code
# and content-type captured at each exchange's real capture seam
# (`transport.py`), parallel-indexed to `exchanges` — so a recorded non-2xx
# response (e.g. a 429 rate-limit) replays with the SAME status/content-type
# it was recorded with, instead of every replay response being hard-coded to
# (200, "application/json"). Like `request_urls`, it is envelope/metadata
# only — NOT fed into `digest()` — so every existing tape's content digest is
# unchanged, and v1-v6 tapes upcast to `[200] * len(exchanges)` /
# `["application/json"] * len(exchanges)`.
#
# v8 adds `arrival_order` (parallel-indexed to `exchanges`): the order in which
# each request reached the async transport or record proxy. `exchanges` is in
# completion order, so without it identical concurrent requests cannot be given
# their own responses on replay. `None` means unknown. Envelope/metadata only --
# NOT fed into `digest()` -- and v1-v7 tapes upcast to `[None] * len(exchanges)`.
#
# v9 adds `request_methods` and `response_headers` (both parallel-indexed to
# `exchanges`): the request method, so the record proxy's replay can check it,
# and the few non-secret response headers a replay has to serve back. `""` means
# the method is unknown. Metadata only -- NOT fed into `digest()` -- and v1-v8
# tapes upcast to `""` and `{}` per exchange.
TAPE_MAGIC = b"TFTAPE\x00"
TAPE_FORMAT_VERSION = 9

# ── digest() hash-chain framing ─────────────────────────────────────────────
#
# Documentation-only version marker for `Tape.digest()`'s hash-chain framing
# scheme (there is no on-disk envelope for a digest — it is a pure function
# recomputed from tape content every time — so nothing branches on this
# constant; it exists so CHANGELOG.md and code comments have a stable name
# for "the framing scheme in effect", the same way TAPE_FORMAT_VERSION names
# the envelope encoding).
#
# v1 (pre-1.0.0) framed each draw as `b"D:" + kind.encode() + b":" +
# value.encode() + b"\n"` — an unescaped, variable-length delimiter. A draw
# VALUE under environment/agent control (e.g. `RecordingNondet.get_env`
# packing a raw POSIX env value, which may itself contain `:` and `\n`) could
# embed a line that looked like a second `D:`/`X:`/`T:` record, so two
# structurally different draw logs could hash to the IDENTICAL digest — see
# CHANGELOG.md's 1.0.0 entry for the reproduced collision. v2 frames each
# draw's `kind` and `value` through a FIXED-WIDTH sha256 hex digest first,
# exactly as exchange/tool-exchange lines already did, so no draw content can
# forge chain-delimiter bytes. This changes every digest for a tape that
# contains draws — deliberate, and the one release this is allowed to happen
# in (see CHANGELOG.md). It does NOT add any field to what `digest()` hashes
# over (draws/exchanges/tool_exchanges only) and does NOT touch the on-disk
# `to_bytes`/`save` envelope in any way — TAPE_FORMAT_VERSION is unchanged.
DIGEST_CHAIN_VERSION = 2

# Model IDs (consult claude-api skill before editing)
SONNET = "claude-sonnet-4-6"
HAIKU = "claude-haiku-4-5-20251001"
OPUS = "claude-opus-4-8"

# Pricing per token (USD), list price per 1M tokens — update PRICING_VERSION when
# changed. Source: the `claude-api` skill (current Anthropic list pricing).
#
# These per-token Anthropic anchors are kept as the byte-identity guardrail for
# the pricing registry: the pinned snapshot in `pricing.py`
# (`tracefork/data/pricing.json`) MUST reproduce them exactly, so `BudgetGovernor`
# behaviour is unchanged. The flat per-model `PRICING_TABLE` was replaced by the
# provider-generic `(provider, model) -> rates` registry in `pricing.py`.
PRICING_VERSION = "2026-08d"
SONNET_INPUT_PER_TOKEN = 3.00 / 1_000_000
SONNET_OUTPUT_PER_TOKEN = 15.00 / 1_000_000
HAIKU_INPUT_PER_TOKEN = 1.00 / 1_000_000
HAIKU_OUTPUT_PER_TOKEN = 5.00 / 1_000_000
OPUS_INPUT_PER_TOKEN = 5.00 / 1_000_000
OPUS_OUTPUT_PER_TOKEN = 25.00 / 1_000_000

# ── OTel GenAI / OpenInference interop (see interop.py) ─────────────────────
#
# Release number exported as `gen_ai.semconv.version` with the `gen_ai.*`
# attributes `interop.py` writes. It is a main-repo release
# (https://github.com/open-telemetry/semantic-conventions/releases), not a GenAI
# one: after v1.41.0 the GenAI conventions moved to
# https://github.com/open-telemetry/semantic-conventions-genai, which numbers its
# releases independently (v0.1.0, depending on main v1.45.0). The `gen_ai.*`
# attributes, `gen_ai.provider.name` (successor of `gen_ai.system`) included, are
# Development, not stable. Bump deliberately (it is not auto-detected);
# nothing here is byte-hashed, so bumping never touches `Tape.digest()`.
GENAI_SEMCONV_VERSION = "1.44.0"

# Boundary marker for a `Tape` whose step structure was reconstructed from an
# ingested OTel/OpenInference trace (`interop.ingest_otel_trace` /
# `ingest_openinference_dataset`) rather than recorded by tracefork's own
# transport. Deliberately distinct from `BOUNDARY_V1` so such a tape is never
# mistaken for a bit-exact-replayable one: its exchange bytes are synthesized
# from span attributes, not raw recorded bytes, so `ReplayVerifier` /
# `ForkEngine`'s prefix-replay phase will correctly diverge against a real
# agent. It supports blame-by-re-execution at the step-structure level only —
# see `interop.py`'s module docstring for the precise scope.
OTEL_INGESTED_BOUNDARY = "otel-ingested-blame-only-v1"

# Boundary marker for a `Tape` recorded through `proxy.py`'s localhost base-URL
# record/replay proxy rather than tracefork's in-process httpx transport seam.
# Deliberately distinct from `BOUNDARY_V1`: a proxy-recorded tape has no
# in-process `NondetSource` behind it (the client is on the other side of a TCP
# socket), so it sits outside the full single-process determinism boundary —
# see `proxy.py`'s module docstring for the precise scope. Metadata only, like
# `OTEL_INGESTED_BOUNDARY`; never fed into `digest()`.
PROXY_BOUNDARY = "proxy-record-replay-v1"

# ── Confinement tier (Branch/store-level metadata) ──────────────────────────
#
# An axis ORTHOGONAL to the boundary tiers above (`BOUNDARY_V1`/
# `OTEL_INGESTED_BOUNDARY`/`PROXY_BOUNDARY`, which describe how a *tape* was
# recorded): this one describes how CONFINED a *fork's* re-executed agent
# was during its tail-record phase, per `fork.py`'s `compute_confinement_tier`.
# Metadata only, same discipline as the boundary tiers — never fed into
# `Tape.digest()` or any other hashed field. Matching `boundary_guard.py`'s
# own docstring: a fixed local allowlist (`ConfinementSpec`'s
# `writable_roots`/`allowed_hosts`), not a full OS sandbox. The two `OS_`
# values below are `sandbox.py`'s backends, recorded only once a child process
# has confirmed the kernel confinement holds; none of the first three claims it.
CONFINEMENT_TIER_NONE = "unconfined-v1"
CONFINEMENT_TIER_GUARDED = "boundary-guard-v1"
CONFINEMENT_TIER_DECLARED = "declared-allowlist-v1"
CONFINEMENT_TIER_SEATBELT = "os-seatbelt-v1"
CONFINEMENT_TIER_LANDLOCK = "os-landlock-seccomp-v1"

# ── `validate --check` regression gate tolerance ────────────────────────────
#
# `cli.py`'s `validate --check` diffs a fresh `validate` run against
# `experiments/validation_report_committed.json`. `ValidationRunner`/
# `run_all_fault_classes` are fully deterministic given a fixed `k`/`n_runs`
# (the injected faults and the fake LLMs they run against are scripted, no
# `random`/`time`/network anywhere in the loop — see
# `tests.test_faults::test_all_fault_classes_pin_exact_precision_and_flat_control`,
# which pins every fault class's `top1_precision`/`negative_control_max_flip`
# to the EXACT values 1.0/0.0, not just >=0.7). A ±0.15 tolerance on a
# genuinely deterministic mechanism doesn't absorb noise — it just hides a
# real regression up to 15 points before the gate notices, for a claim this
# project's README quotes as its headline number. This tolerance exists only
# to absorb floating-point summation-order jitter across process runs, not to
# forgive a real precision drop.
VALIDATE_CHECK_TOLERANCE = 0.02

# `validate`'s negative control: a no-op perturbation flipping the outcome this
# often (or more) means the precision number is not trustworthy. Shared by the
# CLI gate and the trust badge (`receipt.py`).
VALIDATE_CONTROL_THRESHOLD = 0.30
