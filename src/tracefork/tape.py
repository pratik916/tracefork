"""Content-addressed, zstd-compressed, persistable tape.

A tape is the recorded artifact of one agent run: ordered HTTP exchanges
(request body + response body) and nondeterminism draws. Blobs are stored
content-addressed (keyed by sha256) and zstd-compressed so identical bytes
are stored once. `digest()` is a hash chain over all draws + exchanges.

Two serialization surfaces, both content-addressed + zstd, both versioned:
  * `save()`/`load()` — SQLite file (blobs table + event log).
  * `to_bytes()`/`from_bytes()` — a single self-describing blob (the form
    `TapeStore` persists). A magic marker + uint16 version prefix the envelope;
    `from_bytes` dispatches on the version through a read-time upcaster chain.
    Legacy blobs (no marker: the original JSON + base64 encoding) still load as
    format version 1 — detect-and-fall-back, never crash. The version header is
    envelope metadata only: it is NOT fed into `digest()`, so the hash chain of
    any given tape content is byte-identical across format versions.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import sqlite3
import struct
import threading
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable
from urllib.parse import urlsplit, urlunsplit

import zstandard as zstd

from .constants import (
    BOUNDARY_V1,
    MAX_DECODED_TAPE_BYTES,
    MAX_DECODED_TAPE_BYTES_ENV,
    TAPE_FORMAT_VERSION,
    TAPE_MAGIC,
)
from .errors import TraceforkError
from .plugins import SERIALIZER_GROUP, Registry

__all__ = [
    "sha256_hex",
    "bare_url",
    "open_sqlite",
    "CorruptTapeError",
    "TapeTooLargeError",
    "TapeChangedError",
    "Tape",
    "TapeSerializer",
    "BinaryTapeSerializer",
    "SERIALIZER_REGISTRY",
    "register_serializer",
    "get_serializer",
    "registered_serializers",
    "load_serializer_entry_points",
]


class _Zstd(threading.local):
    """Per-thread contexts: one zstd context must not be used by two threads at once."""

    def __init__(self) -> None:
        self.compress = zstd.ZstdCompressor(level=3).compress
        self.decompress = zstd.ZstdDecompressor().decompress


_ZSTD = _Zstd()

_MAGIC_LEN = len(TAPE_MAGIC)


class CorruptTapeError(ValueError, TraceforkError):
    """Stored tape bytes that do not decode, or a blob that does not match its sha256.

    The hash check catches damage and casual edits to request, response and tool
    bodies. It does not stop someone who recomputes the hashes, and it does not
    cover draws, exchange order or other metadata: only a digest kept elsewhere
    (``replay --check``, a branch's ``parent_tape_digest``) covers those."""


class TapeTooLargeError(CorruptTapeError):
    """A tape whose blobs would decompress past the decode limit.

    The limit is ``constants.MAX_DECODED_TAPE_BYTES`` over all of one tape's
    blobs. Raise it for a tape you trust with ``max_decoded_bytes=`` on
    `Tape.from_bytes`/`Tape.load`, or with ``TRACEFORK_MAX_DECODED_TAPE_BYTES``,
    which also reaches the store, bundle, checkpoint, eval and CLI loaders."""


class TapeChangedError(RuntimeError, TraceforkError):
    """A tape file no longer holds what `Tape.append_to_file` last wrote there."""


#: What decoding damaged tape bytes raises, across `struct`, `json`, zstd and lookups.
_DECODE_ERRORS = (
    ValueError,
    LookupError,
    TypeError,
    AttributeError,
    struct.error,
    zstd.ZstdError,
)


def _checked_blob(key: str, compressed: bytes) -> bytes:
    """Decompress one content-addressed blob and check it against its key."""
    data = _ZSTD.decompress(compressed)
    if sha256_hex(data) != key:
        raise CorruptTapeError(f"blob {str(key)[:12]} does not match its sha256")
    return data


def _decode_limit(explicit: int | None) -> int:
    """The caller's limit, else the environment's, else the default."""
    if explicit is not None:
        limit, source = explicit, "max_decoded_bytes"
    elif raw := os.environ.get(MAX_DECODED_TAPE_BYTES_ENV):
        source = MAX_DECODED_TAPE_BYTES_ENV
        limit = int(raw) if raw.strip().isdigit() else 0
    else:
        return MAX_DECODED_TAPE_BYTES
    if limit <= 0:
        raise ValueError(f"{source} must be a positive number of bytes")
    return limit


def _check_decoded_size(frames: Iterable[bytes], limit: int) -> None:
    """Refuse zstd frames that declare more than `limit` bytes in total, before
    any is decompressed. zstd itself rejects a frame longer than it declares."""
    total = 0
    for frame in frames:
        size = zstd.frame_content_size(frame)
        if size < 0:
            raise CorruptTapeError("blob does not declare its decoded size")
        total += size
        if total > limit:
            raise TapeTooLargeError(
                f"tape decodes to more than {limit} bytes; if you trust it, raise "
                f"{MAX_DECODED_TAPE_BYTES_ENV} or pass max_decoded_bytes="
            )


def bare_url(url: str) -> str:
    """``url`` without userinfo, query or fragment ("" if it cannot be parsed).

    Those parts carry credentials (Gemini's ``?key=``, signed URLs) and nothing
    reads them back: the path is all that model detection needs."""
    try:
        parts = urlsplit(url)
    except ValueError:
        return ""
    return urlunsplit((parts.scheme, parts.netloc.rpartition("@")[2], parts.path, "", ""))


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def open_sqlite(path: str) -> sqlite3.Connection:
    """Open a hardened SQLite connection: WAL, relaxed sync, a busy-timeout so
    concurrent writers wait instead of raising ``database is locked``, and
    foreign-key enforcement. ``isolation_level=None`` puts us in autocommit mode
    so writers can take an explicit ``BEGIN IMMEDIATE`` write lock up front."""
    con = sqlite3.connect(path, isolation_level=None, check_same_thread=False)
    try:
        con.execute("PRAGMA journal_mode=WAL")
        con.execute("PRAGMA synchronous=NORMAL")
        con.execute("PRAGMA busy_timeout=5000")
        con.execute("PRAGMA foreign_keys=ON")
    except BaseException:
        con.close()
        raise
    return con


# Separate statements: `executescript` would commit the caller's transaction.
_TAPE_SCHEMA = (
    "DROP TABLE IF EXISTS blobs",
    "DROP TABLE IF EXISTS events",
    "DROP TABLE IF EXISTS meta",
    "CREATE TABLE blobs (hash TEXT PRIMARY KEY, data BLOB NOT NULL)",
    "CREATE TABLE events (seq INTEGER PRIMARY KEY AUTOINCREMENT, "
    "kind TEXT NOT NULL, a TEXT NOT NULL, b TEXT NOT NULL)",
    "CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)",
)


@dataclass
class Tape:
    exchanges: list[tuple[bytes, bytes]] = field(default_factory=list)
    draws: list[tuple[str, str]] = field(default_factory=list)
    boundary: str = BOUNDARY_V1
    agent_name: str = ""
    # Set by `Recorder`/`AsyncRecorder` when an opt-in content-redacting `Redactor`
    # scrubbed message CONTENT (as opposed to just headers/secret env values) on
    # this tape. Forensic-only: redacted response content changes what the agent
    # sees on replay, and redacted request content weakens the divergence check,
    # so a `content_redacted` tape is not guaranteed bit-exact-replayable — see
    # `redact.py` and the README's Redaction section. Never touched by `digest()`
    # (metadata, like `boundary`/`agent_name`, not hash-chained content).
    content_redacted: bool = False
    # JSON-RPC tool-I/O frames (MCP + native tool calls), teed by the tool seam
    # (`tools.py`) the same way `exchanges` holds LLM request/response bytes.
    # Kept as a SEPARATE ordered log so the LLM record/replay/fork/blame path is
    # byte-for-byte unchanged: an LLM-only tape has an empty tool log, so its
    # `digest()` and serialized envelope carry no tool material at all.
    tool_exchanges: list[tuple[bytes, bytes]] = field(default_factory=list)
    # Concurrency-batch log (v4): for each genuinely-concurrent asyncio fan-out
    # (an `asyncio.gather`/`TaskGroup` where >=2 requests were all in flight
    # before any of them completed), the `exchanges` indices of that batch's
    # members in the order they actually completed. `AsyncTraceforkTransport`
    # records it; replay releases responses in this recorded completion order so
    # a fan-out agent replays bit-exact, and chaos-mode forks reorder it (see
    # `transport.py`). Metadata only — like `boundary`/`agent_name` it is NEVER
    # fed into `digest()` (the completion order is already fingerprinted by the
    # `exchanges` list ordering). A sequential or sync tape has an empty batch
    # log, so its digest and every existing tape's digest are unchanged.
    async_batches: list[list[int]] = field(default_factory=list)
    # Recording provenance/witness block (v5): the matcher fingerprint
    # (`matcher_name`), whether `BoundaryGuard` was active (`boundary_guard`,
    # `"true"`/`"false"`), and the `NondetSource` mode (`nondet_mode`) in effect
    # when `Recorder`/`AsyncRecorder` produced this tape. Purely forensic
    # metadata for diagnosing a mismatched-configuration replay: like
    # `boundary`/`agent_name`/`async_batches`, it is NEVER fed into `digest()`,
    # so every existing tape's content digest is unchanged and a pre-v5 tape
    # upcasts to an empty dict. See `replay.ReplayVerifier` for the opt-in
    # `matcher_name` mismatch check this enables.
    provenance: dict[str, str] = field(default_factory=dict)
    # Request-URL witness log (v6): the URL (without userinfo, query or fragment;
    # see `bare_url`) captured at each exchange's real
    # capture seam (`transport.py`'s `TraceforkTransport`/`AsyncTraceforkTransport`,
    # `bedrock_transport.py`'s `BedrockTransport`), parallel-indexed to
    # `exchanges` — index `i` here is the URL for `exchanges[i]`. Exists so a
    # provider whose model id lives in the URL path rather than the request
    # body (Gemini/Bedrock) can still be resolved by `providers/*.detect_model`
    # and its downstream consumers (`interop.py`, `blame.py`). An exchange
    # recorded with no known URL stores `""`, never a missing/misaligned
    # entry. Purely forensic/reporting metadata: like `boundary`/`agent_name`/
    # `async_batches`/`provenance`, it is NEVER fed into `digest()`, so every
    # existing tape's content digest is unchanged and a pre-v6 tape upcasts to
    # `[""] * len(exchanges)`.
    request_urls: list[str] = field(default_factory=list)
    # Response status/content-type witness log (v7): parallel-indexed to
    # `exchanges` — index `i` here is exchange `i`'s real HTTP status code /
    # content-type as captured at record time (`transport.py`). Exists so a
    # recorded non-2xx response (e.g. a 429 rate-limit) replays with the SAME
    # status/content-type it was recorded with, instead of every replay
    # response being hard-coded to (200, "application/json") regardless of
    # what was actually recorded. Purely forensic/replay-fidelity metadata:
    # like `boundary`/`agent_name`/`async_batches`/`provenance`/
    # `request_urls`, it is NEVER fed into `digest()`, so every existing
    # tape's content digest is unchanged and a pre-v7 tape upcasts to
    # `[200] * len(exchanges)` / `["application/json"] * len(exchanges)`.
    # Always read through `exchange_status`/`exchange_content_type` (below),
    # never indexed directly — those default to (200, "application/json") for
    # any index these lists don't cover, which happens not just for a pre-v7
    # upcast but also for a `Tape` hand-built with `exchanges=` directly and
    # no `response_status=`/`response_content_type=` (e.g. `tournament.py`'s
    # single/pair-exchange cost-estimation probe tapes, which never go
    # through `append_exchange`/`from_bytes`/`load`).
    response_status: list[int] = field(default_factory=list)
    response_content_type: list[str] = field(default_factory=list)
    # Request-arrival witness log (v8): parallel-indexed to `exchanges` (which is
    # in COMPLETION order) -- the ordinal at which each request reached the async
    # transport or record proxy, `None` when unknown (sync, pre-v8). Only the
    # relative order matters, so gaps are fine. Replay uses it to give identical
    # concurrent requests their own responses. Metadata only, NEVER fed into
    # `digest()`. Read through `exchange_arrival`.
    arrival_order: list[int | None] = field(default_factory=list)
    # Request-method and response-header logs (v9), parallel-indexed to
    # `exchanges`. `""` means the method is unknown (pre-v9, or hand-built), so a
    # reader must not claim to have checked it. `response_headers` holds only
    # allowlisted, non-secret headers a replay has to serve back (today
    # Bedrock's `x-amzn-errortype`). Metadata only, NEVER fed into `digest()`.
    # Read through `exchange_method`/`exchange_headers`.
    request_methods: list[str] = field(default_factory=list)
    response_headers: list[dict[str, str]] = field(default_factory=list)
    # Not persisted. Lives on the tape because several transports can share one.
    _arrivals: int | None = field(default=None, init=False, repr=False, compare=False)

    def next_arrival(self) -> int:
        """The next arrival ordinal, after every one already on this tape."""
        if self._arrivals is None:
            self._arrivals = 1 + max((a for a in self.arrival_order if a is not None), default=-1)
        arrival, self._arrivals = self._arrivals, self._arrivals + 1
        return arrival

    def append_exchange(
        self,
        request_body: bytes,
        response_body: bytes,
        request_url: str | None = None,
        response_status: int | None = None,
        response_content_type: str | None = None,
        arrival: int | None = None,
        request_method: str | None = None,
        response_headers: dict[str, str] | None = None,
    ) -> None:
        # Pad first: a hand-built tape may carry exchanges without this log.
        self.arrival_order += [None] * (len(self.exchanges) - len(self.arrival_order))
        self.arrival_order.append(arrival)
        self.request_methods += [""] * (len(self.exchanges) - len(self.request_methods))
        self.request_methods.append(request_method or "")
        missing = len(self.exchanges) - len(self.response_headers)
        self.response_headers += [{} for _ in range(missing)]
        self.response_headers.append(dict(response_headers or {}))
        self.exchanges.append((request_body, response_body))
        self.request_urls.append(bare_url(request_url) if request_url else "")
        self.response_status.append(response_status if response_status is not None else 200)
        self.response_content_type.append(response_content_type or "application/json")

    def exchange(self, i: int) -> tuple[bytes, bytes]:
        return self.exchanges[i]

    def exchange_status(self, i: int) -> int:
        """Exchange `i`'s recorded HTTP status code, defaulting to 200 for any
        index `response_status` doesn't cover (see the field's docstring)."""
        return self.response_status[i] if i < len(self.response_status) else 200

    def exchange_content_type(self, i: int) -> str:
        """Exchange `i`'s recorded response content-type, defaulting to
        "application/json" for any index `response_content_type` doesn't
        cover (see the field's docstring)."""
        return (
            self.response_content_type[i]
            if i < len(self.response_content_type)
            else "application/json"
        )

    def exchange_arrival(self, i: int) -> int | None:
        """Exchange `i`'s arrival ordinal, `None` if it was not recorded."""
        return self.arrival_order[i] if i < len(self.arrival_order) else None

    def exchange_method(self, i: int) -> str:
        """Exchange `i`'s request method, `""` if it was not recorded."""
        return self.request_methods[i] if i < len(self.request_methods) else ""

    def exchange_headers(self, i: int) -> dict[str, str]:
        """Exchange `i`'s recorded response headers (a copy), `{}` by default."""
        return dict(self.response_headers[i]) if i < len(self.response_headers) else {}

    def append_tool_exchange(self, request_frame: bytes, response_frame: bytes) -> None:
        self.tool_exchanges.append((request_frame, response_frame))

    def tool_exchange(self, i: int) -> tuple[bytes, bytes]:
        return self.tool_exchanges[i]

    def _metadata(self) -> dict[str, object]:
        """Everything stored that `digest()` does not cover, with unrecorded
        entries of the per-exchange logs filled in the way readers see them."""
        steps = range(len(self.exchanges))
        return {
            "agent_name": self.agent_name,
            "boundary": self.boundary,
            "content_redacted": self.content_redacted,
            "async_batches": [list(batch) for batch in self.async_batches],
            "provenance": dict(self.provenance),
            "request_urls": [
                self.request_urls[i] if i < len(self.request_urls) else "" for i in steps
            ],
            "response_status": [self.exchange_status(i) for i in steps],
            "response_content_type": [self.exchange_content_type(i) for i in steps],
            "arrival_order": [self.exchange_arrival(i) for i in steps],
            "request_methods": [self.exchange_method(i) for i in steps],
            "response_headers": [self.exchange_headers(i) for i in steps],
        }

    def metadata_differences(self, other: Tape) -> list[str]:
        """Names of the metadata fields on which two tapes differ."""
        theirs = other._metadata()
        return [name for name, value in self._metadata().items() if value != theirs[name]]

    def digest(self) -> str:
        """sha256 hash chain over draws, then LLM exchanges, then tool exchanges
        — the tape fingerprint. An empty tool log contributes nothing, so the
        digest of any pre-tool (LLM-only) tape is byte-identical to before.

        Draw chain framing (`DIGEST_CHAIN_VERSION` = 2, constants.py): each
        draw's `kind` and `value` is hashed through a FIXED-WIDTH sha256 hex
        digest before framing, exactly like exchange/tool-exchange lines
        already were. A draw value is raw, environment/agent-controlled text
        (e.g. a POSIX env var value, which may contain `:` or `\\n`); framing
        it as a variable-length string let a crafted value forge what looked
        like an extra `D:`/`X:`/`T:` record, so two structurally different
        draw logs could hash equal. Fixed-width framing removes the ambiguity:
        no draw content can ever produce chain-delimiter bytes."""
        h = hashlib.sha256()
        for kind, value in self.draws:
            h.update(
                b"D:"
                + sha256_hex(kind.encode()).encode()
                + b":"
                + sha256_hex(value.encode()).encode()
                + b"\n"
            )
        for req, resp in self.exchanges:
            h.update(b"X:" + sha256_hex(req).encode() + b":" + sha256_hex(resp).encode() + b"\n")
        for req, resp in self.tool_exchanges:
            h.update(b"T:" + sha256_hex(req).encode() + b":" + sha256_hex(resp).encode() + b"\n")
        return h.hexdigest()

    def to_bytes(self) -> bytes:
        """Serialize to the current versioned envelope (magic + uint16 version +
        a content-addressed, zstd-compressed binary container). Shared blobs are
        stored once by sha256, and there is no base64, so the ~1.33x base64
        blow-up of the legacy format is gone. Read back with `from_bytes`."""
        return _encode_v9(self)

    @classmethod
    def from_bytes(cls, data: bytes, *, max_decoded_bytes: int | None = None) -> Tape:
        """Deserialize a tape blob produced by any released `to_bytes`.

        Dispatches on the envelope version and runs the read-time upcaster chain
        up to the current schema. Legacy blobs with no magic marker (the original
        JSON + base64 encoding) are detected and loaded as format version 1.

        Raises `TapeTooLargeError` past the decode limit (see that class)."""
        f = _decode(data, _decode_limit(max_decoded_bytes))
        tape = cls(
            boundary=f["boundary"],
            agent_name=f["agent_name"],
            content_redacted=f.get("content_redacted", False),
        )
        tape.draws = [tuple(pair) for pair in f["draws"]]
        tape.exchanges = f["exchanges"]
        tape.tool_exchanges = f["tool_exchanges"]
        tape.async_batches = [list(b) for b in f.get("async_batches", [])]
        tape.provenance = dict(f.get("provenance", {}))
        tape.request_urls = list(f.get("request_urls", []))
        tape.response_status = list(f.get("response_status", []))
        tape.response_content_type = list(f.get("response_content_type", []))
        tape.arrival_order = list(f.get("arrival_order", []))
        tape.request_methods = list(f.get("request_methods", []))
        tape.response_headers = [dict(h) for h in f.get("response_headers", [])]
        return tape

    def save(self, path: str) -> None:
        """Replace the tape at ``path`` in one transaction: a failed save leaves
        the previous tape intact, and a concurrent `load` sees one or the other."""
        con = open_sqlite(path)
        try:
            con.execute("BEGIN IMMEDIATE")
            self._write_tables(con)
            con.execute("COMMIT")
        finally:
            con.close()

    def append_to_file(self, path: str, start: int) -> None:
        """Add `exchanges[start:]` to the tape file at ``path`` in one transaction,
        so the file is a valid tape after every call. `start` is how many
        exchanges the file already holds; with 0, a missing tape is written in
        full. Draws and tool exchanges are only written with a new tape.

        Raises `TapeChangedError`, writing nothing, if the file holds anything
        else: it is never overwritten."""
        changed = f"tape at {path!r} was changed or removed by someone else"
        if start and not Path(path).exists():
            raise TapeChangedError(changed)
        con = open_sqlite(path)
        try:
            con.execute("BEGIN IMMEDIATE")
            if not con.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'events'"
            ).fetchone():
                if start:
                    raise TapeChangedError(changed)
                self._write_tables(con)
            else:
                (held,) = con.execute(
                    "SELECT COUNT(*) FROM events WHERE kind = 'exchange'"
                ).fetchone()
                last = con.execute(
                    "SELECT a, b FROM events WHERE kind = 'exchange' ORDER BY seq DESC LIMIT 1"
                ).fetchone()
                expected = tuple(map(sha256_hex, self.exchanges[start - 1])) if start else None
                if held != start or last != expected:
                    raise TapeChangedError(changed)
                if len(self.exchanges) == start:
                    return  # nothing new: leave the file as it is
                self._write_exchanges(con, "exchange", self.exchanges[start:])
                self._write_meta(con)
            con.execute("COMMIT")
        finally:
            con.close()  # rolls back anything not committed

    def _write_tables(self, con: sqlite3.Connection) -> None:
        for statement in _TAPE_SCHEMA:
            con.execute(statement)
        for kind, value in self.draws:
            con.execute("INSERT INTO events (kind, a, b) VALUES ('draw', ?, ?)", (kind, value))
        self._write_exchanges(con, "exchange", self.exchanges)
        self._write_exchanges(con, "tool_exchange", self.tool_exchanges)
        self._write_meta(con)

    @staticmethod
    def _write_exchanges(
        con: sqlite3.Connection, kind: str, pairs: list[tuple[bytes, bytes]]
    ) -> None:
        for req, resp in pairs:
            rh, sh = sha256_hex(req), sha256_hex(resp)
            con.execute("INSERT OR IGNORE INTO blobs VALUES (?, ?)", (rh, _ZSTD.compress(req)))
            con.execute("INSERT OR IGNORE INTO blobs VALUES (?, ?)", (sh, _ZSTD.compress(resp)))
            con.execute("INSERT INTO events (kind, a, b) VALUES (?, ?, ?)", (kind, rh, sh))

    def _write_meta(self, con: sqlite3.Connection) -> None:
        con.execute("INSERT OR REPLACE INTO meta VALUES ('boundary', ?)", (self.boundary,))
        con.execute("INSERT OR REPLACE INTO meta VALUES ('agent_name', ?)", (self.agent_name,))
        con.execute(
            "INSERT OR REPLACE INTO meta VALUES ('content_redacted', ?)",
            (str(int(self.content_redacted)),),
        )
        # Concurrency-batch log as a JSON meta value (structural, not an event
        # stream). Absent on legacy DBs -> loads as empty (see `load`).
        con.execute(
            "INSERT OR REPLACE INTO meta VALUES ('async_batches', ?)",
            (json.dumps(self.async_batches),),
        )
        # Provenance witness block (v5), request-URL witness log (v6), and
        # response status/content-type witness logs (v7), persisted as
        # JSON meta values for the same reason `async_batches` is:
        # structural, not an event stream. Absent on legacy DBs (written
        # before each field existed) -> loads as `{}` / `[""] *
        # len(exchanges)` / `[200] * len(exchanges)` / `["application/
        # json"] * len(exchanges)`, same upcast discipline as
        # `to_bytes`/`from_bytes` (see `load`). None of these fields feed
        # `digest()` — this is metadata persistence only.
        con.execute(
            "INSERT OR REPLACE INTO meta VALUES ('provenance', ?)",
            (json.dumps(self.provenance),),
        )
        con.execute(
            "INSERT OR REPLACE INTO meta VALUES ('request_urls', ?)",
            (json.dumps(self.request_urls),),
        )
        con.execute(
            "INSERT OR REPLACE INTO meta VALUES ('response_status', ?)",
            (json.dumps(self.response_status),),
        )
        con.execute(
            "INSERT OR REPLACE INTO meta VALUES ('response_content_type', ?)",
            (json.dumps(self.response_content_type),),
        )
        con.execute(
            "INSERT OR REPLACE INTO meta VALUES ('arrival_order', ?)",
            (json.dumps(self.arrival_order),),
        )
        con.execute(
            "INSERT OR REPLACE INTO meta VALUES ('request_methods', ?)",
            (json.dumps(self.request_methods),),
        )
        con.execute(
            "INSERT OR REPLACE INTO meta VALUES ('response_headers', ?)",
            (json.dumps(self.response_headers),),
        )

    @classmethod
    def load(cls, path: str, *, max_decoded_bytes: int | None = None) -> Tape:
        # `sqlite3.connect` auto-creates an empty file at connect time for a
        # path whose parent directory exists but whose file doesn't -- check
        # existence FIRST so a typo'd path raises cleanly instead of leaving
        # a junk empty `.sqlite` file behind as a side effect.
        if not Path(path).exists():
            raise FileNotFoundError(f"no tape file at {path!r}")
        limit = _decode_limit(max_decoded_bytes)
        con = open_sqlite(path)
        try:
            con.execute("BEGIN")  # one snapshot, so a concurrent save is all or nothing
            raw_blobs = dict(con.execute("SELECT hash, data FROM blobs").fetchall())
            _check_decoded_size((bytes(v) for v in raw_blobs.values()), limit)
            blobs = {k: _checked_blob(k, bytes(v)) for k, v in raw_blobs.items()}
            meta = dict(con.execute("SELECT key, value FROM meta").fetchall())
            tape = cls(
                boundary=meta.get("boundary", BOUNDARY_V1),
                agent_name=meta.get("agent_name", ""),
                content_redacted=bool(int(meta.get("content_redacted", "0"))),
            )
            tape.async_batches = [list(b) for b in json.loads(meta.get("async_batches", "[]"))]
            tape.provenance = dict(json.loads(meta.get("provenance", "{}")))
            for kind, a, b in con.execute("SELECT kind, a, b FROM events ORDER BY seq").fetchall():
                if kind == "draw":
                    tape.draws.append((a, b))
                elif kind == "exchange":
                    tape.exchanges.append((blobs[a], blobs[b]))
                elif kind == "tool_exchange":
                    tape.tool_exchanges.append((blobs[a], blobs[b]))
            if "request_urls" in meta:
                tape.request_urls = list(json.loads(meta["request_urls"]))
            else:
                tape.request_urls = [""] * len(tape.exchanges)
            if "response_status" in meta:
                tape.response_status = list(json.loads(meta["response_status"]))
            else:
                tape.response_status = [200] * len(tape.exchanges)
            if "response_content_type" in meta:
                tape.response_content_type = list(json.loads(meta["response_content_type"]))
            else:
                tape.response_content_type = ["application/json"] * len(tape.exchanges)
            if "arrival_order" in meta:
                tape.arrival_order = list(json.loads(meta["arrival_order"]))
            else:
                tape.arrival_order = [None] * len(tape.exchanges)
            if "request_methods" in meta:
                tape.request_methods = list(json.loads(meta["request_methods"]))
            else:
                tape.request_methods = [""] * len(tape.exchanges)
            if "response_headers" in meta:
                tape.response_headers = [dict(h) for h in json.loads(meta["response_headers"])]
            else:
                tape.response_headers = [{} for _ in tape.exchanges]
            return tape
        except CorruptTapeError:
            raise
        except _DECODE_ERRORS as exc:
            raise CorruptTapeError(f"tape does not decode ({type(exc).__name__}: {exc})") from exc
        finally:
            con.close()


# ── to_bytes / from_bytes codec ─────────────────────────────────────────────
#
# The envelope is:  TAPE_MAGIC | uint16 version | version-specific body.
# `from_bytes` reads the version, decodes the body to a canonical `_Fields`
# dict, then walks the read-time upcaster chain up to TAPE_FORMAT_VERSION.
# `_Fields` is the version-independent shape every decoder yields and every
# upcaster transforms — decoupling on-disk encodings from the in-memory tape.
_Fields = dict[str, Any]


def _encode_v9(tape: Tape) -> bytes:
    """Version-9 body (v8 plus `request_methods` and `response_headers`): a JSON header
    (boundary, agent_name, draws, the LLM
    exchange hash pairs, the tool-exchange hash pairs, the concurrency-batch log,
    the provenance witness block, the request-URL witness log, the response
    status/content-type witness logs, and the dedup'd blob-hash order) followed
    by, for each unique blob in order, a uint32 length + its zstd-compressed
    bytes. Content-addressed (each distinct request/response stored once, LLM
    and tool blobs sharing one store) and base64-free. LLM blobs are ordered
    first, so an LLM-only tape's blob layout is identical to the v2 format
    that preceded the tool log. `response_status`/`response_content_type` are
    the only addition over v6: two lists parallel-indexed to `exchanges`,
    `200`/`"application/json"` for any exchange recorded with neither known
    (mirroring `request_urls`'s `""`-for-unknown convention)."""
    order: list[str] = []
    seen: dict[str, bytes] = {}
    for req, resp in (*tape.exchanges, *tape.tool_exchanges):
        for blob in (req, resp):
            h = sha256_hex(blob)
            if h not in seen:
                seen[h] = blob
                order.append(h)
    header = {
        "boundary": tape.boundary,
        "agent_name": tape.agent_name,
        "draws": tape.draws,
        "exchanges": [[sha256_hex(req), sha256_hex(resp)] for req, resp in tape.exchanges],
        "tool_exchanges": [
            [sha256_hex(req), sha256_hex(resp)] for req, resp in tape.tool_exchanges
        ],
        "async_batches": tape.async_batches,
        "provenance": tape.provenance,
        "request_urls": tape.request_urls,
        "response_status": tape.response_status,
        "response_content_type": tape.response_content_type,
        "arrival_order": tape.arrival_order,
        "request_methods": tape.request_methods,
        "response_headers": tape.response_headers,
        "blob_hashes": order,
        "content_redacted": tape.content_redacted,
    }
    header_json = json.dumps(header).encode()
    parts: list[bytes] = [
        TAPE_MAGIC,
        struct.pack(">H", TAPE_FORMAT_VERSION),
        struct.pack(">I", len(header_json)),
        header_json,
    ]
    for h in order:
        comp = _ZSTD.compress(seen[h])
        parts.append(struct.pack(">I", len(comp)))
        parts.append(comp)
    return b"".join(parts)


def _decode_v1_json(body: bytes) -> _Fields:
    """Legacy format: a JSON object with base64-encoded exchange bodies."""
    d = json.loads(body)
    return {
        "boundary": d["boundary"],
        "agent_name": d["agent_name"],
        "draws": [tuple(pair) for pair in d["draws"]],
        "exchanges": [
            (base64.b64decode(req), base64.b64decode(resp)) for req, resp in d["exchanges"]
        ],
        "content_redacted": d.get("content_redacted", False),
    }


def _split_blob_container(body: bytes) -> tuple[Any, list[tuple[str, bytes]]]:
    """Parse the shared binary container into (header, (hash, frame) pairs)."""
    (header_len,) = struct.unpack_from(">I", body, 0)
    off = 4
    header = json.loads(body[off : off + header_len])
    off += header_len
    frames: list[tuple[str, bytes]] = []
    for h in header["blob_hashes"]:
        (blob_len,) = struct.unpack_from(">I", body, off)
        off += 4
        frames.append((h, body[off : off + blob_len]))
        off += blob_len
    return header, frames


def _read_blob_container(body: bytes) -> tuple[Any, dict[str, bytes]]:
    header, frames = _split_blob_container(body)
    return header, {h: _checked_blob(h, frame) for h, frame in frames}


def _decode_v2_binary(body: bytes) -> _Fields:
    """Content-addressed zstd container without a tool log (pre-v3)."""
    header, blobs = _read_blob_container(body)
    return {
        "boundary": header["boundary"],
        "agent_name": header["agent_name"],
        "draws": [tuple(pair) for pair in header["draws"]],
        "exchanges": [(blobs[req], blobs[resp]) for req, resp in header["exchanges"]],
        "content_redacted": header.get("content_redacted", False),
    }


def _decode_v3_binary(body: bytes) -> _Fields:
    """Content-addressed zstd container with a tool log but no concurrency-batch
    log (the pre-v4 encoding). Upcasts to an empty `async_batches`."""
    header, blobs = _read_blob_container(body)
    return {
        "boundary": header["boundary"],
        "agent_name": header["agent_name"],
        "draws": [tuple(pair) for pair in header["draws"]],
        "exchanges": [(blobs[req], blobs[resp]) for req, resp in header["exchanges"]],
        "tool_exchanges": [
            (blobs[req], blobs[resp]) for req, resp in header.get("tool_exchanges", [])
        ],
        "content_redacted": header.get("content_redacted", False),
    }


def _decode_v4_binary(body: bytes) -> _Fields:
    """Content-addressed zstd container written by the pre-v5 encoder (adds the
    concurrency-batch log `async_batches` over v3, but has no `provenance`)."""
    header, blobs = _read_blob_container(body)
    return {
        "boundary": header["boundary"],
        "agent_name": header["agent_name"],
        "draws": [tuple(pair) for pair in header["draws"]],
        "exchanges": [(blobs[req], blobs[resp]) for req, resp in header["exchanges"]],
        "tool_exchanges": [
            (blobs[req], blobs[resp]) for req, resp in header.get("tool_exchanges", [])
        ],
        "async_batches": [list(b) for b in header.get("async_batches", [])],
        "content_redacted": header.get("content_redacted", False),
    }


def _decode_v5_binary(body: bytes) -> _Fields:
    """Content-addressed zstd container written by the pre-v6 encoder (adds
    the `provenance` witness block over v4, but has no `request_urls`)."""
    header, blobs = _read_blob_container(body)
    return {
        "boundary": header["boundary"],
        "agent_name": header["agent_name"],
        "draws": [tuple(pair) for pair in header["draws"]],
        "exchanges": [(blobs[req], blobs[resp]) for req, resp in header["exchanges"]],
        "tool_exchanges": [
            (blobs[req], blobs[resp]) for req, resp in header.get("tool_exchanges", [])
        ],
        "async_batches": [list(b) for b in header.get("async_batches", [])],
        "provenance": dict(header.get("provenance", {})),
        "content_redacted": header.get("content_redacted", False),
    }


def _decode_v6_binary(body: bytes) -> _Fields:
    """Content-addressed zstd container written by the pre-v7 encoder (adds
    the `request_urls` witness log over v5, but has no `response_status`/
    `response_content_type`)."""
    header, blobs = _read_blob_container(body)
    return {
        "boundary": header["boundary"],
        "agent_name": header["agent_name"],
        "draws": [tuple(pair) for pair in header["draws"]],
        "exchanges": [(blobs[req], blobs[resp]) for req, resp in header["exchanges"]],
        "tool_exchanges": [
            (blobs[req], blobs[resp]) for req, resp in header.get("tool_exchanges", [])
        ],
        "async_batches": [list(b) for b in header.get("async_batches", [])],
        "provenance": dict(header.get("provenance", {})),
        "request_urls": list(header.get("request_urls", [])),
        "content_redacted": header.get("content_redacted", False),
    }


def _decode_v7_binary(body: bytes) -> _Fields:
    """Content-addressed zstd container written by the pre-v8 encoder (adds the
    `response_status`/`response_content_type` witness logs over v6)."""
    header, blobs = _read_blob_container(body)
    return {
        "boundary": header["boundary"],
        "agent_name": header["agent_name"],
        "draws": [tuple(pair) for pair in header["draws"]],
        "exchanges": [(blobs[req], blobs[resp]) for req, resp in header["exchanges"]],
        "tool_exchanges": [
            (blobs[req], blobs[resp]) for req, resp in header.get("tool_exchanges", [])
        ],
        "async_batches": [list(b) for b in header.get("async_batches", [])],
        "provenance": dict(header.get("provenance", {})),
        "request_urls": list(header.get("request_urls", [])),
        "response_status": list(header.get("response_status", [])),
        "response_content_type": list(header.get("response_content_type", [])),
        "content_redacted": header.get("content_redacted", False),
    }


def _decode_v8_binary(body: bytes) -> _Fields:
    """Content-addressed zstd container written by the pre-v9 encoder (adds the
    `arrival_order` witness log over v7)."""
    (header_len,) = struct.unpack_from(">I", body, 0)
    header = json.loads(body[4 : 4 + header_len])
    return {**_decode_v7_binary(body), "arrival_order": list(header.get("arrival_order", []))}


def _decode_v9_binary(body: bytes) -> _Fields:
    """Content-addressed zstd container written by `_encode_v9` (adds
    `request_methods` and `response_headers` over v8)."""
    (header_len,) = struct.unpack_from(">I", body, 0)
    header = json.loads(body[4 : 4 + header_len])
    return {
        **_decode_v8_binary(body),
        "request_methods": list(header.get("request_methods", [])),
        "response_headers": list(header.get("response_headers", [])),
    }


def _upcast_v1_to_v2(fields: _Fields) -> _Fields:
    """v1 -> v2 is an encoding-only change (JSON+base64 -> zstd binary container);
    the logical tape schema is unchanged, so the fields carry forward as-is. This
    seam exists so a future *logical* migration slots in as one more upcaster."""
    return fields


def _upcast_v2_to_v3(fields: _Fields) -> _Fields:
    """v2 -> v3 adds the JSON-RPC tool-exchange log; a pre-v3 tape simply had
    none, so it defaults to empty — leaving every existing tape's content digest
    and replay behavior unchanged."""
    fields.setdefault("tool_exchanges", [])
    return fields


def _upcast_v3_to_v4(fields: _Fields) -> _Fields:
    """v3 -> v4 adds the concurrency-batch log; a pre-v4 tape has none, so it
    defaults to empty. `async_batches` is never hashed into `digest()`, so this
    leaves every existing tape's content digest and replay behavior unchanged."""
    fields.setdefault("async_batches", [])
    return fields


def _upcast_v4_to_v5(fields: _Fields) -> _Fields:
    """v4 -> v5 adds the provenance witness block; a pre-v5 tape has none, so
    it defaults to an empty dict. `provenance` is never hashed into `digest()`,
    so this leaves every existing tape's content digest and replay behavior
    unchanged."""
    fields.setdefault("provenance", {})
    return fields


def _upcast_v5_to_v6(fields: _Fields) -> _Fields:
    """v5 -> v6 adds the request-URL witness log; a pre-v6 tape has none, so it
    defaults to an empty string per already-decoded exchange. `request_urls` is
    never hashed into `digest()`, so this leaves every existing tape's content
    digest and replay behavior unchanged."""
    fields.setdefault("request_urls", [""] * len(fields["exchanges"]))
    return fields


def _upcast_v6_to_v7(fields: _Fields) -> _Fields:
    """v6 -> v7 adds the response status/content-type witness logs; a pre-v7
    tape has neither, so they default to `200`/`"application/json"` per
    already-decoded exchange. Neither field is ever hashed into `digest()`,
    so this leaves every existing tape's content digest and replay behavior
    unchanged."""
    fields.setdefault("response_status", [200] * len(fields["exchanges"]))
    fields.setdefault("response_content_type", ["application/json"] * len(fields["exchanges"]))
    return fields


def _upcast_v7_to_v8(fields: _Fields) -> _Fields:
    """v7 -> v8 adds the request-arrival witness log; a pre-v8 tape never
    recorded it, so it defaults to unknown (`None`) per exchange. It is never
    hashed into `digest()`, so digests and replay behavior are unchanged."""
    fields.setdefault("arrival_order", [None] * len(fields["exchanges"]))
    return fields


def _upcast_v8_to_v9(fields: _Fields) -> _Fields:
    """v8 -> v9 adds the request-method and response-header logs; a pre-v9 tape
    recorded neither, so they default to unknown (`""`) and no headers. Neither
    is hashed into `digest()`."""
    fields.setdefault("request_methods", [""] * len(fields["exchanges"]))
    fields.setdefault("response_headers", [{} for _ in fields["exchanges"]])
    return fields


_DECODERS: dict[int, Callable[[bytes], _Fields]] = {
    1: _decode_v1_json,
    2: _decode_v2_binary,
    3: _decode_v3_binary,
    4: _decode_v4_binary,
    5: _decode_v5_binary,
    6: _decode_v6_binary,
    7: _decode_v7_binary,
    8: _decode_v8_binary,
    9: _decode_v9_binary,
}
_UPCASTERS: dict[int, Callable[[_Fields], _Fields]] = {
    1: _upcast_v1_to_v2,
    2: _upcast_v2_to_v3,
    3: _upcast_v3_to_v4,
    4: _upcast_v4_to_v5,
    5: _upcast_v5_to_v6,
    6: _upcast_v6_to_v7,
    7: _upcast_v7_to_v8,
    8: _upcast_v8_to_v9,
}


def _read_envelope(data: bytes) -> tuple[int, bytes]:
    """Split an envelope into (version, body). A blob without the magic marker is
    a legacy JSON encoding — format version 1 — so it keeps loading."""
    if data[:_MAGIC_LEN] == TAPE_MAGIC:
        (version,) = struct.unpack_from(">H", data, _MAGIC_LEN)
        return version, data[_MAGIC_LEN + 2 :]
    return 1, data


def _decode(data: bytes, limit: int) -> _Fields:
    try:
        return _decode_envelope(data, limit)
    except CorruptTapeError:
        raise
    except _DECODE_ERRORS as exc:
        raise CorruptTapeError(f"tape does not decode ({type(exc).__name__}: {exc})") from exc


def _decode_envelope(data: bytes, limit: int) -> _Fields:
    version, body = _read_envelope(data)
    decoder = _DECODERS.get(version)
    if decoder is None:
        raise CorruptTapeError(
            f"unsupported tape format version {version} "
            f"(this build reads up to {TAPE_FORMAT_VERSION})"
        )
    if version > 1:  # version 1 is uncompressed
        _check_decoded_size((frame for _, frame in _split_blob_container(body)[1]), limit)
    fields = decoder(body)
    v = version
    while v < TAPE_FORMAT_VERSION:  # read-time upcaster chain
        fields = _UPCASTERS[v](fields)
        v += 1
    return fields


# ── pluggable TapeSerializer seam ────────────────────────────────────────────
#
# `Tape.to_bytes`/`Tape.from_bytes` above remain the canonical, versioned
# binary codec that `TapeStore` persists — untouched by this seam. A
# `TapeSerializer` is an *alternative format* (e.g. a debugging-friendly JSON
# dump, or a third-party wire format) a caller can opt into via the registry
# below. Nothing currently reaches for anything but the default `"binary"`
# serializer, so behavior is unchanged.


@runtime_checkable
class TapeSerializer(Protocol):
    """Pluggable tape (de)serialization format, decoupled from persistence
    (see `store.py`'s `StorageBackend` for the persistence-layer seam)."""

    name: str

    def dumps(self, tape: Tape) -> bytes:
        """Serialize ``tape`` to bytes in this serializer's format."""
        ...

    def loads(self, data: bytes) -> Tape:
        """Deserialize bytes previously produced by ``dumps`` back to a ``Tape``."""
        ...


class BinaryTapeSerializer:
    """Default ``TapeSerializer``: the existing versioned binary envelope
    (``Tape.to_bytes``/``Tape.from_bytes``) — what ``TapeStore`` uses today."""

    name = "binary"

    def dumps(self, tape: Tape) -> bytes:
        return tape.to_bytes()

    def loads(self, data: bytes) -> Tape:
        return Tape.from_bytes(data)


SERIALIZER_REGISTRY: Registry[TapeSerializer] = Registry(SERIALIZER_GROUP, kind="tape serializer")
SERIALIZER_REGISTRY.register("binary", BinaryTapeSerializer())


def register_serializer(name: str, serializer: TapeSerializer) -> None:
    """Register a ``TapeSerializer`` instance under ``name``."""
    SERIALIZER_REGISTRY.register(name, serializer)


def get_serializer(name: str = "binary") -> TapeSerializer:
    """Look up a registered serializer by name (default: the binary codec)."""
    return SERIALIZER_REGISTRY.get_or_raise(name)


def registered_serializers() -> list[str]:
    """Sorted names of all registered serializers."""
    return SERIALIZER_REGISTRY.names()


def load_serializer_entry_points(
    *, allow: frozenset[str] | set[str] | None = None, allow_all: bool = False
) -> list[str]:
    """Opt-in: discover third-party serializers advertised under the
    ``tracefork.serializers`` entry-point group (see ``plugins.py`` for the
    security-gating contract — nothing loads unless explicitly allowlisted).
    """
    return SERIALIZER_REGISTRY.load_entry_points(allow=allow, allow_all=allow_all)
