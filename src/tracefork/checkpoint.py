"""Crash-safe incremental (checkpointed) recording.

A crash mid-recording, before ``Tape.save()``/``to_bytes()`` ever runs, loses the
entire in-memory recording. ``CheckpointWriter`` is an opt-in WAL-style companion
that durably commits each recorded exchange to a local SQLite file the instant it
happens, so a crash loses at most the exchange currently in flight, never the
prefix already recorded.

Design (SQLite WAL's rolling/chained-checksum recovery model, and rr/FoundationDB's
"capture minimal nondeterminism, make everything else replayable" lesson, applied
to persistence): each committed exchange is durable and atomic (its own ``BEGIN
IMMEDIATE``/``COMMIT``, reusing ``tape.open_sqlite``'s hardened connection
factory), so recovering from a crash is always an honest linear prefix of what
was recorded — never a torn write, and never a resurrected record from a future
that never completed. ``recover_checkpoint`` returns that prefix alongside a
``was_finalized`` flag; a recovered-but-not-finalized tape is explicitly marked
incomplete rather than silently treated as a clean, complete recording.

**One run per file.** A path holding the exchanges of a recording that did not
finish is refused (``CheckpointInUseError``) rather than mixed with a new run or
overwritten; recover it first, or use another path. A finalized file, or one with
no exchanges, is reset. The finished tape itself stays until the new run
finalizes, so after a crash ``recover_checkpoint`` returns the new run while
``Tape.load`` still returns the last completed one. A writer that another writer
has replaced on the same path raises on its next write.

The tape's ``provenance`` (matcher and redaction markers) and
``content_redacted`` flag are stored too (``mark_tape``), so a recovered tape is
still refused by fork without its redactor, or shown as forensic-only.

**Scope**: only ``exchanges`` are checkpointed — not nondeterminism draws
(``Tape.draws``) or tool exchanges. This is a narrower-than-ideal but honest
boundary: a crash-recovered tape has an accurate exchange prefix but no draw log,
so it is best used as forensic evidence of "how far did recording get" rather than
a bit-exact-replayable artifact in its own right. A clean ``finalize()`` (normal,
non-crash exit) writes the *complete* tape — draws included — as ``Tape.save`` does,
so a finalized checkpoint is exactly as replayable as any other saved tape.

Usage::

    writer = CheckpointWriter(path, agent_name="my-agent")
    # ... pass writer.append_exchange as an `on_exchange` hook to a transport ...
    writer.finalize(tape)  # on clean completion

    tape, was_finalized = recover_checkpoint(path)  # after a crash, or to inspect

``read_new_exchanges``/``checkpoint_status`` are the read-only, incremental
counterpart to ``recover_checkpoint``'s full-prefix reconstruction: a live-tail
consumer (``live.py``'s ``tail_checkpoint``) polls them directly
against the same file a ``CheckpointWriter`` is actively appending to, without
paying to rebuild a ``Tape`` on every poll.
"""

from __future__ import annotations

import json
import os
import secrets
import sqlite3
from typing import Any

from .constants import BOUNDARY_V1
from .errors import TraceforkError
from .tape import Tape, open_sqlite

__all__ = [
    "CHECKPOINT_DIRS_ENV",
    "CheckpointInUseError",
    "CheckpointPathNotAllowedError",
    "parse_checkpoint_dirs_env",
    "resolve_confined_checkpoint_path",
    "CheckpointWriter",
    "read_new_exchanges",
    "checkpoint_status",
    "recover_checkpoint",
]


_CREATE_CHECKPOINT_SCHEMA = """
    CREATE TABLE IF NOT EXISTS checkpoint_exchanges (
        seq INTEGER PRIMARY KEY AUTOINCREMENT,
        req BLOB NOT NULL,
        resp BLOB NOT NULL,
        arrival INTEGER,
        request_method TEXT,
        request_url TEXT,
        response_status INTEGER,
        response_content_type TEXT,
        response_headers TEXT
    );
    CREATE TABLE IF NOT EXISTS checkpoint_meta (
        key TEXT PRIMARY KEY,
        value TEXT NOT NULL
    );
"""


#: Columns added since the first schema; all nullable.
_ADDED_COLUMNS = (
    ("arrival", "INTEGER"),
    ("request_method", "TEXT"),
    ("request_url", "TEXT"),
    ("response_status", "INTEGER"),
    ("response_content_type", "TEXT"),
    ("response_headers", "TEXT"),
)
_NO_METADATA = (None,) * len(_ADDED_COLUMNS)
_METADATA_COLUMNS = ", ".join(name for name, _kind in _ADDED_COLUMNS)


def _ensure_schema(con: sqlite3.Connection) -> None:
    """Create the checkpoint tables, adding columns a file predates."""
    con.executescript(_CREATE_CHECKPOINT_SCHEMA)
    columns = {row[1] for row in con.execute("PRAGMA table_info(checkpoint_exchanges)")}
    for name, kind in _ADDED_COLUMNS:
        if name not in columns:
            con.execute(f"ALTER TABLE checkpoint_exchanges ADD COLUMN {name} {kind}")


# ── path confinement (security fix) ─────────────────────────────────────────
#
# `open_sqlite` runs `PRAGMA journal_mode=WAL` on whatever file it opens, and
# every helper below runs `_ensure_schema` (`CREATE TABLE IF NOT EXISTS`, plus
# the column migration) before reading — so pointing any of these at
# an arbitrary path WRITES to it (new tables gained, journal_mode flipped)
# even though the caller only wanted to read. `server.py`'s
# `GET /api/checkpoint/tail?path=...` is exactly that: an unauthenticated,
# CSRF-reachable GET taking a caller-supplied path. `resolve_confined_checkpoint_path`
# is the gate: nothing is tailable unless the operator names an allowed
# directory (the server wires it in via `init_checkpoint_dirs`) — the same
# opt-in-only posture `fork_allowlist.py`'s `TRACEFORK_FORK_AGENTS` already
# establishes for the click-to-fork endpoints (merely running the server must
# never be enough, by itself, to let a request touch an arbitrary file).
CHECKPOINT_DIRS_ENV = "TRACEFORK_CHECKPOINT_DIRS"


class CheckpointPathNotAllowedError(RuntimeError, TraceforkError):
    """Raised when a checkpoint path isn't confined to an allowlisted directory."""


def parse_checkpoint_dirs_env(raw: str | None = None) -> list[str]:
    """Parse a comma-separated list of allowed checkpoint directories.

    Reads `TRACEFORK_CHECKPOINT_DIRS` when `raw` is `None` (mirrors
    `fork_allowlist.py`'s `parse_allowlist_env` env-var pattern); an
    unset/empty value parses to `[]` — opt-in only, never a default-open
    allowlist.
    """
    text = os.environ.get(CHECKPOINT_DIRS_ENV, "") if raw is None else raw
    return [entry.strip() for entry in text.split(",") if entry.strip()]


def resolve_confined_checkpoint_path(path: str, allowed_dirs: list[str]) -> str:
    """Resolve `path` and verify it lives inside one of `allowed_dirs`.

    Both `path` and each of `allowed_dirs` are resolved via `os.path.realpath`
    (following symlinks) before comparing, so a symlink can't be used to
    escape a confined directory. Raises `CheckpointPathNotAllowedError`
    (naming what IS allowlisted, the same style
    `fork_allowlist.resolve_agent_fn` already uses) when `allowed_dirs` is
    empty — default deny, an operator must opt in — or `path` resolves
    outside every allowed directory. Returns the resolved, absolute path a
    caller should use in place of the raw, untrusted input, so a later
    `os.path.exists`/`open_sqlite` call can't be re-tricked by a symlink
    swapped in between this check and that use (TOCTOU) for a `path` that
    otherwise pointed inside an allowed directory.
    """
    if not allowed_dirs:
        raise CheckpointPathNotAllowedError(
            "no checkpoint directories are allowlisted; set "
            f"{CHECKPOINT_DIRS_ENV} (or pass --allow-checkpoint-dir to "
            "`tracefork serve`) to opt in"
        )
    real_path = os.path.realpath(path)
    for allowed in allowed_dirs:
        real_allowed = os.path.realpath(allowed)
        if real_path == real_allowed or real_path.startswith(real_allowed + os.sep):
            return real_path
    raise CheckpointPathNotAllowedError(
        f"path {path!r} is not inside an allowlisted checkpoint directory; "
        f"allowlisted: {sorted(allowed_dirs)}"
    )


class CheckpointInUseError(RuntimeError, TraceforkError):
    """The checkpoint path holds another run's unrecovered exchanges."""


class CheckpointWriter:
    """Durably appends recorded exchanges to ``path`` one at a time.

    Each ``append_exchange`` call opens the (WAL-mode) SQLite file, takes a
    ``BEGIN IMMEDIATE`` write lock, inserts the one row, and commits before
    returning — so the exchange is on disk before the caller (a transport's
    record branch) proceeds, not just before the recording session ends.

    ``finalize(tape)`` is the clean-exit path: it writes the complete tape
    (draws included) into the same file, in ``Tape.save``'s layout — under
    separate table names, so it does not disturb the incremental log already
    written — and marks the checkpoint ``was_finalized``, both in one
    transaction. Call it once, after the recording session completes normally.

    Raises ``CheckpointInUseError`` for a path holding an unfinished recording.
    """

    def __init__(
        self,
        path: str,
        *,
        agent_name: str = "",
        boundary: str = BOUNDARY_V1,
        content_redacted: bool = False,
    ) -> None:
        self.path = path
        self._marked: tuple[dict[str, str], bool] | None = None
        # The next exchange's arrival, method and URL, stashed by `mark_tape`.
        self._pending: tuple[int | str | None, ...] = _NO_METADATA
        self._token = secrets.token_hex(8)
        con = open_sqlite(path)
        try:
            _ensure_schema(con)
            con.execute("BEGIN IMMEDIATE")
            meta = dict(con.execute("SELECT key, value FROM checkpoint_meta").fetchall())
            (held,) = con.execute("SELECT COUNT(*) FROM checkpoint_exchanges").fetchone()
            extra = 0
            if meta.get("was_finalized") == "1" and "writer" not in meta:
                # Before `writer` existed, a crashed run could add its rows to an
                # already finalized file, and recovery never returned them.
                has_tape = con.execute(
                    "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'events'"
                ).fetchone()
                count = "SELECT COUNT(*) FROM events WHERE kind = 'exchange'"
                saved = con.execute(count).fetchone()[0] if has_tape else 0
                extra = held - saved
            if extra > 0:
                raise CheckpointInUseError(
                    f"checkpoint {path!r} holds {extra} exchange(s) from a later recording that "
                    "did not finish, after the finished one; copy the file somewhere safe and "
                    "use another path"
                )
            if held and meta.get("was_finalized") != "1":
                raise CheckpointInUseError(
                    f"checkpoint {path!r} holds {held} exchange(s) from a recording that did not "
                    "finish; save them with recover_checkpoint() and delete the file, or use "
                    "another path"
                )
            # `seq` is AUTOINCREMENT, so a live tail's position stays valid.
            con.execute("DELETE FROM checkpoint_exchanges")
            con.execute("DELETE FROM checkpoint_meta")
            con.executemany(
                "INSERT INTO checkpoint_meta (key, value) VALUES (?, ?)",
                [
                    ("agent_name", agent_name),
                    ("boundary", boundary),
                    ("was_finalized", "0"),
                    ("content_redacted", str(int(content_redacted))),
                    ("writer", self._token),
                ],
            )
            con.execute("COMMIT")
        finally:
            con.close()

    def _begin(self, con: sqlite3.Connection) -> None:
        """Take the write lock and check that no later writer took the path over."""
        con.execute("BEGIN IMMEDIATE")
        row = con.execute("SELECT value FROM checkpoint_meta WHERE key = 'writer'").fetchone()
        if row is None or row[0] != self._token:
            raise CheckpointInUseError(
                f"checkpoint {self.path!r} was taken over by another recording"
            )

    def mark_tape(self, tape: Tape) -> None:
        """Persist `tape`'s provenance and `content_redacted` so a recovered
        tape keeps them. The transports call this before `append_exchange` when
        that is their `on_exchange` hook. Markers only accumulate.

        Also stashes the just-appended exchange's per-exchange metadata, keeping
        `append_exchange`'s two-argument hook signature."""
        last = len(tape.exchanges) - 1
        url = tape.request_urls[last] if last < len(tape.request_urls) else ""
        self._pending = (
            tape.exchange_arrival(last),
            tape.exchange_method(last),
            url,
            tape.exchange_status(last),
            tape.exchange_content_type(last),
            json.dumps(tape.exchange_headers(last)),
        )
        state = (dict(tape.provenance), tape.content_redacted)
        if state == self._marked:
            return
        con = open_sqlite(self.path)
        try:
            self._begin(con)
            row = con.execute(
                "SELECT value FROM checkpoint_meta WHERE key = 'provenance'"
            ).fetchone()
            merged = {**(json.loads(row[0]) if row else {}), **tape.provenance}
            con.execute(
                "INSERT OR REPLACE INTO checkpoint_meta (key, value) VALUES ('provenance', ?)",
                (json.dumps(merged),),
            )
            if tape.content_redacted:
                con.execute(
                    "INSERT OR REPLACE INTO checkpoint_meta (key, value) "
                    "VALUES ('content_redacted', '1')"
                )
            con.execute("COMMIT")
        finally:
            con.close()
        self._marked = state

    def append_exchange(self, request_body: bytes, response_body: bytes) -> None:
        """Durably commit one exchange. Safe to pass directly as an
        ``on_exchange`` hook to ``TraceforkTransport``/``AsyncTraceforkTransport``."""
        con = open_sqlite(self.path)
        try:
            self._begin(con)
            con.execute(
                f"INSERT INTO checkpoint_exchanges (req, resp, {_METADATA_COLUMNS}) "
                f"VALUES (?, ?{', ?' * len(_ADDED_COLUMNS)})",
                (request_body, response_body, *self._pending),
            )
            self._pending = _NO_METADATA
            con.execute("COMMIT")
        finally:
            con.close()

    def finalize(self, tape: Tape) -> None:
        """Write the complete ``tape`` (draws + exchanges + tool exchanges) and
        mark this checkpoint ``was_finalized``. Call once, on
        clean completion of the recording session this writer was backing."""
        con = open_sqlite(self.path)
        try:
            self._begin(con)
            tape._write_tables(con)
            con.execute(
                "INSERT OR REPLACE INTO checkpoint_meta (key, value) VALUES ('was_finalized', '1')"
            )
            con.execute("COMMIT")
        finally:
            con.close()


def read_new_exchanges(path: str, since_seq: int = 0) -> list[tuple[int, bytes, bytes]]:
    """Read exchanges committed after ``since_seq``, in commit order.

    The incremental-read counterpart to ``CheckpointWriter.append_exchange``:
    a live-tail consumer polling this file only wants what's NEW since its
    last poll, not the whole prefix ``recover_checkpoint`` reconstructs.
    Read-only as far as data goes — never modifies any row in
    ``checkpoint_meta`` or ``checkpoint_exchanges`` (it does run the idempotent
    schema creation and column migration, see the path-confinement note
    above). Same missing-file guard as ``recover_checkpoint``.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"no checkpoint file at {path!r}")
    con = open_sqlite(path)
    try:
        _ensure_schema(con)
        rows = con.execute(
            "SELECT seq, req, resp FROM checkpoint_exchanges WHERE seq > ? ORDER BY seq",
            (since_seq,),
        ).fetchall()
        return [(seq, bytes(req), bytes(resp)) for seq, req, resp in rows]
    finally:
        con.close()


def checkpoint_status(path: str) -> dict[str, Any]:
    """``was_finalized``/``agent_name``/``exchange_count`` for the checkpoint
    at ``path`` — a cheap status probe for a live-tail poller, so it doesn't
    have to reconstruct (or discard) a full ``Tape`` just to check whether the
    recording it's following has finished. Same missing-file guard as
    ``recover_checkpoint``/``read_new_exchanges``.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"no checkpoint file at {path!r}")
    con = open_sqlite(path)
    try:
        _ensure_schema(con)
        meta = dict(con.execute("SELECT key, value FROM checkpoint_meta").fetchall())
        (exchange_count,) = con.execute("SELECT COUNT(*) FROM checkpoint_exchanges").fetchone()
        return {
            "was_finalized": meta.get("was_finalized") == "1",
            "agent_name": meta.get("agent_name", ""),
            "exchange_count": exchange_count,
        }
    finally:
        con.close()


def recover_checkpoint(path: str) -> tuple[Tape, bool]:
    """Recover the tape at ``path`` written by a ``CheckpointWriter``.

    Returns ``(tape, was_finalized)``. If the checkpoint was cleanly
    ``finalize``d, ``tape`` is the complete tape (loaded via ``Tape.load``) and
    ``was_finalized`` is ``True``. Otherwise ``tape`` is reconstructed from
    exactly the exchanges durably committed before the crash (an honest linear
    prefix, in commit order — never a torn or reordered record), with no draws
    (see the module docstring's scope note), and ``was_finalized`` is ``False``.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"no checkpoint file at {path!r}")
    con = open_sqlite(path)
    try:
        _ensure_schema(con)
        con.execute("BEGIN")  # one snapshot of the flag and the rows
        meta = dict(con.execute("SELECT key, value FROM checkpoint_meta").fetchall())
        was_finalized = meta.get("was_finalized") == "1"
        if was_finalized:
            return Tape.load(path), True
        tape = Tape(
            agent_name=meta.get("agent_name", ""),
            boundary=meta.get("boundary", BOUNDARY_V1),
            content_redacted=meta.get("content_redacted") == "1",
        )
        rows = con.execute(
            f"SELECT req, resp, {_METADATA_COLUMNS} FROM checkpoint_exchanges ORDER BY seq"
        ).fetchall()
        for req, resp, arrival, method, url, status, content_type, headers in rows:
            tape.append_exchange(
                bytes(req),
                bytes(resp),
                arrival=arrival,
                request_method=method,
                request_url=url,
                response_status=status,
                response_content_type=content_type,
                response_headers=json.loads(headers) if headers else None,
            )
        tape.provenance = dict(json.loads(meta.get("provenance", "{}")))
        return tape, False
    finally:
        con.close()
