"""bundle.py — lossless tape+branch trajectory export/import (portable bundle).

A bundle is literally a second, smaller ``store.db``: same DDL, same
``Tape.to_bytes()`` envelope, zero new serialization format. This mirrors
``git bundle``'s model — a self-contained export that downstream tooling can
open directly with no new reader code path — a scoped-down valid ``store.db``
IS the bundle, rather than a bespoke archive format (it is NOT a transitive
closure: see the direct-branches-only note below).

"Lossless" covers the tape BLOBs and every ``branches`` column, including
``branch_digest``/``parent_tape_digest``/``divergence_exchange_digest``/
``intervened_steps_json``/``confinement_tier``. A bundle written before those
were carried has their defaults, and re-importing over an existing identical
branch is a no-op that does not backfill them, reported with
:class:`~tracefork.store.TapeMetadataWarning`.

``export_bundle`` copies a run's ``tapes``/``branches`` BLOB columns
byte-for-byte (via :meth:`TapeStore.raw_tape_row`/``raw_branch_rows`` /
``install_raw_tape_row``/``install_raw_branch_row`` — see ``store.py``) into
a fresh ``store.db`` file: no ``Tape.from_bytes``/``to_bytes`` decode-reencode
round trip, so the bundle's stored bytes are identical to the source store's,
not merely digest-equal.

``import_bundle`` goes the other way through the EXISTING (CAS-guarded)
``save_tape``/``save_branch`` write path — never a raw ``INSERT`` — so a
collision on import (an existing ``run_id``/``branch_id`` with genuinely
different content) is caught as a :class:`~tracefork.store.TapeConflictError`
instead of silently clobbering the prior data; reusing the exact same
``run_id``/``branch_id`` with byte-identical content is an idempotent no-op.
Ids that match by digest but differ in metadata keep the target's row and warn
(:class:`~tracefork.store.TapeMetadataWarning`); they are not an error.
``save_branch``'s ``branch_id=`` parameter lets import preserve a branch's id across
stores, matching the run_id it diverged from.

Only the run's DIRECT branches are exported — the branch DAG's next
generation (a branch promoted to its own tape via
``save_tape(delta_tape, run_id=branch_id)``) is a separate run and gets its
own bundle if wanted. Offline/$0: pure local file I/O, no network.

``export_bundle`` never overwrites: the output must be missing, zero bytes, or
already hold exactly this bundle. It builds in a temporary directory beside the
output and renames into place, so a failure leaves no partial file.
"""

from __future__ import annotations

import os
import shutil
import sqlite3
import stat
import tempfile
from dataclasses import dataclass, field

from .store import _BRANCH_COLUMNS, TapeConflictError, TapeStore, _BranchRow

__all__ = ["BundleExportResult", "BundleImportResult", "export_bundle", "import_bundle"]


@dataclass
class BundleExportResult:
    """Outcome of one :func:`export_bundle` call."""

    run_id: str
    branch_ids: list[str] = field(default_factory=list)
    output_path: str = ""


@dataclass
class BundleImportResult:
    """Outcome of one :func:`import_bundle` call — every run_id/branch_id
    that was imported (whether freshly written or an idempotent no-op on
    already-identical content)."""

    run_ids: list[str] = field(default_factory=list)
    branch_ids: list[str] = field(default_factory=list)


def export_bundle(store: TapeStore, run_id: str, output_path: str) -> BundleExportResult:
    """Export ``run_id`` and its direct branches from ``store`` into a fresh,
    self-contained ``store.db`` file at ``output_path`` — a scp-able bundle
    any ``TapeStore`` can open directly, no new reader code path.

    Raw blob copy, byte-for-byte: never decodes/re-encodes tape content (see
    module docstring). Raises ``KeyError`` if ``run_id`` isn't found in
    ``store``.

    ``output_path`` (a symlink is followed) must be missing, a zero-byte file,
    or a bundle already holding exactly these rows, which is left untouched.
    Anything else raises :class:`~tracefork.store.TapeConflictError`. The
    check is repeated just before the rename, which narrows but does not close
    the window between two simultaneous exports to one path.
    """
    tape_row = store.raw_tape_row(run_id)
    if tape_row is None:
        raise KeyError(f"run_id {run_id!r} not found")
    branch_rows = store.raw_branch_rows(run_id)
    result = BundleExportResult(
        run_id=run_id,
        branch_ids=[row[0] for row in branch_rows],
        output_path=output_path,
    )

    target = os.path.realpath(output_path)
    if _already_exported(target, output_path, tape_row, branch_rows):
        return result
    parent = os.path.dirname(target)
    if not os.path.isdir(parent):
        raise FileNotFoundError(f"output directory for {output_path!r} does not exist")

    with tempfile.TemporaryDirectory(dir=parent, prefix=".bundle-") as staging:
        staged = os.path.join(staging, "bundle.db")
        bundle = TapeStore(staged)
        try:
            bundle.install_raw_tape_row(tape_row)
            for row in branch_rows:
                bundle.install_raw_branch_row(row)
        finally:
            bundle.close()  # checkpoints the WAL: the file is now complete
        if os.path.exists(target):
            shutil.copymode(target, staged)  # prompts may be private
        if not _already_exported(target, output_path, tape_row, branch_rows):
            os.replace(staged, target)
    return result


def _already_exported(
    target: str,
    output_path: str,
    tape_row: tuple[str, str, bytes, str],
    branch_rows: list[_BranchRow],
) -> bool:
    """``False`` if ``target`` is free to write, ``True`` if it already holds
    exactly this bundle; otherwise raise :class:`TapeConflictError`."""
    try:
        info = os.stat(target)
    except FileNotFoundError:
        info = None
    if info is None or stat.S_ISREG(info.st_mode):
        # SQLite would replay a leftover sidecar into whatever sits beside it.
        for suffix in ("-wal", "-journal"):
            sidecar = target + suffix
            if os.path.exists(sidecar) and os.path.getsize(sidecar):
                raise TapeConflictError(
                    f"refusing to export to {output_path}: {sidecar} is not empty "
                    "(the database is in use or was not closed cleanly)"
                )
        if info is None or info.st_size == 0:
            return False
        if _holds_exactly(target, tape_row, branch_rows):
            return True
    raise TapeConflictError(
        f"refusing to overwrite {output_path}: it exists and is not this bundle; "
        "choose another path or remove it"
    )


def _holds_exactly(
    path: str, tape_row: tuple[str, str, bytes, str], branch_rows: list[_BranchRow]
) -> bool:
    """Whether the database at ``path`` holds these rows and nothing else.
    Plain ``sqlite3``, not ``TapeStore``, which would migrate the user's file.
    """
    con = sqlite3.connect(path)
    try:
        tables = {
            row[0]
            for row in con.execute(
                "SELECT name FROM sqlite_master WHERE type='table' "
                "AND substr(name, 1, 7) != 'sqlite_'"
            )
        }
        if not {"tapes", "branches"} <= tables:
            return False
        for table in tables - {"tapes", "branches"}:
            quoted = table.replace('"', '""')
            if con.execute(f'SELECT 1 FROM "{quoted}" LIMIT 1').fetchone():
                return False
        tapes = con.execute("SELECT run_id, agent_name, tape_bytes, created_at FROM tapes")
        branches = con.execute(f"SELECT {_BRANCH_COLUMNS} FROM branches ORDER BY branch_id")
        return tapes.fetchall() == [tape_row] and branches.fetchall() == sorted(
            branch_rows, key=lambda row: row[0]
        )
    except sqlite3.Error:
        return False
    finally:
        con.close()


def import_bundle(target: TapeStore, bundle_path: str) -> BundleImportResult:
    """Import every run + its direct branches from the bundle ``store.db`` at
    ``bundle_path`` into ``target``, through :meth:`TapeStore.save_tape` /
    :meth:`TapeStore.save_branch` — never a raw ``INSERT`` — so a genuine
    content collision on an existing ``run_id``/``branch_id`` raises
    :class:`~tracefork.store.TapeConflictError` instead of silently
    overwriting; reusing the same ids with byte-identical content is an
    idempotent no-op (see module docstring).

    The whole bundle is read first, so a branch whose cited parent tape has
    drifted raises :class:`~tracefork.store.ForkPointDriftError` before
    anything is written to ``target``.
    """
    bundle = TapeStore(bundle_path)
    try:
        runs = [
            (
                run,
                bundle.load_tape(run["run_id"]),
                [bundle.load_branch(b["branch_id"]) for b in bundle.list_branches(run["run_id"])],
            )
            for run in bundle.list_runs()
        ]
    finally:
        bundle.close()

    result = BundleImportResult()
    for run, tape, branches in runs:
        target.save_tape(tape, run_id=run["run_id"], created_at=run["created_at"])
        result.run_ids.append(run["run_id"])
        for branch in branches:
            result.branch_ids.append(target.save_branch(**branch))
    return result
