"""Experimental, opt-in, fail-open recording for agents running in production.

``docs/production-sdk-contract.md`` is the contract. In short: the host's calls go
through its own transport and only keep references to the bytes; a spool thread
redacts them and writes them to a local directory (``CheckpointWriter``, then one
``<run_id>.run`` file); an export thread hands those files to an ``Exporter``. No
failure here reaches the host, and every loss is counted. ``Recorder`` is not used
and is unchanged.
"""

from __future__ import annotations

import atexit
import contextlib
import copy
import hashlib
import itertools
import json
import logging
import os
import re
import secrets
import sqlite3
import threading
import time
import weakref
from collections import deque
from collections.abc import AsyncIterator, Iterator, Sequence
from dataclasses import dataclass, replace
from functools import partial
from importlib import metadata
from pathlib import Path
from typing import Any, Protocol

import httpx2
from httpx2 import _decoders

from .boundary_guard import warm_anthropic_async_client_platform
from .checkpoint import CheckpointWriter, recover_checkpoint
from .nondet import RecordingNondet
from .redact import REDACTED, Redactor, safe_defaults, stored_response, stored_url
from .tape import Tape, sha256_hex

try:
    import fcntl
except ImportError:  # Windows: no lock, so no takeover of a dead process's files.
    fcntl = None  # type: ignore[assignment]

__all__ = [
    "DirectoryExporter",
    "ExportItem",
    "Exporter",
    "ProductionRun",
    "ProductionSDK",
    "replay_capability",
]

_LOG = logging.getLogger("tracefork.production")
_LOSS_KEY = "replay_loss"
# Without it, an older httpx2 inflates a whole chunk in one step, however large.
_BOUNDED_DECODERS = hasattr(_decoders, "MAX_DECODE_CHUNK_SIZE")
_COUNTERS = (
    "runs_sampled",
    "runs_unsampled",
    "runs_refused",
    "runs_closed",
    "runs_dropped",
    "runs_exported",
    "runs_recovered",
    "exchanges_spooled",
    "exchanges_dropped",
    "setup_errors",
    "capture_errors",
    "decode_errors",
    "redact_errors",
    "spool_errors",
    "spool_full",
    "export_errors",
    "takeover_errors",
    "quarantined",
    "internal_errors",
)


@dataclass(frozen=True)
class ExportItem:
    """One finished run. ``blob`` is a ``Tape.to_bytes()`` envelope, ``sha256`` its hash."""

    run_id: str
    sha256: str
    manifest: dict[str, Any]
    blob: bytes


class Exporter(Protocol):
    def export(self, batch: Sequence[ExportItem]) -> None:
        """Returning acknowledges the whole batch; raising retries it. Must be
        idempotent and must set its own I/O timeouts."""


def replay_capability(tape: Tape) -> dict[str, Any]:
    """``lost`` with its reasons, or ``unverified``: only ``ReplayVerifier`` proves it."""
    reasons = {r for r in tape.provenance.get(_LOSS_KEY, "").split(",") if r}
    if tape.content_redacted:
        reasons.add("content_redacted")
    return {"bit_exact": "lost" if reasons else "unverified", "reasons": sorted(reasons)}


class _TooBig(ValueError):
    pass


def _decoded(status: int, headers: httpx2.Headers, chunks: list[bytes], cap: int) -> bytes:
    """What the host's client would read, decoded a bounded step at a time.
    Stacked codings are refused: an inner layer that ends early keeps all later
    input in memory without any output to count."""
    codings = [c.strip().lower() for c in headers.get("content-encoding", "").split(",")]
    codings = [c for c in codings if c not in ("", "identity")]
    if len(codings) > 1 or (codings and not _BOUNDED_DECODERS):
        raise _TooBig
    parts: list[bytes] = []
    size = 0
    for part in httpx2.Response(status, headers=headers, content=iter(chunks)).iter_bytes():
        size += len(part)
        if size > cap:
            raise _TooBig
        parts.append(part)
    return b"".join(parts)


def _write_atomic(path: Path, data: bytes) -> None:
    tmp = path.with_name(f".{path.name}.{secrets.token_hex(4)}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _run_file(tape: Tape, run_id: str, status: str) -> bytes:
    """One JSON manifest line, then the tape."""
    blob = tape.to_bytes()
    rate = tape.provenance.get("sample_rate")
    manifest = {
        "run_id": run_id,
        "agent_name": tape.agent_name,
        "sha256": sha256_hex(blob),
        "tape_digest": tape.digest(),
        "exchanges": len(tape.exchanges),
        "draws": len(tape.draws),
        "status": status,
        "replay": replay_capability(tape),
        "sample_rate": None if rate is None else float(rate),
        "tracefork_version": tape.provenance.get("tracefork_version", ""),
    }
    return json.dumps(manifest).encode() + b"\n" + blob


def _read_run(path: Path) -> ExportItem:
    head, blob = path.read_bytes().split(b"\n", 1)
    manifest = json.loads(head)
    run_id, digest = manifest["run_id"], manifest["sha256"]
    if not re.fullmatch("[0-9a-f]{32}", run_id) or sha256_hex(blob) != digest:
        raise ValueError("corrupt run file")
    return ExportItem(run_id, digest, manifest, blob)


class DirectoryExporter:
    """``blobs/<sha256>.tape`` and ``runs/<run_id>.json``: a redelivery changes nothing."""

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self.path = Path(path)

    def export(self, batch: Sequence[ExportItem]) -> None:
        blobs, runs = self.path / "blobs", self.path / "runs"
        blobs.mkdir(parents=True, exist_ok=True)
        runs.mkdir(parents=True, exist_ok=True)
        for item in batch:
            _write_atomic(blobs / f"{item.sha256}.tape", item.blob)
            record = json.dumps(item.manifest, indent=1, sort_keys=True).encode()
            _write_atomic(runs / f"{item.run_id}.json", record)


@dataclass(frozen=True)
class _Unexported:
    """A run file waiting for the exporter; `seq` is its place in the queue."""

    size: int
    seq: int
    failed: int = 0
    due: float = 0.0


class _Discard(list[tuple[str, str]]):
    def append(self, item: tuple[str, str]) -> None:
        pass


class _Capture:
    """References to one exchange's bytes, taken on the host's thread."""

    def __init__(self, run: ProductionRun, request: httpx2.Request) -> None:
        self.run, self.request, self.arrival = run, request, next(run._arrivals)
        self.status, self.headers, self.content_type = 0, httpx2.Headers(), ""
        self.chunks: list[bytes] = []
        self.size = 0

    def add(self, chunk: bytes) -> None:
        self.size += len(chunk)
        if self.size > self.run._sdk._max_exchange_bytes:
            self.chunks.clear()  # over the cap: stop holding it; `_submit` drops it
        else:
            self.chunks.append(bytes(chunk))


class _TeeStream(httpx2.SyncByteStream):
    def __init__(self, inner: Any, capture: _Capture) -> None:
        self._inner, self._capture = inner, capture

    def __iter__(self) -> Iterator[bytes]:
        complete = False
        try:
            for chunk in self._inner:
                self._capture.add(chunk)
                yield chunk
            complete = True
        finally:
            self._capture.run._sdk._submit(self._capture, complete)

    def close(self) -> None:
        self._capture.run._sdk._submit(self._capture, False)
        self._inner.close()


class _AsyncTeeStream(httpx2.AsyncByteStream):
    def __init__(self, inner: Any, capture: _Capture) -> None:
        self._inner, self._capture = inner, capture

    async def __aiter__(self) -> AsyncIterator[bytes]:
        complete = False
        try:
            async for chunk in self._inner:
                self._capture.add(chunk)
                yield chunk
            complete = True
        finally:
            self._capture.run._sdk._submit(self._capture, complete)

    async def aclose(self) -> None:
        self._capture.run._sdk._submit(self._capture, False)
        await self._inner.aclose()


class _Tee(httpx2.BaseTransport):
    """The host's own transport, watched. ``close`` is a no-op: the pool is the host's."""

    def __init__(self, inner: Any, run: ProductionRun) -> None:
        self._inner, self._run = inner, run

    def handle_request(self, request: httpx2.Request) -> httpx2.Response:
        sdk = self._run._sdk
        capture = sdk._begin(self._run, request)
        try:
            response: httpx2.Response = self._inner.handle_request(request)
        except BaseException:
            sdk._transport_failed(capture)
            raise
        if capture is not None:
            sdk._watch(capture, response, _TeeStream)
        return response


class _AsyncTee(httpx2.AsyncBaseTransport):
    def __init__(self, inner: Any, run: ProductionRun) -> None:
        self._inner, self._run = inner, run

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        sdk = self._run._sdk
        capture = sdk._begin(self._run, request)
        try:
            response: httpx2.Response = await self._inner.handle_async_request(request)
        except BaseException:
            sdk._transport_failed(capture)
            raise
        if capture is not None:
            sdk._watch(capture, response, _AsyncTeeStream)
        return response


def _wrap_client(client: Any, run: ProductionRun) -> Any:
    """A copy of `client` whose transports are watched; the original is untouched."""
    http = copy.copy(client._client)
    is_async = isinstance(http, httpx2.AsyncClient)
    if not is_async and not isinstance(http, httpx2.Client):
        raise TypeError("unsupported http client")
    tee: Any = _AsyncTee if is_async else _Tee
    http._transport = tee(http._transport, run)
    http._mounts = {k: None if t is None else tee(t, run) for k, t in http._mounts.items()}
    wrapped = client.copy(http_client=http)
    if is_async:
        warm_anthropic_async_client_platform(wrapped)
    return wrapped


class ProductionRun:
    """One agent run: ``with sdk.run(client) as run: agent(run.client)``. Entry and
    exit never block, so a plain ``with`` serves async code too."""

    def __init__(self, sdk: ProductionSDK, client: Any, agent_name: str, key: str | None) -> None:
        self._sdk, self._client, self._agent_name, self._key = sdk, client, agent_name, key
        self.client = client
        self.run_id = secrets.token_hex(16)
        self.recording = False
        self._nondet: RecordingNondet | None = None
        self._tape = Tape()
        self._arrivals = itertools.count()
        self._open: set[_Capture] = set()
        self._losses: set[str] = set()
        self._writer: CheckpointWriter | None = None
        self._writer_failed = self._closed = False
        self._host_stopped = self._spool_stopped = False
        self._generation = self._spooled = 0

    @property
    def nondet(self) -> RecordingNondet:
        """Draws are logged only on a recorded run."""
        if self._nondet is None:
            self._nondet = RecordingNondet()
            self._nondet.draws = _Discard()
        return self._nondet

    def __enter__(self) -> ProductionRun:
        self._sdk._start(self)
        return self

    def __exit__(self, exc_type: type[BaseException] | None, *exc: object) -> None:
        self._sdk._finish(self, "ok" if exc_type is None else "error")


class ProductionSDK:
    def __init__(
        self,
        spool_dir: str | os.PathLike[str],
        exporter: Exporter,
        *,
        sample_rate: float = 1.0,
        redactor: Redactor | None = None,
        max_queue_items: int = 1000,
        max_queue_bytes: int = 64 * 1024 * 1024,
        max_exchange_bytes: int = 8 * 1024 * 1024,
        max_spool_bytes: int = 256 * 1024 * 1024,
        batch_size: int = 20,
        retry_base_s: float = 0.5,
        retry_max_s: float = 30.0,
    ) -> None:
        caps = (max_queue_items, max_queue_bytes, max_exchange_bytes, max_spool_bytes, batch_size)
        if not 0.0 <= sample_rate <= 1.0:
            raise ValueError("sample_rate must be between 0 and 1")
        if min(caps) < 1 or not 0 < retry_base_s <= retry_max_s:
            raise ValueError("caps and batch_size must be positive, and 0 < retry_base_s <= max")
        self._root = Path(os.path.abspath(spool_dir))
        self._exporter = exporter
        self._rate = float(sample_rate)
        self._redactor = safe_defaults() if redactor is None else redactor
        self._matcher = self._redactor.matcher()
        self._max_items, self._max_queue_bytes = max_queue_items, max_queue_bytes
        self._max_exchange_bytes, self._max_spool_bytes = max_exchange_bytes, max_spool_bytes
        self._batch_size, self._retry_base, self._retry_max = batch_size, retry_base_s, retry_max_s
        self._generation = 0
        self._reset()
        _LIVE.add(self)

    def _reset(self) -> None:
        """All per-process state."""
        self._cond = threading.Condition()
        self._dir_lock = threading.Lock()
        self._queue: deque[tuple[ProductionRun, _Capture | str, int]] = deque()
        self._queued = self._done = 0  # items ever queued, and ever processed
        self._pending: dict[Path, _Unexported] = {}
        self._stats = dict.fromkeys(_COUNTERS, 0)
        self._logged: set[str] = set()
        self._queue_bytes = self._spool_size = self._kick = 0
        self._threads: dict[str, threading.Thread] = {}
        self._closed = self._stop = self._recovered = self._cleanup = False
        self._dir: Path | None = None
        self._lock_fd: int | None = None

    def _reset_in_child(self) -> None:
        if self._lock_fd is not None:
            os.close(self._lock_fd)  # never unlock: the parent shares the lock
        closed = self._closed
        self._reset()
        self._closed = closed
        self._generation += 1

    # ── public ──────────────────────────────────────────────────────────────

    def run(
        self, client: Any, *, agent_name: str = "", run_key: str | None = None
    ) -> ProductionRun:
        return ProductionRun(self, client, agent_name, run_key)

    def sampled(self, run_key: str) -> bool:
        """The same key gets the same answer in every process."""
        head = hashlib.sha256(run_key.encode("utf-8", "surrogatepass")).digest()[:8]
        return int.from_bytes(head, "big") < self._rate * 2.0**64

    def stats(self) -> dict[str, int]:
        with self._cond:
            return self._stats | {
                "queue_items": len(self._queue),
                "queue_bytes": self._queue_bytes,
                "spool_files": len(self._pending),
                "spool_bytes": self._spool_size,
            }

    def flush(self, timeout: float = 5.0) -> bool:
        """Wait until what had finished at this call is exported; ``False`` at the
        deadline. Later runs are not waited for."""
        with self._cond:
            return self._wait(self._queued, timeout)

    def shutdown(self, timeout: float = 5.0) -> bool:
        """Refuse new runs, then export what finishes by the deadline. All disk
        work stays on the background threads, so a hung disk cannot hold the caller."""
        # Not `time.monotonic`: a `BoundaryGuard` replaces it process-wide.
        deadline = time.perf_counter() + max(0.0, timeout)
        with self._cond:
            self._closed = True
            drained = self._wait(None, timeout)
            self._stop, self._cleanup = True, drained
            self._cond.notify_all()
            exporter = self._threads.get("export")
        if exporter is not None:  # it removes the drained directory
            exporter.join(max(0.0, deadline - time.perf_counter()))
        return drained

    def _wait(self, upto: int | None, timeout: float) -> bool:
        """With the condition held: wait for the first `upto` queued items (``None``:
        all of them) to be exported, retrying failures at once."""
        self._kick += 1
        for path, item in self._pending.items():
            self._pending[path] = replace(item, due=0.0)
        self._cond.notify_all()
        return self._cond.wait_for(partial(self._drained, upto), max(0.0, timeout))

    def _drained(self, upto: int | None) -> bool:
        if "export" not in self._threads:
            return True
        upto = self._queued if upto is None else upto
        return (
            self._recovered
            and self._done >= upto
            and all(item.seq > upto for item in self._pending.values())
        )

    # ── host thread ─────────────────────────────────────────────────────────

    def _fail(self, counter: str, error: BaseException | None = None) -> None:
        with self._cond:
            self._stats[counter] += 1
            first = counter not in self._logged
            self._logged.add(counter)
        if first:
            kind = type(error).__name__ if error is not None else "limit"
            with contextlib.suppress(Exception):  # a host's log filter may raise
                _LOG.warning(
                    "tracefork.production: %s (%s); further ones only count", counter, kind
                )

    def _count(self, counter: str) -> None:
        with self._cond:
            self._stats[counter] += 1

    def _start(self, run: ProductionRun) -> None:
        try:
            if not self.sampled(run.run_id if run._key is None else run._key):
                self._count("runs_unsampled")
                return
            with self._cond:
                full = len(self._queue) >= self._max_items
                if self._closed or full or self._queue_bytes >= self._max_queue_bytes:
                    self._stats["runs_closed" if self._closed else "runs_refused"] += 1
                    return
            run._generation = self._generation
            run._tape = Tape(agent_name=str(run._agent_name))
            nondet = RecordingNondet(redact_fn=partial(self._redact_draw, run))
            client = _wrap_client(run._client, run)
            self._start_threads()
            run.client, run._nondet, run.recording = client, nondet, True
            self._count("runs_sampled")
        except Exception as e:
            self._fail("setup_errors", e)

    def _start_threads(self) -> None:
        with self._cond:
            for name, target in (("spool", self._spool_loop), ("export", self._export_loop)):
                if name not in self._threads:  # only one that never started
                    thread = threading.Thread(
                        target=target, name=f"tracefork-production-{name}", daemon=True
                    )
                    thread.start()
                    self._threads[name] = thread

    def _redact_draw(self, run: ProductionRun, data: bytes) -> bytes:
        """Runs inside the host's `get_env`/`read_file`, so it must not raise."""
        try:
            out = self._redactor.apply_request(data)
        except Exception as e:
            run._losses.add("redactor_failed")
            self._fail("redact_errors", e)
            return REDACTED
        if out != data:
            run._losses.add("draw_redacted")
        return out

    def _begin(self, run: ProductionRun, request: httpx2.Request) -> _Capture | None:
        try:
            if run._closed or run._generation != self._generation:
                return None
            if run._host_stopped:
                self._count("exchanges_dropped")
                return None
            capture = _Capture(run, request)
            with self._cond:
                run._open.add(capture)
            return capture
        except Exception as e:
            self._fail("capture_errors", e)
            run._losses.add("exchanges_dropped")
            return None

    def _transport_failed(self, capture: _Capture | None) -> None:
        if capture is not None:
            capture.run._losses.add("transport_error")
            with self._cond:
                capture.run._open.discard(capture)

    def _watch(self, capture: _Capture, response: httpx2.Response, stream: Any) -> None:
        try:
            capture.status = response.status_code
            capture.headers = httpx2.Headers(response.headers.raw)
            capture.content_type = response.headers.get("content-type", "application/json")
            try:
                body = response.content
            except httpx2.ResponseNotRead:
                response.stream = stream(response.stream, capture)
                return
            capture.headers = httpx2.Headers()  # already read, so already decoded
            capture.add(body)
            self._submit(capture, True)
        except Exception as e:
            self._fail("capture_errors", e)
            self._drop(capture.run)

    def _append(self, run: ProductionRun, work: _Capture | str, size: int) -> None:
        with self._cond:
            self._queue.append((run, work, size))
            self._queue_bytes += size
            self._queued += 1
            self._cond.notify_all()

    def _drop(self, run: ProductionRun) -> None:
        """The first drop ends a run's capture, so its tape stays an honest prefix."""
        run._host_stopped = True
        run._losses.add("exchanges_dropped")
        self._fail("exchanges_dropped")

    def _submit(self, capture: _Capture, complete: bool) -> None:
        run = capture.run
        try:
            with self._cond:
                if capture not in run._open:  # already submitted
                    return
                if run._closed or run._generation != self._generation:
                    return
                run._open.discard(capture)
                if not capture.status:  # the run ended before the response arrived
                    run._losses.add("exchanges_dropped")
                    self._stats["exchanges_dropped"] += 1
                    return
                if run._host_stopped:
                    self._stats["exchanges_dropped"] += 1
                    return
                size = len(capture.request.content) + capture.size
                if not (
                    self._stop
                    or size > self._max_exchange_bytes
                    or len(self._queue) >= self._max_items
                    or self._queue_bytes + size > self._max_queue_bytes
                ):
                    if not complete:
                        run._losses.add("partial_response")
                    self._append(run, capture, size)
                    return
            self._drop(run)
        except Exception as e:
            self._fail("capture_errors", e)
            self._drop(run)

    def _finish(self, run: ProductionRun, status: str) -> None:
        try:
            if not run.recording or run._closed or run._generation != self._generation:
                return
            with self._cond:  # reentrant, so nothing slips in behind the exit record
                for capture in list(run._open):
                    self._submit(capture, False)
                run._closed = True
                if self._stop:
                    self._stats["runs_dropped"] += 1
                    return
                self._append(run, status, 0)  # exit records bypass the caps
        except Exception as e:
            self._fail("capture_errors", e)

    # ── spool thread ────────────────────────────────────────────────────────

    def _spool_loop(self) -> None:
        while True:
            with self._cond:
                self._cond.wait_for(lambda: self._queue or self._stop)
                if not self._queue:
                    return
                run, work, size = self._queue.popleft()
            try:
                if isinstance(work, str):
                    self._spool_exit(run, work)
                else:
                    self._spool_exchange(run, work)
            except BaseException as e:  # the thread must survive anything
                self._fail("internal_errors", e)
            with self._cond:
                self._queue_bytes -= size
                self._done += 1
                self._cond.notify_all()

    def _mark(self, run: ProductionRun) -> None:
        tape = run._tape
        if run._losses:
            tape.provenance[_LOSS_KEY] = ",".join(sorted(run._losses.copy()))
        tape.provenance |= {
            "matcher_name": self._matcher.name,
            "nondet_mode": "explicit",  # no SDK-id marker: replay leaves uuid4 real
            "sample_rate": str(self._rate),
            "tracefork_version": _VERSION,
        }

    def _checkpoint(self, run: ProductionRun, exchange: tuple[bytes, bytes] | None) -> None:
        """Commit `exchange`, or only the tape's markers, to the run's checkpoint."""
        self._mark(run)
        if run._writer_failed or (exchange is None and run._writer is None):
            return
        try:
            if run._writer is None:
                run._writer = CheckpointWriter(
                    str(self._own_dir() / f"{run.run_id}.ckpt"),
                    agent_name=run._tape.agent_name,
                    content_redacted=run._tape.content_redacted,
                )
            run._writer.mark_tape(run._tape)
            if exchange is not None:
                run._writer.append_exchange(*exchange)
        except Exception as e:
            run._writer_failed = True  # a later append would leave a gap in the prefix
            self._fail("spool_errors", e)

    def _stop_spooling(
        self, run: ProductionRun, counter: str | None, error: Exception | None = None
    ) -> None:
        run._spool_stopped = True
        run._losses.add("exchanges_dropped")
        if counter is None:
            self._fail("exchanges_dropped")
        else:
            self._fail(counter, error)
            self._count("exchanges_dropped")
        self._checkpoint(run, None)

    def _spool_exchange(self, run: ProductionRun, capture: _Capture) -> None:
        if run._spool_stopped:
            self._count("exchanges_dropped")
            return
        request, tape = capture.request, run._tape
        try:
            cap = self._max_exchange_bytes
            body = _decoded(capture.status, capture.headers, capture.chunks, cap)
        except _TooBig:
            self._stop_spooling(run, None)
            return
        except Exception as e:
            self._stop_spooling(run, "decode_errors", e)
            return
        try:  # redaction happens here, before the first disk write
            resp = stored_response(
                tape, body, self._matcher, self._redactor, content_type=capture.content_type
            )
            req = self._matcher.stored_request(request)
            url = stored_url(str(request.url), self._matcher, self._redactor)
        except Exception as e:
            run._losses.add("redactor_failed")
            self._stop_spooling(run, "redact_errors", e)
            return
        size = len(req) + len(resp)
        with self._cond:
            full = self._spool_size + size > self._max_spool_bytes
            self._spool_size += 0 if full else size
        if full:
            self._stop_spooling(run, "spool_full")
            return
        run._spooled += size
        if resp != body:
            run._losses.add("response_redacted")
        if request.headers.get("x-stainless-retry-count", "0") != "0":
            run._losses.add("sdk_retry")  # replay runs with max_retries=0
        tape.append_exchange(
            req,
            resp,
            request_url=url,
            request_method=request.method,
            response_status=capture.status,
            response_content_type=capture.content_type,
            arrival=capture.arrival,
        )
        self._count("exchanges_spooled")
        self._checkpoint(run, (req, resp))

    def _spool_exit(self, run: ProductionRun, status: str) -> None:
        written = False
        try:
            run._tape.draws = list(run.nondet.draws)
            self._mark(run)
            data = _run_file(run._tape, run.run_id, status)
            with self._cond:
                full = self._spool_size - run._spooled + len(data) > self._max_spool_bytes
            if full:
                self._fail("spool_full")
                self._count("runs_dropped")
            else:
                self._add_run(f"{run.run_id}.run", data, self._done + 1)
            written = True
        except Exception as e:
            self._fail("spool_errors", e)
            self._count("runs_dropped")
        if run._writer is not None:
            if not written:
                return  # it stays on disk, and counted, for a later process to recover
            _remove_checkpoint(Path(run._writer.path))
        with self._cond:
            self._spool_size -= run._spooled

    def _own_dir(self) -> Path:
        """This process's directory. The lock is held before the directory exists,
        so another process cannot take it over half made."""
        with self._dir_lock:
            if self._dir is not None:
                return self._dir
            self._root.mkdir(mode=0o700, parents=True, exist_ok=True)
            directory = self._root / secrets.token_hex(8)
            lock = directory.with_suffix(".lock")
            while True:
                fd = os.open(lock, os.O_RDWR | os.O_CREAT, 0o600)
                try:
                    if fcntl is None:
                        break
                    fcntl.flock(fd, fcntl.LOCK_EX)
                    if os.fstat(fd).st_ino == os.stat(lock).st_ino:
                        break
                except FileNotFoundError:
                    pass
                except BaseException:
                    os.close(fd)
                    raise
                os.close(fd)
            directory.mkdir(mode=0o700)
            self._dir, self._lock_fd = directory, fd
            return directory

    def _add_run(self, name: str, data: bytes, seq: int = 0) -> None:
        path = self._own_dir() / name
        _write_atomic(path, data)
        self._enqueue_file(path, len(data), seq)

    def _enqueue_file(self, path: Path, size: int, seq: int = 0) -> None:
        with self._cond:
            self._pending[path] = _Unexported(size, seq)
            self._spool_size += size
            self._cond.notify_all()

    # ── export thread ───────────────────────────────────────────────────────

    def _take_over(self) -> None:
        """Adopt the files of processes that no longer hold their lock."""
        if fcntl is None or not self._root.is_dir():
            return
        for lock in sorted(self._root.glob("*.lock")):
            try:
                self._adopt(lock)
            except Exception as e:
                self._fail("takeover_errors", e)

    def _adopt(self, lock: Path) -> None:
        dead = lock.with_suffix("")
        if dead == self._dir:
            return
        fd = os.open(lock, os.O_RDWR)
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return  # its process is alive
            if os.fstat(fd).st_ino != os.stat(lock).st_ino:
                return
            if dead.is_dir():
                for checkpoint in dead.glob("*.ckpt"):
                    self._recover(checkpoint)
                for path in dead.glob("*.run"):
                    target = self._own_dir() / path.name
                    os.replace(path, target)
                    self._enqueue_file(target, target.stat().st_size)
                for path in dead.glob(".*.tmp"):
                    path.unlink()
                dead.rmdir()  # fails if something could not be moved, keeping it
            lock.unlink()
        finally:
            os.close(fd)

    def _recover(self, checkpoint: Path) -> None:
        if not checkpoint.with_suffix(".run").exists():
            try:
                tape, _ = recover_checkpoint(str(checkpoint))
            except sqlite3.OperationalError:
                raise  # disk full or locked: try again another time
            except (sqlite3.DatabaseError, ValueError):
                self._quarantine(checkpoint)
                return
            if tape.exchanges:
                reasons = {*tape.provenance.get(_LOSS_KEY, "").split(","), "not_finalized"}
                tape.provenance[_LOSS_KEY] = ",".join(sorted(reasons - {""}))
                self._add_run(f"{checkpoint.stem}.run", _run_file(tape, checkpoint.stem, "crashed"))
                self._count("runs_recovered")
        _remove_checkpoint(checkpoint)

    def _quarantine(self, path: Path) -> None:
        folder = self._root / "quarantine"
        folder.mkdir(mode=0o700, exist_ok=True)
        os.replace(path, folder / f"{path.parent.name}-{path.name}")
        _remove_checkpoint(path)  # any -wal/-shm left beside it
        self._fail("quarantined")

    def _export_loop(self) -> None:
        try:
            self._take_over()
        except BaseException as e:
            self._fail("takeover_errors", e)
        with self._cond:
            self._recovered = True
            self._cond.notify_all()
        streak, retried = 0, False
        while True:
            with self._cond:
                if self._stop:
                    break
                fresh = [p for p, item in self._pending.items() if not item.failed]
                due, retry = min(
                    ((i.due, p) for p, i in self._pending.items() if i.failed),
                    default=(float("inf"), None),
                )
                wait = due - time.perf_counter()
                if not fresh and wait > 0:
                    self._cond.wait(None if retry is None else wait)
                    continue
                # A due retry takes turns with fresh runs, and goes alone, so that
                # neither starves the other.
                retried = retry is not None and wait <= 0 and not (retried and fresh)
                paths = [retry] if retried and retry else fresh[: self._batch_size]
                kick = self._kick
            ok = False
            try:
                self._export(paths)
                ok = True
            except BaseException as e:
                self._fail("export_errors", e)
            with self._cond:
                if not ok:
                    for path in paths:
                        if item := self._pending.get(path):
                            # A flush that arrived during the attempt retries now.
                            woken = self._kick != kick
                            delay = 0.0 if woken else self._backoff(item.failed)
                            self._pending[path] = replace(
                                item, failed=item.failed + 1, due=time.perf_counter() + delay
                            )
                self._cond.notify_all()
                if ok:
                    streak = 0
                    continue
                self._cond.wait_for(partial(self._woken, kick), self._backoff(streak))
                streak += 1
        if self._cleanup:
            self._remove_own_dir()

    def _backoff(self, failures: int) -> float:
        return float(min(self._retry_max, self._retry_base * 2 ** min(failures, 30)))

    def _woken(self, kick: int) -> bool:
        """A `flush` or `shutdown` cut the backoff short."""
        return self._stop or self._kick != kick

    def _remove_own_dir(self) -> None:
        with self._dir_lock:
            if self._dir is None:
                return
            try:
                self._dir.rmdir()  # fails, and keeps the lock, if a run is still open
                self._dir.with_suffix(".lock").unlink()
                if self._lock_fd is not None:
                    os.close(self._lock_fd)
                self._dir = self._lock_fd = None
            except OSError as e:
                self._fail("spool_errors", e)

    def _forget(self, path: Path) -> None:
        with self._cond:
            if item := self._pending.pop(path, None):
                self._spool_size -= item.size

    def _export(self, paths: list[Path]) -> None:
        batch: dict[Path, ExportItem] = {}
        for path in paths:
            try:
                batch[path] = _read_run(path)
            except FileNotFoundError:
                self._forget(path)
            except (ValueError, KeyError, TypeError):
                self._quarantine(path)
                self._forget(path)
        if not batch:
            return
        self._exporter.export(list(batch.values()))
        with self._cond:
            self._stats["runs_exported"] += len(batch)
        for path in batch:
            path.unlink(missing_ok=True)
            self._forget(path)


def _remove_checkpoint(path: Path) -> None:
    for suffix in ("", "-wal", "-shm"):
        Path(f"{path}{suffix}").unlink(missing_ok=True)


def _version() -> str:
    try:
        return metadata.version("tracefork")
    except metadata.PackageNotFoundError:
        return ""


_VERSION = _version()
_LIVE: weakref.WeakSet[ProductionSDK] = weakref.WeakSet()


def _shutdown_all() -> None:
    for sdk in list(_LIVE):
        if not sdk._stop:
            sdk.shutdown(timeout=2.0)


def _reset_all_in_child() -> None:
    for sdk in list(_LIVE):
        sdk._reset_in_child()


atexit.register(_shutdown_all)
if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_all_in_child)
