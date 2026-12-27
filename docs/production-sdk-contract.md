# Production SDK contract (experimental)

`tracefork.production` is an opt-in recorder for agents that serve real traffic. It is a
prototype: its names, spool layout and behaviour may change in any release (see
[`stability.md`](stability.md)). There is no hosted backend. It writes to a local spool and
hands finished runs to an `Exporter` you supply; `DirectoryExporter` is the only one shipped.
How runs would be uploaded and stored is a separate question that this page does not answer.

```python
from tracefork.production import DirectoryExporter, ProductionSDK

sdk = ProductionSDK(spool_dir, DirectoryExporter(out_dir), sample_rate=0.1)

with sdk.run(client, agent_name="support", run_key=trace_id) as run:  # sync or async client
    agent(run.client)  # run.nondet is optional

sdk.flush(timeout=5.0)     # -> bool: what had finished at the call is exported
sdk.shutdown(timeout=5.0)  # -> bool: refuse new runs, export, remove the drained directory
sdk.stats()
```

Options: `redactor` (`None` means `safe_defaults()`, `Redactor()` means none),
`max_queue_items` (1000), `max_queue_bytes` (64 MiB), `max_exchange_bytes` (8 MiB),
`max_spool_bytes` (256 MiB), `batch_size` (20), `retry_base_s` (0.5), `retry_max_s` (30).
Invalid values raise `ValueError` at construction. Everything after that fails open.

## Guarantees

Tests are in [`tests/test_production.py`](../tests/test_production.py).

| Guarantee | How | Test | Limit |
|---|---|---|---|
| The host gets the same results, errors, retries and streaming | The host's own transports (proxy mounts included) are wrapped on a copy of its client; chunks pass through as they arrive | `test_host_parity_sync`, `test_host_parity_async` | Anthropic SDK clients on `httpx2` |
| A tracefork failure does not reach the host | Host-thread work is guarded; spool and export run on their own threads | `test_fail_open`, `test_a_logging_filter_that_raises_does_not_reach_the_host` | A custom redactor also runs inside `run.nondet.get_env`/`read_file` on the host thread: a slow one slows those calls |
| Failures are counted and visible | `stats()`, and one `tracefork.production` log warning per kind with the exception type only | `test_fail_open` | Counters are per process and in memory |
| A hung exporter does not block the host | It only blocks the export thread; the spool fills, then drops | `test_a_hung_exporter_never_blocks_the_host` | The exporter must set its own I/O timeouts |
| `flush` and `shutdown` return by their deadline | They wait on a condition and return `False`; neither touches the disk on the caller's thread | `test_a_hung_exporter_never_blocks_the_host`, `test_shutdown_keeps_its_deadline_when_the_spool_disk_hangs` | `atexit` calls `shutdown` with 2 s. A drained directory that cannot be removed in time may be left behind |
| `flush` does not wait for later runs | It waits for what had finished when it was called | `test_flush_waits_only_for_what_had_finished` | It also retries earlier failures at once |
| A small compressed response cannot expand without bound | The spool thread decodes it step by step and drops the exchange past `max_exchange_bytes`. Stacked encodings, and any compression under an `httpx2` whose decoders are not bounded, are dropped | `test_a_high_ratio_body_is_decoded_in_bounded_memory`, `test_stacked_encodings_are_dropped_before_any_decoding`, `test_an_undecodable_body_stays_capped` | The host's own decoding is the host's |
| Memory and disk are bounded | Queue, exchange and spool caps; a full queue refuses new runs | `test_caps_drop_count_and_mark_the_run`, `test_a_full_queue_refuses_new_runs`, `test_a_run_file_that_cannot_be_written_keeps_its_checkpoint_counted` | Draws are in no cap; the spool cap is per process, and adopted files can exceed it |
| A dropped exchange is never hidden | The first drop ends that run's capture, so the tape is a prefix marked `exchanges_dropped` | `test_the_first_drop_ends_capture_even_when_the_next_call_fits`, `test_an_exchange_still_in_flight_at_exit_is_dropped_not_invented` | A run larger than the spool cap is dropped whole |
| Batched export with retry and backoff; a bad item does not block others | Any failure pauses export, longer each time in a row. A failed item gets its own next-attempt time, then goes alone, taking turns with new runs | `test_batches_retry_and_a_poison_item_does_not_block`, `test_a_failed_run_is_retried_while_new_runs_keep_arriving`, `test_an_outage_is_not_hammered` | A poison item is retried forever and counts against the spool cap |
| Redelivery changes nothing | `ExportItem.sha256` is the hash of the tape envelope | `test_redelivery_is_idempotent` | Your exporter must be idempotent too |
| Sampling is decided first, and the same key always gets the same answer | SHA-256 of `run_key`; an unsampled run gets the host's own client, no thread, file or redaction | `test_sampling_is_first_stable_and_free_when_off` | Without `run_key` the key is a random run id |
| Redaction happens before the first disk write | The spool thread applies the redactor to request, response and URL; draws are redacted as they are taken | `test_a_secret_never_reaches_disk` | Only what the redactor finds (see the README's Redaction section). `agent_name` is stored as given |
| Bit-exactness is never claimed when lost | `replay_capability`, stored in the manifest | `test_an_unredacted_run_is_unverified_and_replays`, `test_lost_reasons` | See "What cannot be detected" |
| A killed process's spooled exchanges are exported | Per-process directory and `flock`; a later process takes over | `test_a_killed_process_is_recovered_and_a_live_one_is_left_alone` | See "Durability" |
| `os.fork` is safe | The child gets fresh queue, threads and directory | `test_fork_safety` | See "Processes" |
| Corrupt spool files do not stop export | Moved to `quarantine/` and counted | `test_corrupt_files_are_quarantined` | They are kept until you delete them |
| The host's client and globals are not touched | Nothing patches `uuid.uuid4`; the global `random` state is not used | `test_the_host_client_and_globals_are_untouched` | |

## Lifecycle

1. `run()` samples first. A run that is not sampled, is refused (queue full, SDK shut down) or
   fails to set up uses the host's client unchanged. `run.recording` says which happened.
2. On a recorded run the host thread keeps references to the bytes and appends to a queue.
3. The spool thread decodes, redacts and commits each exchange to a checkpoint
   (`checkpoint.py`'s `CheckpointWriter`).
4. At run exit it writes one `<run_id>.run` file and deletes the checkpoint. A call still
   waiting for its response at that point is not recorded.
5. The export thread sends `.run` files and deletes each only after the exporter returns.

Both threads are daemons and start with the first sampled run.

## Spool layout

```
spool/<token>.lock             held with flock by the owning process
spool/<token>/<run_id>.ckpt    an open run (SQLite, plus -wal/-shm)
spool/<token>/<run_id>.run     one JSON manifest line, then Tape.to_bytes()
spool/quarantine/              unreadable files
```

Each process directory is mode 0700. Use a local disk: `flock` is not reliable on network filesystems.

The manifest holds `run_id`, `agent_name`, `sha256`, `tape_digest`, `exchanges`, `draws`,
`status` (`ok`, `error`, `crashed`), `replay`, `sample_rate` and `tracefork_version`. It holds
no exception text and no `run_key`, which can both carry user data.

## Exporter rules

`export(batch)` receives `ExportItem(run_id, sha256, manifest, blob)`. Returning acknowledges
the whole batch; raising retries it. The same item can arrive more than once. Do not key on
`tape_digest`: it ignores response status, URLs and provenance.

`DirectoryExporter(path)` writes `blobs/<sha256>.tape` and `runs/<run_id>.json`. A blob is an
ordinary tape envelope that `Tape.from_bytes` reads.

## Replay capability

`replay_capability(tape)` returns `{"bit_exact": "lost" | "unverified", "reasons": [...]}`.
`unverified` means no known loss; only `ReplayVerifier` proves bit-exactness.

| Reason | Meaning |
|---|---|
| `content_redacted` | message content was redacted |
| `response_redacted` | the stored response differs from the one the agent read |
| `draw_redacted` | a `get_env`/`read_file` draw was redacted |
| `redactor_failed` | the redactor raised; what it was processing was not written |
| `partial_response` | a response was not read to the end |
| `exchanges_dropped` | a cap, a decode or redaction error, or an unfinished call |
| `transport_error` | a request failed without a response; replay cannot reproduce that |
| `sdk_retry` | the SDK retried; `ReplayVerifier` runs with `max_retries=0` |
| `not_finalized` | recovered after a crash: an exchange prefix with no draws |

To replay a tape, pass `ReplayVerifier` the same redactor's matcher
(`safe_defaults().matcher()` by default). An agent that reads `run.nondet` must take a
required `nondet` parameter to be replayed, since `uuid.uuid4` is left real.

### What cannot be detected

A tape can read `unverified` and still diverge if the agent called `uuid.uuid4`, a clock or
`random` directly, used threads or subprocesses, or had identical sync calls in flight at
once. Tool exchanges and concurrent-batch schedules are not captured.

## Durability

Exchanges still in the memory queue are lost if the process is killed. Exchanges already
spooled survive a process crash; they are not guaranteed to survive power loss (SQLite
`synchronous=NORMAL`, and `.run` files are not fsynced). Draws are written only at run exit.
A failed checkpoint write stops checkpointing for that run, which is then written only at
exit.

## Processes

- Each process owns one spool directory. Recovery of a dead process's directory happens when
  another process using the same `spool_dir` records its first sampled run.
- Recovery needs `fcntl`, so there is none on Windows.
- After `os.fork`, a run opened before the fork passes through in the child and records
  nothing there.
- A worker that leaves with `os._exit` (as `multiprocessing` fork workers do) skips `atexit`:
  call `flush()` first.
- Forking while the spool thread is inside SQLite can hang the child's spool thread; it does
  not hang the host's calls. Creating the SDK before forking is safe because threads start
  lazily. Python warns about `fork` in a process that has threads.

## Overhead

One run of `scripts/bench_production_overhead.py --seconds 40` on 2026-12-27: Apple M4 Max
(16 cores), macOS 27.2, Python 3.14.0, anthropic 2.25.0, httpx2 2.12.0, loopback server, 1040
calls per arm, 10 calls per run. This was a shared laptop with a load average near 60, so it
is not a benchmark claim and the p99 column in particular is noise.

| Arm | p50 ms | p99 ms | added p50 ms | CPU ms per call |
|---|---|---|---|---|
| raw client | 1.94 | 9.3 | 0 | 1.01 |
| `Recorder` with a checkpoint | 3.56 | 14.1 | +1.62 | 2.69 |
| production, not sampled | 1.62 | 7.8 | -0.32 (noise) | 0.97 |
| production, sampled | 2.31 | 17.5 | +0.37 | 2.79 |
| production, sampled, exporter sleeps 0.2 s | 2.29 | 11.6 | +0.35 | 2.79 |

Entering and leaving a sampled run took about 0.12 ms (p50). Spooling still costs CPU and
holds the GIL: about 1.8 ms more CPU per call than the raw client here, paid only by sampled
runs.

## Why `Recorder` is not in the call path

The wrapper reuses the parts `Recorder` is made of (`CheckpointWriter`, `RecordingNondet`,
the redaction capture helpers, `Tape`) but not `Recorder`/`AsyncRecorder` themselves, which
are built for a controlled recording session and are unchanged:

- they store only `content-type` among response headers, so the caller loses the request id and
  `retry-after`;
- they set `max_retries=0`;
- they read the whole response before returning it, so streams arrive at once;
- they replace the HTTP client, dropping its redirect and proxy settings;
- they patch `uuid.uuid4` process-wide for each recording;
- they write the checkpoint on the caller's thread, and raise on errors by design.

## Not provided

No hosted backend, no HTTP exporter, no CLI command, no automatic capture of `uuid4`, clocks
or `random`, no recovery without POSIX locks, and no TypeScript SDK.
