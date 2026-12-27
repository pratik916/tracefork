# Hosted data model

Status: design only (GitHub #59). No hosted code exists. Statements about today's behaviour name
the file they come from (`src/tracefork/` unless a longer path is given).

## Summary

The hosted service stores **the whole tape envelope** (`Tape.to_bytes()`, `tape.py`) as one
immutable object, addressed by the sha256 of its bytes, and never rewrites it. Postgres holds
identity, versions and retention state; a columnar store holds one derived row per exchange; OTLP
`gen_ai.*` spans feed analytics only and can never be replayed. Deduplication stops at the project
boundary. Tape decoding caps what one tape may decompress to; a service accepting customer uploads
needs a much lower cap than the default, and the other limits in section 11.

| Question | Decision |
|---|---|
| Unit of storage | Whole tape envelope, not spans, not per-blob objects |
| Identity | `envelope_sha256` (object address) and `tape_digest` (content identity) |
| Metadata | PostgreSQL, row-level security, every key starts `(tenant_id, project_id)` |
| Analytics | ClickHouse, one row per exchange, no content |
| Dedup scope | One project |
| Deletion | Mark and sweep; hosted deletion is real deletion |
| Retention | Tapes 30 days, metadata 395 days; failing and pinned tapes kept |
| Upload | Manifest plus raw envelopes to a staging area, one commit transaction |
| OTLP | Ingest for analytics only; never creates a tape |

## 1. Unit of storage: the whole tape

A flattened span is not enough. Replay (`replay.py`, `transport.py`) checks each request against
the recorded bytes and serves the recorded response with its recorded status, content type,
headers and completion order, and the agent reads back the recorded nondeterminism draws
(`nondet.py`). Fork (`fork.py`) replays that same prefix before it diverges. Spans carry none of
this reliably (section 11).

**Current format (v9, `tape.py`).** Magic, a uint16 version, a uint32 header length, a JSON
header (boundary, draws, hash pairs, request URLs, statuses and so on), then one
length-prefixed zstd frame per unique request or response. Each blob is compressed on its own.

**Per-blob objects are rejected.** Storing each sha256 blob as its own object was measured with
[`scripts/measure_tape_dedup.py`](../scripts/measure_tape_dedup.py):

| Corpus | Tapes | Raw bytes | (a) envelopes | (b) unique blobs | (c) one stream | b/a | c/a |
|---|---|---|---|---|---|---|---|
| committed replay fixtures | 2 | 1170 | 2670 | 899 | 536 | 0.337 | 0.201 |
| competing-fault fixture | 1 | 4308 | 3806 | 1250 | 341 | 0.328 | 0.090 |
| generated, 5 turns, shared system prompt | 10 | 1084268 | 570945 | 549225 | 142474 | 0.962 | 0.250 |
| generated, 20 turns, shared system prompt | 10 | 10249106 | 4555335 | 4478715 | 398476 | 0.983 | 0.087 |
| generated, 50 turns, shared system prompt | 10 | 55226597 | 22409914 | 22223494 | 934896 | 0.992 | 0.042 |
| identical 20-turn rerun | 10 | 10220290 | 3979110 | 390249 | 365900 | 0.098 | 0.092 |

- On multi-turn runs, per-blob dedup saves under 4% against whole envelopes. Every request
  resends the whole history, so each request blob is unique but almost entirely repeated text,
  which exact hashing cannot see. It would also cost many more PUTs and need garbage collection
  across objects.
- The real saving is compression across blobs (column c). That is a future envelope version
  (one zstd stream per tape), listed as follow-up work and not a hosted feature.
- The identical-rerun row overstates per-blob dedup: those ten envelopes are byte-identical, so
  addressing whole envelopes by hash already stores one of them. Column (a) counts all ten.
- The fixture rows are about 1-4 kB of raw bytes, so their ratios mostly measure the JSON header.
- Columns (b) and (c) leave out any header or manifest, which flatters both.
- The generated text is seeded random words, not real traffic.

## 2. Two hashes, and what each proves

`Tape.digest()` (`tape.py`) is a chain over draws, `exchanges` and `tool_exchanges` **only**. It
does not cover status, content type, response headers, request URL or method, arrival order,
`async_batches`, provenance, boundary, `agent_name` or `content_redacted`.

The consequence today: two tapes that differ only in status (200 or 429) and URL have equal
digests and different envelopes. `TapeStore.save_tape` (`store.py`) compares digests, so saving
the second under the same `run_id` keeps the first and only warns (`TapeMetadataWarning`, naming
the fields that were not written); `save_branch` applies the same rule. **Hosted answers 409
instead** (section 10).

The per-blob sha256 check (`_checked_blob`, `tape.py`) catches damage, not an author who
recomputes the hashes, as the `CorruptTapeError` docstring says.

| Hash | Covers | Used for |
|---|---|---|
| `envelope_sha256` | every stored byte, metadata included | object key, upload idempotency, tamper evidence |
| `tape_digest` | draws and exchange bodies | replay receipts, fork points (`parent_tape_digest`) |

The server computes both and never trusts a client's value. Dedup is on `envelope_sha256`, so
tapes with equal digests and different metadata stay distinct. Tamper evidence needs
`envelope_sha256` recorded somewhere outside the object (the database, or a customer's receipt).
A receipt holding only the digest, like `receipt.py`'s today, proves nothing about status or URL.

`DIGEST_CHAIN_VERSION` (`constants.py`) is not written in the envelope, so it is stored beside
every digest.

## 3. Postgres metadata

Executed on a throwaway PostgreSQL 17.10 cluster (socket only, removed afterwards), together with
the queries in sections 7 to 9.

<!-- sql:schema -->
```sql
CREATE TABLE tenants (
    tenant_id   uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    name        text NOT NULL,
    kms_key_ref text NOT NULL,
    created_at  timestamptz NOT NULL DEFAULT now(),
    closed_at   timestamptz
);

CREATE TABLE projects (
    tenant_id      uuid NOT NULL REFERENCES tenants,
    project_id     uuid NOT NULL DEFAULT gen_random_uuid(),
    name           text NOT NULL,
    tape_days      int  NOT NULL DEFAULT 30  CHECK (tape_days > 0),
    metadata_days  int  NOT NULL DEFAULT 395,
    CHECK (metadata_days >= tape_days),
    PRIMARY KEY (tenant_id, project_id),
    UNIQUE (tenant_id, name)
);

-- One row per stored envelope. The object key is derived from these columns.
CREATE TABLE tape_objects (
    tenant_id       uuid NOT NULL,
    project_id      uuid NOT NULL,
    envelope_sha256 bytea NOT NULL CHECK (octet_length(envelope_sha256) = 32),
    stored_bytes    bigint NOT NULL CHECK (stored_bytes > 0),
    decoded_bytes   bigint NOT NULL,
    format_version  smallint NOT NULL,
    state           text NOT NULL DEFAULT 'live' CHECK (state IN ('live', 'deleting')),
    touched_at      timestamptz NOT NULL DEFAULT now(),  -- reset by every commit
    PRIMARY KEY (tenant_id, project_id, envelope_sha256),
    FOREIGN KEY (tenant_id, project_id) REFERENCES projects
);

-- Identity. Survives the tape, so branches, sessions and edges can still name it.
CREATE TABLE runs (
    tenant_id   uuid NOT NULL,
    project_id  uuid NOT NULL,
    run_id      text NOT NULL CHECK (length(run_id) BETWEEN 1 AND 200),
    source      text NOT NULL CHECK (source IN ('tape', 'otlp')),
    agent_name  text NOT NULL DEFAULT '',
    created_at  timestamptz NOT NULL,
    received_at timestamptz NOT NULL DEFAULT now(),
    outcome     text NOT NULL DEFAULT 'unknown'
                CHECK (outcome IN ('unknown', 'success', 'failure')),
    outcome_source text NOT NULL DEFAULT '',
    pinned      boolean NOT NULL DEFAULT false,
    erased_at   timestamptz,
    PRIMARY KEY (tenant_id, project_id, run_id),
    FOREIGN KEY (tenant_id, project_id) REFERENCES projects
);

-- Content. envelope_sha256 is what was uploaded and is kept. stored_sha256 refers to the
-- object, and is NULL once the tape itself has expired.
CREATE TABLE tape_versions (
    tenant_id       uuid NOT NULL,
    project_id      uuid NOT NULL,
    run_id          text NOT NULL,
    version         int  NOT NULL CHECK (version > 0),
    envelope_sha256 bytea NOT NULL CHECK (octet_length(envelope_sha256) = 32),
    stored_sha256   bytea CHECK (stored_sha256 = envelope_sha256),
    tape_digest     bytea NOT NULL CHECK (octet_length(tape_digest) = 32),
    digest_chain_version smallint NOT NULL,
    received_at     timestamptz NOT NULL DEFAULT now(),
    boundary        text NOT NULL,
    content_redacted boolean NOT NULL,
    exchange_count  int NOT NULL,
    tool_exchange_count int NOT NULL,
    archived_at     timestamptz,
    PRIMARY KEY (tenant_id, project_id, run_id, version),
    FOREIGN KEY (tenant_id, project_id, run_id) REFERENCES runs,
    FOREIGN KEY (tenant_id, project_id, stored_sha256) REFERENCES tape_objects
);
CREATE UNIQUE INDEX tape_versions_live
    ON tape_versions (tenant_id, project_id, run_id) WHERE archived_at IS NULL;
CREATE INDEX tape_versions_digest ON tape_versions (tenant_id, project_id, tape_digest);
CREATE INDEX tape_versions_object ON tape_versions (tenant_id, project_id, stored_sha256);

CREATE TABLE branches (
    tenant_id       uuid NOT NULL,
    project_id      uuid NOT NULL,
    branch_id       text NOT NULL,
    version         int  NOT NULL CHECK (version > 0),
    parent_run_id   text NOT NULL,
    parent_version  int  NOT NULL,
    divergence_step int  NOT NULL CHECK (divergence_step >= 0),
    envelope_sha256 bytea NOT NULL CHECK (octet_length(envelope_sha256) = 32),
    stored_sha256   bytea CHECK (stored_sha256 = envelope_sha256),
    delta_digest    bytea NOT NULL CHECK (octet_length(delta_digest) = 32),
    digest_chain_version smallint NOT NULL,
    mutation_desc   text NOT NULL DEFAULT '',
    branch_digest              text NOT NULL DEFAULT '',
    parent_tape_digest         text NOT NULL DEFAULT '',
    divergence_exchange_digest text NOT NULL DEFAULT '',
    intervened_steps           int[] NOT NULL DEFAULT '{}',
    confinement_tier           text NOT NULL DEFAULT '',
    created_at      text NOT NULL DEFAULT '',
    archived_at     timestamptz,
    PRIMARY KEY (tenant_id, project_id, branch_id, version),
    FOREIGN KEY (tenant_id, project_id, parent_run_id, parent_version)
        REFERENCES tape_versions,
    FOREIGN KEY (tenant_id, project_id, stored_sha256) REFERENCES tape_objects
);
CREATE UNIQUE INDEX branches_live
    ON branches (tenant_id, project_id, branch_id) WHERE archived_at IS NULL;
CREATE INDEX branches_parent
    ON branches (tenant_id, project_id, parent_run_id, parent_version);
CREATE INDEX branches_object ON branches (tenant_id, project_id, stored_sha256);

CREATE TABLE causal_edges (
    tenant_id   uuid NOT NULL,
    project_id  uuid NOT NULL,
    run_id      text NOT NULL,
    version     int  NOT NULL,
    step_index  int  NOT NULL CHECK (step_index >= 0),
    method      text NOT NULL,
    flip_rate double precision, ci_lo double precision, ci_hi double precision,
    ci_method text, p_value double precision, q_value double precision,
    responsible boolean, necessity boolean, sufficiency boolean,
    shapley_value double precision,
    necessity_score double precision, sufficiency_score double precision,
    created_at  timestamptz NOT NULL,
    PRIMARY KEY (tenant_id, project_id, run_id, version, step_index, method),
    FOREIGN KEY (tenant_id, project_id, run_id, version) REFERENCES tape_versions
);

CREATE TABLE sessions (
    tenant_id   uuid NOT NULL,
    project_id  uuid NOT NULL,
    session_id  text NOT NULL,
    root_run_id text NOT NULL,
    created_at  timestamptz NOT NULL,
    PRIMARY KEY (tenant_id, project_id, session_id),
    FOREIGN KEY (tenant_id, project_id, root_run_id) REFERENCES runs
);

CREATE TABLE spawn_edges (
    tenant_id     uuid NOT NULL,
    project_id    uuid NOT NULL,
    edge_id       text NOT NULL,
    session_id    text NOT NULL,
    parent_run_id text NOT NULL,
    child_run_id  text NOT NULL,
    spawn_step_index int CHECK (spawn_step_index >= 0),
    spawn_reason  text NOT NULL DEFAULT '',
    created_at    timestamptz NOT NULL,
    PRIMARY KEY (tenant_id, project_id, edge_id),
    FOREIGN KEY (tenant_id, project_id, session_id) REFERENCES sessions,
    FOREIGN KEY (tenant_id, project_id, parent_run_id) REFERENCES runs,
    FOREIGN KEY (tenant_id, project_id, child_run_id) REFERENCES runs
);
CREATE INDEX spawn_edges_parent ON spawn_edges (tenant_id, project_id, parent_run_id);
CREATE INDEX spawn_edges_child ON spawn_edges (tenant_id, project_id, child_run_id);
CREATE INDEX spawn_edges_session ON spawn_edges (tenant_id, project_id, session_id);

CREATE TABLE uploads (
    tenant_id       uuid NOT NULL,
    project_id      uuid NOT NULL,
    upload_id       uuid NOT NULL DEFAULT gen_random_uuid(),
    idempotency_key text NOT NULL,
    manifest_sha256 bytea NOT NULL CHECK (octet_length(manifest_sha256) = 32),
    manifest        jsonb NOT NULL,
    state           text NOT NULL DEFAULT 'open'
                    CHECK (state IN ('open', 'validating', 'committed', 'rejected')),
    error           jsonb,
    expires_at      timestamptz NOT NULL,
    PRIMARY KEY (tenant_id, project_id, upload_id),
    UNIQUE (tenant_id, project_id, idempotency_key),
    FOREIGN KEY (tenant_id, project_id) REFERENCES projects
);

-- run_id NULL holds the whole project.
CREATE TABLE legal_holds (
    tenant_id   uuid NOT NULL,
    project_id  uuid NOT NULL,
    hold_id     uuid NOT NULL DEFAULT gen_random_uuid(),
    run_id      text,
    reason      text NOT NULL,
    placed_by   text NOT NULL,
    placed_at   timestamptz NOT NULL DEFAULT now(),
    released_at timestamptz,
    PRIMARY KEY (tenant_id, project_id, hold_id),
    FOREIGN KEY (tenant_id, project_id) REFERENCES projects,
    FOREIGN KEY (tenant_id, project_id, run_id) REFERENCES runs
);

-- Held requests stay here until the hold is released, then run.
CREATE TABLE erasure_requests (
    tenant_id    uuid NOT NULL,
    project_id   uuid NOT NULL,
    run_id       text NOT NULL,
    requested_at timestamptz NOT NULL DEFAULT now(),
    completed_at timestamptz,
    PRIMARY KEY (tenant_id, project_id, run_id),
    FOREIGN KEY (tenant_id, project_id, run_id) REFERENCES runs
);

DO $$
DECLARE t text;
BEGIN
    FOREACH t IN ARRAY ARRAY['tenants', 'projects', 'tape_objects', 'runs', 'tape_versions',
        'branches', 'causal_edges', 'sessions', 'spawn_edges', 'uploads', 'legal_holds',
        'erasure_requests']
    LOOP
        EXECUTE format('ALTER TABLE %I ENABLE ROW LEVEL SECURITY', t);
        EXECUTE format('ALTER TABLE %I FORCE ROW LEVEL SECURITY', t);
        EXECUTE format('CREATE POLICY tenant_isolation ON %I USING '
            '(tenant_id = nullif(current_setting(''app.tenant_id'', true), '''')::uuid)', t);
    END LOOP;
END $$;
```

| Local (`store.py`) | Hosted | Change |
|---|---|---|
| `tapes` | `runs`, `tape_versions`, `tape_objects` | identity, content and bytes are separate rows |
| `overwrite=True`, `tapes_archived` | a new `tape_versions` row, `archived_at` on the old | one live version per run |
| `branches`, `branches_archived` | `branches` | bound to the parent **version** |
| `causal_edges` | `causal_edges` | bound to a version |
| `sessions`, `spawn_edges` | same names | kept separate from `branches`, as locally |
| none | `tenants`, `projects`, `uploads`, `legal_holds`, `erasure_requests` | new |

- Locally `causal_edges` has no foreign key and no tape digest, so an edge can outlive the tape it
  was computed from after an overwrite. Binding to a version fixes that.
- Every key starts `(tenant_id, project_id)`, so no foreign key can cross a tenant. Row-level
  security is the second line of defence: the service sets `app.tenant_id` per transaction, and
  its role must not be a superuser or have `BYPASSRLS`, or the policies do nothing.
- Retention reads the server's `received_at`, never the client's `created_at`.
- The default local `run_id` is 12 hex characters (48 bits), unique within one store only. In one
  shared namespace the chance of a collision is about 0.2% at 1 million runs and 16% at 10
  million. The SDK should send 128-bit ids; `save_tape(run_id=)` already takes any string.
- `outcome` is explicit, with `outcome_source` (`sdk`, `oracle` or `user`). A tape has no outcome
  field and no timestamps (`interop.build_otel_trace` writes step ordinals as span times), so
  neither failure nor latency can be derived from one. Unknown is not failure.

## 4. Columnar analytics

One row per exchange, derived by the server from a tape or received over OTLP. **Not executed:**
ClickHouse was not available.

```sql
CREATE TABLE exchange_facts (
    tenant_id UUID, project_id UUID, run_id String, version UInt32, step UInt32,
    span_id String,                     -- OTLP only, '' for tapes
    source Enum8('tape' = 1, 'otlp' = 2),
    provider LowCardinality(String), model LowCardinality(String),
    status Nullable(UInt16),
    input_tokens Nullable(UInt64), output_tokens Nullable(UInt64),
    cache_read_tokens Nullable(UInt64), cache_write_tokens Nullable(UInt64),
    cost_usd Nullable(Decimal(18, 9)), pricing_version LowCardinality(String),
    started_at Nullable(DateTime64(9, 'UTC')), ended_at Nullable(DateTime64(9, 'UTC')),
    received_at DateTime64(3, 'UTC')
) ENGINE = ReplacingMergeTree
PARTITION BY toYYYYMM(received_at)
ORDER BY (tenant_id, project_id, run_id, version, step, span_id)
TTL toDateTime(received_at) + INTERVAL 395 DAY;
```

- No prompt or completion text and no content hashes.
- It is a derived store: tape rows can be rebuilt while the tape exists, OTLP rows cannot.
- For tapes, `started_at` and `ended_at` stay NULL until a tape version records times.
- Token and cost fields come from the provider adapters and `pricing.py`, as `cost_profile.py`
  does locally. Tenant filtering belongs in the query layer and a ClickHouse row policy. The TTL
  is the ceiling; a shorter per-project `metadata_days` needs a delete job.

## 5. Object storage

- Final key: `t/{tenant}/p/{project}/tapes/{envelope_sha256}`.
- Clients write only to `staging/t/{tenant}/{upload_id}/...`, through presigned URLs. The server
  validates, then copies to the final key. A one-day lifecycle rule empties staging.
- Bucket versioning stays off, or a delete does not delete. Only the sweep (section 9) removes
  final objects; lifecycle rules may move them to colder storage but never expire them.

## 6. Dedup scope: one project

Deduplicating across tenants would:

- let one tenant learn whether another holds given content (an existence oracle);
- make deletion ambiguous, because one tenant's erasure would leave another's reference;
- defeat per-tenant encryption keys.

Whole-envelope matches are mostly retries of one client's upload, so little is lost. Even inside a
project the server **never answers "already have it" before it has received the bytes**, or a
write-only ingest key becomes an existence oracle.

## 7. Tenancy, encryption, deletion, legal hold

- TLS in transit. One KMS key per tenant for S3 objects, with S3 Bucket Keys. Destroying the key
  (after the KMS waiting period) makes that tenant's objects unreadable. That is per tenant, not
  per run, and does not cover Postgres or ClickHouse rows, which must be deleted as well.
- A hash of low-entropy content can be guessed, so hashes are customer data.
- Content is never rewritten server-side, because that would change both hashes. Redaction happens
  in the client before upload (`redact.py`). Its limits carry over: a redacted tape needs the same
  redactor to replay, `content_redacted` tapes are forensic only, and a secret split across stream
  deltas can survive redaction.
- **Legal hold** (on a run, or a whole project when `run_id` is NULL) blocks both expiry and
  erasure. A held erasure request stays in `erasure_requests` and is reported to the requester,
  not dropped. Hold placement, expiry and erasure each start by locking the project row
  (`SELECT 1 FROM projects WHERE ... FOR NO KEY UPDATE`), so a pass either sees a hold or finishes
  before it is placed. An upload commit takes the same row lock in `FOR SHARE` mode before it reads
  the tombstone, the parent version and the conflict table: commits still run in parallel, but
  none can land inside an expiry or erasure pass and leave a branch under an expired parent, or a
  tape under an erased run. A hold does not restore what had already expired. (These locks were
  not tested.)
- **Erasure** removes the versions, branches, causal edges, upload manifests, analytics rows and
  hashes of a run. A run promoted from a branch (`branch_id` used as `run_id`, `store.py`) holds
  the same content, so erasure follows it both ways: it erases every run promoted from the erased
  run's branches (the service collects those ids before the branch rows go), and when the erased
  run is itself a promotion it deletes the original `branches` row under its parent. A hold on
  that parent holds the request. The `runs` row stays as a tombstone, and a later upload of that
  id, as a run or a branch, returns 410. The sweep then deletes the objects, unless something else
  in the project references the same bytes.
- Erased data leaves database backups within a stated window (proposed: 35 days).

<!-- sql:erase -->
```sql
-- One transaction: lock the project row, check no active hold covers the run, then:
DELETE FROM causal_edges WHERE run_id = :'run' AND project_id = :'project';
DELETE FROM branches
    WHERE (parent_run_id = :'run' OR branch_id = :'run') AND project_id = :'project';
DELETE FROM tape_versions WHERE run_id = :'run' AND project_id = :'project';
DELETE FROM uploads WHERE project_id = :'project' AND (
    manifest @> jsonb_build_object('runs',
        jsonb_build_array(jsonb_build_object('run_id', :'run')))
    OR manifest @> jsonb_build_object('branches',
        jsonb_build_array(jsonb_build_object('branch_id', :'run'))));
UPDATE spawn_edges SET spawn_reason = ''
    WHERE project_id = :'project' AND :'run' IN (parent_run_id, child_run_id);
UPDATE runs SET erased_at = now(), agent_name = '', outcome_source = ''
    WHERE run_id = :'run' AND project_id = :'project';
UPDATE erasure_requests SET completed_at = now()
    WHERE run_id = :'run' AND project_id = :'project';
```

## 8. Retention

| Data | Default | Kept longer when |
|---|---|---|
| Tape objects | 30 days | failing, pinned, held, or in a session with such a run |
| Postgres metadata | 395 days | the run, or a run in its session group, still has a stored tape, or is held |
| ClickHouse rows | 395 days | never (see below) |

- Failing and pinned tapes stay until the customer deletes them, and count against quota.
- **Metadata never expires under a stored tape.** A tape object is kept alive only by its
  `tape_versions` or `branches` row, so removing that row would let the sweep delete the tape. The
  `runs`, `tape_versions`, `branches`, `causal_edges`, `sessions` and `spawn_edges` rows of a run
  therefore stay while any run in its session group has a stored tape or a hold: failing, pinned
  and held runs, and every session containing one.
- The ClickHouse TTL ignores outcomes, pins and holds. Rows of a stored tape can be rebuilt from
  it (with a new `received_at`). OTLP rows cannot, so placing a hold on an OTLP run has to copy
  its rows somewhere without a TTL.
- A run's window starts at its newest version. Archived versions expire with the run (locally they
  are kept forever). Branches expire with their parent version.
- Sessions expire together: nothing in a group expires while any member is inside its window,
  failing, pinned or held. Groups chain through runs shared between sessions.
- After expiry `stored_sha256` is NULL, and `envelope_sha256` and the digest stay: the UI can say
  "tape expired", and a customer's copy can still be checked against what was uploaded.
  Objects of failing tapes move to colder storage after 30 days (by object tag).
- This differs from `TapeStore.prune()`, which only archives, never hard-deletes and skips every
  session member.

<!-- sql:expiry -->
```sql
-- Expire tapes past their window. A session group goes together or not at all.
WITH RECURSIVE member AS (
    SELECT tenant_id, project_id, session_id, root_run_id AS run_id FROM sessions
    UNION SELECT tenant_id, project_id, session_id, parent_run_id FROM spawn_edges
    UNION SELECT tenant_id, project_id, session_id, child_run_id FROM spawn_edges
), link AS (
    SELECT DISTINCT tenant_id, project_id, a.run_id AS a, b.run_id AS b
    FROM member a JOIN member b USING (tenant_id, project_id, session_id)
), reach AS (  -- runs joined through any chain of shared sessions
    SELECT tenant_id, project_id, a, b FROM link
    UNION
    SELECT r.tenant_id, r.project_id, r.a, l.b
    FROM reach r JOIN link l
      ON (l.tenant_id, l.project_id, l.a) = (r.tenant_id, r.project_id, r.b)
), run_ok AS (
    SELECT r.tenant_id, r.project_id, r.run_id,
           r.outcome <> 'failure' AND NOT r.pinned
           AND NOT EXISTS (
               SELECT 1 FROM tape_versions n
               WHERE (n.tenant_id, n.project_id, n.run_id)
                     = (r.tenant_id, r.project_id, r.run_id)
                 AND n.received_at >= now() - make_interval(days => p.tape_days))
           AND NOT EXISTS (
               SELECT 1 FROM legal_holds h
               WHERE (h.tenant_id, h.project_id) = (r.tenant_id, r.project_id)
                 AND h.released_at IS NULL
                 AND (h.run_id IS NULL OR h.run_id = r.run_id)) AS ok
    FROM runs r JOIN projects p USING (tenant_id, project_id)
), due AS (
    SELECT v.tenant_id, v.project_id, v.run_id, v.version
    FROM tape_versions v JOIN run_ok o USING (tenant_id, project_id, run_id)
    WHERE v.stored_sha256 IS NOT NULL AND o.ok
      AND NOT EXISTS (
          SELECT 1 FROM reach x JOIN run_ok m
            ON (m.tenant_id, m.project_id, m.run_id) = (x.tenant_id, x.project_id, x.b)
          WHERE (x.tenant_id, x.project_id, x.a) = (v.tenant_id, v.project_id, v.run_id)
            AND NOT m.ok)
), expired_branches AS (
    UPDATE branches b SET stored_sha256 = NULL FROM due d
    WHERE (b.tenant_id, b.project_id, b.parent_run_id, b.parent_version)
          = (d.tenant_id, d.project_id, d.run_id, d.version)
)
UPDATE tape_versions v SET stored_sha256 = NULL FROM due d
WHERE (v.tenant_id, v.project_id, v.run_id, v.version)
      = (d.tenant_id, d.project_id, d.run_id, d.version)
RETURNING v.run_id, v.version;
```

The group walk is quadratic in group size; measure it before allowing very large sessions.
Expiring metadata rows after `metadata_days` is not written yet. When it is, it must skip every
run in a session group where any version or branch still has a `stored_sha256`, or any run is held.

## 9. Garbage collection: mark and sweep

References are already rows (`tape_versions`, `branches`), so there are no reference counters to
drift. Unreferenced objects untouched for 24 hours are marked `deleting`. Then, one object per
transaction, a worker locks the row, deletes the S3 object and deletes the row.

<!-- sql:sweep -->
```sql
-- Mark. A worker then claims and removes each returned object. A crash in between
-- is retried from the rows still in 'deleting'.
UPDATE tape_objects o SET state = 'deleting'
WHERE o.state = 'live'
  AND o.touched_at < now() - interval '24 hours'
  AND NOT EXISTS (
      SELECT 1 FROM tape_versions v
      WHERE (v.tenant_id, v.project_id, v.stored_sha256)
            = (o.tenant_id, o.project_id, o.envelope_sha256))
  AND NOT EXISTS (
      SELECT 1 FROM branches b
      WHERE (b.tenant_id, b.project_id, b.stored_sha256)
            = (o.tenant_id, o.project_id, o.envelope_sha256))
RETURNING o.tenant_id, o.project_id, encode(o.envelope_sha256, 'hex');
```

Only one worker may act on a `deleting` row. Otherwise worker A can stall, worker B remove the
object and row, a new upload recreate both, and A's late S3 delete then remove the bytes behind a
live row. So the row lock is held across the S3 call:

<!-- sql:claim -->
```sql
-- In one transaction. No row back: another worker has it, or it is gone. Stop.
SELECT 1 FROM tape_objects
WHERE tenant_id = :'tenant' AND project_id = :'project'
  AND envelope_sha256 = decode(:'sha', 'hex') AND state = 'deleting'
FOR UPDATE SKIP LOCKED;
```

Delete the S3 object, then, in the same transaction:

<!-- sql:remove -->
```sql
DELETE FROM tape_objects
WHERE tenant_id = :'tenant' AND project_id = :'project'
  AND envelope_sha256 = decode(:'sha', 'hex') AND state = 'deleting';
```

An upload of the same bytes waits on that lock and then inserts a fresh row. The lock is only as
good as the database session: keep `idle_in_transaction_session_timeout` above the S3 client's
total timeout. A session lost while the S3 delete is in flight still releases the lock early; that
window is not closed.

The grace period alone does not make this safe. A foreign-key check locks the referenced row in a
way that does not block an update of `state`, so a commit that only inserts a reference to an old
object can have that object swept from under it. The commit must first **write** to the object row:

<!-- sql:touch -->
```sql
-- Run before writing the object, and again in the transaction that references it.
-- It locks the row. 'deleting' means roll back, wait and retry.
INSERT INTO tape_objects
    (tenant_id, project_id, envelope_sha256, stored_bytes, decoded_bytes, format_version)
VALUES
    (:'tenant', :'project', decode(:'sha', 'hex'), :stored, :decoded, :format)
ON CONFLICT (tenant_id, project_id, envelope_sha256) DO UPDATE SET touched_at = now()
RETURNING state;
```

Run it in its own transaction before copying the object (so every copied object has a row), then
again in the transaction that inserts the references. Tested with two concurrent sessions: with the
touch the object stays `live`; without it the sweep marked a referenced object `deleting`. Also
tested: while one session holds the claim a second gets no row, and a touch waits and then returns
`live` for a new row. No S3 was involved.

## 10. Upload protocol

**How a bundle maps to an upload.** A bundle is a small SQLite `store.db` holding one run and its
*direct* branches, with no sessions, spawn edges or causal edges (`bundle.py`). The **client**
opens it and sends a JSON manifest plus the raw envelopes, which `TapeStore.raw_tape_row` and
`raw_branch_rows` already return byte for byte. The server never opens a customer's SQLite file.
The manifest has top-level `runs` and `branches` arrays.

| Manifest entry | Source | Becomes |
|---|---|---|
| run: `run_id`, `agent_name`, `created_at`, sha256, size | `tapes` row | `runs` + `tape_versions` + `tape_objects` |
| branch: its columns, sha256, size | `branches` row | `branches` + `tape_objects` |
| sessions, spawn edges, causal edges (optional) | not in a bundle today; needs new export code | same-named tables |
| outcome, outcome source (optional) | the SDK | `runs.outcome` |

1. `POST /uploads` with an idempotency key and the manifest. A declared size over the envelope cap
   (section 11) rejects the manifest with 413. Returns presigned staging PUTs for every listed
   envelope, each signing `Content-Length` and the sha256 checksum header from the manifest: a
   plain presigned PUT does not limit size, and would let an ingest key fill staging. (Not tested
   against S3.) The same key with a different manifest returns 422.
2. `PUT` each envelope. Resume granularity is one envelope; no multipart at a 64 MiB cap.
3. `GET /uploads/{id}` lists what is still missing, to resume.
4. `POST /uploads/{id}/commit` validates everything, then commits all rows in **one** Postgres
   transaction. `bundle.import_bundle` commits row by row, so a conflict midway leaves earlier rows
   behind; hosted does not.

An upload to an existing `run_id`:

| Case (first match wins) | Result |
|---|---|
| run exists and its live tape has expired (`stored_sha256` is NULL), replace not asked | 410 `tape_expired`, saying whether the `envelope_sha256` matches |
| same `envelope_sha256` | 200, no-op |
| decoded `Tape` equal (`==`), for example an older format version | 200, keep the first |
| same digest, different metadata | 409 `metadata_conflict` |
| different digest | 409 `content_conflict` |
| explicit replace | new version, old one archived |

Branch ids follow the same table. For a branch with a `parent_tape_digest`, the server binds it to
the parent version with that digest and rejects it if none exists or that version has expired. This
is the hosted form of `ForkPointDriftError` (`store.py`). A non-empty `branch_digest` is recomputed
and must match.

## 11. Untrusted input

`Tape.from_bytes` and `Tape.load` refuse a tape whose frames declare more than 2 GiB in total
(`MAX_DECODED_TAPE_BYTES`, `constants.py`) before decompressing any, and a frame that declares no
size. That default stops unbounded expansion but is generous: a 7,086-byte envelope still decodes
to 200 MiB, about 29,600:1. The service passes `max_decoded_bytes=` with the cap below, which wins
over the `TRACEFORK_MAX_DECODED_TAPE_BYTES` environment variable. (Passing `max_output_size` to
`ZstdDecompressor.decompress` would not help: it is ignored when the frame declares its size.)

Proposed caps (not measured against real traffic):

| Limit | Value |
|---|---|
| Envelope | 64 MiB |
| Decoded total per envelope | 512 MiB |
| JSON header | 8 MiB |
| Exchanges per tape | 10,000 |
| Branches per upload | 1,000 |

- Require the magic (no legacy header-less JSON), and check the version and header length before
  calling the decoder.
- Decode in a memory-limited worker with no network.
- Reject request URLs carrying userinfo or a query: `bare_url` strips them when a tape is
  recorded, but a hand-built envelope need not.
- Never import or run code named in an upload.

## 12. OTLP `gen_ai.*` ingest: lossy, never replayable

OTLP is the wire format for **spans**. Tapes travel by the upload protocol above.

Checked on 2026-12-27 against the
[GenAI semantic conventions v0.1.0](https://github.com/open-telemetry/semantic-conventions-genai/releases/tag/v0.1.0)
(published 2026-11-21, their first standalone release):
[client inference](https://github.com/open-telemetry/semantic-conventions-genai/blob/v0.1.0/docs/gen-ai/client-inference.md),
[spans](https://github.com/open-telemetry/semantic-conventions-genai/blob/v0.1.0/docs/gen-ai/gen-ai-spans.md).

- The inference span and its `gen_ai.*` attributes are **Development**, not stable.
- `gen_ai.operation.name` and `gen_ai.provider.name` are Required, `gen_ai.request.model`
  Conditionally Required, token usage Recommended.
- Message content is Opt-In and off by default (`OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT`
  defaults to `NO_CONTENT`). When present it is a structured message model, or a `*_ref` URI to
  external storage.
- One span covers all automatic retries, so individual wire attempts are lost.

So even with content on, a span holds a normalised conversation and not provider bytes, draws or
statuses per attempt: **never replayable**. Today's `interop.ingest_otel_trace` synthesizes
`{"model": ..., "messages": []}` requests under boundary `otel-ingested-blame-only-v1`; it does not
read `gen_ai.input.messages` or `gen_ai.output.messages`, and `_flatten_attrs` turns a
`kvlistValue` into `None`.

Hosted rules:

- Store OTLP as `runs.source = 'otlp'` with analytics rows and **no `tape_versions` row**, so replay
  and fork cannot be offered. Do not run `ingest_otel_trace` server-side to manufacture a tape.
- Never dereference a `*_ref` URI (server-side request forgery, cross-tenant reads). Drop content.
- Record the sender's schema URL or version per batch and map known renames, for example
  `gen_ai.usage.cache_creation.input_tokens` to `gen_ai.usage.cache_write.input_tokens`.
- Follow [OTLP 1.12.0](https://opentelemetry.io/docs/specs/otlp/): a 64 MiB default request limit
  (recommended), HTTP 413 above it, and `partial_success` for rejected spans.

## 13. Format version negotiation

- The server advertises the tape versions it accepts. A newer one gets 415 with that list; the
  client keeps the tape and retries later. Locally it raises `CorruptTapeError: unsupported tape
  format version 10 (this build reads up to 9)`.
- Deploy readers before writers. Store the original bytes and never re-encode them, which would
  change `envelope_sha256`. Old versions upcast on read, as `tape.py` already does.
- `format_version` is stored per object and `digest_chain_version` per digest. A change to the
  digest chain adds new digests beside old ones; it never rewrites them.

## 14. Cost estimate

**Every volume is an assumption:** 100,000 runs a day, 20 exchanges a run, 500 kB per envelope (the
generated 20-turn corpus above averages about 455 kB), 5% failing, 100 tenants, us-east-1, month 12,
about 80 GB of compressed analytics (790 million rows at about 100 bytes), 100 GB of Postgres, and
730 hours a month.

| Item | Rate | Monthly |
|---|---|---|
| S3 Standard, about 1,397 GiB (30 days of tapes) | $0.023/GB | $32 |
| S3 Glacier Instant Retrieval, about 780 GiB of failing tapes | $0.004/GB | $3 |
| 6 million PUT and COPY (staging and final) | $0.005 per 1,000 | $30 |
| 150,000 lifecycle transitions | $0.02 per 1,000 | $3 |
| 100 KMS keys | $1 each | $100 |
| RDS PostgreSQL db.m7g.large Multi-AZ, 100 GB gp3 | $0.337/h, $0.23/GB | $269 |
| ClickHouse Cloud Scale, 2 compute units and storage | $0.29846 per unit-hour, $25.30/TB | $438 |
| **Total** | | **about $875** |

Fixed database cost dominates. At 5 MB per envelope, S3 storage rises tenfold to about $350.

Not included: egress ($0.09/GB for the first 10 TB), validation workers, KMS and S3 GET requests,
backups, support, replay or fork compute. Glacier Instant Retrieval bills at least 128 KB per object
and 90 days, so do not transition smaller tapes.

Prices retrieved 2026-12-27: AWS price list files at
`https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/<service>/current/us-east-1/index.json`,
published 2026-12-14 (`AmazonS3`), 2026-12-16 (`AWSDataTransfer`), 2026-12-18 (`AmazonRDS`) and
2026-12-10 (`awskms`); [S3 pricing](https://aws.amazon.com/s3/pricing/) and
[ClickHouse pricing](https://clickhouse.com/pricing).

## 15. Prerequisites, open questions, non-goals

**Prerequisites**

- The limits of section 11 that the decoder does not enforce (envelope, header, exchange and branch
  counts).
- An outcome, and per-exchange timestamps, in the manifest or a later tape version.
- Export of sessions, spawn edges and causal edges.

**Open questions**

- What are real envelope sizes, and what share of production runs replay bit-exact?
- Should receipts be signed with asymmetric keys?
- Do customers need their own KMS keys, or regional residency?

**Non-goals here:** the SDK contract, sandboxed compute for replay and fork, auth and SSO, billing,
OTLP-to-tape conversion, cross-tenant dedup.
