# tracefork

[![CI](https://github.com/pratik916/tracefork/actions/workflows/ci.yml/badge.svg)](https://github.com/pratik916/tracefork/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/pratik916/tracefork/blob/main/LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/downloads/)
[![Code style: ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

**A time-travel debugger for AI agents.** Record a run to a content-addressed tape, replay
it bit-for-bit for **$0** — proven by hash, not asserted — fork any step to explore a
counterfactual, and measure which step is causally responsible for a failure, with
confidence intervals.

<!-- Absolute URL (PyPI renders this README verbatim and won't rewrite a relative path);
     `main` is the default branch, hardcoded -- update it here too if that branch is renamed. -->
![tracefork report — timeline, exchange detail, and a tabbed Blame/Forks/Cost analysis rail](https://raw.githubusercontent.com/pratik916/tracefork/main/docs/demo.png)

*The report: a collapsible Timeline rail with blame badges (left), the request/response for
the selected exchange (center), and a collapsible Analysis rail (right) tabbed across
**Blame** (causal ranking with 95% CIs), **Forks** (the fork tree), and **Cost** (per-model/
per-tool spend). Generated offline, for $0, by
[`examples/demo_report.py`](https://github.com/pratik916/tracefork/blob/main/examples/demo_report.py).*

---

## Why it's different

Most agent-observability tools show you a trace and ask you to eyeball it. tracefork treats
a run like a recording you can rewind, branch, and reason about causally:

- **Record** — every model call is teed into a content-addressed **tape** at the Anthropic
  SDK's HTTP seam, along with the clock/id/random draws the agent reads.
- **Replay** — the tape replays **bit-exact for $0**: every request body is sha256-checked
  against the tape, so replay is *proven* identical, not asserted. No network, no API key.
- **Fork** — swap a different response into any step and run the *same* agent forward. The
  unchanged prefix replays for free; only the new tail costs anything.
- **Blame** — resample those forks across every step and rank each by **flip-rate** (how
  often perturbing it changes the outcome), with **Wilson-score** confidence intervals so a
  small sample can't masquerade as certainty.

And, crucially, the instrument is **held to ground truth**: `tracefork validate` injects
faults with *known* root causes and confirms blame fingers the right step ([**1.00
top-1**](#related-work-and-scope) across five injection mechanisms, with an *enforced* negative
control); `tracefork bench` plants several competing causes on one tape and checks the engine
tells them apart (**11/11**, one of them only through an opt-in but-for check). Both run offline, for
$0, in seconds. See [Validation scope](#validation-scope) for exactly what each number does and
doesn't claim, and [Related work and scope](#related-work-and-scope) for how that number relates
to the field's public benchmark.

## Quickstart (offline, $0, no API key)

Python **3.12** via [uv](https://docs.astral.sh/uv/). Everything below is offline.

```bash
uv sync --extra dev

uv run pytest -q                       # full offline suite (3406 tests, $0)
uv run tracefork validate              # blame vs injected, known-root-cause faults
uv run tracefork bench                 # discrimination among competing causes
uv run python examples/demo_report.py  # write examples/demo_report.html (the screenshot)
uv run python -m tracefork_spike       # the original bit-exact replay receipt (source checkout only)
```

`tracefork_spike` is retired prototype code kept for the receipt above; it's deliberately excluded
from the built wheel (`pyproject.toml`'s `[tool.hatch.build.targets.wheel]`), so the last command
only works from a source checkout (`git clone` + `uv sync`), not after `pip install tracefork`.

The offline/$0 claim above isn't just prose: `tests/conftest.py` runs an autouse, session-wide guard
that patches `socket.socket.connect` to raise on any non-loopback destination and blocks the real
`ANTHROPIC_API_KEY`/`ANTHROPIC_AUTH_TOKEN` env vars for the whole test process, so a test that tried
to reach the network or a real key would fail loudly rather than silently spend money.

Or run the whole gate — lint, format, type-check, tests+coverage, the self-validation and
replay-corpus regression gates, the benchmark, and a package build — as one script with a
single PASS/FAIL verdict:

```bash
bash scripts/e2e.sh
```

`tracefork validate` prints:

```
  [PASS] corrupted_tool_output   top-1: 1.00
  [PASS] misleading_retrieval    top-1: 1.00
  [PASS] wrong_system_prompt     top-1: 1.00
  [PASS] dropped_message         top-1: 1.00
  [PASS] poisoned_argument       top-1: 1.00

  overall top-1 precision: 1.00
  negative control max flip: 0.00 (threshold 0.30)
```

## CLI

```bash
uv run tracefork --help
```

| Command | What it does |
|---|---|
| `replay <tape> --agent pkg:fn` | Replay a tape and print the bit-exact verification receipt. |
| `verify <tape> --agent pkg:fn` | Verify replay; exit non-zero on drift (CI gate). Also `--corpus` (fixture-corpus gate) and `--store` (structural fsck). |
| `fork <run_id> --step N --response f --agent pkg:fn` | Fork a run at step N with a mutated response; record the counterfactual branch (live and billed before the last step; `--budget`). |
| `blame <run_id> --agent pkg:fn [--k 10] [--budget 5.0]` | Rank every step by causal flip-rate with 95% CIs (re-runs the agent; budget-capped). |
| `validate` / `bench` | Self-validation against injected faults / competing-cause benchmark. |
| `report <run_id> -o out.html` / `serve` | Render the self-contained HTML report, or serve the live UI (127.0.0.1; loopback `Host` names only). |

Also available: `eval run` / `eval propose` (below), `coalition-fork`, `tournament`, `diff`,
`converge`, `conflicts`, `settlement-diff`,
`receipt`, `release-receipt`, `coverage`, `prune`, `bundle-export`/`bundle-import`,
`export`/`ingest` (OTel / OpenInference), `proxy`, `corpus-blame`, `locate`, `query`, `branch`
(`ancestors`/`descendants`/`siblings`), and `session` (`create`, `spawn`, `show`, `board`, `cost`,
`divergence`, `record`, `replay`, `fork`, `blame`, `cross-blame`, `chaos`, `serve`).
Run `--help` on any command for details.

`diff`, `conflicts` and `settlement-diff` refuse a branch that was forked from another run.
`conflicts` reads plain and streamed tool calls, and exits 3 (not PASS) when it finds no overlap
but could not read a response. `settlement-diff` lists calls the model asked for under
`requested_calls`, apart from the `ops` that have a recorded tool frame: a request is not
evidence that anything was executed.

With `serve`, the `/runs` page also shows corpus-wide blame and can watch a recording in progress
(`/?checkpoint=<path>`, read-only) once its directory is allowed with `--allow-checkpoint-dir`
or `TRACEFORK_CHECKPOINT_DIRS`. Click-to-fork is off until an agent is allowed with
`--allow-fork-agent name=module:fn` or `TRACEFORK_FORK_AGENTS` (comma-separated; the flag wins
on a name clash, and a malformed entry stops `serve`).

> Replay, verify, and the offline demos need no key, and neither does a fork at the last step.
> A fork before the last step records its tail from the live API with your
> `ANTHROPIC_API_KEY` or `ANTHROPIC_AUTH_TOKEN` (and `ANTHROPIC_BASE_URL`), and is billed.
> `fork`, `coalition-fork` and `session fork` check the estimated cost against `--budget`; that
> is an estimate, not a hard cap. `blame` and `tournament` on a *real* run also call the live
> API and are budget-checked; the offline, $0 proof that blame works is `tracefork validate`.

### Sandboxed forks (opt-in)

A fork re-executes agent code. `--sandbox` on `fork`, `coalition-fork` and `session fork`
(`sandbox=SandboxOptions()` from Python) runs that code in a child process the kernel confines:
macOS Seatbelt, or Linux Landlock (ABI 3 or later) with a seccomp filter on x86_64 and aarch64.
The child has no network and no credentials. The parent keeps the tape and your key, and sends
the child's model calls itself, only to an `--allowed-host` and only as `POST` to the Messages
endpoints. It refuses a request that uses a server-side tool, an MCP server, a URL or file id the
provider would fetch, or another request key that the recorded run did not use
(`--sandbox-allow-server-side` lifts this), and any `anthropic-beta` value not named with
`--sandbox-beta`.

```bash
uv run tracefork fork <run_id> --step 2 --response new.json --agent myproj.agent:run \
  --sandbox --allowed-host api.anthropic.com --writable-root "$(mktemp -d)"
```

A writable root has to be an empty directory of your own, outside your project, any git
repository or Python package, dot directories, `sys.path` and `PATH` entries, the Python install,
system directories and the trace store. After the run the command lists what the agent left there,
and warns about anything it could not list.
Copy back what you want to keep once you have looked at it.

The child can read the Python environment, `sys.path`, the working directory, the writable roots,
each `--readable-root` and the system libraries; never `/`, your home directory or anything above
it. It gets an empty environment plus each `--sandbox-env NAME`. If the sandbox is unavailable or
does not engage, the fork fails and nothing is saved; a sandboxed branch records
`os-seatbelt-v1` or `os-landlock-seccomp-v1` as its confinement tier.

Know the limits before relying on it:

- Your project is readable, `.env` and `store.db` included, and what the agent reads it can send
  to the allowed model host.
- The prompt itself reaches the provider. The child writes it and picks the model and
  `max_tokens`, and a server tool that the recorded run used can be steered by it.
- What the agent leaves in a writable root is untrusted.
- `--budget` is an estimate from the recorded run, not a cap: the child can make up to 1,000 live
  calls (`SandboxOptions.max_requests`), on any model.
- The agent also runs under `BoundaryGuard`: threads, `time.sleep`, `time.monotonic` and direct
  `random` are refused.
- A recorded `get_env` or `read_file` draw is served only if the child could make it itself
  (`--sandbox-env`, `--readable-root`); otherwise the fork is refused.
- If the parent is killed, Linux kills the child. On macOS the child notices from a thread, which
  hostile code can defeat; a child left behind stays confined.
- The kernel is shared, so a kernel bug escapes. Memory and CPU are not strongly limited.
- Apple has deprecated `sandbox-exec`; if a macOS release rejects the profile, forks fail closed.
- On macOS one `ioctl` can still send SIGIO to another process (ignored by default).
- On Linux `chmod`, `chown`, `utime` and extended attributes are denied even inside writable roots.
- The agent must be an importable module-level function, and a `--matcher module:fn` is still
  imported unsandboxed in the parent.
- `blame`, `tournament`, `eval` and the server's click-to-fork do not use the sandbox. Windows has
  no backend. gVisor is not one: it needs its own runtime and an OCI image.

### Eval cases from recorded runs

A blamed run can become a regression test. A dataset is a committable directory
(`dataset.json` plus `tapes/`) of plain data; it never names code to run.

```bash
uv run tracefork eval propose <run_id> --dataset evals/ --success-re SUCCESS --failure-re FAIL
# confirm: set "status": "confirmed" and write "expected_behavior" in evals/dataset.json
uv run tracefork eval run evals/ --agent pkg:agent --live --budget 2 --output base.json
# after changing the agent:
uv run tracefork eval run evals/ --agent pkg:agent --live --budget 2 --baseline base.json
```

`propose` reads the results `blame` already stored ($0) and writes a **draft**; `run` skips
drafts. The dataset gets a minimised copy of the tape: request and response bodies, response
status and content type, request URLs without query, fragment or userinfo, the matcher name
and the boundary label. A case with `start_step` above 0 also keeps the clock, id and random
draws its prefix needs; a tape with any environment or file draw keeps none, so an agent that
puts those in its prefix needs `start_step` 0. Tool-exchange frames are left out. Bodies are **not** redacted (prefix matching needs them,
and a canonicalizing matcher's request body also holds URL query values and matched headers),
so a human has to check them, and `dataset.json`, for secrets before committing.
Content-redacted tapes are refused.

`run` re-executes the agent: exchanges before the case's `start_step` come from the tape,
later calls are fresh, and the last response is graded (`string_match` or `field_diff`).
A case with `start_step` above 0 only works while the agent rebuilds the same prefix
requests (how many ids or clock reads it draws may differ); to evaluate a prompt change, use
`start_step` 0 (`eval propose --step 0`).
The agent is `fn(client)`, or `fn(client, input)` when the case has an `input`. Instead of
`--live`, `--transport pkg.mod:factory` supplies `factory(case_id, trial)` returning an
`httpx2` transport, priced at $0.

A case passes only if all `--k` trials succeed; the pass rate is a CI over cases. An
undefined trial (crash, divergence, no fresh call, ambiguous grade) is not a success: the
comparison counts successes out of `--k`, so it counts against the version that had it. A
case with fewer than half its trials valid on either side is excluded and inconclusive.
`--baseline` runs a one-sided Fisher exact test per case plus a sign test over cases, in one
Benjamini-Hochberg family (`--fdr-q`). `--min-pass-rate` gates on the CI. `--live` is
estimated before the first trial and re-checked between trials, so one runaway trial can
still overshoot `--budget`.

| Exit | Meaning |
|---|---|
| 0 | Gate passed, or report only (no `--baseline` or `--min-pass-rate`) |
| 1 | Significant regression, pass rate below the threshold, or an error |
| 2 | Usage error |
| 3 | Inconclusive: sample too small, too few valid trials, or the CI straddles the threshold |

## Install

```bash
pip install tracefork          # core: offline/$0, no provider or framework SDKs
pip install 'tracefork[all]'   # + providers, Bedrock, MCP, observability
```

Framework adapters are separate extras so one library's version churn can't block the rest:
`frameworks` (LangChain/LangGraph), `openai-agents`, `crewai`, `autogen`, `adk`, `pydantic-ai`. Providers
(`openai`, `google-genai`) come via `providers`; AWS via `bedrock`. Every framework import is
guarded — `import tracefork` and the full test suite run with none of them installed.

An adapter's `bind()` patches `uuid.uuid4` in record and replay mode (`patch_uuid=False` opts
out), so call `teardown()` after either. Match the recording's settings on replay (tracing draws
uuids too), and bind a tape once per replay. With the OpenAI Agents SDK's
`bind_default_client`, pass `adapter=OpenAIAgentsAdapter()` so its random `prompt_cache_key`
replays. Agents SDK tapes recorded before this do not hold that key and must be re-recorded.

In replay mode the LangChain, Agents SDK, AutoGen, Shepherd and Pydantic AI adapters raise
`BindError` when they cannot replace the target's client, for example on a wrapper such as
`model.bind_tools(...)`: bind the model first, then wrap it. A bare `object()` target is
accepted, and you wire the returned clients yourself. `teardown()` does not put the original
client back. The Agents SDK websocket transport does not use httpx and is refused.

> Single-quote bracketed installs — unquoted `[...]` is glob-expanded by zsh into `no matches found`.

## Record your own agent

Every example elsewhere in this README runs tracefork's own bundled demos. Here's the shape
for pointing it at yours — every name below (`Recorder`, `Tape`, `ReplayVerifier`) imports
straight from the top-level `tracefork` package, no deep module paths. This one runs with no
key and no network too (the `httpx2.MockTransport` stands in for the real `anthropic` client's
transport so the snippet is copy-paste runnable); point `Recorder` at your real
`anthropic.Anthropic()` client to record a real run. The runnable twin is
[`examples/record_your_agent.py`](https://github.com/pratik916/tracefork/blob/main/examples/record_your_agent.py).

```python
import anthropic, httpx2
from tracefork import Recorder, ReplayVerifier, Tape

def run_agent(client: anthropic.Anthropic) -> str:
    reply = client.messages.create(
        model="claude-sonnet-4-6", max_tokens=32, messages=[{"role": "user", "content": "hi"}]
    )
    return reply.content[0].text

# Swap this for a real `anthropic.Anthropic()` client to record a real run.
fake_client = anthropic.Anthropic(api_key="sk-demo", http_client=httpx2.Client(
    transport=httpx2.MockTransport(lambda r: httpx2.Response(200, json={
        "id": "msg_demo", "type": "message", "role": "assistant", "model": "claude-sonnet-4-6",
        "content": [{"type": "text", "text": "Hi! How can I help?"}], "stop_reason": "end_turn",
        "stop_sequence": None, "usage": {"input_tokens": 10, "output_tokens": 6},
    }))))

with Recorder(fake_client, agent_name="quickstart") as rec:
    run_agent(rec.client)
rec.tape.save("quickstart_tape.db")                 # content-addressed, sha256-fingerprinted

tape = Tape.load("quickstart_tape.db")               # ... later, or on a different machine
result = ReplayVerifier(tape, run_agent).verify()    # replays for $0 — no network, no key
print(f"bit-exact: {result.bit_exact}  ({result.matched}/{result.total} requests matched)")
```

## How it works

The spine is a **record/replay seam at the Anthropic SDK's httpx boundary** plus a
**nondeterminism-virtualization seam** the agent reads time/ids through. Bit-exactness is the
contract between them.

- **`transport.py`** — record mode tees request+response bytes into the tape (streaming SSE
  and JSON alike); replay mode serves recorded bytes and sha256-asserts every request body
  matches. A replay transport has no inner transport, so an unrecorded request is a hard
  error, never a silent network call.
- **`tape.py`** — content-addressed (sha256) blobs + an ordered event log, persistable to
  SQLite, with a hash-chain `digest()` fingerprint. Loading checks every blob against its
  sha256, which catches damage and casual edits to request and response bodies, not an edit
  that also recomputes the hashes.
- **`nondet.py`** — `NondetSource` is the only way the agent gets time/ids/random;
  `RecordingNondet` logs draws, `ReplayNondet` serves them back, `DriftingNondet` is the
  negative control that must keep failing.
- **`fork.py`** — three phases: prefix-replay ($0, asserted to match), mutation-injection
  (swapped response), tail-record (the counterfactual, recorded fresh).
- **`blame.py`** — forks each step `k` times, grades the outcome via an `Oracle`, counts
  flips vs. the parent; `wilson_ci()` for intervals, `BudgetGovernor` to cap spend.

Deeper design notes — every module, the load-bearing invariants, the async concurrency-graph
determinism, and the honest boundaries of each seam — live in
[`CLAUDE.md`](https://github.com/pratik916/tracefork/blob/main/CLAUDE.md) and each module's docstring.

## Determinism boundary (honest scope)

Bit-exact replay holds within a declared boundary: **single-process (sync or asyncio), with
clock/id/random nondeterminism captured through `NondetSource`** — including the completion
order of concurrent asyncio fan-out, which is recorded and re-imposed on replay. An agent
that reads `datetime.now()`/`uuid`/`random` directly, or spans threads/subprocesses, steps
outside it — and the verifier *detects* the resulting drift rather than papering over it. An
opt-in `BoundaryGuard` turns the catchable violations into a loud error at record time. See
[`SPIKE0.md`](https://github.com/pratik916/tracefork/blob/main/SPIKE0.md) for how the boundary was de-risked.

**Your agent's own draws.** Take the recorder's source as `rec.nondet` and declare it on the
agent, `def agent(client, nondet): ...`; `replay` and `verify` then pass the recorded draws
back as `nondet=`, and serve direct `uuid.uuid4()` calls from the tape too. Keep only the agent
inside the `with` block. `fork`, `coalition-fork`, `blame`, `tournament` and `eval` supply it
too: recorded draws up to the divergence point, fresh ones after it, which a fork keeps on its
`delta_tape` (so two forks with different fresh draws have different digests). Asking for more
or different draws than were recorded before that point is a divergence. To read a tape's draws yourself, use
`tracefork.nondet.replay_nondet(tape.draws, tape.provenance)`. Tapes recorded before the SDK's
idempotency-key uuids were left out mix them with yours; re-record to read those directly.

**Identical concurrent requests** have the same body, so they are matched to their responses
by the order in which they reached the transport when recorded. Replay assumes the same order,
and body hashes cannot show when it differs. A cold `AsyncAnthropic` resolves its platform
headers in a worker thread per task and does shuffle it, so warm a replay client first with
`tracefork.boundary_guard.warm_anthropic_async_client_platform(client)` (`AsyncRecorder` does
this for the client it wraps). Tapes recorded before format v8 did not store that order: they
replay in completion order, with a warning where a concurrent batch makes this ambiguous
(proxy tapes that old hold no concurrency log, so they get no warning).

**Headers are out of scope by default.** The bit-exactness claim is asserted on the request
*body* only: the default matcher fingerprints `sha256(request.content)` and never looks at a
header, so `anthropic-version`, `anthropic-beta`, and SDK/platform headers (`user-agent`,
`x-stainless-*`, populated by the SDK's `platform_headers()`) can all change between record and
replay without tripping a divergence. That's deliberate — most header variance (SDK version, OS/
arch, retry counters) is incidental noise you don't want failing an otherwise-identical replay —
but it also means a body-identical request sent under a different beta feature flag or API
version replays as the *same* exchange even though the provider could legitimately have behaved
differently. Callers who need that distinguished can opt into
`matcher.anthropic_header_matcher()`, which folds `anthropic-version`/`anthropic-beta` into the
fingerprint while still collapsing rotating `authorization`/`x-api-key` auth — see `matcher.py`'s
module docstring for the general `RequestMatcher` seam and its other opt-in presets
(`gemini_matcher()`/`bedrock_matcher()`/`redacting_matcher()`).

## Validation scope

Read this before trusting any accuracy number here. The load-bearing, *proven* claim is the
bit-exact, hash-verified replay substrate (`replay --check`, `verify`, the spike receipt). The
causal/blame claims are validated on controlled, labeled fixtures — **not** real-world traces.

- **`tracefork validate` — is the engine genuinely causal?** Yes, on a short control: injecting
  an outcome-flipping fault makes the engine rank that step #1. `validate` itself plants each
  fault at two positions (steps 0 and 1) and counts a hit only if the planted step ranks first
  with a positive flip rate at both, so 1.00 top-1 is not a fixed-slot artifact. The negative
  control is enforced with a hard threshold. It does **not** claim discrimination among
  competing causes.
- **`tracefork bench` — does it discriminate competing causes?** Mostly: a longer tape plants a
  root cause, a downstream echo that must not be blamed as root, and a necessary-not-sufficient
  conjunction. **11/11 resolve as planted.** The sequential scenarios run with
  `shapley_rank(detect_conjunctions=True)`, and one case depends on it: the default temporal walk
  still under-credits the earlier half of a *symmetric* conjunction on a strictly sequential tape
  (pinned by a test). The opt-in mode adds a but-for check: find the step whose joining makes the
  run fail, then put each earlier step alone back to its recorded response and see whether the
  failure goes away. That measures necessity relative to the failing prefix. It is **not** a
  Shapley value (`shapley_value` stays temporal, so that half still reads 0.0), it does not credit
  interchangeable causes (in `(a OR b) AND c`, neither `a` nor `b`), it tests only one such pivot
  step, and on a stochastic agent with very few repeats it can be noisy.

tracefork has **not** been run against any external benchmark — no dataset is ever downloaded
(offline/$0 is non-negotiable). Read the numbers as: *"the instrument reliably finds a single
planted cause, and discriminates among several on one longer run (one case only with the opt-in
but-for check),"*
not as a score on real multi-agent traces.

## Scale envelope (measured)

The single-file HTML report inlines the *entire* tape as JSON — that's what makes `tracefork
report`/`tracefork serve` a $0, dependency-free, share-as-one-file workflow, and it's also a real
ceiling: nobody hits it in the quickstart above (a handful of exchanges), but a long recorded run
eventually produces a large HTML file. Reports at or above `DEFAULT_COMPRESSION_STEP_THRESHOLD`
(**50 exchanges**) are automatically gzip+base64-compressed instead of embedded as indented,
HTML-escaped JSON; `web/report.html` decodes it client-side with the standard
`DecompressionStream('gzip')` Web API — no new dependency, same "single self-contained file"
guarantee, byte-for-byte identical rendered UI either way (`generate_report`'s
`compression_step_threshold` parameter can move the line in either direction).

Measured on this repo's own scripted test fixtures (`tests/fakes.py`, a deterministic
fake Anthropic transport — not a live model), a realistic-length multi-turn conversation:

| Exchanges | Tape size (SQLite) | Report, uncompressed | Report, compressed (default) | Ratio |
|---:|---:|---:|---:|---:|
| 10 (below the 50-exchange default threshold — shown for comparison only) | 44 KiB | 115 KiB | *not applied by default* | — |
| 50 | 240 KiB | 980 KiB | 89 KiB | 11.0x |
| 100 | 696 KiB | 3.5 MiB | 482 KiB | 7.5x |
| 250 | 3.4 MiB | 21.3 MiB | 3.2 MiB | 6.7x |
| 400 | 8.1 MiB | 54.4 MiB | 8.2 MiB | 6.6x |

The compression ratio itself is content-dependent (repetitive tool output compresses better than
high-entropy content like already-compressed binaries or random identifiers) — read these as *"a
400-exchange run went from ~54 MB to ~8 MB, a real difference for a file meant to be opened by
double-clicking it,"* not as a universal constant. Regenerate the table yourself: `uv run pytest
tests/test_report.py -k gzip -v` exercises the same code path the numbers above came from.

## Related work and scope

**tracefork's 1.00 top-1 is measured on self-injected, known-root-cause faults — not a score on
a public benchmark**, and shouldn't be read as one. The field has an actual public benchmark for
this exact task: [**Who&When**](https://arxiv.org/abs/2505.00212) (Zhang et al., ICML 2025
Spotlight) — 184 annotated real multi-agent failure logs with the ground-truth failing agent and
step hand-labeled, MIT-licensed. On it, the best reported *step-level* failure-attribution
accuracy is **~14.2%**, against real (unlabeled-until-annotation, opaque-cause) multi-agent
transcripts a method never gets to intervene on. tracefork's 1.00 top-1 is a different, easier
question, asked a different way: given a tape it can *re-execute* and a fault it *planted itself*
with a known ground-truth root cause, does perturb-and-rerun correctly rank that root cause #1?
Both numbers are honest; they are not comparable, because the underlying task isn't the same —
Who&When's methods judge a frozen log post hoc, tracefork's blame engine forks and re-runs a live
agent.

That gap between post-hoc log judging and interventional (fork-and-rerun) attribution is exactly
where the field has been moving independently of this project: two mid-2026 papers reach the same
core thesis tracefork is built on — that causal responsibility for an agent failure is better
answered by *intervention* than by reading a transcript.
[**CausalFlow**](https://arxiv.org/abs/2605.25338) computes step-level Causal Responsibility
Scores via counterfactual intervention on execution traces;
[**Causal Agent Replay**](https://arxiv.org/abs/2606.08275) models an agent run as a structural
causal model and measures the outcome-distribution shift from a `do`-operation on one step,
explicitly benchmarking against Who&When's ~14% step-level SOTA. Neither is affiliated with this
project — they're independent confirmation that fork-and-rerun is the right shape for this
problem, arrived at from the research side while tracefork was built from the tooling side.
tracefork's contribution isn't the thesis; it's a **hash-verified, bit-exact, $0 replay substrate**
that checks every request against the recording before the intervention runs — see
[How it works](#how-it-works).

For interop rather than comparison: tracefork's OTel export (`interop.py`, `tracefork export
--otel`) targets the
[**OpenTelemetry GenAI semantic conventions**](https://opentelemetry.io/docs/specs/semconv/gen-ai/)
(`gen_ai.*` spans/attributes) as the vendor-neutral wire format for handing a recorded run to
other observability tooling — not a research citation, but the interop target these `gen_ai.*`
span names are chosen to match.

### Compared with other replay tools

One three-call offline scenario was run on 2026-12-27 through tracefork,
[AgentReplay](https://github.com/gadda00/agentreplay) 0.1.0 and
[agent-replay](https://github.com/clay-good/agent-replay) 0.2.0. All three record the run and
show where a changed prompt departs from it. tracefork also rejected an edited stored response
on load and ranked steps by flip rate with intervals; it cannot detect an edit to the final
response once the hashes are recomputed, unless you kept the digest. AgentReplay ignores fresh
timestamps by default, and agent-replay never has to re-execute the agent. Versions, outputs
and limits are in the
[full comparison](https://github.com/pratik916/tracefork/blob/main/docs/comparison.md).

## Integrations & advanced features

Each is opt-in and documented in its module docstring (and, where noted, a dedicated doc):

- **Framework adapters** — LangChain/LangGraph (incl. tape-backed LangGraph time-travel),
  OpenAI Agents SDK, CrewAI, AutoGen, Google ADK, Pydantic AI. Each keeps the byte seam at the httpx
  transport and uses the framework layer only for step structure.
  Google ADK: `bind` covers a `Runner`, `App`, `Workflow` or agent with everything it holds,
  including chat-completions `ApigeeLlm`, and raises if google-genai would send around httpx. In
  replay it also raises when a model cannot be bound. Live (websocket) calls are not covered.
  CrewAI: `bind` captures litellm's OpenAI and Azure paths only, so use
  `LLM(model=..., is_litellm=True)`. Until `teardown`, a replay refuses recognised model-API
  requests that go around them (native providers, other litellm providers). That is a check on the
  URL path, not a sandbox: see `adapters/crewai.py` for what it cannot stop.
- **Providers** — OpenAI, Gemini, and AWS Bedrock (a second, parallel botocore seam with SigV4
  canonicalization and a standalone event-stream codec). The Bedrock seam replays the recorded
  status, content type and error type, so botocore raises the same exception on replay.
- **Localhost proxy** (`proxy.py`) — a base-URL record/replay proxy for non-Python clients
  (curl, Node, Go). Replay matches method and path as well as the body, where the tape recorded
  them (format v9 on; `proxy replay` says how many exchanges did not). The host is never
  compared, and the query string is not checked under the default matcher, because it is never
  stored; `--matcher gemini` or `redacting` checks it. `proxy record` appends each exchange to the
  tape as it completes and saves on SIGINT or SIGTERM, so a killed proxy loses only what was in
  flight. If the tape file is changed by someone else meanwhile, it is left alone and the recording
  goes to a new file beside it. The proxy answers only a loopback `Host` (`localhost`,
  `127.0.0.1`, `[::1]`); `--allow-host NAME` adds another, e.g. `host.docker.internal`.
- **Redaction** (`redact.py`) — opt-in secret/PII scrubbing; metadata redaction stays
  bit-exact-replayable, content redaction is marked forensic-only. Request URLs are stored
  without userinfo, query or fragment. A tape never stores redactor rules: the CLI tries
  `safe_defaults()`, and `--matcher tracefork.redact:safe_defaults` (or your own
  `module:function`) names the redactor explicitly, with the same environment. `fork`,
  `coalition-fork` and click-to-fork save new exchanges, so they never assume one:
  the CLI needs `--matcher`, and click-to-fork answers 409. A content-redacted tape is
  never reported as a passing replay. An AWS event stream that does not fully decode is
  stored as `REDACTED`. **Limits:** filters see one stored body at a time, so a secret split
  across several streaming delta events is **not** caught (streamed model output usually
  splits a long key this way). Redacted tapes carry a marker. A tape with no
  recorded matcher name (older tapes and bare in-process transports) is treated as redacted
  only if it shows the `REDACTED` placeholder. That can also refuse a plain tape that
  mentions the word, until `--matcher` names a redactor, and an old redacted tape where
  nothing happened to be replaced forks as unredacted.
- **OTel / OpenInference interop** (`interop.py`) — export a run as a `gen_ai.*` trace or
  OpenInference dataset; ingest an external trace's step structure (blame-by-re-execution, not
  bit-exact replay). The provider is read per exchange (and per span on ingest); `--provider`
  overrides it.
- **Trust receipt** (`tracefork receipt`) — an in-toto-shaped, JSON-safe evidence document +
  Shields.io badge, with absent evidence marked explicitly rather than defaulted to "verified."
- **Prune / retention** (`tracefork prune`) — soft-archive-only tape retention (never a hard
  delete; tapes that belong to a session are skipped and listed).
- **Plugin API** — a `Registry` + entry-point loader for custom matchers/oracles/providers/
  serializers/adapters; nothing loads without explicit opt-in (for the CLI, naming entry points
  in `TRACEFORK_ALLOW_PLUGINS`). See
  [`docs/plugin-api.md`](https://github.com/pratik916/tracefork/blob/main/docs/plugin-api.md).

- **Production recording (experimental)** — `tracefork.production` is an opt-in wrapper that
  fails open: sampled, redacted before disk, spooled locally and exported in the background.
  There is no hosted backend. See
  [`docs/production-sdk-contract.md`](https://github.com/pratik916/tracefork/blob/main/docs/production-sdk-contract.md).

## Layout

```
src/tracefork/        transport, tape, nondet, recorder, replay, matcher, redact, fork, store,
                      blame, faults, validate, competing_faults, bench, report, server,
                      certificate, coverage, checkpoint, bundle, fsck, diff, receipt,
                      release_receipt, ci_calibration, tournament, interop, observability,
                      proxy, bedrock_transport, eventstream, boundary_guard, plugins,
                      session_* (ops, replay, cost, chaos), cross_tape_blame, locate, query,
                      joint_blame (two-tape prototype), joint_validate,
                      production (experimental fail-open recorder),
                      cli, adapters/, providers/ (and more -- see the directory)
src/tracefork_spike/  the original bit-exact record/replay spike
web/report.html       the single-file UI: Timeline rail, Exchange Detail panel, and a
                      tabbed Blame/Forks/Cost analysis rail (both rails collapsible);
                      web/runs.html and web/session_report.html are the runs index / session report
examples/             demo_report.py (produces the report above), record_your_agent.py,
                      plugin_example/
docs/                 stability, plugin API, packaging decisions, session design spike and
                      cross-tape blame spec, production SDK contract, release receipts
tests/                3406 offline tests ($0, no key)
experiments/          committed reference reports for the regression gates
```

## Testing

```bash
uv run pytest -q                       # all 3406 offline tests
uv run tracefork validate --check      # regression-gate vs committed report
uv run tracefork replay --check experiments/replay_fixtures  # replay-corpus gate
uv run tracefork bench                 # competing-cause discrimination
```

## Stability

tracefork follows [Semantic Versioning](https://semver.org/); [`docs/stability.md`](https://github.com/pratik916/tracefork/blob/main/docs/stability.md)
defines exactly what that covers — the `tracefork.__all__` Python API, the CLI contract, the
tape on-disk format's backward-compatibility promise, the supported Python versions, and the
deprecation procedure — and what it explicitly doesn't (direct `tracefork.<submodule>` imports,
human-readable stdout formatting, the test-scaffolding modules).

**Release receipt.** The 1.0.0 release proves itself the same way the tool proves everything
else: [`docs/release_receipts/1.0.0.json`](https://github.com/pratik916/tracefork/blob/main/docs/release_receipts/1.0.0.json)
is `tracefork release-receipt 1.0.0`'s own content-addressed evidence document, optionally
HMAC-signed (the `receipt.py` trust-receipt idiom applied at the repo/release level — see
Integrations below),
generated by re-running the real gates, not by hand: the full offline suite (1,641 collected at that release, 0
failures), a fresh $0 replay-fixture-corpus check (2/2 fixtures bit-exact and digest-matched),
`validate` (1.00 top-1 precision, 0.00 negative-control flip rate), `bench` (10/11 planted
causes resolved at that release; that one limitation has since been closed by the opt-in
check under Validation scope above), and a 144-cell
Monte Carlo CI-coverage calibration sweep (`ci_calibration.py`) against `blame.py`'s real
Wilson/Jeffreys/Clopper-Pearson/Agresti-Coull backends. Published honestly rather than
green-washed: 126/144 calibration cells clear their tolerance band, and the 18 that don't are
every one of them at small trial counts (`n=5/10/20/50`) — 6 at `true_p` 0.05/0.95
(`n=10/20/50`) and 12 at `true_p` 0.1/0.3/0.7/0.9 (`n=5/10`) — where Wilson/Jeffreys/Agresti-Coull are documented to
run slightly under nominal coverage — a known property of those unmodified statistical
backends, not a regression — so the receipt's own
`calibration.all_within_tolerance` is `false` and `release-receipt`'s exit code is 1. Unsigned
(no `TRACEFORK_RELEASE_SIGNING_KEY` was set for this run) — an honest absent marker rather than
a fabricated signature.

## Contributing

Contributions welcome — see [`CONTRIBUTING.md`](https://github.com/pratik916/tracefork/blob/main/CONTRIBUTING.md) for dev setup, the invariants
a PR must respect, and commit/PR conventions. The whole dev loop is offline and $0. Please also
read the [Code of Conduct](https://github.com/pratik916/tracefork/blob/main/CODE_OF_CONDUCT.md).

## Security

See [`SECURITY.md`](https://github.com/pratik916/tracefork/blob/main/SECURITY.md). In short: tapes are a versioned zstd +
content-addressed binary envelope with a JSON header (never pickle, so loading one can't
execute code), and `tracefork serve` binds to 127.0.0.1 only
and refuses foreign `Host` and cross-origin `POST` requests.

## License

MIT — see [`LICENSE`](https://github.com/pratik916/tracefork/blob/main/LICENSE).
