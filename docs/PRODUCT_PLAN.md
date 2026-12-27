# tracefork — product plan: built, to build, problems, competitors

*Status as of 2026-12-27. A working document for anyone deciding what to build next. Claims about
tracefork are checked against this repo; claims about other products are sourced and dated, and
the market moves fast, so re-verify them before relying on them externally.*

**Walkthrough video:** [`tracefork-walkthrough.mp4`](https://github.com/pratik916/tracefork/releases/download/v1.0.0/tracefork-walkthrough.mp4)
(7:14, 23 MB, subtitles in [`tracefork-walkthrough.srt`](https://github.com/pratik916/tracefork/releases/download/v1.0.0/tracefork-walkthrough.srt)), attached
to the v1.0.0 GitHub Release to keep the binary out of git history. Part 1 records
the real `tracefork serve` UI and real CLI output; Part 2 is clearly labelled mock UI for the
platform described below.

---

## 1. The goal

Grow tracefork from a local developer tool into a **"Sentry for AI agents"**: a product that
tracks agents running in production, lets teams set up and run evals on the platform, and closes
the loop from a production failure to a verified fix.

The differentiator is the existing engine. Most agent-observability tools record a trace and ask
you to read it. tracefork treats a run as a **replayable, forkable artifact**: replay it bit-exact
for $0, fork any step, and rank steps by causal blame with confidence intervals. The product
question is not "what broke?" but "what do I change to make it stop breaking, and can I prove the
fix before shipping it?"

Three pillars, built in this order:

| Pillar | What it means | tracefork's starting point |
|---|---|---|
| **Observe** | Capture production runs; cost, latency, quality; grouped issues; alerts | Capture seam, tape format, OTel `gen_ai.*` export, local report UI |
| **Evaluate** | Datasets, scorers, LLM judges, CI gates, online scoring | LLM-judge oracle with calibration and debiasing, Wilson CIs, regression gates |
| **Improve** | Failure → blame → fork-to-test → eval case → ship | Record/replay/fork/blame engine, working offline today |

---

## 2. What's built today

Everything below works offline, with no API key, and is covered by the test suite. See
`CLAUDE.md` for the per-module detail.

**Core engine**
- **Record:** captures every request/response at the Anthropic SDK's httpx transport (streaming SSE
  and JSON) into a content-addressed tape (sha256 blobs + an ordered, hash-chained event log,
  SQLite-backed, versioned zstd envelope, never pickle).
- **Nondeterminism capture:** `NondetSource` virtualizes clock, uuid, random, env and file reads so
  replays are reproducible.
- **Replay:** no network behind the transport; every request body is hash-checked against the tape.
  A negative control (`DriftingNondet`) must keep failing, so the proof isn't vacuous. Async fan-out
  completion order is recorded and re-imposed.
- **Fork:** three phases (prefix replay at $0 → injected response → fresh tail). Branches carry a
  Merkle-style `branch_digest` and form a DAG in the store.
- **Blame:** per-step flip-rate with Wilson-score CIs, a budget governor, temporal Shapley
  (necessary vs. sufficient), and coalition forks for competing causes.

**Self-validation**
- `tracefork validate`: five injected fault classes, 1.00 top-1, enforced negative control.
- `tracefork bench`: competing causes on one longer tape, 11/11 resolved, one case only through the
  opt-in but-for check (the default temporal walk misses it).
- A Monte Carlo CI-calibration harness and an LLM-judge calibration (Cohen's kappa, Rogan–Gladen
  debiasing).

**Surfaces**
- A Typer CLI with about 30 commands (`replay`, `verify`, `fork`, `blame`, `tournament`, `diff`,
  `receipt`, `export`/`ingest`, `proxy`, `bundle-*`, the `session` sub-app, and more).
- A single-file HTML report and a local FastAPI server (`serve`, bound to 127.0.0.1) with a
  timeline, exchange detail, blame/forks/cost rail, allowlisted click-to-fork, a live tail of a
  recording in progress, and a multi-run page with a corpus-blame panel.
- Interop and integrations: OTel / OpenInference export and ingest; OpenAI, Gemini and Bedrock
  provider seams; a localhost record/replay proxy for non-Python clients; adapters for LangChain,
  LangGraph, OpenAI Agents, CrewAI, AutoGen, Google ADK and Pydantic AI; redaction; trust and
  release receipts.
- Eval cases from recorded runs: versioned datasets, `eval propose` (drafts from stored blame) and
  `eval run`, a local gate with CIs and multiple-comparison correction.
- An opt-in OS sandbox for forks on the CLI and `ForkEngine` (Seatbelt, Landlock plus seccomp).

---

## 3. What needs to be built

Ordered by the build sequence in §5. Each item names what exists and what's missing.

### Observe
- **Hosted ingest + storage.** Missing entirely. Needs an OTLP-compatible ingest API, a durable
  queue, and three stores: metadata (Postgres), analytics (columnar, e.g. ClickHouse), and tape
  blobs (object storage keyed by sha256). The tape, not the flattened span, stays the unit of
  storage, or replay/fork become impossible.
- **Production SDK.** Today's `Recorder` is a library a developer wires in by hand. A production SDK
  must be fail-open, export asynchronously in batches, sample at the edge, and redact before
  anything leaves the process. Python first; TypeScript next (the proxy covers other languages in
  the meantime).
- **Grouped issues.** A Sentry-style issue model for agents: fingerprint by failing step, tool and
  error class; lifecycle (new / regressed / resolved); frequency and impact ranking. "Failures"
  include semantic ones: low eval score, guardrail block, user thumbs-down.
- **Multi-run dashboards.** Cost per run, user and outcome; latency percentiles; tool success rates.
  `cost_profile.py` covers a single tape today.
- **Alerting and drift.** SLOs on eval pass rates, rate-based alerts, detection of silent model
  updates. `corpus.py`'s z-score regression detection is a starting point.

### Improve (causal debugging in the UI)
- From any issue, one click to: replay free → see the blame ranking → fork the top step with an edited
  response. The engine and a local click-to-fork exist; the hosted, multi-tenant version doesn't.
- A **sandboxed** compute tier for replay and fork. Forking re-executes customer agent code, so it's
  remote code execution by design. `ConfinementSpec` (declared writable roots and allowed hosts)
  is not an OS sandbox. The CLI and `ForkEngine` now have an opt-in one (`sandbox.py`: Seatbelt,
  Landlock plus seccomp), which the server's click-to-fork does not use and which shares the host
  kernel. A hosted tier still needs that wired in, or gVisor/Firecracker, before untrusted code runs.

### Evaluate
- **Datasets:** versioned eval cases exist locally, and `eval propose` drafts one from a run's
  stored blame. Missing: the one-click "turn this failing run into a case" hop in the UI. That hop
  is what connects Observe to Evaluate.
- **Scorers:** heuristic, schema, tool-call assertions, LLM judge (exists as `judge.py`), human review.
- **CI gate:** `eval run` compares against a baseline with CIs and multiple-comparison correction,
  and its exit code can gate a local CI job. Missing: a hosted gate that runs on every prompt or
  model change.
- **Online evals:** score a sample of live traffic continuously (cheap heuristics on all traffic, a
  judge on a sample, user feedback).

### Platform
- Auth, organizations and projects, RBAC, SSO; per-tenant isolation, quotas and retention tiers.
- A self-hosted / VPC deployment for customers who can't send prompts to a third party.

---

## 4. Problems and risks

**Technical**
1. **The determinism boundary limits production use.** Bit-exact replay requires one process with
   time and randomness read through `NondetSource`. Real production agents read `datetime.now()`,
   spawn threads, and call tools over the network. Replay *detects* drift rather than hiding it,
   which is correct, but a production run that can't replay bit-exact loses the main
   differentiator. **Open question:** what fraction of real agent runs fit inside the boundary, and can
   tool I/O be captured at the same seam?
2. **Redaction conflicts with replay.** Content redaction breaks bit-exact replay (already flagged
   as forensic-only). Teams that can't store raw prompts get structure-only traces, with no
   replay or fork for those runs.
3. **Blame on real runs costs money.** Free replay covers the prefix; every perturbed tail is a live
   model call. Blame at k=20 across every step of a long run multiplies quickly. The budget governor
   caps it, but product pricing has to absorb it.
4. **Validation uses synthetic fixtures only.** 1.00 top-1 and 11/11 are on planted faults, not real
   traces. Nothing has been run against a public benchmark such as Who&When. That's the right
   honest framing, but customers will ask.
5. **The capture seam is centred on Anthropic.** OpenAI, Gemini and Bedrock seams exist, but
   framework adapters depend on internal attribute names that change between releases.
6. **Storage scale.** Agent traces are tens of KB to MB per run, so retention has to be tiered
   (full tapes for N days, metadata longer, sampled or failing tapes indefinitely).
7. **Test environment.** The packaging tests need uv 0.9.6 or newer (see `CONTRIBUTING.md`). Older
   versions skip them with a reason, and CI fails if they are skipped.

**Market**
- **Replay and fork are not unique** (see §6), and neither are confidence intervals on causal
  attribution: a 2026 research project reports them too. What tracefork has to defend is the
  combination: replay that checks every request's hash, forks that re-run the agent to estimate
  which step changed the outcome, and the path from a recorded run into evals.
- **Incumbents are moving into the same space.** Sentry ships Agent Tracing; LangSmith clusters
  production failures into issues and proposes fixes. "Grouped issues for agents" on its own is not
  a moat.

---

## 5. Plan — staged roadmap

Ship one complete turn of the loop, then widen it.

| Phase | Deliverable | Why this order |
|---|---|---|
| **0 · Foundation** | The offline engine: record, replay, fork, blame, validation, local UI. **Done.** | The hard part. |
| **1 · Observe** | Python SDK + hosted ingest/storage + trace viewer, cost dashboards, grouped issues | The familiar install that gets tracefork adopted |
| **2 · Causal debugging** | Replay, blame and fork from any issue, in a sandboxed compute tier | The part log-collection tools can't add without changing what they store |
| **3 · Evaluate** | Datasets, judges, CI gates; failing run → eval case in one click. The local datasets and gate exist | Becomes part of the development workflow, not just incident response |
| **4 · Close the loop** | Online evals, drift alerts, prompt/version A/B, fork-verified fixes | The dataset grows with every pass |
| **5 · Enterprise** | Self-host/VPC, hardened sandbox, SSO/RBAC, provenance receipts | Moving up-market |

**Suggested next three engineering tasks**
1. Measure the determinism boundary on real agents: instrument 3–5 representative open-source agents
   and report what fraction of runs replay bit-exact, and why the rest don't (directly addresses risk 1).
2. Define the hosted data model: tape-as-unit-of-storage plus the metadata/analytics split, with OTLP
   `gen_ai.*` ingest as the wire format. Design: [hosted data model](hosted-data-model.md).
3. Specify the production SDK contract (fail-open, async batched export, edge sampling,
   pre-send redaction), reusing `Recorder` and the transport seam.
   A contract and an experimental prototype: [`production-sdk-contract.md`](production-sdk-contract.md).

---

## 6. Competitors (as of 2026-12)

| Product | What it is | Relevance to tracefork |
|---|---|---|
| **LangSmith** (LangChain) | Tracing, evals, prompt tooling. LangSmith Engine works from production traces and recommends fixes, each with a diagnosis. Self-hosting is an add-on to the Enterprise plan. | Closest to the "issues + improve" vision. |
| **Langfuse** (acquired by ClickHouse, announced 2026-01-16) | Self-hostable tracing, evals and prompt management; MIT-licensed except its `ee/` directories. | Strong open-source incumbent for Observe. |
| **Braintrust** | Datasets, scorers, experiments, online scoring and the Loop assistant; OpenTelemetry ingest and a gateway. | Main competitor for the Evaluate pillar. |
| **Arize Phoenix / AX** | Phoenix is source-available (ELv2), self-hosted, with evaluators that can score new traces as they arrive. Arize lists production monitoring and alerting under its commercial AX. | Evals and observability. |
| **Sentry Agents** | Agent tracing inside existing app traces; conversation replay *view*, dashboards, model costs, MCP monitoring. JavaScript 11.x, Python 3.x and .NET SDKs collect prompt and response content by default. | The literal "Sentry for agents" incumbent. Its replay shows a recorded conversation; it is not a re-execution. |
| **Datadog Agent Observability, Opik, Laminar, Splunk Agent Observability (formerly Galileo, acquired by Cisco), Latitude, MLflow** | Observability and eval products with varying focus. | The wider field. |
| **Helicone** | Gateway and observability; acquired by Mintlify on 2026-03-03 and in maintenance mode. | |
| **AgentOps** | Agent monitoring SDK. Last GitHub release 2025-08-29, last push 2026-06-25. | |
| **Open-source replay/fork debuggers**: [AgentReplay](https://github.com/gadda00/agentreplay), [agent-replay](https://github.com/clay-good/agent-replay), [react-agent-debugger](https://github.com/cookiespiggy/react-agent-debugger); [Burr](https://github.com/apache/burr), a framework that can fork from persisted state | Record agent runs and replay or fork them, mostly locally. [Rewind](https://github.com/harishkotra/rewind) is described in an article as built on Burr; its repository is empty. | **Direct overlap with the core engine.** The first two were run against tracefork on one small scenario: see [`comparison.md`](comparison.md) for what each showed, including where they are simpler. |
| **Durable execution** (Temporal; LangGraph time travel) | Temporal re-runs workflow code against recorded events instead of redoing completed work. LangGraph re-executes the nodes after a checkpoint, including model calls. | Adjacent. A possible integration target, not just a competitor. |
| **Research:** CausalFlow, Causal Agent Replay (2026) | Interventional, counterfactual blame on agent traces. Causal Agent Replay also reports confidence intervals, validates on planted ground truth and publishes code. | Same thesis as tracefork's blame engine; confirms the approach and raises the bar for rigor. |

**Positioning in one sentence:** tracefork checks each request's hash and the stored blobs on
replay, and re-runs forks to estimate which step changed the outcome, with confidence intervals,
so that a recorded failure can become an eval case.

---

## 7. Ideas backlog (unprioritized)

- **Fork-verified fixes in PRs:** a CI check that re-runs the exact production failures a PR claims
  to fix, by forking their tapes, and reports before/after eval results.
- **Blame-guided dataset curation:** automatically propose eval cases from the top-blamed step of
  each high-impact issue. `eval propose` does this for one run at a time; grouping by issue is
  missing.
- **Model-upgrade simulator:** replay a corpus of production tapes, forking every LLM step onto a
  candidate model, and diff the outcomes before switching providers.
- **Chaos mode for agents:** reorder concurrent tool completions (`chaos_release_order` already
  exists) to surface race and ordering bugs.
- **Provenance for regulated industries:** signed, hash-chained trust receipts as an audit trail
  of what an agent did.
- **Temporal / durable-execution integration:** use event history as a capture source for
  multi-process agents that fall outside today's determinism boundary.
- **Multi-agent session view:** cross-tape blame and session fork boards (partly built in
  `cross_tape_blame.py` / `report_session.py`).

---

## Sources (competitor and market claims, retrieved 2026-12-27)

- [LangSmith Engine](https://docs.langchain.com/langsmith/engine) and [self-hosted LangSmith](https://docs.langchain.com/langsmith/self-hosted)
- [ClickHouse acquires Langfuse](https://clickhouse.com/blog/clickhouse-acquires-langfuse-open-source-llm-observability) and [Langfuse's licence](https://github.com/langfuse/langfuse/blob/main/LICENSE)
- [Braintrust docs](https://docs.braintrust.dev/) and [its OpenTelemetry page](https://docs.braintrust.dev/integrations/sdk-integrations/opentelemetry/send-traces-and-logs)
- [Phoenix licence](https://github.com/Arize-ai/phoenix/blob/main/LICENSE), [project evaluators](https://arize.com/docs/phoenix/evaluation/project-evaluators/overview) and [Phoenix or AX](https://arize.com/docs/phoenix/resources/frequently-asked-questions/what-is-the-difference-between-phoenix-and-arize)
- [Sentry agents](https://docs.sentry.io/product/agents/) and [their data privacy page](https://docs.sentry.io/product/agents/privacy/)
- Wider field: [Datadog](https://docs.datadoghq.com/llm_observability/), [Opik](https://github.com/comet-ml/opik), [Laminar](https://github.com/lmnr-ai/lmnr), [Splunk Agent Observability](https://www.splunk.com/en_us/products/agent-observability.html), [Latitude](https://latitude.so/), [MLflow](https://mlflow.org/docs/latest/genai/)
- [Mintlify acquires Helicone](https://www.mintlify.com/blog/mintlify-acquires-helicone)
- [AgentOps releases](https://github.com/AgentOps-AI/agentops/releases)
- Replay tools: [AgentReplay](https://github.com/gadda00/agentreplay), [agent-replay](https://github.com/clay-good/agent-replay), [react-agent-debugger](https://github.com/cookiespiggy/react-agent-debugger), [Burr state persistence](https://burr.apache.org/docs/concepts/state-persistence/), [Rewind](https://github.com/harishkotra/rewind)
- [Burr's counterfactual replay (the article describing Rewind)](https://dev.to/mech_app_ai/time-travel-debugging-for-llm-agents-burrs-counterfactual-replay-architecture-fno)
- [LangGraph time travel](https://docs.langchain.com/oss/python/langgraph/use-time-travel) and [Temporal workflows](https://docs.temporal.io/workflows)
- [CausalFlow](https://arxiv.org/abs/2605.25338), [Causal Agent Replay](https://arxiv.org/abs/2606.08275) and [its code](https://github.com/jaineet17/causal-agent-replay)
