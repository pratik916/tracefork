# tracefork next to two other record-and-replay tools

*Retrieved and run on 2026-12-27.* One small offline scenario through tracefork,
[AgentReplay](https://github.com/gadda00/agentreplay) and
[agent-replay](https://github.com/clay-good/agent-replay). The tools move quickly; check the
versions below before relying on any cell.

Each cell is marked with its evidence:

- **run**: observed in [`examples/comparison/results/`](../examples/comparison/results)
- **source** / **docs**: read in that tool's code or documentation at the pinned commit, not run
- **not run**

## How the tools were chosen

A tool had to be named in [`PRODUCT_PLAN.md`](PRODUCT_PLAN.md) section 6, have a project whose
identity could be verified, be a dedicated record, replay and fork tool, and run offline. The
two that were run are small projects. They do not represent the market, and nothing here ranks
tools.

| Name | Project checked | Licence | Version and date | Used here |
|---|---|---|---|---|
| tracefork | this repository | MIT | wheel built from commit `3b4d958` (newer than 1.0.0 on PyPI) | run |
| AgentReplay | [`gadda00/agentreplay`](https://github.com/gadda00/agentreplay) | MIT | 0.1.0, no tags, commit `ea20543`, 2026-07-13 | run |
| agent-replay | [`clay-good/agent-replay`](https://github.com/clay-good/agent-replay) | MIT | 0.2.0, no tags, commit `28cb1c0`, 2026-11-22 | run |
| Burr | [`apache/burr`](https://github.com/apache/burr) | Apache-2.0 | `apache-burr` 0.43.0, 2026-08-25 | not run: a framework, so the agent would have to be rewritten as a state machine |
| Rewind (on Burr) | [`harishkotra/rewind`](https://github.com/harishkotra/rewind) | none stated | repository is empty | not run |
| react-agent-debugger | [`cookiespiggy/react-agent-debugger`](https://github.com/cookiespiggy/react-agent-debugger) | MIT | last push 2026-09-01 | not run |
| Retrace | the repository cited earlier returns 404 | | | not run: other projects share the name and none was substituted |

**Package names that are not these projects.** Both READMEs give a registry install command
that fetches a different project: npm `agent-replay` (0.1.1) is `mttetc/agent-replay`, and
PyPI `agentreplay` (0.1.4) is `agentreplay/agentreplay`. Install the two tools above from the
pinned commits, as `run.sh` does.

## Scenario and commands

A refund agent makes three model calls against a scripted model on loopback. Step 2 answers
that the refund window is 30 days, so the agent ends with `REFUND DENIED`.

```bash
bash examples/comparison/run.sh     # needs git, uv and a Docker daemon
```

It fetches the two pinned commits, builds a Python 3.12.16 image and a Node 22.24.0 image
(base images pinned by digest, `anthropic==2.25.0` in both Python environments), and runs:

```bash
docker run --rm --network none --read-only --cap-drop ALL \
  --security-opt no-new-privileges --tmpfs /tmp:mode=1777 -e HOME=/tmp \
  -e PYTHONDONTWRITEBYTECODE=1 IMAGE COMMAND

/opt/tf/bin/python run_tracefork.py     # results/tracefork.txt
/opt/ar/bin/python run_agentreplay.py   # results/agentreplay.txt
bash run_agent_replay.sh                # results/agent-replay.txt
```

Outbound connections failed inside both images (`results/network.txt`). Full versions are in
`results/versions.txt`.

The three tools capture a run in different ways, so the scenario adapts to each:

- tracefork records the Anthropic SDK client at its HTTP transport (run).
- AgentReplay wraps a client object. It was given a client that returns plain dicts (run),
  because recording the SDK client failed with
  `TypeError: Object of type Message is not JSON serializable` on anthropic 2.25.0 (run; the
  project declares `anthropic>=0.18`).
- agent-replay does not intercept model calls. Our `emit_events.py` writes its JSONL events
  (run). It can also ingest harness streams, hooks and OpenTelemetry (docs).

## Results

| Case | tracefork | AgentReplay 0.1.0 | agent-replay 0.2.0 |
|---|---|---|---|
| Record | run: 3 exchanges | run: 3 events | run: 3 steps, from our events |
| Replay | run: bit-exact 3/3, 0 model calls | run: same answer, 0 model calls | run: prints the stored steps; does not run the agent |
| Step 2 prompt changed | run: diverges at step 2, names the changed field | run: `DivergenceError` at step 2. docs: it also has a `diff` command, not run | run: `diff` names step 2. `check --golden` **passes** when the step is an `llm_call` and **exits 1** when it is a `tool_call` |
| Only a timestamp in the prompt changed | run: diverges | run: passes. source: it normalises ISO times, UUIDs, `id` and `seed` before hashing | not run |
| Agent stops one call early | run: not bit-exact, 2/3 | run: replay reports no error; the returned answer is step 2's | not run |
| Stored response edited, hash left alone | run: load fails with `CorruptTapeError` | run: step 2 edit is not caught on load, the next request diverges; final step edit replays as `REFUND APPROVED`. `doctor` reports healthy both times | run: `show` displays the edit and `check` passes |
| Stored response edited, hashes recomputed | run: loads. Step 2 fails replay; **the final step replays bit-exact** and only a digest kept elsewhere differs | not run | not run. source: no integrity hash on stored rows to recompute |
| Fork, step 2 now says 90 days | run: `REFUND APPROVED`, 1 call replayed, 1 new | run: `REFUND APPROVED`, 1 new call. The saved fork still ends in `REFUND DENIED` and `divergences` is empty | run: `fork` copies steps and runs nothing. The documented manual workflow (re-run the agent, `record` onto the fork, `diff`) works |
| Which step caused the outcome | run: k=10, 30 model calls. Steps 2 and 3: flip rate 1.0, 95% CI [0.722, 1.000]. Step 1: 0.0, [0.000, 0.278] | run: no top-level name suggests it; source: no such feature found | run: `why` walks the causal links the producer supplied. run: the `ai-root-cause` preset asks for a provider key, so the analysis itself was **not run** |

## Where the other tools are better or simpler

**AgentReplay**

- Fresh ids, UUIDs and ISO timestamps do not cause divergence by default (run for timestamps,
  source for the rest). tracefork's default matcher reports them unless the agent reads them
  through `NondetSource` or you choose a normalising matcher (not run here).
- One set of wrappers records model calls, tool calls, HTTP, clock and random draws (source).
- A cassette is a directory of JSON and JSONL files that can be read and edited with any tool
  (run).

**agent-replay**

- It never needs to re-execute your agent, and works with any language or framework that can
  write its events (run for our events).
- It reads Claude Code, Codex CLI and Gemini CLI streams and hooks, and OpenTelemetry (docs).
- It can block tool calls with guardrail policies, and its golden-set gate ignores how the
  model words an answer (docs; the gate was run).
- Its README says directly that a fork is "a branch point, not a simulation", which is easy to
  reason about (docs, run).

## What tracefork's result does and does not show

- It checks every request's hash on replay and every stored blob's hash on load. A hash is not
  a signature: someone who rewrites a response and recomputes the hashes is caught only if the
  change alters a later request, or if you compare against a digest you kept elsewhere (run).
- Step 3 is flagged because replacing the final answer changes the answer. A step being
  "responsible" here means perturbing it flips the outcome, not that it is where the mistake
  was made.
- The replacement responses are written by hand, and the scripted model is deterministic. The
  intervals reflect the number of trials, not the variance of a real model.
- Blame and fork re-execute the agent. Against a real model each new call costs money, and the
  agent has to rebuild the same prefix.

## Limits of this test

- One three-call agent with one client type per tool. No tools, streaming, concurrency,
  framework adapters or real model.
- We wrote the scenario around tracefork's strengths as we understand them, and we know
  tracefork far better than the other two. A scenario written by their authors could look
  different.
- Only the features named above were tried. Not tried: AgentReplay's `diff` command
  (its README documents a structural diff of two cassettes, which may name the changed field) and
  `mutate` command, its CI and regression commands, framework integrations and export; agent-replay's guardrails, hooks, live capture,
  OpenTelemetry ingest and AI evaluators; tracefork's matchers, Shapley ranking and reports.
- No performance measurement. The other projects were not contacted.
