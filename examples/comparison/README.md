# Comparison scenario

A three-call refund agent against a scripted model on loopback, run through tracefork,
[AgentReplay](https://github.com/gadda00/agentreplay) and
[agent-replay](https://github.com/clay-good/agent-replay). The findings are in
[`docs/comparison.md`](../../docs/comparison.md); `results/` is the unedited output of `run.sh`.

```bash
bash examples/comparison/run.sh
```

`run.sh` needs git, uv and a Docker daemon. It runs third-party code, so point it at a
throwaway one. The run recorded here used a separate Colima VM with no host mounts:

```bash
export COLIMA_HOME=$(mktemp -d /tmp/cv.XXXX) DOCKER_CONFIG=$(mktemp -d /tmp/cvd.XXXX)
colima start x --activate=false --mount none --cpus 2 --memory 4 --disk 15 --ssh-agent=false
DOCKER_HOST=unix://$COLIMA_HOME/x/docker.sock bash examples/comparison/run.sh
colima delete x -f --data && rm -rf "$COLIMA_HOME" "$DOCKER_CONFIG"
```

The network is used only to fetch the two pinned repositories and to build the images. Each
scenario runs as an unprivileged user with `--network none` and a read-only filesystem, and
`results/network.txt` shows that outbound connections fail. No third-party source is kept
in this repository. Dates, trace ids and cassette ids in `results/` change between runs, and
Python packages other than `anthropic` are not pinned.

| File | What it is |
|---|---|
| `agent.py`, `fake_model.py` | The agent under test and the scripted model |
| `run_tracefork.py` | The tracefork cases; `tests/test_comparison_example.py` pins them |
| `run_agentreplay.py` | The same cases through AgentReplay |
| `emit_events.py`, `run_agent_replay.sh` | The producer and commands for agent-replay |
| `run.sh`, `Dockerfile.*` | Fetch, build and run |
