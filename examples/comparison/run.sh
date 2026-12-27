#!/usr/bin/env bash
# Reruns the comparison in docs/comparison.md and rewrites results/.
#
# Needs git, uv and a Docker daemon you are happy to run third-party code in (see README.md).
# The network is used only to fetch the two pinned repositories and to build the images;
# every scenario runs with --network none. Only the temporary directory and the two image
# tags this script creates are removed.
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
work=$(mktemp -d)
tag="tracefork-comparison-$$"
trap 'docker image rm "$tag-py" "$tag-node" >/dev/null 2>&1 || true; rm -rf "$work"' EXIT

AGENTREPLAY_URL=https://github.com/gadda00/agentreplay.git
AGENTREPLAY_SHA=ea205434df230a7e0baea824c4546e37d66445a9
AGENT_REPLAY_URL=https://github.com/clay-good/agent-replay.git
AGENT_REPLAY_SHA=28cb1c03f1bb1b3da8b2a6b95c5bbeb67447da93

fetch() { # url sha dir
  git init -q "$3"
  git -C "$3" fetch -q --depth 1 "$1" "$2"
  git -C "$3" checkout -q FETCH_HEAD
  rm -rf "$3/.git"
}

mkdir -p "$work/ctx/scn" "$work/results"
fetch "$AGENTREPLAY_URL" "$AGENTREPLAY_SHA" "$work/ctx/agentreplay"
fetch "$AGENT_REPLAY_URL" "$AGENT_REPLAY_SHA" "$work/ctx/agent-replay"
(cd "$root" && uv build -q --wheel -o "$work/ctx/whl")
cp "$here"/*.py "$here"/run_agent_replay.sh "$work/ctx/scn/"

docker build -q -t "$tag-py" -f "$here/Dockerfile.python" "$work/ctx" >/dev/null
docker build -q -t "$tag-node" -f "$here/Dockerfile.node" "$work/ctx" >/dev/null

run() {
  docker run --rm --network none --read-only --cap-drop ALL \
    --security-opt no-new-privileges --tmpfs /tmp:mode=1777 \
    -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 "$@"
}

{
  echo "date (UTC): $(date -u +%Y-%m-%d)"
  echo "tracefork wheel built from source at commit $(git -C "$root" log -1 --format=%H -- src web pyproject.toml)"
  echo "tracefork source files with uncommitted changes: $(git -C "$root" status --porcelain -- src web pyproject.toml | wc -l | tr -d ' ')"
  echo "AgentReplay: $AGENTREPLAY_URL $AGENTREPLAY_SHA"
  echo "agent-replay: $AGENT_REPLAY_URL $AGENT_REPLAY_SHA"
  run "$tag-py" python --version
  echo "node $(run "$tag-node" node --version)"
  echo "agent-replay $(run "$tag-node" agent-replay --version)"
  for env in tf ar; do
    echo "packages in /opt/$env:"
    run "$tag-py" "/opt/$env/bin/pip" list --format=freeze 2>/dev/null |
      grep -iE "^(tracefork|agentreplay|anthropic|httpx2?|pydantic)=="
  done
} >"$work/results/versions.txt"

# Outbound connections must fail inside both images, or the run is not offline.
{
  run "$tag-py" python -c '
import socket
for target in (("1.1.1.1", 443), ("example.com", 443)):
    try:
        socket.create_connection(target, timeout=5)
    except OSError as error:
        print(f"python connect {target}: {type(error).__name__}: {error}")
    else:
        raise SystemExit(f"{target} is reachable")
'
  run "$tag-node" node -e '
const socket = require("net").connect(443, "1.1.1.1");
socket.on("connect", () => { console.log("1.1.1.1 is reachable"); process.exit(1); });
socket.on("error", (e) => { console.log(`node connect 1.1.1.1:443: ${e.code}`); process.exit(0); });
'
} >"$work/results/network.txt" 2>&1

run "$tag-py" /opt/tf/bin/python run_tracefork.py >"$work/results/tracefork.txt" 2>&1
run "$tag-py" /opt/ar/bin/python run_agentreplay.py >"$work/results/agentreplay.txt" 2>&1
run "$tag-node" bash run_agent_replay.sh >"$work/results/agent-replay.txt" 2>&1

mkdir -p "$here/results"
cp "$work"/results/*.txt "$here/results/"
echo "wrote $here/results/"
