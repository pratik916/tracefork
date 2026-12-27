#!/usr/bin/env bash
# The scenario through agent-replay (clay-good/agent-replay). Every command prints its exit code.
set -u -o pipefail
export NO_COLOR=1 AGENT_REPLAY_DIR=/tmp/ar

c() { echo "\$ agent-replay $*"; agent-replay "$@" 2>&1; echo "rc=$?"; }
rec() {
  echo "\$ python3 emit_events.py${*:+ $*} | agent-replay record"
  python3 emit_events.py "$@" | agent-replay record | grep -E "applied|Total steps|Warnings"
  echo "rc=$?"
}

echo "version: $(agent-replay --version)"
agent-replay init --dir /tmp/ar >/dev/null

echo "## record"
rec
rec --drift
c list

echo "## replay"
c replay base --speed 0

echo "## drifted prompt, step 2 reported as llm_call"
c diff base drift --compact
c export base --format golden --output /tmp/golden.json
c check --golden /tmp/golden.json --trace drift

echo "## drifted prompt, step 2 reported as tool_call"
rec --tool-call
rec --tool-call --drift
c export base-tool --format golden --output /tmp/golden-tool.json
c check --golden /tmp/golden-tool.json --trace drift-tool

echo "## fork"
c fork base --from-step 1 --tag what-if
fork=$(agent-replay list --json --tag what-if |
  python3 -c 'import json,sys;print(json.load(sys.stdin)["items"][0]["id"])')
c show "$fork" --steps-only
echo "## the documented manual workflow: re-run the agent and record onto the fork"
rec --resume "$fork"
c diff base "$fork" --compact
c show "$fork" --steps-only

echo "## cause attribution"
c why base --step 3
c eval base --preset ai-root-cause

echo "## edit a stored response"
python3 - <<'PY'
import sqlite3

db = sqlite3.connect("/tmp/ar/traces.db")
cursor = db.execute(
    "update agent_trace_steps set output = replace(output, 'DENIED', 'APPROVED') "
    "where trace_id = 'base' and output like '%DENIED%'"
)
db.commit()
print("rows matched:", cursor.rowcount)
PY
c show base --steps-only
c check --golden /tmp/golden.json --trace base
