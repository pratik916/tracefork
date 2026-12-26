#!/usr/bin/env bash
# scripts/mutation.sh — mutation-testing pass (tracefork-bge.49).
#
# Mutates the modules named in [tool.mutmut] of pyproject.toml and summarizes
# how many mutants the selected offline tests kill. Surviving mutants exit 0
# (informational); a broken tool, or a run that tests no mutant, exits
# non-zero. Offline/$0: no ANTHROPIC_API_KEY, no network beyond `uv sync`.
#
#   bash scripts/mutation.sh                                  # everything (slow)
#   bash scripts/mutation.sh --max-children 2 'tracefork.matcher.*'   # one module
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

echo "==> uv sync --extra dev --extra mutation"
uv sync --extra dev --extra mutation

# Stale results must not pass for this run's.
rm -rf mutants mutation-results.txt

echo "==> uv run mutmut run $*"
uv run mutmut run "$@"

echo "==> uv run mutmut results > mutation-results.txt"
uv run mutmut results > mutation-results.txt

echo "==> uv run mutmut export-cicd-stats"
uv run mutmut export-cicd-stats

echo "==> uv run python scripts/mutation_summary.py"
uv run python scripts/mutation_summary.py
