#!/usr/bin/env bash
# Run the full pre-flight: 50 questions × N systems × N readers.
# Defaults: nex × qwen3:8b only (cheapest). Override via env vars.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"
source .venv/bin/activate

SYSTEMS="${SYSTEMS:-nex}"           # space-separated: nex mem0 graphiti letta
READERS="${READERS:-qwen3:8b}"      # space-separated: qwen3:8b qwen3:14b llama3.1:8b
JUDGE="${JUDGE:-claude}"
JUDGE_MODEL="${JUDGE_MODEL:-haiku}"
LIMIT="${LIMIT:-}"
RUN_TAG="${RUN_TAG:-$(date -u +%Y-%m-%dT%H%M%SZ)}"

echo "Bench config:"
echo "  systems: ${SYSTEMS}"
echo "  readers: ${READERS}"
echo "  judge:   ${JUDGE} (${JUDGE_MODEL})"
echo "  limit:   ${LIMIT:-all}"
echo "  tag:     ${RUN_TAG}"
echo

unset ANTHROPIC_API_KEY  # subscription, not API key

for system in ${SYSTEMS}; do
  for reader in ${READERS}; do
    reader_safe="${reader//:/_}"
    run_id="${RUN_TAG}-${system}-${reader_safe}"
    echo "=== ${run_id} ==="
    args=(--system "${system}" --reader "${reader}" --judge "${JUDGE}" --judge-model "${JUDGE_MODEL}" --run-id "${run_id}")
    if [[ -n "${LIMIT}" ]]; then
      args+=(--limit "${LIMIT}")
    fi
    python eval/run_oracle.py "${args[@]}"
    echo
  done
done

echo "All runs done. Aggregate:"
python eval/analyze.py results/
