#!/usr/bin/env bash
# nex-local-bench setup — idempotent, safe to re-run.
# Steps:
#   1. Verify Ollama daemon is reachable
#   2. Pull required reader models if missing
#   3. Download LongMemEval Oracle dataset if missing
#   4. Generate stratified 50q subset
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LME_DIR="${REPO_ROOT}/../LongMemEval"
OLLAMA_HOST="${OLLAMA_HOST:-http://127.0.0.1:11434}"
MODELS=("qwen3:8b" "qwen3:14b" "llama3.1:8b")

echo "==> 1. Checking Ollama daemon at ${OLLAMA_HOST}"
if ! curl -fsS "${OLLAMA_HOST}/api/version" > /dev/null; then
  echo "ERROR: Ollama not running. Start it with: nohup ollama serve >> ~/logs/ollama.log 2>&1 & disown"
  exit 1
fi
echo "  ok: $(curl -fsS "${OLLAMA_HOST}/api/version" | python3 -c 'import json,sys; print(json.load(sys.stdin)[\"version\"])')"

echo "==> 2. Verifying reader models"
INSTALLED=$(curl -fsS "${OLLAMA_HOST}/api/tags" | python3 -c "
import json, sys
data = json.load(sys.stdin)
for m in data.get('models', []):
    print(m['name'])
")
for model in "${MODELS[@]}"; do
  if echo "$INSTALLED" | grep -q "^${model}\$"; then
    echo "  ok: ${model}"
  else
    echo "  pulling ${model}..."
    ollama pull "${model}"
  fi
done

echo "==> 3. LongMemEval dataset"
if [[ ! -d "${LME_DIR}" ]]; then
  echo "  cloning LongMemEval to ${LME_DIR}"
  git clone --depth 1 https://github.com/xiaowu0162/LongMemEval.git "${LME_DIR}"
fi
mkdir -p "${LME_DIR}/data"
ORACLE="${LME_DIR}/data/longmemeval_oracle.json"
if [[ ! -f "${ORACLE}" ]]; then
  echo "  downloading longmemeval_oracle.json..."
  wget -q --show-progress -O "${ORACLE}" \
    "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_oracle.json"
fi
echo "  oracle dataset: $(du -h "${ORACLE}" | cut -f1)"

echo "==> 4. Python venv + deps"
if [[ ! -d "${REPO_ROOT}/.venv" ]]; then
  python3 -m venv "${REPO_ROOT}/.venv"
fi
# shellcheck disable=SC1091
source "${REPO_ROOT}/.venv/bin/activate"
pip install --quiet --upgrade pip
pip install --quiet requests anthropic psycopg[binary] python-dotenv

echo "==> 5. Stratified 50q subset"
if [[ ! -f "${REPO_ROOT}/data/oracle_50q_stratified.json" ]]; then
  python "${REPO_ROOT}/eval/sample_oracle.py"
else
  echo "  already present: data/oracle_50q_stratified.json"
fi

echo "==> 6. .env file"
if [[ ! -f "${REPO_ROOT}/.env" ]]; then
  echo "  WARNING: .env missing. Copy .env.example to .env and fill in NEX_BENCH_PG_PASSWORD."
fi

echo
echo "Setup complete. Run a smoke test:"
echo "  python eval/run_oracle.py --system nex --reader qwen3:8b --limit 5"
