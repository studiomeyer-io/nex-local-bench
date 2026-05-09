# REPRODUCE.md — 5-minute quickstart

This guide walks you through running the pre-flight benchmark on your own machine.

## Prerequisites

- **Linux** (tested on Ubuntu 24.04). macOS likely works; Windows needs WSL2.
- **Python 3.10+**
- **PostgreSQL 14+** (only required for the Nex adapter; Mem0/Graphiti/Letta have their own backends)
- **Ollama** ≥ 0.23, reachable at `http://127.0.0.1:11434`
- **~25 GB free disk** for reader models + dataset + chroma store
- **~6 GB free RAM** at runtime (qwen3:8b at Q4_K_M)
- **Claude Code CLI** (optional, for the Claude judge — uses your subscription, no API key)

## 1. Clone

```bash
git clone https://github.com/studiomeyer-io/nex-local-bench.git
cd nex-local-bench
```

## 2. Setup script

```bash
bash scripts/setup.sh
```

This will:
- Verify Ollama is running
- Pull `qwen3:8b`, `qwen3:14b`, `llama3.1:8b` (about 19 GB total) and `nomic-embed-text` (135 MB)
- Clone LongMemEval to `../LongMemEval/`
- Download `longmemeval_oracle.json` (15 MB)
- Create `.venv/` and install Python deps
- Generate the stratified 50-question subset to `data/oracle_50q_stratified.json`

If Ollama is not running:
```bash
nohup ollama serve >> ~/logs/ollama.log 2>&1 & disown
```

## 3. Configure the Nex adapter (only if benching Nex)

```bash
cp .env.example .env
# Edit .env and set NEX_BENCH_PG_PASSWORD to your local Postgres password.
```

The Nex adapter creates per-question tenants prefixed with `nex-bench-` so it
will not touch any production tenant data. Tenants are dropped at the end of
each question by `adapter.close()`.

## 4. Smoke test

```bash
source .venv/bin/activate
unset ANTHROPIC_API_KEY  # use Claude Code subscription, not API key
python eval/run_oracle.py --system nex --reader qwen3:8b --limit 5
```

This runs 5 questions through the Nex adapter and Qwen 3 8B. Expected time:
~5 minutes on a CPU-only Dev2-class machine. Output goes to
`results/{run_id}/per_question.jsonl`.

## 5. Pre-flight (50 questions, single system)

```bash
python eval/run_oracle.py --system nex --reader qwen3:8b
```

Expected wall-clock on CPU: 30-60 minutes for 50 questions, depending on
memory-layer overhead. Each question makes 1 reader call + 1 judge call.

## 6. Full pre-flight (all systems × all readers)

```bash
SYSTEMS="nex mem0 graphiti letta" \
READERS="qwen3:8b qwen3:14b llama3.1:8b" \
bash scripts/bench.sh
```

**Caveats**:
- Mem0/Graphiti/Letta need extra setup (see `docs/per_system_setup.md`).
- Mem0 makes 1 LLM call per session at ingest time, so it's much slower
  than Nex (which uses raw text indexing).
- Estimated total time on Dev2 CPU: 12-18 hours overnight.

## 7. Aggregate

```bash
python eval/analyze.py results/
```

Prints a per-(system × reader) score table and writes `summary.csv` +
`per_category.json` to each run directory.

## Cost

The benchmark is designed to run at zero incremental cost:

- **Reader LLMs**: local Ollama, free
- **Memory systems**: all self-hosted OSS
- **Judge**: Claude Code CLI subscription (flat-rate, you already pay it)
- **Dataset**: public on Hugging Face
- **Hosting**: GitHub free tier

If you don't have Claude Code, swap to `--judge llama` (uses `llama3.1:8b`
locally, slower but free).

## Common issues

**"NEX_BENCH_PG_PASSWORD missing"** — copy `.env.example` to `.env` and set
the password. The Nex adapter requires Postgres auth.

**"connection failed: ... no password supplied"** — the `.env` file is not
being loaded. Make sure you're running from the repo root.

**Judge returns "wrong" with reason "judge_unparseable_output"** — the
Claude CLI returned non-JSON output. Most often a transient subscription
hiccup; re-run that question in isolation with `--start N --limit 1`.

**Reader returns empty string** — Qwen 3's "thinking mode" is consuming all
the output budget. The reader already passes `think: false` but if you see
this, increase `num_predict` or switch to `llama3.1:8b`.
