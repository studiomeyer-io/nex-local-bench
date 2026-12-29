# nex-local-bench

> Reproducible LongMemEval evaluation harness for **local LLM readers** against multiple memory systems. Public benchmark with full scripts, configs, seeds.

## What and Why

The memory-backed-LLM space has a credibility problem in May 2026. Mem0 published 49% LongMemEval in 2025, then 93.4% in April 2026 with a "token-efficient algorithm" on a variant called LongMemEval-S* that nobody else can replicate. MemPalace claimed 96.6% in a non-peer-reviewed paper. OMEGA hit 95.4% in marketing but 76.8% in their own bench-report. Peer-reviewed reproducible numbers cluster around 65-85%.

There is a second gap: every published score uses a cloud reader (GPT-4o, Gemini, Claude). Even systems that brand themselves "local-first" use cloud readers for their numbers. Nobody has published clean local-reader numbers.

`nex-local-bench` answers both. Open-source eval harness with reproducible scripts. Local LLM readers (Qwen 3 + Llama 3.1) against four memory systems (Mem0 self-hosted, Graphiti, Letta, StudioMeyer Memory). LongMemEval-Oracle 50q as pre-flight, LongMemEval-S 500q as full run.

## Memory Systems Benchmarked

| System | License | Backend | Self-Host Setup |
|---|---|---|---|
| Mem0 | Apache 2.0 | Vector + optional Graph | `pip install mem0ai` |
| Graphiti | Apache 2.0 | Temporal Knowledge Graph + Neo4j | Docker (Neo4j) + `pip install graphiti-core` |
| Letta | Apache 2.0 | Hierarchical Memory + Filesystem | `pip install letta-client` |
| StudioMeyer Memory (Nex) | Closed (own product) | Bi-Temporal Knowledge Graph + 6-phase RRF search | Local stdio MCP via `mcp-nex` source |

## Reader Models

| Model | Tag | Size | Role |
|---|---|---|---|
| Qwen 3 8B | `qwen3:8b` | 5.2 GB | Default smoke reader |
| Llama 3.1 8B | `llama3.1:8b` | 4.9 GB | LongMemEval paper-comparable baseline |
| Qwen 3 14B | `qwen3:14b` | 9.3 GB | Sweet-spot for quality |

All Q4_K_M quantization (Ollama default). Inference via Ollama HTTP API on `127.0.0.1:11434`.

## Authenticity model

Every memory adapter calls the **real product**, not a re-implementation:

- **StudioMeyer Memory** spawns a thin `bench-server.mjs` wrapper around mcp-nex's stdio
  transport. The wrapper imports the real `handleToolCall` + `withTenant`
  exports and binds every tool call to a fresh per-question tenant
  (`nex-bench-{run_id}-{8hex}`) at plan tier `'free'` — exactly the same
  wrapper pattern that mcp-nex's SaaS server uses to bind a request to
  an authenticated tenant. Plan-gated features (agentic search, reranker)
  stay off. After each question, all rows with the bench tenant_id are
  deleted from `nex_learnings`, `nex_entities`, `nex_entity_observations`,
  `nex_entity_relations`, `nex_sessions`, `nex_decisions`.
- **Mem0/Graphiti/Letta** use their published SDKs/CLIs against the same
  Ollama endpoint for LLM + embeddings (no managed cloud).

The adapter for StudioMeyer Memory needs the mcp-nex source to be locally available. Set
`MCP_NEX_DIST` in `.env` to point at `dist/` (defaults to
`/home/simple/studiomeyer/mcp/mcp-nex/dist` for the in-house dev setup).

## Repo Layout

```
nex-local-bench/
├── README.md
├── REPRODUCE.md
├── LICENSE                 # MIT
├── adapters/
│   ├── base.py             # MemoryAdapter interface
│   ├── nex_adapter.py
│   ├── mem0_adapter.py
│   ├── graphiti_adapter.py
│   └── letta_adapter.py
├── readers/
│   └── ollama_reader.py    # generic Ollama HTTP wrapper
├── judges/
│   ├── claude_judge.py     # Claude via Claude Code CLI subprocess
│   └── llama_judge.py      # local Llama via Ollama
├── eval/
│   ├── sample_oracle.py    # extract stratified 50q subset
│   ├── run_oracle.py       # main eval harness
│   └── analyze.py          # JSONL → score table
├── data/                   # gitignored, populated by scripts/setup.sh
├── results/                # gitignored, contains JSONL run outputs
├── docs/
│   ├── methodology.md
│   ├── known_caveats.md
│   └── per_system_setup.md
└── scripts/
    ├── setup.sh
    └── bench.sh
```

## Quick Start

```bash
# 1. Verify Ollama running
curl -fsS http://127.0.0.1:11434/api/version
ollama list

# 2. Setup venv + dataset
bash scripts/setup.sh

# 3. Sample 50q stratified subset
python eval/sample_oracle.py

# 4. Smoke run (5q, single system, single reader)
python eval/run_oracle.py --system nex --reader qwen3:8b --limit 5

# 5. Full pre-flight (50q × 4 systems × 3 readers)
bash scripts/bench.sh
```

## Status

Built in 2026-05-09. First reproducible Free-Tier numbers in.

- [x] Ollama + 3 reader models on Dev2 CPU + nomic-embed-text
- [x] LongMemEval Oracle 500q downloaded, 50q stratified subset (seed `20260509`)
- [x] Eval harness + analyze + inspect_failures
- [x] **StudioMeyer Memory (Free-Tier via mcp-nex stdio)** — 50q pre-flight done
- [ ] Mem0 / Graphiti / Letta — adapters present, real runs pending
- [ ] Public release on `studiomeyer-io/nex-local-bench`

## First numbers (50q stratified Oracle, qwen3:8b reader, Claude Haiku judge)

| System (tier) | Reader | n | Correct | Partial | Wrong | Score | +Partial | Avg s/q |
|---|---|---|---|---|---|---|---|---|
| StudioMeyer Memory (Free) | qwen3:8b | 50 | 25 | 6 | 19 | **50.0%** | **56.0%** | 35.2 |

Per-category breakdown:

| Category | n | Correct | Partial | Wrong | Score |
|---|---|---|---|---|---|
| single-session-user | 7 | 5 | 1 | 1 | **71.4%** |
| multi-session | 13 | 9 | 0 | 4 | **69.2%** |
| knowledge-update | 8 | 4 | 0 | 4 | 50.0% |
| temporal-reasoning | 13 | 5 | 1 | 7 | 38.5% |
| single-session-assistant | 6 | 2 | 2 | 2 | 33.3% |
| single-session-preference | 3 | 0 | 2 | 1 | 0.0% |

Anchor (LongMemEval paper, **cloud reader, no memory system**):
- GPT-4o full-context: 63.8%
- GPT-4o-mini full-context: 55.4%
- GPT-4o Oracle ceiling (paper): 82.4%

So local-CPU qwen3:8b + Free-Tier StudioMeyer Memory hits **56% with partial** — competitive
with GPT-4o-mini full-context (no memory) on a CPU-only setup. Pre-Flight is 50
questions; the 95% confidence interval at this n is roughly ±13pp.

Top failure mode: **16% retrieval miss** — 8 of 50 questions where memory had
10-36 items but the reader said "I don't know". Free-Tier's stdio path runs
without an external embedding service, so semantic retrieval is off and the
search falls back to FTS + trigram + LIKE; substring mismatches between the
question wording ("20%") and memory wording ("20 of the leadership positions")
cause misses. Pro/Team tier with embeddings + reranker should close most of
these — that comparison is wave 2.

## License

MIT. See LICENSE.

## Citation

If you use this harness, please cite the original LongMemEval paper (Wu et al., ICLR 2025) and link back to this repository.
