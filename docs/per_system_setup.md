# Per-system setup

Each memory system needs its own setup. Pick the ones you want to bench.

## Nex (StudioMeyer Memory) — direct DB

Already covered in `REPRODUCE.md` step 3. Requires a local Postgres reachable
at `127.0.0.1:5433` with `pg_trgm` and `pgcrypto` extensions. The bench creates
per-question tenants prefixed `nex-bench-` so it never touches a production
tenant.

If you want to bench the SaaS HTTP API instead of direct DB, see
`adapters/nex_adapter.py` for the SaaS path (commented-out — uncomment and
provide `NEX_BENCH_API_KEY`).

## Mem0 (OSS) — Ollama + Chroma

```bash
pip install mem0ai chromadb
```

The adapter uses Ollama for both LLM and embeddings, ChromaDB for vector
storage. No additional services needed. Each question gets a fresh Chroma
collection that's dropped on `close()`.

**Slow ingest warning**: Mem0 makes one LLM call per session at ingest time
to extract facts. With qwen3:8b on CPU at ~9 tok/s, this adds 30-60 seconds
per session. For 50 questions × ~1.7 sessions/q = ~85 LLM calls just for
ingest, expect 60-90 minutes.

To switch the LLM:
```bash
export MEM0_LLM_MODEL=llama3.1:8b
export MEM0_EMBEDDER_MODEL=nomic-embed-text
```

## Graphiti — Neo4j + Ollama

```bash
docker run -d --name neo4j-bench \
  -e NEO4J_AUTH=neo4j/bench-test-only \
  -p 7475:7474 -p 7688:7687 \
  neo4j:5

pip install graphiti-core
export NEO4J_URI=bolt://127.0.0.1:7688
export NEO4J_PASSWORD=bench-test-only
```

The adapter uses Ollama via the OpenAI-compatible endpoint at
`http://127.0.0.1:11434/v1`. Per-question isolation via `group_id`.

Graphiti is the slowest of the four because it does temporal-edge extraction
on every episode. Budget 2-3× the Mem0 ingest time.

## Letta — local server

```bash
pip install letta letta-client
letta server &        # starts on 0.0.0.0:8283 by default
export LETTA_BASE_URL=http://127.0.0.1:8283
```

The adapter creates a fresh agent per question, configured with Ollama as
LLM endpoint. Letta's response API combines retrieval and generation into a
single call, so the bench's `query()` returns the agent's reply directly
(rather than retrieved snippets that the local reader then synthesizes).

This is **architecturally different** from the other three adapters. We
document this asymmetry in the bench output: Letta's `reader_seconds` will
include the agent's internal LLM reasoning, not just our local reader's
inference. For apples-to-apples comparison, treat Letta scores as a
"system + reader as one unit" measurement, not an isolated retrieval score.

## OpenAI-compatible Ollama endpoint

Several adapters point to `http://127.0.0.1:11434/v1`. Ollama exposes an
OpenAI-compatible API there since 0.4. The adapters pass a placeholder
`api_key="ollama"` because the endpoint does not check it.

If you run Ollama on a different host:
```bash
export OLLAMA_BASE_URL=http://your-host:11434
```

## Smoke each adapter independently

Each adapter file has a `__main__` smoke test:

```bash
PYTHONPATH=. python adapters/nex_adapter.py
PYTHONPATH=. python adapters/mem0_adapter.py
PYTHONPATH=. python adapters/graphiti_adapter.py
PYTHONPATH=. python adapters/letta_adapter.py
```

Each ingests a 5-turn conversation about an espresso machine + a dog, then
queries "What kind of dog do I have?". A working adapter returns context
that mentions a border collie.

## Disk usage

| System | Per-question | After 50q |
|---|---|---|
| Nex | ~50 KB Postgres rows | ~2.5 MB (deleted on close) |
| Mem0 | ~5-10 MB Chroma collection | dropped each question |
| Graphiti | ~1-3 MB Neo4j nodes/edges | dropped each question |
| Letta | ~10 MB SQLite agent state | agent deleted on close |

Net long-term disk impact: zero, modulo the model files in
`~/.ollama/models/`.
