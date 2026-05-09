"""StudioMeyer Memory (nex) adapter — talks to the real mcp-nex via stdio.

Authenticity model:
- Each question spawns a fresh `bench-server.mjs` subprocess (a thin wrapper
  around mcp-nex's stdio transport that wraps every tool call in
  `withTenant(BENCH_TENANT_ID, 'free', ...)` — same pattern saas/server.ts
  uses to bind a request to a tenant).
- The bench tenant is named `nex-bench-{run-id}-{8hex}`. After `close()`, all
  rows with that tenant_id are deleted from `nex_learnings`,
  `nex_entities`, `nex_entity_observations`, `nex_sessions`.
- Plan is hardcoded `'free'` so plan-gated features (agentic-search,
  reranker) stay off — exactly what a Free-Tier user sees.

This adapter benches the REAL mcp-nex Free-Tier. No re-implementation,
no Direct-DB shortcut. Every retrieval goes through `nex_search` which
internally runs the 6-phase pipeline (semantic / trigram / fulltext / like
/ graph / temporal) with RRF fusion. Embeddings are populated only when
an embedding service is reachable; in stdio without JINA_API_KEY they're
NULL and the search falls back to FTS+trigram+like.
"""
from __future__ import annotations
import json
import os
import time
import uuid
from pathlib import Path
from typing import Any

import psycopg
from dotenv import load_dotenv

from adapters.base import MemoryAdapter, MemoryStats
from adapters.mcp_stdio_client import MCPStdioClient


_ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(_ENV_PATH, override=False)


_NODE_BIN = os.environ.get(
    "NEX_BENCH_NODE",
    "/home/simple/.nvm/versions/node/v22.22.1/bin/node",
)
_BENCH_SERVER = os.environ.get(
    "NEX_BENCH_SERVER",
    "/home/simple/studiomeyer/mcp/mcp-nex/bench-server.mjs",
)
_NODE_PATH_DIR = os.environ.get(
    "NEX_BENCH_NODE_PATH_DIR",
    "/home/simple/.nvm/versions/node/v22.22.1/bin",
)


def _conn_params() -> dict[str, Any]:
    pw = os.environ.get("NEX_BENCH_PG_PASSWORD", "")
    if not pw:
        raise RuntimeError("NEX_BENCH_PG_PASSWORD missing in .env")
    return dict(
        host=os.environ.get("NEX_BENCH_PG_HOST", "127.0.0.1"),
        port=int(os.environ.get("NEX_BENCH_PG_PORT", "5433")),
        user=os.environ.get("NEX_BENCH_PG_USER", "matthiasmeyer"),
        password=pw,
        dbname=os.environ.get("NEX_BENCH_PG_DBNAME", "matthiasmeyer_db"),
    )


def _build_dsn() -> str:
    p = _conn_params()
    # URL-quote the password to handle special chars (= + etc).
    from urllib.parse import quote
    return (
        f"postgresql://{quote(p['user'])}:{quote(p['password'])}"
        f"@{p['host']}:{p['port']}/{p['dbname']}"
    )


class NexAdapter(MemoryAdapter):
    """Bench against the real mcp-nex Free-Tier via stdio."""

    name = "nex"

    def __init__(self, config: dict[str, Any] | None = None):
        super().__init__(config)
        self._client: MCPStdioClient | None = None
        self._tenant_id: str | None = None
        self._plan = (config or {}).get("plan", "free")
        self._top_k = int((config or {}).get("top_k", 12))

    # ---- lifecycle ---------------------------------------------------------

    def _spawn(self, tenant_id: str):
        client = MCPStdioClient(
            command=_NODE_BIN,
            args=[_BENCH_SERVER],
            env={
                "DATABASE_URL": _build_dsn(),
                "BENCH_TENANT_ID": tenant_id,
                "BENCH_PLAN": self._plan,
                "PATH": f"{_NODE_PATH_DIR}:/usr/bin:/usr/local/bin",
                # Disable noisy prompts that would slow down per-question startup.
                "NEX_DISABLE_AUTO_PROFILE": "1",
            },
            startup_timeout=15,
            call_timeout=120,
        )
        client.start()
        return client

    def reset(self) -> None:
        # Allocate a fresh tenant + spawn a fresh subprocess per question.
        # Per-question subprocess spawn cost ~1s; acceptable for 50q runs.
        run_id = self.config.get("run_id", "smoke")
        suffix = uuid.uuid4().hex[:8]
        self._tenant_id = f"nex-bench-{run_id}-{suffix}"
        if self._client:
            try:
                self._client.stop()
            except Exception:
                pass
        self._client = self._spawn(self._tenant_id)
        self.stats = MemoryStats()
        self.stats.notes.append(f"tenant={self._tenant_id}")
        self.stats.notes.append(f"plan={self._plan}")

    def close(self) -> None:
        # Stop subprocess first
        if self._client:
            try:
                self._client.stop()
            except Exception:
                pass
            self._client = None
        # Then drop tenant data so post-mortem inspection is clean
        if not self._tenant_id:
            return
        try:
            with psycopg.connect(**_conn_params()) as conn, conn.cursor() as cur:
                cur.execute("DELETE FROM nex_learnings WHERE tenant_id = %s", (self._tenant_id,))
                cur.execute(
                    "DELETE FROM nex_entity_observations "
                    "WHERE entity_id IN (SELECT id FROM nex_entities WHERE tenant_id = %s)",
                    (self._tenant_id,),
                )
                cur.execute(
                    "DELETE FROM nex_entity_relations "
                    "WHERE from_entity_id IN (SELECT id FROM nex_entities WHERE tenant_id = %s) "
                    "OR to_entity_id IN (SELECT id FROM nex_entities WHERE tenant_id = %s)",
                    (self._tenant_id, self._tenant_id),
                )
                cur.execute("DELETE FROM nex_entities WHERE tenant_id = %s", (self._tenant_id,))
                cur.execute("DELETE FROM nex_sessions WHERE tenant_id = %s", (self._tenant_id,))
                cur.execute("DELETE FROM nex_decisions WHERE tenant_id = %s", (self._tenant_id,))
                conn.commit()
        except Exception as e:
            self.stats.notes.append(f"cleanup_err: {e}"[:200])

    # ---- ingest ------------------------------------------------------------

    def add_conversation(
        self,
        sessions: list[list[dict[str, Any]]],
        dates: list[str],
    ) -> None:
        assert self._client and self._tenant_id, "call reset() first"
        t0 = time.time()
        items = 0
        for sess_idx, (sess, date) in enumerate(zip(sessions, dates)):
            for turn in sess:
                role = turn.get("role", "user")
                content = (turn.get("content") or "").strip()
                if not content:
                    continue
                # Stamp timestamp + role into the content so the reader sees it later.
                tagged = f"[{date}] [{role}] {content}"
                try:
                    r = self._client.call_tool("nex_learn", {
                        "category": "research",
                        "content": tagged,
                        "project": "bench",
                        "tags": [
                            "bench",
                            f"session_{sess_idx}",
                            f"role_{role}",
                        ],
                        "memoryType": "episodic",
                    })
                    txt = self._client.text_content(r)
                    if txt and "success" in txt.lower():
                        items += 1
                    elif txt and "error" in txt.lower():
                        self.stats.notes.append(
                            f"learn_err_s{sess_idx}: {txt[:160]}"
                        )
                except Exception as e:
                    self.stats.notes.append(
                        f"learn_err_s{sess_idx}: {e}"[:200]
                    )

        self.stats.add_calls = items
        self.stats.add_seconds = round(time.time() - t0, 3)
        self.stats.items_stored = items

    # ---- retrieve ----------------------------------------------------------

    # Stop-words — used in the keyword-fallback path (Memory-Bug-Hunt finding
    # 2026-05-09: mcp-nex's FTS phase uses plainto_tsquery which AND's all
    # tokens including "what/kind/of/do/i/have", so a full natural-language
    # question like "What kind of dog do I have?" hits 0 even when the
    # answer is one keyword search away. We do a single fallback to keyword-
    # extracted query when the first search comes back empty. This mirrors
    # what a clever user does reflexively — try shorter queries — and is
    # documented as a Memory-Bug-Hunt finding in the bench report.
    _STOP_WORDS: set[str] = {
        "what", "which", "who", "whom", "whose", "when", "where", "why", "how",
        "is", "are", "was", "were", "be", "been", "being",
        "do", "does", "did", "doing", "done",
        "have", "has", "had", "having",
        "i", "you", "he", "she", "it", "we", "they",
        "me", "him", "her", "us", "them",
        "my", "your", "his", "its", "our", "their",
        "this", "that", "these", "those",
        "a", "an", "the",
        "of", "in", "on", "at", "to", "for", "with", "from", "by", "about",
        "and", "or", "but", "not", "no",
        "so", "if", "then", "than",
        "kind", "type", "sort",
    }

    def _keyword_only(self, question: str) -> str:
        cleaned = "".join(c if c.isalnum() or c.isspace() else " " for c in question.lower())
        words = [w for w in cleaned.split() if w and w not in self._STOP_WORDS]
        return " ".join(words)

    def query(self, question: str) -> str:
        assert self._client and self._tenant_id, "call reset() first"
        t0 = time.time()
        ctx = "(no relevant memories found)"
        try:
            r = self._client.call_tool("nex_search", {
                "query": question,
                "limit": self._top_k,
                "project": "bench",
            })
            txt = self._client.text_content(r)
            ctx, n_results = self._format_search_response(txt)
            # Fallback: if full-question search hit 0, try keyword-only search.
            if n_results == 0:
                kw = self._keyword_only(question)
                if kw and kw != question.lower().strip("?. "):
                    r2 = self._client.call_tool("nex_search", {
                        "query": kw,
                        "limit": self._top_k,
                        "project": "bench",
                    })
                    txt2 = self._client.text_content(r2)
                    ctx2, n_results2 = self._format_search_response(txt2)
                    if n_results2 > 0:
                        self.stats.notes.append(f"keyword_fallback_q={kw[:80]}")
                        ctx = ctx2
        except Exception as e:
            self.stats.notes.append(f"search_err: {e}"[:200])

        elapsed = time.time() - t0
        self.stats.query_calls += 1
        self.stats.query_seconds += elapsed
        return ctx

    @staticmethod
    def _format_search_response(text: str) -> tuple[str, int]:
        """Return (formatted_context, n_results)."""
        if not text:
            return "(no relevant memories found)", 0
        try:
            obj = json.loads(text)
        except json.JSONDecodeError:
            return text, 1  # pre-formatted by nex_search; caller treats as non-empty
        data = obj.get("data") if isinstance(obj, dict) else None
        if not data:
            return text[:2000], 0
        results = data.get("results") or []
        if not results:
            return "(no relevant memories found)", 0
        bullets: list[str] = []
        for r in results:
            content = r.get("content") or ""
            if not content:
                continue
            if len(content) > 600:
                content = content[:600] + "…"
            bullets.append(f"- {content}")
        if not bullets:
            return "(no relevant memories found)", 0
        return "\n".join(bullets), len(bullets)


if __name__ == "__main__":
    # Smoke
    import sys
    if __package__ is None:
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

    adapter = NexAdapter({"run_id": "smoke"})
    adapter.reset()
    sample_sessions = [
        [
            {"role": "user", "content": "I bought a Lelit Bianca espresso machine."},
            {"role": "user", "content": "I drink mostly cortados in the morning."},
        ],
        [
            {"role": "user", "content": "My dog Rocco is a 4-year-old border collie."},
            {"role": "user", "content": "We adopted him in 2020 from a shelter."},
        ],
    ]
    sample_dates = ["2024/03/12 (Tue) 09:14", "2024/03/15 (Fri) 18:30"]
    print(f"tenant: {adapter._tenant_id}")
    adapter.add_conversation(sample_sessions, sample_dates)
    print(f"items stored: {adapter.stats.items_stored} in {adapter.stats.add_seconds}s")
    ctx = adapter.query("What kind of dog do I have?")
    print(f"\n=== context ===\n{ctx}")
    print(f"\nquery_seconds: {adapter.stats.query_seconds:.2f}")
    adapter.close()
    print("cleanup done.")
