"""StudioMeyer Memory (nex) adapter — direct Postgres path.

We talk to matthiasmeyer_db (the local nex_* tables) using a per-question
tenant_id so we never touch the production tenant. Each question runs in a
fresh tenant `bench-{run_id}-{question_id}`. After `query()`, we keep the
tenant data for post-mortem inspection; `reset()` truncates it.

This adapter mirrors what mcp-nex's `nex_learn`, `nex_search`, and
`nex_entity_*` tools do under the hood, talking directly to Postgres.
The stack:
    - nex_learnings (full-text + trigram search via search_vector)
    - nex_entities + nex_entity_observations (knowledge graph nodes)
    - vector embeddings: SKIPPED in this baseline run (no embedding service yet)

Read path: full-text + trigram top-K from nex_learnings + entities,
formatted as context for the reader. This is the "lite" Nex retrieval path —
what the SaaS API does behind the scenes for free-tier users.
"""
from __future__ import annotations
import os
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import psycopg
from dotenv import load_dotenv

from adapters.base import MemoryAdapter, MemoryStats


_ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(_ENV_PATH, override=False)


def _conn_params() -> dict[str, Any]:
    """Read Postgres connection params from environment. Raises if password missing."""
    pw = os.environ.get("NEX_BENCH_PG_PASSWORD", "")
    if not pw:
        raise RuntimeError(
            "NEX_BENCH_PG_PASSWORD missing. Copy .env.example to .env and fill in."
        )
    return dict(
        host=os.environ.get("NEX_BENCH_PG_HOST", "127.0.0.1"),
        port=int(os.environ.get("NEX_BENCH_PG_PORT", "5433")),
        user=os.environ.get("NEX_BENCH_PG_USER", "matthiasmeyer"),
        password=pw,
        dbname=os.environ.get("NEX_BENCH_PG_DBNAME", "matthiasmeyer_db"),
    )


@contextmanager
def _connect():
    conn = psycopg.connect(**_conn_params())
    try:
        yield conn
    finally:
        conn.close()


@dataclass
class NexConfig:
    tenant_prefix: str = "nex-bench"
    top_k: int = 12
    fts_language: str = "english"  # english removes stop-words; simple does not
    trigram_threshold: float = 0.1  # default 0.3 is too strict for chat snippets


class NexAdapter(MemoryAdapter):
    """Direct-DB Nex adapter with per-question tenant isolation."""

    name = "nex"

    def __init__(self, config: dict[str, Any] | None = None):
        super().__init__(config)
        # Split adapter-level config (run_id) from NexConfig-specific fields.
        cfg = dict(config or {})
        cfg.pop("run_id", None)
        self.cfg = NexConfig(**cfg)
        self._tenant_id: str | None = None

    # ---- lifecycle ---------------------------------------------------------

    def reset(self) -> None:
        """Allocate a fresh tenant_id for the next question. Idempotent."""
        run_id = self.config.get("run_id", "smoke")
        self._tenant_id = f"{self.cfg.tenant_prefix}-{run_id}-{uuid.uuid4().hex[:8]}"
        self.stats = MemoryStats()
        self.stats.notes.append(f"tenant={self._tenant_id}")

    def close(self) -> None:
        """Drop the bench tenant data. Called at end of question or run."""
        if not self._tenant_id:
            return
        with _connect() as conn, conn.cursor() as cur:
            cur.execute(
                "DELETE FROM nex_learnings WHERE tenant_id = %s",
                (self._tenant_id,),
            )
            cur.execute(
                "DELETE FROM nex_entity_observations WHERE entity_id IN "
                "(SELECT id FROM nex_entities WHERE tenant_id = %s)",
                (self._tenant_id,),
            )
            cur.execute(
                "DELETE FROM nex_entities WHERE tenant_id = %s",
                (self._tenant_id,),
            )
            conn.commit()

    # ---- ingest ------------------------------------------------------------

    def add_conversation(
        self,
        sessions: list[list[dict[str, Any]]],
        dates: list[str],
    ) -> None:
        """Ingest sessions as nex_learnings rows (one row per turn) plus a
        summary row per session. We use the simplest path that the search index
        already supports: free-text content with category=research, project=bench."""
        assert self._tenant_id, "call reset() before add_conversation()"
        t0 = time.time()
        rows: list[tuple[str, str, list[str], str]] = []
        items_stored = 0

        for sess_idx, (sess, date) in enumerate(zip(sessions, dates)):
            sess_tag = f"session_{sess_idx}"
            # One learning per turn so retrieval can be granular.
            for turn_idx, turn in enumerate(sess):
                role = turn.get("role", "user")
                content = (turn.get("content") or "").strip()
                if not content:
                    continue
                # Strip "has_answer" hint — we must not leak gold-standard
                # signal to retrieval.
                tag_set = [
                    "bench",
                    sess_tag,
                    f"role_{role}",
                    f"date_{date.replace('/', '-').replace(' ', '_').replace(':', '-')}",
                ]
                # Embed timestamp + role into the stored content so the LLM can
                # see when something was said when reading the retrieved snippet.
                tagged = f"[{date}] [{role}] {content}"
                rows.append((tagged, "research", tag_set, "bench"))
                items_stored += 1

        with _connect() as conn, conn.cursor() as cur:
            cur.executemany(
                """
                INSERT INTO nex_learnings
                    (id, date, category, content, project, tags, "usageCount",
                     confidence, source, verified, archived,
                     "searchVector", tenant_id, memory_type, lifecycle_state)
                VALUES (
                    gen_random_uuid()::text,
                    CURRENT_TIMESTAMP,
                    %s,
                    %s,
                    %s,
                    %s,
                    0,
                    0.7,
                    'bench',
                    false,
                    false,
                    to_tsvector(%s, %s),
                    %s,
                    'episodic',
                    'active'
                )
                """,
                [
                    (cat, content, project, tags, self.cfg.fts_language, content, self._tenant_id)
                    for content, cat, tags, project in rows
                ],
            )
            conn.commit()

        self.stats.add_calls += 1
        self.stats.add_seconds += time.time() - t0
        self.stats.items_stored += items_stored

    # ---- retrieve ----------------------------------------------------------

    def query(self, question: str) -> str:
        """FTS + trigram top-K retrieval. Returns the formatted context string."""
        assert self._tenant_id, "call reset() before query()"
        t0 = time.time()
        # websearch_to_tsquery is more forgiving than plainto_tsquery (handles
        # quoted phrases, OR, parentheses) and combined with `english` config
        # it strips stop-words so a question like "What kind of dog do I have?"
        # reduces to ('kind' & 'dog') instead of all-words-AND.
        sql = """
            SELECT content, tags, date,
                   ts_rank_cd(
                       "searchVector",
                       replace(websearch_to_tsquery(%(lang)s, %(q)s)::text, '&', '|')::tsquery
                   ) AS fts_score,
                   similarity(content, %(q)s) AS trgm_score
            FROM nex_learnings
            WHERE tenant_id = %(tenant)s
              AND archived = false
              AND (
                "searchVector" @@ replace(websearch_to_tsquery(%(lang)s, %(q)s)::text, '&', '|')::tsquery
                OR content %% %(q)s
              )
            ORDER BY (
                COALESCE(
                    ts_rank_cd("searchVector", replace(websearch_to_tsquery(%(lang)s, %(q)s)::text, '&', '|')::tsquery),
                    0
                )
                + 0.3 * COALESCE(similarity(content, %(q)s), 0)
            ) DESC
            LIMIT %(k)s
        """
        with _connect() as conn, conn.cursor() as cur:
            # Lower trigram threshold per session so longer chat snippets match.
            # SET LOCAL doesn't accept bind params — embed as float literal.
            threshold = float(self.cfg.trigram_threshold)
            if not 0.0 <= threshold <= 1.0:
                raise ValueError(f"invalid threshold: {threshold}")
            cur.execute(f"SET LOCAL pg_trgm.similarity_threshold = {threshold}")
            cur.execute(
                sql,
                {
                    "lang": self.cfg.fts_language,
                    "q": question,
                    "tenant": self._tenant_id,
                    "k": self.cfg.top_k,
                },
            )
            rows = cur.fetchall()
            # Fallback: if both FTS and trigram missed, return top_k chronologically
            # newest snippets so the reader still sees something.
            if not rows:
                cur.execute(
                    "SELECT content, tags, date, 0::float AS fts_score, 0::float AS trgm_score "
                    "FROM nex_learnings WHERE tenant_id = %s AND archived = false "
                    "ORDER BY date DESC LIMIT %s",
                    (self._tenant_id, self.cfg.top_k),
                )
                rows = cur.fetchall()
                self.stats.notes.append("retrieval_fallback_recency")

        elapsed = time.time() - t0
        self.stats.query_calls += 1
        self.stats.query_seconds += elapsed

        if not rows:
            self.stats.notes.append("query_empty")
            return "(no relevant memories found)"

        bullets: list[str] = []
        for content, _tags, _date, _fts, _trgm in rows:
            text = content.strip()
            # Light truncation per snippet to control context size.
            if len(text) > 600:
                text = text[:600] + "…"
            bullets.append(f"- {text}")
        return "\n".join(bullets)


if __name__ == "__main__":
    # Smoke test
    import sys
    if __package__ is None:
        from pathlib import Path as _P
        sys.path.insert(0, str(_P(__file__).resolve().parent.parent))
    from adapters.nex_adapter import NexAdapter  # noqa

    adapter = NexAdapter({"run_id": "smoke"})
    adapter.reset()
    sample_sessions = [
        [
            {"role": "user", "content": "I just bought a new espresso machine, the Lelit Bianca."},
            {"role": "assistant", "content": "Great choice! How are you finding the lever?"},
            {"role": "user", "content": "I drink mostly cortados in the morning."},
        ],
        [
            {"role": "user", "content": "My dog Rocco is a 4-year-old border collie."},
            {"role": "assistant", "content": "Border collies are very active. How much exercise does he get?"},
        ],
    ]
    sample_dates = ["2024/03/12 (Tue) 09:14", "2024/03/15 (Fri) 18:30"]
    adapter.add_conversation(sample_sessions, sample_dates)
    print(f"Stats after add: {adapter.stats.items_stored} items, tenant={adapter._tenant_id}")
    # Debug: count rows in the tenant directly
    with _connect() as _conn, _conn.cursor() as _cur:
        _cur.execute(
            "SELECT count(*), array_agg(content) FROM nex_learnings WHERE tenant_id = %s",
            (adapter._tenant_id,),
        )
        _cnt, _contents = _cur.fetchone()
        print(f"DB count for tenant: {_cnt}")
        for _c in (_contents or []):
            print(f"  - {_c[:100]}")
    ctx = adapter.query("What kind of dog do I have?")
    print(f"\nContext:\n{ctx}")
    print(f"\nQuery stats: calls={adapter.stats.query_calls}, "
          f"sec={adapter.stats.query_seconds:.3f}")
    adapter.close()
    print("Cleanup done.")
