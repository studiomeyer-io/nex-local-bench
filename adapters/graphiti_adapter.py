"""Graphiti (Zep) adapter — temporal knowledge graph on Neo4j.

Status: skeleton. Graphiti requires a running Neo4j instance and an LLM for
edge/node extraction. We point it at Ollama for both LLM and embeddings.

Setup (see docs/per_system_setup.md):
    docker run -d --name neo4j-bench \\
        -e NEO4J_AUTH=neo4j/bench-test-only \\
        -p 7475:7474 -p 7688:7687 \\
        neo4j:5
    pip install graphiti-core

Per-question isolation via group_id (Graphiti's tenant equivalent).
"""
from __future__ import annotations
import asyncio
import os
import time
import uuid
from typing import Any

from adapters.base import MemoryAdapter, MemoryStats


NEO4J_URI = os.environ.get("NEO4J_URI", "bolt://127.0.0.1:7687")
NEO4J_USER = os.environ.get("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.environ.get("NEO4J_PASSWORD", "")


class GraphitiAdapter(MemoryAdapter):
    name = "graphiti"

    def __init__(self, config: dict[str, Any] | None = None):
        super().__init__(config)
        self._group_id: str | None = None
        self._graphiti = None  # lazy

    def _build(self):
        if self._graphiti is not None:
            return self._graphiti
        try:
            from graphiti_core import Graphiti  # type: ignore
            from graphiti_core.llm_client.openai_client import OpenAIClient
            from graphiti_core.llm_client.config import LLMConfig
            from graphiti_core.embedder.openai import OpenAIEmbedder
        except ImportError as e:
            raise RuntimeError(
                "graphiti-core not installed. Run: pip install graphiti-core"
            ) from e

        llm_config = LLMConfig(
            api_key="ollama",  # placeholder; ollama doesn't check
            model=os.environ.get("GRAPHITI_LLM_MODEL", "qwen3:8b"),
            base_url=os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434") + "/v1",
        )

        self._graphiti = Graphiti(
            uri=NEO4J_URI,
            user=NEO4J_USER,
            password=NEO4J_PASSWORD,
            llm_client=OpenAIClient(config=llm_config),
            embedder=OpenAIEmbedder(),
        )
        return self._graphiti

    def reset(self) -> None:
        run_id = self.config.get("run_id", "smoke")
        suffix = uuid.uuid4().hex[:8]
        self._group_id = f"bench-{run_id}-{suffix}"
        self.stats = MemoryStats()
        self.stats.notes.append(f"group_id={self._group_id}")

    def close(self) -> None:
        if self._graphiti is None or not self._group_id:
            return
        # Drop group nodes/edges. Best-effort.
        try:
            asyncio.run(self._graphiti.delete_group(self._group_id))
        except Exception:
            pass

    def add_conversation(
        self,
        sessions: list[list[dict[str, Any]]],
        dates: list[str],
    ) -> None:
        assert self._group_id, "call reset() before add_conversation()"
        g = self._build()
        t0 = time.time()
        items = 0

        from datetime import datetime

        async def _run():
            nonlocal items
            for sess_idx, (sess, date) in enumerate(zip(sessions, dates)):
                episode = "\n".join(
                    f"{t.get('role','user')}: {t.get('content','')}"
                    for t in sess
                    if (t.get("content") or "").strip()
                )
                if not episode.strip():
                    continue
                try:
                    parsed = datetime.strptime(date.split(" (")[0], "%Y/%m/%d")
                except ValueError:
                    parsed = datetime.utcnow()
                await g.add_episode(
                    name=f"session_{sess_idx}",
                    episode_body=episode,
                    source_description="bench-history",
                    reference_time=parsed,
                    group_id=self._group_id,
                )
                items += 1

        try:
            asyncio.run(_run())
        except Exception as e:
            self.stats.notes.append(f"add_err: {e}"[:200])

        self.stats.add_calls = items
        self.stats.add_seconds = round(time.time() - t0, 3)
        self.stats.items_stored = items

    def query(self, question: str) -> str:
        assert self._group_id, "call reset() before query()"
        g = self._build()
        t0 = time.time()
        results = []
        try:
            async def _q():
                return await g.search(
                    query=question,
                    group_ids=[self._group_id],
                    num_results=int(self.config.get("top_k", 12)),
                )
            results = asyncio.run(_q()) or []
        except Exception as e:
            self.stats.notes.append(f"query_err: {e}"[:200])

        elapsed = time.time() - t0
        self.stats.query_calls += 1
        self.stats.query_seconds += elapsed

        if not results:
            return "(no relevant memories found)"

        bullets: list[str] = []
        for r in results:
            txt = getattr(r, "fact", None) or str(r)
            if len(txt) > 400:
                txt = txt[:400] + "…"
            bullets.append(f"- {txt}")
        return "\n".join(bullets) if bullets else "(no relevant memories found)"
