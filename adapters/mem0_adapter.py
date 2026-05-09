"""Mem0 self-hosted adapter — Ollama LLM + Ollama embedder + ChromaDB vector store.

This is the OSS Mem0 path. Mem0's published 93.4% LongMemEval-S* number runs
on their managed cloud platform with proprietary optimizations; the OSS SDK
gives "directionally similar but not identical" numbers per their own README.

Per-question isolation via user_id. Each question runs under user_id =
`bench-{run_id}-{question_id}`. Mem0 operates on raw turns, extracting facts
through the LLM-call-per-message path (this is the slow part — each turn
ingest triggers an LLM call to mem0's extraction prompt).
"""
from __future__ import annotations
import os
import shutil
import time
import uuid
from pathlib import Path
from typing import Any

from adapters.base import MemoryAdapter, MemoryStats


# Mem0 imports lazily because it's a heavy import (transformers, etc).


_MEM0_DATA_ROOT = Path(os.environ.get(
    "MEM0_DATA_ROOT",
    str(Path(__file__).resolve().parent.parent / "data" / "mem0_chroma"),
))


def _build_config(collection_name: str) -> dict[str, Any]:
    """Mem0 config: Ollama LLM + Ollama embedder + ChromaDB local."""
    return {
        "llm": {
            "provider": "ollama",
            "config": {
                "model": os.environ.get("MEM0_LLM_MODEL", "qwen3:8b"),
                "ollama_base_url": os.environ.get(
                    "OLLAMA_BASE_URL", "http://127.0.0.1:11434"
                ),
                "temperature": 0.0,
            },
        },
        "embedder": {
            "provider": "ollama",
            "config": {
                "model": os.environ.get(
                    "MEM0_EMBEDDER_MODEL", "nomic-embed-text"
                ),
                "ollama_base_url": os.environ.get(
                    "OLLAMA_BASE_URL", "http://127.0.0.1:11434"
                ),
            },
        },
        "vector_store": {
            "provider": "chroma",
            "config": {
                "collection_name": collection_name,
                "path": str(_MEM0_DATA_ROOT),
            },
        },
    }


class Mem0Adapter(MemoryAdapter):
    """Mem0 OSS with Ollama backend."""

    name = "mem0"

    def __init__(self, config: dict[str, Any] | None = None):
        super().__init__(config)
        self._user_id: str | None = None
        self._collection: str | None = None
        self._mem = None  # lazy

    def _build(self):
        if self._mem is not None:
            return self._mem
        from mem0 import Memory  # heavy import
        cfg = _build_config(self._collection)
        self._mem = Memory.from_config(cfg)
        return self._mem

    def reset(self) -> None:
        run_id = self.config.get("run_id", "smoke")
        suffix = uuid.uuid4().hex[:8]
        self._user_id = f"bench-{run_id}-{suffix}"
        # Each question gets its own collection so we can drop cleanly.
        self._collection = f"nb_{run_id}_{suffix}".replace("-", "_")[:60]
        _MEM0_DATA_ROOT.mkdir(parents=True, exist_ok=True)
        self._mem = None  # rebuild against new collection
        self.stats = MemoryStats()
        self.stats.notes.append(f"user_id={self._user_id}")
        self.stats.notes.append(f"collection={self._collection}")

    def close(self) -> None:
        # Drop the collection by deleting its persistent dir contents.
        # Chromadb persists per-collection under {path}/{collection_name}/...
        if self._mem is None:
            return
        try:
            # Mem0 v2 exposes vector_store.client.delete_collection
            self._mem.vector_store.client.delete_collection(self._collection)
        except Exception:
            pass
        self._mem = None

    def add_conversation(
        self,
        sessions: list[list[dict[str, Any]]],
        dates: list[str],
    ) -> None:
        assert self._user_id, "call reset() before add_conversation()"
        m = self._build()
        t0 = time.time()
        items = 0
        for sess_idx, (sess, date) in enumerate(zip(sessions, dates)):
            # Strip has_answer to avoid leaking gold-standard signal.
            cleaned = [
                {"role": t.get("role", "user"), "content": t.get("content", "")}
                for t in sess
                if (t.get("content") or "").strip()
            ]
            if not cleaned:
                continue
            try:
                m.add(
                    messages=cleaned,
                    user_id=self._user_id,
                    metadata={"session_idx": sess_idx, "date": date},
                )
                items += len(cleaned)
            except Exception as e:
                self.stats.notes.append(f"add_error_session{sess_idx}: {e}"[:200])
                continue

        self.stats.add_calls = len(sessions)
        self.stats.add_seconds = round(time.time() - t0, 3)
        self.stats.items_stored = items

    def query(self, question: str) -> str:
        assert self._user_id, "call reset() before query()"
        m = self._build()
        t0 = time.time()
        try:
            res = m.search(
                query=question,
                user_id=self._user_id,
                limit=int(self.config.get("top_k", 12)),
            )
        except Exception as e:
            self.stats.query_calls += 1
            self.stats.query_seconds += time.time() - t0
            self.stats.notes.append(f"search_error: {e}"[:200])
            return "(memory query failed)"

        elapsed = time.time() - t0
        self.stats.query_calls += 1
        self.stats.query_seconds += elapsed

        results = res.get("results") if isinstance(res, dict) else res
        if not results:
            self.stats.notes.append("query_empty")
            return "(no relevant memories found)"

        bullets: list[str] = []
        for r in results:
            text = r.get("memory") or r.get("text") or ""
            if not text:
                continue
            if len(text) > 400:
                text = text[:400] + "…"
            bullets.append(f"- {text}")
        return "\n".join(bullets) if bullets else "(no relevant memories found)"


if __name__ == "__main__":
    import sys
    if __package__ is None:
        from pathlib import Path as _P
        sys.path.insert(0, str(_P(__file__).resolve().parent.parent))
    from adapters.mem0_adapter import Mem0Adapter

    adapter = Mem0Adapter({"run_id": "smoke"})
    adapter.reset()
    sample = [
        [
            {"role": "user", "content": "I bought a Lelit Bianca espresso machine."},
            {"role": "user", "content": "I drink mostly cortados."},
        ],
        [
            {"role": "user", "content": "My dog Rocco is a 4-year-old border collie."},
        ],
    ]
    dates = ["2024/03/12 (Tue) 09:14", "2024/03/15 (Fri) 18:30"]
    print("Ingesting (slow — Mem0 calls LLM per session)...")
    adapter.add_conversation(sample, dates)
    print(f"items_stored={adapter.stats.items_stored} add_seconds={adapter.stats.add_seconds}")
    ctx = adapter.query("What kind of dog do I have?")
    print(f"\nContext:\n{ctx}")
    print(f"query_seconds={adapter.stats.query_seconds:.2f}")
    adapter.close()
