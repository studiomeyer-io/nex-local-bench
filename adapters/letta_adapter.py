"""Letta (formerly MemGPT) adapter — uses Letta's HTTP server.

Status: skeleton. Letta server runs as `letta server` on port 8283. The bench
spins up an agent per question with a fresh memory context, ingests turns as
messages, then queries through the agent's response API.

Setup (manual, see docs/per_system_setup.md):
    pip install letta-client letta
    letta server &      # starts on 0.0.0.0:8283 by default
    export LETTA_BASE_URL=http://127.0.0.1:8283

Letta requires an LLM provider. We point it at Ollama via the OPENAI-compatible
endpoint Ollama exposes at /v1.
"""
from __future__ import annotations
import os
import time
import uuid
from typing import Any

from adapters.base import MemoryAdapter, MemoryStats


LETTA_BASE_URL = os.environ.get("LETTA_BASE_URL", "http://127.0.0.1:8283")


class LettaAdapter(MemoryAdapter):
    name = "letta"

    def __init__(self, config: dict[str, Any] | None = None):
        super().__init__(config)
        self._agent_id: str | None = None
        self._client = None  # lazy

    def _build(self):
        if self._client is not None:
            return self._client
        try:
            from letta_client import Letta  # type: ignore
        except ImportError as e:
            raise RuntimeError(
                "letta-client not installed. Run: pip install letta-client"
            ) from e
        self._client = Letta(base_url=LETTA_BASE_URL)
        return self._client

    def reset(self) -> None:
        run_id = self.config.get("run_id", "smoke")
        suffix = uuid.uuid4().hex[:8]
        client = self._build()
        agent = client.agents.create(
            name=f"nex-bench-{run_id}-{suffix}",
            description="LongMemEval bench agent",
            memory_blocks=[
                {"label": "human", "value": "User memory accumulates here."},
                {"label": "persona", "value": "I'm a memory-backed assistant."},
            ],
            llm_config={
                "model": os.environ.get("LETTA_LLM_MODEL", "qwen3:8b"),
                "model_endpoint_type": "ollama",
                "model_endpoint": f"{os.environ.get('OLLAMA_BASE_URL', 'http://127.0.0.1:11434')}/v1",
                "context_window": 8192,
            },
            embedding_config={
                "embedding_endpoint_type": "ollama",
                "embedding_endpoint": f"{os.environ.get('OLLAMA_BASE_URL', 'http://127.0.0.1:11434')}/v1",
                "embedding_model": os.environ.get(
                    "LETTA_EMBEDDER_MODEL", "nomic-embed-text"
                ),
                "embedding_dim": 768,
            },
        )
        self._agent_id = agent.id
        self.stats = MemoryStats()
        self.stats.notes.append(f"agent_id={self._agent_id}")

    def close(self) -> None:
        if not self._agent_id:
            return
        try:
            self._client.agents.delete(self._agent_id)
        except Exception:
            pass
        self._agent_id = None

    def add_conversation(
        self,
        sessions: list[list[dict[str, Any]]],
        dates: list[str],
    ) -> None:
        assert self._agent_id, "call reset() before add_conversation()"
        client = self._build()
        t0 = time.time()
        items = 0
        for sess_idx, (sess, date) in enumerate(zip(sessions, dates)):
            for turn in sess:
                role = turn.get("role", "user")
                content = (turn.get("content") or "").strip()
                if not content:
                    continue
                # Letta accepts user-role messages and the agent reasons over them.
                # We tag each turn with the date so temporal queries work.
                try:
                    client.agents.messages.create(
                        agent_id=self._agent_id,
                        messages=[{
                            "role": role,
                            "content": f"[{date}] {content}",
                        }],
                    )
                    items += 1
                except Exception as e:
                    self.stats.notes.append(f"add_err_s{sess_idx}: {e}"[:200])
        self.stats.add_calls = items
        self.stats.add_seconds = round(time.time() - t0, 3)
        self.stats.items_stored = items

    def query(self, question: str) -> str:
        """Ask the agent and return its reply (memory + reasoning combined)."""
        assert self._agent_id, "call reset() before query()"
        client = self._build()
        t0 = time.time()
        try:
            resp = client.agents.messages.create(
                agent_id=self._agent_id,
                messages=[{"role": "user", "content": question}],
            )
        except Exception as e:
            self.stats.query_calls += 1
            self.stats.query_seconds += time.time() - t0
            self.stats.notes.append(f"query_err: {e}"[:200])
            return "(memory query failed)"
        elapsed = time.time() - t0
        self.stats.query_calls += 1
        self.stats.query_seconds += elapsed

        # Letta returns a list of message events; concatenate assistant content.
        out_parts: list[str] = []
        for ev in (resp.messages or []):
            if getattr(ev, "role", None) == "assistant":
                txt = getattr(ev, "content", "") or ""
                if txt:
                    out_parts.append(str(txt))
        return "\n".join(out_parts) if out_parts else "(empty agent reply)"
