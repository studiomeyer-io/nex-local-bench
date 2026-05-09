"""Memory adapter base class.

All four memory systems (Nex, Mem0, Graphiti, Letta) implement this interface.
Each question in LongMemEval flows through:

    adapter.reset()                               # clear memory
    adapter.add_conversation(haystack_sessions)   # ingest history
    context = adapter.query(question)             # retrieve relevant memory

The reader LLM then receives:
    prompt = f"Memory:\n{context}\n\nQuestion: {question}\nAnswer:"
"""
from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class MemoryStats:
    """Per-question telemetry from the memory layer."""
    add_calls: int = 0
    query_calls: int = 0
    add_seconds: float = 0.0
    query_seconds: float = 0.0
    items_stored: int = 0  # entities, vectors, facts — adapter-specific
    tokens_in: int = 0
    tokens_out: int = 0
    notes: list[str] = field(default_factory=list)


class MemoryAdapter(ABC):
    """Abstract base. Each system's adapter implements 4 methods."""

    name: str = "base"  # override in subclass

    def __init__(self, config: dict[str, Any] | None = None):
        self.config = config or {}
        self.stats = MemoryStats()

    @abstractmethod
    def reset(self) -> None:
        """Clear all memory before a new question. Idempotent."""
        ...

    @abstractmethod
    def add_conversation(self, sessions: list[dict[str, Any]], dates: list[str]) -> None:
        """
        Ingest a list of haystack sessions into memory.

        Each session is a list of turns: [{"role": "user|assistant", "content": "..."}, ...]
        `dates` is a parallel list of timestamps (one per session, format "YYYY/MM/DD (Day) HH:MM").
        Some turns may have an extra "has_answer": true field — adapters should NOT use that
        flag (it would leak the gold-standard signal).
        """
        ...

    @abstractmethod
    def query(self, question: str) -> str:
        """
        Retrieve memory relevant to the question, return as a string ready to splice
        into the reader prompt. The string should be plain text (formatted however
        the adapter prefers — bullet list, narrative, JSON dump). The eval harness
        will inject it verbatim into the reader prompt template.
        """
        ...

    def close(self) -> None:
        """Optional cleanup hook (close DB connections, kill containers, etc)."""
        pass

    def stats_snapshot(self) -> dict[str, Any]:
        """Return a copy of current stats and reset the per-question counter."""
        snap = {
            "system": self.name,
            "add_calls": self.stats.add_calls,
            "query_calls": self.stats.query_calls,
            "add_seconds": round(self.stats.add_seconds, 3),
            "query_seconds": round(self.stats.query_seconds, 3),
            "items_stored": self.stats.items_stored,
            "tokens_in": self.stats.tokens_in,
            "tokens_out": self.stats.tokens_out,
            "notes": list(self.stats.notes),
        }
        self.stats = MemoryStats()
        return snap
