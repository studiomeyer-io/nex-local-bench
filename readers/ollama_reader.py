"""Ollama HTTP API wrapper used as the reader LLM.

Server is expected at http://127.0.0.1:11434 (set via OLLAMA_HOST env if elsewhere).
We use /api/chat with a single system+user message because /api/generate had stripped
output for Qwen 3 thinking-mode models. /api/chat handles the thinking/output split.
"""
from __future__ import annotations
import os
import time
from dataclasses import dataclass
from typing import Any

import requests


OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")

# Qwen 3 has a "thinking" mode that emits chain-of-thought before the answer.
# We want the answer only, so we ask the model to skip thinking when supported,
# and we keep num_predict modest.
DEFAULT_OPTIONS = {
    "temperature": 0.0,
    "num_ctx": 8192,
    "num_predict": 256,
}


@dataclass
class ReaderResult:
    text: str
    tokens_generated: int
    seconds: float
    eval_count: int
    prompt_eval_count: int
    raw: dict[str, Any]


class OllamaReader:
    """Single-model reader. Instantiate one per model tag."""

    def __init__(
        self,
        model: str,
        host: str = OLLAMA_HOST,
        options: dict[str, Any] | None = None,
        timeout: int = 600,
    ):
        self.model = model
        self.host = host.rstrip("/")
        self.options = {**DEFAULT_OPTIONS, **(options or {})}
        self.timeout = timeout

    def health(self) -> bool:
        try:
            r = requests.get(f"{self.host}/api/version", timeout=5)
            return r.status_code == 200
        except Exception:
            return False

    def generate(
        self,
        system: str,
        user: str,
        options: dict[str, Any] | None = None,
    ) -> ReaderResult:
        """Run a single chat completion. Returns ReaderResult."""
        merged = {**self.options, **(options or {})}

        # /api/chat is more reliable than /api/generate for thinking-mode models.
        # We pass `think: false` where supported (qwen3 family) to suppress
        # internal CoT and get a direct answer.
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "options": merged,
            "think": False,  # ignored by models that don't support it
        }

        t0 = time.time()
        r = requests.post(
            f"{self.host}/api/chat",
            json=body,
            timeout=self.timeout,
        )
        elapsed = time.time() - t0
        r.raise_for_status()
        data = r.json()

        text = (data.get("message") or {}).get("content", "") or ""

        return ReaderResult(
            text=text.strip(),
            tokens_generated=int(data.get("eval_count") or 0),
            seconds=round(elapsed, 3),
            eval_count=int(data.get("eval_count") or 0),
            prompt_eval_count=int(data.get("prompt_eval_count") or 0),
            raw=data,
        )


if __name__ == "__main__":
    import sys
    model = sys.argv[1] if len(sys.argv) > 1 else "qwen3:8b"
    reader = OllamaReader(model=model)
    if not reader.health():
        print(f"ERROR: Ollama not reachable at {reader.host}")
        sys.exit(1)
    print(f"Smoke test for {model}...")
    res = reader.generate(
        system="You are a helpful assistant. Answer concisely.",
        user="What is 2+2? Reply with just the number.",
        options={"num_predict": 20},
    )
    print(f"Response: {res.text!r}")
    print(f"Tokens: {res.tokens_generated} in {res.seconds}s "
          f"({res.tokens_generated/res.seconds:.1f} tok/s)")
