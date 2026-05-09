"""Llama judge — local cross-validation against Claude judge.

Uses llama3.1:8b via Ollama HTTP. Same prompt as Claude judge for direct comparison.
If the two judges disagree on > 5pp of questions, we flag judge-bias in the report.
"""
from __future__ import annotations
import json
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

if __name__ == "__main__" and __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from judges._prompts import JUDGE_SYSTEM, judge_user_message  # noqa: E402
from readers.ollama_reader import OllamaReader  # noqa: E402


_JSON_RE = re.compile(r"\{[^}]*\}", re.DOTALL)


@dataclass
class JudgeVerdict:
    verdict: str
    reason: str
    raw: str
    seconds: float


def _extract_json(text: str) -> dict[str, Any] | None:
    m = _JSON_RE.search(text)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


class LlamaJudge:
    """Llama 3.1 8B as judge via Ollama. Free, local, slower."""

    name = "llama"

    def __init__(self, model: str = "llama3.1:8b"):
        self.model = model
        self.reader = OllamaReader(
            model=model,
            options={"temperature": 0.0, "num_predict": 200, "num_ctx": 8192},
        )

    def judge(self, question: str, expected: str, hypothesis: str) -> JudgeVerdict:
        t0 = time.time()
        try:
            res = self.reader.generate(
                system=JUDGE_SYSTEM,
                user=judge_user_message(question, expected, hypothesis),
            )
        except Exception as e:
            return JudgeVerdict(
                verdict="wrong",
                reason=f"llama_judge_error: {e}",
                raw="",
                seconds=round(time.time() - t0, 2),
            )

        elapsed = round(time.time() - t0, 2)
        raw = res.text
        parsed = _extract_json(raw)
        if not parsed:
            return JudgeVerdict(
                verdict="wrong",
                reason="llama_judge_unparseable",
                raw=raw[:500],
                seconds=elapsed,
            )

        v = (parsed.get("verdict") or "").lower().strip()
        if v not in {"correct", "partial", "wrong"}:
            v = "wrong"

        return JudgeVerdict(
            verdict=v,
            reason=str(parsed.get("reason") or "")[:300],
            raw=raw[:500],
            seconds=elapsed,
        )


if __name__ == "__main__":
    judge = LlamaJudge()
    cases = [
        ("What is 2+2?", "4", "The answer is 4."),
        ("Capital of France?", "Paris", "London"),
    ]
    for q, e, h in cases:
        v = judge.judge(q, e, h)
        print(f"Q: {q}\nE: {e}\nH: {h}\n→ {v.verdict} ({v.seconds}s) — {v.reason}\n")
