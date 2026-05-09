"""Claude judge — uses the Claude Code CLI in -p (print) mode via subprocess.

CRITICAL: We strip ANTHROPIC_API_KEY from the env before spawning, otherwise
the CLI bills the API key (real money) instead of the Claude Code subscription
(flat-rate). This is the well-known "spawn(claude) trap" documented in the
StudioMeyer Memory Anti-Patterns playbook.

Subprocess design:
- input: JSON via stdin (cleaner than a giant -p arg, avoids shell quoting bugs)
- output: stdout, parsed as JSON {verdict, reason}
- timeout: 120s per judge call (Claude is fast on short prompts)
- model selection via `--model haiku` to keep latency low and cost predictable
"""
from __future__ import annotations
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Allow running this file directly: `python judges/claude_judge.py`
if __name__ == "__main__" and __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from judges._prompts import JUDGE_SYSTEM, judge_user_message  # noqa: E402


# Default model. Haiku 4.5 is fast and cheap-equivalent on the subscription
# (still within Max plan flat rate). Switch to "sonnet" for higher precision
# at the cost of slower throughput.
DEFAULT_JUDGE_MODEL = os.environ.get("NEXBENCH_JUDGE_MODEL", "haiku")
DEFAULT_TIMEOUT = int(os.environ.get("NEXBENCH_JUDGE_TIMEOUT", "120"))


@dataclass
class JudgeVerdict:
    verdict: str  # "correct" | "partial" | "wrong"
    reason: str
    raw: str
    seconds: float


_JSON_RE = re.compile(r"\{[^}]*\}", re.DOTALL)


def _extract_json(text: str) -> dict[str, Any] | None:
    """Extract the first JSON object from text; returns None on failure."""
    m = _JSON_RE.search(text)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


class ClaudeJudge:
    """Calls `claude -p ...` and parses the verdict JSON."""

    name = "claude"

    def __init__(
        self,
        model: str = DEFAULT_JUDGE_MODEL,
        timeout: int = DEFAULT_TIMEOUT,
        cli_path: str = "claude",
    ):
        self.model = model
        self.timeout = timeout
        self.cli_path = cli_path

    def _build_env(self) -> dict[str, str]:
        # Critical: strip ANTHROPIC_API_KEY so the CLI uses the Subscription login.
        env = dict(os.environ)
        for k in [
            "ANTHROPIC_API_KEY",
            "ANTHROPIC_AUTH_TOKEN",
            "ANTHROPIC_BASE_URL",
        ]:
            env.pop(k, None)
        return env

    def judge(self, question: str, expected: str, hypothesis: str) -> JudgeVerdict:
        prompt = (
            f"{JUDGE_SYSTEM}\n\n"
            f"---\n\n"
            f"{judge_user_message(question, expected, hypothesis)}"
        )

        cmd = [
            self.cli_path,
            "-p",
            prompt,
            "--model",
            self.model,
            "--output-format",
            "text",
        ]

        t0 = time.time()
        try:
            proc = subprocess.run(
                cmd,
                env=self._build_env(),
                capture_output=True,
                text=True,
                timeout=self.timeout,
            )
        except subprocess.TimeoutExpired:
            return JudgeVerdict(
                verdict="wrong",
                reason=f"judge_timeout_{self.timeout}s",
                raw="",
                seconds=self.timeout,
            )
        elapsed = round(time.time() - t0, 2)

        if proc.returncode != 0:
            return JudgeVerdict(
                verdict="wrong",
                reason=f"judge_cli_error_rc{proc.returncode}: {proc.stderr.strip()[:200]}",
                raw=proc.stderr,
                seconds=elapsed,
            )

        raw = proc.stdout.strip()
        parsed = _extract_json(raw)
        if not parsed:
            return JudgeVerdict(
                verdict="wrong",
                reason="judge_unparseable_output",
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
    import sys
    judge = ClaudeJudge()
    print(f"Judge model: {judge.model}, cli: {judge.cli_path}, timeout: {judge.timeout}s")
    test_cases = [
        ("What is 2+2?", "4", "The answer is 4."),
        ("What is the capital of France?", "Paris", "London"),
        ("What did the user say about coffee?", "They prefer espresso", "User likes lattes"),
    ]
    for q, e, h in test_cases:
        v = judge.judge(q, e, h)
        print(f"\nQ: {q}\nE: {e}\nH: {h}\n→ {v.verdict} ({v.seconds}s) — {v.reason}")
