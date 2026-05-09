"""Judge package. ClaudeJudge (via Claude Code CLI subprocess) and LlamaJudge (local Ollama)."""
from judges.claude_judge import ClaudeJudge
from judges.llama_judge import LlamaJudge

__all__ = ["ClaudeJudge", "LlamaJudge"]
