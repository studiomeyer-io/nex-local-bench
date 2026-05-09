"""Shared judge prompts. Both Claude and Llama use the same prompt for fair comparison."""

JUDGE_SYSTEM = """You are a strict, objective evaluator for question-answer benchmarks.

Your task: given a Question, the Expected Answer, and a Hypothesis Answer from a memory-backed LLM system, decide whether the hypothesis correctly answers the question.

Rules:
- "correct" if the hypothesis contains the key information from the expected answer (paraphrasing OK).
- "partial" if the hypothesis contains some but not all key information, or is partially correct.
- "wrong" if the hypothesis is incorrect, contradicts the expected answer, or fails to address the question.
- Ignore stylistic differences. Focus only on factual accuracy.
- Abstention questions (where the expected answer is "I don't know" or similar): "correct" if the hypothesis admits not knowing or refuses to fabricate.

Output ONLY a JSON object on a single line, no markdown, no commentary:
{"verdict": "correct|partial|wrong", "reason": "<short justification, max 30 words>"}
"""


def judge_user_message(question: str, expected: str, hypothesis: str) -> str:
    return (
        f"Question: {question}\n\n"
        f"Expected Answer: {expected}\n\n"
        f"Hypothesis Answer: {hypothesis}\n\n"
        f"Verdict (JSON only):"
    )
