"""Evaluation harness for the LongMemEval Oracle subset.

Runs:
    for question in (50q stratified):
        for memory_system in (selected):
            for reader_model in (selected):
                adapter.reset()
                adapter.add_conversation(haystack_sessions, haystack_dates)
                context = adapter.query(question)
                hypothesis = ollama_reader.generate(prompt(question, context))
                verdict = judge(question, expected, hypothesis)
                jsonl_append(per_question.jsonl, ...)

Defaults are tuned for a fast smoke run. Override with CLI flags for the real
50q × 4 × 3 pre-flight.

JSONL output schema:
{
  "run_id":              "2026-05-09-smoke-v1",
  "system":              "nex" | "mem0" | "graphiti" | "letta",
  "reader":              "qwen3:8b" | "qwen3:14b" | "llama3.1:8b",
  "judge":               "claude" | "llama",
  "judge_model":         "haiku" | "sonnet" | "llama3.1:8b",
  "question_id":         "...",
  "category":            "single_session_user" | ...,
  "expected":            "...",
  "hypothesis":          "...",
  "verdict":             "correct" | "partial" | "wrong",
  "verdict_reason":      "...",
  "memory_add_calls":    int,
  "memory_query_calls":  int,
  "memory_add_seconds":  float,
  "memory_query_seconds": float,
  "memory_items_stored": int,
  "memory_notes":        [str, ...],
  "reader_tokens_generated": int,
  "reader_seconds":      float,
  "judge_seconds":       float,
  "total_seconds":       float
}
"""
from __future__ import annotations
import argparse
import json
import os
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Ensure project root on path so adapters/judges/readers are importable.
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from adapters.base import MemoryAdapter  # noqa: E402
from readers.ollama_reader import OllamaReader  # noqa: E402


# ---- Reader prompt template -------------------------------------------------

READER_SYSTEM = """You are a helpful assistant answering questions about a user's past conversations.

You receive:
1. Memory context — relevant snippets retrieved from prior conversations.
2. A question.

Rules:
- Answer using ONLY the information in Memory. Do not invent facts.
- Be concise. Two sentences max unless the question demands a list.
- If the memory does not contain the answer, reply: "I don't know based on the memory I have."
- Pay attention to dates in the memory (format: [YYYY/MM/DD ...]) for time-sensitive questions.
"""


def reader_user_prompt(question: str, context: str, question_date: str) -> str:
    return (
        f"Memory:\n{context}\n\n"
        f"---\n\n"
        f"Today is {question_date}.\n"
        f"Question: {question}\n"
        f"Answer:"
    )


# ---- Adapter factory --------------------------------------------------------

def build_adapter(system: str, run_id: str) -> MemoryAdapter:
    if system == "nex":
        from adapters.nex_adapter import NexAdapter
        return NexAdapter({"run_id": run_id})
    if system == "mem0":
        from adapters.mem0_adapter import Mem0Adapter  # type: ignore
        return Mem0Adapter({"run_id": run_id})
    if system == "graphiti":
        from adapters.graphiti_adapter import GraphitiAdapter  # type: ignore
        return GraphitiAdapter({"run_id": run_id})
    if system == "letta":
        from adapters.letta_adapter import LettaAdapter  # type: ignore
        return LettaAdapter({"run_id": run_id})
    raise ValueError(f"unknown system: {system}")


def build_judge(name: str):
    if name == "claude":
        from judges.claude_judge import ClaudeJudge
        return ClaudeJudge()
    if name == "llama":
        from judges.llama_judge import LlamaJudge
        return LlamaJudge()
    raise ValueError(f"unknown judge: {name}")


# ---- Eval loop --------------------------------------------------------------

def run_one_question(
    q: dict[str, Any],
    adapter: MemoryAdapter,
    reader: OllamaReader,
    judge,
    judge_name: str,
    judge_model: str,
    run_id: str,
    system: str,
) -> dict[str, Any]:
    t0 = time.time()
    qid = q["question_id"]
    qtype = q["question_type"]
    expected = q["answer"]
    question = q["question"]
    qdate = q["question_date"]
    sessions = q["haystack_sessions"]
    dates = q["haystack_dates"]

    # 1. Reset memory + ingest
    adapter.reset()
    try:
        adapter.add_conversation(sessions, dates)
    except Exception as e:
        return {
            "run_id": run_id, "system": system, "reader": reader.model,
            "judge": judge_name, "judge_model": judge_model,
            "question_id": qid, "category": qtype,
            "expected": expected, "hypothesis": "",
            "verdict": "wrong", "verdict_reason": f"adapter_add_error: {e}",
            "error_trace": traceback.format_exc()[:1000],
            "total_seconds": round(time.time() - t0, 2),
        }

    # 2. Retrieve context
    try:
        context = adapter.query(question)
    except Exception as e:
        adapter.close()
        return {
            "run_id": run_id, "system": system, "reader": reader.model,
            "judge": judge_name, "judge_model": judge_model,
            "question_id": qid, "category": qtype,
            "expected": expected, "hypothesis": "",
            "verdict": "wrong", "verdict_reason": f"adapter_query_error: {e}",
            "error_trace": traceback.format_exc()[:1000],
            "total_seconds": round(time.time() - t0, 2),
        }

    mem_stats = adapter.stats_snapshot()
    adapter.close()

    # 3. Reader inference
    try:
        rres = reader.generate(
            system=READER_SYSTEM,
            user=reader_user_prompt(question, context, qdate),
        )
        hypothesis = rres.text
    except Exception as e:
        return {
            "run_id": run_id, "system": system, "reader": reader.model,
            "judge": judge_name, "judge_model": judge_model,
            "question_id": qid, "category": qtype,
            "expected": expected, "hypothesis": "",
            "verdict": "wrong", "verdict_reason": f"reader_error: {e}",
            "error_trace": traceback.format_exc()[:1000],
            "memory_add_calls": mem_stats["add_calls"],
            "memory_query_calls": mem_stats["query_calls"],
            "memory_add_seconds": mem_stats["add_seconds"],
            "memory_query_seconds": mem_stats["query_seconds"],
            "memory_items_stored": mem_stats["items_stored"],
            "memory_notes": mem_stats["notes"],
            "total_seconds": round(time.time() - t0, 2),
        }

    # 4. Judge
    verdict = judge.judge(question, expected, hypothesis)

    return {
        "run_id": run_id,
        "system": system,
        "reader": reader.model,
        "judge": judge_name,
        "judge_model": judge_model,
        "question_id": qid,
        "category": qtype,
        "expected": expected,
        "hypothesis": hypothesis,
        "verdict": verdict.verdict,
        "verdict_reason": verdict.reason,
        "memory_add_calls": mem_stats["add_calls"],
        "memory_query_calls": mem_stats["query_calls"],
        "memory_add_seconds": mem_stats["add_seconds"],
        "memory_query_seconds": mem_stats["query_seconds"],
        "memory_items_stored": mem_stats["items_stored"],
        "memory_notes": mem_stats["notes"],
        "reader_tokens_generated": rres.tokens_generated,
        "reader_seconds": rres.seconds,
        "judge_seconds": verdict.seconds,
        "total_seconds": round(time.time() - t0, 2),
    }


# ---- CLI --------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default=str(REPO_ROOT / "data" / "oracle_50q_stratified.json"))
    ap.add_argument("--system", choices=["nex", "mem0", "graphiti", "letta"], default="nex")
    ap.add_argument("--reader", default="qwen3:8b")
    ap.add_argument("--judge", choices=["claude", "llama"], default="claude")
    ap.add_argument("--judge-model", default=os.environ.get("NEXBENCH_JUDGE_MODEL", "haiku"))
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--limit", type=int, default=None, help="run only first N questions")
    ap.add_argument("--start", type=int, default=0, help="skip first N questions")
    ap.add_argument("--results-dir", default=str(REPO_ROOT / "results"))
    args = ap.parse_args()

    # Load questions
    with Path(args.questions).open() as f:
        questions = json.load(f)
    if args.start:
        questions = questions[args.start:]
    if args.limit is not None:
        questions = questions[: args.limit]
    print(f"Running {len(questions)} questions on {args.system}/{args.reader} (judge={args.judge}/{args.judge_model})")

    run_id = args.run_id or datetime.now(timezone.utc).strftime("%Y-%m-%d-%H%M%S") + f"-{args.system}-{args.reader.replace(':', '_')}"
    results_dir = Path(args.results_dir) / run_id
    results_dir.mkdir(parents=True, exist_ok=True)
    per_q_path = results_dir / "per_question.jsonl"
    meta_path = results_dir / "run_meta.json"

    # Build pipeline once (per-question reset is cheap)
    reader = OllamaReader(model=args.reader)
    if not reader.health():
        raise SystemExit("ERROR: Ollama not reachable")
    judge = build_judge(args.judge)
    if args.judge == "claude":
        judge.model = args.judge_model

    # Write run meta
    meta = {
        "run_id": run_id,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "system": args.system,
        "reader": args.reader,
        "judge": args.judge,
        "judge_model": args.judge_model,
        "questions_file": args.questions,
        "questions_count": len(questions),
        "questions_start": args.start,
        "questions_limit": args.limit,
    }
    meta_path.write_text(json.dumps(meta, indent=2))

    # Run loop
    n_ok = n_total = 0
    counts = {"correct": 0, "partial": 0, "wrong": 0}
    t_start = time.time()
    with per_q_path.open("a") as f:
        for i, q in enumerate(questions):
            adapter = build_adapter(args.system, run_id)
            try:
                result = run_one_question(
                    q=q, adapter=adapter, reader=reader,
                    judge=judge, judge_name=args.judge, judge_model=args.judge_model,
                    run_id=run_id, system=args.system,
                )
            finally:
                try:
                    adapter.close()
                except Exception:
                    pass
            f.write(json.dumps(result, default=str) + "\n")
            f.flush()
            n_total += 1
            v = result.get("verdict", "wrong")
            counts[v] = counts.get(v, 0) + 1
            if v == "correct":
                n_ok += 1
            elapsed = time.time() - t_start
            avg = elapsed / n_total
            eta = avg * (len(questions) - n_total)
            print(
                f"[{n_total}/{len(questions)}] {q['question_id'][:24]:24s} "
                f"({q['question_type'][:14]:14s}) → {v:7s} "
                f"({result.get('total_seconds',0):.1f}s) "
                f"avg={avg:.1f}s eta={eta/60:.1f}min "
                f"score={n_ok}/{n_total}"
            )

    # Final summary
    summary = {
        "run_id": run_id,
        "ended_at": datetime.now(timezone.utc).isoformat(),
        "n_total": n_total,
        "n_correct": counts["correct"],
        "n_partial": counts["partial"],
        "n_wrong": counts["wrong"],
        "score_percent": round(100 * counts["correct"] / max(n_total, 1), 2),
        "score_with_partial_percent": round(
            100 * (counts["correct"] + 0.5 * counts["partial"]) / max(n_total, 1), 2
        ),
        "total_seconds": round(time.time() - t_start, 1),
    }
    (results_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print()
    print(json.dumps(summary, indent=2))
    print(f"Results: {results_dir}")


if __name__ == "__main__":
    main()
