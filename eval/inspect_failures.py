"""Post-mortem inspection of bench results.

Drills into per_question.jsonl to surface:
- Wrong / partial verdicts grouped by category
- Cases where memory had > N items but reader abstained ("retrieval miss")
- Cases where retrieval used the recency fallback (FTS+trigram both empty)
- Aggregate timing stats per category

Usage:
    python eval/inspect_failures.py results/preflight-2026-05-09-nex-qwen3_8b
    python eval/inspect_failures.py results/preflight-2026-05-09-nex-qwen3_8b --verdict wrong
"""
from __future__ import annotations
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def load_rows(run_dir: Path) -> list[dict[str, Any]]:
    p = run_dir / "per_question.jsonl"
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def is_retrieval_miss(row: dict[str, Any]) -> bool:
    """Reader said 'I don't know' even though memory had items."""
    hyp = (row.get("hypothesis") or "").lower()
    items = row.get("memory_items_stored", 0)
    notes = row.get("memory_notes") or []
    if items < 5:
        return False
    return (
        "i don't know" in hyp
        or "no information" in hyp
        or "memory does not contain" in hyp
        or row.get("verdict") == "wrong" and "abstain" in (row.get("verdict_reason", "").lower())
    )


def is_recency_fallback(row: dict[str, Any]) -> bool:
    notes = row.get("memory_notes") or []
    return any("retrieval_fallback_recency" in n for n in notes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--verdict", choices=["correct", "partial", "wrong"], default=None)
    ap.add_argument("--category", default=None)
    ap.add_argument("--show", choices=["miss", "fallback", "all"], default="all")
    ap.add_argument("--limit", type=int, default=20)
    args = ap.parse_args()

    rows = load_rows(Path(args.run_dir))

    # Aggregate
    by_cat = defaultdict(Counter)
    for r in rows:
        by_cat[r["category"]][r["verdict"]] += 1

    n = len(rows)
    counts = Counter(r["verdict"] for r in rows)
    print(f"\n=== {Path(args.run_dir).name} ===")
    print(f"total: {n}")
    print(f"verdicts: correct={counts['correct']} partial={counts['partial']} wrong={counts['wrong']}")
    if n:
        print(f"score: {counts['correct']/n*100:.1f}% correct, "
              f"{(counts['correct']+0.5*counts['partial'])/n*100:.1f}% with partial")

    print("\nPer-category breakdown:")
    for cat in sorted(by_cat):
        cnt = by_cat[cat]
        n_cat = sum(cnt.values())
        print(f"  {cat:30s} n={n_cat} c={cnt['correct']} p={cnt['partial']} w={cnt['wrong']} "
              f"= {cnt['correct']/max(n_cat,1)*100:.1f}%")

    # Failure modes
    misses = [r for r in rows if is_retrieval_miss(r)]
    fallbacks = [r for r in rows if is_recency_fallback(r)]

    print(f"\nFailure modes:")
    print(f"  retrieval miss (>5 items, reader abstained): {len(misses)} / {n} = {len(misses)/max(n,1)*100:.1f}%")
    print(f"  recency fallback (FTS+trigram both empty):   {len(fallbacks)} / {n} = {len(fallbacks)/max(n,1)*100:.1f}%")

    # Filter for display
    display = rows
    if args.verdict:
        display = [r for r in display if r["verdict"] == args.verdict]
    if args.category:
        display = [r for r in display if r["category"] == args.category]
    if args.show == "miss":
        display = [r for r in display if is_retrieval_miss(r)]
    elif args.show == "fallback":
        display = [r for r in display if is_recency_fallback(r)]

    print(f"\nShowing {min(len(display), args.limit)} of {len(display)} matching rows:")
    for r in display[: args.limit]:
        print(f"\n{'-'*60}")
        print(f"Q {r['question_id'][:24]} [{r['category']}] → {r['verdict'].upper()} "
              f"({r.get('total_seconds', 0):.1f}s)")
        print(f"  expected:   {str(r['expected'])[:200]}")
        print(f"  hypothesis: {str(r.get('hypothesis') or '')[:200]}")
        print(f"  reason:     {str(r.get('verdict_reason') or '')[:200]}")
        print(f"  mem stats:  add={r.get('memory_add_calls')} q={r.get('memory_query_calls')} "
              f"items={r.get('memory_items_stored')} q_sec={r.get('memory_query_seconds', 0):.3f}")
        if is_retrieval_miss(r):
            print(f"  >>> RETRIEVAL MISS (>=5 items but abstained)")
        if is_recency_fallback(r):
            print(f"  >>> RECENCY FALLBACK USED")


if __name__ == "__main__":
    main()
