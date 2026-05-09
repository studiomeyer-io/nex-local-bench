"""Extract a stratified 50-question subset from longmemeval_oracle.json.

The full Oracle set has 500 questions across 6 question_types with uneven counts:
    knowledge-update          : 78
    multi-session             : 133
    single-session-assistant  : 56
    single-session-preference : 30
    single-session-user       : 70
    temporal-reasoning        : 133

We sample proportional to category size (rounded), aiming for ~50 total.
Seed is fixed so the subset is reproducible.

Usage:
    python eval/sample_oracle.py
    python eval/sample_oracle.py --seed 42 --total 50
"""
from __future__ import annotations
import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
ORACLE_PATH = REPO_ROOT.parent / "LongMemEval" / "data" / "longmemeval_oracle.json"
OUTPUT_PATH = REPO_ROOT / "data" / "oracle_50q_stratified.json"


def stratified_sample(data: list[dict], total: int, seed: int) -> list[dict]:
    """Proportionally sample `total` items across question_type categories."""
    by_type: dict[str, list[dict]] = defaultdict(list)
    for q in data:
        by_type[q["question_type"]].append(q)

    counts = {t: len(qs) for t, qs in by_type.items()}
    n_total = sum(counts.values())

    # Largest-Remainder method to get exact `total` while respecting proportions.
    raw_share = {t: total * c / n_total for t, c in counts.items()}
    floor_share = {t: int(s) for t, s in raw_share.items()}
    remainder = total - sum(floor_share.values())
    # Distribute leftover slots to categories with largest fractional remainder.
    fractional = sorted(
        ((raw_share[t] - floor_share[t], t) for t in raw_share),
        reverse=True,
    )
    for _, t in fractional[:remainder]:
        floor_share[t] += 1

    rng = random.Random(seed)
    sampled: list[dict] = []
    for t, n in sorted(floor_share.items()):
        pool = by_type[t]
        # Sort by question_id first to make sampling deterministic regardless of
        # original list order.
        pool_sorted = sorted(pool, key=lambda q: q["question_id"])
        chosen = rng.sample(pool_sorted, n)
        sampled.extend(chosen)

    return sampled


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--total", type=int, default=50)
    ap.add_argument("--seed", type=int, default=20260509)
    ap.add_argument("--input", default=str(ORACLE_PATH))
    ap.add_argument("--output", default=str(OUTPUT_PATH))
    args = ap.parse_args()

    in_path = Path(args.input)
    if not in_path.exists():
        raise SystemExit(
            f"ERROR: {in_path} missing.\n"
            f"Run: cd /home/simple/projects/LongMemEval/data && "
            f"wget https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/"
            f"resolve/main/longmemeval_oracle.json"
        )

    with in_path.open() as f:
        data = json.load(f)

    print(f"Loaded {len(data)} questions from {in_path.name}")
    print("Original distribution:")
    for t, c in sorted(Counter(q["question_type"] for q in data).items()):
        print(f"  {t}: {c}")

    sample = stratified_sample(data, args.total, args.seed)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        json.dump(sample, f, indent=2)

    print(f"\nWrote {len(sample)} questions to {out_path}")
    print("Sampled distribution:")
    for t, c in sorted(Counter(q["question_type"] for q in sample).items()):
        print(f"  {t}: {c}")
    # Quick stats
    sessions = sum(len(q["haystack_sessions"]) for q in sample)
    turns = sum(
        sum(len(s) for s in q["haystack_sessions"])
        for q in sample
    )
    print(f"\nTotal haystack sessions: {sessions}")
    print(f"Total haystack turns: {turns}")
    print(f"Mean sessions/question: {sessions/len(sample):.1f}")
    print(f"Mean turns/session: {turns/sessions:.1f}")


if __name__ == "__main__":
    main()
