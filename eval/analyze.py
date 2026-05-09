"""Aggregate JSONL run outputs into per-system / per-category / per-reader scores.

Usage:
    python eval/analyze.py results/2026-05-09-204732-nex-qwen3_8b
    python eval/analyze.py results/             # walks all subdirs

Writes:
    {run_dir}/summary.csv  (one CSV per run)
    {run_dir}/per_category.json (verdict counts by category)
    A console-pretty table when run on multiple runs.
"""
from __future__ import annotations
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def load_run(run_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    meta_path = run_dir / "run_meta.json"
    per_q_path = run_dir / "per_question.jsonl"
    if not (meta_path.exists() and per_q_path.exists()):
        return {}, []
    meta = json.loads(meta_path.read_text())
    rows = [json.loads(line) for line in per_q_path.read_text().splitlines() if line.strip()]
    return meta, rows


def summarize(meta: dict[str, Any], rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {**meta, "n": 0, "score": None}
    counts = Counter(r["verdict"] for r in rows)
    by_cat: dict[str, Counter] = defaultdict(Counter)
    for r in rows:
        by_cat[r["category"]][r["verdict"]] += 1
    score = round(100 * counts.get("correct", 0) / n, 2)
    score_with_partial = round(
        100 * (counts.get("correct", 0) + 0.5 * counts.get("partial", 0)) / n, 2
    )
    avg_total = sum(r.get("total_seconds", 0) for r in rows) / n
    avg_reader = sum(r.get("reader_seconds", 0) for r in rows) / n
    avg_judge = sum(r.get("judge_seconds", 0) for r in rows) / n
    return {
        "run_id": meta.get("run_id"),
        "system": meta.get("system"),
        "reader": meta.get("reader"),
        "judge": meta.get("judge"),
        "judge_model": meta.get("judge_model"),
        "n": n,
        "correct": counts.get("correct", 0),
        "partial": counts.get("partial", 0),
        "wrong": counts.get("wrong", 0),
        "score": score,
        "score_with_partial": score_with_partial,
        "avg_total_seconds": round(avg_total, 2),
        "avg_reader_seconds": round(avg_reader, 2),
        "avg_judge_seconds": round(avg_judge, 2),
        "by_category": {
            cat: {v: c for v, c in cnt.items()}
            for cat, cnt in by_cat.items()
        },
    }


def write_csv(run_dir: Path, summary: dict[str, Any]):
    csv_path = run_dir / "summary.csv"
    with csv_path.open("w") as f:
        w = csv.writer(f)
        w.writerow([
            "run_id", "system", "reader", "judge", "judge_model",
            "n", "correct", "partial", "wrong",
            "score_percent", "score_with_partial_percent",
            "avg_total_seconds", "avg_reader_seconds", "avg_judge_seconds",
        ])
        w.writerow([
            summary["run_id"], summary["system"], summary["reader"],
            summary["judge"], summary["judge_model"],
            summary["n"], summary["correct"], summary["partial"], summary["wrong"],
            summary["score"], summary["score_with_partial"],
            summary["avg_total_seconds"],
            summary["avg_reader_seconds"], summary["avg_judge_seconds"],
        ])
    cat_path = run_dir / "per_category.json"
    cat_path.write_text(json.dumps(summary["by_category"], indent=2))
    return csv_path, cat_path


def print_table(summaries: list[dict[str, Any]]):
    if not summaries:
        print("No runs found.")
        return
    print(f"{'system':<10} {'reader':<14} {'n':>4} {'score%':>7} {'+part%':>7} {'avg_s':>7}")
    print("-" * 56)
    for s in sorted(summaries, key=lambda x: (x.get("system") or "", x.get("reader") or "")):
        print(
            f"{(s.get('system') or '?'):<10} "
            f"{(s.get('reader') or '?'):<14} "
            f"{s.get('n', 0):>4} "
            f"{(s.get('score') or 0):>6.1f} "
            f"{(s.get('score_with_partial') or 0):>6.1f} "
            f"{(s.get('avg_total_seconds') or 0):>6.1f}"
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path", help="Run dir or parent dir holding multiple runs")
    args = ap.parse_args()

    p = Path(args.path)
    summaries: list[dict[str, Any]] = []

    if (p / "run_meta.json").exists():
        meta, rows = load_run(p)
        s = summarize(meta, rows)
        summaries.append(s)
        write_csv(p, s)
        print(f"\n=== {s['run_id']} ===")
        print(json.dumps(s, indent=2))
    else:
        # Walk subdirs
        for sub in sorted(p.iterdir()):
            if not sub.is_dir():
                continue
            if not (sub / "run_meta.json").exists():
                continue
            meta, rows = load_run(sub)
            s = summarize(meta, rows)
            summaries.append(s)
            write_csv(sub, s)
        print_table(summaries)


if __name__ == "__main__":
    main()
