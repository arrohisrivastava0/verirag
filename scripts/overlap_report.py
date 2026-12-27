"""Post-hoc lexical overlap report for labeled questions with gold passages."""

from __future__ import annotations

import argparse
import csv
import math
import statistics
from pathlib import Path
from typing import Any

from verirag.data.overlap import compute_overlap_metrics
from verirag.data.questions import load_corpus, load_questions


def _percentile(values: list[float], p: float) -> float:
    """Compute p-quantile (0..1) using linear interpolation on sorted values."""
    if not values:
        return 0.0
    xs = sorted(values)
    if len(xs) == 1:
        return float(xs[0])
    pos = (len(xs) - 1) * p
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(xs[lo])
    frac = pos - lo
    return float(xs[lo] * (1.0 - frac) + xs[hi] * frac)


def _distribution(values: list[float]) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "median": 0.0, "p90": 0.0}
    return {
        "mean": round(statistics.mean(values), 4),
        "median": round(statistics.median(values), 4),
        "p90": round(_percentile(values, 0.90), 4),
    }


def build_overlap_report(
    questions_path: Path,
    corpus_path: Path,
    output_path: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Compute per-question overlap_content and longest_shared_run against gold passages."""
    questions = load_questions(questions_path)
    _, by_id = load_corpus(corpus_path)

    rows: list[dict[str, Any]] = []
    for q in questions:
        gold_ids = [str(gid) for gid in q.get("gold_ids", [])]
        if not gold_ids:
            continue
        missing = [gid for gid in gold_ids if gid not in by_id]
        if missing:
            raise ValueError(f"Question {q.get('qid')} references unknown gold_ids: {missing}")

        passage_texts = [by_id[gid]["text"] for gid in gold_ids]
        metrics = compute_overlap_metrics(str(q.get("question", "")), passage_texts)
        rows.append(
            {
                "qid": str(q.get("qid", "")),
                "qtype": str(q.get("qtype", "")),
                "split": str(q.get("split", "")),
                "origin": str(q.get("origin", "")),
                "gold_ids": ";".join(gold_ids),
                "overlap_content": metrics["overlap_content"],
                "longest_shared_run": metrics["longest_shared_run"],
                "overlap_flag": metrics["overlap_flag"],
            }
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "qid",
        "qtype",
        "split",
        "origin",
        "gold_ids",
        "overlap_content",
        "longest_shared_run",
        "overlap_flag",
    ]
    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    summary = {
        "total_with_gold": len(rows),
        "flagged_count": sum(1 for r in rows if r["overlap_flag"]),
        "overlap_content": _distribution([float(r["overlap_content"]) for r in rows]),
        "longest_shared_run": _distribution([float(r["longest_shared_run"]) for r in rows]),
    }
    return rows, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute post-hoc gold overlap report for questions.jsonl.")
    parser.add_argument("--questions", default="data/questions.jsonl", help="Path to questions.jsonl.")
    parser.add_argument("--corpus", default="data/corpus.jsonl", help="Path to corpus.jsonl.")
    parser.add_argument("--output", default="results/overlap_report.csv", help="Output CSV report path.")
    args = parser.parse_args()

    _, summary = build_overlap_report(
        questions_path=Path(args.questions),
        corpus_path=Path(args.corpus),
        output_path=Path(args.output),
    )
    print(f"Questions with gold passages: {summary['total_with_gold']}")
    print(f"Flagged (run>=5 or overlap>0.70): {summary['flagged_count']}")
    print(f"overlap_content distribution:    {summary['overlap_content']}")
    print(f"longest_shared_run distribution: {summary['longest_shared_run']}")
    print(f"Saved per-question report to {args.output}")


if __name__ == "__main__":
    main()
