"""Print summary statistics for labeled VeriRAG questions."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from verirag.data.questions import VALID_QTYPES, load_corpus, load_questions
from verirag.eval.dups import load_dup_clusters


def _question_source(
    q: dict[str, Any],
    by_id: dict[str, dict[str, Any]],
) -> str:
    gold_ids = q.get("gold_ids", [])
    if not gold_ids:
        return "none"
    sources = {str(by_id[gid]["source"]) for gid in gold_ids if gid in by_id}
    if not sources:
        return "unknown"
    if len(sources) == 1:
        return next(iter(sources))
    return "both"


def compute_label_stats(
    questions: list[dict[str, Any]],
    by_id: dict[str, dict[str, Any]],
    dup_clusters: dict[str, str],
) -> dict[str, Any]:
    """Compute counts by qtype, source, answerable, duplicate cluster, and short flags."""
    qtype_counts: Counter[str] = Counter({qt: 0 for qt in VALID_QTYPES})
    answerable_counts: Counter[str] = Counter({"true": 0, "false": 0})
    source_counts: Counter[str] = Counter()
    split_counts: Counter[str] = Counter()
    origin_counts: Counter[str] = Counter()

    in_cluster_questions = 0
    short_gold_questions = 0

    for q in questions:
        qt = str(q.get("qtype", ""))
        qtype_counts[qt] += 1

        ans_key = "true" if q.get("answerable") is True else "false"
        answerable_counts[ans_key] += 1

        split_counts[str(q.get("split", ""))] += 1
        if "origin" in q:
            origin_counts[str(q["origin"])] += 1
        source_counts[_question_source(q, by_id)] += 1

        gold_ids = q.get("gold_ids", [])
        has_cluster = any(
            gid in dup_clusters or bool(by_id.get(gid, {}).get("in_cluster", False))
            for gid in gold_ids
        )
        has_short = any(bool(by_id.get(gid, {}).get("short", False)) for gid in gold_ids)
        if has_cluster:
            in_cluster_questions += 1
        if has_short:
            short_gold_questions += 1

    total = len(questions)
    ans_total = answerable_counts["true"]
    para_share = (qtype_counts["paraphrase"] / ans_total) if ans_total else 0.0
    unans_share = (qtype_counts["unanswerable"] / total) if total else 0.0

    return {
        "total": total,
        "qtype": dict(qtype_counts),
        "answerable": dict(answerable_counts),
        "source": dict(sorted(source_counts.items())),
        "split": dict(sorted(split_counts.items())),
        "origin": dict(sorted(origin_counts.items())),
        "questions_with_in_cluster_gold": in_cluster_questions,
        "questions_with_short_gold": short_gold_questions,
        "paraphrase_share_of_answerable": round(para_share, 4),
        "unanswerable_share_of_total": round(unans_share, 4),
    }


def format_label_stats(stats: dict[str, Any]) -> str:
    """Format label stats dictionary into human-readable lines."""
    lines = [
        f"Total questions: {stats['total']}",
        f"By qtype:        {stats['qtype']}",
        f"By answerable:   {stats['answerable']}",
        f"By source:       {stats['source']}",
        f"By split:        {stats['split']}",
        f"By origin:       {stats['origin']}",
        f"Gold in cluster: {stats['questions_with_in_cluster_gold']}",
        f"Gold is short:   {stats['questions_with_short_gold']}",
        f"Paraphrase % (of answerable): {stats['paraphrase_share_of_answerable'] * 100:.1f}%",
        f"Unanswerable % (of total):    {stats['unanswerable_share_of_total'] * 100:.1f}%",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Print statistics on labeled VeriRAG questions.")
    parser.add_argument("--questions", default="data/questions.jsonl", help="Path to questions.jsonl.")
    parser.add_argument("--corpus", default="data/corpus.jsonl", help="Path to corpus.jsonl.")
    parser.add_argument("--dup-clusters", default="data/dup_clusters.json", help="Path to dup_clusters.json.")
    parser.add_argument("--json", action="store_true", help="Output JSON instead of text.")
    args = parser.parse_args()

    questions = load_questions(Path(args.questions))
    _, by_id = load_corpus(Path(args.corpus)) if Path(args.corpus).is_file() else ([], {})
    dup_clusters = load_dup_clusters(Path(args.dup_clusters)) if Path(args.dup_clusters).is_file() else {}

    stats = compute_label_stats(questions, by_id, dup_clusters)
    if args.json:
        print(json.dumps(stats, indent=2))
    else:
        print(format_label_stats(stats))


if __name__ == "__main__":
    main()
