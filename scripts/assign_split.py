"""Assign deterministic group-aware stratified dev/test splits after labeling.

Run ONLY after labeling is finished and BEFORE any retrieval experiments.
Refuses to run if any question already has a split assigned (split != 'unassigned').
Guarantees no gold passage and no member of its duplicate cluster appears in both dev and test.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from verirag.data.questions import (
    PRE_SPLIT_VALUE,
    VALID_QTYPES,
    load_corpus,
    load_questions,
    validate_annotation_questions,
    validate_eval_questions,
)
from verirag.eval.dups import expand_gold_with_clusters, load_dup_clusters


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def _build_connected_components(
    questions: list[dict[str, Any]],
    dup_clusters: dict[str, str],
) -> list[list[int]]:
    """Group question indices sharing any gold passage or duplicate cluster."""
    uf = _UnionFind(len(questions))
    key_to_first_q: dict[str, int] = {}

    for idx, q in enumerate(questions):
        for gid in q.get("gold_ids", []):
            canonical_key = dup_clusters.get(gid, gid)
            if canonical_key in key_to_first_q:
                uf.union(idx, key_to_first_q[canonical_key])
            else:
                key_to_first_q[canonical_key] = idx

    groups: dict[int, list[int]] = defaultdict(list)
    for idx in range(len(questions)):
        groups[uf.find(idx)].append(idx)
    return [sorted(idxs) for idxs in groups.values()]


def _answerable_sources(q: dict[str, Any], by_id: dict[str, dict[str, Any]]) -> set[str]:
    if not q.get("answerable") or not by_id:
        return set()
    return {str(by_id[gid]["source"]) for gid in q.get("gold_ids", []) if gid in by_id}


def assign_splits(
    questions: list[dict[str, Any]],
    dup_clusters: dict[str, str],
    by_id: dict[str, dict[str, Any]] | None = None,
    dev_ratio: float = 0.4,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Assign dev/test splits deterministically without cross-split gold/cluster leakage."""
    if not questions:
        raise ValueError("Cannot assign splits on an empty question list.")

    already_assigned = [
        q.get("qid") for q in questions if q.get("split") != PRE_SPLIT_VALUE
    ]
    if already_assigned:
        raise ValueError(
            f"Refusing to run: {len(already_assigned)} question(s) already have a split "
            f"(first few: {already_assigned[:5]})."
        )

    valid_ids = set(by_id.keys()) if by_id else None
    pre_errors = validate_annotation_questions(questions, valid_passage_ids=valid_ids)
    if pre_errors:
        raise ValueError(f"Questions failed pre-split validation: {pre_errors[:5]}")

    by_id = by_id or {}
    components = _build_connected_components(questions, dup_clusters)

    rng = random.Random(seed)
    total_n = len(questions)
    target_dev_total = dev_ratio * total_n
    total_qt = Counter(q["qtype"] for q in questions)
    target_dev_qt = {qt: dev_ratio * total_qt[qt] for qt in VALID_QTYPES}

    total_src: Counter[str] = Counter()
    for q in questions:
        for s in _answerable_sources(q, by_id):
            total_src[s] += 1
    target_dev_src = {s: dev_ratio * cnt for s, cnt in total_src.items()}

    # Order strata from rarest to most common; assign each connected component
    # to the rarest qtype present in that component so rare groups are never
    # starved by global total-size rounding.
    strata_order = sorted(
        VALID_QTYPES,
        key=lambda qt: (total_qt[qt], VALID_QTYPES.index(qt)),
    )
    stratum_rank = {qt: rank for rank, qt in enumerate(strata_order)}
    comps_by_stratum: dict[str, list[list[int]]] = defaultdict(list)
    for comp in components:
        rarest_qt = min(
            (questions[i]["qtype"] for i in comp),
            key=lambda qt: stratum_rank[qt],
        )
        comps_by_stratum[rarest_qt].append(comp)

    non_empty_strata = [qt for qt in strata_order if comps_by_stratum[qt]]

    dev_total = 0
    dev_qt: Counter[str] = Counter()
    dev_src: Counter[str] = Counter()
    split_for_idx: dict[int, str] = {}

    for stratum_idx, qt in enumerate(non_empty_strata):
        stratum_comps = list(comps_by_stratum[qt])
        rng.shuffle(stratum_comps)
        # Assign larger indivisible connected components first while preserving shuffled tie order
        stratum_comps.sort(key=len, reverse=True)

        is_fill_stratum = stratum_idx == len(non_empty_strata) - 1
        groups_in_dev = 0
        groups_in_test = 0
        enforce_both_splits = len(stratum_comps) >= 2 and 0.0 < dev_ratio < 1.0

        for pos, comp in enumerate(stratum_comps):
            comp_qt = Counter(questions[i]["qtype"] for i in comp)
            comp_src: Counter[str] = Counter()
            for i in comp:
                for s in _answerable_sources(questions[i], by_id):
                    comp_src[s] += 1

            remaining_after = len(stratum_comps) - (pos + 1)
            if enforce_both_splits and groups_in_dev == 0 and remaining_after == 0:
                chosen = "dev"
            elif enforce_both_splits and groups_in_test == 0 and remaining_after == 0:
                chosen = "test"
            else:
                dev_stratum_cost = (dev_qt[qt] + comp_qt[qt] - target_dev_qt[qt]) ** 2
                test_stratum_cost = (dev_qt[qt] - target_dev_qt[qt]) ** 2

                dev_total_cost = (dev_total + len(comp) - target_dev_total) ** 2
                test_total_cost = (dev_total - target_dev_total) ** 2

                dev_src_cost = sum(
                    (dev_src[s] + comp_src[s] - target_dev_src[s]) ** 2 for s in total_src
                )
                test_src_cost = sum(
                    (dev_src[s] - target_dev_src[s]) ** 2 for s in total_src
                )

                if is_fill_stratum:
                    dev_key = (dev_total_cost, dev_stratum_cost, dev_src_cost)
                    test_key = (test_total_cost, test_stratum_cost, test_src_cost)
                else:
                    dev_key = (dev_stratum_cost, dev_total_cost, dev_src_cost)
                    test_key = (test_stratum_cost, test_total_cost, test_src_cost)

                if dev_key < test_key:
                    chosen = "dev"
                elif test_key < dev_key:
                    chosen = "test"
                else:
                    chosen = "dev" if rng.random() < dev_ratio else "test"

            if chosen == "dev":
                dev_total += len(comp)
                dev_qt.update(comp_qt)
                dev_src.update(comp_src)
                groups_in_dev += 1
            else:
                groups_in_test += 1

            for idx in comp:
                split_for_idx[idx] = chosen

    updated = [
        {**q, "split": split_for_idx[idx]} for idx, q in enumerate(questions)
    ]

    post_errors = validate_eval_questions(updated, valid_passage_ids=valid_ids)
    if post_errors:
        raise RuntimeError(f"Post-split validation failed: {post_errors[:5]}")

    # Verify zero overlap across expanded gold sets
    dev_gold = expand_gold_with_clusters(
        [gid for q in updated if q["split"] == "dev" for gid in q["gold_ids"]],
        dup_clusters,
    )
    test_gold = expand_gold_with_clusters(
        [gid for q in updated if q["split"] == "test" for gid in q["gold_ids"]],
        dup_clusters,
    )
    overlap = dev_gold & test_gold
    if overlap:
        raise RuntimeError(f"Split leakage detected across expanded gold sets: {sorted(overlap)[:5]}")

    split_counts = Counter(q["split"] for q in updated)
    by_split_qtype = {
        sp: dict(Counter(q["qtype"] for q in updated if q["split"] == sp))
        for sp in ("dev", "test")
    }
    by_split_answerable = {
        sp: dict(Counter(str(q["answerable"]).lower() for q in updated if q["split"] == sp))
        for sp in ("dev", "test")
    }

    summary = {
        "total": total_n,
        "seed": seed,
        "dev_ratio_target": dev_ratio,
        "connected_components": len(components),
        "non_singleton_component_sizes": [len(c) for c in components if len(c) > 1],
        "split_counts": dict(split_counts),
        "by_split_qtype": by_split_qtype,
        "by_split_answerable": by_split_answerable,
    }
    return updated, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Assign group-aware stratified dev/test splits.")
    parser.add_argument("--questions", default="data/questions.jsonl", help="Path to questions.jsonl.")
    parser.add_argument("--dup-clusters", default="data/dup_clusters.json", help="Path to dup_clusters.json.")
    parser.add_argument("--corpus", default="data/corpus.jsonl", help="Path to corpus.jsonl.")
    parser.add_argument("--dev-ratio", type=float, default=0.4, help="Target dev fraction (default 0.4).")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed.")
    parser.add_argument("--dry-run", action="store_true", help="Compute and print without overwriting file.")
    args = parser.parse_args()

    q_path = Path(args.questions)
    questions = load_questions(q_path)
    dup_clusters = load_dup_clusters(Path(args.dup_clusters)) if Path(args.dup_clusters).is_file() else {}
    _, by_id = load_corpus(Path(args.corpus)) if Path(args.corpus).is_file() else ([], {})

    updated, summary = assign_splits(
        questions=questions,
        dup_clusters=dup_clusters,
        by_id=by_id,
        dev_ratio=args.dev_ratio,
        seed=args.seed,
    )

    if not args.dry_run:
        with q_path.open("w", encoding="utf-8") as f:
            for rec in updated:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print("=== Split Assignment Summary ===")
    print(f"Total questions: {summary['total']}")
    print(f"Connected components: {summary['connected_components']}")
    print(f"Non-singleton component sizes: {summary['non_singleton_component_sizes']}")
    dev_n = summary["split_counts"].get("dev", 0)
    test_n = summary["split_counts"].get("test", 0)
    print(f"dev:  {dev_n} ({dev_n / summary['total'] * 100:.1f}%)")
    print(f"test: {test_n} ({test_n / summary['total'] * 100:.1f}%)")
    print(f"By split & qtype:      {summary['by_split_qtype']}")
    print(f"By split & answerable: {summary['by_split_answerable']}")
    if args.dry_run:
        print("(dry-run: file not modified)")


if __name__ == "__main__":
    main()
