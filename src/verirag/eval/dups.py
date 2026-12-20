"""Near-duplicate cluster helpers for evaluation."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path


def load_dup_clusters(path: str | Path) -> dict[str, str]:
    """Load passage_id -> cluster_id mapping from JSON."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def cluster_members(dup_clusters: dict[str, str]) -> dict[str, set[str]]:
    """Invert passage_id -> cluster_id into cluster_id -> set of passage_ids."""
    groups: dict[str, set[str]] = defaultdict(set)
    for passage_id, cluster_id in dup_clusters.items():
        groups[cluster_id].add(passage_id)
    return dict(groups)


def expand_gold_with_clusters(
    gold_ids: Iterable[str],
    dup_clusters: dict[str, str],
) -> set[str]:
    """Expand a gold passage ID set to include all passages in the same clusters."""
    groups = cluster_members(dup_clusters)
    expanded: set[str] = set(gold_ids)
    for pid in list(expanded):
        cid = dup_clusters.get(pid)
        if cid is not None:
            expanded.update(groups[cid])
    return expanded
