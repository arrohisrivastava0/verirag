"""Tests for near-duplicate gold-set expansion."""

from verirag.eval.dups import cluster_members, expand_gold_with_clusters


def test_expand_gold_with_clusters_adds_siblings() -> None:
    dup_clusters = {
        "fastapi/a::1": "dup_000",
        "fastapi/a::5": "dup_000",
        "fastapi/b::2": "dup_001",
        "fastapi/b::9": "dup_001",
    }
    expanded = expand_gold_with_clusters(["fastapi/a::1", "pydantic/c::0"], dup_clusters)
    assert expanded == {"fastapi/a::1", "fastapi/a::5", "pydantic/c::0"}


def test_expand_gold_with_clusters_empty_or_unclustered() -> None:
    dup_clusters = {"fastapi/a::1": "dup_000", "fastapi/a::5": "dup_000"}
    assert expand_gold_with_clusters([], dup_clusters) == set()
    assert expand_gold_with_clusters(["pydantic/x::0"], dup_clusters) == {"pydantic/x::0"}


def test_cluster_members_groups_correctly() -> None:
    dup_clusters = {"p1": "c1", "p2": "c1", "p3": "c2"}
    assert cluster_members(dup_clusters) == {"c1": {"p1", "p2"}, "c2": {"p3"}}
