"""Tests for scripts/label_stats.py and scripts/assign_split.py."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import assign_split
import label_stats
from verirag.data.questions import load_questions, validate_eval_questions
from verirag.eval.dups import expand_gold_with_clusters


def _mock_corpus_and_clusters() -> tuple[dict[str, dict], dict[str, str]]:
    passages = [
        {"id": f"fastapi/p{i}::0", "source": "fastapi", "short": i == 0, "in_cluster": i in (1, 2)}
        for i in range(15)
    ] + [
        {"id": f"pydantic/p{i}::0", "source": "pydantic", "short": i == 0, "in_cluster": i in (1, 2)}
        for i in range(15)
    ]
    by_id = {p["id"]: p for p in passages}
    dup_clusters = {
        "fastapi/p1::0": "dup_000",
        "fastapi/p2::0": "dup_000",
        "pydantic/p1::0": "dup_001",
        "pydantic/p2::0": "dup_001",
    }
    return by_id, dup_clusters


def _make_sample_questions() -> list[dict]:
    questions = []
    # Cluster-linked pair in fastapi (same dup cluster, different passage IDs)
    questions.append(
        {
            "qid": "q0001",
            "question": "Q1?",
            "answerable": True,
            "gold_ids": ["fastapi/p1::0"],
            "split": "unassigned",
            "qtype": "single",
        }
    )
    questions.append(
        {
            "qid": "q0002",
            "question": "Q2?",
            "answerable": True,
            "gold_ids": ["fastapi/p2::0"],
            "split": "unassigned",
            "qtype": "paraphrase",
        }
    )
    # Short gold passage question
    questions.append(
        {
            "qid": "q0003",
            "question": "Q3?",
            "answerable": True,
            "gold_ids": ["fastapi/p0::0"],
            "split": "unassigned",
            "qtype": "single",
        }
    )
    # Multi-source multi-passage sharing fastapi/p3::0 with q0005
    questions.append(
        {
            "qid": "q0004",
            "question": "Q4?",
            "answerable": True,
            "gold_ids": ["fastapi/p3::0", "pydantic/p3::0"],
            "split": "unassigned",
            "qtype": "multi",
        }
    )
    questions.append(
        {
            "qid": "q0005",
            "question": "Q5?",
            "answerable": True,
            "gold_ids": ["fastapi/p3::0"],
            "split": "unassigned",
            "qtype": "single",
        }
    )

    idx = 6
    for i in range(4, 14):
        qtype = "paraphrase" if i % 3 == 0 else "single"
        questions.append(
            {
                "qid": f"q{idx:04d}",
                "question": f"FastAPI question {idx}?",
                "answerable": True,
                "gold_ids": [f"fastapi/p{i}::0"],
                "split": "unassigned",
                "qtype": qtype,
            }
        )
        idx += 1

    for i in range(4, 14):
        qtype = "multi" if i >= 11 else ("paraphrase" if i % 3 == 0 else "single")
        golds = [f"pydantic/p{i}::0", f"pydantic/p{i - 4}::0"] if qtype == "multi" else [f"pydantic/p{i}::0"]
        questions.append(
            {
                "qid": f"q{idx:04d}",
                "question": f"Pydantic question {idx}?",
                "answerable": True,
                "gold_ids": golds,
                "split": "unassigned",
                "qtype": qtype,
            }
        )
        idx += 1

    for _ in range(5):
        questions.append(
            {
                "qid": f"q{idx:04d}",
                "question": f"Unanswerable question {idx}?",
                "answerable": False,
                "gold_ids": [],
                "split": "unassigned",
                "qtype": "unanswerable",
            }
        )
        idx += 1

    return questions


def test_label_stats_counts() -> None:
    by_id, dup_clusters = _mock_corpus_and_clusters()
    questions = _make_sample_questions()
    stats = label_stats.compute_label_stats(questions, by_id, dup_clusters)

    assert stats["total"] == len(questions) == 30
    assert stats["answerable"] == {"true": 25, "false": 5}
    assert stats["qtype"]["unanswerable"] == 5
    assert stats["qtype"]["multi"] == 4
    assert stats["source"]["both"] == 1
    assert stats["source"]["none"] == 5
    assert stats["questions_with_in_cluster_gold"] >= 2
    assert stats["questions_with_short_gold"] >= 1


def test_assign_split_stratified_no_leakage_and_deterministic() -> None:
    by_id, dup_clusters = _mock_corpus_and_clusters()
    questions = _make_sample_questions()

    updated_a, summary_a = assign_split.assign_splits(
        questions, dup_clusters=dup_clusters, by_id=by_id, dev_ratio=0.4, seed=42
    )
    updated_b, _ = assign_split.assign_splits(
        questions, dup_clusters=dup_clusters, by_id=by_id, dev_ratio=0.4, seed=42
    )
    assert [q["split"] for q in updated_a] == [q["split"] for q in updated_b]
    assert validate_eval_questions(updated_a, valid_passage_ids=set(by_id.keys())) == []

    # Approximately 40% dev / 60% test
    dev_n = summary_a["split_counts"]["dev"]
    test_n = summary_a["split_counts"]["test"]
    assert dev_n + test_n == 30
    assert 9 <= dev_n <= 15

    # Both cluster-linked questions stay together
    split_by_qid = {q["qid"]: q["split"] for q in updated_a}
    assert split_by_qid["q0001"] == split_by_qid["q0002"]
    # Both questions sharing fastapi/p3::0 stay together
    assert split_by_qid["q0004"] == split_by_qid["q0005"]

    # Zero overlap across expanded gold sets
    dev_gold = expand_gold_with_clusters(
        [gid for q in updated_a if q["split"] == "dev" for gid in q["gold_ids"]],
        dup_clusters,
    )
    test_gold = expand_gold_with_clusters(
        [gid for q in updated_a if q["split"] == "test" for gid in q["gold_ids"]],
        dup_clusters,
    )
    assert dev_gold & test_gold == set()


def test_assign_split_refuses_already_assigned(tmp_path: Path) -> None:
    by_id, dup_clusters = _mock_corpus_and_clusters()
    questions = _make_sample_questions()[:3]
    questions[1]["split"] = "dev"

    with pytest.raises(ValueError, match="already have a split"):
        assign_split.assign_splits(questions, dup_clusters=dup_clusters, by_id=by_id)

    q_path = tmp_path / "questions.jsonl"
    q_path.write_text("\n".join(json.dumps(q) for q in questions) + "\n", encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, "scripts/assign_split.py", "--questions", str(q_path)],
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0


def test_assign_split_cli_writes_splits(tmp_path: Path) -> None:
    by_id, dup_clusters = _mock_corpus_and_clusters()
    questions = _make_sample_questions()

    c_path = tmp_path / "corpus.jsonl"
    c_path.write_text("\n".join(json.dumps(p) for p in by_id.values()) + "\n", encoding="utf-8")
    d_path = tmp_path / "dup_clusters.json"
    d_path.write_text(json.dumps(dup_clusters), encoding="utf-8")
    q_path = tmp_path / "questions.jsonl"
    q_path.write_text("\n".join(json.dumps(q) for q in questions) + "\n", encoding="utf-8")

    proc = subprocess.run(
        [
            sys.executable,
            "scripts/assign_split.py",
            "--questions",
            str(q_path),
            "--corpus",
            str(c_path),
            "--dup-clusters",
            str(d_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Split Assignment Summary" in proc.stdout
    loaded = load_questions(q_path)
    assert all(q["split"] in {"dev", "test"} for q in loaded)


def test_assign_split_rare_strata_guaranteed_with_3_multi_and_10_unanswerable() -> None:
    # Build a 49-question dataset mirroring the real class balance:
    # 3 multi, 10 unanswerable, 15 paraphrase, 21 single (including a cluster-linked pair).
    passages = [
        {"id": f"fastapi/p{i}::0", "source": "fastapi", "short": False, "in_cluster": i in (0, 1)}
        for i in range(30)
    ] + [
        {"id": f"pydantic/p{i}::0", "source": "pydantic", "short": False, "in_cluster": False}
        for i in range(25)
    ]
    by_id = {p["id"]: p for p in passages}
    dup_clusters = {"fastapi/p0::0": "dup_000", "fastapi/p1::0": "dup_000"}

    questions: list[dict] = []
    qid_num = 1
    # 3 multi questions (disjoint gold passages)
    for i in range(3):
        questions.append(
            {
                "qid": f"q{qid_num:04d}",
                "question": f"Multi {qid_num}?",
                "answerable": True,
                "gold_ids": [f"fastapi/p{10 + i}::0", f"pydantic/p{10 + i}::0"],
                "split": "unassigned",
                "qtype": "multi",
            }
        )
        qid_num += 1

    # 10 unanswerable questions
    for _ in range(10):
        questions.append(
            {
                "qid": f"q{qid_num:04d}",
                "question": f"Unanswerable {qid_num}?",
                "answerable": False,
                "gold_ids": [],
                "split": "unassigned",
                "qtype": "unanswerable",
            }
        )
        qid_num += 1

    # 15 paraphrase questions (first two linked by dup_clusters)
    for i in range(15):
        gid = f"fastapi/p{i}::0" if i < 10 else f"pydantic/p{i - 10}::0"
        questions.append(
            {
                "qid": f"q{qid_num:04d}",
                "question": f"Paraphrase {qid_num}?",
                "answerable": True,
                "gold_ids": [gid],
                "split": "unassigned",
                "qtype": "paraphrase",
            }
        )
        qid_num += 1

    # 21 single questions
    for i in range(21):
        gid = f"fastapi/p{15 + i}::0" if i < 15 else f"pydantic/p{15 + (i - 15)}::0"
        questions.append(
            {
                "qid": f"q{qid_num:04d}",
                "question": f"Single {qid_num}?",
                "answerable": True,
                "gold_ids": [gid],
                "split": "unassigned",
                "qtype": "single",
            }
        )
        qid_num += 1

    assert len(questions) == 49

    # Verify across multiple seeds (including seed=42) that every stratum with >=2 groups
    # has >=1 group in both dev and test, proportions match ~40/60, and zero leakage occurs.
    for seed in (0, 1, 7, 42, 99):
        updated, summary = assign_split.assign_splits(
            questions, dup_clusters=dup_clusters, by_id=by_id, dev_ratio=0.4, seed=seed
        )
        assert summary["by_split_qtype"]["dev"]["multi"] >= 1
        assert summary["by_split_qtype"]["test"]["multi"] >= 1
        assert summary["by_split_qtype"]["dev"]["unanswerable"] == 4
        assert summary["by_split_qtype"]["test"]["unanswerable"] == 6
        assert summary["by_split_qtype"]["dev"]["paraphrase"] >= 1
        assert summary["by_split_qtype"]["test"]["paraphrase"] >= 1
        assert summary["by_split_qtype"]["dev"]["single"] >= 1
        assert summary["by_split_qtype"]["test"]["single"] >= 1
        assert 18 <= summary["split_counts"]["dev"] <= 21

        dev_gold = expand_gold_with_clusters(
            [gid for q in updated if q["split"] == "dev" for gid in q["gold_ids"]],
            dup_clusters,
        )
        test_gold = expand_gold_with_clusters(
            [gid for q in updated if q["split"] == "test" for gid in q["gold_ids"]],
            dup_clusters,
        )
        assert dev_gold & test_gold == set()

    # Verify determinism
    upd_1, _ = assign_split.assign_splits(questions, dup_clusters=dup_clusters, by_id=by_id, dev_ratio=0.4, seed=42)
    upd_2, _ = assign_split.assign_splits(questions, dup_clusters=dup_clusters, by_id=by_id, dev_ratio=0.4, seed=42)
    assert [q["split"] for q in upd_1] == [q["split"] for q in upd_2]
