"""Tests for scripts/draft_candidates.py and label_cli.py review mode."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import draft_candidates
import label_cli
from verirag.data.questions import load_questions, validate_annotation_questions


def _mock_corpus_file(tmp_path: Path) -> Path:
    passages = []
    # Eligible fastapi passages across multiple pages/sections
    for i in range(16):
        passages.append(
            {
                "id": f"fastapi/page_{i // 4}::{i % 4}",
                "source": "fastapi",
                "title": f"FastAPI Topic {i // 4} > Section {i % 4}",
                "text": (
                    f"FastAPI dependency injection middleware validation feature {i} handles "
                    f"async request lifecycle cleanly with typed parameters and OpenAPI schema generation."
                ),
                "source_path": f"docs/en/docs/page_{i // 4}.md",
                "commit_hash": "abc",
                "short": False,
                "in_cluster": False,
            }
        )
    # Eligible pydantic passages
    for i in range(10):
        passages.append(
            {
                "id": f"pydantic/page_{i // 3}::{i % 3}",
                "source": "pydantic",
                "title": f"Pydantic Topic {i // 3} > Section {i % 3}",
                "text": (
                    f"Pydantic ConfigDict strict validation serialization model {i} enforces "
                    f"type coercion rules and custom validators during parsing."
                ),
                "source_path": f"docs/page_{i // 3}.md",
                "commit_hash": "def",
                "short": False,
                "in_cluster": False,
            }
        )
    # Short, clustered, and mostly-code passages that MUST be skipped by sampling
    passages.append(
        {
            "id": "fastapi/short::0",
            "source": "fastapi",
            "title": "Short",
            "text": "Too short.",
            "source_path": "docs/en/docs/short.md",
            "commit_hash": "abc",
            "short": True,
            "in_cluster": False,
        }
    )
    passages.append(
        {
            "id": "pydantic/cluster::0",
            "source": "pydantic",
            "title": "Clustered",
            "text": "This duplicate passage is inside a cluster and must not be sampled directly.",
            "source_path": "docs/cluster.md",
            "commit_hash": "def",
            "short": False,
            "in_cluster": True,
        }
    )
    passages.append(
        {
            "id": "fastapi/mostly_code::0",
            "source": "fastapi",
            "title": "Mostly Code",
            "text": (
                "Brief intro.\n\n```python\n"
                + " ".join(f"x{i} = {i}" for i in range(30))
                + "\n```"
            ),
            "source_path": "docs/en/docs/mostly_code.md",
            "commit_hash": "abc",
            "short": False,
            "in_cluster": False,
        }
    )

    path = tmp_path / "corpus.jsonl"
    path.write_text("\n".join(json.dumps(p) for p in passages) + "\n", encoding="utf-8")
    return path


def test_sampling_skips_short_cluster_and_mostly_code_and_balances_sources(tmp_path: Path) -> None:
    corpus_path = _mock_corpus_file(tmp_path)
    passages = [json.loads(l) for l in corpus_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    sampled = draft_candidates.sample_single_passages(
        passages, count=20, fastapi_ratio=0.65, paraphrase_ratio=0.40, seed=42
    )
    assert len(sampled) == 20
    ids = [p["id"] for p, _ in sampled]
    assert "fastapi/short::0" not in ids
    assert "pydantic/cluster::0" not in ids
    assert "fastapi/mostly_code::0" not in ids

    fa_count = sum(1 for p, _ in sampled if p["source"] == "fastapi")
    py_count = sum(1 for p, _ in sampled if p["source"] == "pydantic")
    para_count = sum(1 for _, qt in sampled if qt == "paraphrase")
    assert fa_count == 13
    assert py_count == 7
    assert para_count == 8
    assert not hasattr(draft_candidates, "sample_multi_pairs")


def test_generate_candidates_writes_only_candidates_and_caches_sqlite(tmp_path: Path) -> None:
    corpus_path = _mock_corpus_file(tmp_path)
    out_path = tmp_path / "candidates.jsonl"
    cache_db = tmp_path / "llm_cache.sqlite"
    questions_path = tmp_path / "questions.jsonl"

    call_counter = [0]

    def fake_llm(**kwargs):
        call_counter[0] += 1
        return {
            "response_text": f"What happens during endpoint startup when input schema checks run {call_counter[0]}?",
            "prompt_tokens": 50,
            "completion_tokens": 15,
            "reasoning_tokens": 4,
            "total_tokens": 65,
        }

    logs_1: list[str] = []
    cands_1, stats_1 = draft_candidates.generate_candidates(
        corpus_path=corpus_path,
        output_path=out_path,
        cache_db_path=cache_db,
        single_count=7,
        unanswerable_count=3,
        seed=42,
        llm_fn=fake_llm,
        output_fn=logs_1.append,
    )

    assert not questions_path.exists()
    assert out_path.is_file()
    assert len(cands_1) == 10
    assert stats_1["live_calls"] == 10
    assert stats_1["cache_hits"] == 0
    assert stats_1["initial_rejected"] == 0
    assert stats_1["dropped"] == 0
    assert stats_1["total_tokens"] == 650

    for c in cands_1:
        assert c["status"] == "pending"
        assert c["draft_model"] == draft_candidates.DEFAULT_MODEL
        if c["suggested_qtype"] == "unanswerable":
            assert c["suggested_gold_ids"] == []
            assert "source_passage_text" not in c
            assert 1 <= len(c["keyword_hits"]) <= 3
        else:
            assert len(c["suggested_gold_ids"]) == 1
            assert isinstance(c["source_passage_text"], str) and c["source_passage_text"]
            assert c["filter"]["passed"] is True
            assert "keyword_hits" not in c

    # Second run with same seed must hit SQLite cache completely
    logs_2: list[str] = []
    cands_2, stats_2 = draft_candidates.generate_candidates(
        corpus_path=corpus_path,
        output_path=out_path,
        cache_db_path=cache_db,
        single_count=7,
        unanswerable_count=3,
        seed=42,
        llm_fn=fake_llm,
        output_fn=logs_2.append,
    )
    assert call_counter[0] == 10
    assert stats_2["live_calls"] == 0
    assert stats_2["cache_hits"] == 10
    assert [c["question"] for c in cands_2] == [c["question"] for c in cands_1]


def test_filter_rejects_overlap_regenerates_once_and_drops(tmp_path: Path) -> None:
    passage_text = (
        "FastAPI dependency injection handles async request lifecycle cleanly "
        "with typed parameters and OpenAPI schema generation."
    )
    # 3-gram overlap must fail both single and paraphrase
    ok_3gram, info_3gram = draft_candidates.check_candidate_filter(
        "When does async request lifecycle run in routes?",
        passage_text,
        "single",
    )
    assert not ok_3gram
    assert any("3gram_overlap" in r for r in info_3gram["reasons"])

    # 40% content overlap (2/5 words: fastapi, async) passes single (<=50%) but fails paraphrase (<=35%)
    q_40 = "How does FastAPI configure async worker tasks?"
    ok_single, _ = draft_candidates.check_candidate_filter(q_40, passage_text, "single")
    ok_para, info_para = draft_candidates.check_candidate_filter(q_40, passage_text, "paraphrase")
    assert ok_single is True
    assert ok_para is False
    assert any("content_overlap" in r for r in info_para["reasons"])

    # End-to-end: 2 single jobs; job 1 passes on retry, job 2 fails twice and is dropped
    corpus_path = _mock_corpus_file(tmp_path)
    out_path = tmp_path / "candidates.jsonl"
    cache_db = tmp_path / "llm_cache.sqlite"
    calls = [0]

    def fake_llm(**kwargs):
        calls[0] += 1
        user_prompt = kwargs["user_prompt"]
        if "RETRY FEEDBACK" in user_prompt:
            if calls[0] == 2:
                return {"response_text": "What behavior occurs for incoming payload checks?", "prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
            return {"response_text": "FastAPI dependency injection Pydantic ConfigDict strict validation?", "prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
        return {"response_text": "FastAPI dependency injection Pydantic ConfigDict strict validation?", "prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}

    cands, stats = draft_candidates.generate_candidates(
        corpus_path=corpus_path,
        output_path=out_path,
        cache_db_path=cache_db,
        single_count=2,
        unanswerable_count=0,
        paraphrase_ratio=0.0,
        seed=42,
        llm_fn=fake_llm,
    )
    assert calls[0] == 4
    assert len(cands) == 1
    assert stats["initial_rejected"] == 2
    assert stats["regenerated_accepted"] == 1
    assert stats["dropped"] == 1
    assert stats["rejection_rate"] == 1.0


def test_over_200_calls_requires_confirmation(tmp_path: Path) -> None:
    corpus_path = _mock_corpus_file(tmp_path)
    out_path = tmp_path / "candidates.jsonl"
    cache_db = tmp_path / "llm_cache.sqlite"

    # With max_calls=5 and 8 planned calls, declining must abort before any LLM call
    called = [0]

    def fake_llm(**kwargs):
        called[0] += 1
        return {"response_text": "Q?", "prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}

    with pytest.raises(RuntimeError, match="Aborted"):
        draft_candidates.generate_candidates(
            corpus_path=corpus_path,
            output_path=out_path,
            cache_db_path=cache_db,
            single_count=6,
            unanswerable_count=2,
            max_calls=5,
            llm_fn=fake_llm,
            input_fn=lambda _p: "n",
        )
    assert called[0] == 0


def test_review_mode_accept_edit_reject_and_origin(tmp_path: Path) -> None:
    corpus_path = _mock_corpus_file(tmp_path)
    questions_path = tmp_path / "questions.jsonl"
    candidates_path = tmp_path / "candidates.jsonl"

    candidates = [
        {
            "candidate_id": "cand_0001",
            "question": "How does FastAPI dependency injection work?",
            "suggested_qtype": "single",
            "suggested_gold_ids": ["fastapi/page_0::0"],
            "source_passage_text": "text 0",
            "status": "pending",
        },
        {
            "candidate_id": "cand_0002",
            "question": "Original draft question to edit?",
            "suggested_qtype": "single",
            "suggested_gold_ids": ["fastapi/page_0::1"],
            "source_passage_text": "text 1",
            "status": "pending",
        },
        {
            "candidate_id": "cand_0003",
            "question": "Bad candidate to reject?",
            "suggested_qtype": "single",
            "suggested_gold_ids": ["fastapi/page_0::2"],
            "source_passage_text": "text 2",
            "status": "pending",
        },
        {
            "candidate_id": "cand_0004",
            "question": "Does FastAPI have Django-style ORM migrations?",
            "suggested_qtype": "unanswerable",
            "suggested_gold_ids": [],
            "keyword_hits": [{"id": "fastapi/page_1::0", "source": "fastapi", "title": "T", "score": 2.1}],
            "status": "pending",
        },
    ]
    candidates_path.write_text("\n".join(json.dumps(c) for c in candidates) + "\n", encoding="utf-8")

    inputs = iter(
        [
            "a",  # accept cand_0001 as-is
            "q",  # edit question on cand_0002
            "Edited paraphrase question about Pydantic?",
            "t",  # change type to paraphrase
            "3",
            "g",  # edit gold IDs
            "clear",
            "search ConfigDict",
            "add 1",
            "done",
            "a",  # accept edited cand_0002
            "r",  # reject cand_0003
            "a",  # accept unanswerable cand_0004
        ]
    )
    outputs: list[str] = []

    counts = label_cli.run_review_session(
        corpus_path=corpus_path,
        questions_path=questions_path,
        candidates_path=candidates_path,
        input_fn=lambda prompt: (outputs.append(prompt), next(inputs))[1],
        output_fn=outputs.append,
    )
    assert counts == {"accepted": 3, "rejected": 1, "skipped": 0}

    qs = load_questions(questions_path)
    assert len(qs) == 3
    assert [q["qid"] for q in qs] == ["q0001", "q0002", "q0003"]
    assert all(q["origin"] == "llm_draft_human_verified" for q in qs)
    assert all(q["split"] == "unassigned" for q in qs)
    assert qs[1]["question"] == "Edited paraphrase question about Pydantic?"
    assert qs[1]["qtype"] == "paraphrase"
    assert qs[1]["gold_ids"] == ["pydantic/page_0::0"]
    assert qs[2]["qtype"] == "unanswerable"
    assert qs[2]["answerable"] is False

    # Check candidate statuses updated and keyword hits were shown
    updated_cands = [json.loads(l) for l in candidates_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert [c["status"] for c in updated_cands] == ["accepted", "accepted", "rejected", "accepted"]
    joined = "\n".join(outputs)
    assert "Top Keyword Hits in Corpus" in joined
    assert "fastapi/page_1::0" in joined

    # Validate written questions pass annotation validator
    passages = [json.loads(l) for l in corpus_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert validate_annotation_questions(qs, valid_passage_ids={p["id"] for p in passages}) == []
