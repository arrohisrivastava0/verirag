"""Tests for scripts/draft_candidates.py and label_cli.py review mode."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import draft_candidates
import label_cli
from verirag.data.overlap import compute_overlap_metrics
from verirag.data.questions import load_questions, validate_annotation_questions


def _mock_corpus_file(tmp_path: Path) -> Path:
    passages = []
    # Eligible fastapi passages (50-180 words, >=60% prose)
    for i in range(16):
        passages.append(
            {
                "id": f"fastapi/page_{i // 4}::{i % 4}",
                "source": "fastapi",
                "title": f"FastAPI Topic {i // 4} > Section {i % 4}",
                "text": (
                    f"FastAPI dependency injection middleware validation feature {i} handles "
                    f"asynchronous request lifecycle cleanly with typed parameters and OpenAPI "
                    f"schema generation. When an endpoint declares typed parameters, the framework "
                    f"automatically parses incoming query strings, headers, cookies, and JSON request "
                    f"bodies before invoking the handler function. Validation errors produce structured "
                    f"HTTP 422 responses with field locations and clear error messages for clients."
                ),
                "source_path": f"docs/en/docs/page_{i // 4}.md",
                "commit_hash": "abc",
                "short": False,
                "in_cluster": False,
            }
        )
    # Eligible pydantic passages (50-180 words, >=60% prose)
    for i in range(10):
        passages.append(
            {
                "id": f"pydantic/page_{i // 3}::{i % 3}",
                "source": "pydantic",
                "title": f"Pydantic Topic {i // 3} > Section {i % 3}",
                "text": (
                    f"Pydantic ConfigDict strict validation serialization model {i} enforces "
                    f"type coercion rules and custom validators during parsing. By default, "
                    f"models coerce compatible input values into their declared Python annotations, "
                    f"while strict mode rejects mismatched types without coercion. Developers can "
                    f"configure model behavior globally via ConfigDict options such as extra forbid "
                    f"or validate assignment on every attribute mutation."
                ),
                "source_path": f"docs/page_{i // 3}.md",
                "commit_hash": "def",
                "short": False,
                "in_cluster": False,
            }
        )
    # Passages that MUST be skipped by eligibility sampling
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
            "id": "fastapi/under_50::0",
            "source": "fastapi",
            "title": "Under 50 words",
            "text": " ".join(["word"] * 35),
            "source_path": "docs/en/docs/under50.md",
            "commit_hash": "abc",
            "short": False,
            "in_cluster": False,
        }
    )
    passages.append(
        {
            "id": "pydantic/over_180::0",
            "source": "pydantic",
            "title": "Over 180 words",
            "text": " ".join(["word"] * 185),
            "source_path": "docs/over180.md",
            "commit_hash": "def",
            "short": False,
            "in_cluster": False,
        }
    )
    passages.append(
        {
            "id": "pydantic/cluster::0",
            "source": "pydantic",
            "title": "Clustered",
            "text": " ".join(["clustered"] * 60),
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
                " ".join(["prose"] * 25)
                + "\n\n```python\n"
                + " ".join(f"x{i} = {i}" for i in range(40))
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


def test_sampling_filters_eligibility_and_balances_sources(tmp_path: Path) -> None:
    corpus_path = _mock_corpus_file(tmp_path)
    passages = [json.loads(l) for l in corpus_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    eligible, by_source = draft_candidates.get_eligible_passages(passages)
    assert len(eligible) == 26
    assert by_source == {"fastapi": 16, "pydantic": 10}

    sampled = draft_candidates.sample_single_passages(
        passages, count=20, fastapi_ratio=0.65, paraphrase_ratio=0.40, seed=42
    )
    assert len(sampled) == 20
    ids = {p["id"] for p, _ in sampled}
    for skipped_id in (
        "fastapi/short::0",
        "fastapi/under_50::0",
        "pydantic/over_180::0",
        "pydantic/cluster::0",
        "fastapi/mostly_code::0",
    ):
        assert skipped_id not in ids

    fa_count = sum(1 for p, _ in sampled if p["source"] == "fastapi")
    py_count = sum(1 for p, _ in sampled if p["source"] == "pydantic")
    para_count = sum(1 for _, qt in sampled if qt == "paraphrase")
    assert fa_count == 13
    assert py_count == 7
    assert para_count == 8
    assert not hasattr(draft_candidates, "sample_multi_pairs")
    assert "when-does" not in draft_candidates.STYLES
    assert "different_release" in draft_candidates.UNANSWERABLE_MODES


def test_overlap_flag_depends_only_on_longest_shared_run() -> None:
    passage = "Pydantic BaseModel validates fields with ConfigDict strict mode settings."
    # 100% content overlap (all content words present) but longest_shared_run < 5 -> NOT flagged
    m1 = compute_overlap_metrics("How do ConfigDict settings validates BaseModel fields?", passage)
    assert m1["overlap_content"] == 1.0
    assert m1["longest_shared_run"] < 5
    assert m1["overlap_flag"] is False

    # longest_shared_run >= 5 -> flagged
    m2 = compute_overlap_metrics("How does validating with ConfigDict strict mode settings work?", passage)
    assert m2["longest_shared_run"] >= 5
    assert m2["overlap_flag"] is True


def test_generate_candidates_flags_bm25_hits_and_caches_sqlite(tmp_path: Path) -> None:
    corpus_path = _mock_corpus_file(tmp_path)
    out_path = tmp_path / "candidates.jsonl"
    out_path_2 = tmp_path / "candidates_run2.jsonl"
    cache_db = tmp_path / "llm_cache.sqlite"
    questions_path = tmp_path / "questions.jsonl"

    call_counter = [0]

    def fake_llm(**kwargs):
        call_counter[0] += 1
        usr = kwargs["user_prompt"]
        # Call 1: >=5 consecutive shared words to trigger overlap_flag
        if call_counter[0] == 1:
            if "Pydantic ConfigDict" in usr:
                q = "When does Pydantic ConfigDict strict validation serialization enforce custom rules?"
            else:
                q = "When does FastAPI dependency injection middleware validation feature handle typed inputs?"
            return {"response_text": q, "prompt_tokens": 50, "completion_tokens": 15, "reasoning_tokens": 4, "total_tokens": 65}
        # Unanswerable calls: make one >=60% content overlap (likely_answerable=True) and others low overlap
        if "UNANSWERABLE" in usr and call_counter[0] == 8:
            return {
                "response_text": "Does FastAPI middleware dependency injection validation handle OpenAPI schemas?",
                "prompt_tokens": 50,
                "completion_tokens": 15,
                "reasoning_tokens": 4,
                "total_tokens": 65,
            }
        return {
            "response_text": f"How does endpoint configuration handle custom behavior {call_counter[0]}?",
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
    assert stats_1["hard_rejected"] == 0
    assert stats_1["flagged_count"] >= 1
    assert stats_1["likely_answerable_count"] >= 1
    assert stats_1["total_tokens"] == 650

    assert cands_1[0]["overlap_flag"] is True
    assert cands_1[0]["longest_shared_run"] >= 5

    unans_cands = [c for c in cands_1 if c["suggested_qtype"] == "unanswerable"]
    assert len(unans_cands) == 3
    assert any(c["likely_answerable"] is True for c in unans_cands)
    for uc in unans_cands:
        assert len(uc["keyword_hits"]) == 5
        assert "text" in uc["keyword_hits"][0]
        assert "text" in uc["keyword_hits"][1]
        assert "text" not in uc["keyword_hits"][2]

    # Second run with same seed must hit SQLite cache completely
    cands_2, stats_2 = draft_candidates.generate_candidates(
        corpus_path=corpus_path,
        output_path=out_path_2,
        cache_db_path=cache_db,
        single_count=7,
        unanswerable_count=3,
        seed=42,
        llm_fn=fake_llm,
    )
    assert call_counter[0] == 10
    assert stats_2["live_calls"] == 0
    assert stats_2["cache_hits"] == 10
    assert [c["question"] for c in cands_2] == [c["question"] for c in cands_1]


def test_append_copies_seed_file_if_missing_and_continues_ids_without_collision(tmp_path: Path) -> None:
    corpus_path = _mock_corpus_file(tmp_path)
    seed_path = tmp_path / "candidates_test.jsonl"
    out_path = tmp_path / "candidates.jsonl"
    cache_db = tmp_path / "llm_cache.sqlite"

    seed_rows = [
        {"candidate_id": "cand_0001", "question": "Existing 1?", "suggested_qtype": "single", "suggested_gold_ids": ["fastapi/page_0::0"], "status": "pending"},
        {"candidate_id": "cand_0005", "question": "Existing 5?", "suggested_qtype": "single", "suggested_gold_ids": ["fastapi/page_0::1"], "status": "pending"},
    ]
    seed_path.write_text("\n".join(json.dumps(r) for r in seed_rows) + "\n", encoding="utf-8")

    idx = [0]

    def fake_llm(**kwargs):
        idx[0] += 1
        return {"response_text": f"What happens with FastAPI routing check {idx[0]}?", "prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}

    # First append when out_path missing -> copies seed_path, continues from cand_0006
    new_1, _ = draft_candidates.generate_candidates(
        corpus_path=corpus_path,
        output_path=out_path,
        cache_db_path=cache_db,
        single_count=2,
        unanswerable_count=0,
        seed=42,
        append=True,
        seed_candidates_path=seed_path,
        llm_fn=fake_llm,
    )
    assert [c["candidate_id"] for c in new_1] == ["cand_0006", "cand_0007"]

    # Second append when out_path exists -> preserves existing rows, continues from cand_0008
    new_2, _ = draft_candidates.generate_candidates(
        corpus_path=corpus_path,
        output_path=out_path,
        cache_db_path=cache_db,
        single_count=2,
        unanswerable_count=0,
        seed=43,
        append=True,
        seed_candidates_path=seed_path,
        llm_fn=fake_llm,
    )
    assert [c["candidate_id"] for c in new_2] == ["cand_0008", "cand_0009"]

    all_rows = [json.loads(l) for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert [r["candidate_id"] for r in all_rows] == [
        "cand_0001", "cand_0005", "cand_0006", "cand_0007", "cand_0008", "cand_0009"
    ]


def test_hard_rejection_rules_only_reject_format_violations(tmp_path: Path) -> None:
    corpus_path = _mock_corpus_file(tmp_path)
    out_path = tmp_path / "candidates.jsonl"
    cache_db = tmp_path / "llm_cache.sqlite"

    responses = iter(
        [
            "",  # empty -> rejected
            " ".join(["word"] * 26) + "?",  # >25 words -> rejected
            "Which option describes FastAPI validation?",  # multiple-choice phrasing -> rejected
            "What does this example in the passage show?",  # meta-mention -> rejected
            "How does the function handle inputs in the app?",  # forbidden 'the function'/'the app' -> rejected
            "How does Pydantic ConfigDict enforce strict mode?",  # valid -> kept
        ]
    )

    def fake_llm(**kwargs):
        return {
            "response_text": next(responses),
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_tokens": 15,
        }

    cands, stats = draft_candidates.generate_candidates(
        corpus_path=corpus_path,
        output_path=out_path,
        cache_db_path=cache_db,
        single_count=6,
        unanswerable_count=0,
        seed=42,
        llm_fn=fake_llm,
    )
    assert len(cands) == 1
    assert stats["live_calls"] == 6
    assert stats["hard_rejected"] == 5
    assert cands[0]["question"] == "How does Pydantic ConfigDict enforce strict mode?"


def test_over_200_calls_requires_confirmation(tmp_path: Path) -> None:
    corpus_path = _mock_corpus_file(tmp_path)
    out_path = tmp_path / "candidates.jsonl"
    cache_db = tmp_path / "llm_cache.sqlite"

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


def test_review_mode_bm25_suggestions_after_edit_and_draft_question(tmp_path: Path) -> None:
    corpus_path = _mock_corpus_file(tmp_path)
    questions_path = tmp_path / "questions.jsonl"
    candidates_path = tmp_path / "candidates.jsonl"

    candidates = [
        {
            "candidate_id": "cand_0001",
            "question": "How does FastAPI dependency injection work?",
            "suggested_qtype": "single",
            "suggested_gold_ids": ["fastapi/page_0::0"],
            "overlap_content": 0.4,
            "longest_shared_run": 3,
            "overlap_flag": False,
            "source_passage_text": "text 0",
            "status": "pending",
        },
        {
            "candidate_id": "cand_0002",
            "question": "Original draft question to edit?",
            "suggested_qtype": "single",
            "suggested_gold_ids": ["fastapi/page_0::1"],
            "overlap_content": 0.85,
            "longest_shared_run": 6,
            "overlap_flag": True,
            "source_passage_text": "text 1",
            "status": "pending",
        },
        {
            "candidate_id": "cand_0003",
            "question": "Bad candidate to reject?",
            "suggested_qtype": "single",
            "suggested_gold_ids": ["fastapi/page_0::2"],
            "overlap_content": 0.2,
            "longest_shared_run": 1,
            "overlap_flag": False,
            "source_passage_text": "text 2",
            "status": "pending",
        },
        {
            "candidate_id": "cand_0004",
            "question": "Does FastAPI have Django-style ORM migrations?",
            "suggested_qtype": "unanswerable",
            "suggested_gold_ids": [],
            "likely_answerable": False,
            "keyword_hits": [
                {"id": "fastapi/page_1::0", "source": "fastapi", "title": "T", "score": 2.1, "content_overlap": 0.2, "text": "Hit 1 full text"},
                {"id": "fastapi/page_1::1", "source": "fastapi", "title": "T2", "score": 1.9, "content_overlap": 0.1, "text": "Hit 2 full text"},
            ],
            "status": "pending",
        },
    ]
    candidates_path.write_text("\n".join(json.dumps(c) for c in candidates) + "\n", encoding="utf-8")

    inputs = iter(
        [
            "a",  # accept cand_0001 as-is
            "q",  # edit question on cand_0002 -> triggers 5 BM25 prompts
            "How does Pydantic ConfigDict strict validation work?",
            "y",  # add suggestion 1
            "n",  # skip 2
            "n",  # skip 3
            "n",  # skip 4
            "n",  # skip 5
            "t",  # change type to paraphrase
            "3",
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
    assert "draft_question" not in qs[0]
    assert qs[1]["question"] == "How does Pydantic ConfigDict strict validation work?"
    assert qs[1]["draft_question"] == "Original draft question to edit?"
    assert qs[1]["qtype"] == "paraphrase"
    assert len(qs[1]["gold_ids"]) == 2
    assert qs[1]["gold_ids"][0] == "fastapi/page_0::1"
    assert qs[1]["gold_ids"][1].startswith("pydantic/")
    assert len(qs[1]["suggested_alt_gold_ids"]) == 5
    assert qs[2]["qtype"] == "unanswerable"
    assert qs[2]["answerable"] is False

    updated_cands = [json.loads(l) for l in candidates_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert [c["status"] for c in updated_cands] == ["accepted", "accepted", "rejected", "accepted"]
    assert len(updated_cands[1]["suggested_alt_gold_ids"]) == 5

    joined = "\n".join(outputs)
    assert "overlap_content=0.85 | longest_shared_run=6 | overlap_flag=True" in joined
    assert "Top 5 BM25 Similar Passages for Edited Question" in joined
    assert "Top BM25 Keyword Hits in Corpus" in joined
    assert "likely_answerable: False" in joined
    assert "Full text (top 1): Hit 1 full text" in joined

    passages = [json.loads(l) for l in corpus_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert validate_annotation_questions(qs, valid_passage_ids={p["id"] for p in passages}) == []
