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
    assert "different_release" not in draft_candidates.UNANSWERABLE_MODES
    assert "fastapi_pydantic_mixup" not in draft_candidates.UNANSWERABLE_MODES
    assert draft_candidates.UNANSWERABLE_MODES == (
        "invented_parameter",
        "other_framework",
    )
    assert "fastapi_pydantic_mixup" in draft_candidates.ALL_UNANSWERABLE_MODES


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
        # Unanswerable calls: return category-valid questions for each mode
        if "Category: invented_parameter" in usr:
            return {
                "response_text": "What does passing `fake_strict_cache=True` to FastAPI `Depends()` do?",
                "prompt_tokens": 50,
                "completion_tokens": 15,
                "reasoning_tokens": 4,
                "total_tokens": 65,
            }
        if "Category: other_framework" in usr:
            # High overlap on FastAPI/middleware/dependency/validation to exercise likely_answerable=True
            return {
                "response_text": "Does Django middleware dependency injection validation handle OpenAPI schemas?",
                "prompt_tokens": 50,
                "completion_tokens": 15,
                "reasoning_tokens": 4,
                "total_tokens": 65,
            }
        if "Category: fastapi_pydantic_mixup" in usr:
            return {
                "response_text": "Can FastAPI `Depends()` override a Pydantic `ConfigDict` setting?",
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


def test_unanswerable_gates_enforce_category_and_corpus_checks() -> None:
    corpus_lower = "fastapi depends use_cache max_concurrency pydantic basemodel configdict strict"

    # >= 20 words rejected
    long_q = " ".join(["word"] * 20) + "?"
    assert any("over_19_words" in r for r in draft_candidates.check_unanswerable_gates(long_q, "other_framework", corpus_lower))

    # Version shortcut rejected
    assert "version_number_shortcut" in draft_candidates.check_unanswerable_gates(
        "How does FastAPI 0.168.3 support Flask blueprints?", "other_framework", corpus_lower
    )

    # Counterfactual phrasing rejected
    assert "counterfactual_accepts_phrasing" in draft_candidates.check_unanswerable_gates(
        "What happens if FastAPI Depends accepts `fake_timeout`?", "invented_parameter", corpus_lower
    )

    # invented_parameter: rejects x-* extensions and real corpus parameters
    assert "arbitrary_x_extension" in draft_candidates.check_unanswerable_gates(
        "How do you add `x-custom` to FastAPI routes?", "invented_parameter", corpus_lower
    )
    assert "parameter_exists_in_corpus:use_cache" in draft_candidates.check_unanswerable_gates(
        "What does `use_cache=False` do in FastAPI `Depends()`?", "invented_parameter", corpus_lower
    )
    assert draft_candidates.check_unanswerable_gates(
        "What does passing `retry_timeout=5` to FastAPI `Depends()` do?", "invented_parameter", corpus_lower
    ) == []

    # other_framework: requires external framework
    assert "missing_external_framework" in draft_candidates.check_unanswerable_gates(
        "How do I disable syntax highlighting in FastAPI Swagger UI?", "other_framework", corpus_lower
    )
    assert draft_candidates.check_unanswerable_gates(
        "How do you use Flask `@app.route` on FastAPI class views?", "other_framework", corpus_lower
    ) == []

    # fastapi_pydantic_mixup: requires both FastAPI and Pydantic APIs
    assert "missing_two_library_apis" in draft_candidates.check_unanswerable_gates(
        "How does Pydantic `ConfigDict` validate fields?", "fastapi_pydantic_mixup", corpus_lower
    )
    assert draft_candidates.check_unanswerable_gates(
        "Can you pass a Pydantic `BaseModel` as FastAPI `response_class`?", "fastapi_pydantic_mixup", corpus_lower
    ) == []


def test_v3_off_domain_parameters_and_plausible_invented_parameters() -> None:
    corpus_lower = "fastapi depends use_cache query apirouter basemodel configdict set_cookie"

    # Off-domain invented parameters rejected (including unparenthesized FastAPI Query)
    for bad_q in (
        "What does passing `cookie_secure=True` to `Query()` do?",
        "What does passing `cookie_secure=True` to FastAPI Query do?",
        "What does passing `json_encoder=True` to `Query()` do?",
        "How does `sql_session=True` work in Pydantic `ConfigDict`?",
    ):
        reasons = draft_candidates.check_unanswerable_gates(bad_q, "invented_parameter", corpus_lower)
        assert any(r.startswith("off_domain_parameter:") for r in reasons), (bad_q, reasons)

    # Plausible, responsibility-aligned nonexistent parameters accepted
    # (including 'normalize_case' / 'format_iso' which contain substring 'orm', and 'cookie_secure' on Cookie() field)
    for good_q in (
        "What does passing `coerce_empty=False` to FastAPI `Query()` do?",
        "What does passing `normalize_case=True` to `Query()` do?",
        "What does passing `format_iso=True` to `Header()` do?",
        "What does passing `cookie_secure=True` to a `Cookie()` field do?",
        "What does passing `cache_ttl=3600` to `Depends()` do?",
        "What does passing `callback_schema=dict` to `APIRouter()` do?",
    ):
        assert draft_candidates.check_unanswerable_gates(good_q, "invented_parameter", corpus_lower) == [], good_q

    # Real corpus parameter still rejected (gate not weakened)
    real_reasons = draft_candidates.check_unanswerable_gates(
        "What does passing `use_cache=False` to `Depends()` do?", "invented_parameter", corpus_lower
    )
    assert "parameter_exists_in_corpus:use_cache" in real_reasons


def test_v3_runtime_integrations_stacking_and_conceptual_comparisons() -> None:
    corpus_lower = "fastapi pydantic wsgimiddleware"

    # Artificial cross-framework runtime combinations rejected (with or without inside/within)
    for artificial_q in (
        "What happens if a Flask Blueprint before_request function accesses flask.g inside a FastAPI route?",
        "What happens if Django CSRF middleware checks a FastAPI Basic Auth username?",
        "When Express res.locals runs inside a FastAPI dependency, how is state shared?",
        "How do I attach Flask before_request hooks to a FastAPI route?",
    ):
        reasons = draft_candidates.check_unanswerable_gates(artificial_q, "other_framework", corpus_lower)
        assert "artificial_cross_framework_runtime" in reasons, (artificial_q, reasons)

    # Multi-clause stacking rejected (even without comma, or separated by period, single '?')
    for stacked_q in (
        "What happens if Flask-Smorest Blueprint spec_kwargs is used in FastAPI, and does Pydantic natively support that?",
        "What happens if Flask-Smorest Blueprint spec_kwargs is used in FastAPI and does Pydantic natively support that?",
        "Does FastAPI support Django ModelForm. How does Pydantic handle it?",
        "Does FastAPI support Django ModelForm? Can Pydantic serialize it automatically?",
    ):
        reasons = draft_candidates.check_unanswerable_gates(stacked_q, "other_framework", corpus_lower)
        assert "multi_clause_question_stacking" in reasons, (stacked_q, reasons)

    # One-question sentences with 'and', code-span punctuation, or legitimate conceptual comparisons accepted
    for conceptual_q in (
        "Can FastAPI or Pydantic natively replicate Django ModelForm validation and instance creation logic?",
        "Does FastAPI automatically propagate SQLAlchemy Session.expire_on_commit when using Pydantic models?",
        "Can FastAPI automatically execute Marshmallow pre_load hooks during request validation without custom middleware?",
        "Does FastAPI support Flask-Smorest Blueprint spec_kwargs for customizing OpenAPI generation?",
        "Can FastAPI replicate Express router.use middleware error handling within an APIRouter?",
        "Does FastAPI support Flask Blueprint-style prefixing within an APIRouter?",
        "Can FastAPI mount a Flask app using WSGIMiddleware inside an existing app?",
    ):
        assert draft_candidates.check_unanswerable_gates(conceptual_q, "other_framework", corpus_lower) == [], conceptual_q

    # Code-span '?' and 'and does not' inside conditional must not false-trigger multi-clause stacking
    assert draft_candidates.check_unanswerable_gates(
        "What does passing `pattern='a?b'` to `Query()` do?",
        "invented_parameter",
        corpus_lower,
    ) == []
    assert draft_candidates.check_unanswerable_gates(
        "When Express `x` runs and does not fail, can FastAPI replicate it?",
        "other_framework",
        corpus_lower,
    ) == []


def test_no_auto_mixup_generation_but_manual_category_preserved(tmp_path: Path) -> None:
    corpus_path = _mock_corpus_file(tmp_path)
    out_path = tmp_path / "candidates.jsonl"
    cache_db = tmp_path / "llm_cache.sqlite"

    prompts_seen: list[str] = []

    fw_q = iter(
        [
            "How do you use Flask `@app.route` class views in FastAPI?",
            "What happens if a Django ModelForm is used as a FastAPI response_model?",
            "Does Express `res.locals` work in FastAPI middleware?",
        ]
    )

    def fake_llm(**kwargs):
        usr = kwargs["user_prompt"]
        prompts_seen.append(usr)
        if "Category: invented_parameter" in usr:
            return {"response_text": f"What does `fake_opt_{len(prompts_seen)}=True` do in FastAPI `Depends()`?", "prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
        return {"response_text": next(fw_q), "prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}

    cands, _ = draft_candidates.generate_candidates(
        corpus_path=corpus_path,
        output_path=out_path,
        cache_db_path=cache_db,
        single_count=0,
        unanswerable_count=6,
        seed=44,
        llm_fn=fake_llm,
    )
    assert len(cands) == 6
    cats = [c["category"] for c in cands]
    assert "fastapi_pydantic_mixup" not in cats
    assert cats.count("invented_parameter") == 3
    assert cats.count("other_framework") == 3
    assert all("Category: fastapi_pydantic_mixup" not in p for p in prompts_seen)

    # Manual/curated support for fastapi_pydantic_mixup remains intact
    sys_p, usr_p = draft_candidates.build_unanswerable_prompt("Dependencies", "fastapi_pydantic_mixup", "how-to")
    assert "Category: fastapi_pydantic_mixup" in usr_p
    assert sys_p


def test_other_framework_diversity_and_duplicate_rejection(tmp_path: Path) -> None:
    corpus_path = _mock_corpus_file(tmp_path)
    out_path = tmp_path / "candidates.jsonl"
    cache_db = tmp_path / "llm_cache.sqlite"

    fw_prompts: list[str] = []
    other_idx = [0]

    def fake_llm(**kwargs):
        usr = kwargs["user_prompt"]
        if "Category: invented_parameter" in usr:
            return {"response_text": f"What does `fake_flag_{len(fw_prompts)}=1` do in FastAPI()?", "prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
        fw_prompts.append(usr)
        other_idx[0] += 1
        # Emit duplicate Django ModelForm on calls 2 and 3; call 1 uses Flask
        if other_idx[0] == 1:
            return {"response_text": "How do you use Flask `@app.route` class views in FastAPI?", "prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
        return {"response_text": "What happens if a Django ModelForm is used as FastAPI response_model?", "prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}

    cands, stats = draft_candidates.generate_candidates(
        corpus_path=corpus_path,
        output_path=out_path,
        cache_db_path=cache_db,
        single_count=0,
        unanswerable_count=6,
        seed=44,
        llm_fn=fake_llm,
    )
    # Prompts rotated across distinct frameworks (seed=44 -> Express, Flask-Smorest, Marshmallow)
    expected_start = (44 + 0) % len(draft_candidates.EXTERNAL_FRAMEWORK_TARGETS)
    expected_fws = [
        draft_candidates.EXTERNAL_FRAMEWORK_TARGETS[(expected_start + i) % len(draft_candidates.EXTERNAL_FRAMEWORK_TARGETS)][0]
        for i in range(3)
    ]
    for fw_prompt, expected_fw in zip(fw_prompts, expected_fws):
        assert f"Explicitly target external framework: {expected_fw}" in fw_prompt
    # Duplicate Django ModelForm rejected by diversity gate
    assert stats["hard_rejected"] == 1
    assert any(
        "duplicate_framework_feature:django" in r["reasons"]
        for r in stats["hard_rejection_reasons"]
    )
    assert len([c for c in cands if c["category"] == "other_framework"]) == 2


def test_framework_rotation_and_duplicate_check_across_separate_and_appended_runs(tmp_path: Path) -> None:
    corpus_path = _mock_corpus_file(tmp_path)
    out_path = tmp_path / "candidates.jsonl"
    cache_db = tmp_path / "llm_cache.sqlite"

    # Seed file with a legacy candidate lacking 'category' (using a non-breaking hyphen too)
    legacy_row = {
        "candidate_id": "cand_0001",
        "question": "What happens if a Django ModelForm is used as a FastAPI response_model?",
        "suggested_qtype": "unanswerable",
        "suggested_gold_ids": [],
        "status": "pending",
    }
    legacy_smorest = {
        "candidate_id": "cand_0002",
        "question": "How does Flask\u2011Smorest Blueprint spec_kwargs work in FastAPI?",
        "suggested_qtype": "unanswerable",
        "suggested_gold_ids": [],
        "status": "pending",
    }
    out_path.write_text(
        json.dumps(legacy_row) + "\n" + json.dumps(legacy_smorest) + "\n",
        encoding="utf-8",
    )

    seen_prompts: list[str] = []

    def fake_llm(**kwargs):
        usr = kwargs["user_prompt"]
        if "Category: other_framework" in usr:
            seen_prompts.append(usr)
            # Emit a duplicate of legacy cand_0001 -> must be caught even though cand_0001 lacks 'category'
            return {"response_text": "What happens if a Django ModelForm is used as a FastAPI response_model?", "prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
        return {"response_text": f"What does `fake_kw_{len(seen_prompts)}=1` do in FastAPI()?", "prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}

    # Appended run with seed=44 and 2 existing other_framework rows -> starts at (44 + 2) % 6 = 4 (Marshmallow)
    cands, stats = draft_candidates.generate_candidates(
        corpus_path=corpus_path,
        output_path=out_path,
        cache_db_path=cache_db,
        single_count=0,
        unanswerable_count=2,
        seed=44,
        append=True,
        llm_fn=fake_llm,
    )
    assert len(seen_prompts) == 1
    expected_fw = draft_candidates.EXTERNAL_FRAMEWORK_TARGETS[
        (44 + 2) % len(draft_candidates.EXTERNAL_FRAMEWORK_TARGETS)
    ][0]
    assert f"Explicitly target external framework: {expected_fw}" in seen_prompts[0]
    assert stats["hard_rejected"] == 1
    assert any("duplicate_framework_feature:django" in r["reasons"] for r in stats["hard_rejection_reasons"])

    # Separate run with seed=45 starts at a different framework than seed=44
    prompts_45: list[str] = []
    draft_candidates.generate_candidates(
        corpus_path=corpus_path,
        output_path=tmp_path / "run_45.jsonl",
        cache_db_path=cache_db,
        single_count=0,
        unanswerable_count=2,
        seed=45,
        append=False,
        llm_fn=lambda **kw: (
            prompts_45.append(kw["user_prompt"]) or {
                "response_text": (
                    "What does `fake_run45=1` do in FastAPI()?"
                    if "Category: invented_parameter" in kw["user_prompt"]
                    else "How do you use Express `res.locals` in FastAPI?"
                ),
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15,
            }
        ),
    )
    fw_prompt_45 = [p for p in prompts_45 if "Category: other_framework" in p][0]
    expected_fw_45 = draft_candidates.EXTERNAL_FRAMEWORK_TARGETS[45 % len(draft_candidates.EXTERNAL_FRAMEWORK_TARGETS)][0]
    assert f"Explicitly target external framework: {expected_fw_45}" in fw_prompt_45
    assert expected_fw_45 != draft_candidates.EXTERNAL_FRAMEWORK_TARGETS[44 % len(draft_candidates.EXTERNAL_FRAMEWORK_TARGETS)][0]


def test_broad_topic_hints_avoid_forced_unrelated_combinations() -> None:
    passages = [
        {"title": "HTTP Basic Auth > Check the username > Timing Attacks"},
        {"title": "HTTP Basic Auth > Check the username > Fix it"},
        {"title": "OpenAPI Callbacks > Write the callback documentation code > Add router"},
        {"title": "About FastAPI versions"},
        {"title": "Migration > Migration guide > Changes to config"},
        {"title": "Benchmarks"},
        {"title": "Alternatives, Inspiration and Comparisons > Django"},
    ]
    broad = draft_candidates.extract_broad_topic_hints(passages)
    assert broad == ["HTTP Basic Auth", "OpenAPI Callbacks"]
    _, usr_p = draft_candidates.build_unanswerable_prompt("HTTP Basic Auth", "other_framework", "how-to")
    assert "NEVER combine unrelated documentation topics" in usr_p
    assert "ONE coherent technical misconception" in usr_p


def test_existing_candidates_and_schema_preserved_on_append(tmp_path: Path) -> None:
    corpus_path = _mock_corpus_file(tmp_path)
    out_path = tmp_path / "candidates.jsonl"
    cache_db = tmp_path / "llm_cache.sqlite"

    existing_mixup = {
        "candidate_id": "cand_0001",
        "question": "Can FastAPI `Depends()` override a Pydantic `@field_validator`?",
        "suggested_qtype": "unanswerable",
        "suggested_gold_ids": [],
        "draft_model": "openai/gpt-oss-20b",
        "status": "pending",
        "category": "fastapi_pydantic_mixup",
        "keyword_hits": [],
        "likely_answerable": False,
    }
    out_path.write_text(json.dumps(existing_mixup) + "\n", encoding="utf-8")

    cnt = [0]

    def fake_llm(**kwargs):
        cnt[0] += 1
        usr = kwargs["user_prompt"]
        if "Category: invented_parameter" in usr:
            return {"response_text": f"What does `fake_ttl_{cnt[0]}=5` do in `FastAPI()`?", "prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
        return {"response_text": f"How do you use Flask Blueprints in FastAPI {cnt[0]}?", "prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}

    new_cands, _ = draft_candidates.generate_candidates(
        corpus_path=corpus_path,
        output_path=out_path,
        cache_db_path=cache_db,
        single_count=0,
        unanswerable_count=2,
        seed=44,
        append=True,
        llm_fn=fake_llm,
    )
    all_rows = [json.loads(l) for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(all_rows) == 3
    assert all_rows[0] == existing_mixup
    assert [r["candidate_id"] for r in all_rows] == ["cand_0001", "cand_0002", "cand_0003"]
    for c in new_cands:
        assert set(c.keys()) == {
            "candidate_id",
            "question",
            "suggested_qtype",
            "suggested_gold_ids",
            "draft_model",
            "status",
            "category",
            "keyword_hits",
            "likely_answerable",
        }
        assert len(c["keyword_hits"]) == 5
        assert "text" in c["keyword_hits"][0]
        assert "text" in c["keyword_hits"][1]
        assert isinstance(c["likely_answerable"], bool)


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


def test_batch_review_packet_and_apply_decisions_non_destructive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    corpus_path = _mock_corpus_file(tmp_path)
    questions_path = tmp_path / "questions.jsonl"
    candidates_path = tmp_path / "candidates.jsonl"
    packet_path = tmp_path / "batch_packet.jsonl"
    decisions_path = tmp_path / "decisions.jsonl"
    proposed_path = tmp_path / "questions_proposed.jsonl"

    existing_q = {
        "qid": "q0001",
        "question": "Existing approved question?",
        "answerable": True,
        "gold_ids": ["fastapi/page_0::0"],
        "split": "unassigned",
        "qtype": "single",
        "origin": "human",
    }
    questions_path.write_text(json.dumps(existing_q) + "\n", encoding="utf-8")

    candidates = [
        {
            "candidate_id": "cand_0001",
            "question": "Already accepted candidate?",
            "suggested_qtype": "single",
            "suggested_gold_ids": ["fastapi/page_0::0"],
            "status": "accepted",
            "accepted_qid": "q0001",
        },
        {
            "candidate_id": "cand_0002",
            "question": "How does FastAPI dependency injection middleware validation handle typed parameters?",
            "suggested_qtype": "single",
            "suggested_gold_ids": ["fastapi/page_0::1"],
            "status": "pending",
        },
        {
            "candidate_id": "cand_0003",
            "question": "Draft paraphrase wording to rewrite?",
            "suggested_qtype": "paraphrase",
            "suggested_gold_ids": ["pydantic/page_0::0"],
            "status": "pending",
        },
        {
            "candidate_id": "cand_0004",
            "question": "Unverified rewrite wording?",
            "suggested_qtype": "single",
            "suggested_gold_ids": ["pydantic/page_0::1"],
            "status": "pending",
        },
        {
            "candidate_id": "cand_0005",
            "question": "Bad duplicate candidate?",
            "suggested_qtype": "single",
            "suggested_gold_ids": ["fastapi/page_0::2"],
            "status": "pending",
        },
        {
            "candidate_id": "cand_0006",
            "question": "Ambiguous candidate needing human input?",
            "suggested_qtype": "unanswerable",
            "suggested_gold_ids": [],
            "status": "pending",
        },
    ]
    raw_cands = "\n".join(json.dumps(c) for c in candidates) + "\n"
    candidates_path.write_text(raw_cands, encoding="utf-8")
    raw_qs = questions_path.read_text(encoding="utf-8")

    packet, prep_summary = label_cli.prepare_batch_review_packet(
        corpus_path=corpus_path,
        questions_path=questions_path,
        candidates_path=candidates_path,
        output_packet_path=packet_path,
        bm25_k=3,
    )
    assert prep_summary["total_candidates"] == 6
    assert prep_summary["pending_exported"] == 5
    assert [row["candidate_id"] for row in packet] == [
        "cand_0002", "cand_0003", "cand_0004", "cand_0005", "cand_0006"
    ]
    assert packet[0]["gold_passages"][0]["id"] == "fastapi/page_0::1"
    assert len(packet[0]["bm25_top_hits"]) == 3

    decisions = [
        {
            "candidate_id": "cand_0002",
            "original_question": candidates[1]["question"],
            "proposed_question": None,
            "decision": "ACCEPT",
            "final_qtype": "single",
            "gold_ids": ["fastapi/page_0::1"],
            "evidence": [{"passage_id": "fastapi/page_0::1", "evidence": "Parses query strings, headers, cookies, and JSON."}],
            "confidence": "high",
            "explanation": "Supported directly.",
            "unresolved_concern": None,
            "corpus_support_verified": True,
        },
        {
            "candidate_id": "cand_0003",
            "original_question": candidates[2]["question"],
            "proposed_question": "How does Pydantic strict mode enforce types without coercion?",
            "decision": "REWRITE",
            "final_qtype": "paraphrase",
            "gold_ids": ["pydantic/page_0::0", "pydantic/page_0::1"],
            "evidence": [
                {"passage_id": "pydantic/page_0::0", "evidence": "Strict mode rejects mismatched types without coercion."},
                {"passage_id": "pydantic/page_0::1", "evidence": "Strict mode rejects mismatched types without coercion."},
            ],
            "confidence": "high",
            "explanation": "Rewritten cleanly and expanded with equivalent passage.",
            "unresolved_concern": None,
            "corpus_support_verified": True,
        },
        {
            "candidate_id": "cand_0004",
            "original_question": candidates[3]["question"],
            "proposed_question": "Unverified replacement text?",
            "decision": "REWRITE",
            "final_qtype": "single",
            "gold_ids": ["pydantic/page_0::1"],
            "evidence": [],
            "confidence": "low",
            "explanation": "Rewrite not yet verified against corpus.",
            "unresolved_concern": "Needs verification",
            "corpus_support_verified": False,
        },
        {
            "candidate_id": "cand_0005",
            "original_question": candidates[4]["question"],
            "proposed_question": None,
            "decision": "REJECT",
            "final_qtype": "single",
            "gold_ids": [],
            "evidence": [],
            "confidence": "high",
            "explanation": "Unsuitable.",
            "unresolved_concern": None,
            "corpus_support_verified": False,
        },
        {
            "candidate_id": "cand_0006",
            "original_question": candidates[5]["question"],
            "proposed_question": None,
            "decision": "NEEDS_HUMAN_REVIEW",
            "final_qtype": "unanswerable",
            "gold_ids": [],
            "evidence": [],
            "confidence": "low",
            "explanation": "Ambiguous.",
            "unresolved_concern": "Check manually.",
            "corpus_support_verified": False,
        },
    ]
    decisions_path.write_text("\n".join(json.dumps(d) for d in decisions) + "\n", encoding="utf-8")

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "label_cli.py",
            "batch-review",
            "--corpus", str(corpus_path),
            "--questions", str(questions_path),
            "--candidates", str(candidates_path),
            "--decisions", str(decisions_path),
            "--proposed-questions", str(proposed_path),
        ],
    )
    label_cli.main()

    # Original files must remain completely untouched
    assert questions_path.read_text(encoding="utf-8") == raw_qs
    assert candidates_path.read_text(encoding="utf-8") == raw_cands

    proposed_qs = load_questions(proposed_path)
    assert len(proposed_qs) == 3
    assert proposed_qs[0] == existing_q
    assert [q["qid"] for q in proposed_qs] == ["q0001", "q0002", "q0003"]
    assert proposed_qs[1]["question"] == candidates[1]["question"]
    assert proposed_qs[2]["question"] == "How does Pydantic strict mode enforce types without coercion?"
    assert proposed_qs[2]["draft_question"] == candidates[2]["question"]
    assert proposed_qs[2]["gold_ids"] == ["pydantic/page_0::0", "pydantic/page_0::1"]

    passages = [json.loads(l) for l in corpus_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert validate_annotation_questions(proposed_qs, valid_passage_ids={p["id"] for p in passages}) == []

    # Missing decision for a pending candidate must raise ValueError
    decisions_missing = decisions[:-1]
    decisions_path.write_text("\n".join(json.dumps(d) for d in decisions_missing) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing 1 pending candidate"):
        label_cli.apply_batch_review_decisions(
            corpus_path=corpus_path,
            questions_path=questions_path,
            candidates_path=candidates_path,
            decisions_path=decisions_path,
            proposed_questions_path=proposed_path,
        )
