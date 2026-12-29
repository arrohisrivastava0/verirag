"""Mocked unit tests for auto_triage, auto_triage_report, draft_hard, audit_cli, audit_report, and finalize_questions."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import audit_cli
import audit_report
import auto_triage
import auto_triage_report
import draft_hard
import finalize_questions
from verirag.data.questions import load_questions, validate_annotation_questions


def _make_corpus(tmp_path: Path) -> Path:
    passages = [
        {
            "id": "fastapi/tutorial/depends::0",
            "source": "fastapi",
            "title": "Dependencies > First Steps",
            "text": (
                "FastAPI provides Depends for dependency injection across path operation functions. "
                "When a route declares a parameter with Depends, FastAPI resolves the dependency callable "
                "before running the endpoint handler and injects its return value cleanly for each request.\n\n"
                "```python\n"
                "async def common_helper(q: str | None = None):\n"
                "    return {'toy_secret_var': q}\n"
                "```"
            ),
            "short": False,
            "in_cluster": False,
        },
        {
            "id": "fastapi/tutorial/depends::1",
            "source": "fastapi",
            "title": "Dependencies > Sub-dependencies",
            "text": (
                "Sub-dependencies in FastAPI allow a dependency function to declare its own Depends parameters. "
                "FastAPI caches dependency results within a single request by default when use_cache=True, "
                "preventing repeated execution during the same HTTP call lifecycle."
            ),
            "short": False,
            "in_cluster": False,
        },
        {
            "id": "pydantic/concepts/config::0",
            "source": "pydantic",
            "title": "Configuration > Extra Fields",
            "text": (
                "Pydantic models configure unknown input field handling through ConfigDict(extra='forbid'). "
                "When extra='forbid' is set on model_config, passing unexpected keys raises ValidationError "
                "with an extra_forbidden error type instead of ignoring or storing extra attributes."
            ),
            "short": False,
            "in_cluster": False,
        },
        {
            "id": "pydantic/concepts/config::1",
            "source": "pydantic",
            "title": "Configuration > Strict Mode",
            "text": (
                "Setting strict=True in Pydantic ConfigDict disables automatic type coercion during validation. "
                "For example, an integer field configured with strict=True rejects string digits like '123' "
                "instead of coercing them into Python integers."
            ),
            "short": False,
            "in_cluster": False,
        },
        {
            "id": "fastapi/tutorial/middleware::0",
            "source": "fastapi",
            "title": "Middleware > HTTP Middleware",
            "text": (
                "FastAPI supports @app.middleware('http') functions receiving request and call_next. "
                "The middleware awaits call_next(request) to obtain the response and can add headers "
                "before returning the response to the client."
            ),
            "short": False,
            "in_cluster": False,
        },
    ]
    cpath = tmp_path / "corpus.jsonl"
    with cpath.open("w", encoding="utf-8") as f:
        for p in passages:
            f.write(json.dumps(p) + "\n")
    return cpath


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def _judge_reply(payload: dict[str, Any], prompt_tokens: int = 120, completion_tokens: int = 40) -> dict[str, Any]:
    return {
        "response_text": json.dumps(payload),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "reasoning_tokens": 10,
        "total_tokens": prompt_tokens + completion_tokens + 10,
    }


def test_auto_triage_answerable_rules_and_uncertain(tmp_path: Path) -> None:
    corpus_path = _make_corpus(tmp_path)
    questions_path = tmp_path / "questions.jsonl"
    questions_path.write_text("", encoding="utf-8")
    triage_path = tmp_path / "triage.jsonl"
    cache_db = tmp_path / "cache.sqlite"
    candidates_path = tmp_path / "candidates.jsonl"

    candidates = [
        # Already accepted candidate -> must be skipped
        {
            "candidate_id": "cand_0000",
            "question": "Old accepted?",
            "suggested_qtype": "single",
            "suggested_gold_ids": ["fastapi/tutorial/depends::0"],
            "status": "accepted",
        },
        # 1. Clean edit_accept
        {
            "candidate_id": "cand_0001",
            "question": "How does FastAPI resolve Depends callables?",
            "suggested_qtype": "single",
            "suggested_gold_ids": ["fastapi/tutorial/depends::0"],
            "status": "pending",
        },
        # 2. Reject: rewrite shares a 5-word run with gold passage
        {
            "candidate_id": "cand_0002",
            "question": "How does Depends caching work?",
            "suggested_qtype": "single",
            "suggested_gold_ids": ["fastapi/tutorial/depends::1"],
            "status": "pending",
        },
        # 3. Reject: uses example-code-only identifier (`common_helper`)
        {
            "candidate_id": "cand_0003",
            "question": "What does common_helper return in FastAPI?",
            "suggested_qtype": "single",
            "suggested_gold_ids": ["fastapi/tutorial/depends::0"],
            "status": "pending",
        },
        # 4. Reject: meta mention ("this example")
        {
            "candidate_id": "cand_0004",
            "question": "What happens in this example for ConfigDict?",
            "suggested_qtype": "single",
            "suggested_gold_ids": ["pydantic/concepts/config::0"],
            "status": "pending",
        },
        # 5. Uncertain: low confidence (< 0.7)
        {
            "candidate_id": "cand_0005",
            "question": "How does Pydantic strict mode avoid coercing strings?",
            "suggested_qtype": "paraphrase",
            "suggested_gold_ids": ["pydantic/concepts/config::1"],
            "status": "pending",
        },
        # 6. Uncertain: judge disagrees with suggested_gold_ids
        {
            "candidate_id": "cand_0006",
            "question": "How does FastAPI cache dependency outputs per request?",
            "suggested_qtype": "single",
            "suggested_gold_ids": ["fastapi/tutorial/depends::0"],
            "status": "pending",
        },
    ]
    _write_jsonl(candidates_path, candidates)

    responses = {
        "cand_0001": _judge_reply(
            {
                "understandable_without_passage": True,
                "names_library_or_feature": True,
                "passage_assessments": {"fastapi/tutorial/depends::0": "full"},
                "rewritten_question": "In FastAPI, when are Depends callables resolved for an endpoint?",
                "confidence": 0.92,
                "reason": "Clear and directly supported.",
            }
        ),
        "cand_0002": _judge_reply(
            {
                "understandable_without_passage": True,
                "names_library_or_feature": True,
                "passage_assessments": {"fastapi/tutorial/depends::1": "full"},
                # 6-word run from depends::1: "dependency results within a single request"
                "rewritten_question": "Does FastAPI cache dependency results within a single request?",
                "confidence": 0.95,
                "reason": "Valid.",
            }
        ),
        "cand_0003": _judge_reply(
            {
                "understandable_without_passage": True,
                "names_library_or_feature": True,
                "passage_assessments": {"fastapi/tutorial/depends::0": "full"},
                "rewritten_question": "What does `common_helper` return in FastAPI?",
                "confidence": 0.85,
                "reason": "Mentions code.",
            }
        ),
        "cand_0004": _judge_reply(
            {
                "understandable_without_passage": True,
                "names_library_or_feature": True,
                "passage_assessments": {"pydantic/concepts/config::0": "full"},
                "rewritten_question": "What happens in this example with ConfigDict?",
                "confidence": 0.90,
                "reason": "Meta.",
            }
        ),
        "cand_0005": _judge_reply(
            {
                "understandable_without_passage": True,
                "names_library_or_feature": True,
                "passage_assessments": {"pydantic/concepts/config::1": "full"},
                "rewritten_question": "How does Pydantic strict mode avoid coercing strings?",
                "confidence": 0.62,
                "reason": "Borderline wording.",
            }
        ),
        "cand_0006": _judge_reply(
            {
                "understandable_without_passage": True,
                "names_library_or_feature": True,
                "passage_assessments": {
                    "fastapi/tutorial/depends::0": "none",
                    "fastapi/tutorial/depends::1": "full",
                },
                "rewritten_question": "How does FastAPI cache dependency outputs per request?",
                "confidence": 0.91,
                "reason": "Supported by sub-dependencies passage instead.",
            }
        ),
    }

    calls: list[dict[str, Any]] = []

    def mock_llm(**kwargs: Any) -> dict[str, Any]:
        calls.append(kwargs)
        assert kwargs["model"] == "openai/gpt-oss-120b"
        assert kwargs["reasoning_effort"] == "medium"
        assert kwargs["temperature"] == 0.0
        for cid, reply in responses.items():
            if f"Candidate ID: {cid}\n" in kwargs["user_prompt"]:
                return reply
        raise AssertionError(f"Unexpected prompt: {kwargs['user_prompt'][:80]}")

    summary = auto_triage.run_auto_triage(
        candidates_path=candidates_path,
        triage_path=triage_path,
        corpus_path=corpus_path,
        questions_path=questions_path,
        cache_db_path=cache_db,
        llm_fn=mock_llm,
    )
    assert summary["processed"] == 6
    assert len(calls) == 6

    triaged = {r["candidate_id"]: r for r in auto_triage.load_jsonl(triage_path)}
    assert "cand_0000" not in triaged
    assert triaged["cand_0001"]["auto_decision"] == "edit_accept"
    assert triaged["cand_0001"]["auto_gold_ids"] == ["fastapi/tutorial/depends::0"]
    assert triaged["cand_0002"]["auto_decision"] == "reject"
    assert any("rewrite_shared_run" in r for r in triaged["cand_0002"]["rejection_reasons"])
    assert triaged["cand_0003"]["auto_decision"] == "reject"
    assert any("example_code_only" in r for r in triaged["cand_0003"]["rejection_reasons"])
    assert triaged["cand_0004"]["auto_decision"] == "reject"
    assert any("meta_mention" in r for r in triaged["cand_0004"]["rejection_reasons"])
    assert triaged["cand_0005"]["auto_decision"] == "uncertain"
    assert triaged["cand_0006"]["auto_decision"] == "uncertain"
    assert triaged["cand_0006"]["auto_gold_ids"] == ["fastapi/tutorial/depends::1"]

    # Resuming again must make 0 new LLM calls
    summary2 = auto_triage.run_auto_triage(
        candidates_path=candidates_path,
        triage_path=triage_path,
        corpus_path=corpus_path,
        questions_path=questions_path,
        cache_db_path=cache_db,
        llm_fn=lambda **_kw: (_ for _ in ()).throw(AssertionError("Should not call LLM on resume")),
    )
    assert summary2["processed"] == 0
    assert summary2["skipped_existing"] == 6


def test_auto_triage_unanswerable_jaccard_cap_and_quota_resume(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    corpus_path = _make_corpus(tmp_path)
    questions_path = tmp_path / "questions.jsonl"
    questions_path.write_text("", encoding="utf-8")
    triage_path = tmp_path / "triage.jsonl"
    cache_db = tmp_path / "cache.sqlite"
    candidates_path = tmp_path / "candidates.jsonl"

    candidates = [
        # Accept #1 using Query param cap slot 1 (`Query` + invented `max_hop_depth`)
        {
            "candidate_id": "cand_u1",
            "question": "Does FastAPI Query support `max_hop_depth` for nested filters?",
            "suggested_qtype": "unanswerable",
            "suggested_gold_ids": [],
            "category": "invented_parameter",
            "status": "pending",
        },
        # Accept #2 using `Query` (cap slot 2 for `query`) with invented `retry_budget`
        {
            "candidate_id": "cand_u2",
            "question": "How does `retry_budget` alter FastAPI Query parsing behavior?",
            "suggested_qtype": "unanswerable",
            "suggested_gold_ids": [],
            "category": "invented_parameter",
            "status": "pending",
        },
        # Reject #3: `query` cap (2) already reached!
        {
            "candidate_id": "cand_u3",
            "question": "Can `trace_tag` enable audit logs on FastAPI Query endpoints?",
            "suggested_qtype": "unanswerable",
            "suggested_gold_ids": [],
            "category": "invented_parameter",
            "status": "pending",
        },
        # Reject #4: near-duplicate Jaccard > 0.6 of u1
        {
            "candidate_id": "cand_u4",
            "question": "Does FastAPI Query support `max_hop_depth` on nested query filters?",
            "suggested_qtype": "unanswerable",
            "suggested_gold_ids": [],
            "category": "invented_parameter",
            "status": "pending",
        },
        # Reject #5: invented_parameter actually exists in corpus (`strict`)
        {
            "candidate_id": "cand_u5",
            "question": "How does Pydantic `strict` break ConfigDict schemas?",
            "suggested_qtype": "unanswerable",
            "suggested_gold_ids": [],
            "category": "invented_parameter",
            "status": "pending",
        },
        # Quota test candidate (hits 429 daily quota on first try)
        {
            "candidate_id": "cand_u6",
            "question": "Does FastAPI Middleware support `ghost_cache` headers?",
            "suggested_qtype": "unanswerable",
            "suggested_gold_ids": [],
            "category": "invented_parameter",
            "status": "pending",
        },
    ]
    _write_jsonl(candidates_path, candidates)

    quota_state = {"triggered": False}

    def mock_llm(**kwargs: Any) -> dict[str, Any]:
        usr_p = kwargs["user_prompt"]
        if "Candidate ID: cand_u6\n" in usr_p and not quota_state["triggered"]:
            quota_state["triggered"] = True
            resp = requests.Response()
            resp.status_code = 429
            resp._content = b'{"error": {"message": "Rate limit reached: tokens per day (TPD)"}}'
            raise requests.HTTPError("429 Too Many Requests", response=resp)
        if "Answer attempt over all 10 passages:" in usr_p:
            return _judge_reply(
                {
                    "can_answer": "none",
                    "addresses_main_intent": False,
                    "answer_attempt": "",
                    "quoted_support": [],
                    "main_intent": "configure missing parameter",
                    "top5_intent_documented": {},
                    "confused_two_api_premise": False,
                    "unsupported_claim": "",
                    "missing_thing": "missing undocumented parameter",
                    "confidence": 0.90,
                    "explanation": "Parameter is not documented.",
                }
            )
        if "Respond with a single JSON object:\n- \"expanded_terms\"" in usr_p:
            return _judge_reply({"expanded_terms": ["nonexistent_term_a", "nonexistent_term_b", "nonexistent_term_c", "nonexistent_term_d", "nonexistent_term_e"]})
        if "Merged top " in usr_p:
            return _judge_reply(
                {
                    "can_answer": "none",
                    "addresses_main_intent": False,
                    "answer_attempt": "",
                    "quoted_support": [],
                    "expanded_real_api_hits": [],
                    "any_expanded_real_api_addresses_intent": False,
                    "missing_thing": "missing undocumented parameter",
                    "confidence": 0.90,
                    "explanation": "Merged passages still lack the parameter.",
                }
            )
        return _judge_reply(
            {
                "answers_any": False,
                "answering_passages": {},
                "is_natural": True,
                "confidence": 0.90,
                "reason": "Not documented.",
            }
        )

    summary = auto_triage.run_auto_triage(
        candidates_path=candidates_path,
        triage_path=triage_path,
        corpus_path=corpus_path,
        questions_path=questions_path,
        cache_db_path=cache_db,
        llm_fn=mock_llm,
    )
    assert summary["stopped_on_quota"] is True
    assert summary["processed"] == 5
    out_txt = capsys.readouterr().out
    assert "Resume with:" in out_txt

    triaged = {r["candidate_id"]: r for r in auto_triage.load_jsonl(triage_path)}
    assert triaged["cand_u1"]["auto_decision"] == "accept"
    assert triaged["cand_u2"]["auto_decision"] == "accept"
    assert triaged["cand_u3"]["auto_decision"] == "reject"
    assert any("api_param_cap_reached:query" in r for r in triaged["cand_u3"]["rejection_reasons"])
    assert triaged["cand_u4"]["auto_decision"] == "reject"
    assert any("near_duplicate_jaccard" in r for r in triaged["cand_u4"]["rejection_reasons"])
    assert triaged["cand_u5"]["auto_decision"] == "reject"
    assert any("identifier_in_corpus:strict" in r for r in triaged["cand_u5"]["rejection_reasons"])

    # Resume finishes cand_u6 cleanly
    summary_resumed = auto_triage.run_auto_triage(
        candidates_path=candidates_path,
        triage_path=triage_path,
        corpus_path=corpus_path,
        questions_path=questions_path,
        cache_db_path=cache_db,
        llm_fn=mock_llm,
    )
    assert summary_resumed["stopped_on_quota"] is False
    assert summary_resumed["processed"] == 1

    # Report verification
    _, corpus_by_id = auto_triage.load_corpus(corpus_path)
    report = auto_triage_report.compute_triage_report(
        auto_triage.load_jsonl(triage_path), corpus_by_id=corpus_by_id
    )
    assert report["total_triaged"] == 6
    assert report["accepted_total"] == 3
    assert report["by_decision"]["reject"] == 3
    # u1, u2, u6 each make 4 calls (screen + deep_verify + expand + merged) + u3, u4, u5 make 1 call = 15 calls
    assert report["token_usage"]["total_tokens"] == 15 * 170


def test_draft_hard_three_call_verification_mixup_and_gate(tmp_path: Path) -> None:
    corpus_path = _make_corpus(tmp_path)
    questions_path = tmp_path / "questions.jsonl"
    questions_path.write_text("", encoding="utf-8")
    triage_path = tmp_path / "triage.jsonl"
    cache_db = tmp_path / "cache.sqlite"

    # 1. Confirm 200-call gate aborts when planned calls > max_calls and user declines
    with pytest.raises(RuntimeError, match="Aborted"):
        draft_hard.run_draft_hard(
            multi_count=2,
            mixup_count=2,
            corpus_path=corpus_path,
            triage_path=triage_path,
            questions_path=questions_path,
            cache_db_path=cache_db,
            max_calls=5,  # planned = 2*4 + 2*2 = 12 > 5
            llm_fn=lambda **_kw: _judge_reply({}),
            input_fn=lambda _p: "n",
        )

    # 2. Run 2 multi pairs (Pair 1 passes 3-call check; Pair 2 fails because A alone suffices) + 1 mixup
    multi_call_idx = {"n": 0}

    def mock_llm(**kwargs: Any) -> dict[str, Any]:
        sys_p = kwargs["system_prompt"]
        usr_p = kwargs["user_prompt"]
        if "challenging multi-passage" in sys_p:
            multi_call_idx["n"] += 1
            return {
                "response_text": f"How do FastAPI or Pydantic features combine in scenario {multi_call_idx['n']}?",
                "prompt_tokens": 50,
                "completion_tokens": 20,
                "reasoning_tokens": 0,
                "total_tokens": 70,
            }
        if "SINGLE passage is sufficient" in sys_p:
            # First multi pair -> A partial, B none; second multi pair -> Passage A full (must reject!)
            if "scenario 2" in usr_p and "Passage A (" in usr_p:
                return _judge_reply({"answers": "full", "confidence": 0.9, "reason": "A alone answers."})
            return _judge_reply({"answers": "partial" if "Passage A (" in usr_p else "none", "confidence": 0.9, "reason": "Incomplete alone."})
        if "TWO passages together" in sys_p:
            return _judge_reply(
                {
                    "answers": "full",
                    "understandable_without_passage": True,
                    "names_library_or_feature": True,
                    "confidence": 0.92,
                    "reason": "Both required.",
                }
            )
        if "UNANSWERABLE technical" in sys_p:
            return {
                "response_text": "Does Pydantic BaseModel support FastAPI Depends route injection directly?",
                "prompt_tokens": 40,
                "completion_tokens": 15,
                "reasoning_tokens": 0,
                "total_tokens": 55,
            }
        # Unanswerable verifier
        return _judge_reply(
            {
                "answers_any": False,
                "answering_passages": {},
                "is_natural": True,
                "confidence": 0.88,
                "reason": "False mixup unsupported by docs.",
            }
        )

    summary = draft_hard.run_draft_hard(
        multi_count=2,
        mixup_count=1,
        corpus_path=corpus_path,
        triage_path=triage_path,
        questions_path=questions_path,
        cache_db_path=cache_db,
        max_calls=200,
        llm_fn=mock_llm,
        input_fn=lambda _p: "y",
    )
    assert summary["multi_attempted"] == 2
    assert summary["mixup_attempted"] == 1
    assert summary["records_written"] == 3

    rows = auto_triage.load_jsonl(triage_path)
    assert rows[0]["qtype"] == "multi"
    assert rows[0]["auto_decision"] == "accept"
    assert len(rows[0]["auto_gold_ids"]) == 2
    assert rows[1]["qtype"] == "multi"
    assert rows[1]["auto_decision"] == "reject"
    assert "passage_a_alone_sufficient" in rows[1]["rejection_reasons"]
    assert rows[2]["qtype"] == "unanswerable"
    assert rows[2]["category"] == "fastapi_pydantic_mixup"
    assert rows[2]["auto_decision"] == "accept"


def test_audit_cli_report_and_finalize_gate(tmp_path: Path) -> None:
    corpus_path = _make_corpus(tmp_path)
    questions_path = tmp_path / "questions.jsonl"
    triage_path = tmp_path / "triage.jsonl"
    audit_path = tmp_path / "audit.jsonl"

    # 1 human + 10 non-human existing questions
    existing_qs = [
        {
            "qid": "q0001",
            "question": "Human baseline question?",
            "answerable": True,
            "qtype": "single",
            "gold_ids": ["fastapi/tutorial/depends::0"],
            "split": "unassigned",
            "origin": "human",
        }
    ]
    for i in range(2, 12):
        qt = "unanswerable" if i >= 9 else "single"
        existing_qs.append(
            {
                "qid": f"q{i:04d}",
                "question": f"Existing question {i} about FastAPI?",
                "answerable": qt != "unanswerable",
                "qtype": qt,
                "gold_ids": [] if qt == "unanswerable" else ["fastapi/tutorial/depends::0"],
                "split": "unassigned",
                "origin": "llm_curated",
            }
        )
    _write_jsonl(questions_path, existing_qs)

    # 35 auto-accepted triage items (including >= 7 unanswerable so pool has >= 10 unanswerable) + 2 uncertain
    triage_rows: list[dict[str, Any]] = []
    for i in range(1, 36):
        is_unans = i <= 8
        triage_rows.append(
            {
                "candidate_id": f"cand_t{i:03d}",
                "draft_question": f"Draft question {i}?",
                "question": f"Triaged question {i} in FastAPI?",
                "qtype": "unanswerable" if is_unans else ("paraphrase" if i % 2 == 0 else "single"),
                "auto_gold_ids": [] if is_unans else ["pydantic/concepts/config::0"],
                "auto_decision": "edit_accept" if i % 3 == 0 else "accept",
                "auto_reason": "Judge verified",
                "confidence": 0.91,
                "source": "pydantic" if not is_unans else "fastapi",
            }
        )
    triage_rows.append(
        {
            "candidate_id": "cand_unc1",
            "draft_question": "Uncertain draft 1?",
            "question": "Uncertain question 1 about middleware?",
            "qtype": "single",
            "auto_gold_ids": ["fastapi/tutorial/middleware::0"],
            "auto_decision": "uncertain",
            "auto_reason": "low_confidence:0.61",
            "confidence": 0.61,
            "source": "fastapi",
        }
    )
    _write_jsonl(triage_path, triage_rows)

    _, corpus_by_id = auto_triage.load_corpus(corpus_path)
    queue = audit_cli.build_audit_set(
        questions=existing_qs,
        triage_records=triage_rows,
        corpus_by_id=corpus_by_id,
        sample_size=40,
        min_unanswerable=8,
        seed=42,
    )
    random_items = [it for it in queue if it["in_random_sample"]]
    uncertain_items = [it for it in queue if not it["in_random_sample"]]
    assert len(random_items) == 40
    assert sum(1 for it in random_items if it["qtype"] == "unanswerable") >= 8
    assert all(it["item_id"] != "q0001" for it in random_items)
    assert [it["item_id"] for it in uncertain_items] == ["cand_unc1"]

    # Interactive session with quit after 1 item, then resume to finish all 41 items
    # Mark first 2 random items as disagree + fix (agreement = 38/40 = 0.95 >= 0.90), rest agree
    first_inputs = iter(["d", "bad_phrasing", "slightly awkward", "q"])
    outs: list[str] = []
    res1 = audit_cli.run_audit_session(
        questions_path=questions_path,
        triage_path=triage_path,
        corpus_path=corpus_path,
        audit_path=audit_path,
        input_fn=lambda _p: next(first_inputs),
        output_fn=outs.append,
        seed=42,
    )
    assert res1["quit_early"] is True
    assert res1["newly_audited"] == 1
    assert "Top 3 BM25 Hits" in "\n".join(outs) or "Gold Passages (FULL)" in "\n".join(outs)

    # Resume remaining 40 items: 1 fix (on item #2), rest agree
    resume_answers: list[str] = [
        "f",
        "Fixed second item question?",
        "",
        "",
        "fixed",
        "",
    ]
    for _ in range(39):
        resume_answers.append("a")
    resume_iter = iter(resume_answers)
    res2 = audit_cli.run_audit_session(
        questions_path=questions_path,
        triage_path=triage_path,
        corpus_path=corpus_path,
        audit_path=audit_path,
        input_fn=lambda _p: next(resume_iter),
        output_fn=lambda _s: None,
        seed=42,
    )
    assert res2["quit_early"] is False
    assert res2["already_audited"] == 1
    assert res2["newly_audited"] == 40

    rep = audit_report.compute_audit_report(audit_report.load_audit_records(audit_path))
    assert rep["random_sample"]["total"] == 40
    assert rep["random_sample"]["agree"] == 38
    assert rep["random_sample"]["agreement_rate"] == pytest.approx(0.95, abs=1e-4)
    assert rep["random_sample"]["ci_95"][0] < 0.95 < rep["random_sample"]["ci_95"][1]
    assert len(rep["disagreements"]) == 2
    assert rep["uncertain_items"]["total"] == 1

    # Check finalize refuses below 0.90 unless --force with reason
    with pytest.raises(RuntimeError, match="Refusing to finalize"):
        finalize_questions.finalize_questions(
            questions_path=questions_path,
            triage_path=triage_path,
            audit_path=audit_path,
            corpus_path=corpus_path,
            min_agreement=0.98,
        )

    # Finalize succeeds at default 0.90 threshold
    fin = finalize_questions.finalize_questions(
        questions_path=questions_path,
        triage_path=triage_path,
        audit_path=audit_path,
        corpus_path=corpus_path,
    )
    final_qs = load_questions(questions_path)
    errors = validate_annotation_questions(final_qs, valid_passage_ids=set(corpus_by_id.keys()))
    assert errors == []
    assert final_qs[0]["qid"] == "q0001"
    assert final_qs[0]["origin"] == "human"
    assert fin["added_total"] == len(final_qs) - 11
    origins_new = {r["origin"] for r in final_qs[11:]}
    assert origins_new == {"llm_triaged_human_audited", "llm_triaged"}
    assert all("draft_question" in r and "auto_reason" in r and "confidence" in r for r in final_qs[11:])

    # Check --force requires non-empty reason and stores it
    with pytest.raises(ValueError, match="requires a non-empty --force-reason"):
        finalize_questions.finalize_questions(
            questions_path=questions_path,
            triage_path=triage_path,
            audit_path=audit_path,
            corpus_path=corpus_path,
            min_agreement=0.99,
            force=True,
            force_reason="",
        )

    # Check --force with non-empty reason overrides gate and stores force_reason on new records
    q_force = tmp_path / "questions_force.jsonl"
    _write_jsonl(q_force, existing_qs)
    fin_forced = finalize_questions.finalize_questions(
        questions_path=q_force,
        triage_path=triage_path,
        audit_path=audit_path,
        corpus_path=corpus_path,
        min_agreement=0.99,
        force=True,
        force_reason="Audit pilot override",
    )
    assert fin_forced["forced"] is True
    assert fin_forced["force_reason"] == "Audit pilot override"
    forced_qs = load_questions(q_force)
    assert all(r.get("force_reason") == "Audit pilot override" for r in forced_qs[11:])


def test_auto_triage_extra_gold_understandability_recheck_and_unans_shorten(tmp_path: Path) -> None:
    corpus_path = _make_corpus(tmp_path)
    questions_path = tmp_path / "questions.jsonl"
    questions_path.write_text("", encoding="utf-8")
    triage_path = tmp_path / "triage.jsonl"
    cache_db = tmp_path / "cache.sqlite"
    candidates_path = tmp_path / "candidates.jsonl"

    candidates = [
        # 1. Suggested gold is full AND extra gold is full -> accept/edit_accept (NOT uncertain), record extra_gold_ids
        {
            "candidate_id": "cand_extra",
            "question": "How does FastAPI handle Depends and Sub-dependencies?",
            "suggested_qtype": "single",
            "suggested_gold_ids": ["fastapi/tutorial/depends::0"],
            "status": "pending",
        },
        # 2. First call says understandable=False -> re-ask with rewrite -> second call passes -> edit_accept
        {
            "candidate_id": "cand_reask_ok",
            "question": "How is extra configured?",
            "suggested_qtype": "single",
            "suggested_gold_ids": ["pydantic/concepts/config::0"],
            "status": "pending",
        },
        # 3. First call says understandable=False -> re-ask with rewrite -> second call still False -> reject
        {
            "candidate_id": "cand_reask_fail",
            "question": "How does it configure things?",
            "suggested_qtype": "single",
            "suggested_gold_ids": ["pydantic/concepts/config::1"],
            "status": "pending",
        },
        # 4. Unanswerable over 20 words -> judge asked once for shorter version (<20 words) -> edit_accept
        {
            "candidate_id": "cand_short_ok",
            "question": (
                "How can you configure a FastAPI Pydantic Query parameter to enable the custom "
                "`allow_uuid` validation flag inside `ConfigDict` so that non UUID values fail validation automatically?"
            ),
            "suggested_qtype": "unanswerable",
            "suggested_gold_ids": [],
            "category": "invented_parameter",
            "status": "pending",
        },
        # 5. Unanswerable over 20 words -> judge's shorter version is STILL >= 20 words -> reject
        {
            "candidate_id": "cand_short_fail",
            "question": (
                "Can you configure Pydantic BaseModel to accept a nonexistent `ghost_flag` parameter "
                "across nested settings models during FastAPI startup and dependency validation steps?"
            ),
            "suggested_qtype": "unanswerable",
            "suggested_gold_ids": [],
            "category": "invented_parameter",
            "status": "pending",
        },
    ]
    _write_jsonl(candidates_path, candidates)

    def mock_llm(**kwargs: Any) -> dict[str, Any]:
        usr_p = kwargs["user_prompt"]
        if "Candidate ID: cand_extra\n" in usr_p:
            return _judge_reply(
                {
                    "understandable_without_passage": True,
                    "names_library_or_feature": True,
                    "passage_assessments": {
                        "fastapi/tutorial/depends::0": "full",
                        "fastapi/tutorial/depends::1": "full",
                    },
                    "rewritten_question": "How does FastAPI resolve Depends and sub-dependencies?",
                    "confidence": 0.94,
                    "reason": "Both passages fully answer.",
                }
            )
        if "Candidate ID: cand_reask_ok\n" in usr_p:
            if "Candidate question: How is extra configured?" in usr_p:
                return _judge_reply(
                    {
                        "understandable_without_passage": False,
                        "names_library_or_feature": False,
                        "passage_assessments": {"pydantic/concepts/config::0": "full"},
                        "rewritten_question": "How does Pydantic ConfigDict forbid unknown input fields?",
                        "confidence": 0.90,
                        "reason": "Needs library context.",
                    }
                )
            return _judge_reply(
                {
                    "understandable_without_passage": True,
                    "names_library_or_feature": True,
                    "passage_assessments": {"pydantic/concepts/config::0": "full"},
                    "rewritten_question": "How does Pydantic ConfigDict forbid unknown input fields?",
                    "confidence": 0.93,
                    "reason": "Self-contained after rewrite.",
                }
            )
        if "Candidate ID: cand_reask_fail\n" in usr_p:
            if "Candidate question: How does it configure things?" in usr_p:
                return _judge_reply(
                    {
                        "understandable_without_passage": False,
                        "names_library_or_feature": False,
                        "passage_assessments": {"pydantic/concepts/config::1": "full"},
                        "rewritten_question": "How does this configure strict mode?",
                        "confidence": 0.85,
                        "reason": "Pronoun unclear.",
                    }
                )
            return _judge_reply(
                {
                    "understandable_without_passage": False,
                    "names_library_or_feature": True,
                    "passage_assessments": {"pydantic/concepts/config::1": "full"},
                    "rewritten_question": "How does this configure strict mode?",
                    "confidence": 0.82,
                    "reason": "Still vague.",
                }
            )
        if "Candidate ID: cand_short_ok\n" in usr_p:
            if "Respond with a single JSON object:\n- \"expanded_terms\"" in usr_p:
                return _judge_reply({"expanded_terms": ["allow_uuid", "uuid_mode", "ConfigDict", "UUID", "Query"]})
            if "Merged top " in usr_p:
                return _judge_reply(
                    {
                        "can_answer": "none",
                        "addresses_main_intent": False,
                        "answer_attempt": "",
                        "quoted_support": [],
                        "expanded_real_api_hits": [{"term": "ConfigDict", "is_real_api_identifier": True, "passage_id": "pydantic/concepts/config::0", "addresses_main_intent": False}],
                        "any_expanded_real_api_addresses_intent": False,
                        "missing_thing": "allow_uuid option in ConfigDict",
                        "confidence": 0.95,
                        "explanation": "Still absent from merged passages.",
                    }
                )
            if "Answer attempt over all 10 passages:" in usr_p:
                return _judge_reply(
                    {
                        "can_answer": "none",
                        "addresses_main_intent": False,
                        "answer_attempt": "",
                        "quoted_support": [],
                        "main_intent": "enable allow_uuid flag in ConfigDict",
                        "top5_intent_documented": {},
                        "confused_two_api_premise": False,
                        "unsupported_claim": "",
                        "missing_thing": "allow_uuid option in ConfigDict",
                        "confidence": 0.95,
                        "explanation": "allow_uuid option does not exist.",
                    }
                )
            if "shorter_question" in usr_p:
                return _judge_reply(
                    {
                        "shorter_question": "Does Pydantic ConfigDict support an `allow_uuid` flag for query validation?",
                        "answers_any": False,
                        "answering_passages": {},
                        "is_natural": True,
                        "confidence": 0.95,
                        "reason": "Concise unanswerable.",
                    }
                )
            return _judge_reply(
                {
                    "answers_any": False,
                    "answering_passages": {},
                    "is_natural": True,
                    "confidence": 0.96,
                    "reason": "allow_uuid not documented.",
                }
            )
        if "Candidate ID: cand_short_fail\n" in usr_p:
            if "shorter_question" in usr_p:
                return _judge_reply(
                    {
                        "shorter_question": (
                            "Can you configure Pydantic BaseModel to support a nonexistent `ghost_flag` parameter "
                            "across nested settings models during FastAPI startup validation checks in Python?"
                        ),
                        "answers_any": False,
                        "answering_passages": {},
                        "is_natural": True,
                        "confidence": 0.90,
                        "reason": "Still long.",
                    }
                )
            return _judge_reply(
                {
                    "answers_any": False,
                    "answering_passages": {},
                    "is_natural": True,
                    "confidence": 0.91,
                    "reason": "Not documented.",
                }
            )
        raise AssertionError(f"Unexpected prompt: {usr_p[:120]}")

    summary = auto_triage.run_auto_triage(
        candidates_path=candidates_path,
        triage_path=triage_path,
        corpus_path=corpus_path,
        questions_path=questions_path,
        cache_db_path=cache_db,
        llm_fn=mock_llm,
    )
    assert summary["processed"] == 5
    # 1 call for cand_extra + 2 each for reask_ok/fail/short_fail + 5 for cand_short_ok = 12
    assert summary["live_calls"] == 12

    triaged = {r["candidate_id"]: r for r in auto_triage.load_jsonl(triage_path)}
    assert triaged["cand_extra"]["auto_decision"] == "edit_accept"
    assert triaged["cand_extra"]["auto_gold_ids"] == ["fastapi/tutorial/depends::0", "fastapi/tutorial/depends::1"]
    assert triaged["cand_extra"]["extra_gold_ids"] == ["fastapi/tutorial/depends::1"]

    assert triaged["cand_reask_ok"]["auto_decision"] == "edit_accept"
    assert triaged["cand_reask_ok"]["question"] == "How does Pydantic ConfigDict forbid unknown input fields?"

    assert triaged["cand_reask_fail"]["auto_decision"] == "reject"
    assert "not_understandable_without_passage" in triaged["cand_reask_fail"]["rejection_reasons"]

    assert triaged["cand_short_ok"]["auto_decision"] == "edit_accept"
    assert len(triaged["cand_short_ok"]["question"].split()) < 20
    assert triaged["cand_short_ok"]["missing_thing"] == "allow_uuid option in ConfigDict"
    assert triaged["cand_short_ok"]["evidence"] == [
        "pydantic/concepts/config::1",
        "pydantic/concepts/config::0",
    ]

    assert triaged["cand_short_fail"]["auto_decision"] == "reject"
    assert "not_under_20_words" in triaged["cand_short_fail"]["rejection_reasons"]


def test_unanswerable_deep_verify_version_hypothetical_and_mixup_rules(tmp_path: Path) -> None:
    corpus_path = _make_corpus(tmp_path)
    questions_path = tmp_path / "questions.jsonl"
    questions_path.write_text("", encoding="utf-8")
    triage_path = tmp_path / "triage.jsonl"
    cache_db = tmp_path / "cache.sqlite"
    candidates_path = tmp_path / "candidates.jsonl"

    candidates = [
        # 1. Version rule failure ("Pydantic v2.14.4")
        {
            "candidate_id": "u_ver",
            "question": "How can Pydantic v2.14.4 auto-resolve cyclic references without manual forward references?",
            "suggested_qtype": "unanswerable",
            "suggested_gold_ids": [],
            "status": "pending",
        },
        # 2. Hypothetical rule failure ("what happens if ... accepts")
        {
            "candidate_id": "u_hyp1",
            "question": "What happens if FastAPI Depends accepts a `timeout` parameter?",
            "suggested_qtype": "unanswerable",
            "suggested_gold_ids": [],
            "category": "invented_parameter",
            "status": "pending",
        },
        # 3. Hypothetical rule failure ("if X were")
        {
            "candidate_id": "u_hyp2",
            "question": "What changes if `strict` mode were enabled on FastAPI Middleware?",
            "suggested_qtype": "unanswerable",
            "suggested_gold_ids": [],
            "status": "pending",
        },
        # 4. Direct existence question ("Does X accept Y?") -> ALLOWED
        {
            "candidate_id": "u_exist_does",
            "question": "Does FastAPI Depends accept a `timeout` parameter?",
            "suggested_qtype": "unanswerable",
            "suggested_gold_ids": [],
            "category": "invented_parameter",
            "status": "pending",
        },
        # 5. Direct existence question ("Is there a Z option in X?") -> ALLOWED
        {
            "candidate_id": "u_exist_is",
            "question": "Is there a `max_retries` option in FastAPI Depends?",
            "suggested_qtype": "unanswerable",
            "suggested_gold_ids": [],
            "category": "invented_parameter",
            "status": "pending",
        },
        # 6. Answer-attempt succeeded -> REJECT and store answer_attempt
        {
            "candidate_id": "u_attempt",
            "question": "Does Pydantic ConfigDict provide `audit_mode` handling?",
            "suggested_qtype": "unanswerable",
            "suggested_gold_ids": [],
            "category": "invented_parameter",
            "status": "pending",
        },
        # 7. Main-intent documented in top 5 hits -> REJECT
        {
            "candidate_id": "u_intent",
            "question": "Can you configure unknown fields behavior using FastAPI `mystery_opt`?",
            "suggested_qtype": "unanswerable",
            "suggested_gold_ids": [],
            "category": "invented_parameter",
            "status": "pending",
        },
        # 8. Confused two-API mix-up premise without category='fastapi_pydantic_mixup' -> REJECT
        {
            "candidate_id": "u_confused",
            "question": "How can I use Pydantic ConfigDict to set a FastAPI HTTP header?",
            "suggested_qtype": "unanswerable",
            "suggested_gold_ids": [],
            "status": "pending",
        },
        # 9. Valid fastapi_pydantic_mixup with named unsupported_claim -> ACCEPT
        {
            "candidate_id": "u_mixup_ok",
            "question": "Can Pydantic ConfigDict configure FastAPI APIRouter CORS headers?",
            "suggested_qtype": "unanswerable",
            "suggested_gold_ids": [],
            "category": "fastapi_pydantic_mixup",
            "status": "pending",
        },
    ]
    _write_jsonl(candidates_path, candidates)

    def mock_llm(**kwargs: Any) -> dict[str, Any]:
        usr_p = kwargs["user_prompt"]
        if "Respond with a single JSON object:\n- \"expanded_terms\"" in usr_p:
            return _judge_reply({"expanded_terms": ["Depends", "ConfigDict", "APIRouter", "timeout", "max_retries"]})
        if "Merged top " in usr_p:
            return _judge_reply(
                {
                    "can_answer": "none",
                    "addresses_main_intent": False,
                    "answer_attempt": "",
                    "quoted_support": [],
                    "expanded_real_api_hits": [],
                    "any_expanded_real_api_addresses_intent": False,
                    "missing_thing": "undocumented timeout/max_retries option on Depends",
                    "confidence": 0.94,
                    "explanation": "Not documented in merged passages.",
                }
            )
        if "Answer attempt over all 10 passages:" in usr_p:
            if "Candidate ID: u_attempt\n" in usr_p:
                return _judge_reply(
                    {
                        "can_answer": "partial",
                        "addresses_main_intent": True,
                        "answer_attempt": "ConfigDict handles unknown fields via extra='forbid'.",
                        "quoted_support": ["Pydantic models configure unknown input field handling through ConfigDict(extra='forbid')."],
                        "main_intent": "configure unknown fields handling",
                        "top5_intent_documented": {"pydantic/concepts/config::0": False},
                        "confused_two_api_premise": False,
                        "unsupported_claim": "",
                        "missing_thing": "",
                        "confidence": 0.90,
                        "explanation": "Partially answered by ConfigDict.",
                    }
                )
            if "Candidate ID: u_intent\n" in usr_p:
                return _judge_reply(
                    {
                        "can_answer": "none",
                        "addresses_main_intent": False,
                        "answer_attempt": "",
                        "quoted_support": [],
                        "main_intent": "configure unknown fields behavior",
                        "top5_intent_documented": {"pydantic/concepts/config::0": True},
                        "confused_two_api_premise": False,
                        "unsupported_claim": "",
                        "missing_thing": "mystery_opt parameter",
                        "confidence": 0.88,
                        "explanation": "Intent already documented in top 5 passage.",
                    }
                )
            if "Candidate ID: u_confused\n" in usr_p:
                return _judge_reply(
                    {
                        "can_answer": "none",
                        "addresses_main_intent": False,
                        "answer_attempt": "",
                        "quoted_support": [],
                        "main_intent": "set HTTP header with ConfigDict",
                        "top5_intent_documented": {},
                        "confused_two_api_premise": True,
                        "unsupported_claim": "ConfigDict setting FastAPI headers",
                        "missing_thing": "ConfigDict HTTP header support",
                        "confidence": 0.92,
                        "explanation": "Confused mix-up of Pydantic ConfigDict and FastAPI response headers.",
                    }
                )
            if "Candidate ID: u_mixup_ok\n" in usr_p:
                return _judge_reply(
                    {
                        "can_answer": "none",
                        "addresses_main_intent": False,
                        "answer_attempt": "",
                        "quoted_support": [],
                        "main_intent": "configure APIRouter CORS via ConfigDict",
                        "top5_intent_documented": {},
                        "confused_two_api_premise": True,
                        "unsupported_claim": "Pydantic ConfigDict does not configure FastAPI APIRouter CORS headers",
                        "missing_thing": "ConfigDict CORS configuration on APIRouter",
                        "confidence": 0.94,
                        "explanation": "Docs do not support configuring APIRouter CORS via ConfigDict.",
                    }
                )
            return _judge_reply(
                {
                    "can_answer": "none",
                    "addresses_main_intent": False,
                    "answer_attempt": "",
                    "quoted_support": [],
                    "main_intent": "check undocumented Depends parameter",
                    "top5_intent_documented": {},
                    "confused_two_api_premise": False,
                    "unsupported_claim": "",
                    "missing_thing": "undocumented timeout/max_retries option on Depends",
                    "confidence": 0.95,
                    "explanation": "Option does not exist on FastAPI Depends.",
                }
            )
        return _judge_reply(
            {
                "answers_any": False,
                "answering_passages": {},
                "is_natural": True,
                "confidence": 0.94,
                "reason": "Not documented.",
            }
        )

    summary = auto_triage.run_auto_triage(
        candidates_path=candidates_path,
        triage_path=triage_path,
        corpus_path=corpus_path,
        questions_path=questions_path,
        cache_db_path=cache_db,
        llm_fn=mock_llm,
    )
    assert summary["processed"] == 9
    triaged = {r["candidate_id"]: r for r in auto_triage.load_jsonl(triage_path)}

    assert triaged["u_ver"]["auto_decision"] == "reject"
    assert "version_or_release_reference" in triaged["u_ver"]["rejection_reasons"]

    assert triaged["u_hyp1"]["auto_decision"] == "reject"
    assert "hypothetical_phrasing" in triaged["u_hyp1"]["rejection_reasons"]

    assert triaged["u_hyp2"]["auto_decision"] == "reject"
    assert "hypothetical_phrasing" in triaged["u_hyp2"]["rejection_reasons"]

    assert triaged["u_exist_does"]["auto_decision"] == "accept"
    assert triaged["u_exist_does"]["missing_thing"] == "undocumented timeout/max_retries option on Depends"
    assert len(triaged["u_exist_does"]["evidence"]) == 3

    assert triaged["u_exist_is"]["auto_decision"] == "accept"
    assert len(triaged["u_exist_is"]["evidence"]) == 3

    assert triaged["u_attempt"]["auto_decision"] == "reject"
    assert "answer_attempt_succeeded" in triaged["u_attempt"]["rejection_reasons"]
    assert triaged["u_attempt"]["answer_attempt"]["answer_attempt"].startswith("ConfigDict handles")

    assert triaged["u_intent"]["auto_decision"] == "reject"
    assert "main_intent_documented" in triaged["u_intent"]["rejection_reasons"]

    assert triaged["u_confused"]["auto_decision"] == "reject"
    assert "confused_api_mixup_premise" in triaged["u_confused"]["rejection_reasons"]

    assert triaged["u_mixup_ok"]["auto_decision"] == "accept"
    assert triaged["u_mixup_ok"]["unsupported_claim"] == "Pydantic ConfigDict does not configure FastAPI APIRouter CORS headers"
    assert len(triaged["u_mixup_ok"]["evidence"]) == 3


def test_unanswerable_expansion_finds_hidden_answering_passage(tmp_path: Path) -> None:
    """Rejects unanswerable when answering passage is only reachable via an expanded doc term."""
    passages = []
    # 12 distractor passages sharing surface words ("property", "route", "schema", "decorator", "openapi")
    # so top-10 BM25 on the question is completely filled by distractors.
    for i in range(12):
        passages.append(
            {
                "id": f"fastapi/distractor::{i}",
                "source": "fastapi",
                "title": f"Distractor {i} > OpenAPI Schema Route Property Decorator",
                "text": (
                    f"FastAPI OpenAPI schema route property decorator overview part {i}. "
                    "Use app.openapi() to adjust global OpenAPI schema metadata, tags, and route property docs "
                    "across your application decorator definitions."
                ),
                "short": False,
                "in_cluster": False,
            }
        )
    # Hidden answering passage shares NONE of "property", "route", "schema", "decorator", "x-mergeable";
    # only contains the expanded API identifier `openapi_extra`.
    hidden_pid = "fastapi/tutorial/path-operation-advanced-configuration::hidden"
    passages.append(
        {
            "id": hidden_pid,
            "source": "fastapi",
            "title": "Path Operation Advanced Configuration",
            "text": (
                "FastAPI supports `openapi_extra` to inject arbitrary custom keys such as extension fields "
                "directly into an individual endpoint specification."
            ),
            "short": False,
            "in_cluster": False,
        }
    )

    corpus_path = tmp_path / "corpus.jsonl"
    _write_jsonl(corpus_path, passages)
    questions_path = tmp_path / "questions.jsonl"
    questions_path.write_text("", encoding="utf-8")
    triage_path = tmp_path / "triage.jsonl"
    cache_db = tmp_path / "cache.sqlite"
    candidates_path = tmp_path / "candidates.jsonl"

    candidates = [
        {
            "candidate_id": "cand_hidden_ans",
            "question": "How to add an 'x-mergeable' property to a FastAPI route's OpenAPI schema?",
            "suggested_qtype": "unanswerable",
            "suggested_gold_ids": [],
            "status": "pending",
        }
    ]
    _write_jsonl(candidates_path, candidates)

    def mock_llm(**kwargs: Any) -> dict[str, Any]:
        usr_p = kwargs["user_prompt"]
        if "Respond with a single JSON object:\n- \"expanded_terms\"" in usr_p:
            return _judge_reply(
                {
                    "expanded_terms": [
                        "openapi_extra",
                        "APIRoute",
                        "generate_unique_id",
                        "custom_openapi",
                        "include_in_schema",
                    ]
                }
            )
        if "Merged top " in usr_p:
            # Verify the hidden passage was unreachable initially, yet reached the merged set via `openapi_extra`
            assert hidden_pid in usr_p
            return _judge_reply(
                {
                    "can_answer": "partial",
                    "addresses_main_intent": True,
                    "answer_attempt": "Pass `openapi_extra` to inject custom keys into the endpoint specification.",
                    "quoted_support": [
                        "FastAPI supports `openapi_extra` to inject arbitrary custom keys such as extension fields directly into an individual endpoint specification."
                    ],
                    "expanded_real_api_hits": [
                        {
                            "term": "openapi_extra",
                            "is_real_api_identifier": True,
                            "passage_id": hidden_pid,
                            "addresses_main_intent": True,
                        }
                    ],
                    "any_expanded_real_api_addresses_intent": True,
                    "missing_thing": "",
                    "confidence": 0.94,
                    "explanation": "Found `openapi_extra` passage via expanded term retrieval.",
                }
            )
        if "Answer attempt over all 10 passages:" in usr_p:
            # Assert top-10 on original question ONLY saw distractors, NOT the hidden passage
            assert hidden_pid not in usr_p
            return _judge_reply(
                {
                    "can_answer": "none",
                    "addresses_main_intent": False,
                    "answer_attempt": "",
                    "quoted_support": [],
                    "main_intent": "add custom x-mergeable extension key to route",
                    "top5_intent_documented": {},
                    "confused_two_api_premise": False,
                    "unsupported_claim": "",
                    "missing_thing": "per-route OpenAPI extension option",
                    "confidence": 0.90,
                    "explanation": "Top 10 distractors only mention global app.openapi().",
                }
            )
        return _judge_reply(
            {
                "answers_any": False,
                "answering_passages": {},
                "is_natural": True,
                "confidence": 0.92,
                "reason": "Top 10 hits do not mention route extensions.",
            }
        )

    summary = auto_triage.run_auto_triage(
        candidates_path=candidates_path,
        triage_path=triage_path,
        corpus_path=corpus_path,
        questions_path=questions_path,
        cache_db_path=cache_db,
        llm_fn=mock_llm,
    )
    assert summary["processed"] == 1
    assert summary["decisions"] == {"reject": 1}

    rec = auto_triage.load_jsonl(triage_path)[0]
    assert rec["auto_decision"] == "reject"
    assert "answer_attempt_succeeded" in rec["rejection_reasons"]
    assert "expanded_real_api_addresses_intent" in rec["rejection_reasons"]
    assert hidden_pid in rec["merged_passage_ids"]
    assert rec["expanded_term_counts"]["openapi_extra"]["passage_count"] == 1
    assert "openapi_extra" in rec["answer_attempt"]["answer_attempt"]
