"""Tests for question schema validation, consistency rules, and label_cli workflow."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import label_cli
from verirag.data.questions import (
    append_question,
    load_corpus,
    load_questions,
    next_qid,
    validate_annotation_questions,
    validate_eval_questions,
    validate_question,
    validate_questions_dataset,
)

CORPUS_PATH = Path("data/corpus.jsonl")
QUESTIONS_PATH = Path("data/questions.jsonl")


@pytest.fixture(scope="module")
def real_corpus_ids() -> set[str]:
    if not CORPUS_PATH.is_file():
        pytest.skip("data/corpus.jsonl not present")
    _, by_id = load_corpus(CORPUS_PATH)
    return set(by_id.keys())


def _sample_corpus_file(tmp_path: Path) -> Path:
    passages = [
        {
            "id": "fastapi/tutorial/first-steps::0",
            "source": "fastapi",
            "title": "First Steps",
            "text": "FastAPI creates an ASGI application instance using the FastAPI class.",
            "source_path": "docs/en/docs/tutorial/first-steps.md",
            "commit_hash": "abc",
            "short": False,
            "in_cluster": False,
        },
        {
            "id": "pydantic/concepts/config::4",
            "source": "pydantic",
            "title": "Configuration > Extra",
            "text": "Set extra='forbid' in ConfigDict to reject unexpected input keys.",
            "source_path": "docs/concepts/config.md",
            "commit_hash": "def",
            "short": True,
            "in_cluster": True,
        },
        {
            "id": "pydantic/concepts/models::1",
            "source": "pydantic",
            "title": "Models",
            "text": "Models inherit from BaseModel and validate incoming fields.",
            "source_path": "docs/concepts/models.md",
            "commit_hash": "def",
            "short": False,
            "in_cluster": False,
        },
    ]
    path = tmp_path / "corpus.jsonl"
    path.write_text("\n".join(json.dumps(p) for p in passages) + "\n", encoding="utf-8")
    return path


def test_valid_single_multi_paraphrase_unanswerable(real_corpus_ids: set[str]) -> None:
    sample_ids = sorted(real_corpus_ids)[:3]
    records = [
        {
            "qid": "q0001",
            "question": "What class instantiates a FastAPI application?",
            "answerable": True,
            "gold_ids": [sample_ids[0]],
            "split": "dev",
            "qtype": "single",
        },
        {
            "qid": "q0002",
            "question": "How do validation and model config interact across two sections?",
            "answerable": True,
            "gold_ids": [sample_ids[0], sample_ids[1]],
            "split": "test",
            "qtype": "multi",
        },
        {
            "qid": "q0003",
            "question": "How can unexpected payload keys trigger rejection?",
            "answerable": True,
            "gold_ids": [sample_ids[2]],
            "split": "dev",
            "qtype": "paraphrase",
        },
        {
            "qid": "q0004",
            "question": "Does FastAPI support strict_responses=True on app init?",
            "answerable": False,
            "gold_ids": [],
            "split": "test",
            "qtype": "unanswerable",
        },
    ]
    assert validate_questions_dataset(records, valid_passage_ids=real_corpus_ids) == []


def test_schema_missing_fields_and_split_validation_modes() -> None:
    errs = validate_question({"qid": "q0001", "question": "Incomplete"})
    assert any("Missing required fields" in e for e in errs)

    bad_split = {
        "qid": "q0001",
        "question": "Valid question?",
        "answerable": False,
        "gold_ids": [],
        "split": "train",
        "qtype": "unanswerable",
    }
    errs = validate_question(bad_split, require_final_split=True)
    assert any("split must be one of" in e for e in errs)

    unassigned_rec = {
        "qid": "q0002",
        "question": "How do models reject extra fields?",
        "answerable": True,
        "gold_ids": ["pydantic/concepts/config::4"],
        "split": "unassigned",
        "qtype": "paraphrase",
        "origin": "llm_curated",
    }
    valid_ids = {"pydantic/concepts/config::4"}
    assert validate_annotation_questions([unassigned_rec], valid_passage_ids=valid_ids) == []
    eval_errs = validate_eval_questions([unassigned_rec], valid_passage_ids=valid_ids)
    assert any("split must be one of" in e for e in eval_errs)


def test_valid_passage_ids_and_duplicates() -> None:
    valid_ids = {"fastapi/a::0", "pydantic/b::1"}
    bad_id_rec = {
        "qid": "q0001",
        "question": "Valid question?",
        "answerable": True,
        "gold_ids": ["nonexistent/page::99"],
        "split": "dev",
        "qtype": "single",
    }
    errs = validate_question(bad_id_rec, valid_passage_ids=valid_ids)
    assert any("unknown passage IDs" in e for e in errs)

    dup_gold_rec = {
        "qid": "q0002",
        "question": "Valid question?",
        "answerable": True,
        "gold_ids": ["fastapi/a::0", "fastapi/a::0"],
        "split": "dev",
        "qtype": "multi",
    }
    errs = validate_question(dup_gold_rec, valid_passage_ids=valid_ids)
    assert any("duplicates" in e for e in errs)


def test_qtype_and_answerable_consistency() -> None:
    valid_ids = {"fastapi/a::0", "pydantic/b::1"}

    # Unanswerable with non-empty gold_ids
    r1 = {
        "qid": "q0001",
        "question": "Q?",
        "answerable": False,
        "gold_ids": ["fastapi/a::0"],
        "split": "dev",
        "qtype": "unanswerable",
    }
    assert any("empty gold_ids" in e for e in validate_question(r1, valid_ids))

    # Answerable=false with qtype='single'
    r2 = {
        "qid": "q0002",
        "question": "Q?",
        "answerable": False,
        "gold_ids": [],
        "split": "dev",
        "qtype": "single",
    }
    assert any("qtype='unanswerable'" in e for e in validate_question(r2, valid_ids))

    # Answerable=true with qtype='unanswerable'
    r3 = {
        "qid": "q0003",
        "question": "Q?",
        "answerable": True,
        "gold_ids": ["fastapi/a::0"],
        "split": "dev",
        "qtype": "unanswerable",
    }
    assert any("cannot have qtype='unanswerable'" in e for e in validate_question(r3, valid_ids))

    # Multi with only 1 gold_id
    r4 = {
        "qid": "q0004",
        "question": "Q?",
        "answerable": True,
        "gold_ids": ["fastapi/a::0"],
        "split": "dev",
        "qtype": "multi",
    }
    assert any("at least 2 gold_ids" in e for e in validate_question(r4, valid_ids))

    # Single with 0 gold_ids fails; 1 or >=2 (alternative) gold_ids passes
    r_single_zero = {
        "qid": "q0005",
        "question": "Q?",
        "answerable": True,
        "gold_ids": [],
        "split": "dev",
        "qtype": "single",
    }
    assert any("at least one gold_id" in e for e in validate_question(r_single_zero, valid_ids))

    r_single_two = {
        "qid": "q0006",
        "question": "Q?",
        "answerable": True,
        "gold_ids": ["fastapi/a::0", "pydantic/b::1"],
        "split": "dev",
        "qtype": "single",
    }
    assert validate_question(r_single_two, valid_ids) == []

    r_single_ok = {
        "qid": "q0007",
        "question": "Q?",
        "answerable": True,
        "gold_ids": ["fastapi/a::0"],
        "split": "dev",
        "qtype": "single",
    }
    assert validate_question(r_single_ok, valid_ids) == []

    # Paraphrase allows 1 or >=2 gold_ids; 0 fails
    r_para_multi = {
        "qid": "q0008",
        "question": "Paraphrased multi-passage question?",
        "answerable": True,
        "gold_ids": ["fastapi/a::0", "pydantic/b::1"],
        "split": "dev",
        "qtype": "paraphrase",
    }
    assert validate_question(r_para_multi, valid_ids) == []

    r_para_zero = {
        "qid": "q0009",
        "question": "Paraphrased question?",
        "answerable": True,
        "gold_ids": [],
        "split": "dev",
        "qtype": "paraphrase",
    }
    assert any("at least one gold_id" in e for e in validate_question(r_para_zero, valid_ids))

    # Invalid qtype
    r5 = {
        "qid": "q0010",
        "question": "Q?",
        "answerable": True,
        "gold_ids": ["fastapi/a::0"],
        "split": "dev",
        "qtype": "boolean",
    }
    assert any("qtype must be one of" in e for e in validate_question(r5, valid_ids))


def test_duplicate_qids_rejected() -> None:
    valid_ids = {"fastapi/a::0"}
    rec = {
        "qid": "q0001",
        "question": "Q?",
        "answerable": True,
        "gold_ids": ["fastapi/a::0"],
        "split": "dev",
        "qtype": "single",
    }
    errs = validate_questions_dataset([rec, dict(rec)], valid_passage_ids=valid_ids)
    assert any("Duplicate qid" in e for e in errs)


def test_cli_question_first_multi_gold_resume_and_flags(tmp_path: Path) -> None:
    corpus_path = _sample_corpus_file(tmp_path)
    questions_path = tmp_path / "questions.jsonl"
    drafts_path = tmp_path / "question_drafts.jsonl"

    # Seed one existing record to test resume + append
    existing_rec = {
        "qid": "q0001",
        "question": "Initial existing question?",
        "answerable": True,
        "gold_ids": ["fastapi/tutorial/first-steps::0"],
        "split": "unassigned",
        "qtype": "single",
    }
    append_question(questions_path, existing_rec)
    assert next_qid(load_questions(questions_path)) == "q0002"

    inputs = iter(
        [
            "How do models reject extra keys?",  # Step 1: question entered BEFORE passages
            "2",  # Step 2: multi
            "search ConfigDict",  # Step 3: search corpus
            "add 1",  # add first gold passage
            "src:pydantic BaseModel",  # search second passage
            "add 1",  # add second gold passage
            "done",
            "y",  # Step 4: answerable
            "n",  # stop session after saving q0002
        ]
    )
    outputs: list[str] = []

    saved = label_cli.run_labeling_session(
        corpus_path=corpus_path,
        questions_path=questions_path,
        drafts_path=drafts_path,
        input_fn=lambda prompt: (outputs.append(prompt), next(inputs))[1],
        output_fn=outputs.append,
    )
    assert saved == 1

    all_qs = load_questions(questions_path)
    assert [q["qid"] for q in all_qs] == ["q0001", "q0002"]
    q2 = all_qs[1]
    assert q2["qtype"] == "multi"
    assert q2["answerable"] is True
    assert q2["gold_ids"] == ["pydantic/concepts/config::4", "pydantic/concepts/models::1"]
    assert q2["split"] == "unassigned"
    assert q2["origin"] == "human"

    joined = "\n".join(outputs)
    # Draft saved before any corpus search/display
    draft_idx = joined.index("Saved draft question q0002")
    step3_idx = joined.index("Step 3: Inspect Corpus")
    assert draft_idx < step3_idx
    # Flags shown in candidate output
    assert "source=pydantic | short=True | in_cluster=True" in joined


def test_cli_resumes_unfinished_draft_and_requires_candidate_verification(tmp_path: Path) -> None:
    corpus_path = _sample_corpus_file(tmp_path)
    questions_path = tmp_path / "questions.jsonl"
    drafts_path = tmp_path / "question_drafts.jsonl"
    candidates_path = tmp_path / "candidates.jsonl"

    candidates_path.write_text(
        json.dumps({"question": "Suggested question needing review?"}) + "\n",
        encoding="utf-8",
    )

    # First session: accept candidate -> saves draft, then quit before finishing Step 2
    inputs_1 = iter(["a", "q"])
    out_1: list[str] = []
    saved_1 = label_cli.run_labeling_session(
        corpus_path=corpus_path,
        questions_path=questions_path,
        drafts_path=drafts_path,
        candidates_path=candidates_path,
        input_fn=lambda _p: next(inputs_1),
        output_fn=out_1.append,
    )
    assert saved_1 == 0
    assert load_questions(questions_path) == []

    # Second session: resume unfinished draft, mark unanswerable with no gold_ids
    inputs_2 = iter(["y", "4", "done", "n", "n"])
    out_2: list[str] = []
    saved_2 = label_cli.run_labeling_session(
        corpus_path=corpus_path,
        questions_path=questions_path,
        drafts_path=drafts_path,
        candidates_path=candidates_path,
        input_fn=lambda _p: next(inputs_2),
        output_fn=out_2.append,
    )
    assert saved_2 == 1
    qs = load_questions(questions_path)
    assert len(qs) == 1
    assert qs[0]["qid"] == "q0001"
    assert qs[0]["question"] == "Suggested question needing review?"
    assert qs[0]["answerable"] is False
    assert qs[0]["qtype"] == "unanswerable"
    assert qs[0]["gold_ids"] == []
    assert qs[0]["origin"] == "llm_draft_human_verified"


def test_real_questions_file_if_present(real_corpus_ids: set[str]) -> None:
    if not QUESTIONS_PATH.is_file():
        return
    records = load_questions(QUESTIONS_PATH)
    if not records:
        return
    errors = validate_annotation_questions(
        records,
        valid_passage_ids=real_corpus_ids,
    )
    assert errors == [], f"data/questions.jsonl validation errors: {errors}"

    by_qid = {r["qid"]: r for r in records}
    if "q0001" in by_qid:
        assert by_qid["q0001"]["origin"] == "human"
    for idx in range(2, 46):
        qid = f"q{idx:04d}"
        if qid in by_qid:
            assert by_qid[qid]["origin"] == "llm_curated"
            assert "previous_origin" in by_qid[qid]


def test_valid_origins_includes_triage_values() -> None:
    from verirag.data.questions import VALID_ORIGINS

    for origin in ("human", "llm_curated", "llm_triaged", "llm_triaged_human_audited"):
        assert origin in VALID_ORIGINS
