"""Question schema validation and JSONL I/O utilities for VeriRAG."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

VALID_QTYPES: tuple[str, ...] = ("single", "multi", "paraphrase", "unanswerable")
VALID_SPLITS: tuple[str, ...] = ("dev", "test")
VALID_ORIGINS: tuple[str, ...] = (
    "human",
    "llm_draft_human_verified",
    "llm_curated",
    "llm_triaged",
    "llm_triaged_human_audited",
)
PRE_SPLIT_VALUE = "unassigned"
REQUIRED_FIELDS: tuple[str, ...] = (
    "qid",
    "question",
    "answerable",
    "gold_ids",
    "split",
    "qtype",
)


def load_corpus(corpus_path: str | Path) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Load passages from corpus.jsonl and return (list, id->passage dict)."""
    passages: list[dict[str, Any]] = []
    by_id: dict[str, dict[str, Any]] = {}
    with Path(corpus_path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            p = json.loads(line)
            passages.append(p)
            by_id[p["id"]] = p
    return passages, by_id


def load_questions(questions_path: str | Path) -> list[dict[str, Any]]:
    """Load question annotations from JSONL if the file exists."""
    path = Path(questions_path)
    if not path.is_file():
        return []
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def append_question(questions_path: str | Path, record: dict[str, Any]) -> None:
    """Append a single question JSONL record, creating parent directories if needed."""
    path = Path(questions_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def next_qid(existing: list[dict[str, Any]], prefix: str = "q") -> str:
    """Generate the next unused sequential qid such as q0001."""
    used = {str(item.get("qid", "")) for item in existing}
    idx = len(existing) + 1
    while f"{prefix}{idx:04d}" in used:
        idx += 1
    return f"{prefix}{idx:04d}"


def validate_question(
    record: dict[str, Any],
    valid_passage_ids: set[str] | None = None,
    require_final_split: bool = True,
) -> list[str]:
    """Validate a single question annotation and return a list of error messages."""
    errors: list[str] = []

    if not isinstance(record, dict):
        return ["Record must be a JSON object"]

    missing = [k for k in REQUIRED_FIELDS if k not in record]
    if missing:
        errors.append(f"Missing required fields: {missing}")
        return errors

    qid = record["qid"]
    if not isinstance(qid, str) or not qid.strip():
        errors.append("qid must be a non-empty string")

    question = record["question"]
    if not isinstance(question, str) or not question.strip():
        errors.append("question must be a non-empty string")

    answerable = record["answerable"]
    if not isinstance(answerable, bool):
        errors.append("answerable must be a boolean")

    qtype = record["qtype"]
    if qtype not in VALID_QTYPES:
        errors.append(f"qtype must be one of {VALID_QTYPES}, got {qtype!r}")

    split = record["split"]
    allowed_splits = VALID_SPLITS if require_final_split else (*VALID_SPLITS, PRE_SPLIT_VALUE)
    if split not in allowed_splits:
        errors.append(f"split must be one of {allowed_splits}, got {split!r}")

    if "origin" in record and record["origin"] not in VALID_ORIGINS:
        errors.append(f"origin must be one of {VALID_ORIGINS}, got {record['origin']!r}")

    gold_ids = record["gold_ids"]
    if not isinstance(gold_ids, list) or not all(isinstance(g, str) and g.strip() for g in gold_ids):
        errors.append("gold_ids must be a list of non-empty strings")
    else:
        if len(gold_ids) != len(set(gold_ids)):
            errors.append("gold_ids must not contain duplicates")
        if valid_passage_ids is not None:
            unknown = [g for g in gold_ids if g not in valid_passage_ids]
            if unknown:
                errors.append(f"gold_ids contain unknown passage IDs: {unknown}")

    if isinstance(answerable, bool) and qtype in VALID_QTYPES and isinstance(gold_ids, list):
        if answerable is False:
            if qtype != "unanswerable":
                errors.append("unanswerable question (answerable=false) must have qtype='unanswerable'")
            if len(gold_ids) != 0:
                errors.append("unanswerable question (answerable=false) must have empty gold_ids")
        else:
            if qtype == "unanswerable":
                errors.append("answerable question (answerable=true) cannot have qtype='unanswerable'")
            if len(gold_ids) == 0:
                errors.append("answerable question (answerable=true) must have at least one gold_id")
            if qtype == "multi" and len(gold_ids) < 2:
                errors.append("multi-passage question (qtype='multi') must have at least 2 gold_ids")

    return errors


def validate_questions_dataset(
    records: list[dict[str, Any]],
    valid_passage_ids: set[str] | None = None,
    require_final_split: bool = True,
) -> list[str]:
    """Validate an entire list of question records including unique qids."""
    errors: list[str] = []
    seen_qids: set[str] = set()
    for idx, rec in enumerate(records):
        rec_errors = validate_question(
            rec,
            valid_passage_ids=valid_passage_ids,
            require_final_split=require_final_split,
        )
        for err in rec_errors:
            errors.append(f"Record {idx} (qid={rec.get('qid')!r}): {err}")
        qid = rec.get("qid")
        if isinstance(qid, str):
            if qid in seen_qids:
                errors.append(f"Duplicate qid: {qid!r}")
            seen_qids.add(qid)
    return errors


def validate_annotation_questions(
    records: list[dict[str, Any]],
    valid_passage_ids: set[str] | None = None,
) -> list[str]:
    """Validate records during annotation stage (allows split='unassigned')."""
    return validate_questions_dataset(
        records,
        valid_passage_ids=valid_passage_ids,
        require_final_split=False,
    )


def validate_eval_questions(
    records: list[dict[str, Any]],
    valid_passage_ids: set[str] | None = None,
) -> list[str]:
    """Validate records for final retrieval/eval stage (rejects split='unassigned')."""
    return validate_questions_dataset(
        records,
        valid_passage_ids=valid_passage_ids,
        require_final_split=True,
    )
