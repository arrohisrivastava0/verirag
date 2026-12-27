"""Tests for scripts/overlap_report.py."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import overlap_report


def test_overlap_report_computes_per_question_csv_and_distribution(tmp_path: Path) -> None:
    corpus_path = tmp_path / "corpus.jsonl"
    questions_path = tmp_path / "questions.jsonl"
    output_path = tmp_path / "overlap_report.csv"

    corpus_rows = [
        {
            "id": "fastapi/a::0",
            "source": "fastapi",
            "title": "A",
            "text": "FastAPI validates incoming request body payloads with Pydantic models automatically.",
        },
        {
            "id": "pydantic/b::0",
            "source": "pydantic",
            "title": "B",
            "text": "ConfigDict strict mode disables type coercion on model fields.",
        },
    ]
    corpus_path.write_text("\n".join(json.dumps(r) for r in corpus_rows) + "\n", encoding="utf-8")

    question_rows = [
        {
            "qid": "q0001",
            "question": "How does FastAPI validate incoming request body payloads?",
            "answerable": True,
            "gold_ids": ["fastapi/a::0"],
            "split": "dev",
            "qtype": "single",
            "origin": "human",
        },
        {
            "qid": "q0002",
            "question": "When are payloads checked without automatic casting?",
            "answerable": True,
            "gold_ids": ["fastapi/a::0", "pydantic/b::0"],
            "split": "test",
            "qtype": "multi",
            "origin": "human",
        },
        {
            "qid": "q0003",
            "question": "Does FastAPI include a built-in SQL ORM?",
            "answerable": False,
            "gold_ids": [],
            "split": "dev",
            "qtype": "unanswerable",
            "origin": "human",
        },
    ]
    questions_path.write_text("\n".join(json.dumps(r) for r in question_rows) + "\n", encoding="utf-8")

    rows, summary = overlap_report.build_overlap_report(
        questions_path=questions_path,
        corpus_path=corpus_path,
        output_path=output_path,
    )

    assert len(rows) == 2
    assert [r["qid"] for r in rows] == ["q0001", "q0002"]
    assert rows[0]["longest_shared_run"] == 4  # incoming request body payloads
    assert summary["total_with_gold"] == 2
    assert "mean" in summary["overlap_content"]
    assert "median" in summary["overlap_content"]
    assert "p90" in summary["overlap_content"]

    assert output_path.is_file()
    with output_path.open("r", encoding="utf-8", newline="") as f:
        csv_rows = list(csv.DictReader(f))
    assert len(csv_rows) == 2
    assert csv_rows[0]["qid"] == "q0001"
    assert float(csv_rows[0]["overlap_content"]) == rows[0]["overlap_content"]
    assert int(csv_rows[0]["longest_shared_run"]) == rows[0]["longest_shared_run"]
