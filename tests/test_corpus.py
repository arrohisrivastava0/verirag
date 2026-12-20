"""Tests for the prepared VeriRAG corpus (data/corpus.jsonl)."""

import hashlib
import json
import re
from pathlib import Path

import pytest
import yaml

CORPUS_PATH = Path("data/corpus.jsonl")
CONFIG_PATH = Path("configs/chunking.yaml")
CORPUS_DOC_PATH = Path("docs/corpus.md")


@pytest.fixture(scope="module")
def corpus_passages() -> list[dict]:
    if not CORPUS_PATH.is_file():
        pytest.skip("data/corpus.jsonl not present")
    passages = []
    with CORPUS_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                passages.append(json.loads(line))
    return passages


def test_corpus_not_empty(corpus_passages: list[dict]) -> None:
    assert len(corpus_passages) > 0


def test_ids_unique(corpus_passages: list[dict]) -> None:
    ids = [p["id"] for p in corpus_passages]
    assert len(ids) == len(set(ids))


def test_no_empty_text(corpus_passages: list[dict]) -> None:
    for p in corpus_passages:
        assert isinstance(p["text"], str)
        assert p["text"].strip() != ""


def test_chunk_word_limit(corpus_passages: list[dict]) -> None:
    for p in corpus_passages:
        word_count = len(p["text"].split())
        assert word_count <= 200, f"Passage {p['id']} exceeded 200 words: {word_count}"


def test_every_passage_has_commit_hash(corpus_passages: list[dict]) -> None:
    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    expected_hash = config["corpus"]["commit_hash"]
    for p in corpus_passages:
        assert p.get("commit_hash") == expected_hash


def test_corpus_sha256_matches_docs() -> None:
    if not CORPUS_PATH.is_file():
        return
    doc_text = CORPUS_DOC_PATH.read_text(encoding="utf-8")
    match = re.search(r"Corpus SHA-256 \(`data/corpus\.jsonl`\):\*\*\s*`([0-9a-f]{64})`", doc_text)
    assert match is not None, "Recorded SHA-256 not found in docs/corpus.md"
    recorded_sha256 = match.group(1)
    actual_sha256 = hashlib.sha256(CORPUS_PATH.read_bytes()).hexdigest()
    assert actual_sha256 == recorded_sha256, (
        f"data/corpus.jsonl SHA-256 mismatch: expected {recorded_sha256}, got {actual_sha256}"
    )
