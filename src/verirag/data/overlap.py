"""Shared lexical overlap and run-length helpers for VeriRAG."""

from __future__ import annotations

import re
from typing import Any

STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
        "for", "from", "how", "if", "in", "into", "is", "it", "its", "of", "on",
        "or", "that", "the", "this", "to", "use", "using", "what", "when", "where",
        "which", "why", "with", "you", "your",
    }
)


def tokenize_words(text: str) -> list[str]:
    """Tokenize text into lowercase alphanumeric/underscore words."""
    return re.findall(r"[a-z0-9_]+", text.lower())


def tokenize_keywords(text: str) -> list[str]:
    """Extract non-stopword content tokens of length > 1."""
    return [t for t in tokenize_words(text) if len(t) > 1 and t not in STOPWORDS]


def longest_shared_run(words_a: list[str], words_b: list[str]) -> int:
    """Return the length of the longest contiguous word run shared by two word lists."""
    if not words_a or not words_b:
        return 0
    prev = [0] * (len(words_b) + 1)
    best = 0
    for wa in words_a:
        curr = [0] * (len(words_b) + 1)
        for j, wb in enumerate(words_b, 1):
            if wa == wb:
                val = prev[j - 1] + 1
                curr[j] = val
                if val > best:
                    best = val
        prev = curr
    return best


def compute_overlap_metrics(question: str, passage_texts: list[str] | str) -> dict[str, Any]:
    """Compute overlap_content, longest_shared_run, and overlap_flag against passage(s)."""
    texts = [passage_texts] if isinstance(passage_texts, str) else list(passage_texts)
    q_words = tokenize_words(question)
    q_content = set(tokenize_keywords(question))

    p_content: set[str] = set()
    max_run = 0
    for text in texts:
        p_content.update(tokenize_keywords(text))
        run = longest_shared_run(q_words, tokenize_words(text))
        if run > max_run:
            max_run = run

    overlap_content = round(len(q_content & p_content) / len(q_content), 4) if q_content else 0.0
    overlap_flag = max_run >= 5 or overlap_content > 0.70
    return {
        "overlap_content": overlap_content,
        "longest_shared_run": max_run,
        "overlap_flag": overlap_flag,
    }
