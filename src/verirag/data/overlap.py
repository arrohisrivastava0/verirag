"""Shared lexical overlap, run-length, and BM25 search helpers for VeriRAG."""

from __future__ import annotations

import math
import re
from collections import Counter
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
    """Compute overlap_content, longest_shared_run, and overlap_flag (run >= 5)."""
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
    overlap_flag = max_run >= 5
    return {
        "overlap_content": overlap_content,
        "longest_shared_run": max_run,
        "overlap_flag": overlap_flag,
    }


def bm25_search_top_k(
    query: str,
    passages: list[dict[str, Any]],
    k: int = 5,
    k1: float = 1.5,
    b: float = 0.75,
    include_text_top_n: int = 0,
) -> list[dict[str, Any]]:
    """Okapi BM25 search over corpus passages (title + text)."""
    q_tokens = tokenize_keywords(query)
    if not q_tokens or not passages:
        return []
    q_unique = set(q_tokens)

    n_docs = len(passages)
    doc_tfs: list[Counter[str]] = []
    doc_lens: list[int] = []
    df: Counter[str] = Counter()

    for p in passages:
        tokens = tokenize_keywords(f"{p.get('title', '')} {p.get('text', '')}")
        tf = Counter(tokens)
        doc_tfs.append(tf)
        doc_lens.append(len(tokens))
        for tok in q_unique & tf.keys():
            df[tok] += 1

    avgdl = (sum(doc_lens) / n_docs) if n_docs else 1.0
    if avgdl <= 0:
        avgdl = 1.0

    scored: list[tuple[float, int, dict[str, Any]]] = []
    for idx, p in enumerate(passages):
        tf = doc_tfs[idx]
        dl = doc_lens[idx]
        score = 0.0
        for tok in q_tokens:
            f = tf.get(tok, 0)
            if f == 0:
                continue
            idf = math.log((n_docs - df[tok] + 0.5) / (df[tok] + 0.5) + 1.0)
            denom = f + k1 * (1.0 - b + b * (dl / avgdl))
            score += idf * (f * (k1 + 1.0)) / denom
        if score > 0.0:
            scored.append((-score, idx, p))

    scored.sort(key=lambda item: (item[0], item[1]))
    hits: list[dict[str, Any]] = []
    for rank, (neg_score, _, p) in enumerate(scored[:k]):
        p_content = set(tokenize_keywords(str(p.get("text", ""))))
        content_overlap = (
            round(len(q_unique & p_content) / len(q_unique), 4) if q_unique else 0.0
        )
        hit: dict[str, Any] = {
            "id": p["id"],
            "source": p["source"],
            "title": p["title"],
            "score": round(-neg_score, 4),
            "content_overlap": content_overlap,
        }
        if rank < include_text_top_n:
            hit["text"] = p["text"]
        hits.append(hit)
    return hits
