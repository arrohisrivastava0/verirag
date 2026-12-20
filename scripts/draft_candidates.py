"""Generate LLM candidate questions for human review (writes data/candidates.jsonl only).

Never writes to data/questions.jsonl. Uses GROQ_API_KEY from .env (or env),
caches all LLM responses in SQLite, prints token usage, and asks confirmation
before executing more than 200 LLM calls.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import sqlite3
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import requests

from verirag.data.questions import load_corpus

GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_MODEL = "llama-3.1-8b-instant"
MAX_CALLS_WITHOUT_CONFIRM = 200
STYLES: tuple[str, ...] = ("how-to", "why", "what-happens-if", "which-option")
UNANSWERABLE_MODES: tuple[str, ...] = (
    "invented_parameter",
    "other_framework",
    "fastapi_pydantic_mixup",
)
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
    "for", "from", "how", "if", "in", "into", "is", "it", "its", "of", "on",
    "or", "that", "the", "this", "to", "use", "using", "what", "when", "where",
    "which", "why", "with", "you", "your",
}


def load_env_file(env_path: Path = Path(".env")) -> dict[str, str]:
    """Parse simple KEY=VALUE lines from .env without modifying environment."""
    values: dict[str, str] = {}
    if not env_path.is_file():
        return values
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key:
            values[key] = val
    return values


def get_groq_api_key(env_path: Path = Path(".env")) -> str:
    """Resolve GROQ_API_KEY from .env first, then process environment."""
    env_vars = load_env_file(env_path)
    key = env_vars.get("GROQ_API_KEY") or os.environ.get("GROQ_API_KEY", "")
    if not key or key == "your_key_here":
        raise RuntimeError(
            "GROQ_API_KEY is missing or unset. Add your real key to .env (never commit .env)."
        )
    return key


class SQLiteLLMCache:
    """SQLite cache for Groq chat-completion responses."""

    def __init__(self, db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(db_path))
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS llm_cache (
                cache_key TEXT PRIMARY KEY,
                model TEXT NOT NULL,
                system_prompt TEXT NOT NULL,
                user_prompt TEXT NOT NULL,
                response_text TEXT NOT NULL,
                prompt_tokens INTEGER NOT NULL,
                completion_tokens INTEGER NOT NULL,
                total_tokens INTEGER NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        self.conn.commit()

    @staticmethod
    def make_key(model: str, temperature: float, system_prompt: str, user_prompt: str) -> str:
        payload = json.dumps(
            {
                "model": model,
                "temperature": temperature,
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def get(self, cache_key: str) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT response_text, prompt_tokens, completion_tokens, total_tokens "
            "FROM llm_cache WHERE cache_key = ?",
            (cache_key,),
        ).fetchone()
        if row is None:
            return None
        return {
            "response_text": row[0],
            "prompt_tokens": int(row[1]),
            "completion_tokens": int(row[2]),
            "total_tokens": int(row[3]),
            "cached": True,
        }

    def put(
        self,
        cache_key: str,
        model: str,
        system_prompt: str,
        user_prompt: str,
        response_text: str,
        prompt_tokens: int,
        completion_tokens: int,
        total_tokens: int,
    ) -> None:
        self.conn.execute(
            """
            INSERT OR REPLACE INTO llm_cache (
                cache_key, model, system_prompt, user_prompt,
                response_text, prompt_tokens, completion_tokens, total_tokens, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                cache_key,
                model,
                system_prompt,
                user_prompt,
                response_text,
                prompt_tokens,
                completion_tokens,
                total_tokens,
                datetime.now(timezone.utc).isoformat(),
            ),
        )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()


def call_groq_chat(
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.7,
    timeout: int = 60,
) -> dict[str, Any]:
    """Call Groq OpenAI-compatible chat completions endpoint."""
    resp = requests.post(
        GROQ_API_URL,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json={
            "model": model,
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        },
        timeout=timeout,
    )
    resp.raise_for_status()
    data = resp.json()
    text = data["choices"][0]["message"]["content"].strip()
    usage = data.get("usage", {})
    return {
        "response_text": text,
        "prompt_tokens": int(usage.get("prompt_tokens", 0)),
        "completion_tokens": int(usage.get("completion_tokens", 0)),
        "total_tokens": int(usage.get("total_tokens", 0)),
    }


def _tokenize_keywords(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9_]+", text.lower())
    return [t for t in tokens if len(t) > 1 and t not in STOPWORDS]


def keyword_search_top_k(
    query: str,
    passages: list[dict[str, Any]],
    k: int = 3,
) -> list[dict[str, Any]]:
    """Lightweight IDF-weighted keyword search over corpus passages."""
    q_tokens = set(_tokenize_keywords(query))
    if not q_tokens:
        return []

    n_docs = len(passages)
    df: Counter[str] = Counter()
    doc_tokens_list: list[set[str]] = []
    title_tokens_list: list[set[str]] = []

    for p in passages:
        dt = set(_tokenize_keywords(p["text"]))
        tt = set(_tokenize_keywords(p["title"]))
        combined = dt | tt
        doc_tokens_list.append(combined)
        title_tokens_list.append(tt)
        for tok in q_tokens & combined:
            df[tok] += 1

    scored: list[tuple[float, int, dict[str, Any]]] = []
    for idx, p in enumerate(passages):
        overlap = q_tokens & doc_tokens_list[idx]
        if not overlap:
            continue
        score = 0.0
        for tok in overlap:
            idf = math.log((n_docs + 1) / (df[tok] + 1)) + 1.0
            boost = 1.5 if tok in title_tokens_list[idx] else 1.0
            score += idf * boost
        scored.append((-score, idx, p))

    scored.sort(key=lambda item: (item[0], item[1]))
    hits: list[dict[str, Any]] = []
    for neg_score, _, p in scored[:k]:
        hits.append(
            {
                "id": p["id"],
                "source": p["source"],
                "title": p["title"],
                "score": round(-neg_score, 4),
            }
        )
    return hits


def _clean_generated_question(raw: str) -> str:
    text = raw.strip().splitlines()[0].strip() if raw.strip() else ""
    text = re.sub(r"^\s*(?:[-*]|\d+[.)])\s+", "", text)
    if (text.startswith('"') and text.endswith('"')) or (text.startswith("'") and text.endswith("'")):
        text = text[1:-1].strip()
    return text


def sample_single_passages(
    passages: list[dict[str, Any]],
    count: int,
    fastapi_ratio: float = 0.65,
    paraphrase_ratio: float = 0.40,
    seed: int = 42,
) -> list[tuple[dict[str, Any], str]]:
    """Sample non-short, non-cluster passages (~65% fastapi, ~35% pydantic) with ~40% paraphrase."""
    if count <= 0:
        return []
    eligible = [p for p in passages if not p.get("short") and not p.get("in_cluster")]
    fa_pool = [p for p in eligible if p.get("source") == "fastapi"]
    py_pool = [p for p in eligible if p.get("source") == "pydantic"]

    rng = random.Random(seed)
    rng.shuffle(fa_pool)
    rng.shuffle(py_pool)

    n_fa = min(len(fa_pool), round(count * fastapi_ratio))
    n_py = min(len(py_pool), count - n_fa)
    # Top up from the other pool if one source had fewer passages than requested
    if n_fa + n_py < count:
        extra_fa = min(len(fa_pool) - n_fa, count - (n_fa + n_py))
        n_fa += extra_fa
    if n_fa + n_py < count:
        extra_py = min(len(py_pool) - n_py, count - (n_fa + n_py))
        n_py += extra_py

    selected = fa_pool[:n_fa] + py_pool[:n_py]
    rng.shuffle(selected)

    n_para = round(len(selected) * paraphrase_ratio)
    qtypes = ["paraphrase"] * n_para + ["single"] * (len(selected) - n_para)
    rng.shuffle(qtypes)
    return list(zip(selected, qtypes))


def sample_multi_pairs(
    passages: list[dict[str, Any]],
    count: int,
    seed: int = 42,
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Pair related non-short, non-cluster passages (same page or overlapping topic tokens)."""
    if count <= 0:
        return []
    eligible = [p for p in passages if not p.get("short") and not p.get("in_cluster")]
    rng = random.Random(seed + 1)

    by_page: dict[str, list[dict[str, Any]]] = {}
    for p in eligible:
        by_page.setdefault(p["source_path"], []).append(p)

    candidate_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    seen_pair_ids: set[tuple[str, str]] = set()

    # Same-page non-adjacent pairs first
    for page_passages in by_page.values():
        if len(page_passages) < 2:
            continue
        for i in range(len(page_passages)):
            for j in range(i + 2, len(page_passages)):
                p1, p2 = page_passages[i], page_passages[j]
                if p1["title"] == p2["title"]:
                    continue
                key = tuple(sorted((p1["id"], p2["id"])))
                if key not in seen_pair_ids:
                    seen_pair_ids.add(key)
                    candidate_pairs.append((p1, p2))

    # Cross-page related pairs sharing >=2 title/topic keywords
    title_kw = {p["id"]: set(_tokenize_keywords(p["title"])) for p in eligible}
    shuffled = list(eligible)
    rng.shuffle(shuffled)
    for i in range(min(len(shuffled), 150)):
        p1 = shuffled[i]
        kw1 = title_kw[p1["id"]]
        if not kw1:
            continue
        for j in range(i + 1, min(len(shuffled), i + 60)):
            p2 = shuffled[j]
            if p1["source_path"] == p2["source_path"]:
                continue
            if len(kw1 & title_kw[p2["id"]]) >= 2:
                key = tuple(sorted((p1["id"], p2["id"])))
                if key not in seen_pair_ids:
                    seen_pair_ids.add(key)
                    candidate_pairs.append((p1, p2))

    rng.shuffle(candidate_pairs)
    used_ids: set[str] = set()
    chosen: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for p1, p2 in candidate_pairs:
        if p1["id"] in used_ids or p2["id"] in used_ids:
            continue
        chosen.append((p1, p2))
        used_ids.add(p1["id"])
        used_ids.add(p2["id"])
        if len(chosen) >= count:
            break

    # Relax unique-passage constraint only if pool was tiny
    if len(chosen) < count:
        for p1, p2 in candidate_pairs:
            if (p1, p2) not in chosen:
                chosen.append((p1, p2))
                if len(chosen) >= count:
                    break
    return chosen


def build_single_prompt(passage: dict[str, Any], qtype: str, style: str) -> tuple[str, str]:
    system_prompt = (
        "You write realistic developer technical questions for a QA benchmark. "
        "Output ONLY the single question text with no preamble, quotes, or numbering."
    )
    extra = (
        "Write a PARAPHRASED question that shares as few content words as possible with the passage, "
        "describing the concept or goal in different words. "
        if qtype == "paraphrase"
        else ""
    )
    user_prompt = (
        f"Ask ONE question a developer might ask whose answer is in the passage below.\n"
        f"Style: {style}.\n"
        f"Rules:\n"
        f"- Do NOT reuse more than 3 consecutive words from the passage.\n"
        f"- Do NOT mention 'the passage', 'the documentation', or page titles.\n"
        f"- {extra}"
        f"Passage:\n{passage['text']}"
    )
    return system_prompt, user_prompt


def build_multi_prompt(p1: dict[str, Any], p2: dict[str, Any], style: str) -> tuple[str, str]:
    system_prompt = (
        "You write multi-passage developer questions for a QA benchmark. "
        "Output ONLY the single question text with no preamble, quotes, or numbering."
    )
    user_prompt = (
        f"Ask ONE question a developer might ask that requires combining facts from BOTH passages below "
        f"(neither passage alone is enough).\n"
        f"Style: {style}.\n"
        f"Rules:\n"
        f"- Do NOT reuse more than 3 consecutive words from either passage.\n"
        f"- Do NOT mention 'the passage', 'the documentation', or page titles.\n"
        f"Passage 1:\n{p1['text']}\n\n"
        f"Passage 2:\n{p2['text']}"
    )
    return system_prompt, user_prompt


def build_unanswerable_prompt(topic_hint: str, mode: str, style: str) -> tuple[str, str]:
    system_prompt = (
        "You write plausible but unanswerable technical questions about FastAPI or Pydantic. "
        "Output ONLY the single question text with no preamble, quotes, or numbering."
    )
    mode_desc = {
        "invented_parameter": "asks about a plausible-sounding invented parameter, decorator flag, or ConfigDict option that does not exist",
        "other_framework": "asks about a feature from another framework (such as Django, Flask, Marshmallow, or SQLAlchemy) mistakenly attributed to FastAPI or Pydantic",
        "fastapi_pydantic_mixup": "mixes up FastAPI and Pydantic behavior or asks about an undocumented internal/future feature not in the corpus",
    }[mode]
    user_prompt = (
        f"Write ONE realistic developer question about FastAPI or Pydantic that is NOT answerable from standard documentation.\n"
        f"Failure mode: {mode_desc}.\n"
        f"Topic area hint: {topic_hint}.\n"
        f"Style: {style}.\n"
        f"Do NOT mention 'the passage', 'the documentation', or page titles, and do NOT say 'invented' or 'unanswerable'."
    )
    return system_prompt, user_prompt


def generate_candidates(
    corpus_path: Path,
    output_path: Path,
    cache_db_path: Path,
    env_path: Path = Path(".env"),
    single_count: int = 100,
    multi_count: int = 20,
    unanswerable_count: int = 50,
    fastapi_ratio: float = 0.65,
    paraphrase_ratio: float = 0.40,
    seed: int = 42,
    model: str = DEFAULT_MODEL,
    max_calls: int = MAX_CALLS_WITHOUT_CONFIRM,
    llm_fn: Callable[..., dict[str, Any]] | None = None,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Sample tasks, query LLM (with SQLite cache), and write data/candidates.jsonl."""
    passages, _ = load_corpus(corpus_path)
    rng = random.Random(seed)

    single_tasks = sample_single_passages(
        passages,
        count=single_count,
        fastapi_ratio=fastapi_ratio,
        paraphrase_ratio=paraphrase_ratio,
        seed=seed,
    )
    multi_pairs = sample_multi_pairs(passages, count=multi_count, seed=seed)

    # Topic hints for unanswerable tasks
    eligible_topics = [p["title"] for p in passages if not p.get("short") and not p.get("in_cluster")]
    rng.shuffle(eligible_topics)

    planned_jobs: list[dict[str, Any]] = []
    for idx, (p, qt) in enumerate(single_tasks):
        style = STYLES[idx % len(STYLES)]
        sys_p, usr_p = build_single_prompt(p, qt, style)
        planned_jobs.append(
            {
                "qtype": qt,
                "gold_ids": [p["id"]],
                "source_passage_text": p["text"],
                "system_prompt": sys_p,
                "user_prompt": usr_p,
            }
        )

    for idx, (p1, p2) in enumerate(multi_pairs):
        style = STYLES[idx % len(STYLES)]
        sys_p, usr_p = build_multi_prompt(p1, p2, style)
        planned_jobs.append(
            {
                "qtype": "multi",
                "gold_ids": [p1["id"], p2["id"]],
                "source_passage_text": f"[{p1['id']}]\n{p1['text']}\n\n---\n\n[{p2['id']}]\n{p2['text']}",
                "system_prompt": sys_p,
                "user_prompt": usr_p,
            }
        )

    for idx in range(unanswerable_count):
        mode = UNANSWERABLE_MODES[idx % len(UNANSWERABLE_MODES)]
        style = STYLES[idx % len(STYLES)]
        topic = eligible_topics[idx % len(eligible_topics)] if eligible_topics else "FastAPI and Pydantic"
        sys_p, usr_p = build_unanswerable_prompt(topic, mode, style)
        planned_jobs.append(
            {
                "qtype": "unanswerable",
                "gold_ids": [],
                "source_passage_text": None,
                "system_prompt": sys_p,
                "user_prompt": usr_p,
            }
        )

    cache = SQLiteLLMCache(cache_db_path)
    try:
        uncached_count = 0
        for job in planned_jobs:
            ckey = cache.make_key(model, 0.7, job["system_prompt"], job["user_prompt"])
            job["cache_key"] = ckey
            if cache.get(ckey) is None:
                uncached_count += 1

        if len(planned_jobs) > max_calls and uncached_count > max_calls:
            ans = input_fn(
                f"Planned {len(planned_jobs)} LLM calls ({uncached_count} uncached, > {max_calls}). "
                "Proceed? [y/N]: "
            ).strip().lower()
            if ans not in ("y", "yes"):
                raise RuntimeError(f"Aborted: {uncached_count} uncached LLM calls exceeds {max_calls}.")
        elif len(planned_jobs) > max_calls:
            ans = input_fn(
                f"Planned {len(planned_jobs)} total LLM tasks (> {max_calls}; {uncached_count} uncached). "
                "Proceed? [y/N]: "
            ).strip().lower()
            if ans not in ("y", "yes"):
                raise RuntimeError(f"Aborted: {len(planned_jobs)} planned LLM calls exceeds {max_calls}.")

        api_key = ""
        if uncached_count > 0 and llm_fn is None:
            api_key = get_groq_api_key(env_path)

        caller = llm_fn or call_groq_chat
        usage_stats = {
            "planned_calls": len(planned_jobs),
            "live_calls": 0,
            "cache_hits": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }

        candidates: list[dict[str, Any]] = []
        for idx, job in enumerate(planned_jobs, 1):
            cached = cache.get(job["cache_key"])
            if cached is not None:
                res = cached
                usage_stats["cache_hits"] += 1
            else:
                res = caller(
                    api_key=api_key,
                    model=model,
                    system_prompt=job["system_prompt"],
                    user_prompt=job["user_prompt"],
                    temperature=0.7,
                )
                cache.put(
                    cache_key=job["cache_key"],
                    model=model,
                    system_prompt=job["system_prompt"],
                    user_prompt=job["user_prompt"],
                    response_text=res["response_text"],
                    prompt_tokens=int(res.get("prompt_tokens", 0)),
                    completion_tokens=int(res.get("completion_tokens", 0)),
                    total_tokens=int(res.get("total_tokens", 0)),
                )
                usage_stats["live_calls"] += 1

            usage_stats["prompt_tokens"] += int(res.get("prompt_tokens", 0))
            usage_stats["completion_tokens"] += int(res.get("completion_tokens", 0))
            usage_stats["total_tokens"] += int(res.get("total_tokens", 0))

            question = _clean_generated_question(res["response_text"])
            record: dict[str, Any] = {
                "candidate_id": f"cand_{idx:04d}",
                "question": question,
                "suggested_qtype": job["qtype"],
                "suggested_gold_ids": job["gold_ids"],
                "status": "pending",
            }
            if job["qtype"] == "unanswerable":
                record["keyword_hits"] = keyword_search_top_k(question, passages, k=3)
            else:
                record["source_passage_text"] = job["source_passage_text"]

            candidates.append(record)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as f:
            for rec in candidates:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        output_fn(
            f"Wrote {len(candidates)} candidates to {output_path} | "
            f"live_calls={usage_stats['live_calls']}, cache_hits={usage_stats['cache_hits']}, "
            f"prompt_tokens={usage_stats['prompt_tokens']}, "
            f"completion_tokens={usage_stats['completion_tokens']}, "
            f"total_tokens={usage_stats['total_tokens']}"
        )
        return candidates, usage_stats
    finally:
        cache.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Draft LLM candidate questions for human review.")
    parser.add_argument("--corpus", default="data/corpus.jsonl", help="Path to corpus.jsonl.")
    parser.add_argument("--output", default="data/candidates.jsonl", help="Output candidates JSONL path.")
    parser.add_argument("--cache-db", default="data/llm_cache.sqlite", help="SQLite cache path.")
    parser.add_argument("--env", default=".env", help="Path to .env file containing GROQ_API_KEY.")
    parser.add_argument("--single-count", type=int, default=100, help="Single/paraphrase candidate count.")
    parser.add_argument("--multi-count", type=int, default=20, help="Multi-passage candidate count.")
    parser.add_argument("--unanswerable-count", type=int, default=50, help="Unanswerable candidate count.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Groq model name.")
    parser.add_argument("--max-calls", type=int, default=MAX_CALLS_WITHOUT_CONFIRM, help="Prompt above N calls.")
    args = parser.parse_args()

    generate_candidates(
        corpus_path=Path(args.corpus),
        output_path=Path(args.output),
        cache_db_path=Path(args.cache_db),
        env_path=Path(args.env),
        single_count=args.single_count,
        multi_count=args.multi_count,
        unanswerable_count=args.unanswerable_count,
        seed=args.seed,
        model=args.model,
        max_calls=args.max_calls,
    )


if __name__ == "__main__":
    main()
