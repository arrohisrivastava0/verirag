"""Generate LLM candidate questions for human review (writes data/candidates.jsonl only).

Never writes to data/questions.jsonl. Uses GROQ_API_KEY from .env (or env),
caches all LLM responses in SQLite, prints token usage and filter rejection stats,
and asks confirmation before executing more than 200 LLM calls.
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
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import requests

from verirag.data.questions import load_corpus

GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_MODEL = "openai/gpt-oss-20b"
DEFAULT_REASONING_EFFORT = "low"
DEFAULT_MAX_TOKENS = 1024
MAX_CALLS_WITHOUT_CONFIRM = 200
SINGLE_MAX_OVERLAP_RATIO = 0.50
PARAPHRASE_MAX_OVERLAP_RATIO = 0.35
FENCED_CODE_RE = re.compile(r"```.*?```", re.DOTALL)

STYLES: tuple[str, ...] = (
    "how-to",
    "what-happens-if",
    "when-does",
    "what-is-used-for",
)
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
                reasoning_tokens INTEGER NOT NULL DEFAULT 0,
                total_tokens INTEGER NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        cols = {
            row[1]
            for row in self.conn.execute("PRAGMA table_info(llm_cache)").fetchall()
        }
        if "reasoning_tokens" not in cols:
            self.conn.execute(
                "ALTER TABLE llm_cache ADD COLUMN reasoning_tokens INTEGER NOT NULL DEFAULT 0"
            )
        self.conn.commit()

    @staticmethod
    def make_key(
        model: str,
        temperature: float,
        system_prompt: str,
        user_prompt: str,
        reasoning_effort: str | None = None,
        max_tokens: int | None = None,
    ) -> str:
        payload: dict[str, Any] = {
            "model": model,
            "temperature": temperature,
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
        }
        if reasoning_effort is not None:
            payload["reasoning_effort"] = reasoning_effort
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()

    def get(self, cache_key: str) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT response_text, prompt_tokens, completion_tokens, reasoning_tokens, total_tokens "
            "FROM llm_cache WHERE cache_key = ?",
            (cache_key,),
        ).fetchone()
        if row is None:
            return None
        return {
            "response_text": row[0],
            "prompt_tokens": int(row[1]),
            "completion_tokens": int(row[2]),
            "reasoning_tokens": int(row[3]),
            "total_tokens": int(row[4]),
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
        reasoning_tokens: int = 0,
    ) -> None:
        self.conn.execute(
            """
            INSERT OR REPLACE INTO llm_cache (
                cache_key, model, system_prompt, user_prompt,
                response_text, prompt_tokens, completion_tokens, reasoning_tokens,
                total_tokens, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                cache_key,
                model,
                system_prompt,
                user_prompt,
                response_text,
                prompt_tokens,
                completion_tokens,
                reasoning_tokens,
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
    reasoning_effort: str | None = DEFAULT_REASONING_EFFORT,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    timeout: int = 60,
    max_rate_limit_retries: int = 4,
) -> dict[str, Any]:
    """Call Groq OpenAI-compatible chat completions endpoint with short 429 backoff."""
    payload: dict[str, Any] = {
        "model": model,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    if reasoning_effort is not None:
        payload["reasoning_effort"] = reasoning_effort

    for attempt in range(max_rate_limit_retries + 1):
        resp = requests.post(
            GROQ_API_URL,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=timeout,
        )
        if resp.status_code == 429 and attempt < max_rate_limit_retries:
            body_lower = resp.text.lower()
            if "tokens per day" in body_lower or "requests per day" in body_lower:
                resp.raise_for_status()
            raw_ra = resp.headers.get("Retry-After")
            try:
                wait_s = float(raw_ra) if raw_ra is not None else min(60.0, 5.0 * (2 ** attempt))
            except ValueError:
                wait_s = min(60.0, 5.0 * (2 ** attempt))
            if wait_s > 120.0:
                resp.raise_for_status()
            time.sleep(max(1.0, wait_s + 0.5))
            continue
        resp.raise_for_status()
        break

    data = resp.json()
    choice = data["choices"][0]
    text = (choice["message"].get("content") or "").strip()
    usage = data.get("usage", {})
    details = usage.get("completion_tokens_details") or {}
    return {
        "response_text": text,
        "prompt_tokens": int(usage.get("prompt_tokens", 0)),
        "completion_tokens": int(usage.get("completion_tokens", 0)),
        "reasoning_tokens": int(details.get("reasoning_tokens", 0)),
        "total_tokens": int(usage.get("total_tokens", 0)),
        "finish_reason": choice.get("finish_reason", ""),
    }


def _tokenize_words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


def _tokenize_keywords(text: str) -> list[str]:
    return [t for t in _tokenize_words(text) if len(t) > 1 and t not in STOPWORDS]


def is_mostly_code(text: str, max_code_ratio: float = 0.50) -> bool:
    """Return True if a passage is empty or more than half its words are inside fenced code."""
    total_words = len(text.split())
    if total_words == 0:
        return True
    code_words = sum(len(m.group(0).split()) for m in FENCED_CODE_RE.finditer(text))
    return (code_words / total_words) > max_code_ratio


def check_candidate_filter(
    question: str,
    passage_text: str,
    qtype: str,
) -> tuple[bool, dict[str, Any]]:
    """Reject candidates with >=3-word contiguous runs or excessive content-word overlap."""
    threshold = PARAPHRASE_MAX_OVERLAP_RATIO if qtype == "paraphrase" else SINGLE_MAX_OVERLAP_RATIO
    q_words = _tokenize_words(question)
    p_words = _tokenize_words(passage_text)

    if not q_words:
        return False, {
            "passed": False,
            "reasons": ["empty"],
            "trigram_hits": [],
            "content_overlap_ratio": 0.0,
            "threshold": threshold,
        }

    reasons: list[str] = []
    trigram_hits: list[str] = []
    if len(q_words) >= 3 and len(p_words) >= 3:
        p_trigrams = set(zip(p_words, p_words[1:], p_words[2:]))
        seen_hits: set[tuple[str, str, str]] = set()
        for tri in zip(q_words, q_words[1:], q_words[2:]):
            if tri in p_trigrams and tri not in seen_hits:
                seen_hits.add(tri)
                trigram_hits.append(" ".join(tri))
    if trigram_hits:
        reasons.append(f"3gram_overlap:{trigram_hits[0]}")

    q_content = set(_tokenize_keywords(question))
    p_content = set(_tokenize_keywords(passage_text))
    if not q_content:
        overlap_ratio = 0.0
        reasons.append("no_content_words")
    else:
        overlap_ratio = len(q_content & p_content) / len(q_content)
        if overlap_ratio > threshold:
            reasons.append(f"content_overlap:{overlap_ratio:.2f}>{threshold:.2f}")

    passed = len(reasons) == 0
    return passed, {
        "passed": passed,
        "reasons": reasons,
        "trigram_hits": trigram_hits,
        "content_overlap_ratio": round(overlap_ratio, 4),
        "threshold": threshold,
    }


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
    """Sample non-short, non-cluster, non-mostly-code passages (~65% fastapi, ~35% pydantic)."""
    if count <= 0:
        return []
    eligible = [
        p
        for p in passages
        if not p.get("short") and not p.get("in_cluster") and not is_mostly_code(p["text"])
    ]
    fa_pool = [p for p in eligible if p.get("source") == "fastapi"]
    py_pool = [p for p in eligible if p.get("source") == "pydantic"]

    rng = random.Random(seed)
    rng.shuffle(fa_pool)
    rng.shuffle(py_pool)

    n_fa = min(len(fa_pool), round(count * fastapi_ratio))
    n_py = min(len(py_pool), count - n_fa)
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


def build_single_prompt(passage: dict[str, Any], qtype: str, style: str) -> tuple[str, str]:
    system_prompt = (
        "You write realistic, concise developer technical questions for a QA benchmark. "
        "Output ONLY a single question with no preamble, quotes, or numbering."
    )
    if qtype == "paraphrase":
        overlap_rule = (
            "- PARAPHRASE REQUIREMENT: Rephrase heavily in fresh developer words. "
            "Keep content-word overlap with the passage <= 35% and NEVER copy 3 or more consecutive words.\n"
        )
    else:
        overlap_rule = (
            "- Keep content-word overlap with the passage <= 50% and NEVER copy 3 or more consecutive words.\n"
        )
    user_prompt = (
        f"Write ONE question whose answer is stated explicitly in the passage below.\n"
        f"Style: {style}.\n"
        f"Strict rules:\n"
        f"- The answer must be stated explicitly in the passage (no inference; do not ask 'why' unless the passage explicitly explains why).\n"
        f"- Make the question self-contained.\n"
        f"- You may use only names that belong to the real FastAPI or Pydantic API; NEVER use variable, function, route, class, or literal value names that exist only in an example.\n"
        f"- No multiple-choice phrasing (never say 'which option').\n"
        f"- Do not stack multiple ideas with 'and'.\n"
        f"- At most 25 words.\n"
        f"- Never say 'the passage', 'the docs', 'the documentation', or 'this example'.\n"
        f"{overlap_rule}"
        f"Passage:\n{passage['text']}"
    )
    return system_prompt, user_prompt


def build_retry_prompt(
    base_user_prompt: str,
    previous_question: str,
    filter_info: dict[str, Any],
    qtype: str,
) -> str:
    """Append rejection feedback so the single regeneration attempt avoids overlap."""
    pct = int(filter_info["threshold"] * 100)
    reasons = ", ".join(filter_info["reasons"])
    return (
        f"{base_user_prompt}\n\n"
        f"RETRY FEEDBACK: Your previous draft ({previous_question!r}) was rejected ({reasons}). "
        f"Write a fresh {qtype} question under 25 words using different words: "
        f"zero runs of 3+ consecutive words from the passage and <= {pct}% content-word overlap."
    )


def build_unanswerable_prompt(topic_hint: str, mode: str, style: str) -> tuple[str, str]:
    system_prompt = (
        "You write plausible, concise unanswerable technical questions about FastAPI or Pydantic. "
        "Output ONLY a single question with no preamble, quotes, or numbering."
    )
    mode_desc = {
        "invented_parameter": "asks about a single invented parameter, decorator option, or ConfigDict setting that does not exist",
        "other_framework": "asks about a single feature from another framework (such as Django, Flask, Marshmallow, or SQLAlchemy) attributed to FastAPI or Pydantic",
        "fastapi_pydantic_mixup": "asks about a single FastAPI-versus-Pydantic mix-up (such as applying a Pydantic-only mechanism as a FastAPI route option or vice versa)",
    }[mode]
    user_prompt = (
        f"Write ONE plausible, short developer question about FastAPI or Pydantic that is NOT answerable from standard documentation.\n"
        f"Target failure mode: {mode_desc}.\n"
        f"Topic hint: {topic_hint}.\n"
        f"Style: {style}.\n"
        f"Strict rules:\n"
        f"- Ask about ONE single missing thing (do not stack ideas with 'and').\n"
        f"- At most 20 words.\n"
        f"- Do not say 'the passage', 'the docs', 'the documentation', 'this example', 'invented', or 'unanswerable'."
    )
    return system_prompt, user_prompt


def generate_candidates(
    corpus_path: Path,
    output_path: Path,
    cache_db_path: Path,
    env_path: Path = Path(".env"),
    single_count: int = 120,
    unanswerable_count: int = 60,
    fastapi_ratio: float = 0.65,
    paraphrase_ratio: float = 0.40,
    seed: int = 42,
    model: str = DEFAULT_MODEL,
    reasoning_effort: str | None = DEFAULT_REASONING_EFFORT,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    max_calls: int = MAX_CALLS_WITHOUT_CONFIRM,
    llm_fn: Callable[..., dict[str, Any]] | None = None,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Sample tasks, query LLM (with SQLite cache + overlap filter), and write candidates JSONL."""
    passages, _ = load_corpus(corpus_path)
    rng = random.Random(seed)

    single_tasks = sample_single_passages(
        passages,
        count=single_count,
        fastapi_ratio=fastapi_ratio,
        paraphrase_ratio=paraphrase_ratio,
        seed=seed,
    )

    eligible_topics = [
        p["title"]
        for p in passages
        if not p.get("short") and not p.get("in_cluster") and not is_mostly_code(p["text"])
    ]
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
            ckey = cache.make_key(
                model,
                0.7,
                job["system_prompt"],
                job["user_prompt"],
                reasoning_effort=reasoning_effort,
                max_tokens=max_tokens,
            )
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
        usage_stats: dict[str, Any] = {
            "planned_calls": len(planned_jobs),
            "live_calls": 0,
            "cache_hits": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "reasoning_tokens": 0,
            "total_tokens": 0,
            "initial_rejected": 0,
            "regenerated_accepted": 0,
            "dropped": 0,
            "kept": 0,
            "rejection_rate": 0.0,
        }

        def _invoke(sys_p: str, usr_p: str) -> tuple[dict[str, Any], bool]:
            nonlocal api_key
            ckey = cache.make_key(
                model,
                0.7,
                sys_p,
                usr_p,
                reasoning_effort=reasoning_effort,
                max_tokens=max_tokens,
            )
            cached = cache.get(ckey)
            if cached is not None:
                usage_stats["cache_hits"] += 1
                res = cached
                was_cached = True
            else:
                if not api_key and llm_fn is None:
                    api_key = get_groq_api_key(env_path)
                res = caller(
                    api_key=api_key,
                    model=model,
                    system_prompt=sys_p,
                    user_prompt=usr_p,
                    temperature=0.7,
                    reasoning_effort=reasoning_effort,
                    max_tokens=max_tokens,
                )
                cache.put(
                    cache_key=ckey,
                    model=model,
                    system_prompt=sys_p,
                    user_prompt=usr_p,
                    response_text=res["response_text"],
                    prompt_tokens=int(res.get("prompt_tokens", 0)),
                    completion_tokens=int(res.get("completion_tokens", 0)),
                    reasoning_tokens=int(res.get("reasoning_tokens", 0)),
                    total_tokens=int(res.get("total_tokens", 0)),
                )
                usage_stats["live_calls"] += 1
                was_cached = False

            usage_stats["prompt_tokens"] += int(res.get("prompt_tokens", 0))
            usage_stats["completion_tokens"] += int(res.get("completion_tokens", 0))
            usage_stats["reasoning_tokens"] += int(res.get("reasoning_tokens", 0))
            usage_stats["total_tokens"] += int(res.get("total_tokens", 0))
            return res, was_cached

        candidates: list[dict[str, Any]] = []
        cand_num = 0
        for job in planned_jobs:
            res, _ = _invoke(job["system_prompt"], job["user_prompt"])
            question = _clean_generated_question(res["response_text"])
            filter_result: dict[str, Any] | None = None
            regenerated = False

            if job["qtype"] in ("single", "paraphrase"):
                passed, filter_result = check_candidate_filter(
                    question,
                    job["source_passage_text"],
                    job["qtype"],
                )
                if not passed:
                    usage_stats["initial_rejected"] += 1
                    regenerated = True
                    retry_prompt = build_retry_prompt(
                        job["user_prompt"],
                        question,
                        filter_result,
                        job["qtype"],
                    )
                    res2, _ = _invoke(job["system_prompt"], retry_prompt)
                    question = _clean_generated_question(res2["response_text"])
                    passed, filter_result = check_candidate_filter(
                        question,
                        job["source_passage_text"],
                        job["qtype"],
                    )
                    if not passed:
                        usage_stats["dropped"] += 1
                        continue
                    usage_stats["regenerated_accepted"] += 1
            elif not question:
                usage_stats["initial_rejected"] += 1
                regenerated = True
                retry_prompt = (
                    job["user_prompt"]
                    + "\n\nRETRY: Your previous response was empty. Output ONE short question."
                )
                res2, _ = _invoke(job["system_prompt"], retry_prompt)
                question = _clean_generated_question(res2["response_text"])
                if not question:
                    usage_stats["dropped"] += 1
                    continue
                usage_stats["regenerated_accepted"] += 1

            cand_num += 1
            record: dict[str, Any] = {
                "candidate_id": f"cand_{cand_num:04d}",
                "question": question,
                "suggested_qtype": job["qtype"],
                "suggested_gold_ids": job["gold_ids"],
                "draft_model": model,
                "status": "pending",
            }
            if filter_result is not None:
                record["filter"] = {
                    **filter_result,
                    "regenerated": regenerated,
                }
            if job["qtype"] == "unanswerable":
                record["keyword_hits"] = keyword_search_top_k(question, passages, k=3)
            else:
                record["source_passage_text"] = job["source_passage_text"]

            candidates.append(record)

        usage_stats["kept"] = len(candidates)
        usage_stats["rejection_rate"] = (
            round(usage_stats["initial_rejected"] / len(planned_jobs), 4)
            if planned_jobs
            else 0.0
        )

        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as f:
            for rec in candidates:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        output_fn(
            f"Wrote {len(candidates)}/{len(planned_jobs)} candidates to {output_path} | "
            f"live_calls={usage_stats['live_calls']}, cache_hits={usage_stats['cache_hits']}, "
            f"initial_rejected={usage_stats['initial_rejected']}, "
            f"regenerated_accepted={usage_stats['regenerated_accepted']}, "
            f"dropped={usage_stats['dropped']}, "
            f"rejection_rate={usage_stats['rejection_rate'] * 100:.1f}%, "
            f"prompt_tokens={usage_stats['prompt_tokens']}, "
            f"completion_tokens={usage_stats['completion_tokens']}, "
            f"reasoning_tokens={usage_stats['reasoning_tokens']}, "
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
    parser.add_argument("--single-count", type=int, default=120, help="Single/paraphrase candidate count.")
    parser.add_argument("--unanswerable-count", type=int, default=60, help="Unanswerable candidate count.")
    parser.add_argument("--paraphrase-ratio", type=float, default=0.40, help="Share of single pool labeled paraphrase.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Groq model name.")
    parser.add_argument(
        "--reasoning-effort",
        default=DEFAULT_REASONING_EFFORT,
        help="Reasoning effort level for reasoning-capable models (use 'none' to omit).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_MAX_TOKENS,
        help="Maximum completion tokens (including reasoning) per request.",
    )
    parser.add_argument("--max-calls", type=int, default=MAX_CALLS_WITHOUT_CONFIRM, help="Prompt above N calls.")
    args = parser.parse_args()

    reasoning_effort = None if args.reasoning_effort.lower() == "none" else args.reasoning_effort
    generate_candidates(
        corpus_path=Path(args.corpus),
        output_path=Path(args.output),
        cache_db_path=Path(args.cache_db),
        env_path=Path(args.env),
        single_count=args.single_count,
        unanswerable_count=args.unanswerable_count,
        paraphrase_ratio=args.paraphrase_ratio,
        seed=args.seed,
        model=args.model,
        reasoning_effort=reasoning_effort,
        max_tokens=args.max_tokens,
        max_calls=args.max_calls,
    )


if __name__ == "__main__":
    main()
