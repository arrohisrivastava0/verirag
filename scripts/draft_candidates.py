"""Generate LLM candidate questions for human review (writes data/candidates.jsonl only).

Never writes to data/questions.jsonl. Uses GROQ_API_KEY from .env (or env),
caches all LLM responses in SQLite, prints token usage and overlap flag stats,
and asks confirmation before executing more than 200 LLM calls.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import shutil
import sqlite3
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import requests

from verirag.data.overlap import bm25_search_top_k, compute_overlap_metrics
from verirag.data.questions import load_corpus

GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_MODEL = "openai/gpt-oss-20b"
DEFAULT_REASONING_EFFORT = "low"
DEFAULT_MAX_TOKENS = 1024
MAX_CALLS_WITHOUT_CONFIRM = 200
MIN_PASSAGE_WORDS = 50
MAX_PASSAGE_WORDS = 180
MIN_PROSE_RATIO = 0.60
MAX_QUESTION_WORDS = 25
LIKELY_ANSWERABLE_OVERLAP = 0.60
FENCED_CODE_RE = re.compile(r"```.*?```", re.DOTALL)
MC_PHRASING_RE = re.compile(
    r"\b(?:which\s+(?:of\s+the\s+following|option|choice)|select\s+the\s+(?:correct|best)\s+option)\b",
    re.IGNORECASE,
)
META_MENTION_PATTERNS = tuple(
    (phrase, re.compile(rf"\b{re.escape(phrase)}\b", re.IGNORECASE))
    for phrase in (
        "the passage",
        "the docs",
        "the documentation",
        "this example",
        "the function",
        "the example",
        "the app",
    )
)

STYLES: tuple[str, ...] = (
    "how-to",
    "what-happens-if",
    "what-is-used-for",
)
UNANSWERABLE_MODES: tuple[str, ...] = (
    "invented_parameter",
    "other_framework",
    "different_release",
    "fastapi_pydantic_mixup",
)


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
    max_rate_limit_retries: int = 6,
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
        try:
            resp = requests.post(
                GROQ_API_URL,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
                timeout=timeout,
            )
        except (requests.exceptions.ConnectionError, requests.exceptions.Timeout):
            if attempt >= max_rate_limit_retries:
                raise
            time.sleep(min(30.0, 2.0 * (attempt + 1)))
            continue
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
        if resp.status_code >= 500 and attempt < max_rate_limit_retries:
            time.sleep(min(30.0, 2.0 * (attempt + 1)))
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


def prose_ratio(text: str) -> float:
    """Return fraction of words outside fenced code blocks."""
    total_words = len(text.split())
    if total_words == 0:
        return 0.0
    code_words = sum(len(m.group(0).split()) for m in FENCED_CODE_RE.finditer(text))
    return max(0.0, 1.0 - (code_words / total_words))


def is_eligible_passage(passage: dict[str, Any]) -> bool:
    """Require non-short, non-cluster, 50-180 words, and >=60% prose."""
    if passage.get("short") or passage.get("in_cluster"):
        return False
    text = str(passage.get("text", ""))
    word_count = len(text.split())
    if word_count < MIN_PASSAGE_WORDS or word_count > MAX_PASSAGE_WORDS:
        return False
    return prose_ratio(text) >= MIN_PROSE_RATIO


def check_hard_rejection(question: str) -> list[str]:
    """Reject only empty, >25 words, multiple-choice phrasing, or meta-mentions."""
    q = question.strip()
    if not q:
        return ["empty"]
    reasons: list[str] = []
    if len(q.split()) > MAX_QUESTION_WORDS:
        reasons.append(f"over_{MAX_QUESTION_WORDS}_words")
    if MC_PHRASING_RE.search(q):
        reasons.append("multiple_choice_phrasing")
    for phrase, pat in META_MENTION_PATTERNS:
        if pat.search(q):
            reasons.append(f"meta_mention:{phrase}")
    return reasons


def keyword_search_top_k(
    query: str,
    passages: list[dict[str, Any]],
    k: int = 5,
    include_text_top_n: int = 0,
) -> list[dict[str, Any]]:
    """BM25 keyword search over corpus passages."""
    return bm25_search_top_k(
        query=query,
        passages=passages,
        k=k,
        include_text_top_n=include_text_top_n,
    )


def _clean_generated_question(raw: str) -> str:
    text = raw.strip().splitlines()[0].strip() if raw.strip() else ""
    text = re.sub(r"^\s*(?:[-*]|\d+[.)])\s+", "", text)
    if (text.startswith('"') and text.endswith('"')) or (text.startswith("'") and text.endswith("'")):
        text = text[1:-1].strip()
    return text


def get_eligible_passages(
    passages: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Return eligible passages and per-source counts."""
    eligible = [p for p in passages if is_eligible_passage(p)]
    by_source = dict(sorted(Counter(str(p.get("source", "unknown")) for p in eligible).items()))
    return eligible, by_source


def sample_single_passages(
    passages: list[dict[str, Any]],
    count: int,
    fastapi_ratio: float = 0.65,
    paraphrase_ratio: float = 0.40,
    seed: int = 42,
) -> list[tuple[dict[str, Any], str]]:
    """Sample eligible passages (~65% fastapi, ~35% pydantic) with ~40% paraphrase."""
    if count <= 0:
        return []
    eligible, _ = get_eligible_passages(passages)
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
        "You write realistic, self-contained developer technical questions for a QA benchmark. "
        "Output ONLY a single question with no preamble, quotes, or numbering."
    )
    style_note = (
        "Write in paraphrase style: keep exact library/API terms, but substantially rephrase the surrounding sentence structure and non-API words."
        if qtype == "paraphrase"
        else "Avoid copying the passage's sentence structure verbatim."
    )
    library_name = "FastAPI" if passage.get("source") == "fastapi" else "Pydantic"
    user_prompt = (
        f"Ask ONE question about ONE fact stated explicitly in the passage below ({library_name}).\n"
        f"Style: {style}.\n"
        f"Strict rules:\n"
        f"- The question MUST be understandable WITHOUT seeing the passage and MUST name the library ({library_name}) or feature/concept involved.\n"
        f"- Ask ONLY about something the passage itself states in prose or shows; do NOT ask about anything that needs inference or the following chunk.\n"
        f"- Use the library's own terms for technical concepts (do NOT paraphrase API names or technical terms), "
        f"but avoid copying the passage's sentence structure.\n"
        f"- {style_note}\n"
        f"- NEVER use variable, function, class, route, or literal names that exist only inside example code.\n"
        f"- NEVER say 'the function', 'the example', 'the app', 'the passage', 'the docs', 'the documentation', or 'this example'.\n"
        f"- No multiple-choice phrasing (never say 'which option').\n"
        f"- Do not stack multiple ideas with 'and'.\n"
        f"- At most 25 words.\n"
        f"Passage:\n{passage['text']}"
    )
    return system_prompt, user_prompt


def build_unanswerable_prompt(topic_hint: str, mode: str, style: str) -> tuple[str, str]:
    system_prompt = (
        "You write plausible, concise unanswerable technical questions about FastAPI or Pydantic. "
        "Output ONLY a single question with no preamble, quotes, or numbering."
    )
    mode_desc = {
        "invented_parameter": (
            "asks about a single invented parameter or option on a real FastAPI or Pydantic API that does not exist"
        ),
        "other_framework": (
            "asks about a single feature from another framework (such as Django, Flask, or Express) falsely attributed to FastAPI or Pydantic"
        ),
        "different_release": (
            "asks about a single feature from a different release than the pinned corpus tags (FastAPI 0.168.3 and Pydantic v2.14.4), "
            "such as a removed Pydantic v1 behavior or an unreleased option not present in those versions"
        ),
        "fastapi_pydantic_mixup": (
            "asks about a single FastAPI/Pydantic mix-up (applying a FastAPI-only routing/dependency concept to Pydantic or vice versa)"
        ),
    }[mode]
    user_prompt = (
        f"Write ONE short developer question (max 20 words) about FastAPI or Pydantic that is genuinely UNANSWERABLE from FastAPI 0.168.3 and Pydantic v2.14.4 docs.\n"
        f"Required category: {mode_desc}.\n"
        f"Topic hint: {topic_hint}.\n"
        f"Style: {style}.\n"
        f"Strict rules:\n"
        f"- NEVER ask a question whose answer is a real documented feature in FastAPI 0.168.3 or Pydantic v2.14.4.\n"
        f"- Ask about ONE single missing thing (do not stack ideas with 'and').\n"
        f"- Name FastAPI or Pydantic explicitly; at most 20 words.\n"
        f"- NEVER say 'the function', 'the example', 'the app', 'the passage', 'the docs', 'this example', 'invented', or 'unanswerable'."
    )
    return system_prompt, user_prompt


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _next_candidate_number(existing: list[dict[str, Any]]) -> tuple[int, set[str]]:
    used_ids: set[str] = set()
    max_num = 0
    for rec in existing:
        cid = str(rec.get("candidate_id", ""))
        if cid:
            used_ids.add(cid)
            m = re.fullmatch(r"cand_(\d+)", cid)
            if m:
                max_num = max(max_num, int(m.group(1)))
    return max_num + 1, used_ids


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
    append: bool = False,
    seed_candidates_path: Path | None = None,
    llm_fn: Callable[..., dict[str, Any]] | None = None,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Sample eligible passages, query LLM (with SQLite cache), flag overlap, and write JSONL."""
    passages, _ = load_corpus(corpus_path)
    eligible, eligible_by_source = get_eligible_passages(passages)
    output_fn(
        f"Eligible passages (50-180w, >=60% prose, non-short, non-cluster): "
        f"total={len(eligible)} | by_source={eligible_by_source}"
    )

    existing_candidates: list[dict[str, Any]] = []
    if append:
        if not output_path.exists() and seed_candidates_path is not None and seed_candidates_path.is_file():
            output_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(seed_candidates_path, output_path)
            output_fn(f"Copied seed candidates from {seed_candidates_path} to {output_path}.")
        existing_candidates = _load_jsonl(output_path)

    next_num, used_ids = _next_candidate_number(existing_candidates)

    rng = random.Random(seed)
    single_tasks = sample_single_passages(
        passages,
        count=single_count,
        fastapi_ratio=fastapi_ratio,
        paraphrase_ratio=paraphrase_ratio,
        seed=seed,
    )

    eligible_topics = [p["title"] for p in eligible]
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
            "eligible_total": len(eligible),
            "eligible_by_source": eligible_by_source,
            "hard_rejected": 0,
            "hard_rejection_reasons": [],
            "flagged_count": 0,
            "likely_answerable_count": 0,
            "existing_kept": len(existing_candidates),
            "kept": 0,
        }

        new_candidates: list[dict[str, Any]] = []
        for job in planned_jobs:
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
                    reasoning_effort=reasoning_effort,
                    max_tokens=max_tokens,
                )
                cache.put(
                    cache_key=job["cache_key"],
                    model=model,
                    system_prompt=job["system_prompt"],
                    user_prompt=job["user_prompt"],
                    response_text=res["response_text"],
                    prompt_tokens=int(res.get("prompt_tokens", 0)),
                    completion_tokens=int(res.get("completion_tokens", 0)),
                    reasoning_tokens=int(res.get("reasoning_tokens", 0)),
                    total_tokens=int(res.get("total_tokens", 0)),
                )
                usage_stats["live_calls"] += 1

            usage_stats["prompt_tokens"] += int(res.get("prompt_tokens", 0))
            usage_stats["completion_tokens"] += int(res.get("completion_tokens", 0))
            usage_stats["reasoning_tokens"] += int(res.get("reasoning_tokens", 0))
            usage_stats["total_tokens"] += int(res.get("total_tokens", 0))

            question = _clean_generated_question(res["response_text"])
            rej_reasons = check_hard_rejection(question)
            if rej_reasons:
                usage_stats["hard_rejected"] += 1
                usage_stats["hard_rejection_reasons"].append(
                    {"qtype": job["qtype"], "reasons": rej_reasons, "question": question}
                )
                continue

            while f"cand_{next_num:04d}" in used_ids:
                next_num += 1
            cid = f"cand_{next_num:04d}"
            used_ids.add(cid)
            next_num += 1

            record: dict[str, Any] = {
                "candidate_id": cid,
                "question": question,
                "suggested_qtype": job["qtype"],
                "suggested_gold_ids": job["gold_ids"],
                "draft_model": model,
                "status": "pending",
            }
            if job["qtype"] == "unanswerable":
                hits = keyword_search_top_k(question, passages, k=5, include_text_top_n=2)
                likely_ans = any(
                    float(h.get("content_overlap", 0.0)) >= LIKELY_ANSWERABLE_OVERLAP
                    for h in hits
                )
                record["keyword_hits"] = hits
                record["likely_answerable"] = likely_ans
                if likely_ans:
                    usage_stats["likely_answerable_count"] += 1
            else:
                overlap = compute_overlap_metrics(question, job["source_passage_text"])
                record["overlap_content"] = overlap["overlap_content"]
                record["longest_shared_run"] = overlap["longest_shared_run"]
                record["overlap_flag"] = overlap["overlap_flag"]
                if overlap["overlap_flag"]:
                    usage_stats["flagged_count"] += 1
                record["source_passage_text"] = job["source_passage_text"]

            new_candidates.append(record)

        usage_stats["kept"] = len(new_candidates)
        all_candidates = existing_candidates + new_candidates if append else new_candidates

        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as f:
            for rec in all_candidates:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        output_fn(
            f"Wrote {len(new_candidates)} new candidates (total {len(all_candidates)}) to {output_path} | "
            f"live_calls={usage_stats['live_calls']}, cache_hits={usage_stats['cache_hits']}, "
            f"hard_rejected={usage_stats['hard_rejected']}, overlap_flagged={usage_stats['flagged_count']}, "
            f"likely_answerable={usage_stats['likely_answerable_count']}, "
            f"prompt_tokens={usage_stats['prompt_tokens']}, "
            f"completion_tokens={usage_stats['completion_tokens']}, "
            f"reasoning_tokens={usage_stats['reasoning_tokens']}, "
            f"total_tokens={usage_stats['total_tokens']}"
        )
        return new_candidates, usage_stats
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
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite --output instead of appending and preserving existing candidates.",
    )
    parser.add_argument(
        "--seed-candidates",
        default="data/candidates_test.jsonl",
        help="Fallback seed file copied to --output if --output does not exist when appending.",
    )
    args = parser.parse_args()

    reasoning_effort = None if args.reasoning_effort.lower() == "none" else args.reasoning_effort
    append = not args.overwrite
    seed_path = Path(args.seed_candidates) if args.seed_candidates else None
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
        append=append,
        seed_candidates_path=seed_path,
    )


if __name__ == "__main__":
    main()
