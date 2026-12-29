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
# Active automatic unanswerable modes (fastapi_pydantic_mixup is disabled for auto-gen
# and kept in ALL_UNANSWERABLE_MODES for future manual curation).
UNANSWERABLE_MODES: tuple[str, ...] = (
    "invented_parameter",
    "other_framework",
)
ALL_UNANSWERABLE_MODES: tuple[str, ...] = (
    "invented_parameter",
    "other_framework",
    "fastapi_pydantic_mixup",
)
EXTERNAL_FRAMEWORK_TARGETS: tuple[tuple[str, str], ...] = (
    ("Flask", "Blueprints, @app.route class-based views, or @app.before_request decorators"),
    ("Django", "ModelForm, signals, or QuerySet managers"),
    ("Express", "res.locals, app.param, or router.use middleware"),
    ("Flask-Smorest", "Blueprint spec_kwargs or @blp.arguments"),
    ("Marshmallow", "pre_load/post_load hooks or partial schema loading"),
    ("SQLAlchemy", "Session.expire_on_commit or relationship cascades"),
)
EXCLUDED_TOPIC_WORDS: frozenset[str] = frozenset(
    {"version", "versions", "migration", "migrate", "benchmarks", "alternatives", "history", "about"}
)
MAX_UNANSWERABLE_WORDS = 19
VERSION_SHORTCUT_RE = re.compile(
    r"\b(?:v?\d+\.\d+(?:\.\d+)?|pydantic\s+v[12]|fastapi\s+0\.\d+)\b",
    re.IGNORECASE,
)
COUNTERFACTUAL_ACCEPTS_RE = re.compile(
    r"\bwhat\s+happens\s+if\b.*\baccepts?\b",
    re.IGNORECASE,
)
MULTI_CLAUSE_STACK_RE = re.compile(
    r"(?:\b(?:and|or)\s+(?:does|do|is|are|can|could|will|would|what|how|why|when|which)\b(?!\s+not\b)"
    r"|[.;]\s+(?:does|do|is|are|can|could|will|would|what|how|why|when|which)\b)",
    re.IGNORECASE,
)
EXT_RUNTIME_GLOBAL_RE = re.compile(
    r"\b(?:flask\.g|res\.locals|request\.session)\b",
    re.IGNORECASE,
)
EXT_RUNTIME_HOOK_RE = re.compile(
    r"\b(?:before_request|after_request|teardown_request|csrf)\b",
    re.IGNORECASE,
)
CONCEPTUAL_COMPARISON_RE = re.compile(
    r"\b(?:equivalent|replicate|analogous|similar\s+to|support|replace)\b",
    re.IGNORECASE,
)
RUNTIME_EMBEDDING_RE = re.compile(
    r"\b(?:inside|within|during|runs?\s+(?:in|inside|within)|checks?\s+a\s+(?:fastapi|pydantic)|"
    r"called\s+(?:in|inside|within)\s+a\s+(?:fastapi|pydantic)|attach\b.*\bto\b|"
    r"access(?:es|ing)?\b|read(?:s|ing)?\b|inject(?:s|ing)?\b)",
    re.IGNORECASE,
)
FASTAPI_RUNTIME_TARGET_RE = re.compile(
    r"\b(?:fastapi|route|path\s+operation|depends|dependency|apirouter)\b",
    re.IGNORECASE,
)
# Map target API keywords to disallowed off-domain parameter segments.
# Word-boundary / capitalized checks avoid matching prose words like lowercase "query" or "field".
API_OFF_DOMAIN_STEMS: tuple[tuple[re.Pattern[str], tuple[str, ...]], ...] = (
    (
        re.compile(r"\b(?:Query|Header|Path)\b|\b(?:query|header|path)\s*\("),
        ("cookie", "json_encoder", "serializer", "sql", "database", "orm", "session", "csrf", "jwt", "password", "cors", "smtp"),
    ),
    (
        re.compile(r"\bCookie\b|\bcookie\s*\("),
        ("json_encoder", "serializer", "sql", "database", "orm", "session", "csrf", "jwt", "cors", "smtp"),
    ),
    (
        re.compile(r"\bDepends\b|\bdepends\s*\("),
        ("cookie", "json_encoder", "cors", "swagger", "openapi", "sql_table", "csrf"),
    ),
    (
        re.compile(r"\b(?:BaseModel|ConfigDict|TypeAdapter|create_model|model_dump)\b|\bField\s*\("),
        ("cookie", "cors", "swagger", "openapi_url", "websocket", "sql_session", "csrf", "jwt", "bearer", "http_status", "database", "db_pool"),
    ),
    (
        re.compile(r"\b(?:FastAPI|APIRouter)\b|\b(?:fastapi|apirouter)\s*\("),
        ("sql_column", "orm_table"),
    ),
)
ARBITRARY_X_EXT_RE = re.compile(r"['\"`]?x-[a-z0-9_-]+['\"`]?", re.IGNORECASE)
EXTERNAL_FRAMEWORK_RE = re.compile(
    r"\b(?:django|flask(?:-smorest)?|smorest|express(?:\.js|js)?|marshmallow|sqlalchemy|tornado|aiohttp|rails|spring)\b",
    re.IGNORECASE,
)
FASTAPI_API_RE = re.compile(
    r"\b(?:fastapi|depends|apirouter|dependency_overrides|response_class|backgroundtasks|query|header|cookie|middleware|apirequest|apiroute)\b",
    re.IGNORECASE,
)
PYDANTIC_API_RE = re.compile(
    r"\b(?:pydantic|basemodel|configdict|field|field_validator|model_validator|typeadapter|model_dump|create_model|validationerror|rootmodel)\b",
    re.IGNORECASE,
)
KNOWN_REAL_IDENTIFIERS: frozenset[str] = frozenset(
    {
        "fastapi",
        "pydantic",
        "basemodel",
        "configdict",
        "depends",
        "apirouter",
        "apiroute",
        "backgroundtasks",
        "field_validator",
        "model_validator",
        "typeadapter",
        "model_dump",
        "model_dump_json",
        "model_validate",
        "model_validate_json",
        "model_construct",
        "model_json_schema",
        "create_model",
        "validationerror",
        "rootmodel",
        "dependency_overrides",
        "response_class",
        "response_model",
        "openapi_extra",
        "status_code",
        "include_in_schema",
        "model_config",
    }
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


def _extract_candidate_param_tokens(question: str) -> list[str]:
    """Extract candidate parameter/config identifier tokens from backticks, kwarg=, or snake_case."""
    found: list[str] = []
    seen: set[str] = set()
    for pat in (
        re.compile(r"`([a-zA-Z_][a-zA-Z0-9_]*)`"),
        re.compile(r"\b([a-zA-Z_][a-zA-Z0-9_]*)\s*="),
        re.compile(r"['\"]([a-zA-Z_][a-zA-Z0-9_]*)['\"]"),
        re.compile(r"\b([a-z]+_[a-z0-9_]+)\b"),
    ):
        for match in pat.findall(question):
            low = match.lower()
            if low in KNOWN_REAL_IDENTIFIERS or low in seen:
                continue
            seen.add(low)
            found.append(low)
    return found


def _normalize_hyphens(text: str) -> str:
    return re.sub(r"[\u2010-\u2015\u2212]", "-", text)


def _extract_framework_signature(question: str) -> tuple[str, frozenset[str]] | None:
    """Return (framework_name, key_feature_tokens) for batch diversity checks."""
    norm_q = _normalize_hyphens(question)
    m = EXTERNAL_FRAMEWORK_RE.search(norm_q)
    if not m:
        return None
    fw = m.group(0).lower().replace(".js", "")
    if fw == "expressjs":
        fw = "express"
    if fw == "smorest":
        fw = "flask-smorest"
    tokens = {
        tok
        for tok in re.findall(r"[a-z0-9_]+", norm_q.lower())
        if len(tok) > 2
        and tok not in {
            "what", "happens", "how", "does", "can", "use", "using", "used",
            "with", "for", "from", "into", "the", "and", "fastapi", "pydantic",
            "model", "route", "api", "feature", "support", "enable", "configure",
            fw,
        }
    }
    return fw, frozenset(tokens)


def extract_broad_topic_hints(passages: list[dict[str, Any]]) -> list[str]:
    """Return deduplicated top-level section topics (stripping deep ' > ' breadcrumbs)."""
    seen: set[str] = set()
    topics: list[str] = []
    for p in passages:
        raw_title = str(p.get("title", "")).strip()
        if not raw_title:
            continue
        broad = raw_title.split(" > ")[0].strip()
        if not broad or broad in seen:
            continue
        words = set(re.findall(r"[a-z0-9]+", broad.lower()))
        if words & EXCLUDED_TOPIC_WORDS:
            continue
        seen.add(broad)
        topics.append(broad)
    return topics


def _token_matches_stem(tok: str, stem: str) -> bool:
    """Match complete underscore-delimited segments (or exact compound stems) to avoid substring false positives."""
    if "_" in stem:
        return tok == stem or stem in tok
    return stem in tok.split("_")


def _find_off_domain_parameters(question: str, param_tokens: list[str]) -> list[str]:
    """Detect invented parameters that clearly mismatch the target API's responsibility."""
    hits: list[str] = []
    for api_pat, bad_stems in API_OFF_DOMAIN_STEMS:
        if not api_pat.search(question):
            continue
        for tok in param_tokens:
            for stem in bad_stems:
                if _token_matches_stem(tok, stem) and tok not in hits:
                    hits.append(tok)
                    break
    return hits


def _is_artificial_cross_framework_runtime(question: str) -> bool:
    """Detect artificial cross-framework runtime combinations while allowing conceptual comparisons."""
    norm_q = _normalize_hyphens(question)
    if "wsgimiddleware" in norm_q.lower():
        return False
    if CONCEPTUAL_COMPARISON_RE.search(norm_q):
        return False
    has_global = bool(EXT_RUNTIME_GLOBAL_RE.search(norm_q))
    has_hook = bool(EXT_RUNTIME_HOOK_RE.search(norm_q))
    if not (has_global or has_hook):
        return False
    return bool(RUNTIME_EMBEDDING_RE.search(norm_q) and FASTAPI_RUNTIME_TARGET_RE.search(norm_q))


def check_unanswerable_gates(
    question: str,
    mode: str,
    corpus_text_lower: str = "",
    seen_framework_signatures: list[tuple[str, frozenset[str]]] | None = None,
) -> list[str]:
    """Run automated structural, phrasing, domain, diversity, and category gates for unanswerables."""
    reasons = check_hard_rejection(question)
    q = question.strip()
    if not q:
        return reasons

    if len(q.split()) > MAX_UNANSWERABLE_WORDS:
        reasons.append(f"over_{MAX_UNANSWERABLE_WORDS}_words")
    if VERSION_SHORTCUT_RE.search(q):
        reasons.append("version_number_shortcut")
    if COUNTERFACTUAL_ACCEPTS_RE.search(q):
        reasons.append("counterfactual_accepts_phrasing")

    no_code_q = re.sub(r"`[^`]*`", "CODE", q)
    if no_code_q.count("?") > 1 or MULTI_CLAUSE_STACK_RE.search(no_code_q):
        reasons.append("multi_clause_question_stacking")

    if mode == "invented_parameter":
        if ARBITRARY_X_EXT_RE.search(q):
            reasons.append("arbitrary_x_extension")
        param_tokens = _extract_candidate_param_tokens(q)
        if not param_tokens:
            reasons.append("missing_invented_parameter_identifier")
        else:
            off_domain = _find_off_domain_parameters(q, param_tokens)
            for tok in off_domain:
                reasons.append(f"off_domain_parameter:{tok}")
            if corpus_text_lower:
                for tok in param_tokens:
                    if re.search(rf"\b{re.escape(tok)}\b", corpus_text_lower):
                        reasons.append(f"parameter_exists_in_corpus:{tok}")
    elif mode == "other_framework":
        if _is_artificial_cross_framework_runtime(q):
            reasons.append("artificial_cross_framework_runtime")
        sig = _extract_framework_signature(q)
        if sig is None:
            reasons.append("missing_external_framework")
        elif seen_framework_signatures is not None:
            fw, toks = sig
            for prev_fw, prev_toks in seen_framework_signatures:
                if fw == prev_fw and toks and prev_toks:
                    overlap = len(toks & prev_toks) / min(len(toks), len(prev_toks))
                    if overlap >= 0.5:
                        reasons.append(f"duplicate_framework_feature:{fw}")
                        break
    elif mode == "fastapi_pydantic_mixup":
        if not FASTAPI_API_RE.search(q) or not PYDANTIC_API_RE.search(q):
            reasons.append("missing_two_library_apis")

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


def build_unanswerable_prompt(
    topic_hint: str,
    mode: str,
    style: str,
    target_framework: tuple[str, str] | None = None,
) -> tuple[str, str]:
    if mode not in ALL_UNANSWERABLE_MODES:
        raise ValueError(f"Unknown unanswerable mode: {mode!r}")
    system_prompt = (
        "You write plausible, self-contained, genuinely unanswerable technical questions about FastAPI or Pydantic. "
        "Output ONLY a single question with no preamble, quotes, or numbering."
    )
    fw_name, fw_examples = target_framework or EXTERNAL_FRAMEWORK_TARGETS[0]
    mode_rules = {
        "invented_parameter": (
            "Category: invented_parameter.\n"
            "- Invent ONE plausible Python keyword argument (formatted as `param=value` or `param`, never `param=` with nothing after `=`) "
            "or `ConfigDict` key on a REAL named FastAPI or Pydantic API (`Depends()`, `FastAPI()`, `Query()`, "
            "`APIRouter()`, `BaseModel.model_dump()`, `ConfigDict`, `Field()`, or `create_model()`).\n"
            "- API-responsibility alignment is STRICT: the invented parameter MUST match what that API handles "
            "(e.g., `Query()` only takes URL query parsing/validation options like `coerce_empty=False`—NEVER cookie, JSON encoder, security, or database settings; "
            "`Depends()` only takes dependency resolution/caching/concurrency options; `ConfigDict`/`Field()`/`model_dump()` only take schema validation/serialization options).\n"
            "- Choose a parameter name that does NOT exist in FastAPI or Pydantic.\n"
            "- NEVER invent arbitrary OpenAPI `x-*` extension keys or Swagger UI dictionary keys.\n"
            "- Ask ONE direct usage question (e.g. 'What does passing `...` to ... do?'); NEVER say 'What happens if ... accepts'."
        ),
        "other_framework": (
            "Category: other_framework.\n"
            f"- Explicitly target external framework: {fw_name} (e.g. {fw_examples}).\n"
            f"- Ask ONE clear question about ONE genuine {fw_name} feature and ONE defined technical behavior "
            "(conceptual comparison or native FastAPI/Pydantic support check, e.g., 'Does FastAPI support ...?' or 'Can FastAPI replicate ...?').\n"
            "- NEVER invent runtime integrations between separate frameworks, and NEVER place one framework's request globals, hooks, "
            "or middleware inside another framework's route/runtime (such as running Flask `flask.g` or `before_request` inside a FastAPI route).\n"
            "- NEVER stack two clauses with ', and does ...?' or ', or can ...?'; ask exactly ONE question per candidate."
        ),
        "fastapi_pydantic_mixup": (
            "Category: fastapi_pydantic_mixup.\n"
            "- Explicitly name TWO REAL APIs: one FastAPI API (`Depends`, `APIRouter`, `response_class`, `app.dependency_overrides`, "
            "`BackgroundTasks`, `Query`, `Header`) and one Pydantic API (`BaseModel`, `ConfigDict`, `Field`, `@field_validator`, "
            "`@model_validator`, `TypeAdapter`, `model_dump`, `create_model`).\n"
            "- Ask about a plausible but unsupported interchange or responsibility between those two real APIs "
            "(never invent fake API names like 'Pydantic str validator')."
        ),
    }[mode]
    user_prompt = (
        f"Write ONE short, self-contained developer question (strictly under 20 words) that is genuinely UNANSWERABLE from FastAPI and Pydantic docs.\n"
        f"{mode_rules}\n"
        f"Broad domain context (do NOT force-combine unrelated subtopics): {topic_hint}.\n"
        f"Style: {style}.\n"
        f"Strict rules:\n"
        f"- Ask ONE central technical question; NEVER stack multiple questions or introduce an unrelated API in a second clause.\n"
        f"- Focus on ONE coherent technical misconception with a plausible technical premise.\n"
        f"- NEVER combine unrelated documentation topics just to force an unanswerable question.\n"
        f"- NEVER ask about a real documented feature.\n"
        f"- NEVER use version numbers (such as 0.168.3, v2.14.4, v1, v2) as a shortcut for negatives.\n"
        f"- Keep strictly under 20 words.\n"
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

    eligible_topics = extract_broad_topic_hints(eligible)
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

    seen_fw_signatures: list[tuple[str, frozenset[str]]] = []
    existing_other_fw_count = 0
    for c in existing_candidates:
        if c.get("suggested_qtype") != "unanswerable":
            continue
        cat = c.get("category")
        sig = _extract_framework_signature(str(c.get("question", "")))
        if cat == "other_framework" or (cat is None and sig is not None):
            existing_other_fw_count += 1
            if sig is not None:
                seen_fw_signatures.append(sig)

    other_fw_idx = (seed + existing_other_fw_count) % len(EXTERNAL_FRAMEWORK_TARGETS)
    for idx in range(unanswerable_count):
        mode = UNANSWERABLE_MODES[idx % len(UNANSWERABLE_MODES)]
        style = STYLES[idx % len(STYLES)]
        topic = eligible_topics[idx % len(eligible_topics)] if eligible_topics else "FastAPI and Pydantic"
        target_fw = None
        if mode == "other_framework":
            target_fw = EXTERNAL_FRAMEWORK_TARGETS[other_fw_idx % len(EXTERNAL_FRAMEWORK_TARGETS)]
            other_fw_idx += 1
        sys_p, usr_p = build_unanswerable_prompt(topic, mode, style, target_framework=target_fw)
        planned_jobs.append(
            {
                "qtype": "unanswerable",
                "unanswerable_category": mode,
                "gold_ids": [],
                "source_passage_text": None,
                "system_prompt": sys_p,
                "user_prompt": usr_p,
            }
        )

    corpus_text_lower = "\n".join(str(p.get("text", "")) for p in passages).lower()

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
            if job["qtype"] == "unanswerable":
                cat = str(job.get("unanswerable_category", ""))
                rej_reasons = check_unanswerable_gates(
                    question,
                    cat,
                    corpus_text_lower=corpus_text_lower,
                    seen_framework_signatures=seen_fw_signatures,
                )
            else:
                rej_reasons = check_hard_rejection(question)
            if rej_reasons:
                usage_stats["hard_rejected"] += 1
                usage_stats["hard_rejection_reasons"].append(
                    {
                        "qtype": job["qtype"],
                        "category": job.get("unanswerable_category"),
                        "reasons": rej_reasons,
                        "question": question,
                    }
                )
                continue

            if job["qtype"] == "unanswerable" and job.get("unanswerable_category") == "other_framework":
                sig = _extract_framework_signature(question)
                if sig is not None:
                    seen_fw_signatures.append(sig)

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
                record["category"] = job["unanswerable_category"]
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
