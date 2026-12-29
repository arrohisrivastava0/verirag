"""Automated LLM-judge triage for pending question candidates (writes data/triage.jsonl).

Never writes to data/questions.jsonl or overwrites data/candidates.jsonl.
Uses openai/gpt-oss-120b with reasoning_effort='medium', temperature=0, and JSON output.
Resumable per candidate_id, uses SQLiteLLMCache, respects Retry-After backoff,
and stops cleanly on Groq daily quota exhaustion with resume instructions.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import requests

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from draft_candidates import (  # noqa: E402
    EXTERNAL_FRAMEWORK_RE,
    FASTAPI_API_RE,
    FENCED_CODE_RE,
    KNOWN_REAL_IDENTIFIERS,
    MAX_QUESTION_WORDS,
    META_MENTION_PATTERNS,
    PYDANTIC_API_RE,
    SQLiteLLMCache,
    _extract_candidate_param_tokens,
    call_groq_chat,
    get_groq_api_key,
)
from verirag.data.overlap import bm25_search_top_k, compute_overlap_metrics, tokenize_words  # noqa: E402
from verirag.data.questions import load_corpus, load_questions  # noqa: E402

JUDGE_MODEL = "openai/gpt-oss-120b"
JUDGE_REASONING_EFFORT = "medium"
JUDGE_TEMPERATURE = 0.0
JUDGE_MAX_TOKENS = 2048
DEFAULT_CACHE_DB = Path("data/llm_cache.sqlite")
CONFIDENCE_THRESHOLD = 0.70
MAX_REWRITE_SHARED_RUN = 5
MAX_UNANSWERABLE_WORDS = 19  # strictly under 20 words
JACCARD_NEAR_DUP_THRESHOLD = 0.60
MAX_PER_API_OR_PARAM = 2

EXTENDED_KNOWN_IDENTIFIERS: frozenset[str] = KNOWN_REAL_IDENTIFIERS | frozenset(
    {
        "httpexception",
        "request",
        "response",
        "streamingresponse",
        "jsonresponse",
        "htmlresponse",
        "plaintextresponse",
        "redirectresponse",
        "fileresponse",
        "query",
        "path",
        "header",
        "cookie",
        "body",
        "form",
        "file",
        "uploadfile",
        "field",
        "annotated",
        "security",
        "httpbearer",
        "httpbasic",
        "oauth2passwordbearer",
        "oauth2passwordrequestform",
        "secretstr",
        "emailstr",
        "anyurl",
        "httpurl",
        "validate_call",
        "aftervalidator",
        "beforevalidator",
        "wrapvalidator",
        "plainvalidator",
        "aliasgenerator",
        "aliaspath",
        "aliaschoices",
        "computed_field",
        "privateattr",
        "discriminator",
        "tag",
        "skipvalidation",
        "strict",
        "json_schema_extra",
        "frozen",
        "populate_by_name",
        "extra",
        "forbid",
        "ignore",
        "allow",
        "str_strip_whitespace",
        "use_enum_values",
        "validate_assignment",
        "validate_default",
        "arbitrary_types_allowed",
        "from_attributes",
        "orm_mode",
        "schema_extra",
        "json_encoders",
        "lifespan",
        "websocket",
        "websocketdisconnect",
        "testclient",
        "corsmiddleware",
        "trustedhostmiddleware",
        "gzipmiddleware",
        "httpsredirectmiddleware",
        "wsgimiddleware",
        "staticfiles",
        "jinja2templates",
        "jsonable_encoder",
    }
)

GENERIC_LIBRARY_NAMES: frozenset[str] = frozenset({"fastapi", "pydantic"})
CAMEL_CASE_RE = re.compile(r"\b([A-Z][a-z]+[A-Z][a-zA-Z0-9]*)\b")
SNAKE_CASE_RE = re.compile(r"\b([a-z][a-z0-9]*(?:_[a-z0-9]+)+)\b")
BACKTICK_IDENT_RE = re.compile(r"`([a-zA-Z_][a-zA-Z0-9_]*)`")


class DailyQuotaExceededError(RuntimeError):
    """Raised when Groq daily token/request quota is reached."""


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load JSONL records if the file exists."""
    if not path.is_file():
        return []
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    """Append one JSONL record and flush immediately for crash-safe resumability."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()


def is_daily_quota_error(exc: Exception) -> bool:
    """Detect whether an exception indicates Groq daily quota exhaustion."""
    if isinstance(exc, DailyQuotaExceededError):
        return True
    if isinstance(exc, requests.HTTPError):
        resp = exc.response
        status = resp.status_code if resp is not None else None
        text_low = (resp.text if resp is not None else str(exc)).lower()
        if status == 429 and (
            "tokens per day" in text_low
            or "requests per day" in text_low
            or "daily" in text_low
            or "tpd" in text_low
            or "rpd" in text_low
        ):
            return True
        if status == 429 and resp is not None:
            raw_ra = resp.headers.get("Retry-After")
            try:
                if raw_ra is not None and float(raw_ra) > 120.0:
                    return True
            except ValueError:
                pass
    text = str(exc).lower()
    return "daily quota" in text or "tokens per day" in text or "requests per day" in text


def call_judge_with_backoff(
    caller: Callable[..., dict[str, Any]],
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float = JUDGE_TEMPERATURE,
    reasoning_effort: str | None = JUDGE_REASONING_EFFORT,
    max_tokens: int = JUDGE_MAX_TOKENS,
    max_retries: int = 5,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Call judge LLM with Retry-After backoff and clean DailyQuotaExceededError."""
    for attempt in range(max_retries + 1):
        try:
            return caller(
                api_key=api_key,
                model=model,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=temperature,
                reasoning_effort=reasoning_effort,
                max_tokens=max_tokens,
            )
        except requests.HTTPError as exc:
            if is_daily_quota_error(exc):
                raise DailyQuotaExceededError(str(exc)) from exc
            resp = exc.response
            status = resp.status_code if resp is not None else None
            if status == 429 and attempt < max_retries:
                raw_ra = resp.headers.get("Retry-After") if resp is not None else None
                try:
                    wait_s = float(raw_ra) if raw_ra is not None else min(60.0, 5.0 * (2**attempt))
                except ValueError:
                    wait_s = min(60.0, 5.0 * (2**attempt))
                if wait_s > 120.0:
                    raise DailyQuotaExceededError(str(exc)) from exc
                sleep_fn(max(1.0, wait_s + 0.5))
                continue
            raise
        except Exception as exc:
            if is_daily_quota_error(exc):
                raise DailyQuotaExceededError(str(exc)) from exc
            raise
    raise RuntimeError("Judge call retries exhausted unexpectedly.")


def parse_json_object(raw_text: str) -> dict[str, Any]:
    """Parse a JSON object from LLM text, stripping optional markdown code fences."""
    text = raw_text.strip()
    if not text:
        raise ValueError("Empty LLM response.")
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL | re.IGNORECASE)
    if fence_match:
        obj = json.loads(fence_match.group(1))
        if isinstance(obj, dict):
            return obj
    brace_match = re.search(r"\{.*\}", text, re.DOTALL)
    if brace_match:
        obj = json.loads(brace_match.group(0))
        if isinstance(obj, dict):
            return obj
    raise ValueError(f"Could not parse JSON object from judge output: {text[:160]!r}")


def _extract_prose_identifiers(passages: list[dict[str, Any]]) -> set[str]:
    """Collect identifiers that appear outside fenced code blocks across passages."""
    prose_idents: set[str] = set()
    for p in passages:
        prose = FENCED_CODE_RE.sub(" ", str(p.get("text", "")))
        for tok in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", prose):
            prose_idents.add(tok.lower())
    return prose_idents


def find_example_code_only_names(
    question: str,
    gold_passages: list[dict[str, Any]],
    corpus_prose_idents: set[str] | None = None,
) -> list[str]:
    """Identify code/example identifiers in question that appear ONLY inside gold fenced code."""
    if not gold_passages:
        return []
    gold_prose_parts: list[str] = []
    gold_code_parts: list[str] = []
    for p in gold_passages:
        text = str(p.get("text", ""))
        gold_prose_parts.append(FENCED_CODE_RE.sub(" ", text))
        gold_code_parts.extend(m.group(0) for m in FENCED_CODE_RE.finditer(text))
    gold_prose = "\n".join(gold_prose_parts)
    gold_code = "\n".join(gold_code_parts)
    if not gold_code:
        return []

    candidates: list[str] = []
    seen: set[str] = set()
    for pat in (BACKTICK_IDENT_RE, SNAKE_CASE_RE, CAMEL_CASE_RE):
        for m in pat.findall(question):
            low = m.lower()
            if low in EXTENDED_KNOWN_IDENTIFIERS or low in seen:
                continue
            seen.add(low)
            candidates.append(m)

    bad: list[str] = []
    for tok in candidates:
        low = tok.lower()
        in_gold_code = bool(re.search(rf"\b{re.escape(tok)}\b", gold_code))
        if not in_gold_code:
            continue
        in_gold_prose = bool(re.search(rf"\b{re.escape(tok)}\b", gold_prose))
        in_corpus_prose = corpus_prose_idents is not None and low in corpus_prose_idents
        if not in_gold_prose and not in_corpus_prose:
            bad.append(tok)
    return bad


def find_meta_mentions(question: str) -> list[str]:
    """Return any banned self-referential doc/example phrases found in question."""
    hits: list[str] = []
    for phrase, pat in META_MENTION_PATTERNS:
        if pat.search(question):
            hits.append(phrase)
    return hits


def word_set_jaccard(q1: str, q2: str) -> float:
    """Compute word-set Jaccard similarity between two questions."""
    s1 = set(tokenize_words(q1))
    s2 = set(tokenize_words(q2))
    if not s1 or not s2:
        return 0.0
    return len(s1 & s2) / len(s1 | s2)


def extract_api_param_keys(question: str) -> list[str]:
    """Extract normalized specific API/parameter identifiers for per-target cap checks."""
    keys: list[str] = []
    seen: set[str] = set()

    def _add(raw: str) -> None:
        low = raw.strip().lower()
        if not low or low in GENERIC_LIBRARY_NAMES or low in seen:
            return
        seen.add(low)
        keys.append(low)

    for tok in _extract_candidate_param_tokens(question):
        _add(tok)
    for pat in (FASTAPI_API_RE, PYDANTIC_API_RE, EXTERNAL_FRAMEWORK_RE, BACKTICK_IDENT_RE):
        for m in pat.findall(question):
            _add(m)
    return keys


def infer_source_label(passage_ids: list[str], corpus_by_id: dict[str, dict[str, Any]], question: str) -> str:
    """Determine source ('fastapi', 'pydantic', 'mixed', or 'unknown') for reporting & stratification."""
    sources = {
        str(corpus_by_id[pid].get("source", "")).strip()
        for pid in passage_ids
        if pid in corpus_by_id and corpus_by_id[pid].get("source")
    }
    if not sources:
        has_fa = bool(re.search(r"\bfastapi\b", question, re.IGNORECASE) or FASTAPI_API_RE.search(question))
        has_py = bool(re.search(r"\bpydantic\b", question, re.IGNORECASE) or PYDANTIC_API_RE.search(question))
        if has_fa and has_py:
            return "mixed"
        if has_fa:
            return "fastapi"
        if has_py:
            return "pydantic"
        return "unknown"
    if len(sources) == 1:
        return next(iter(sources))
    return "mixed"


def build_answerable_judge_prompt(
    candidate: dict[str, Any],
    candidate_passages: list[dict[str, Any]],
    suggested_gold_ids: list[str],
) -> tuple[str, str]:
    """Build system and user prompts for answerable candidate evaluation."""
    suggested_set = set(suggested_gold_ids)
    passage_blocks = []
    for p in candidate_passages:
        tag = " [SUGGESTED_GOLD]" if p["id"] in suggested_set else ""
        passage_blocks.append(
            f"--- PASSAGE {p['id']}{tag} (title: {p.get('title', '')}) ---\n{p.get('text', '')}"
        )
    passages_str = "\n\n".join(passage_blocks)
    system_prompt = (
        "You are a strict RAG evaluation curator for FastAPI and Pydantic technical documentation. "
        "Evaluate the candidate question ONLY against the provided passages. Return valid JSON ONLY."
    )
    user_prompt = (
        f"Candidate ID: {candidate['candidate_id']}\n"
        f"Candidate question: {candidate['question']}\n"
        f"Suggested gold IDs: {json.dumps(suggested_gold_ids)}\n\n"
        f"Passages (suggested gold plus top 8 BM25 hits):\n{passages_str}\n\n"
        "Respond with a single JSON object with keys:\n"
        '- "understandable_without_passage": boolean (true if self-contained without seeing any passage)\n'
        '- "names_library_or_feature": boolean (true if it explicitly names FastAPI, Pydantic, or the technical feature)\n'
        '- "passage_assessments": object mapping every passage_id shown above to "full", "partial", or "none" '
        '(use "full" ONLY if that passage alone explicitly and completely answers the question)\n'
        '- "rewritten_question": string (rewrite the question in different wording keeping the library\'s technical '
        'terms, max 25 words; return original question if no rewrite is needed)\n'
        '- "confidence": number between 0.0 and 1.0\n'
        '- "reason": short explanation string\n'
    )
    return system_prompt, user_prompt


def build_unanswerable_judge_prompt(
    candidate: dict[str, Any],
    top_passages: list[dict[str, Any]],
) -> tuple[str, str]:
    """Build system and user prompts for unanswerable candidate verification."""
    passage_blocks = [
        f"--- PASSAGE {p['id']} (title: {p.get('title', '')}) ---\n{p.get('text', '')}"
        for p in top_passages
    ]
    passages_str = "\n\n".join(passage_blocks)
    system_prompt = (
        "You are a strict RAG evaluation curator checking whether a candidate question is genuinely "
        "UNANSWERABLE from FastAPI and Pydantic documentation passages. Return valid JSON ONLY."
    )
    user_prompt = (
        f"Candidate ID: {candidate['candidate_id']}\n"
        f"Candidate question: {candidate['question']}\n\n"
        f"Top 10 BM25 passages:\n{passages_str}\n\n"
        "Respond with a single JSON object with keys:\n"
        '- "answers_any": boolean (true if ANY passage above answers the question fully OR partially)\n'
        '- "answering_passages": object mapping passage_id to "full" or "partial" for any passage that answers\n'
        '- "is_natural": boolean (true if the question is natural, coherent, and non-trivial)\n'
        '- "confidence": number between 0.0 and 1.0\n'
        '- "reason": short explanation string\n'
    )
    return system_prompt, user_prompt


def build_unanswerable_shorten_prompt(
    candidate: dict[str, Any],
    top_passages: list[dict[str, Any]],
) -> tuple[str, str]:
    """Ask judge once for a shorter (<20 words) version keeping the same missing thing."""
    passage_blocks = [
        f"--- PASSAGE {p['id']} (title: {p.get('title', '')}) ---\n{p.get('text', '')}"
        for p in top_passages
    ]
    passages_str = "\n\n".join(passage_blocks)
    system_prompt = (
        "You are a strict RAG evaluation curator for FastAPI and Pydantic technical documentation. "
        "Rewrite the over-long unanswerable question to be concise (strictly under 20 words) while keeping "
        "the exact same single missing parameter, feature, or behavior. Return valid JSON ONLY."
    )
    user_prompt = (
        f"Candidate ID: {candidate['candidate_id']}\n"
        f"Original question ({len(str(candidate['question']).split())} words): {candidate['question']}\n\n"
        f"Top 10 BM25 passages:\n{passages_str}\n\n"
        "Respond with a single JSON object with keys:\n"
        '- "shorter_question": string (concise natural question STRICTLY UNDER 20 words preserving the exact same single missing concept/identifier)\n'
        '- "answers_any": boolean (true if ANY passage above answers the shorter question fully OR partially)\n'
        '- "answering_passages": object mapping passage_id to "full" or "partial" for any passage that answers\n'
        '- "is_natural": boolean (true if the shorter question is natural and coherent)\n'
        '- "confidence": number between 0.0 and 1.0\n'
        '- "reason": short explanation string\n'
    )
    return system_prompt, user_prompt


def evaluate_answerable_decision(
    candidate: dict[str, Any],
    judge_obj: dict[str, Any],
    corpus_by_id: dict[str, dict[str, Any]],
    corpus_prose_idents: set[str],
    orig_draft_question: str | None = None,
) -> dict[str, Any]:
    """Apply judge assessments + deterministic post-checks to produce answerable triage fields."""
    orig_q = (orig_draft_question if orig_draft_question is not None else str(candidate["question"])).strip()
    eval_q = str(candidate["question"]).strip()
    suggested_gold_ids = [str(x) for x in candidate.get("suggested_gold_ids", [])]
    assessments_raw = judge_obj.get("passage_assessments") or {}
    assessments: dict[str, str] = {
        str(k): str(v).strip().lower()
        for k, v in assessments_raw.items()
        if str(k) in corpus_by_id
    }

    # Order auto_gold_ids with suggested IDs first, then any BM25 full matches.
    auto_gold_ids: list[str] = []
    for pid in suggested_gold_ids:
        if assessments.get(pid) == "full" and pid not in auto_gold_ids:
            auto_gold_ids.append(pid)
    for pid, label in assessments.items():
        if label == "full" and pid not in auto_gold_ids:
            auto_gold_ids.append(pid)

    suggested_set = set(suggested_gold_ids)
    extra_gold_ids = [pid for pid in auto_gold_ids if pid not in suggested_set]
    missing_suggested = [pid for pid in suggested_gold_ids if pid not in set(auto_gold_ids)]

    confidence = float(judge_obj.get("confidence", 0.0))
    understandable = bool(judge_obj.get("understandable_without_passage", False))
    names_feature = bool(judge_obj.get("names_library_or_feature", False))
    rewrite_raw = str(judge_obj.get("rewritten_question") or "").strip()
    judge_reason = str(judge_obj.get("reason") or "").strip()

    final_q = rewrite_raw if rewrite_raw else eval_q
    is_edited = final_q.lower() != orig_q.lower()

    rejection_reasons: list[str] = []
    uncertain_reasons: list[str] = []

    if not auto_gold_ids:
        if confidence < CONFIDENCE_THRESHOLD:
            uncertain_reasons.append("low_confidence_no_full_passage")
        else:
            rejection_reasons.append("no_fully_answering_passage")

    if not understandable:
        rejection_reasons.append("not_understandable_without_passage")
    if not names_feature:
        rejection_reasons.append("missing_library_or_feature")

    gold_passages = [corpus_by_id[pid] for pid in auto_gold_ids if pid in corpus_by_id]
    check_passages = gold_passages or [corpus_by_id[pid] for pid in suggested_gold_ids if pid in corpus_by_id]
    gold_texts = [str(p.get("text", "")) for p in check_passages]

    # Post-checks on final wording
    if len(final_q.split()) > MAX_QUESTION_WORDS:
        rejection_reasons.append(f"over_{MAX_QUESTION_WORDS}_words")
    for meta in find_meta_mentions(final_q):
        rejection_reasons.append(f"meta_mention:{meta}")
    for ex_tok in find_example_code_only_names(final_q, check_passages, corpus_prose_idents):
        rejection_reasons.append(f"example_code_only:{ex_tok}")
    if rewrite_raw and gold_texts:
        overlap = compute_overlap_metrics(rewrite_raw, gold_texts)
        if overlap["longest_shared_run"] >= MAX_REWRITE_SHARED_RUN:
            rejection_reasons.append(f"rewrite_shared_run_{overlap['longest_shared_run']}")

    # Uncertainty checks: only when confidence < 0.7 OR suggested gold not rated 'full'
    if confidence < CONFIDENCE_THRESHOLD:
        uncertain_reasons.append(f"low_confidence:{confidence:.2f}")
    if suggested_gold_ids and auto_gold_ids and missing_suggested:
        uncertain_reasons.append("suggested_gold_not_full")
    elif suggested_gold_ids and not auto_gold_ids and any(assessments.get(p) == "partial" for p in suggested_gold_ids):
        if confidence < CONFIDENCE_THRESHOLD:
            uncertain_reasons.append("suggested_gold_only_partial")

    # Determine final decision
    if rejection_reasons:
        auto_decision = "reject"
        auto_reason = "; ".join(rejection_reasons)
    elif uncertain_reasons:
        auto_decision = "uncertain"
        auto_reason = "; ".join(uncertain_reasons)
    elif is_edited:
        auto_decision = "edit_accept"
        auto_reason = judge_reason or "Accepted with rewrite"
    else:
        auto_decision = "accept"
        auto_reason = judge_reason or "Accepted as written"

    return {
        "question": final_q,
        "rewritten_question": (rewrite_raw or (final_q if is_edited else None)),
        "auto_decision": auto_decision,
        "auto_reason": auto_reason,
        "rejection_reasons": rejection_reasons,
        "auto_gold_ids": auto_gold_ids,
        "extra_gold_ids": extra_gold_ids,
        "confidence": confidence,
    }


def evaluate_unanswerable_decision(
    candidate: dict[str, Any],
    judge_obj: dict[str, Any],
    corpus_text_lower: str,
    accepted_questions: list[str],
    api_param_counts: Counter[str],
    orig_draft_question: str | None = None,
) -> dict[str, Any]:
    """Apply judge output + corpus/duplicate/cap gates to unanswerable candidates."""
    orig_q = (orig_draft_question if orig_draft_question is not None else str(candidate["question"])).strip()
    q = str(candidate["question"]).strip()
    is_edited = q.lower() != orig_q.lower()
    confidence = float(judge_obj.get("confidence", 0.0))
    answers_any = bool(judge_obj.get("answers_any", True))
    answering_map = judge_obj.get("answering_passages") or {}
    is_natural = bool(judge_obj.get("is_natural", False))
    judge_reason = str(judge_obj.get("reason") or "").strip()

    rejection_reasons: list[str] = []
    uncertain_reasons: list[str] = []

    if answers_any or any(str(v).lower() in ("full", "partial") for v in answering_map.values()):
        rejection_reasons.append("answered_by_corpus_passage")
    if not is_natural:
        rejection_reasons.append("unnatural_phrasing")
    if len(q.split()) > MAX_UNANSWERABLE_WORDS:
        rejection_reasons.append("not_under_20_words")
    for meta in find_meta_mentions(q):
        rejection_reasons.append(f"meta_mention:{meta}")

    category = candidate.get("category")
    check_invented_params = category == "invented_parameter" or (
        category is None
        and not EXTERNAL_FRAMEWORK_RE.search(q)
        and not (FASTAPI_API_RE.search(q) and PYDANTIC_API_RE.search(q))
    )
    if check_invented_params:
        param_tokens = _extract_candidate_param_tokens(q)
        for tok in param_tokens:
            if re.search(rf"\b{re.escape(tok)}\b", corpus_text_lower):
                rejection_reasons.append(f"identifier_in_corpus:{tok}")

    for prev_q in accepted_questions:
        jac = word_set_jaccard(q, prev_q)
        if jac > JACCARD_NEAR_DUP_THRESHOLD:
            rejection_reasons.append(f"near_duplicate_jaccard:{jac:.2f}")
            break

    api_keys = extract_api_param_keys(q)
    for k in api_keys:
        if api_param_counts[k] >= MAX_PER_API_OR_PARAM:
            rejection_reasons.append(f"api_param_cap_reached:{k}")

    if confidence < CONFIDENCE_THRESHOLD:
        uncertain_reasons.append(f"low_confidence:{confidence:.2f}")

    if rejection_reasons:
        auto_decision = "reject"
        auto_reason = "; ".join(rejection_reasons)
    elif uncertain_reasons:
        auto_decision = "uncertain"
        auto_reason = "; ".join(uncertain_reasons)
    elif is_edited:
        auto_decision = "edit_accept"
        auto_reason = judge_reason or "Verified shorter unanswerable"
    else:
        auto_decision = "accept"
        auto_reason = judge_reason or "Verified unanswerable"

    return {
        "question": q,
        "rewritten_question": q if is_edited else None,
        "auto_decision": auto_decision,
        "auto_reason": auto_reason,
        "rejection_reasons": rejection_reasons,
        "auto_gold_ids": [],
        "extra_gold_ids": [],
        "confidence": confidence,
    }


def _collect_existing_unanswerable_state(
    existing_questions: list[dict[str, Any]],
    existing_triage: list[dict[str, Any]],
) -> tuple[list[str], Counter[str]]:
    """Seed near-duplicate list and per-API/param counts from existing accepted records."""
    accepted_questions: list[str] = []
    api_param_counts: Counter[str] = Counter()

    for rec in existing_questions:
        q = str(rec.get("question", "")).strip()
        if not q:
            continue
        accepted_questions.append(q)
        if rec.get("qtype") == "unanswerable":
            for k in extract_api_param_keys(q):
                api_param_counts[k] += 1

    for trec in existing_triage:
        if trec.get("auto_decision") in ("accept", "edit_accept"):
            q = str(trec.get("question", "")).strip()
            if q:
                accepted_questions.append(q)
                if trec.get("qtype") == "unanswerable":
                    for k in extract_api_param_keys(q):
                        api_param_counts[k] += 1

    return accepted_questions, api_param_counts


def _execute_cached_judge(
    cache: SQLiteLLMCache,
    caller: Callable[..., dict[str, Any]],
    api_key: str,
    env_path: Path,
    model: str,
    temperature: float,
    reasoning_effort: str | None,
    max_tokens: int,
    sys_p: str,
    usr_p: str,
    stats: dict[str, Any],
    llm_fn: Callable[..., dict[str, Any]] | None,
    sleep_fn: Callable[[float], None],
) -> tuple[dict[str, Any], bool, str]:
    """Run judge call with SQLite cache lookup and Retry-After backoff."""
    ckey = cache.make_key(
        model,
        temperature,
        sys_p,
        usr_p,
        reasoning_effort=reasoning_effort,
        max_tokens=max_tokens,
    )
    cached = cache.get(ckey)
    if cached is not None:
        stats["cache_hits"] += 1
        res = cached
        cache_hit = True
    else:
        if not api_key and llm_fn is None:
            api_key = get_groq_api_key(env_path)
        res = call_judge_with_backoff(
            caller=caller,
            api_key=api_key,
            model=model,
            system_prompt=sys_p,
            user_prompt=usr_p,
            temperature=temperature,
            reasoning_effort=reasoning_effort,
            max_tokens=max_tokens,
            sleep_fn=sleep_fn,
        )
        cache.put(
            cache_key=ckey,
            model=model,
            system_prompt=sys_p,
            user_prompt=usr_p,
            response_text=res["response_text"],
            prompt_tokens=res.get("prompt_tokens", 0),
            completion_tokens=res.get("completion_tokens", 0),
            total_tokens=res.get("total_tokens", 0),
            reasoning_tokens=res.get("reasoning_tokens", 0),
        )
        stats["live_calls"] += 1
        cache_hit = False

    stats["prompt_tokens"] += int(res.get("prompt_tokens", 0))
    stats["completion_tokens"] += int(res.get("completion_tokens", 0))
    stats["reasoning_tokens"] += int(res.get("reasoning_tokens", 0))
    stats["total_tokens"] += int(res.get("total_tokens", 0))
    return res, cache_hit, api_key


def run_auto_triage(
    candidates_path: Path = Path("data/candidates.jsonl"),
    triage_path: Path = Path("data/triage.jsonl"),
    corpus_path: Path = Path("data/corpus.jsonl"),
    questions_path: Path = Path("data/questions.jsonl"),
    cache_db_path: Path = DEFAULT_CACHE_DB,
    env_path: Path = Path(".env"),
    model: str = JUDGE_MODEL,
    reasoning_effort: str | None = JUDGE_REASONING_EFFORT,
    temperature: float = JUDGE_TEMPERATURE,
    max_tokens: int = JUDGE_MAX_TOKENS,
    limit: int | None = None,
    qtype_filter: str | None = None,
    llm_fn: Callable[..., dict[str, Any]] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Triage all pending candidates in candidates_path into triage_path."""
    passages, corpus_by_id = load_corpus(corpus_path)
    candidates = load_jsonl(candidates_path)
    existing_triage = load_jsonl(triage_path)
    existing_questions = load_questions(questions_path)

    done_ids = {str(r.get("candidate_id")) for r in existing_triage if r.get("candidate_id")}
    pending = [
        c
        for c in candidates
        if c.get("status") == "pending"
        and str(c.get("candidate_id")) not in done_ids
        and (qtype_filter is None or str(c.get("suggested_qtype", "")) == qtype_filter)
    ]
    if limit is not None:
        pending = pending[:limit]

    accepted_questions, api_param_counts = _collect_existing_unanswerable_state(
        existing_questions, existing_triage
    )
    corpus_text_lower = "\n".join(str(p.get("text", "")) for p in passages).lower()
    corpus_prose_idents = _extract_prose_identifiers(passages)

    cache = SQLiteLLMCache(cache_db_path)
    caller = llm_fn or call_groq_chat
    api_key = ""

    stats: dict[str, Any] = {
        "processed": 0,
        "skipped_existing": len(done_ids),
        "decisions": Counter(),
        "stopped_on_quota": False,
        "cache_hits": 0,
        "live_calls": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "reasoning_tokens": 0,
        "total_tokens": 0,
        "resume_command": f"python scripts/auto_triage.py --candidates {candidates_path} --triage {triage_path}",
    }

    try:
        for cand in pending:
            cid = str(cand["candidate_id"])
            orig_q = str(cand["question"]).strip()
            qtype = str(cand.get("suggested_qtype", "single"))
            suggested_gold = [str(x) for x in cand.get("suggested_gold_ids", [])]
            call_records: list[tuple[dict[str, Any], bool]] = []

            if qtype == "unanswerable":
                top10 = bm25_search_top_k(orig_q, passages, k=10, include_text_top_n=10)
                top10_full = [corpus_by_id[h["id"]] for h in top10 if h["id"] in corpus_by_id]
                sys_p, usr_p = build_unanswerable_judge_prompt(cand, top10_full)
                cand_passages = []
            else:
                bm25_top8 = bm25_search_top_k(orig_q, passages, k=8, include_text_top_n=8)
                seen_pids: set[str] = set()
                cand_passages = []
                for pid in suggested_gold + [h["id"] for h in bm25_top8]:
                    if pid in corpus_by_id and pid not in seen_pids:
                        seen_pids.add(pid)
                        cand_passages.append(corpus_by_id[pid])
                top10_full = []
                sys_p, usr_p = build_answerable_judge_prompt(cand, cand_passages, suggested_gold)

            try:
                res1, hit1, api_key = _execute_cached_judge(
                    cache, caller, api_key, env_path, model, temperature,
                    reasoning_effort, max_tokens, sys_p, usr_p, stats, llm_fn, sleep_fn,
                )
            except DailyQuotaExceededError:
                stats["stopped_on_quota"] = True
                print(
                    f"Daily Groq quota reached after triaging {stats['processed']} new candidate(s). "
                    f"Progress saved to {triage_path}. Resume with:\n  {stats['resume_command']}"
                )
                break
            call_records.append((res1, hit1))

            try:
                judge_obj = parse_json_object(str(res1.get("response_text", "")))
                parse_err = None
            except ValueError as exc:
                judge_obj = {}
                parse_err = str(exc)

            followup_judge_obj: dict[str, Any] | None = None

            if parse_err is not None:
                outcome = {
                    "question": orig_q,
                    "rewritten_question": None,
                    "auto_decision": "uncertain",
                    "auto_reason": f"judge_json_parse_error: {parse_err}",
                    "rejection_reasons": [],
                    "auto_gold_ids": [],
                    "extra_gold_ids": [],
                    "confidence": 0.0,
                }
            elif qtype == "unanswerable":
                answering_map = judge_obj.get("answering_passages") or {}
                answered = bool(judge_obj.get("answers_any", True)) or any(
                    str(v).lower() in ("full", "partial") for v in answering_map.values()
                )
                if len(orig_q.split()) > MAX_UNANSWERABLE_WORDS and not answered:
                    sys_s, usr_s = build_unanswerable_shorten_prompt(cand, top10_full)
                    try:
                        res2, hit2, api_key = _execute_cached_judge(
                            cache, caller, api_key, env_path, model, temperature,
                            reasoning_effort, max_tokens, sys_s, usr_s, stats, llm_fn, sleep_fn,
                        )
                    except DailyQuotaExceededError:
                        stats["stopped_on_quota"] = True
                        print(
                            f"Daily Groq quota reached after triaging {stats['processed']} new candidate(s). "
                            f"Progress saved to {triage_path}. Resume with:\n  {stats['resume_command']}"
                        )
                        break
                    call_records.append((res2, hit2))
                    try:
                        judge_obj_2 = parse_json_object(str(res2.get("response_text", "")))
                        followup_judge_obj = judge_obj_2
                        shorter_q = str(judge_obj_2.get("shorter_question") or "").strip()
                        cand_short = {**cand, "question": shorter_q or orig_q}
                        outcome = evaluate_unanswerable_decision(
                            cand_short,
                            judge_obj_2,
                            corpus_text_lower,
                            accepted_questions,
                            api_param_counts,
                            orig_draft_question=orig_q,
                        )
                    except ValueError as exc2:
                        outcome = {
                            "question": orig_q,
                            "rewritten_question": None,
                            "auto_decision": "uncertain",
                            "auto_reason": f"judge_shorten_json_parse_error: {exc2}",
                            "rejection_reasons": [],
                            "auto_gold_ids": [],
                            "extra_gold_ids": [],
                            "confidence": 0.0,
                        }
                else:
                    outcome = evaluate_unanswerable_decision(
                        cand, judge_obj, corpus_text_lower, accepted_questions, api_param_counts
                    )
            else:
                eval_cand = cand
                eval_judge = judge_obj
                if not bool(judge_obj.get("understandable_without_passage", False)):
                    rewrite_1 = str(judge_obj.get("rewritten_question") or "").strip()
                    if rewrite_1 and rewrite_1.lower() != orig_q.lower():
                        sys_r, usr_r = build_answerable_judge_prompt(
                            {**cand, "question": rewrite_1}, cand_passages, suggested_gold
                        )
                        try:
                            res2, hit2, api_key = _execute_cached_judge(
                                cache, caller, api_key, env_path, model, temperature,
                                reasoning_effort, max_tokens, sys_r, usr_r, stats, llm_fn, sleep_fn,
                            )
                        except DailyQuotaExceededError:
                            stats["stopped_on_quota"] = True
                            print(
                                f"Daily Groq quota reached after triaging {stats['processed']} new candidate(s). "
                                f"Progress saved to {triage_path}. Resume with:\n  {stats['resume_command']}"
                            )
                            break
                        call_records.append((res2, hit2))
                        try:
                            judge_obj_2 = parse_json_object(str(res2.get("response_text", "")))
                            followup_judge_obj = judge_obj_2
                            eval_cand = {**cand, "question": rewrite_1}
                            eval_judge = judge_obj_2
                        except ValueError as exc2:
                            outcome = {
                                "question": rewrite_1,
                                "rewritten_question": rewrite_1,
                                "auto_decision": "uncertain",
                                "auto_reason": f"judge_rewrite_recheck_parse_error: {exc2}",
                                "rejection_reasons": [],
                                "auto_gold_ids": [],
                                "extra_gold_ids": [],
                                "confidence": 0.0,
                            }
                            eval_judge = None
                if eval_judge is not None:
                    outcome = evaluate_answerable_decision(
                        eval_cand,
                        eval_judge,
                        corpus_by_id,
                        corpus_prose_idents,
                        orig_draft_question=orig_q,
                    )

            if outcome["auto_decision"] in ("accept", "edit_accept"):
                accepted_questions.append(outcome["question"])
                if qtype == "unanswerable":
                    for k in extract_api_param_keys(outcome["question"]):
                        api_param_counts[k] += 1

            gold_for_source = outcome["auto_gold_ids"] or suggested_gold
            triage_record: dict[str, Any] = {
                "candidate_id": cid,
                "draft_question": orig_q,
                "question": outcome["question"],
                "rewritten_question": outcome["rewritten_question"],
                "qtype": qtype,
                "suggested_qtype": qtype,
                "suggested_gold_ids": suggested_gold,
                "auto_gold_ids": outcome["auto_gold_ids"],
                "extra_gold_ids": outcome.get("extra_gold_ids", []),
                "auto_decision": outcome["auto_decision"],
                "auto_reason": outcome["auto_reason"],
                "rejection_reasons": outcome["rejection_reasons"],
                "confidence": outcome["confidence"],
                "source": infer_source_label(gold_for_source, corpus_by_id, outcome["question"]),
                "category": cand.get("category"),
                "judge_model": model,
                "judge_output": followup_judge_obj if followup_judge_obj is not None else judge_obj,
                "token_usage": {
                    "prompt_tokens": sum(int(r.get("prompt_tokens", 0)) for r, _ in call_records),
                    "completion_tokens": sum(int(r.get("completion_tokens", 0)) for r, _ in call_records),
                    "reasoning_tokens": sum(int(r.get("reasoning_tokens", 0)) for r, _ in call_records),
                    "total_tokens": sum(int(r.get("total_tokens", 0)) for r, _ in call_records),
                    "cache_hit": all(hit for _, hit in call_records) if call_records else False,
                    "calls": len(call_records),
                },
                "triaged_at": datetime.now(timezone.utc).isoformat(),
            }
            append_jsonl(triage_path, triage_record)
            stats["processed"] += 1
            stats["decisions"][outcome["auto_decision"]] += 1
    finally:
        cache.close()

    stats["decisions"] = dict(stats["decisions"])
    return stats


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Auto-triage pending candidates into data/triage.jsonl.")
    parser.add_argument("--candidates", type=Path, default=Path("data/candidates.jsonl"))
    parser.add_argument("--triage", type=Path, default=Path("data/triage.jsonl"))
    parser.add_argument("--corpus", type=Path, default=Path("data/corpus.jsonl"))
    parser.add_argument("--questions", type=Path, default=Path("data/questions.jsonl"))
    parser.add_argument("--cache-db", type=Path, default=DEFAULT_CACHE_DB)
    parser.add_argument("--env", type=Path, default=Path(".env"))
    parser.add_argument("--model", default=JUDGE_MODEL)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--qtype", default=None, help="Optional suggested_qtype filter (e.g. unanswerable).")
    args = parser.parse_args(argv)

    summary = run_auto_triage(
        candidates_path=args.candidates,
        triage_path=args.triage,
        corpus_path=args.corpus,
        questions_path=args.questions,
        cache_db_path=args.cache_db,
        env_path=args.env,
        model=args.model,
        limit=args.limit,
        qtype_filter=args.qtype,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
