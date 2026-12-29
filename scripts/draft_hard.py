"""Draft hard multi-passage and FastAPI-vs-Pydantic mix-up candidates into triage JSONL.

Do NOT run without explicit intent; respects the 200-call confirmation gate,
caches all LLM calls in SQLiteLLMCache, and stops cleanly on daily quota limits.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from auto_triage import (  # noqa: E402
    CONFIDENCE_THRESHOLD,
    DEFAULT_CACHE_DB,
    JUDGE_MAX_TOKENS,
    JUDGE_MODEL,
    JUDGE_REASONING_EFFORT,
    JUDGE_TEMPERATURE,
    DailyQuotaExceededError,
    _collect_existing_unanswerable_state,
    append_jsonl,
    build_unanswerable_judge_prompt,
    call_judge_with_backoff,
    evaluate_unanswerable_decision,
    extract_api_param_keys,
    find_meta_mentions,
    infer_source_label,
    load_jsonl,
    parse_json_object,
)
from draft_candidates import (  # noqa: E402
    DEFAULT_MAX_TOKENS,
    DEFAULT_MODEL,
    DEFAULT_REASONING_EFFORT,
    EXCLUDED_TOPIC_WORDS,
    FASTAPI_API_RE,
    MAX_CALLS_WITHOUT_CONFIRM,
    MAX_QUESTION_WORDS,
    PYDANTIC_API_RE,
    SQLiteLLMCache,
    _clean_generated_question,
    call_groq_chat,
    get_groq_api_key,
)
from verirag.data.overlap import bm25_search_top_k  # noqa: E402
from verirag.data.questions import load_corpus, load_questions  # noqa: E402

DEFAULT_MULTI_COUNT = 40
DEFAULT_MIXUP_COUNT = 25

MIXUP_SEED_TOPICS: tuple[tuple[str, str], ...] = (
    ("FastAPI Depends / APIRouter", "Pydantic ConfigDict / model_config"),
    ("FastAPI Query / Header / Cookie", "Pydantic field_validator / model_validator"),
    ("FastAPI HTTPException / status_code", "Pydantic ValidationError / TypeAdapter"),
    ("FastAPI BackgroundTasks / Middleware", "Pydantic model_dump / model_validate"),
    ("FastAPI response_model / response_class", "Pydantic Field / computed_field"),
)


def _next_hard_id(existing_triage: list[dict[str, Any]], start_offset: int = 0) -> str:
    used = {str(r.get("candidate_id", "")) for r in existing_triage}
    idx = len(existing_triage) + 1 + start_offset
    while f"hard_{idx:04d}" in used:
        idx += 1
    return f"hard_{idx:04d}"


def select_same_page_passage_pairs(
    passages: list[dict[str, Any]],
    count: int = DEFAULT_MULTI_COUNT,
    seed: int = 42,
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Select pairs of passages from the same doc page with distinct sections."""
    if count <= 0:
        return []

    by_page: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in passages:
        text = str(p.get("text", "")).strip()
        if len(text.split()) < 25 or p.get("short"):
            continue
        title = str(p.get("title", "")).strip()
        words = set(title.lower().split())
        if words & EXCLUDED_TOPIC_WORDS:
            continue
        page = str(p["id"]).split("::", 1)[0]
        by_page[page].append(p)

    page_pairs: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = {}
    rng = random.Random(seed)
    for page, plist in sorted(by_page.items()):
        if len(plist) < 2:
            continue
        pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
        for i in range(len(plist)):
            for j in range(i + 1, len(plist)):
                pa, pb = plist[i], plist[j]
                if pa.get("title") == pb.get("title"):
                    continue
                ca, cb = pa.get("cluster_id"), pb.get("cluster_id")
                if ca is not None and ca == cb:
                    continue
                pairs.append((pa, pb))
        if pairs:
            rng.shuffle(pairs)
            page_pairs[page] = pairs

    # Round-robin across pages so pairs span diverse documentation pages.
    selected: list[tuple[dict[str, Any], dict[str, Any]]] = []
    pages = sorted(page_pairs.keys())
    rng.shuffle(pages)
    offsets = {page: 0 for page in pages}
    while len(selected) < count:
        progressed = False
        for page in pages:
            idx = offsets[page]
            if idx < len(page_pairs[page]):
                selected.append(page_pairs[page][idx])
                offsets[page] = idx + 1
                progressed = True
                if len(selected) >= count:
                    break
        if not progressed:
            break
    return selected


def build_multi_draft_prompt(pa: dict[str, Any], pb: dict[str, Any]) -> tuple[str, str]:
    """Build 20b drafting prompt for a question requiring BOTH same-page sections."""
    system_prompt = (
        "You create challenging multi-passage technical evaluation questions for FastAPI/Pydantic docs. "
        "Output ONLY a single plain-text question ending with '?'."
    )
    user_prompt = (
        f"Section A ({pa['id']} | {pa.get('title', '')}):\n{pa['text']}\n\n"
        f"Section B ({pb['id']} | {pb.get('title', '')}):\n{pb['text']}\n\n"
        "Write ONE self-contained question (max 25 words) naming the library/feature that genuinely "
        "requires combining facts from BOTH Section A AND Section B. Neither section alone should answer it. "
        "Do NOT mention 'the passage', 'Section A/B', 'the docs', or toy example variable names."
    )
    return system_prompt, user_prompt


def build_multi_single_judge_prompt(question: str, passage: dict[str, Any], label: str) -> tuple[str, str]:
    """Build 120b judge prompt testing whether ONE passage alone answers the question."""
    system_prompt = (
        "You are a strict RAG judge checking whether a SINGLE passage is sufficient to answer a question. "
        "Return valid JSON ONLY."
    )
    user_prompt = (
        f"Question: {question}\n\n"
        f"Passage {label} ({passage['id']} | {passage.get('title', '')}):\n{passage['text']}\n\n"
        "Does this single passage ALONE explicitly and completely answer the question?\n"
        "Respond with JSON:\n"
        '- "answers": "full" | "partial" | "none"\n'
        '- "confidence": number 0.0..1.0\n'
        '- "reason": short explanation\n'
    )
    return system_prompt, user_prompt


def build_multi_both_judge_prompt(
    question: str, pa: dict[str, Any], pb: dict[str, Any]
) -> tuple[str, str]:
    """Build 120b judge prompt testing whether BOTH passages together answer the question."""
    system_prompt = (
        "You are a strict RAG judge checking whether TWO passages together completely answer a question "
        "and whether the question is self-contained. Return valid JSON ONLY."
    )
    user_prompt = (
        f"Question: {question}\n\n"
        f"Passage A ({pa['id']} | {pa.get('title', '')}):\n{pa['text']}\n\n"
        f"Passage B ({pb['id']} | {pb.get('title', '')}):\n{pb['text']}\n\n"
        "When combining Passage A and Passage B together, do they explicitly and completely answer the question?\n"
        "Respond with JSON:\n"
        '- "answers": "full" | "partial" | "none"\n'
        '- "understandable_without_passage": boolean\n'
        '- "names_library_or_feature": boolean\n'
        '- "confidence": number 0.0..1.0\n'
        '- "reason": short explanation\n'
    )
    return system_prompt, user_prompt


def build_mixup_draft_prompt(fastapi_hint: str, pydantic_hint: str, idx: int) -> tuple[str, str]:
    """Build 20b prompt for drafting a FastAPI-vs-Pydantic mix-up unanswerable question."""
    direction = (
        "attribute a Pydantic behavior/setting directly to FastAPI"
        if idx % 2 == 0
        else "attribute a FastAPI HTTP/routing/dependency behavior directly to Pydantic"
    )
    system_prompt = (
        "You write concise, plausible but UNANSWERABLE technical documentation questions for RAG abstention testing. "
        "Output ONLY one question (< 20 words) ending with '?'."
    )
    user_prompt = (
        f"Write ONE natural question (< 20 words) that tries to {direction} in a way NOT supported by the docs.\n"
        f"Relevant FastAPI area: {fastapi_hint}\n"
        f"Relevant Pydantic area: {pydantic_hint}\n"
        "Must explicitly reference at least one FastAPI API and one Pydantic API (e.g. Depends/APIRouter vs BaseModel/ConfigDict)."
    )
    return system_prompt, user_prompt


def _cached_llm_call(
    cache: SQLiteLLMCache,
    caller: Callable[..., dict[str, Any]],
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float,
    reasoning_effort: str | None,
    max_tokens: int,
    sleep_fn: Callable[[float], None],
) -> tuple[dict[str, Any], bool]:
    """Execute or fetch cached LLM call with Retry-After backoff."""
    ckey = cache.make_key(
        model,
        temperature,
        system_prompt,
        user_prompt,
        reasoning_effort=reasoning_effort,
        max_tokens=max_tokens,
    )
    cached = cache.get(ckey)
    if cached is not None:
        return cached, True

    res = call_judge_with_backoff(
        caller=caller,
        api_key=api_key,
        model=model,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        temperature=temperature,
        reasoning_effort=reasoning_effort,
        max_tokens=max_tokens,
        sleep_fn=sleep_fn,
    )
    cache.put(
        cache_key=ckey,
        model=model,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        response_text=res["response_text"],
        prompt_tokens=res.get("prompt_tokens", 0),
        completion_tokens=res.get("completion_tokens", 0),
        total_tokens=res.get("total_tokens", 0),
        reasoning_tokens=res.get("reasoning_tokens", 0),
    )
    return res, False


def _sum_usage(responses: list[tuple[dict[str, Any], bool]]) -> dict[str, Any]:
    return {
        "prompt_tokens": sum(int(r.get("prompt_tokens", 0)) for r, _ in responses),
        "completion_tokens": sum(int(r.get("completion_tokens", 0)) for r, _ in responses),
        "reasoning_tokens": sum(int(r.get("reasoning_tokens", 0)) for r, _ in responses),
        "total_tokens": sum(int(r.get("total_tokens", 0)) for r, _ in responses),
        "cache_hit": all(hit for _, hit in responses) if responses else False,
    }


def evaluate_multi_three_calls(
    question: str,
    pa: dict[str, Any],
    pb: dict[str, Any],
    judge_a: dict[str, Any],
    judge_b: dict[str, Any],
    judge_both: dict[str, Any],
) -> dict[str, Any]:
    """Accept as multi ONLY if A alone fails, B alone fails, and both together succeed."""
    ans_a = str(judge_a.get("answers", "none")).strip().lower()
    ans_b = str(judge_b.get("answers", "none")).strip().lower()
    ans_both = str(judge_both.get("answers", "none")).strip().lower()
    conf = min(
        float(judge_a.get("confidence", 0.0)),
        float(judge_b.get("confidence", 0.0)),
        float(judge_both.get("confidence", 0.0)),
    )
    understandable = bool(judge_both.get("understandable_without_passage", True))
    names_feature = bool(judge_both.get("names_library_or_feature", True))

    rejection_reasons: list[str] = []
    q = question.strip()
    if not q:
        rejection_reasons.append("empty")
    if len(q.split()) > MAX_QUESTION_WORDS:
        rejection_reasons.append(f"over_{MAX_QUESTION_WORDS}_words")
    for meta in find_meta_mentions(q):
        rejection_reasons.append(f"meta_mention:{meta}")

    if ans_a == "full":
        rejection_reasons.append("passage_a_alone_sufficient")
    if ans_b == "full":
        rejection_reasons.append("passage_b_alone_sufficient")
    if ans_both != "full":
        rejection_reasons.append("both_passages_insufficient")
    if not understandable:
        rejection_reasons.append("not_understandable_without_passage")
    if not names_feature:
        rejection_reasons.append("missing_library_or_feature")

    if rejection_reasons:
        auto_decision = "reject"
        auto_reason = "; ".join(rejection_reasons)
        auto_gold_ids: list[str] = []
    elif conf < CONFIDENCE_THRESHOLD:
        auto_decision = "uncertain"
        auto_reason = f"low_confidence:{conf:.2f}"
        auto_gold_ids = [pa["id"], pb["id"]]
    else:
        auto_decision = "accept"
        auto_reason = str(judge_both.get("reason") or "Verified multi-passage (A fails, B fails, A+B succeeds)")
        auto_gold_ids = [pa["id"], pb["id"]]

    return {
        "question": q,
        "auto_decision": auto_decision,
        "auto_reason": auto_reason,
        "rejection_reasons": rejection_reasons,
        "auto_gold_ids": auto_gold_ids,
        "confidence": conf,
        "judge_output": {"A": judge_a, "B": judge_b, "both": judge_both},
    }


def run_draft_hard(
    multi_count: int = DEFAULT_MULTI_COUNT,
    mixup_count: int = DEFAULT_MIXUP_COUNT,
    corpus_path: Path = Path("data/corpus.jsonl"),
    triage_path: Path = Path("data/triage.jsonl"),
    questions_path: Path = Path("data/questions.jsonl"),
    cache_db_path: Path = DEFAULT_CACHE_DB,
    env_path: Path = Path(".env"),
    draft_model: str = DEFAULT_MODEL,
    judge_model: str = JUDGE_MODEL,
    seed: int = 42,
    max_calls: int = MAX_CALLS_WITHOUT_CONFIRM,
    llm_fn: Callable[..., dict[str, Any]] | None = None,
    input_fn: Callable[[str], str] = input,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Draft multi-passage and FastAPI-vs-Pydantic mixup questions into triage_path."""
    passages, corpus_by_id = load_corpus(corpus_path)
    existing_triage = load_jsonl(triage_path)
    existing_questions = load_questions(questions_path)

    pairs = select_same_page_passage_pairs(passages, count=multi_count, seed=seed)
    # Worst-case planned calls: 4 per multi item (1 draft + 3 judge) + 2 per mixup item (1 draft + 1 judge)
    planned_calls = 4 * len(pairs) + 2 * max(0, mixup_count)
    if planned_calls > max_calls:
        ans = input_fn(
            f"Planned {planned_calls} LLM calls (> {max_calls}: "
            f"{len(pairs)} multi x4 + {mixup_count} mixup x2). Proceed? [y/N]: "
        ).strip().lower()
        if ans not in ("y", "yes"):
            raise RuntimeError(f"Aborted: {planned_calls} planned LLM calls exceeds {max_calls}.")

    accepted_questions, api_param_counts = _collect_existing_unanswerable_state(
        existing_questions, existing_triage
    )
    corpus_text_lower = "\n".join(str(p.get("text", "")) for p in passages).lower()

    cache = SQLiteLLMCache(cache_db_path)
    caller = llm_fn or call_groq_chat
    api_key = "" if llm_fn is not None else (get_groq_api_key(env_path) if planned_calls > 0 else "")

    stats: dict[str, Any] = {
        "planned_calls": planned_calls,
        "multi_attempted": 0,
        "mixup_attempted": 0,
        "decisions": Counter(),
        "stopped_on_quota": False,
        "records_written": 0,
    }
    offset = 0

    try:
        # Track (a): Multi-passage
        for pa, pb in pairs:
            cid = _next_hard_id(existing_triage, start_offset=offset)
            offset += 1
            responses_used: list[tuple[dict[str, Any], bool]] = []
            try:
                dsys, dusr = build_multi_draft_prompt(pa, pb)
                d_res, d_hit = _cached_llm_call(
                    cache, caller, api_key, draft_model, dsys, dusr, 0.7, DEFAULT_REASONING_EFFORT, DEFAULT_MAX_TOKENS, sleep_fn
                )
                responses_used.append((d_res, d_hit))
                question = _clean_generated_question(str(d_res.get("response_text", "")))

                jsys_a, jusr_a = build_multi_single_judge_prompt(question, pa, "A")
                ja_res, ja_hit = _cached_llm_call(
                    cache, caller, api_key, judge_model, jsys_a, jusr_a, JUDGE_TEMPERATURE, JUDGE_REASONING_EFFORT, JUDGE_MAX_TOKENS, sleep_fn
                )
                responses_used.append((ja_res, ja_hit))

                jsys_b, jusr_b = build_multi_single_judge_prompt(question, pb, "B")
                jb_res, jb_hit = _cached_llm_call(
                    cache, caller, api_key, judge_model, jsys_b, jusr_b, JUDGE_TEMPERATURE, JUDGE_REASONING_EFFORT, JUDGE_MAX_TOKENS, sleep_fn
                )
                responses_used.append((jb_res, jb_hit))

                jsys_ab, jusr_ab = build_multi_both_judge_prompt(question, pa, pb)
                jab_res, jab_hit = _cached_llm_call(
                    cache, caller, api_key, judge_model, jsys_ab, jusr_ab, JUDGE_TEMPERATURE, JUDGE_REASONING_EFFORT, JUDGE_MAX_TOKENS, sleep_fn
                )
                responses_used.append((jab_res, jab_hit))
            except DailyQuotaExceededError:
                stats["stopped_on_quota"] = True
                print(f"Daily quota reached during draft_hard multi. Resume with same command; completed items saved to {triage_path}.")
                break

            stats["multi_attempted"] += 1
            try:
                ja_obj = parse_json_object(str(ja_res.get("response_text", "")))
                jb_obj = parse_json_object(str(jb_res.get("response_text", "")))
                jab_obj = parse_json_object(str(jab_res.get("response_text", "")))
                outcome = evaluate_multi_three_calls(question, pa, pb, ja_obj, jb_obj, jab_obj)
            except ValueError as exc:
                outcome = {
                    "question": question,
                    "auto_decision": "uncertain",
                    "auto_reason": f"judge_json_parse_error: {exc}",
                    "rejection_reasons": [],
                    "auto_gold_ids": [pa["id"], pb["id"]],
                    "confidence": 0.0,
                    "judge_output": {},
                }

            if outcome["auto_decision"] == "accept":
                accepted_questions.append(outcome["question"])

            triage_record = {
                "candidate_id": cid,
                "draft_question": question,
                "question": outcome["question"],
                "rewritten_question": None,
                "qtype": "multi",
                "suggested_qtype": "multi",
                "suggested_gold_ids": [pa["id"], pb["id"]],
                "auto_gold_ids": outcome["auto_gold_ids"],
                "auto_decision": outcome["auto_decision"],
                "auto_reason": outcome["auto_reason"],
                "rejection_reasons": outcome["rejection_reasons"],
                "confidence": outcome["confidence"],
                "source": infer_source_label([pa["id"], pb["id"]], corpus_by_id, outcome["question"]),
                "category": "same_page_multi",
                "judge_model": judge_model,
                "judge_output": outcome["judge_output"],
                "token_usage": _sum_usage(responses_used),
                "triaged_at": datetime.now(timezone.utc).isoformat(),
            }
            append_jsonl(triage_path, triage_record)
            stats["records_written"] += 1
            stats["decisions"][outcome["auto_decision"]] += 1

        # Track (b): FastAPI-vs-Pydantic mixups
        if not stats["stopped_on_quota"]:
            for idx in range(max(0, mixup_count)):
                cid = _next_hard_id(existing_triage, start_offset=offset)
                offset += 1
                fa_hint, py_hint = MIXUP_SEED_TOPICS[idx % len(MIXUP_SEED_TOPICS)]
                responses_used = []
                try:
                    dsys, dusr = build_mixup_draft_prompt(fa_hint, py_hint, idx)
                    d_res, d_hit = _cached_llm_call(
                        cache, caller, api_key, draft_model, dsys, dusr, 0.7, DEFAULT_REASONING_EFFORT, DEFAULT_MAX_TOKENS, sleep_fn
                    )
                    responses_used.append((d_res, d_hit))
                    question = _clean_generated_question(str(d_res.get("response_text", "")))

                    top10 = bm25_search_top_k(question, passages, k=10, include_text_top_n=10)
                    top10_full = [corpus_by_id[h["id"]] for h in top10 if h["id"] in corpus_by_id]
                    cand_proxy = {"candidate_id": cid, "question": question, "category": "fastapi_pydantic_mixup"}
                    jsys, jusr = build_unanswerable_judge_prompt(cand_proxy, top10_full)
                    j_res, j_hit = _cached_llm_call(
                        cache, caller, api_key, judge_model, jsys, jusr, JUDGE_TEMPERATURE, JUDGE_REASONING_EFFORT, JUDGE_MAX_TOKENS, sleep_fn
                    )
                    responses_used.append((j_res, j_hit))
                except DailyQuotaExceededError:
                    stats["stopped_on_quota"] = True
                    print(f"Daily quota reached during draft_hard mixup. Resume with same command; completed items saved to {triage_path}.")
                    break

                stats["mixup_attempted"] += 1
                try:
                    judge_obj = parse_json_object(str(j_res.get("response_text", "")))
                    outcome = evaluate_unanswerable_decision(
                        cand_proxy, judge_obj, corpus_text_lower, accepted_questions, api_param_counts
                    )
                    # Enforce mix-up must reference both FastAPI and Pydantic APIs
                    if not (FASTAPI_API_RE.search(question) and PYDANTIC_API_RE.search(question)):
                        outcome["rejection_reasons"].append("missing_two_library_apis")
                        outcome["auto_decision"] = "reject"
                        outcome["auto_reason"] = "; ".join(outcome["rejection_reasons"])
                except ValueError as exc:
                    judge_obj = {}
                    outcome = {
                        "question": question,
                        "rewritten_question": None,
                        "auto_decision": "uncertain",
                        "auto_reason": f"judge_json_parse_error: {exc}",
                        "rejection_reasons": [],
                        "auto_gold_ids": [],
                        "confidence": 0.0,
                    }

                if outcome["auto_decision"] in ("accept", "edit_accept"):
                    accepted_questions.append(outcome["question"])
                    for k in extract_api_param_keys(outcome["question"]):
                        api_param_counts[k] += 1

                triage_record = {
                    "candidate_id": cid,
                    "draft_question": question,
                    "question": outcome["question"],
                    "rewritten_question": None,
                    "qtype": "unanswerable",
                    "suggested_qtype": "unanswerable",
                    "suggested_gold_ids": [],
                    "auto_gold_ids": [],
                    "auto_decision": outcome["auto_decision"],
                    "auto_reason": outcome["auto_reason"],
                    "rejection_reasons": outcome["rejection_reasons"],
                    "confidence": outcome["confidence"],
                    "source": "mixed",
                    "category": "fastapi_pydantic_mixup",
                    "judge_model": judge_model,
                    "judge_output": judge_obj,
                    "token_usage": _sum_usage(responses_used),
                    "triaged_at": datetime.now(timezone.utc).isoformat(),
                }
                append_jsonl(triage_path, triage_record)
                stats["records_written"] += 1
                stats["decisions"][outcome["auto_decision"]] += 1
    finally:
        cache.close()

    stats["decisions"] = dict(stats["decisions"])
    return stats


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Draft hard multi-passage and FastAPI/Pydantic mixup items.")
    parser.add_argument("--multi-count", type=int, default=DEFAULT_MULTI_COUNT)
    parser.add_argument("--mixup-count", type=int, default=DEFAULT_MIXUP_COUNT)
    parser.add_argument("--corpus", type=Path, default=Path("data/corpus.jsonl"))
    parser.add_argument("--triage", type=Path, default=Path("data/triage.jsonl"))
    parser.add_argument("--questions", type=Path, default=Path("data/questions.jsonl"))
    parser.add_argument("--cache-db", type=Path, default=DEFAULT_CACHE_DB)
    parser.add_argument("--env", type=Path, default=Path(".env"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-calls", type=int, default=MAX_CALLS_WITHOUT_CONFIRM)
    args = parser.parse_args(argv)

    summary = run_draft_hard(
        multi_count=args.multi_count,
        mixup_count=args.mixup_count,
        corpus_path=args.corpus,
        triage_path=args.triage,
        questions_path=args.questions,
        cache_db_path=args.cache_db,
        env_path=args.env,
        seed=args.seed,
        max_calls=args.max_calls,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
