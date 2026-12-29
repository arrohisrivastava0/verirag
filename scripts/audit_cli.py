"""Human audit CLI for stratified 40-item random sample + all uncertain triage items.

Saves audit decisions incrementally to data/audit.jsonl (resumable, seeded).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from auto_triage import append_jsonl, infer_source_label, load_jsonl  # noqa: E402
from verirag.data.overlap import bm25_search_top_k  # noqa: E402
from verirag.data.questions import VALID_QTYPES, load_corpus, load_questions  # noqa: E402

DEFAULT_SAMPLE_SIZE = 40
DEFAULT_MIN_UNANSWERABLE = 8


def _question_item_from_questions(
    rec: dict[str, Any], corpus_by_id: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    gold_ids = [str(g) for g in rec.get("gold_ids", [])]
    q_text = str(rec.get("question", "")).strip()
    return {
        "item_id": str(rec["qid"]),
        "item_type": "question",
        "question": q_text,
        "draft_question": rec.get("draft_question") or rec.get("original_question") or q_text,
        "qtype": str(rec["qtype"]),
        "gold_ids": gold_ids,
        "source": infer_source_label(gold_ids, corpus_by_id, q_text),
        "origin": rec.get("origin"),
        "auto_decision": "existing_non_human",
        "auto_reason": rec.get("auto_reason"),
        "confidence": rec.get("confidence"),
    }


def _question_item_from_triage(
    rec: dict[str, Any], corpus_by_id: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    gold_ids = [str(g) for g in rec.get("auto_gold_ids", [])]
    q_text = str(rec.get("question", "")).strip()
    src = str(rec.get("source") or "").strip() or infer_source_label(gold_ids, corpus_by_id, q_text)
    return {
        "item_id": str(rec["candidate_id"]),
        "item_type": "triage",
        "question": q_text,
        "draft_question": str(rec.get("draft_question") or q_text),
        "qtype": str(rec.get("qtype") or rec.get("suggested_qtype") or "single"),
        "gold_ids": gold_ids,
        "source": src,
        "origin": None,
        "auto_decision": rec.get("auto_decision"),
        "auto_reason": rec.get("auto_reason"),
        "confidence": rec.get("confidence"),
    }


def _largest_remainder_sample(
    strata: dict[Any, list[dict[str, Any]]],
    target_total: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Sample target_total items proportionally across strata using largest-remainder."""
    all_count = sum(len(items) for items in strata.values())
    if target_total <= 0 or all_count == 0:
        return []
    if target_total >= all_count:
        out: list[dict[str, Any]] = []
        for k in sorted(strata.keys(), key=str):
            out.extend(strata[k])
        return out

    keys = sorted(strata.keys(), key=str)
    quotas: dict[Any, int] = {}
    remainders: list[tuple[float, str, Any]] = []
    for k in keys:
        exact = target_total * (len(strata[k]) / all_count)
        base = min(len(strata[k]), int(math.floor(exact)))
        quotas[k] = base
        remainders.append((exact - base, str(k), k))

    remaining = target_total - sum(quotas.values())
    remainders.sort(key=lambda t: (-t[0], t[1]))
    while remaining > 0:
        progressed = False
        for _, _, k in remainders:
            if quotas[k] < len(strata[k]):
                quotas[k] += 1
                remaining -= 1
                progressed = True
                if remaining == 0:
                    break
        if not progressed:
            break

    sampled: list[dict[str, Any]] = []
    for k in keys:
        items = list(strata[k])
        rng.shuffle(items)
        sampled.extend(items[: quotas[k]])
    return sampled


def build_audit_set(
    questions: list[dict[str, Any]],
    triage_records: list[dict[str, Any]],
    corpus_by_id: dict[str, dict[str, Any]],
    sample_size: int = DEFAULT_SAMPLE_SIZE,
    min_unanswerable: int = DEFAULT_MIN_UNANSWERABLE,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Build stratified random sample (default 40, >=8 unanswerable) + all uncertain items."""
    rng = random.Random(seed)
    pool: list[dict[str, Any]] = []
    seen_pool_ids: set[str] = set()

    for qrec in questions:
        if qrec.get("origin") == "human":
            continue
        item = _question_item_from_questions(qrec, corpus_by_id)
        pool.append(item)
        seen_pool_ids.add(item["item_id"])

    uncertain_items: list[dict[str, Any]] = []
    for trec in triage_records:
        dec = trec.get("auto_decision")
        if dec in ("accept", "edit_accept"):
            item = _question_item_from_triage(trec, corpus_by_id)
            if item["item_id"] not in seen_pool_ids:
                pool.append(item)
                seen_pool_ids.add(item["item_id"])
        elif dec == "uncertain":
            item = _question_item_from_triage(trec, corpus_by_id)
            item["in_random_sample"] = False
            item["audit_reason"] = "uncertain"
            uncertain_items.append(item)

    actual_sample_size = min(sample_size, len(pool))
    unans_pool = [it for it in pool if it["qtype"] == "unanswerable"]
    ans_pool = [it for it in pool if it["qtype"] != "unanswerable"]

    if actual_sample_size == len(pool):
        chosen_random = list(pool)
        rng.shuffle(chosen_random)
    else:
        prop_unans = round(actual_sample_size * (len(unans_pool) / len(pool))) if pool else 0
        unans_target = min(len(unans_pool), max(min_unanswerable, prop_unans), actual_sample_size)
        ans_target = actual_sample_size - unans_target
        if ans_target > len(ans_pool):
            ans_target = len(ans_pool)
            unans_target = min(len(unans_pool), actual_sample_size - ans_target)

        unans_strata: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for it in unans_pool:
            unans_strata[it["source"]].append(it)
        chosen_unans = _largest_remainder_sample(unans_strata, unans_target, rng)

        ans_strata: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for it in ans_pool:
            ans_strata[(it["qtype"], it["source"])].append(it)
        chosen_ans = _largest_remainder_sample(ans_strata, ans_target, rng)

        chosen_random = chosen_unans + chosen_ans
        rng.shuffle(chosen_random)

    audit_queue: list[dict[str, Any]] = []
    seen_audit_ids: set[str] = set()
    for it in chosen_random:
        entry = dict(it)
        entry["in_random_sample"] = True
        entry["audit_reason"] = "random_sample"
        audit_queue.append(entry)
        seen_audit_ids.add(entry["item_id"])

    for it in uncertain_items:
        if it["item_id"] not in seen_audit_ids:
            audit_queue.append(dict(it))
            seen_audit_ids.add(it["item_id"])

    return audit_queue


def _format_audit_item(
    item: dict[str, Any],
    idx: int,
    total: int,
    passages: list[dict[str, Any]],
    corpus_by_id: dict[str, dict[str, Any]],
) -> str:
    lines = [
        "=" * 72,
        f"[{idx}/{total}] ID: {item['item_id']} ({item['item_type']}) | "
        f"qtype={item['qtype']} | source={item['source']} | "
        f"audit_reason={item['audit_reason']} | auto_decision={item.get('auto_decision')}",
        f"Question: {item['question']}",
    ]
    if item.get("draft_question") and item["draft_question"] != item["question"]:
        lines.append(f"Draft question: {item['draft_question']}")
    if item.get("auto_reason"):
        lines.append(f"Judge reason (conf={item.get('confidence')}): {item['auto_reason']}")

    gold_ids = item.get("gold_ids") or []
    if gold_ids:
        lines.append("\nGold Passages (FULL):")
        for pid in gold_ids:
            p = corpus_by_id.get(pid)
            if p is None:
                lines.append(f"  - {pid}: [MISSING IN CORPUS]")
            else:
                lines.append(f"--- GOLD {pid} | {p.get('title', '')} ---\n{p.get('text', '')}")
    elif item["qtype"] != "unanswerable":
        lines.append("\nGold Passages: [NONE]")

    if item["qtype"] == "unanswerable":
        hits = bm25_search_top_k(item["question"], passages, k=3, include_text_top_n=3)
        lines.append("\nTop 3 BM25 Hits (for unanswerable check):")
        for rank, h in enumerate(hits, start=1):
            p = corpus_by_id.get(h["id"], {})
            lines.append(
                f"  #{rank} {h['id']} (score={h['score']:.2f} | {p.get('title', '')}):\n"
                f"{p.get('text', h.get('text_preview', ''))}"
            )
    lines.append("-" * 72)
    return "\n".join(lines)


def run_audit_session(
    questions_path: Path = Path("data/questions.jsonl"),
    triage_path: Path = Path("data/triage.jsonl"),
    corpus_path: Path = Path("data/corpus.jsonl"),
    audit_path: Path = Path("data/audit.jsonl"),
    sample_size: int = DEFAULT_SAMPLE_SIZE,
    min_unanswerable: int = DEFAULT_MIN_UNANSWERABLE,
    seed: int = 42,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Run interactive resumable human audit session and append to audit_path."""
    passages, corpus_by_id = load_corpus(corpus_path)
    questions = load_questions(questions_path)
    triage_records = load_jsonl(triage_path)
    existing_audit = load_jsonl(audit_path)

    done_ids = {str(r["item_id"]) for r in existing_audit if r.get("item_id")}
    queue = build_audit_set(
        questions=questions,
        triage_records=triage_records,
        corpus_by_id=corpus_by_id,
        sample_size=sample_size,
        min_unanswerable=min_unanswerable,
        seed=seed,
    )
    remaining = [it for it in queue if it["item_id"] not in done_ids]

    counts: Counter[str] = Counter()
    for pos, item in enumerate(remaining, start=1):
        output_fn(_format_audit_item(item, pos, len(remaining), passages, corpus_by_id))

        while True:
            raw = input_fn("Decision ([a]gree / [d]isagree / [f]ix / [q]uit): ").strip().lower()
            if raw in ("q", "quit"):
                return {
                    "queued": len(queue),
                    "already_audited": len(done_ids),
                    "newly_audited": sum(counts.values()),
                    "decisions": dict(counts),
                    "quit_early": True,
                }
            if raw in ("a", "agree"):
                rec = _build_audit_record(item, audit_decision="agree", seed=seed)
                append_jsonl(audit_path, rec)
                counts["agree"] += 1
                break
            if raw in ("d", "disagree"):
                reason_code = ""
                while not reason_code:
                    reason_code = input_fn(
                        "Reason code (e.g. unsupported/wrong_gold/answerable/ambiguous/duplicate/bad_phrasing): "
                    ).strip()
                notes = input_fn("Optional notes (Enter to skip): ").strip() or None
                rec = _build_audit_record(
                    item,
                    audit_decision="disagree",
                    reason_code=reason_code,
                    notes=notes,
                    seed=seed,
                )
                append_jsonl(audit_path, rec)
                counts["disagree"] += 1
                break
            if raw in ("f", "fix"):
                fixed_q = input_fn("Fixed question (Enter to keep current): ").strip() or item["question"]
                raw_gold = input_fn("Fixed gold_ids comma-separated (Enter to keep current, 'none' for []): ").strip()
                if not raw_gold:
                    fixed_gold = list(item["gold_ids"])
                elif raw_gold.lower() == "none":
                    fixed_gold = []
                else:
                    fixed_gold = [g.strip() for g in raw_gold.split(",") if g.strip()]
                raw_qt = input_fn(f"Fixed qtype {VALID_QTYPES} (Enter to keep {item['qtype']}): ").strip()
                fixed_qt = raw_qt if raw_qt in VALID_QTYPES else item["qtype"]
                reason_code = input_fn("Reason code (default 'fixed'): ").strip() or "fixed"
                notes = input_fn("Optional notes (Enter to skip): ").strip() or None
                rec = _build_audit_record(
                    item,
                    audit_decision="fix",
                    reason_code=reason_code,
                    notes=notes,
                    fixed_question=fixed_q,
                    fixed_gold_ids=fixed_gold,
                    fixed_qtype=fixed_qt,
                    seed=seed,
                )
                append_jsonl(audit_path, rec)
                counts["fix"] += 1
                break
            output_fn("Invalid input. Enter a, d, f, or q.")

    return {
        "queued": len(queue),
        "already_audited": len(done_ids),
        "newly_audited": sum(counts.values()),
        "decisions": dict(counts),
        "quit_early": False,
    }


def _build_audit_record(
    item: dict[str, Any],
    audit_decision: str,
    reason_code: str | None = None,
    notes: str | None = None,
    fixed_question: str | None = None,
    fixed_gold_ids: list[str] | None = None,
    fixed_qtype: str | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    return {
        "item_id": item["item_id"],
        "item_type": item["item_type"],
        "question": item["question"],
        "draft_question": item.get("draft_question"),
        "qtype": item["qtype"],
        "source": item["source"],
        "gold_ids": item["gold_ids"],
        "in_random_sample": bool(item.get("in_random_sample", True)),
        "audit_reason": item.get("audit_reason", "random_sample"),
        "auto_decision": item.get("auto_decision"),
        "audit_decision": audit_decision,
        "reason_code": reason_code,
        "notes": notes,
        "fixed_question": fixed_question,
        "fixed_gold_ids": fixed_gold_ids,
        "fixed_qtype": fixed_qtype,
        "seed": seed,
        "audited_at": datetime.now(timezone.utc).isoformat(),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Interactive human audit CLI saving to data/audit.jsonl.")
    parser.add_argument("--questions", type=Path, default=Path("data/questions.jsonl"))
    parser.add_argument("--triage", type=Path, default=Path("data/triage.jsonl"))
    parser.add_argument("--corpus", type=Path, default=Path("data/corpus.jsonl"))
    parser.add_argument("--audit", type=Path, default=Path("data/audit.jsonl"))
    parser.add_argument("--sample-size", type=int, default=DEFAULT_SAMPLE_SIZE)
    parser.add_argument("--min-unanswerable", type=int, default=DEFAULT_MIN_UNANSWERABLE)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    summary = run_audit_session(
        questions_path=args.questions,
        triage_path=args.triage,
        corpus_path=args.corpus,
        audit_path=args.audit,
        sample_size=args.sample_size,
        min_unanswerable=args.min_unanswerable,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
