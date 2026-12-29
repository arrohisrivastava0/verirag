"""Interactive question-first annotation and candidate-review CLI for VeriRAG.

Modes:
- default (manual):
  1. Enter (or verify a suggested question) and save draft BEFORE seeing any passage.
  2. Select qtype (single, multi, paraphrase, unanswerable).
  3. Search and inspect corpus passages (displaying source, short, and in_cluster flags)
     and select zero, one, or multiple gold passage IDs.
  4. Mark whether the question is answerable (y/n) and validate consistency.
  5. Append finalized annotation to data/questions.jsonl with origin="human"
     (or "llm_draft_human_verified" if sourced from --candidates).

- review (`--mode review` or `review`):
  Displays each pending candidate from data/candidates.jsonl along with its
  suggested gold passage(s) (for answerable) or BM25 keyword hits (with full text
  for the top 2) and likely_answerable flag (for unanswerable). Allows
  accepting, editing question/gold IDs/qtype (with top-5 BM25 alternate gold
  suggestions on edit), or rejecting. Accepted items append to
  data/questions.jsonl with origin="llm_draft_human_verified".
"""

from __future__ import annotations

import argparse
import copy
import json
from collections import Counter
from pathlib import Path
from typing import Any, Callable

from verirag.data.overlap import (
    bm25_search_top_k,
    compute_overlap_metrics,
    tokenize_keywords,
)
from verirag.data.questions import (
    PRE_SPLIT_VALUE,
    VALID_QTYPES,
    append_question,
    load_corpus,
    load_questions,
    next_qid,
    validate_question,
)
from verirag.eval.dups import cluster_members, load_dup_clusters

VALID_REVIEW_DECISIONS: tuple[str, ...] = (
    "ACCEPT",
    "REWRITE",
    "REJECT",
    "NEEDS_HUMAN_REVIEW",
)

QTYPE_MENU = {
    "1": "single",
    "2": "multi",
    "3": "paraphrase",
    "4": "unanswerable",
    "single": "single",
    "multi": "multi",
    "paraphrase": "paraphrase",
    "unanswerable": "unanswerable",
}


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


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for item in rows:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def _search_passages(
    passages: list[dict[str, Any]],
    query: str,
    source_filter: str | None = None,
) -> list[dict[str, Any]]:
    terms = [t for t in query.lower().split() if t]
    scored: list[tuple[int, int, dict[str, Any]]] = []
    for idx, p in enumerate(passages):
        if source_filter and p.get("source") != source_filter:
            continue
        haystack = f"{p['id']} {p['title']} {p['text']}".lower()
        if not terms:
            scored.append((0, idx, p))
            continue
        hits = sum(1 for t in terms if t in haystack)
        if hits == len(terms):
            title_hits = sum(1 for t in terms if t in p["title"].lower())
            scored.append((-(hits * 10 + title_hits), idx, p))
    scored.sort(key=lambda item: (item[0], item[1]))
    return [item[2] for item in scored]


def format_passage_summary(p: dict[str, Any], index: int | None = None) -> str:
    """Format a candidate passage line with source, short, and in_cluster flags."""
    prefix = f"[{index}] " if index is not None else ""
    snippet = " ".join(p["text"].split())
    if len(snippet) > 140:
        snippet = snippet[:137] + "..."
    flags = f"source={p.get('source')} | short={p.get('short')} | in_cluster={p.get('in_cluster')}"
    return f"{prefix}{p['id']} ({flags})\n    Title: {p['title']}\n    Text:  {snippet}"


def format_passage_full(p: dict[str, Any]) -> str:
    """Format a full passage view with all metadata flags."""
    return (
        f"=== Passage {p['id']} ===\n"
        f"source={p.get('source')} | short={p.get('short')} | in_cluster={p.get('in_cluster')}\n"
        f"title: {p['title']}\n"
        f"source_path: {p.get('source_path')}\n"
        f"text:\n{p['text']}\n"
        f"========================"
    )


def _summarize_existing(existing: list[dict[str, Any]], output_fn: Callable[[str], None]) -> None:
    if not existing:
        output_fn("No existing questions found. Starting fresh.")
        return
    qtype_counts = Counter(q.get("qtype") for q in existing)
    ans_counts = Counter(q.get("answerable") for q in existing)
    split_counts = Counter(q.get("split") for q in existing)
    output_fn(
        f"Resuming from {len(existing)} existing questions | "
        f"answerable={dict(ans_counts)} | qtype={dict(qtype_counts)} | split={dict(split_counts)}"
    )


def _step1_obtain_and_save_question(
    qid: str,
    drafts: list[dict[str, Any]],
    drafts_path: Path,
    candidate_iter: list[dict[str, Any]],
    candidate_cursor: list[int],
    input_fn: Callable[[str], str],
    output_fn: Callable[[str], None],
) -> tuple[str, str, str] | None:
    """Step 1: Obtain question (from unfinished draft, candidate queue, or fresh input) and save draft."""
    pending = [d for d in drafts if d.get("status") == "draft"]
    if pending:
        d = pending[0]
        output_fn(f"\nFound unfinished draft {d['qid']}: {d['question']}")
        choice = input_fn("Resume this draft? [y/n/drop/q]: ").strip().lower()
        if choice == "q":
            return None
        if choice == "drop":
            drafts.remove(d)
            _write_jsonl(drafts_path, drafts)
        elif choice in ("", "y", "yes"):
            return d["qid"], d["question"], str(d.get("origin", "human"))

    origin = "human"
    while candidate_cursor[0] < len(candidate_iter):
        cand = candidate_iter[candidate_cursor[0]]
        candidate_cursor[0] += 1
        cand_q = str(cand.get("question", "")).strip()
        if not cand_q:
            continue
        output_fn("\n--- Suggested Question (Verify Before Viewing Corpus) ---")
        output_fn(f"Suggested: {cand_q}")
        action = input_fn("[a]ccept / [e]dit / [s]kip / [m]anual / [q]uit: ").strip().lower()
        if action == "q":
            return None
        if action == "s":
            continue
        if action == "a":
            question_text = cand_q
            origin = "llm_draft_human_verified"
            break
        if action == "e":
            edited = input_fn("Enter edited question: ").strip()
            if not edited:
                output_fn("Empty question; skipping.")
                continue
            question_text = edited
            origin = "llm_draft_human_verified"
            break
        if action == "m":
            question_text = input_fn("Enter question (before viewing passages): ").strip()
            origin = "human"
            break
    else:
        output_fn(f"\n--- Step 1: Enter Question ({qid}) BEFORE Viewing Passages ---")
        question_text = input_fn("Question (or 'quit' to exit): ").strip()

    if not question_text or question_text.lower() in ("quit", "q"):
        return None

    draft_entry = {"qid": qid, "question": question_text, "origin": origin, "status": "draft"}
    drafts.append(draft_entry)
    _write_jsonl(drafts_path, drafts)
    output_fn(f"Saved draft question {qid} to {drafts_path} (blind to passages).")
    return qid, question_text, origin


def _step2_select_qtype(
    input_fn: Callable[[str], str],
    output_fn: Callable[[str], None],
) -> str | None:
    """Step 2: Select qtype."""
    output_fn("\n--- Step 2: Select Question Type ---")
    output_fn(
        "1) single (>=1 alternative gold)   2) multi (>=2 all-required gold)   "
        "3) paraphrase (>=1 alternative gold)   4) unanswerable (0 gold)"
    )
    while True:
        raw = input_fn("qtype [1-4 or name, 'quit' to stop]: ").strip().lower()
        if raw in ("quit", "q"):
            return None
        if raw in QTYPE_MENU:
            return QTYPE_MENU[raw]
        output_fn(f"Invalid qtype {raw!r}. Choose from {VALID_QTYPES}.")


def _step3_select_gold_ids(
    passages: list[dict[str, Any]],
    by_id: dict[str, dict[str, Any]],
    clusters_by_cid: dict[str, set[str]],
    dup_clusters: dict[str, str],
    input_fn: Callable[[str], str],
    output_fn: Callable[[str], None],
    initial_gold_ids: list[str] | None = None,
) -> list[str] | None:
    """Step 3: Inspect corpus passages (showing source, short, in_cluster) and pick gold_ids."""
    output_fn("\n--- Step 3: Inspect Corpus & Select Gold Passage IDs ---")
    output_fn(
        "Commands: search <query> | src:fastapi <q> | src:pydantic <q> | "
        "v <num|id> | c <id> (cluster) | add <num|id,...> | rm <id> | clear | gold | n | p | done | quit"
    )
    gold_ids: list[str] = list(initial_gold_ids or [])
    last_results: list[dict[str, Any]] = []
    page = 0
    page_size = 5

    def _resolve_tokens(arg: str) -> list[str]:
        resolved: list[str] = []
        for tok in [t.strip() for t in arg.split(",") if t.strip()]:
            if tok.isdigit():
                idx = int(tok) - 1
                if 0 <= idx < len(last_results):
                    resolved.append(last_results[idx]["id"])
                else:
                    output_fn(f"Result index out of range: {tok}")
            elif tok in by_id:
                resolved.append(tok)
            else:
                output_fn(f"Unknown passage ID: {tok}")
        return resolved

    def _show_page() -> None:
        start = page * page_size
        subset = last_results[start : start + page_size]
        if not subset:
            output_fn("No results on this page.")
            return
        output_fn(f"Showing {start + 1}-{start + len(subset)} of {len(last_results)} matches:")
        for offset, p in enumerate(subset, start + 1):
            output_fn(format_passage_summary(p, index=offset))

    while True:
        cmd = input_fn(f"[gold={len(gold_ids)}] cmd> ").strip()
        if not cmd:
            continue
        low = cmd.lower()
        if low in ("quit", "q"):
            return None
        if low == "done":
            return gold_ids
        if low == "clear":
            gold_ids.clear()
            output_fn("Cleared all selected gold_ids.")
            continue
        if low == "gold":
            output_fn(f"Selected gold_ids ({len(gold_ids)}): {gold_ids}")
            continue
        if low == "n":
            if (page + 1) * page_size < len(last_results):
                page += 1
            _show_page()
            continue
        if low == "p":
            page = max(0, page - 1)
            _show_page()
            continue
        if low.startswith("v "):
            targets = _resolve_tokens(cmd[2:].strip())
            for pid in targets:
                output_fn(format_passage_full(by_id[pid]))
            continue
        if low.startswith("c "):
            targets = _resolve_tokens(cmd[2:].strip())
            for pid in targets:
                cid = dup_clusters.get(pid)
                if cid is None:
                    output_fn(f"{pid} is not in any duplicate cluster.")
                else:
                    members = sorted(clusters_by_cid.get(cid, set()))
                    output_fn(f"Cluster {cid} ({len(members)} passages): {members}")
            continue
        if low.startswith("add "):
            for pid in _resolve_tokens(cmd[4:].strip()):
                if pid not in gold_ids:
                    gold_ids.append(pid)
                    output_fn(f"Added {pid}")
                else:
                    output_fn(f"Already in gold_ids: {pid}")
            continue
        if low.startswith("rm "):
            target = cmd[3:].strip()
            if target in gold_ids:
                gold_ids.remove(target)
                output_fn(f"Removed {target}")
            else:
                output_fn(f"Not in gold_ids: {target}")
            continue

        source_filter: str | None = None
        query = cmd
        if low.startswith("search "):
            query = cmd[7:].strip()
        if query.lower().startswith("src:fastapi"):
            source_filter = "fastapi"
            query = query[len("src:fastapi") :].strip()
        elif query.lower().startswith("src:pydantic"):
            source_filter = "pydantic"
            query = query[len("src:pydantic") :].strip()

        last_results = _search_passages(passages, query, source_filter=source_filter)
        page = 0
        _show_page()


def _step4_mark_answerable(
    input_fn: Callable[[str], str],
    output_fn: Callable[[str], None],
) -> bool | None:
    """Step 4: Mark whether the question is answerable."""
    output_fn("\n--- Step 4: Answerability ---")
    while True:
        raw = input_fn("Is this question answerable from the selected evidence? [y/n/quit]: ").strip().lower()
        if raw in ("quit", "q"):
            return None
        if raw in ("y", "yes", "true"):
            return True
        if raw in ("n", "no", "false"):
            return False
        output_fn("Please answer 'y' or 'n'.")


def run_labeling_session(
    corpus_path: Path,
    questions_path: Path,
    drafts_path: Path,
    dup_clusters_path: Path | None = None,
    candidates_path: Path | None = None,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> int:
    """Run an interactive question-first labeling session and return count saved."""
    passages, by_id = load_corpus(corpus_path)
    valid_ids = set(by_id.keys())
    dup_clusters = (
        load_dup_clusters(dup_clusters_path)
        if dup_clusters_path is not None and dup_clusters_path.is_file()
        else {}
    )
    clusters_by_cid = cluster_members(dup_clusters)

    existing = load_questions(questions_path)
    _summarize_existing(existing, output_fn)
    drafts = _load_jsonl(drafts_path)

    candidates = _load_jsonl(candidates_path) if candidates_path and candidates_path.is_file() else []
    existing_qs = {q["question"] for q in existing}
    candidates = [c for c in candidates if c.get("question") not in existing_qs]
    candidate_cursor = [0]

    saved_count = 0
    while True:
        qid = next_qid(existing)
        step1 = _step1_obtain_and_save_question(
            qid=qid,
            drafts=drafts,
            drafts_path=drafts_path,
            candidate_iter=candidates,
            candidate_cursor=candidate_cursor,
            input_fn=input_fn,
            output_fn=output_fn,
        )
        if step1 is None:
            break
        qid, question_text, origin = step1

        while True:
            qtype = _step2_select_qtype(input_fn=input_fn, output_fn=output_fn)
            if qtype is None:
                return saved_count

            gold_ids = _step3_select_gold_ids(
                passages=passages,
                by_id=by_id,
                clusters_by_cid=clusters_by_cid,
                dup_clusters=dup_clusters,
                input_fn=input_fn,
                output_fn=output_fn,
            )
            if gold_ids is None:
                return saved_count

            answerable = _step4_mark_answerable(input_fn=input_fn, output_fn=output_fn)
            if answerable is None:
                return saved_count

            record = {
                "qid": qid,
                "question": question_text,
                "answerable": answerable,
                "gold_ids": gold_ids,
                "split": PRE_SPLIT_VALUE,
                "qtype": qtype,
                "origin": origin,
            }
            errors = validate_question(
                record,
                valid_passage_ids=valid_ids,
                require_final_split=False,
            )
            if not errors:
                break
            output_fn("Annotation failed validation:")
            for err in errors:
                output_fn(f"  - {err}")
            retry = input_fn("Re-enter qtype/gold_ids/answerable for this question? [y/n]: ").strip().lower()
            if retry not in ("", "y", "yes"):
                return saved_count

        append_question(questions_path, record)
        existing.append(record)
        drafts = [d for d in drafts if d.get("qid") != qid]
        _write_jsonl(drafts_path, drafts)
        saved_count += 1
        output_fn(f"Saved annotation {qid} -> {questions_path}")

        cont = input_fn("\nAnnotate another question? [y/n]: ").strip().lower()
        if cont not in ("", "y", "yes"):
            break

    return saved_count


def _display_candidate_for_review(
    cand: dict[str, Any],
    question_text: str,
    qtype: str,
    gold_ids: list[str],
    answerable: bool,
    by_id: dict[str, dict[str, Any]],
    output_fn: Callable[[str], None],
) -> None:
    output_fn(f"\n=== Candidate {cand['candidate_id']} ===")
    output_fn(f"Question:   {question_text}")
    output_fn(f"qtype:      {qtype} | answerable={answerable}")
    output_fn(f"gold_ids:   {gold_ids}")
    if "overlap_content" in cand or "longest_shared_run" in cand or "overlap_flag" in cand:
        output_fn(
            f"overlap:    overlap_content={cand.get('overlap_content')} | "
            f"longest_shared_run={cand.get('longest_shared_run')} | "
            f"overlap_flag={cand.get('overlap_flag')}"
        )
    if gold_ids:
        output_fn("--- Suggested Gold Passage(s) ---")
        for gid in gold_ids:
            if gid in by_id:
                output_fn(format_passage_full(by_id[gid]))
            else:
                output_fn(f"[Unknown passage ID: {gid}]")
    elif cand.get("source_passage_text"):
        output_fn(f"--- Source Passage Text ---\n{cand['source_passage_text']}")

    hits = cand.get("keyword_hits") or []
    if qtype == "unanswerable" or hits:
        if "likely_answerable" in cand:
            output_fn(f"likely_answerable: {cand.get('likely_answerable')}")
        output_fn("--- Top BM25 Keyword Hits in Corpus ---")
        if not hits:
            output_fn("  (no keyword hits)")
        for idx, hit in enumerate(hits, 1):
            hid = hit["id"]
            if hid in by_id:
                output_fn(
                    format_passage_summary(by_id[hid], index=idx)
                    + f" [score={hit.get('score')}, overlap={hit.get('content_overlap')}]"
                )
            else:
                output_fn(f"[{idx}] {hid} (score={hit.get('score')}) - {hit.get('title')}")
            if idx <= 2:
                hit_text = hit.get("text") or (by_id[hid]["text"] if hid in by_id else None)
                if hit_text:
                    output_fn(f"    Full text (top {idx}): {hit_text}")


def run_review_session(
    corpus_path: Path,
    questions_path: Path,
    candidates_path: Path,
    dup_clusters_path: Path | None = None,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
) -> dict[str, int]:
    """Review pending LLM candidates and write verified ones to data/questions.jsonl."""
    passages, by_id = load_corpus(corpus_path)
    valid_ids = set(by_id.keys())
    dup_clusters = (
        load_dup_clusters(dup_clusters_path)
        if dup_clusters_path is not None and dup_clusters_path.is_file()
        else {}
    )
    clusters_by_cid = cluster_members(dup_clusters)

    existing = load_questions(questions_path)
    _summarize_existing(existing, output_fn)

    candidates = _load_jsonl(candidates_path)
    pending_count = sum(1 for c in candidates if c.get("status", "pending") == "pending")
    output_fn(f"Loaded {len(candidates)} candidates ({pending_count} pending) from {candidates_path}.")

    counts = {"accepted": 0, "rejected": 0, "skipped": 0}
    for cand in candidates:
        if cand.get("status", "pending") != "pending":
            continue

        original_question = str(cand.get("question", "")).strip()
        question_text = original_question
        qtype = str(cand.get("suggested_qtype", "single"))
        gold_ids = list(cand.get("suggested_gold_ids", []))
        answerable = qtype != "unanswerable"
        suggested_alt_gold_ids: list[str] = list(cand.get("suggested_alt_gold_ids", []))

        while True:
            _display_candidate_for_review(
                cand=cand,
                question_text=question_text,
                qtype=qtype,
                gold_ids=gold_ids,
                answerable=answerable,
                by_id=by_id,
                output_fn=output_fn,
            )
            action = input_fn(
                "[a]ccept / [q]edit question / [g]old IDs / [t]ype / [r]eject / [s]kip / [x]it: "
            ).strip().lower()

            if action == "x":
                _write_jsonl(candidates_path, candidates)
                return counts
            if action == "s":
                counts["skipped"] += 1
                break
            if action == "r":
                cand["status"] = "rejected"
                _write_jsonl(candidates_path, candidates)
                counts["rejected"] += 1
                output_fn(f"Rejected {cand['candidate_id']}.")
                break
            if action == "q":
                new_q = input_fn("New question text: ").strip()
                if new_q:
                    question_text = new_q
                    bm25_hits = bm25_search_top_k(question_text, passages, k=5)
                    suggested_alt_gold_ids = [h["id"] for h in bm25_hits]
                    cand["suggested_alt_gold_ids"] = list(suggested_alt_gold_ids)
                    output_fn("--- Top 5 BM25 Similar Passages for Edited Question ---")
                    for rank, h in enumerate(bm25_hits, 1):
                        hid = h["id"]
                        p = by_id[hid]
                        output_fn(
                            format_passage_summary(p, index=rank)
                            + f" [bm25={h['score']}, overlap={h['content_overlap']}]"
                        )
                        if hid in gold_ids:
                            output_fn(f"    ({hid} is already in gold_ids)")
                            continue
                        confirm = input_fn(
                            f"Add [{rank}] {hid} as an alternate gold ID? [y/N]: "
                        ).strip().lower()
                        if confirm in ("y", "yes"):
                            gold_ids.append(hid)
                            output_fn(f"    Added {hid} to gold_ids.")
                continue
            if action == "t":
                new_qt = _step2_select_qtype(input_fn=input_fn, output_fn=output_fn)
                if new_qt is not None:
                    qtype = new_qt
                    answerable = qtype != "unanswerable"
                    if not answerable:
                        gold_ids = []
                continue
            if action == "g":
                edited_gold = _step3_select_gold_ids(
                    passages=passages,
                    by_id=by_id,
                    clusters_by_cid=clusters_by_cid,
                    dup_clusters=dup_clusters,
                    input_fn=input_fn,
                    output_fn=output_fn,
                    initial_gold_ids=gold_ids,
                )
                if edited_gold is not None:
                    gold_ids = edited_gold
                continue
            if action == "a":
                qid = next_qid(existing)
                record = {
                    "qid": qid,
                    "question": question_text,
                    "answerable": answerable,
                    "gold_ids": gold_ids,
                    "split": PRE_SPLIT_VALUE,
                    "qtype": qtype,
                    "origin": "llm_draft_human_verified",
                }
                if question_text != original_question:
                    record["draft_question"] = original_question
                if suggested_alt_gold_ids:
                    record["suggested_alt_gold_ids"] = list(suggested_alt_gold_ids)
                errors = validate_question(
                    record,
                    valid_passage_ids=valid_ids,
                    require_final_split=False,
                )
                if errors:
                    output_fn("Cannot accept yet — validation errors:")
                    for err in errors:
                        output_fn(f"  - {err}")
                    continue

                append_question(questions_path, record)
                existing.append(record)
                cand["status"] = "accepted"
                cand["accepted_qid"] = qid
                _write_jsonl(candidates_path, candidates)
                counts["accepted"] += 1
                output_fn(f"Accepted {cand['candidate_id']} -> {qid} in {questions_path}")
                break

            output_fn(f"Unknown command {action!r}.")

    _write_jsonl(candidates_path, candidates)
    return counts


def _find_near_duplicates(
    question: str,
    item_id: str,
    comparison_pool: list[tuple[str, str]],
    threshold: float = 0.45,
) -> list[dict[str, Any]]:
    """Return items in comparison_pool with keyword Jaccard >= threshold."""
    q_kw = set(tokenize_keywords(question))
    if not q_kw:
        return []
    matches: list[dict[str, Any]] = []
    for other_id, other_q in comparison_pool:
        if other_id == item_id:
            continue
        o_kw = set(tokenize_keywords(other_q))
        if not o_kw:
            continue
        jac = len(q_kw & o_kw) / len(q_kw | o_kw)
        if jac >= threshold:
            matches.append(
                {
                    "id": other_id,
                    "question": other_q,
                    "keyword_jaccard": round(jac, 4),
                }
            )
    matches.sort(key=lambda m: (-m["keyword_jaccard"], m["id"]))
    return matches


def prepare_batch_review_packet(
    corpus_path: Path,
    questions_path: Path,
    candidates_path: Path,
    output_packet_path: Path,
    dup_clusters_path: Path | None = None,
    bm25_k: int = 5,
    dup_threshold: float = 0.45,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build a batch-review packet JSONL for all pending candidates without modifying inputs."""
    passages, by_id = load_corpus(corpus_path)
    dup_clusters = (
        load_dup_clusters(dup_clusters_path)
        if dup_clusters_path is not None and dup_clusters_path.is_file()
        else {}
    )
    clusters_by_cid = cluster_members(dup_clusters)
    existing = load_questions(questions_path)
    candidates = _load_jsonl(candidates_path)
    pending = [c for c in candidates if c.get("status", "pending") == "pending"]

    comparison_pool: list[tuple[str, str]] = [
        (str(q["qid"]), str(q["question"])) for q in existing
    ] + [
        (str(c["candidate_id"]), str(c["question"])) for c in candidates
    ]

    packet: list[dict[str, Any]] = []
    for cand in pending:
        cid = str(cand["candidate_id"])
        q_text = str(cand.get("question", "")).strip()
        gold_ids = list(cand.get("suggested_gold_ids", []))
        gold_details: list[dict[str, Any]] = []
        gold_texts: list[str] = []
        for gid in gold_ids:
            p = by_id.get(gid)
            if p is not None:
                gold_texts.append(p["text"])
                cluster_id = dup_clusters.get(gid)
                gold_details.append(
                    {
                        "id": gid,
                        "source": p.get("source"),
                        "title": p.get("title"),
                        "short": p.get("short"),
                        "in_cluster": p.get("in_cluster"),
                        "cluster_id": cluster_id,
                        "cluster_members": sorted(clusters_by_cid[cluster_id]) if cluster_id else [],
                        "text": p["text"],
                    }
                )
            else:
                gold_details.append({"id": gid, "missing_from_corpus": True})

        overlap = compute_overlap_metrics(q_text, gold_texts) if gold_texts else None
        bm25_hits = bm25_search_top_k(q_text, passages, k=bm25_k, include_text_top_n=min(3, bm25_k))
        near_dups = _find_near_duplicates(q_text, cid, comparison_pool, threshold=dup_threshold)

        packet.append(
            {
                "candidate_id": cid,
                "question": q_text,
                "suggested_qtype": cand.get("suggested_qtype", "single"),
                "suggested_gold_ids": gold_ids,
                "gold_passages": gold_details,
                "overlap_metrics": overlap,
                "bm25_top_hits": bm25_hits,
                "near_duplicate_matches": near_dups,
                "likely_answerable": cand.get("likely_answerable"),
            }
        )

    _write_jsonl(output_packet_path, packet)
    summary = {
        "total_candidates": len(candidates),
        "pending_exported": len(packet),
        "existing_questions": len(existing),
        "with_near_duplicates": sum(1 for item in packet if item["near_duplicate_matches"]),
    }
    return packet, summary


def apply_batch_review_decisions(
    corpus_path: Path,
    questions_path: Path,
    candidates_path: Path,
    decisions_path: Path,
    proposed_questions_path: Path,
) -> dict[str, Any]:
    """Validate batch review decisions and write proposed questions JSONL without modifying inputs."""
    _, by_id = load_corpus(corpus_path)
    valid_ids = set(by_id.keys())
    existing = load_questions(questions_path)
    candidates = _load_jsonl(candidates_path)
    decisions = _load_jsonl(decisions_path)

    cand_by_id = {str(c["candidate_id"]): c for c in candidates}
    pending_ids = [
        str(c["candidate_id"]) for c in candidates if c.get("status", "pending") == "pending"
    ]
    pending_set = set(pending_ids)

    seen_decision_ids: set[str] = set()
    decisions_by_id: dict[str, dict[str, Any]] = {}
    for idx, dec in enumerate(decisions):
        cid = str(dec.get("candidate_id", "")).strip()
        if not cid:
            raise ValueError(f"Decision row {idx} is missing candidate_id.")
        if cid in seen_decision_ids:
            raise ValueError(f"Duplicate decision for candidate_id {cid!r}.")
        if cid not in cand_by_id:
            raise ValueError(f"Decision references unknown candidate_id {cid!r}.")
        if cid not in pending_set:
            raise ValueError(
                f"Decision references non-pending candidate {cid!r} (status={cand_by_id[cid].get('status')!r})."
            )
        decision_val = dec.get("decision")
        if decision_val not in VALID_REVIEW_DECISIONS:
            raise ValueError(
                f"Invalid decision {decision_val!r} for {cid}; expected one of {VALID_REVIEW_DECISIONS}."
            )
        seen_decision_ids.add(cid)
        decisions_by_id[cid] = dec

    missing_pending = [cid for cid in pending_ids if cid not in seen_decision_ids]
    if missing_pending:
        raise ValueError(
            f"Decisions file is missing {len(missing_pending)} pending candidate(s): {missing_pending[:5]}"
        )

    proposed_questions: list[dict[str, Any]] = [copy.deepcopy(q) for q in existing]
    decision_counts: Counter[str] = Counter({d: 0 for d in VALID_REVIEW_DECISIONS})
    promoted_by_qtype: Counter[str] = Counter()
    gold_corrections = 0
    rewrites_promoted = 0
    rewrites_unverified_skipped = 0

    for cid in pending_ids:
        cand = cand_by_id[cid]
        dec = decisions_by_id[cid]
        decision_val = dec["decision"]
        decision_counts[decision_val] += 1

        if decision_val in ("REJECT", "NEEDS_HUMAN_REVIEW"):
            continue

        original_q = str(cand.get("question", "")).strip()
        if decision_val == "REWRITE":
            final_q = str(dec.get("proposed_question") or "").strip()
            if not final_q:
                raise ValueError(f"REWRITE decision for {cid} is missing non-empty proposed_question.")
        else:
            final_q = str(dec.get("proposed_question") or original_q).strip()

        qtype = str(dec.get("final_qtype") or cand.get("suggested_qtype", "single"))
        if qtype not in VALID_QTYPES:
            raise ValueError(f"Invalid final_qtype {qtype!r} for {cid}.")
        answerable = qtype != "unanswerable"
        gold_ids = list(dec.get("gold_ids", cand.get("suggested_gold_ids", [])))

        evidence = dec.get("evidence")
        has_gold_evidence = False
        if answerable:
            if isinstance(evidence, list):
                ev_ids = {str(item.get("passage_id", "")) for item in evidence if isinstance(item, dict)}
                has_gold_evidence = bool(gold_ids) and all(gid in ev_ids for gid in gold_ids)
            elif isinstance(evidence, dict):
                has_gold_evidence = bool(gold_ids) and all(gid in evidence and str(evidence[gid]).strip() for gid in gold_ids)
        else:
            has_gold_evidence = dec.get("corpus_support_verified") is True

        if decision_val == "REWRITE":
            verified = dec.get("corpus_support_verified")
            if verified is False or (verified is None and not has_gold_evidence):
                rewrites_unverified_skipped += 1
                continue
            if answerable and not has_gold_evidence:
                raise ValueError(
                    f"REWRITE promotion for answerable {cid} requires explicit supporting evidence for all gold_ids={gold_ids}."
                )

        if gold_ids != list(cand.get("suggested_gold_ids", [])):
            gold_corrections += 1

        qid = next_qid(proposed_questions)
        record: dict[str, Any] = {
            "qid": qid,
            "question": final_q,
            "answerable": answerable,
            "gold_ids": gold_ids,
            "split": PRE_SPLIT_VALUE,
            "qtype": qtype,
            "origin": "llm_draft_human_verified",
        }
        if final_q != original_q:
            record["draft_question"] = original_q
        if cand.get("suggested_alt_gold_ids"):
            record["suggested_alt_gold_ids"] = list(cand["suggested_alt_gold_ids"])

        errors = validate_question(
            record,
            valid_passage_ids=valid_ids,
            require_final_split=False,
        )
        if errors:
            raise ValueError(f"Promoted record for {cid} failed validation: {errors}")

        proposed_questions.append(record)
        promoted_by_qtype[qtype] += 1
        if decision_val == "REWRITE":
            rewrites_promoted += 1

    _write_jsonl(proposed_questions_path, proposed_questions)
    return {
        "pending_reviewed": len(pending_ids),
        "decision_counts": dict(decision_counts),
        "existing_preserved": len(existing),
        "new_promoted": len(proposed_questions) - len(existing),
        "rewrites_promoted": rewrites_promoted,
        "rewrites_unverified_skipped": rewrites_unverified_skipped,
        "gold_corrections": gold_corrections,
        "promoted_by_qtype": dict(promoted_by_qtype),
        "total_proposed_questions": len(proposed_questions),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Question-first labeling & candidate review CLI.")
    parser.add_argument(
        "command",
        nargs="?",
        default=None,
        choices=["label", "review", "batch-review"],
        help="Optional mode ('label', 'review', or 'batch-review').",
    )
    parser.add_argument(
        "--mode",
        default=None,
        choices=["label", "review", "batch-review"],
        help="CLI mode.",
    )
    parser.add_argument("--corpus", default="data/corpus.jsonl", help="Path to corpus.jsonl.")
    parser.add_argument("--questions", default="data/questions.jsonl", help="Existing/output questions.jsonl path.")
    parser.add_argument("--drafts", default="data/question_drafts.jsonl", help="Draft questions path.")
    parser.add_argument("--dup-clusters", default="data/dup_clusters.json", help="Duplicate clusters JSON.")
    parser.add_argument(
        "--candidates",
        default=None,
        help="Candidates JSONL path (defaults to data/candidates.jsonl in review/batch-review mode).",
    )
    parser.add_argument(
        "--decisions",
        default=None,
        help="Batch review decisions JSONL path (in batch-review mode, validates & generates proposed questions).",
    )
    parser.add_argument(
        "--batch-out",
        default="output/batch_review_packet.jsonl",
        help="Output batch-review packet path when --decisions is omitted.",
    )
    parser.add_argument(
        "--proposed-questions",
        default="data/questions_review_proposed.jsonl",
        help="Output proposed questions JSONL path for batch-review --decisions.",
    )
    parser.add_argument("--bm25-k", type=int, default=5, help="Top-k BM25 hits per candidate in batch packet.")
    args = parser.parse_args()

    mode = args.mode or args.command or "label"
    if mode == "batch-review":
        cand_path = Path(args.candidates or "data/candidates.jsonl")
        if args.decisions:
            summary = apply_batch_review_decisions(
                corpus_path=Path(args.corpus),
                questions_path=Path(args.questions),
                candidates_path=cand_path,
                decisions_path=Path(args.decisions),
                proposed_questions_path=Path(args.proposed_questions),
            )
            print(f"Batch review applied: {summary}")
        else:
            _, summary = prepare_batch_review_packet(
                corpus_path=Path(args.corpus),
                questions_path=Path(args.questions),
                candidates_path=cand_path,
                output_packet_path=Path(args.batch_out),
                dup_clusters_path=Path(args.dup_clusters),
                bm25_k=args.bm25_k,
            )
            print(f"Batch review packet prepared at {args.batch_out}: {summary}")
    elif mode == "review":
        cand_path = Path(args.candidates or "data/candidates.jsonl")
        counts = run_review_session(
            corpus_path=Path(args.corpus),
            questions_path=Path(args.questions),
            candidates_path=cand_path,
            dup_clusters_path=Path(args.dup_clusters),
        )
        print(f"Review complete: {counts}")
    else:
        saved = run_labeling_session(
            corpus_path=Path(args.corpus),
            questions_path=Path(args.questions),
            drafts_path=Path(args.drafts),
            dup_clusters_path=Path(args.dup_clusters),
            candidates_path=Path(args.candidates) if args.candidates else None,
        )
        print(f"Session complete. Saved {saved} new annotations.")


if __name__ == "__main__":
    main()
