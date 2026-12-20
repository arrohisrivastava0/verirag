"""Interactive question-first annotation CLI for VeriRAG.

Workflow enforced for every question:
1. Enter (or verify a suggested candidate) and save the question BEFORE seeing any passage.
2. Select qtype (single, multi, paraphrase, unanswerable).
3. Search and inspect corpus passages (displaying source, short, and in_cluster flags)
   and select zero, one, or multiple gold passage IDs.
4. Mark whether the question is answerable (y/n) and validate consistency.
5. Append the finalized annotation to data/questions.jsonl.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Callable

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


def _load_drafts(drafts_path: Path) -> list[dict[str, Any]]:
    if not drafts_path.is_file():
        return []
    drafts: list[dict[str, Any]] = []
    with drafts_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                drafts.append(json.loads(line))
    return drafts


def _write_drafts(drafts_path: Path, drafts: list[dict[str, Any]]) -> None:
    drafts_path.parent.mkdir(parents=True, exist_ok=True)
    with drafts_path.open("w", encoding="utf-8") as f:
        for item in drafts:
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
) -> tuple[str, str] | None:
    """Step 1: Obtain question (from unfinished draft, candidate queue, or fresh input) and save draft."""
    # Check unfinished drafts first
    pending = [d for d in drafts if d.get("status") == "draft"]
    if pending:
        d = pending[0]
        output_fn(f"\nFound unfinished draft {d['qid']}: {d['question']}")
        choice = input_fn("Resume this draft? [y/n/drop/q]: ").strip().lower()
        if choice == "q":
            return None
        if choice == "drop":
            drafts.remove(d)
            _write_drafts(drafts_path, drafts)
        elif choice in ("", "y", "yes"):
            return d["qid"], d["question"]

    # Optional candidate verification queue (question text ONLY; never auto-approved or showing gold/passages)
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
            break
        if action == "e":
            edited = input_fn("Enter edited question: ").strip()
            if not edited:
                output_fn("Empty question; skipping.")
                continue
            question_text = edited
            break
        if action == "m":
            question_text = input_fn("Enter question (before viewing passages): ").strip()
            break
    else:
        output_fn(f"\n--- Step 1: Enter Question ({qid}) BEFORE Viewing Passages ---")
        question_text = input_fn("Question (or 'quit' to exit): ").strip()

    if not question_text or question_text.lower() in ("quit", "q"):
        return None

    # Save draft immediately before corpus inspection
    draft_entry = {"qid": qid, "question": question_text, "status": "draft"}
    drafts.append(draft_entry)
    _write_drafts(drafts_path, drafts)
    output_fn(f"Saved draft question {qid} to {drafts_path} (blind to passages).")
    return qid, question_text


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
) -> list[str] | None:
    """Step 3: Inspect corpus passages (showing source, short, in_cluster) and pick gold_ids."""
    output_fn("\n--- Step 3: Inspect Corpus & Select Gold Passage IDs ---")
    output_fn(
        "Commands: search <query> | src:fastapi <q> | src:pydantic <q> | "
        "v <num|id> | c <id> (cluster) | add <num|id,...> | rm <id> | gold | n (next page) | done | quit"
    )
    gold_ids: list[str] = []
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
    drafts = _load_drafts(drafts_path)

    candidates = load_questions(candidates_path) if candidates_path and candidates_path.is_file() else []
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
        qid, question_text = step1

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

        # Step 5: Save finalized annotation
        append_question(questions_path, record)
        existing.append(record)
        drafts = [d for d in drafts if d.get("qid") != qid]
        _write_drafts(drafts_path, drafts)
        saved_count += 1
        output_fn(f"Saved annotation {qid} -> {questions_path}")

        cont = input_fn("\nAnnotate another question? [y/n]: ").strip().lower()
        if cont not in ("", "y", "yes"):
            break

    return saved_count


def main() -> None:
    parser = argparse.ArgumentParser(description="Question-first interactive labeling CLI for VeriRAG.")
    parser.add_argument("--corpus", default="data/corpus.jsonl", help="Path to corpus.jsonl.")
    parser.add_argument("--questions", default="data/questions.jsonl", help="Output questions.jsonl path.")
    parser.add_argument("--drafts", default="data/question_drafts.jsonl", help="Draft questions path.")
    parser.add_argument("--dup-clusters", default="data/dup_clusters.json", help="Duplicate clusters JSON.")
    parser.add_argument("--candidates", default=None, help="Optional candidate questions JSONL to verify.")
    args = parser.parse_args()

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
