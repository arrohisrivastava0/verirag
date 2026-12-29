"""Merge auto-accepted triage records into data/questions.jsonl after human audit passes >=0.90.

Do NOT run against real data/questions.jsonl until triage + human audit are complete.
Preserves existing qids, assigns continuous sequential qids, sets origin to
'llm_triaged_human_audited' for audited items and 'llm_triaged' for unaudited,
keeps draft_question / auto_reason / judge confidence, and validates with VeriRAG rules.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from audit_report import compute_audit_report, load_audit_records  # noqa: E402
from auto_triage import load_jsonl  # noqa: E402
from verirag.data.questions import (  # noqa: E402
    PRE_SPLIT_VALUE,
    load_corpus,
    load_questions,
    next_qid,
    validate_annotation_questions,
)

MIN_AUDIT_AGREEMENT = 0.90


def finalize_questions(
    questions_path: Path = Path("data/questions.jsonl"),
    triage_path: Path = Path("data/triage.jsonl"),
    audit_path: Path = Path("data/audit.jsonl"),
    corpus_path: Path = Path("data/corpus.jsonl"),
    min_agreement: float = MIN_AUDIT_AGREEMENT,
    force: bool = False,
    force_reason: str | None = None,
) -> dict[str, Any]:
    """Validate audit gate and merge accepted triage records into questions_path."""
    audit_records = load_audit_records(audit_path)
    audit_report = compute_audit_report(audit_records)
    rs = audit_report["random_sample"]
    agreement_rate = float(rs["agreement_rate"])
    sample_total = int(rs["total"])

    if sample_total == 0 or agreement_rate < min_agreement:
        if not force:
            raise RuntimeError(
                f"Refusing to finalize: random-sample audit agreement is {agreement_rate:.4f} "
                f"({rs['agree']}/{sample_total}), below required {min_agreement:.2f}. "
                "Pass --force with --force-reason to override."
            )
        if not (force_reason and force_reason.strip()):
            raise ValueError("--force requires a non-empty --force-reason that will be stored.")

    _, corpus_by_id = load_corpus(corpus_path)
    existing = load_questions(questions_path)
    triage_records = load_jsonl(triage_path)
    audit_by_id = {str(r["item_id"]): r for r in audit_records if r.get("item_id")}

    already_merged_cids = {
        str(rec["candidate_id"]) for rec in existing if rec.get("candidate_id")
    }
    already_merged_questions = {
        str(rec.get("question", "")).strip().lower() for rec in existing
    }

    merged_records: list[dict[str, Any]] = [dict(r) for r in existing]
    added_audited = 0
    added_unaudited = 0
    skipped_disagreed = 0
    skipped_existing = 0

    for trec in triage_records:
        cid = str(trec.get("candidate_id", "")).strip()
        if not cid or cid in already_merged_cids:
            skipped_existing += 1
            continue

        auto_decision = str(trec.get("auto_decision", ""))
        audit_rec = audit_by_id.get(cid)

        # Include auto-accepted items unless human audit marked 'disagree';
        # also include 'uncertain' items explicitly resolved via human audit ('agree' or 'fix').
        if auto_decision in ("accept", "edit_accept"):
            if audit_rec is not None and audit_rec.get("audit_decision") == "disagree":
                skipped_disagreed += 1
                continue
        elif auto_decision == "uncertain":
            if audit_rec is None or audit_rec.get("audit_decision") not in ("agree", "fix"):
                continue
        else:
            continue

        if audit_rec is not None and audit_rec.get("audit_decision") == "fix":
            q_text = str(audit_rec.get("fixed_question") or trec["question"]).strip()
            qtype = str(audit_rec.get("fixed_qtype") or trec.get("qtype") or "single")
            gold_ids = list(
                audit_rec["fixed_gold_ids"]
                if audit_rec.get("fixed_gold_ids") is not None
                else trec.get("auto_gold_ids", [])
            )
        else:
            q_text = str(trec["question"]).strip()
            qtype = str(trec.get("qtype") or trec.get("suggested_qtype") or "single")
            gold_ids = list(trec.get("auto_gold_ids", []))

        if qtype == "unanswerable":
            gold_ids = []
            answerable = False
        else:
            answerable = True
            if not gold_ids:
                continue

        if not q_text or q_text.lower() in already_merged_questions:
            skipped_existing += 1
            continue

        origin = "llm_triaged_human_audited" if audit_rec is not None else "llm_triaged"
        qid = next_qid(merged_records, prefix="q")
        new_rec: dict[str, Any] = {
            "qid": qid,
            "question": q_text,
            "answerable": answerable,
            "qtype": qtype,
            "gold_ids": gold_ids,
            "split": PRE_SPLIT_VALUE,
            "origin": origin,
            "candidate_id": cid,
            "draft_question": trec.get("draft_question") or q_text,
            "auto_reason": trec.get("auto_reason"),
            "confidence": trec.get("confidence"),
        }
        if force:
            new_rec["forced_finalization"] = True
            new_rec["force_reason"] = force_reason.strip() if force_reason else ""

        merged_records.append(new_rec)
        already_merged_cids.add(cid)
        already_merged_questions.add(q_text.lower())
        if audit_rec is not None:
            added_audited += 1
        else:
            added_unaudited += 1

    errors = validate_annotation_questions(merged_records, valid_passage_ids=set(corpus_by_id.keys()))
    if errors:
        raise ValueError("Dataset validation failed:\n" + "\n".join(errors))

    questions_path.parent.mkdir(parents=True, exist_ok=True)
    with questions_path.open("w", encoding="utf-8") as f:
        for rec in merged_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return {
        "previous_count": len(existing),
        "new_count": len(merged_records),
        "added_total": added_audited + added_unaudited,
        "added_audited": added_audited,
        "added_unaudited": added_unaudited,
        "skipped_disagreed": skipped_disagreed,
        "skipped_existing": skipped_existing,
        "random_sample_agreement": agreement_rate,
        "random_sample_size": sample_total,
        "forced": force,
        "force_reason": force_reason.strip() if (force and force_reason) else None,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Merge triaged items into data/questions.jsonl after audit.")
    parser.add_argument("--questions", type=Path, default=Path("data/questions.jsonl"))
    parser.add_argument("--triage", type=Path, default=Path("data/triage.jsonl"))
    parser.add_argument("--audit", type=Path, default=Path("data/audit.jsonl"))
    parser.add_argument("--corpus", type=Path, default=Path("data/corpus.jsonl"))
    parser.add_argument("--min-agreement", type=float, default=MIN_AUDIT_AGREEMENT)
    parser.add_argument("--force", action="store_true", help="Override agreement gate (requires --force-reason).")
    parser.add_argument("--force-reason", default=None, help="Reason stored on merged records when --force is used.")
    args = parser.parse_args(argv)

    summary = finalize_questions(
        questions_path=args.questions,
        triage_path=args.triage,
        audit_path=args.audit,
        corpus_path=args.corpus,
        min_agreement=args.min_agreement,
        force=args.force,
        force_reason=args.force_reason,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
