"""Summarize data/triage.jsonl counts, rejection reasons, doc coverage, and token usage."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from verirag.data.questions import load_corpus


def _load_triage(triage_path: Path) -> list[dict[str, Any]]:
    if not triage_path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with triage_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _doc_page(pid: str) -> str:
    return pid.split("::", 1)[0]


def compute_triage_report(
    records: list[dict[str, Any]],
    corpus_by_id: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute counts by decision/qtype, rejection reasons, accepted coverage, and token totals."""
    by_decision: Counter[str] = Counter()
    by_qtype: Counter[str] = Counter()
    decision_by_qtype: dict[str, Counter[str]] = {}
    rejection_reasons: Counter[str] = Counter()
    accepted_by_source: Counter[str] = Counter()
    accepted_by_page: Counter[str] = Counter()

    prompt_tokens = 0
    completion_tokens = 0
    reasoning_tokens = 0
    total_tokens = 0
    cache_hits = 0
    live_calls = 0

    for rec in records:
        dec = str(rec.get("auto_decision", "unknown"))
        qt = str(rec.get("qtype") or rec.get("suggested_qtype") or "unknown")
        by_decision[dec] += 1
        by_qtype[qt] += 1
        decision_by_qtype.setdefault(qt, Counter())[dec] += 1

        if dec == "reject":
            reasons = rec.get("rejection_reasons") or []
            if reasons:
                for r in reasons:
                    rejection_reasons[str(r)] += 1
            elif rec.get("auto_reason"):
                rejection_reasons[str(rec["auto_reason"])] += 1

        if dec in ("accept", "edit_accept"):
            src = str(rec.get("source") or "")
            gold_ids = [str(pid) for pid in rec.get("auto_gold_ids", [])]
            if not src and corpus_by_id and gold_ids:
                sources = {
                    str(corpus_by_id[pid].get("source", ""))
                    for pid in gold_ids
                    if pid in corpus_by_id and corpus_by_id[pid].get("source")
                }
                src = next(iter(sources)) if len(sources) == 1 else ("mixed" if sources else "unknown")
            accepted_by_source[src or "unknown"] += 1

            pages = {_doc_page(pid) for pid in gold_ids if pid}
            for page in pages:
                accepted_by_page[page] += 1

        usage = rec.get("token_usage") or {}
        prompt_tokens += int(usage.get("prompt_tokens", 0))
        completion_tokens += int(usage.get("completion_tokens", 0))
        reasoning_tokens += int(usage.get("reasoning_tokens", 0))
        total_tokens += int(usage.get("total_tokens", 0))
        if usage.get("cache_hit"):
            cache_hits += 1
        elif usage:
            live_calls += 1

    return {
        "total_triaged": len(records),
        "by_decision": dict(by_decision),
        "by_qtype": dict(by_qtype),
        "decision_by_qtype": {qt: dict(cnt) for qt, cnt in decision_by_qtype.items()},
        "rejection_reasons": dict(rejection_reasons.most_common()),
        "accepted_total": by_decision["accept"] + by_decision["edit_accept"],
        "accepted_by_source": dict(accepted_by_source),
        "accepted_by_page": dict(accepted_by_page.most_common()),
        "token_usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "reasoning_tokens": reasoning_tokens,
            "total_tokens": total_tokens,
            "cache_hits": cache_hits,
            "live_calls": live_calls,
        },
    }


def format_triage_report(report: dict[str, Any]) -> str:
    """Format a human-readable summary of auto-triage results."""
    lines = [
        f"Total triaged: {report['total_triaged']}",
        f"By decision: {report['by_decision']}",
        f"By qtype: {report['by_qtype']}",
        f"Decision x qtype: {report['decision_by_qtype']}",
        f"Accepted total: {report['accepted_total']}",
        f"Accepted per source: {report['accepted_by_source']}",
        f"Accepted per documentation page ({len(report['accepted_by_page'])} pages): {report['accepted_by_page']}",
        f"Rejection reasons: {report['rejection_reasons']}",
        f"Token usage: {report['token_usage']}",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Report summary stats from data/triage.jsonl.")
    parser.add_argument("--triage", type=Path, default=Path("data/triage.jsonl"))
    parser.add_argument("--corpus", type=Path, default=Path("data/corpus.jsonl"))
    parser.add_argument("--json", action="store_true", help="Print report as JSON.")
    args = parser.parse_args(argv)

    corpus_by_id: dict[str, dict[str, Any]] | None = None
    if args.corpus.is_file():
        _, corpus_by_id = load_corpus(args.corpus)
    records = _load_triage(args.triage)
    report = compute_triage_report(records, corpus_by_id=corpus_by_id)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(format_triage_report(report))


if __name__ == "__main__":
    main()
