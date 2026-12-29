"""Compute agreement rate with 95% confidence interval and disagreements from data/audit.jsonl."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

Z_95 = 1.959963984540054


def load_audit_records(audit_path: Path) -> list[dict[str, Any]]:
    if not audit_path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with audit_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def wilson_confidence_interval(successes: int, total: int, z: float = Z_95) -> tuple[float, float, float]:
    """Return (proportion, ci_low, ci_high) via the Wilson score interval."""
    if total <= 0:
        return 0.0, 0.0, 0.0
    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    return p, max(0.0, center - half), min(1.0, center + half)


def _summarize_group(records: list[dict[str, Any]]) -> dict[str, Any]:
    counts: Counter[str] = Counter(str(r.get("audit_decision", "")) for r in records)
    total = len(records)
    agree_count = counts["agree"]
    rate, ci_low, ci_high = wilson_confidence_interval(agree_count, total)
    return {
        "total": total,
        "agree": agree_count,
        "disagree": counts["disagree"],
        "fix": counts["fix"],
        "agreement_rate": round(rate, 4),
        "ci_95": [round(ci_low, 4), round(ci_high, 4)],
    }


def compute_audit_report(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute random-sample agreement rate with 95% CI (overall and by qtype) + disagreements."""
    random_records = [
        r for r in records if bool(r.get("in_random_sample", r.get("audit_reason") != "uncertain"))
    ]
    uncertain_records = [r for r in records if r not in random_records]

    by_qtype_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in random_records:
        by_qtype_groups[str(r.get("qtype", "unknown"))].append(r)

    by_qtype = {
        qt: _summarize_group(grp)
        for qt, grp in sorted(by_qtype_groups.items())
    }

    disagreements = [
        {
            "item_id": r.get("item_id"),
            "item_type": r.get("item_type"),
            "qtype": r.get("qtype"),
            "in_random_sample": bool(r.get("in_random_sample", r.get("audit_reason") != "uncertain")),
            "audit_decision": r.get("audit_decision"),
            "reason_code": r.get("reason_code"),
            "notes": r.get("notes"),
            "question": r.get("question"),
            "fixed_question": r.get("fixed_question"),
        }
        for r in records
        if r.get("audit_decision") != "agree"
    ]

    return {
        "total_audited": len(records),
        "random_sample": _summarize_group(random_records),
        "by_qtype": by_qtype,
        "uncertain_items": _summarize_group(uncertain_records),
        "disagreements": disagreements,
    }


def format_audit_report(report: dict[str, Any]) -> str:
    rs = report["random_sample"]
    lines = [
        f"Total audited records: {report['total_audited']}",
        f"Random sample agreement: {rs['agree']}/{rs['total']} = {rs['agreement_rate']:.2%} "
        f"(95% CI: [{rs['ci_95'][0]:.2%}, {rs['ci_95'][1]:.2%}])",
        "By qtype (random sample):",
    ]
    for qt, stats in report["by_qtype"].items():
        lines.append(
            f"  - {qt}: {stats['agree']}/{stats['total']} = {stats['agreement_rate']:.2%} "
            f"(95% CI: [{stats['ci_95'][0]:.2%}, {stats['ci_95'][1]:.2%}])"
        )
    unc = report["uncertain_items"]
    lines.append(
        f"Uncertain items audited: {unc['total']} "
        f"(agree={unc['agree']}, disagree={unc['disagree']}, fix={unc['fix']})"
    )
    lines.append(f"Disagreements / fixes ({len(report['disagreements'])}):")
    for d in report["disagreements"]:
        lines.append(
            f"  - {d['item_id']} [{d['qtype']}] ({d['audit_decision']} / {d['reason_code']}): "
            f"{d['question']}"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Report agreement rate and 95% CI from data/audit.jsonl.")
    parser.add_argument("--audit", type=Path, default=Path("data/audit.jsonl"))
    parser.add_argument("--json", action="store_true", help="Print report as JSON.")
    args = parser.parse_args(argv)

    records = load_audit_records(args.audit)
    report = compute_audit_report(records)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(format_audit_report(report))


if __name__ == "__main__":
    main()
