# VeriRAG Data Directory

Contents of `data/` (`data/README.md`, `data/questions.jsonl`, and `data/dup_clusters.json` are tracked in git; all other generated, raw, draft, candidate, and cache files in `data/` are gitignored via `/data/*`):

- `raw/`: Pinned raw documentation sources and `LICENSE` files (`fastapi` tag `0.168.3`, `pydantic` tag `v2.14.4`).
- `corpus.jsonl`: Frozen chunked corpus (2,078 passages). See `docs/corpus.md` for provenance and SHA-256 verification.
- `dup_clusters.json`: Near-duplicate passage cluster mapping (`passage_id -> cluster_id`) at word 5-gram Jaccard `>= 0.9` (tracked in git).
- `questions.jsonl`: Hand-labeled evaluation questions (created during labeling via `scripts/label_cli.py`, tracked in git).

## `questions.jsonl` Format

One JSON object per line. During annotation, `split` is `"unassigned"`:

```json
{
  "qid": "q0001",
  "question": "How can a Pydantic model reject incoming keys that are not declared as fields?",
  "answerable": true,
  "gold_ids": ["pydantic/concepts/config::4"],
  "split": "unassigned",
  "qtype": "paraphrase",
  "origin": "human"
}
```

### Constraints, Semantics & Validation Modes

- `qid`: Unique non-empty string.
- `question`: Non-empty string written before inspecting passages.
- `answerable`: Boolean (`true` or `false`).
- `gold_ids`: List of valid unique passage IDs in `data/corpus.jsonl`.
  - `qtype: "single"` (`answerable: true`, `len(gold_ids) >= 1`): **alternative** sufficient passages — any one listed passage is enough to answer.
  - `qtype: "paraphrase"` (`answerable: true`, `len(gold_ids) >= 1`): **alternative** sufficient passages — any one listed passage is enough to answer.
  - `qtype: "multi"` (`answerable: true`, `len(gold_ids) >= 2`): **all required together** — synthesizing all listed passages is needed to answer.
  - `qtype: "unanswerable"` (`answerable: false`, `len(gold_ids) == 0`): no gold passages (`[]`).
- `split`:
  - **Annotation validation mode (`validate_annotation_questions`):** Accepts `"unassigned"` (as well as `"dev"` / `"test"`).
  - **Final evaluation validation mode (`validate_eval_questions`):** Requires `"dev"` or `"test"` and rejects `"unassigned"` before retrieval experiments.
- `qtype`: `"single"`, `"multi"`, `"paraphrase"`, or `"unanswerable"`.

## Post-Labeling Split & Evaluation Note

- Once labeling is complete, `scripts/assign_split.py` assigns `split` deterministically (`seed=42`, ~40% `dev` / ~60% `test`), stratified by `qtype`, while guaranteeing no gold passage or member of its duplicate cluster appears in both `dev` and `test`.
- Scoring design note (Phase 2+): Retrieval and answering evaluation must treat `single`/`paraphrase` `gold_ids` as alternative sufficient evidence (`OR`, after duplicate-cluster expansion) and `multi` `gold_ids` as jointly required evidence (`AND`, each slot satisfied by its cluster).
- Note: 10,000 bootstrap resamples do not compensate for a small test sample, and subgroup confidence intervals (particularly for `multi` questions) may be wide.
