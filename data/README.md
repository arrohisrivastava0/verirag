# VeriRAG Data Directory

Contents of `data/` (`data/README.md` is tracked in git; generated/raw data files and question records are gitignored):

- `raw/`: Pinned raw documentation sources and `LICENSE` files (`fastapi` tag `0.168.3`, `pydantic` tag `v2.14.4`).
- `corpus.jsonl`: Frozen chunked corpus (2,078 passages). See `docs/corpus.md` for provenance and SHA-256 verification.
- `dup_clusters.json`: Near-duplicate passage cluster mapping (`passage_id -> cluster_id`) at word 5-gram Jaccard `>= 0.9`.
- `questions.jsonl`: Hand-labeled evaluation questions (created during labeling via `scripts/label_cli.py`, kept out of git or handled per labeling workflow).

## `questions.jsonl` Format

One JSON object per line. During annotation, `split` is `"unassigned"`:

```json
{
  "qid": "q0001",
  "question": "How can a Pydantic model reject incoming keys that are not declared as fields?",
  "answerable": true,
  "gold_ids": ["pydantic/concepts/config::4"],
  "split": "unassigned",
  "qtype": "paraphrase"
}
```

### Constraints & Validation Modes

- `qid`: Unique non-empty string.
- `question`: Non-empty string written before inspecting passages.
- `answerable`: Boolean (`true` or `false`).
- `gold_ids`: List of valid unique passage IDs in `data/corpus.jsonl`.
  - `answerable: false` (`qtype: "unanswerable"`) requires `len(gold_ids) == 0` (`[]`).
  - `qtype: "single"` requires `answerable: true` and `len(gold_ids) == 1`.
  - `qtype: "multi"` requires `answerable: true` and `len(gold_ids) >= 2`.
  - `qtype: "paraphrase"` requires `answerable: true` and `len(gold_ids) >= 1` (allows multiple passages; paraphrased multi-passage questions use `qtype: "paraphrase"`, so multi-passage statistics should also be calculated using `len(gold_ids) >= 2`).
- `split`:
  - **Annotation validation mode (`require_final_split=False`):** Accepts `"unassigned"` (as well as `"dev"` / `"test"`).
  - **Final evaluation validation mode (`require_final_split=True`):** Requires `"dev"` or `"test"` and rejects `"unassigned"` before retrieval experiments.
- `qtype`: `"single"`, `"multi"`, `"paraphrase"`, or `"unanswerable"`.

## Post-Labeling Split & Evaluation Note

- Once labeling is complete, questions are split 50% `dev` / 50% `test` (`seed=42`) using group-aware stratification (keeping shared gold IDs / duplicate clusters together, balancing `answerable` and `qtype`, and balancing `fastapi`/`pydantic` among answerable questions only). Connected-group sizes and any deviation from 50/50 are reported before finalizing.
- Note: 10,000 bootstrap resamples do not compensate for a small test sample, and subgroup confidence intervals (particularly for `multi` questions) may be wide.
