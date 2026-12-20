# VeriRAG Design Notes

## Evaluation & Scoring Semantics (Phase 2+ Reference)

Do not score all `qtype` categories identically when computing retrieval (`Recall@k`, `nDCG@10`, `MRR`) or answering metrics:

1. **`single` and `paraphrase` (`gold_ids` = ALTERNATIVE sufficient passages, `len >= 1`):**
   - Each ID in `gold_ids` independently suffices to answer the question.
   - During retrieval evaluation, expand each gold ID across its near-duplicate cluster (`src/verirag/eval/dups.py`, `data/dup_clusters.json`).
   - Retrieval succeeds for the question if **any one** passage from the expanded union of `gold_ids` is retrieved (`OR` semantics). Do not penalize a retriever for returning one alternative sufficient passage instead of all alternatives.

2. **`multi` (`gold_ids` = ALL REQUIRED together, `len >= 2`):**
   - Every passage in `gold_ids` supplies a distinct necessary piece of the answer.
   - Expand each individual `gold_id` into its own equivalence set `{gold_id} U cluster_members(gold_id)`.
   - Full recall / complete evidence retrieval requires hitting at least one passage from **each** required equivalence set (`AND` semantics across the slots in `gold_ids`).

3. **`unanswerable` (`gold_ids == []`, `answerable == False`):**
   - Excluded from positive retrieval ranking metrics (`Recall@k`, `nDCG@10`).
   - Evaluated in Phase 4 via abstention precision, risk-coverage curves, and false-answer rate.

4. **Statistical Reporting:**
   - 10,000 bootstrap resamples (`seed=42`) do not compensate for a small test sample; subgroup confidence intervals (especially `multi`) may be wide and must always report subgroup `n`.
