# VeriRAG Annotation Guideline

This document defines the labeling standards and workflow for creating the hand-labeled evaluation set (`data/questions.jsonl`) over the frozen VeriRAG corpus (`data/corpus.jsonl`, SHA-256 `0b8094ec65c3cfcbba12abd3d6d3affa88b99bc0c3525372c516f9006ed6a469`).

## 1. Record Schema

Each line in `data/questions.jsonl` is a JSON object with:

- `qid` (`str`): Unique identifier (e.g., `"q0001"`).
- `question` (`str`): Natural-language technical question.
- `answerable` (`bool`): `true` if supported by the frozen corpus, `false` otherwise.
- `gold_ids` (`list[str]`): List of passage IDs from `data/corpus.jsonl`. Semantics depend on `qtype`:
  - For `single` and `paraphrase`: `len(gold_ids) >= 1`; `gold_ids` are **alternative** passages, any one of which is sufficient to answer the question.
  - For `multi`: `len(gold_ids) >= 2`; `gold_ids` are **all required together** to answer the question completely.
  - For `unanswerable`: `gold_ids` is `[]` (none).
- `split` (`str`): `"unassigned"` during annotation; assigned `"dev"` or `"test"` only once labeling is complete via `scripts/assign_split.py` (rejected if still `"unassigned"` by final evaluation validation).
- `qtype` (`str`): One of `"single"`, `"multi"`, `"paraphrase"`, or `"unanswerable"`.
- `origin` (`str`, optional in legacy fixtures, always set by `scripts/label_cli.py`): `"human"` for questions written manually, or `"llm_draft_human_verified"` for candidates reviewed and accepted via `scripts/label_cli.py review`.

## 2. Question Types (`qtype`)

### `single` (Single-passage)
- Answerable completely from a single passage in `data/corpus.jsonl` (`len(gold_ids) >= 1`).
- If multiple passages independently contain the full answer, list all such passages in `gold_ids` as **alternatives** (any one of them suffices).
- Focuses on a concrete behavior, configuration rule, constraint, or API mechanism documented in FastAPI or Pydantic.

### `multi` (Multi-passage)
- Requires combining facts across **two or more** distinct passages (`len(gold_ids) >= 2`), either across sections of one library (e.g., FastAPI dependencies + lifespan) or across FastAPI and Pydantic (e.g., FastAPI body validation + Pydantic `ConfigDict` / `strict` mode).
- All passages in `gold_ids` are **required together**; no single passage alone contains all information needed for a complete answer.

### `paraphrase` (Paraphrased)
- Answerable from one or more **alternative** passages (`len(gold_ids) >= 1`), **phrased in substantially different words and syntax** from the evidence passage(s). Any one listed passage is sufficient to answer.
- Avoid repeating section headings, exact parameter definitions, or distinctive multi-word phrases from the passage; describe the problem, symptom, or goal in everyday developer language.

### `unanswerable` (Unanswerable)
- Cannot be answered from `data/corpus.jsonl` (`answerable: false`, `gold_ids: []`).
- **Automatically drafted categories (`scripts/draft_candidates.py`):**
  1. **Invented parameter on a real API:** Asks about a plausible-sounding but nonexistent keyword argument or configuration option on a real FastAPI or Pydantic API (e.g., `Query(coerce_empty=True)` or `ConfigDict(...)`), aligned with that API's domain and absent from the corpus.
  2. **Feature from another framework not discussed in the corpus:** Asks whether FastAPI or Pydantic provides a genuine feature from an external framework (such as Django, Flask, Express, Flask-Smorest, Marshmallow, or SQLAlchemy) that is not documented in `data/corpus.jsonl`, without inventing artificial cross-framework runtime integrations.
- **Written by hand (`scripts/label_cli.py` / manual curation):**
  1. **Topic exists, requested fact absent:** The corpus covers the feature or class, but omits the specific detail asked (e.g., an undocumented internal limit, performance threshold, or behavior of an excluded API reference class).
  2. **FastAPI/Pydantic mix-up:** Asks about a plausible but unsupported interaction or division of responsibility between two real named FastAPI and Pydantic APIs (`fastapi_pydantic_mixup` is disabled in automatic candidate drafting and reserved for manual authoring).
  3. **Version-specific question:** Asks about behavior specific to an older or newer version not documented in the frozen FastAPI `0.168.3` / Pydantic `v2.14.4` prose corpus (verify manually against the corpus rather than relying on bare version numbers as automated negative shortcuts).

## 3. Target Dataset Ratios & Why They Matter

- **At least 25% of answerable questions must be `paraphrase`:**
  If questions reuse exact phrasing and headings from the docs, lexical BM25 can retrieve the gold chunk without semantic understanding. Requiring at least 25% paraphrases exposes lexical-gap failures in BM25 and provides a true test of whether dense retrieval and the trained cross-encoder reranker improve ranking.
- **20–25% of all questions must be `unanswerable`:**
  VeriRAG evaluates citation verification and abstention (Phase 4). Without a meaningful fraction of plausible unanswerable questions (topically close to corpus passages so retrieval still returns near-miss distractors), abstention thresholds and risk-coverage curves cannot be calibrated or measured reliably on either `dev` or `test`.

## 4. What Qualifies as Gold Evidence

- For `single` and `paraphrase`, each passage in `gold_ids` must **independently and directly** support the full answer (alternative sufficient passages).
- For `multi`, the `gold_ids` list must be the **minimal jointly sufficient set**—every passage in `gold_ids` contributes a necessary piece of the answer, and all are required together.
- Topical similarity or background context alone does not qualify.
- Always check the passage flags shown by `scripts/label_cli.py`:
  - `source`: Verify whether FastAPI (`fastapi`) or Pydantic (`pydantic`)—or both—is required.
  - `short`: Passages with `< 20` words are often brief intros or section recaps; inspect adjacent chunks to ensure you cite the substantive explanation rather than a stub.
  - `in_cluster`: Indicates the passage belongs to a near-duplicate cluster (`data/dup_clusters.json`, word 5-gram Jaccard `>= 0.9`). You only need to select the primary passage(s) you verified; retrieval evaluation (`src/verirag/eval/dups.py`) and split assignment (`scripts/assign_split.py`) expand equivalence across duplicate clusters automatically.

## 5. Writing Questions Without Copying Passage Wording

Follow the **question-first workflow** enforced by `scripts/label_cli.py`:
1. **Write the question before viewing any passage.** Base it on a real developer task, table of contents topic, or conceptual question rather than reading a paragraph and turning it into a cloze query.
2. **Use functional descriptions over verbatim labels** where natural (e.g., *"reject requests containing fields not declared on the schema"* instead of *"use extra='forbid'"*).
3. **Never copy-paste sentences or distinctive n-grams** from candidate chunks back into the question during verification. If inspecting the corpus reveals your question is ambiguous, refine the intent in your own words without borrowing the passage's phrasing.

## 6. Post-Labeling Dev / Test Split Strategy

Do not assign `dev` or `test` during annotation; all records keep `"split": "unassigned"` until the complete question set is labeled.

- **Script & Seed:** Run `scripts/assign_split.py` once after labeling finishes and before any retrieval experiments. Uses deterministic random seed `42` and assigns **~40% `dev` / ~60% `test`**.
- **Group-aware stratification:** Questions sharing any gold passage ID or duplicate-cluster membership (`data/dup_clusters.json`) form connected groups and stay in the same split, guaranteeing that no gold passage and no member of its duplicate cluster appears in both `dev` and `test`.
- **Stratification targets:** Stratifies by `qtype` (and balances `fastapi`/`pydantic` source representation among answerable questions without inventing source labels for unanswerable questions). `scripts/assign_split.py` refuses to run if any question already has a split assigned.
- **Final validation gate:** Retrieval and evaluation scripts must run `validate_eval_questions` (`require_final_split=True`) and reject any record whose `split` is still `"unassigned"`.

## 7. Statistical Precision & Bootstrap Limits

- **10,000 bootstrap resamples do not compensate for a small test sample.** Bootstrapping only estimates sampling uncertainty from the observed test split; it cannot reduce variance or bias introduced by a small test set size.
- **Subgroup confidence intervals—particularly for multi-passage (`multi`) questions—may be wide**, because each subgroup contains fewer questions than the full test split. Report subgroup sample sizes alongside every confidence interval.

## 8. Design Notes for Scoring (Phase 2+)

When implementing retrieval metrics (`Recall@k`, `nDCG@10`, `MRR`) in Phase 2 and answering evaluation in Phase 4, scoring must respect `qtype` gold-set semantics:
- **`single` and `paraphrase` (`OR` / alternative semantics):** `gold_ids` are alternative sufficient passages (expanded with `data/dup_clusters.json` via `src/verirag/eval/dups.py`). Retrieving **any one** expanded gold passage satisfies recall / hit; graded relevance treats all expanded alternatives as equally valid positives rather than penalizing a model for retrieving only one alternative instead of all of them.
- **`multi` (`AND` / all-required semantics):** All passages in `gold_ids` are required together (each gold passage may still be matched by any member of its own duplicate cluster in `data/dup_clusters.json`). Full recall requires retrieving at least one equivalent from **every** required gold item in `gold_ids`.
- **`unanswerable`:** Has `gold_ids: []` and is excluded from positive retrieval recall/nDCG; evaluated via abstention precision, risk-coverage curves, and false-answer rate.
