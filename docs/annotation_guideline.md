# VeriRAG Annotation Guideline

This document defines the labeling standards and workflow for creating the hand-labeled evaluation set (`data/questions.jsonl`) over the frozen VeriRAG corpus (`data/corpus.jsonl`, SHA-256 `0b8094ec65c3cfcbba12abd3d6d3affa88b99bc0c3525372c516f9006ed6a469`).

## 1. Record Schema

Each line in `data/questions.jsonl` is a JSON object with:

- `qid` (`str`): Unique identifier (e.g., `"q0001"`).
- `question` (`str`): Natural-language technical question.
- `answerable` (`bool`): `true` if supported by the frozen corpus, `false` otherwise.
- `gold_ids` (`list[str]`): List of passage IDs from `data/corpus.jsonl` that together prove the answer (`[]` when `answerable` is `false`; exactly `1` when `qtype` is `"single"`; `>= 2` when `qtype` is `"multi"`; `>= 1` when `qtype` is `"paraphrase"`).
- `split` (`str`): `"unassigned"` during annotation; assigned `"dev"` or `"test"` only once labeling is complete via the approved stratified split (rejected if still `"unassigned"` by final evaluation validation).
- `qtype` (`str`): One of `"single"`, `"multi"`, `"paraphrase"`, or `"unanswerable"`.

## 2. Question Types (`qtype`)

### `single` (Single-passage)
- Answerable completely from **exactly one** passage in `data/corpus.jsonl` (`len(gold_ids) == 1`).
- Focuses on a concrete behavior, configuration rule, constraint, or API mechanism documented in FastAPI or Pydantic.

### `multi` (Multi-passage)
- Requires combining facts across **two or more** distinct passages (`len(gold_ids) >= 2`), either across sections of one library (e.g., FastAPI dependencies + lifespan) or across FastAPI and Pydantic (e.g., FastAPI body validation + Pydantic `ConfigDict` / `strict` mode).
- No single passage in `gold_ids` alone contains all information needed for a complete answer.

### `paraphrase` (Paraphrased)
- Answerable from **one or more** passages (`len(gold_ids) >= 1`, including multiple passages), **phrased in substantially different words and syntax** from the evidence passage(s).
- A paraphrased multi-passage question uses `qtype="paraphrase"` (with `len(gold_ids) >= 2`). Accordingly, multi-passage evaluation and dataset statistics should also be calculated using `len(gold_ids) >= 2` rather than filtering solely on `qtype == "multi"`.
- Avoid repeating section headings, exact parameter definitions, or distinctive multi-word phrases from the passage; describe the problem, symptom, or goal in everyday developer language.

### `unanswerable` (Unanswerable)
- Cannot be answered from `data/corpus.jsonl` (`answerable: false`, `gold_ids: []`).
- Must cover all three realistic failure modes:
  1. **Topic exists, requested fact absent:** The corpus covers the feature or class, but omits the specific detail asked (e.g., an undocumented internal limit, performance threshold, or behavior of an excluded API reference class).
  2. **Feature belongs to a different documentation version:** Asks about behavior specific to an older or newer version not documented in the frozen FastAPI `0.168.3` / Pydantic `v2.14.4` prose corpus (check `migration.md` / `versions.md` to confirm the frozen corpus genuinely lacks the answer).
  3. **Invented parameter or feature:** Asks about a plausible-sounding but nonexistent argument, decorator option, or configuration setting (e.g., `FastAPI(strict_responses=True)` or `Field(immutable_after_init=True)`).

## 3. Target Dataset Ratios & Why They Matter

- **At least 25% of answerable questions must be `paraphrase`:**
  If questions reuse exact phrasing and headings from the docs, lexical BM25 can retrieve the gold chunk without semantic understanding. Requiring at least 25% paraphrases exposes lexical-gap failures in BM25 and provides a true test of whether dense retrieval and the trained cross-encoder reranker improve ranking.
- **20–25% of all questions must be `unanswerable`:**
  VeriRAG evaluates citation verification and abstention (Phase 4). Without a meaningful fraction of plausible unanswerable questions (topically close to corpus passages so retrieval still returns near-miss distractors), abstention thresholds and risk-coverage curves cannot be calibrated or measured reliably on either `dev` or `test`.

## 4. What Qualifies as Gold Evidence

- A passage belongs in `gold_ids` **only if it directly states or demonstrates** the facts needed to answer the question. Topical similarity or background context is not enough.
- For `multi` questions, include the **minimal sufficient set** of passages—every passage in `gold_ids` must supply a necessary part of the answer.
- Always check the passage flags shown by `scripts/label_cli.py`:
  - `source`: Verify whether FastAPI (`fastapi`) or Pydantic (`pydantic`)—or both—is required.
  - `short`: Passages with `< 20` words are often brief intros or section recaps; inspect adjacent chunks to ensure you cite the substantive explanation rather than a stub.
  - `in_cluster`: Indicates the passage belongs to a near-duplicate cluster (`data/dup_clusters.json`, word 5-gram Jaccard `>= 0.9`). You only need to select the primary passage you verified; retrieval evaluation (`src/verirag/eval/dups.py`) automatically expands gold sets across duplicate clusters so models are not penalized for retrieving an identical twin.

## 5. Writing Questions Without Copying Passage Wording

Follow the **question-first workflow** enforced by `scripts/label_cli.py`:
1. **Write the question before viewing any passage.** Base it on a real developer task, table of contents topic, or conceptual question rather than reading a paragraph and turning it into a cloze query.
2. **Use functional descriptions over verbatim labels** where natural (e.g., *"reject requests containing fields not declared on the schema"* instead of *"use extra='forbid'"*).
3. **Never copy-paste sentences or distinctive n-grams** from candidate chunks back into the question during verification. If inspecting the corpus reveals your question is ambiguous, refine the intent in your own words without borrowing the passage's phrasing.

## 6. Approved Dev / Test Split Strategy (Post-Labeling)

Do not assign `dev` or `test` during annotation; all records keep `"split": "unassigned"` until the complete question set is labeled.

- **Ratio & Seed:** 50% `dev` / 50% `test`, deterministic random seed `42`.
- **Group-aware stratification:** Questions sharing any gold passage ID or duplicate-cluster membership (`data/dup_clusters.json`) form connected groups and must stay in the same split to prevent cross-split leakage. Before finalizing the split assignment, report all connected-group sizes and explain any deviation from an exact 50/50 split caused by indivisible groups.
- **Stratification targets:** Balance `answerable` and `qtype` across `dev` and `test`, and balance `fastapi`/`pydantic` source representation **among answerable questions** (never invent source classifications for unanswerable questions).
- **Final validation gate:** Retrieval and evaluation scripts must run final evaluation validation (`require_final_split=True`) and reject any record whose `split` is still `"unassigned"`.

## 7. Statistical Precision & Bootstrap Limits

- **10,000 bootstrap resamples do not compensate for a small test sample.** Bootstrapping only estimates sampling uncertainty from the observed test split; it cannot reduce variance or bias introduced by a small test set size.
- **Subgroup confidence intervals—particularly for multi-passage (`multi`) questions—may be wide**, because each subgroup contains fewer questions than the full test split. Report subgroup sample sizes alongside every confidence interval.
