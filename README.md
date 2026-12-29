# VeriRAG

**Status:** In progress (Phase 1 — corpus frozen; evaluation-set labeling underway).

VeriRAG will be a plain-Python grounded question-answering system over technical documentation using hybrid BM25 and dense retrieval, reciprocal rank fusion, and a trained cross-encoder reranker. It will produce passage-cited answers verified for claim support and abstain when corpus evidence is insufficient.

## What exists now

- **Frozen corpus and licence provenance:** `scripts/prepare_corpus.py` and `configs/chunking.yaml` freeze `data/corpus.jsonl` (SHA-256 `0b8094ec65c3cfcbba12abd3d6d3affa88b99bc0c3525372c516f9006ed6a469`, 2,078 passages: 1,392 from FastAPI `0.168.3` and 686 from Pydantic `v2.14.4`) plus `data/dup_clusters.json` (25 near-duplicate clusters covering 113 passages), with provenance and MIT licence records in `docs/corpus.md`, `data/raw/LICENSE`, and `data/raw/pydantic/LICENSE`.
- **Annotation guidelines and design notes:** `docs/annotation_guideline.md`, `docs/design_notes.md`, and `data/README.md` define question types (`single`, `multi`, `paraphrase`, `unanswerable`), evidence semantics, and dataset validation rules.
- **Labeling and candidate-drafting tools:** `scripts/label_cli.py` (question-first manual labeling and candidate review mode), `scripts/draft_candidates.py` (Groq candidate drafting with SQLite cache, lexical overlap flags, BM25 hit inspection, and unanswerable validation gates), `src/verirag/data/questions.py`, `src/verirag/data/overlap.py`, and `scripts/overlap_report.py`.

## How the evaluation set was built

Question candidates were drafted by an LLM, curated and checked by an LLM judge (`scripts/auto_triage.py`, `scripts/draft_hard.py`), and a human audits a random sample whose agreement rate is reported (`scripts/audit_cli.py`, `scripts/audit_report.py`). Origin is stored per question in `data/questions.jsonl` (`human`, `llm_curated`, `llm_triaged`, or `llm_triaged_human_audited`).
- **Evaluation-split and duplicate-cluster tooling:** `scripts/label_stats.py`, `scripts/assign_split.py` (group-aware stratified `dev`/`test` assignment without duplicate-cluster leakage), and `src/verirag/eval/dups.py`.
- **Tests:** `tests/` covers corpus integrity, duplicate-cluster helpers, question schema validation, labeling CLI, candidate drafting/review, overlap reporting, label stats, and split assignment.

## Repository layout

```text
.
├── configs/chunking.yaml
├── data/
│   ├── README.md
│   ├── dup_clusters.json        # tracked near-duplicate passage clusters
│   └── questions.jsonl          # tracked evaluation questions (in progress)
├── docs/
│   ├── annotation_guideline.md
│   ├── corpus.md
│   └── design_notes.md
├── scripts/
│   ├── assign_split.py
│   ├── draft_candidates.py
│   ├── label_cli.py
│   ├── label_stats.py
│   ├── overlap_report.py
│   └── prepare_corpus.py
├── src/verirag/
│   ├── data/
│   │   ├── overlap.py
│   │   └── questions.py
│   └── eval/
│       └── dups.py
└── tests/
```

## Setup and tests

Tested on Python 3.12 (WSL2 Ubuntu, CPU only) with exact pinned dependencies in `requirements.txt`:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e . --no-deps
```

If using `scripts/draft_candidates.py`, copy `.env.example` to `.env` and add `GROQ_API_KEY` (`.env` is gitignored).

Run the test suite:

```bash
pytest -v
```

Check current annotation counts:

```bash
python scripts/label_stats.py
```

## Roadmap

- [x] Phase 0: Project setup, pinned base dependencies, and workspace rules
- [x] Phase 1a: Freeze FastAPI `0.168.3` and Pydantic `v2.14.4` corpus, duplicate clusters, and licence provenance
- [x] Phase 1b: Annotation guidelines, question-first labeling CLI, candidate drafting/review tools, and split script
- [ ] Phase 1c: Finish building and verifying `data/questions.jsonl`, assign `dev`/`test` splits, and prepare training queries
- [ ] Phase 2: Retrieval baselines (BM25, dense retrieval, and reciprocal rank fusion) evaluated on `dev`
- [ ] Phase 3: Hard-negative mining and custom cross-encoder reranker training
- [ ] Phase 4: Cited answering, citation verification, and dev-tuned abstention
- [ ] Phase 5: Service API and automated CI checks
- [ ] Phase 6: Interactive UI and replay demo
- [ ] Phase 7: Final `test` split evaluation and full results documentation
